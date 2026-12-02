"""Local Road Watch: YOLO vehicle counting, YOLO plate detection, and OCR."""
import argparse
import json
import math
import re
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

import cv2
import easyocr
from huggingface_hub import hf_hub_download
from ultralytics import YOLO

PROJECT_DIR = Path(__file__).resolve().parent
VEHICLE_CLASSES = [2, 3, 5, 7]  # COCO: car, motorcycle, bus, truck
DEFAULT_VEHICLE_MODEL = PROJECT_DIR / "yolo26n.pt"
DEFAULT_PLATE_MODEL = PROJECT_DIR / "models" / "alpr_26n.pt"
PLATE_MODEL_REPO = "ishaqinu/yolo26n-license-plate-detection"
PLATE_MODEL_FILE = "alpr_26n.pt"
OCR_ALLOWLIST = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"


def ensure_plate_model(model_path):
    """Use the bundled plate weights; fetch them from HF if the file is missing."""
    model_path = Path(model_path)
    if model_path.exists():
        return model_path
    model_path.parent.mkdir(parents=True, exist_ok=True)
    return Path(
        hf_hub_download(
            repo_id=PLATE_MODEL_REPO,
            filename=PLATE_MODEL_FILE,
            local_dir=str(model_path.parent),
        )
    )


def read_plate(reader, crop):
    """Read plate characters from a crop and return (text, OCR confidence)."""
    if crop is None or crop.size == 0:
        return "", 0.0

    height, width = crop.shape[:2]
    scale = max(2, min(4, 320 // max(width, 1)))
    crop = cv2.resize(crop, (width * scale, height * scale), interpolation=cv2.INTER_CUBIC)
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    gray = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)

    try:
        candidates = reader.readtext(
            gray,
            detail=1,
            paragraph=False,
            allowlist=OCR_ALLOWLIST,
            batch_size=1,
        )
    except Exception:
        return "", 0.0

    if not candidates:
        return "", 0.0
    _, raw_text, confidence = max(candidates, key=lambda item: float(item[2]))
    text = re.sub(r"[^A-Z0-9]", "", str(raw_text).upper())
    confidence = float(confidence)
    return (text if len(text) >= 4 else ""), confidence


class VehicleMonitor:
    def __init__(self, source, vehicle_weights, plate_weights, line_fraction=0.62, speed_line_half_gap=0.04):
        self.source = source
        self.vehicle_weights = Path(vehicle_weights)
        self.plate_weights = Path(plate_weights)
        self.line_fraction = line_fraction
        self.speed_line_half_gap = speed_line_half_gap
        self.speed_distance_m = None
        self.speed_calibration_revision = 0
        self.speed_samples = 0
        self.speed_total_kmh = 0.0
        self.latest_speed_kmh = None
        self.lock = threading.Lock()
        self.stop_event = threading.Event()
        self.latest_jpeg = None
        self.count = 0
        self.running = False
        self.state = "Loading YOLO and OCR models…"
        self.error = None
        self.recent_plates = []
        self.pass_log = []
        self.pass_by_vehicle_id = {}
        self.plate_by_vehicle_id = {}
        self.plates_in_frame = 0
        self.report_lock = threading.Lock()
        self.report_file = PROJECT_DIR / "vehicle_reports.json"
        self.thread = threading.Thread(target=self._process_video, daemon=True)

    def start(self):
        self.thread.start()

    def stop(self):
        self.stop_event.set()
        self.thread.join(timeout=3)

    def snapshot(self):
        with self.lock:
            return self.latest_jpeg, self._status_unlocked()

    def _status_unlocked(self):
        source_name = f"Webcam {self.source}" if isinstance(self.source, int) else Path(self.source).name
        return {
            "vehicle_count": self.count,
            "running": self.running,
            "state": self.state,
            "source": source_name,
            "error": self.error,
            "plates_in_frame": self.plates_in_frame,
            "speed_calibration_distance_m": self.speed_distance_m,
            "speed_samples": self.speed_samples,
            "average_speed_kmh": round(self.speed_total_kmh / self.speed_samples, 1) if self.speed_samples else None,
            "latest_speed_kmh": self.latest_speed_kmh,
            "recent_plates": list(self.recent_plates),
            "plate_passes": [
                {key: value for key, value in item.items() if not key.startswith("_")}
                for item in self.pass_log
            ],
        }

    def status(self):
        with self.lock:
            return self._status_unlocked()

    def _set_state(self, state, running=None, error=None):
        with self.lock:
            self.state = state
            if running is not None:
                self.running = running
            if error is not None:
                self.error = error

    def configure_speed_distance(self, distance_m):
        distance_m = float(distance_m)
        if not math.isfinite(distance_m) or not 0.5 <= distance_m <= 200:
            raise ValueError("Enter the measured distance between the blue lines (0.5–200 metres).")
        with self.lock:
            self.speed_distance_m = round(distance_m, 2)
            self.speed_calibration_revision += 1
            self.speed_samples = 0
            self.speed_total_kmh = 0.0
            self.latest_speed_kmh = None
            for record in self.pass_log:
                record["speed_kmh"] = None

    def submit_vehicle_report(self, vehicle_number, location, description):
        vehicle_number = " ".join(str(vehicle_number or "").upper().split())
        location = " ".join(str(location or "").split())
        description = " ".join(str(description or "").split())
        if not re.fullmatch(r"[A-Z0-9 -]{3,16}", vehicle_number):
            raise ValueError("Enter a vehicle number using 3–16 letters, numbers, spaces, or hyphens.")
        if not location or len(location) > 160:
            raise ValueError("Enter a location up to 160 characters long.")
        if len(description) < 8 or len(description) > 1200:
            raise ValueError("Describe the report in 8–1,200 characters.")

        report = {
            "reference": "VR-" + uuid.uuid4().hex[:8].upper(),
            "vehicle_number": vehicle_number,
            "location": location,
            "description": description,
            "submitted_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "status": "Received",
        }
        with self.report_lock:
            if self.report_file.exists():
                try:
                    reports = json.loads(self.report_file.read_text(encoding="utf-8"))
                    if not isinstance(reports, list):
                        raise ValueError("The local report file has an unexpected format.")
                except (OSError, json.JSONDecodeError) as exc:
                    raise ValueError("The local report file could not be read; this report was not saved.") from exc
            else:
                reports = []
            reports.insert(0, report)
            temporary_file = self.report_file.with_suffix(".json.tmp")
            temporary_file.write_text(json.dumps(reports, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            temporary_file.replace(self.report_file)
        return report

    def _record_plate(self, text, plate_confidence, ocr_confidence, vehicle_track_id=None):
        record = {
            "text": text,
            "plate_confidence": round(float(plate_confidence), 3),
            "ocr_confidence": round(float(ocr_confidence), 3),
            "seen_at": time.strftime("%H:%M:%S"),
        }
        with self.lock:
            self.recent_plates = [
                record,
                *[old for old in self.recent_plates if old["text"] != text],
            ][:8]
            if vehicle_track_id is not None:
                self.plate_by_vehicle_id[vehicle_track_id] = record
                pass_record = self.pass_by_vehicle_id.get(vehicle_track_id)
                if pass_record is not None:
                    pass_record.update({
                        "plate_number": text,
                        "plate_status": "Read",
                        "plate_confidence": record["plate_confidence"],
                        "ocr_confidence": record["ocr_confidence"],
                    })

    def _process_video(self):
        cap = None
        try:
            if not self.vehicle_weights.exists():
                raise FileNotFoundError(f"Vehicle YOLO weights not found: {self.vehicle_weights}")

            plate_weights = ensure_plate_model(self.plate_weights)
            vehicle_model = YOLO(str(self.vehicle_weights))
            plate_model = YOLO(str(plate_weights), task="detect")
            ocr_dir = PROJECT_DIR / "models" / "easyocr"
            ocr_dir.mkdir(parents=True, exist_ok=True)
            reader = easyocr.Reader(
                ["en"],
                gpu=False,
                model_storage_directory=str(ocr_dir),
                user_network_directory=str(ocr_dir / "user_network"),
                verbose=False,
            )

            cap = cv2.VideoCapture(self.source)
            if not cap.isOpened():
                raise RuntimeError(f"Could not open video source: {self.source}")

            with self.lock:
                self.running = True
                self.state = "OpenCV, YOLO plate detector, and OCR connected"

            last_y_by_id = {}
            counted_ids = set()
            speed_started_by_id = {}
            speed_by_vehicle_id = {}
            measured_speed_ids = set()
            active_calibration_revision = -1
            last_frame_timestamp = None
            plate_ocr_cache = {}
            frame_number = 0
            plate_detection_every = 3
            source_fps = cap.get(cv2.CAP_PROP_FPS)
            frame_interval = 1.0 / source_fps if source_fps and source_fps > 0 else 0.04

            while not self.stop_event.is_set():
                frame_started = time.monotonic()
                ok, frame = cap.read()
                if not ok:
                    if isinstance(self.source, int):
                        self._set_state("Camera feed stopped", running=False)
                    else:
                        self._set_state("Video finished · count held", running=False)
                    break

                frame_number += 1
                height, width = frame.shape[:2]
                line_y = max(1, min(height - 1, int(height * self.line_fraction)))
                speed_offset = max(1, int(height * self.speed_line_half_gap))
                speed_upper_y = max(1, line_y - speed_offset)
                speed_lower_y = min(height - 1, line_y + speed_offset)
                with self.lock:
                    speed_distance_m = self.speed_distance_m
                    calibration_revision = self.speed_calibration_revision
                if calibration_revision != active_calibration_revision:
                    speed_started_by_id.clear()
                    speed_by_vehicle_id.clear()
                    measured_speed_ids.clear()
                    active_calibration_revision = calibration_revision

                if isinstance(self.source, int):
                    frame_timestamp = time.monotonic()
                else:
                    position_ms = cap.get(cv2.CAP_PROP_POS_MSEC)
                    frame_timestamp = position_ms / 1000.0 if position_ms > 0 else (
                        frame_number / source_fps if source_fps and source_fps > 0 else time.monotonic()
                    )
                if last_frame_timestamp is not None and frame_timestamp <= last_frame_timestamp:
                    frame_timestamp = last_frame_timestamp + frame_interval
                last_frame_timestamp = frame_timestamp

                vehicle_result = vehicle_model.track(
                    frame,
                    persist=True,
                    tracker="bytetrack.yaml",
                    classes=VEHICLE_CLASSES,
                    conf=0.25,
                    imgsz=640,
                    verbose=False,
                )[0]
                vehicle_boxes = vehicle_result.boxes
                vehicle_draw = []
                if vehicle_boxes is not None and vehicle_boxes.id is not None:
                    coordinates = vehicle_boxes.xyxy.cpu().numpy().astype(int)
                    track_ids = vehicle_boxes.id.int().cpu().tolist()
                    class_ids = vehicle_boxes.cls.int().cpu().tolist()
                    confidences = vehicle_boxes.conf.cpu().tolist()
                    for (x1, y1, x2, y2), track_id, class_id, confidence in zip(
                        coordinates, track_ids, class_ids, confidences
                    ):
                        vehicle_name = vehicle_model.names.get(class_id, "vehicle")
                        center_y = (y1 + y2) // 2
                        previous_y = last_y_by_id.get(track_id)
                        speed_kmh = speed_by_vehicle_id.get(track_id)
                        if speed_distance_m is not None and previous_y is not None and track_id not in measured_speed_ids:
                            if previous_y < speed_upper_y <= center_y:
                                speed_started_by_id[track_id] = (frame_timestamp, "down")
                            elif previous_y > speed_lower_y >= center_y:
                                speed_started_by_id[track_id] = (frame_timestamp, "up")
                            elif previous_y < speed_lower_y <= center_y:
                                started = speed_started_by_id.pop(track_id, None)
                                if started and started[1] == "down":
                                    elapsed = frame_timestamp - started[0]
                                    candidate_speed = speed_distance_m / elapsed * 3.6 if elapsed > 0 else 0
                                    if 0.5 <= candidate_speed <= 250:
                                        speed_kmh = round(candidate_speed, 1)
                            elif previous_y > speed_upper_y >= center_y:
                                started = speed_started_by_id.pop(track_id, None)
                                if started and started[1] == "up":
                                    elapsed = frame_timestamp - started[0]
                                    candidate_speed = speed_distance_m / elapsed * 3.6 if elapsed > 0 else 0
                                    if 0.5 <= candidate_speed <= 250:
                                        speed_kmh = round(candidate_speed, 1)
                            if speed_kmh is not None and track_id not in measured_speed_ids:
                                measured_speed_ids.add(track_id)
                                speed_by_vehicle_id[track_id] = speed_kmh
                                with self.lock:
                                    self.speed_samples += 1
                                    self.speed_total_kmh += speed_kmh
                                    self.latest_speed_kmh = speed_kmh
                                    pass_record = self.pass_by_vehicle_id.get(track_id)
                                    if pass_record is not None:
                                        pass_record["speed_kmh"] = speed_kmh
                        crossed = previous_y is not None and (
                            (previous_y < line_y <= center_y)
                            or (previous_y > line_y >= center_y)
                        )
                        if track_id not in counted_ids and crossed:
                            with self.lock:
                                self.count += 1
                                plate_record = self.plate_by_vehicle_id.get(track_id)
                                pass_record = {
                                    "pass_number": self.count,
                                    "plate_number": plate_record["text"] if plate_record else "",
                                    "plate_status": "Read" if plate_record else "Not readable yet",
                                    "plate_confidence": plate_record["plate_confidence"] if plate_record else 0,
                                    "ocr_confidence": plate_record["ocr_confidence"] if plate_record else 0,
                                    "vehicle_type": vehicle_name,
                                    "speed_kmh": speed_by_vehicle_id.get(track_id),
                                    "seen_at": time.strftime("%H:%M:%S"),
                                    "_vehicle_track_id": track_id,
                                }
                                self.pass_log.insert(0, pass_record)
                                self.pass_by_vehicle_id[track_id] = pass_record
                            counted_ids.add(track_id)
                        last_y_by_id[track_id] = center_y
                        vehicle_draw.append((x1, y1, x2, y2, track_id, vehicle_name, confidence, speed_kmh))

                plate_draw = []
                run_plate_detection = frame_number % plate_detection_every == 1
                if run_plate_detection:
                    plate_result = plate_model.track(
                        frame,
                        persist=True,
                        tracker="bytetrack.yaml",
                        conf=0.25,
                        imgsz=640,
                        verbose=False,
                    )[0]
                    plate_boxes = plate_result.boxes
                    if plate_boxes is not None and len(plate_boxes) > 0:
                        coordinates = plate_boxes.xyxy.cpu().numpy().astype(int)
                        confidences = plate_boxes.conf.cpu().tolist()
                        track_ids = (
                            plate_boxes.id.int().cpu().tolist()
                            if plate_boxes.id is not None
                            else list(range(len(coordinates)))
                        )
                        for (x1, y1, x2, y2), track_id, plate_confidence in zip(
                            coordinates, track_ids, confidences
                        ):
                            x1, y1 = max(0, x1), max(0, y1)
                            x2, y2 = min(width, x2), min(height, y2)
                            plate_center_x = (x1 + x2) // 2
                            plate_center_y = (y1 + y2) // 2
                            containing_vehicles = [
                                (vehicle[4], (vehicle[2] - vehicle[0]) * (vehicle[3] - vehicle[1]))
                                for vehicle in vehicle_draw
                                if vehicle[0] <= plate_center_x <= vehicle[2]
                                and vehicle[1] <= plate_center_y <= vehicle[3]
                            ]
                            vehicle_track_id = (
                                min(containing_vehicles, key=lambda match: match[1])[0]
                                if containing_vehicles else None
                            )
                            cached = plate_ocr_cache.get(track_id)
                            should_read = (
                                cached is None
                                or frame_number - cached["last_seen"] > 90
                                or (
                                    cached["ocr_confidence"] < 0.35
                                    and frame_number - cached["last_ocr"] >= 12
                                )
                            )
                            if should_read:
                                text, ocr_confidence = read_plate(reader, frame[y1:y2, x1:x2])
                                plate_ocr_cache[track_id] = {
                                    "text": text,
                                    "ocr_confidence": ocr_confidence,
                                    "last_ocr": frame_number,
                                    "last_seen": frame_number,
                                }
                            else:
                                text = cached["text"]
                                ocr_confidence = cached["ocr_confidence"]
                                cached["last_seen"] = frame_number

                            if text and ocr_confidence >= 0.20:
                                self._record_plate(
                                    text, plate_confidence, ocr_confidence, vehicle_track_id
                                )
                                label = f"{text} · OCR {ocr_confidence:.2f}"
                            else:
                                label = "Plate detected · reading unclear"
                            plate_draw.append((x1, y1, x2, y2, label))

                with self.lock:
                    if run_plate_detection:
                        self.plates_in_frame = len(plate_draw)
                    total = self.count

                # Draw after OCR so boxes and labels do not contaminate plate crops.
                for x1, y1, x2, y2, track_id, name, confidence, speed_kmh in vehicle_draw:
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 210, 170), 2)
                    label = f"{name} {confidence:.2f} · ID {track_id}"
                    if speed_kmh is not None:
                        label += f" · {speed_kmh:.1f} km/h"
                    cv2.putText(
                        frame,
                        label,
                        (x1, max(y1 - 9, 20)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.55,
                        (0, 210, 170),
                        2,
                    )
                for x1, y1, x2, y2, label in plate_draw:
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (30, 165, 255), 2)
                    cv2.putText(
                        frame,
                        label,
                        (x1, min(y2 + 20, height - 6)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.55,
                        (30, 165, 255),
                        2,
                    )

                cv2.line(frame, (0, speed_upper_y), (width - 1, speed_upper_y), (255, 170, 55), 1)
                cv2.line(frame, (0, speed_lower_y), (width - 1, speed_lower_y), (255, 170, 55), 1)
                cv2.line(frame, (0, line_y), (width - 1, line_y), (35, 235, 155), 3)
                cv2.rectangle(frame, (10, 10), (500, 72), (18, 34, 40), -1)
                calibration_label = (
                    f"SPEED ZONE: {speed_distance_m:.1f} m"
                    if speed_distance_m is not None else "SPEED ZONE: set --speed-distance"
                )
                cv2.putText(frame, calibration_label, (21, 31), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 190, 90), 1)
                cv2.putText(
                    frame,
                    f"VEHICLE PASSES: {total}",
                    (21, 61),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.75,
                    (255, 255, 255),
                    2,
                )
                encoded, buffer = cv2.imencode(
                    ".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 82]
                )
                if encoded:
                    with self.lock:
                        self.latest_jpeg = buffer.tobytes()
                        self.state = "Tracking vehicles, estimating calibrated speeds, and reading plates"

                if not isinstance(self.source, int):
                    remaining = frame_interval - (time.monotonic() - frame_started)
                    if remaining > 0:
                        self.stop_event.wait(remaining)

        except Exception as exc:
            self._set_state("YOLO / OCR could not start", running=False, error=str(exc))
        finally:
            if cap is not None:
                cap.release()
            with self.lock:
                self.running = False


def make_handler(monitor):
    class DashboardHandler(BaseHTTPRequestHandler):
        server_version = "RoadWatch/1.0"

        def do_POST(self):
            if urlsplit(self.path).path != "/api/vehicle-reports":
                self.send_error(404, "Not found")
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if length < 1 or length > 8192:
                    raise ValueError("Invalid report request.")
                payload = json.loads(self.rfile.read(length))
                if not isinstance(payload, dict):
                    raise ValueError("Invalid report request.")
                report = monitor.submit_vehicle_report(
                    payload.get("vehicle_number"),
                    payload.get("location"),
                    payload.get("description"),
                )
            except (ValueError, TypeError, json.JSONDecodeError) as exc:
                self._send_json({"error": str(exc)}, 400)
                return
            except OSError:
                self._send_json({"error": "The report could not be saved on this computer."}, 500)
                return
            self._send_json({"reference": report["reference"], "status": report["status"]}, 201)

        def _send_json(self, payload, status=200):
            body = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            route = urlsplit(self.path).path
            if route == "/api/status":
                body = json.dumps(monitor.status()).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return

            if route == "/video_feed":
                self.send_response(200)
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                self.send_header("Cache-Control", "no-store, no-cache, must-revalidate")
                self.send_header("Connection", "close")
                self.end_headers()
                try:
                    first_frame_deadline = time.monotonic() + 60
                    while True:
                        frame, status = monitor.snapshot()
                        if frame:
                            self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\n")
                            self.wfile.write(f"Content-Length: {len(frame)}\r\n\r\n".encode())
                            self.wfile.write(frame + b"\r\n")
                            self.wfile.flush()
                            if not status["running"]:
                                time.sleep(0.5)
                                continue
                        elif status["error"] or time.monotonic() >= first_frame_deadline:
                            break
                        time.sleep(0.05)
                except (BrokenPipeError, ConnectionResetError):
                    pass
                return

            if route in ("/", "/index.html", "/weather.html"):
                page_name = "weather.html" if route == "/weather.html" else "index.html"
                page = PROJECT_DIR / page_name
                if page.exists():
                    body = page.read_bytes()
                    self.send_response(200)
                    self.send_header("Content-Type", "text/html; charset=utf-8")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                else:
                    self.send_error(404, f"Dashboard page {page_name} was not found")
                return

            self.send_error(404, "Not found")

        def log_message(self, fmt, *args):
            print("[dashboard] " + fmt % args)

    return DashboardHandler


def parse_source(value):
    if value.isdigit():
        return int(value)
    path = Path(value).expanduser()
    resolved = path if path.is_absolute() else PROJECT_DIR / path
    return str(resolved)


def main():
    parser = argparse.ArgumentParser(description="Run Road Watch with vehicle counting and plate OCR.")
    parser.add_argument("--source", default="video.mp4", help="Video path (default: video.mp4) or camera index, e.g. 0")
    parser.add_argument("--model", default=str(DEFAULT_VEHICLE_MODEL), help="Vehicle YOLO weights")
    parser.add_argument("--plate-model", default=str(DEFAULT_PLATE_MODEL), help="License-plate YOLO weights")
    parser.add_argument("--host", default="127.0.0.1", help="Local web host")
    parser.add_argument("--port", type=int, default=8000, help="Dashboard port")
    parser.add_argument("--line", type=float, default=0.62, help="Counting line position as a frame-height fraction")
    parser.add_argument("--speed-distance", type=float, help="Measured road distance in metres between the two blue speed lines (0.5–200); required to enable speed estimates")
    args = parser.parse_args()
    if args.speed_distance is not None and not 0.5 <= args.speed_distance <= 200:
        parser.error("--speed-distance must be between 0.5 and 200 metres")

    vehicle_model_path = Path(args.model).expanduser()
    if not vehicle_model_path.is_absolute():
        vehicle_model_path = PROJECT_DIR / vehicle_model_path
    plate_model_path = Path(args.plate_model).expanduser()
    if not plate_model_path.is_absolute():
        plate_model_path = PROJECT_DIR / plate_model_path

    monitor = VehicleMonitor(
        parse_source(args.source), vehicle_model_path, plate_model_path, args.line
    )
    if args.speed_distance is not None:
        monitor.configure_speed_distance(args.speed_distance)
    monitor.start()
    server = ThreadingHTTPServer((args.host, args.port), make_handler(monitor))
    print(f"Road Watch dashboard: http://{args.host}:{args.port}")
    print(f"Source: {args.source} | Vehicle model: {vehicle_model_path}")
    print(f"Plate model: {plate_model_path} | OCR: EasyOCR English (local)")
    print("Speed estimates: " + (f"calibrated with {args.speed_distance:g} m between blue lines" if args.speed_distance is not None else "disabled; pass --speed-distance with a measured road distance to enable"))
    print("Press Ctrl+C to stop.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("Stopping Road Watch…")
    finally:
        server.server_close()
        monitor.stop()


if __name__ == "__main__":
    main()
