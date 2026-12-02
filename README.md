# Road Watch vehicle and plate demo

This local demo combines OpenCV video, an Ultralytics YOLO vehicle tracker, a YOLO license-plate detector, and EasyOCR.

## Run

```bash
cd "/Users/apple/Documents/vehicle control system"
source .venv/bin/activate
python -m pip install -r requirements.txt
python vehicle.py
```

For speed estimates, use `--speed-distance` instead of the plain `python vehicle.py` command. Replace `10` with the measured road distance between the two blue lines for your camera view:

```bash
python vehicle.py --speed-distance 10
```

Open `http://127.0.0.1:8000`. The default input is the included `/Users/apple/Downloads/2103099-uhd_3840_2160_30fps.mp4`. To use the Mac's default camera instead:

```bash
python vehicle.py --source 0
```

macOS may ask for camera access. Use `python vehicle.py --help` to see the input, model, count-line, and port options.

## What it does

- Counts tracked cars, motorcycles, buses, and trucks when they cross the green line.
- Detects number-plate regions with `models/alpr_26n.pt` and attempts to read characters with EasyOCR.
- Streams the annotated image to the local dashboard at `/video_feed` and count/read data at `/api/status`.
- Estimates average and per-pass vehicle speed when the measured road distance between the blue speed lines is supplied with `--speed-distance`. Speed values are approximate and depend on camera angle and tracker quality.
- Adds a light-blue glass vehicle bubble to the left workspace sidebar; its decorative animation respects reduced-motion settings.
- Shows an interactive Europe map with public traffic-camera locations from OpenEye; selecting a marker opens an embeddable image when the publisher allows it, otherwise it links to the camera source. The map uses OpenStreetMap tiles. Camera positions are fixed locations, not moving vehicles, and image availability depends on each operator.
- Keeps plate reads in memory for the current run only; it does not write recognized plate text to disk.
- Saves vehicle reports submitted through the dashboard to `vehicle_reports.json` on this computer for local review; it does not send email or text notifications.
- Downloads plate detector weights if the bundled model is missing. EasyOCR stores its English OCR weights in `models/easyocr`.

Plate recognition is best-effort. Small, blurred, angled, reflective, or unfamiliar plate formats can be missed or misread. The included detector's model card does not validate results for every region or camera, so review detections against your own footage.

## Model licensing

The included Ultralytics package and YOLO plate checkpoint are distributed under AGPL-3.0. Check those terms before redistributing or deploying this project.
