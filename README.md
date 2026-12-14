# 🎯 Real-Time Object Detection & Tracking

Detects objects with a pre-trained **YOLOv8** model and tracks them across frames with a
**SORT** tracker (Kalman filter + Hungarian algorithm) implemented from scratch.
Each object gets a persistent ID, a bounding box, a label and a motion trail, shown live.
Built for the CodeAlpha Artificial Intelligence Internship (Task 4).

## Features
- Webcam or video-file input (OpenCV)
- YOLOv8 detection (nano → extra-large models) with optional class filtering
- Custom **SORT** implementation: Kalman motion prediction, IoU matching, track lifecycle management
- Class-aware association, so a person track never jumps to a car
- Live overlay with labels, track IDs, confidence, motion trails, FPS and per-class unique counts
- Save the annotated result as an `.mp4`, or run headless on servers and Colab
- Unit tests for the tracker, the visualizer and the end-to-end pipeline

## Pipeline
```
Video frame ──► YOLOv8 detector ──► detections [x1,y1,x2,y2,conf,cls]
                                          │
                                          ▼
                      SORT tracker (Kalman predict → IoU + Hungarian match → update)
                                          │
                                          ▼
              tracks [x1,y1,x2,y2,id,cls,conf] ──► Visualizer ──► screen / .mp4
```

## Project Structure
```
object-tracking/
├── main.py                  # CLI entry point and processing loop
├── tracking_app/
│   ├── detector.py          # YOLOv8 wrapper
│   ├── sort.py              # SORT tracker (Kalman filter + Hungarian algorithm)
│   └── visualizer.py        # boxes, labels, trails, HUD
├── tests/                   # pytest suite
├── samples/                 # put your test videos here
├── outputs/                 # annotated videos are saved here
└── requirements.txt
```

## Setup
```bash
python -m venv venv
venv\Scripts\activate            # Windows  (Linux/Mac: source venv/bin/activate)
pip install -r requirements.txt
```
YOLO weights (`yolov8n.pt`, about 6 MB) download automatically on the first run.

## Usage
```bash
# Webcam
python main.py --source 0

# Video file, saving the result
python main.py --source samples/traffic.mp4 --output outputs/result.mp4

# Track only people and cars, without a preview window
python main.py --source samples/traffic.mp4 --classes person car --no-display --output outputs/out.mp4

# Higher accuracy (slower)
python main.py --source samples/street.mp4 --weights yolov8s.pt --imgsz 960
```
Press **q** or **Esc** to quit the preview window.

### Options
| Flag | Default | Description |
|---|---|---|
| `--source` | `0` | Webcam index or video path |
| `--weights` | `yolov8n.pt` | `yolov8n/s/m/l/x.pt` (bigger = more accurate, slower) |
| `--conf` | `0.35` | Detection confidence threshold |
| `--classes` | all | Class names or IDs to track, e.g. `person car` |
| `--max-age` | `20` | Frames a lost track survives (raise for long occlusions) |
| `--min-hits` | `3` | Consecutive detections needed to confirm a track (raise to cut false IDs) |
| `--track-iou` | `0.3` | Minimum IoU for matching a detection to a track |
| `--device` | auto | `cpu`, `cuda:0`, `mps` |
| `--no-trails` | off | Disable motion trails |
| `--output` | none | Save annotated video |
| `--no-display` | off | Run headless |

## How SORT Works
1. **Predict:** every track's Kalman filter (state: centre, area, aspect ratio and their velocities)
   predicts where its box will be in the new frame.
2. **Associate:** an IoU matrix between detections and predictions is solved with the Hungarian algorithm.
   Matches below the IoU threshold, or between different classes, are rejected.
3. **Update:** matched tracks correct their Kalman state, and unmatched detections start new tracks.
4. **Retire:** tracks unmatched for more than `max-age` frames are deleted.

SORT uses motion only, so it is fast, but IDs can swap after long occlusions. Upgrading to
**DeepSORT** (adding appearance features) or **ByteTrack** is a natural next step.

## Testing
```bash
pytest -q
```
The end-to-end test uses a lightweight fake detector, so no GPU or model download is needed.

## Troubleshooting
- **Low FPS on CPU:** use `yolov8n.pt`, lower `--imgsz` (e.g. 480) or filter with `--classes`.
- **Webcam doesn't open:** try `--source 1`, and close other apps using the camera.
- **No preview window (server or Colab):** add `--no-display --output outputs/result.mp4`.
- **ID switches:** raise `--max-age`, lower `--track-iou`, or use a larger YOLO model.

## Future Improvements
- DeepSORT / ByteTrack with appearance re-identification
- Line-crossing counters and speed estimation
- Streamlit upload interface

## Author
Arshdeep Singh · CodeAlpha AI Intern
