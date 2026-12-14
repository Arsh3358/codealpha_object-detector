"""Real-time object detection and tracking (YOLOv8 + SORT).

Examples:
    python main.py --source 0                                  # webcam
    python main.py --source samples/traffic.mp4 --output outputs/result.mp4
    python main.py --source video.mp4 --classes person car --no-display
"""
from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

import cv2

from tracking_app.detector import YOLODetector
from tracking_app.sort import Sort
from tracking_app.visualizer import Visualizer

log = logging.getLogger("tracker")
WINDOW = "Object Detection & Tracking  (press q or Esc to quit)"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Real-time object detection and tracking with YOLOv8 + SORT")
    p.add_argument("--source", default="0", help="webcam index (0, 1, ...) or path to a video file")
    p.add_argument("--weights", default="yolov8n.pt", help="YOLO weights (yolov8n/s/m/l/x.pt)")
    p.add_argument("--conf", type=float, default=0.35, help="detection confidence threshold")
    p.add_argument("--iou", type=float, default=0.5, help="NMS IoU threshold for the detector")
    p.add_argument("--classes", nargs="*", help="only track these classes, e.g. --classes person car")
    p.add_argument("--imgsz", type=int, default=640, help="inference image size")
    p.add_argument("--device", default=None, help="'cpu', 'cuda:0' or 'mps' (default: auto)")
    p.add_argument("--max-age", type=int, default=20, help="frames to keep a lost track alive")
    p.add_argument("--min-hits", type=int, default=3, help="matches needed to confirm a track")
    p.add_argument("--track-iou", type=float, default=0.3, help="IoU threshold for track association")
    p.add_argument("--no-trails", action="store_true", help="disable motion trails")
    p.add_argument("--output", help="save the annotated video to this path (e.g. outputs/result.mp4)")
    p.add_argument("--no-display", action="store_true", help="run headless (no preview window)")
    return p.parse_args()


def open_source(source: str) -> cv2.VideoCapture:
    is_webcam = source.isdigit()
    if not is_webcam and not Path(source).is_file():
        sys.exit(f"Error: video file not found: {source}")
    cap = cv2.VideoCapture(int(source) if is_webcam else source)
    if not cap.isOpened():
        sys.exit(f"Error: cannot open video source '{source}'")
    return cap


def run(args: argparse.Namespace) -> None:
    cap = open_source(args.source)
    width, height = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) if not args.source.isdigit() else 0

    log.info("Loading model %s ...", args.weights)
    detector = YOLODetector(args.weights, args.conf, args.iou, args.classes, args.device, args.imgsz)
    tracker = Sort(args.max_age, args.min_hits, args.track_iou)
    viz = Visualizer(detector.names, show_trails=not args.no_trails)

    writer = None
    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        writer = cv2.VideoWriter(args.output, cv2.VideoWriter_fourcc(*"mp4v"), src_fps, (width, height))

    display = not args.no_display
    fps, frame_idx = 0.0, 0
    log.info("Processing %dx%d source. Press 'q' to stop.", width, height)

    try:
        while True:
            start = time.perf_counter()
            ok, frame = cap.read()
            if not ok:
                break

            tracks = tracker.update(detector.detect(frame))
            frame = viz.annotate(frame, tracks, fps)

            if writer:
                writer.write(frame)
            if display:
                try:
                    cv2.imshow(WINDOW, frame)
                    if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                        break
                except cv2.error:
                    log.warning("No display available - continuing headless.")
                    display = False

            frame_idx += 1
            fps = 0.9 * fps + 0.1 * (1.0 / max(time.perf_counter() - start, 1e-6)) if fps else \
                1.0 / max(time.perf_counter() - start, 1e-6)
            if not display and frame_idx % 30 == 0:
                log.info("Frame %d%s | %.1f FPS", frame_idx, f"/{total}" if total > 0 else "", fps)
    except KeyboardInterrupt:
        log.info("Interrupted by user.")
    finally:
        cap.release()
        if writer:
            writer.release()
            log.info("Saved annotated video to %s", args.output)
        cv2.destroyAllWindows()

    log.info("Done. %d frames processed.", frame_idx)
    for name, ids in sorted(viz.unique_ids.items()):
        log.info("  Unique %s tracked: %d", name, len(ids))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s",
                        datefmt="%H:%M:%S")
    run(parse_args())
