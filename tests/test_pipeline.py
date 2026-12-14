"""End-to-end test of main.run() using a lightweight fake detector (no YOLO / GPU needed)."""
import argparse

import cv2
import numpy as np

import main


class FakeDetector:
    """Detects bright rectangles with OpenCV contours, mimicking YOLODetector's output format."""
    names = {0: "object"}

    def __init__(self, *args, **kwargs):
        pass

    def detect(self, frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        _, mask = cv2.threshold(gray, 200, 255, cv2.THRESH_BINARY)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        boxes = [[x, y, x + w, y + h, 0.9, 0] for x, y, w, h in map(cv2.boundingRect, contours) if w * h > 100]
        return np.array(boxes, dtype=float).reshape(-1, 6)


def make_video(path, frames=40):
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 20, (320, 240))
    for i in range(frames):
        frame = np.zeros((240, 320, 3), dtype=np.uint8)
        cv2.rectangle(frame, (10 + 5 * i, 40), (50 + 5 * i, 100), (255, 255, 255), -1)       # moves right
        cv2.rectangle(frame, (280 - 4 * i, 150), (310 - 4 * i, 210), (255, 255, 255), -1)    # moves left
        writer.write(frame)
    writer.release()


def test_full_pipeline_writes_annotated_video(tmp_path, monkeypatch):
    src, out = tmp_path / "in.mp4", tmp_path / "out.mp4"
    make_video(src)
    monkeypatch.setattr(main, "YOLODetector", FakeDetector)
    args = argparse.Namespace(
        source=str(src), weights="fake.pt", conf=0.3, iou=0.5, classes=None, imgsz=320, device=None,
        max_age=10, min_hits=2, track_iou=0.3, no_trails=False, output=str(out), no_display=True,
    )
    main.run(args)
    cap = cv2.VideoCapture(str(out))
    assert cap.isOpened() and int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) >= 30
