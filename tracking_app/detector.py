"""YOLOv8 detector wrapper (Ultralytics)."""
from __future__ import annotations

import numpy as np


class YOLODetector:
    """Runs a pre-trained YOLO model and returns detections in SORT format."""

    def __init__(self, weights: str = "yolov8n.pt", conf: float = 0.35, iou: float = 0.5,
                 classes: list[str] | None = None, device: str | None = None, imgsz: int = 640):
        from ultralytics import YOLO  # imported lazily so the tracker can be used/tested without it

        self.model = YOLO(weights)  # weights are downloaded automatically on first use
        self.conf = conf
        self.iou = iou
        self.imgsz = imgsz
        self.device = device
        self.names: dict[int, str] = self.model.names
        self.class_ids = self._resolve_classes(classes)

    def _resolve_classes(self, classes: list[str] | None) -> list[int] | None:
        """Accept class names ('person') or numeric ids ('0') and return a list of ids."""
        if not classes:
            return None
        name_to_id = {name.lower(): idx for idx, name in self.names.items()}
        ids = []
        for c in classes:
            if c.isdigit():
                ids.append(int(c))
            elif c.lower() in name_to_id:
                ids.append(name_to_id[c.lower()])
            else:
                raise ValueError(f"Unknown class '{c}'. Available: {', '.join(name_to_id)}")
        return ids

    def detect(self, frame: np.ndarray) -> np.ndarray:
        """Return an (N, 6) array: [x1, y1, x2, y2, confidence, class_id]."""
        result = self.model.predict(
            frame, conf=self.conf, iou=self.iou, classes=self.class_ids,
            imgsz=self.imgsz, device=self.device, verbose=False,
        )[0]
        boxes = result.boxes
        if boxes is None or len(boxes) == 0:
            return np.empty((0, 6))
        return np.hstack([
            boxes.xyxy.cpu().numpy(),
            boxes.conf.cpu().numpy().reshape(-1, 1),
            boxes.cls.cpu().numpy().reshape(-1, 1),
        ])
