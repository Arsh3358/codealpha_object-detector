"""SORT: Simple Online and Realtime Tracking (Bewley et al., 2016).

A from-scratch implementation using only NumPy and SciPy.

Each tracked object owns a constant-velocity Kalman filter over the state
    [cx, cy, s, r, vx, vy, vs]
(centre x/y, bounding-box area ``s``, aspect ratio ``r`` and their velocities).
Every frame:
    1. predict each track's new location with its Kalman filter,
    2. match detections to predictions by IoU using the Hungarian algorithm,
    3. update matched tracks, create tracks for unmatched detections,
    4. delete tracks that have not been matched for ``max_age`` frames.

Input detections : ndarray (N, 6) -> [x1, y1, x2, y2, score, class_id]
Output tracks    : ndarray (M, 7) -> [x1, y1, x2, y2, track_id, class_id, score]
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import linear_sum_assignment


# --------------------------------------------------------------------------- #
# Geometry helpers
# --------------------------------------------------------------------------- #
def iou_batch(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    """Pairwise IoU between two sets of [x1, y1, x2, y2] boxes -> (len(a), len(b))."""
    a = np.asarray(boxes_a, dtype=float).reshape(-1, 4)[:, None, :]
    b = np.asarray(boxes_b, dtype=float).reshape(-1, 4)[None, :, :]
    inter_w = np.maximum(0.0, np.minimum(a[..., 2], b[..., 2]) - np.maximum(a[..., 0], b[..., 0]))
    inter_h = np.maximum(0.0, np.minimum(a[..., 3], b[..., 3]) - np.maximum(a[..., 1], b[..., 1]))
    inter = inter_w * inter_h
    area_a = (a[..., 2] - a[..., 0]) * (a[..., 3] - a[..., 1])
    area_b = (b[..., 2] - b[..., 0]) * (b[..., 3] - b[..., 1])
    return inter / (area_a + area_b - inter + 1e-9)


def bbox_to_z(bbox: np.ndarray) -> np.ndarray:
    """[x1, y1, x2, y2] -> measurement column vector [cx, cy, area, aspect_ratio]."""
    w, h = bbox[2] - bbox[0], bbox[3] - bbox[1]
    return np.array([bbox[0] + w / 2.0, bbox[1] + h / 2.0, w * h, w / max(h, 1e-6)]).reshape(4, 1)


def state_to_bbox(x: np.ndarray) -> np.ndarray:
    """Kalman state -> [x1, y1, x2, y2]."""
    cx, cy, s, r = float(x[0, 0]), float(x[1, 0]), float(x[2, 0]), float(x[3, 0])
    w = np.sqrt(max(s * r, 0.0))
    h = s / w if w > 0 else 0.0
    return np.array([cx - w / 2.0, cy - h / 2.0, cx + w / 2.0, cy + h / 2.0])


# --------------------------------------------------------------------------- #
# Single-object track
# --------------------------------------------------------------------------- #
class KalmanBoxTracker:
    """Tracks one bounding box with a constant-velocity Kalman filter."""

    def __init__(self, bbox: np.ndarray, cls_id: int, score: float, track_id: int):
        self.id = track_id
        self.cls_id = int(cls_id)
        self.score = float(score)

        # State transition (constant velocity) and measurement matrices.
        self.F = np.eye(7)
        self.F[0, 4] = self.F[1, 5] = self.F[2, 6] = 1.0
        self.H = np.zeros((4, 7))
        self.H[:4, :4] = np.eye(4)

        # Noise covariances (values from the reference SORT implementation).
        self.R = np.eye(4)
        self.R[2:, 2:] *= 10.0
        self.P = np.eye(7)
        self.P[4:, 4:] *= 1000.0  # high uncertainty for unobserved initial velocities
        self.P *= 10.0
        self.Q = np.eye(7)
        self.Q[-1, -1] *= 0.01
        self.Q[4:, 4:] *= 0.01

        self.x = np.zeros((7, 1))
        self.x[:4] = bbox_to_z(bbox)

        self.time_since_update = 0
        self.hits = 1          # the detection that created the track counts as the first hit
        self.hit_streak = 1
        self.age = 0

    def predict(self) -> np.ndarray:
        if self.x[6, 0] + self.x[2, 0] <= 0:  # prevent negative area
            self.x[6, 0] = 0.0
        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + self.Q
        self.age += 1
        if self.time_since_update > 0:
            self.hit_streak = 0
        self.time_since_update += 1
        return state_to_bbox(self.x)

    def update(self, bbox: np.ndarray, cls_id: int, score: float) -> None:
        self.time_since_update = 0
        self.hits += 1
        self.hit_streak += 1
        self.cls_id = int(cls_id)
        self.score = float(score)

        z = bbox_to_z(bbox)
        y = z - self.H @ self.x
        S = self.H @ self.P @ self.H.T + self.R
        K = self.P @ self.H.T @ np.linalg.inv(S)
        self.x = self.x + K @ y
        self.P = (np.eye(7) - K @ self.H) @ self.P

    @property
    def bbox(self) -> np.ndarray:
        return state_to_bbox(self.x)


# --------------------------------------------------------------------------- #
# Multi-object tracker
# --------------------------------------------------------------------------- #
def associate(
    det_boxes: np.ndarray,
    trk_boxes: np.ndarray,
    iou_threshold: float,
    det_cls: np.ndarray | None = None,
    trk_cls: np.ndarray | None = None,
) -> tuple[list[tuple[int, int]], list[int], list[int]]:
    """Match detections to tracks. Returns (matches, unmatched_dets, unmatched_trks)."""
    if len(trk_boxes) == 0:
        return [], list(range(len(det_boxes))), []
    if len(det_boxes) == 0:
        return [], [], list(range(len(trk_boxes)))

    iou = iou_batch(det_boxes, trk_boxes)
    if det_cls is not None and trk_cls is not None:  # never match across classes
        iou[det_cls[:, None] != trk_cls[None, :]] = 0.0

    rows, cols = linear_sum_assignment(-iou)  # maximise total IoU
    matches = [(r, c) for r, c in zip(rows, cols) if iou[r, c] >= iou_threshold]
    matched_d = {m[0] for m in matches}
    matched_t = {m[1] for m in matches}
    unmatched_d = [d for d in range(len(det_boxes)) if d not in matched_d]
    unmatched_t = [t for t in range(len(trk_boxes)) if t not in matched_t]
    return matches, unmatched_d, unmatched_t


class Sort:
    """Multi-object tracker.

    Args:
        max_age: frames a track survives without a matching detection.
        min_hits: consecutive matches required before a track is reported.
        iou_threshold: minimum IoU for a detection-track match.
        class_aware: if True, detections only match tracks of the same class.
    """

    def __init__(self, max_age: int = 20, min_hits: int = 3,
                 iou_threshold: float = 0.3, class_aware: bool = True):
        self.max_age = max_age
        self.min_hits = min_hits
        self.iou_threshold = iou_threshold
        self.class_aware = class_aware
        self.trackers: list[KalmanBoxTracker] = []
        self.frame_count = 0
        self._next_id = 1

    def reset(self) -> None:
        self.trackers.clear()
        self.frame_count = 0
        self._next_id = 1

    def update(self, detections: np.ndarray | None = None) -> np.ndarray:
        """Advance one frame. Call once per frame, even when there are no detections."""
        self.frame_count += 1
        dets = (np.empty((0, 6)) if detections is None or len(detections) == 0
                else np.asarray(detections, dtype=float).reshape(-1, 6))

        # 1. Predict
        alive, predictions = [], []
        for trk in self.trackers:
            box = trk.predict()
            if np.all(np.isfinite(box)):
                alive.append(trk)
                predictions.append(box)
        self.trackers = alive
        preds = np.array(predictions).reshape(-1, 4)

        # 2. Associate
        trk_cls = np.array([t.cls_id for t in self.trackers])
        matches, unmatched_dets, _ = associate(
            dets[:, :4], preds, self.iou_threshold,
            dets[:, 5].astype(int) if self.class_aware else None,
            trk_cls if self.class_aware else None,
        )

        # 3. Update matched, spawn new
        for d, t in matches:
            self.trackers[t].update(dets[d, :4], dets[d, 5], dets[d, 4])
        for d in unmatched_dets:
            self.trackers.append(KalmanBoxTracker(dets[d, :4], dets[d, 5], dets[d, 4], self._next_id))
            self._next_id += 1

        # 4. Report confirmed tracks, drop dead ones
        results = []
        for trk in self.trackers:
            confirmed = trk.hit_streak >= self.min_hits or self.frame_count <= self.min_hits
            if trk.time_since_update < 1 and confirmed:
                results.append([*trk.bbox, trk.id, trk.cls_id, trk.score])
        self.trackers = [t for t in self.trackers if t.time_since_update <= self.max_age]

        return np.array(results, dtype=float).reshape(-1, 7)
