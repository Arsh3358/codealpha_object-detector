"""Drawing utilities: bounding boxes, ID labels, motion trails and an on-screen HUD."""
from __future__ import annotations

import colorsys
from collections import defaultdict, deque

import cv2
import numpy as np


def color_for_id(track_id: int) -> tuple[int, int, int]:
    """Deterministic, visually distinct BGR colour for each track ID."""
    hue = (track_id * 0.618033988749895) % 1.0  # golden-ratio hue spacing
    r, g, b = colorsys.hsv_to_rgb(hue, 0.75, 0.95)
    return int(b * 255), int(g * 255), int(r * 255)


class Visualizer:
    def __init__(self, names: dict[int, str], trail_length: int = 30, show_trails: bool = True):
        self.names = names
        self.show_trails = show_trails
        self.trails: dict[int, deque] = defaultdict(lambda: deque(maxlen=trail_length))
        self.unique_ids: dict[str, set[int]] = defaultdict(set)  # class name -> IDs ever seen

    def annotate(self, frame: np.ndarray, tracks: np.ndarray, fps: float = 0.0) -> np.ndarray:
        h, w = frame.shape[:2]
        scale = max(0.5, min(w, h) / 1000)
        thickness = max(1, int(round(2 * scale)))

        for x1, y1, x2, y2, tid, cid, score in tracks:
            tid, cid = int(tid), int(cid)
            name = self.names.get(cid, str(cid))
            self.unique_ids[name].add(tid)
            color = color_for_id(tid)
            p1, p2 = (int(x1), int(y1)), (int(x2), int(y2))

            cv2.rectangle(frame, p1, p2, color, thickness)
            label = f"{name} #{tid} {score:.0%}"
            (tw, th), base = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5 * scale + 0.2, 1)
            top = max(p1[1] - th - base - 4, 0)
            cv2.rectangle(frame, (p1[0], top), (p1[0] + tw + 6, top + th + base + 4), color, -1)
            cv2.putText(frame, label, (p1[0] + 3, top + th + 1), cv2.FONT_HERSHEY_SIMPLEX,
                        0.5 * scale + 0.2, (255, 255, 255), 1, cv2.LINE_AA)

            if self.show_trails:
                self.trails[tid].append((int((x1 + x2) / 2), int(y2)))  # bottom-centre point
                pts = np.array(self.trails[tid], dtype=np.int32)
                if len(pts) > 1:
                    cv2.polylines(frame, [pts], False, color, thickness)

        self._draw_hud(frame, len(tracks), fps, scale)
        return frame

    def _draw_hud(self, frame: np.ndarray, active: int, fps: float, scale: float) -> None:
        lines = [f"FPS: {fps:.1f}", f"Active objects: {active}"]
        lines += [f"Total {name}: {len(ids)}" for name, ids in sorted(self.unique_ids.items())]
        font_scale = 0.55 * scale + 0.15
        line_h = int(24 * scale + 4)
        box_w = max(cv2.getTextSize(t, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 1)[0][0] for t in lines) + 16
        overlay = frame.copy()
        cv2.rectangle(overlay, (6, 6), (6 + box_w, 12 + line_h * len(lines)), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.55, frame, 0.45, 0, frame)
        for i, text in enumerate(lines):
            cv2.putText(frame, text, (14, 6 + line_h * (i + 1) - 4), cv2.FONT_HERSHEY_SIMPLEX,
                        font_scale, (255, 255, 255), 1, cv2.LINE_AA)
