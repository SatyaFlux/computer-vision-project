"""Module 7: Real-Time Object Tracking (Kalman Filter + IoU/Centroid Multi-Object Tracker + trajectories)."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment


@dataclass
class TrackState:
    """State for an individual tracked object including Kalman filter and trajectory history."""

    track_id: int
    label: str
    bbox_xyxy: list[int]
    confidence: float
    kalman: cv2.KalmanFilter
    hits: int = 1
    age: int = 1
    time_since_update: int = 0
    velocity: tuple[float, float] = (0.0, 0.0)
    history: deque[tuple[int, int]] = field(default_factory=lambda: deque(maxlen=32))


def _create_kalman(cx: float, cy: float) -> cv2.KalmanFilter:
    kf = cv2.KalmanFilter(4, 2)
    kf.transitionMatrix = np.array(
        [
            [1, 0, 1, 0],
            [0, 1, 0, 1],
            [0, 0, 1, 0],
            [0, 0, 0, 1],
        ],
        dtype=np.float32,
    )
    kf.measurementMatrix = np.array(
        [
            [1, 0, 0, 0],
            [0, 1, 0, 0],
        ],
        dtype=np.float32,
    )
    kf.processNoiseCov = np.eye(4, dtype=np.float32) * 0.03
    kf.measurementNoiseCov = np.eye(2, dtype=np.float32) * 0.5
    kf.errorCovPost = np.eye(4, dtype=np.float32)
    kf.statePost = np.array([[cx], [cy], [0.0], [0.0]], dtype=np.float32)
    return kf


def _iou(box_a: list[int], box_b: list[int]) -> float:
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
    inter = float(iw * ih)
    if inter <= 0.0:
        return 0.0
    area_a = float(max(1, (ax2 - ax1) * (ay2 - ay1)))
    area_b = float(max(1, (bx2 - bx1) * (by2 - by1)))
    return inter / (area_a + area_b - inter)


class MultiObjectTracker:
    """Kalman-smoothed Hungarian IoU + centroid multi-object tracker."""

    def __init__(self, max_age: int = 12, dist_threshold: float = 95.0) -> None:
        self.max_age = max_age
        self.dist_threshold = dist_threshold
        self._next_id = 1
        self._tracks: dict[int, TrackState] = {}

    def reset(self) -> None:
        """Clear all active tracks and reset ID counter."""
        self._tracks.clear()
        self._next_id = 1

    def update(
        self,
        frame: np.ndarray,
        detections: list[dict[str, Any]],
        draw: bool = True,
    ) -> tuple[np.ndarray, list[dict[str, Any]]]:
        """Predict existing tracks, match new detections via Hungarian assignment, and draw trajectories."""
        annotated = frame.copy()

        # Predict step for all existing tracks
        for trk in self._tracks.values():
            pred = trk.kalman.predict()
            px, py = float(pred[0, 0]), float(pred[1, 0])
            x1, y1, x2, y2 = trk.bbox_xyxy
            w, h = x2 - x1, y2 - y1
            trk.bbox_xyxy = [int(px - w / 2), int(py - h / 2), int(px + w / 2), int(py + h / 2)]
            trk.age += 1
            trk.time_since_update += 1

        track_ids = list(self._tracks.keys())
        matched_tracks: set[int] = set()
        matched_dets: set[int] = set()

        if track_ids and detections:
            cost_matrix = np.full((len(track_ids), len(detections)), 1e6, dtype=np.float32)
            for r, tid in enumerate(track_ids):
                trk = self._tracks[tid]
                tcx = (trk.bbox_xyxy[0] + trk.bbox_xyxy[2]) / 2.0
                tcy = (trk.bbox_xyxy[1] + trk.bbox_xyxy[3]) / 2.0
                for c, det in enumerate(detections):
                    dx1, dy1, dx2, dy2 = det["bbox_xyxy"]
                    dcx, dcy = (dx1 + dx2) / 2.0, (dy1 + dy2) / 2.0
                    dist = float(np.hypot(tcx - dcx, tcy - dcy))
                    iou_val = _iou(trk.bbox_xyxy, det["bbox_xyxy"])
                    if dist <= self.dist_threshold or iou_val >= 0.15:
                        cost_matrix[r, c] = dist * (1.0 - 0.5 * iou_val)

            row_ind, col_ind = linear_sum_assignment(cost_matrix)
            for r, c in zip(row_ind, col_ind):
                if cost_matrix[r, c] < 1e5:
                    tid = track_ids[r]
                    det = detections[c]
                    trk = self._tracks[tid]
                    x1, y1, x2, y2 = det["bbox_xyxy"]
                    cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
                    meas = np.array([[np.float32(cx)], [np.float32(cy)]])
                    corrected = trk.kalman.correct(meas)
                    vx, vy = float(corrected[2, 0]), float(corrected[3, 0])

                    trk.bbox_xyxy = [int(x1), int(y1), int(x2), int(y2)]
                    trk.label = det["label"]
                    trk.confidence = det["confidence"]
                    trk.hits += 1
                    trk.time_since_update = 0
                    trk.velocity = (round(vx, 2), round(vy, 2))
                    trk.history.append((int(cx), int(cy)))

                    matched_tracks.add(tid)
                    matched_dets.add(c)

        # Register unmatched detections as new tracks
        for idx, det in enumerate(detections):
            if idx in matched_dets:
                continue
            x1, y1, x2, y2 = det["bbox_xyxy"]
            cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
            tid = self._next_id
            self._next_id += 1
            trk = TrackState(
                track_id=tid,
                label=det["label"],
                bbox_xyxy=[int(x1), int(y1), int(x2), int(y2)],
                confidence=det["confidence"],
                kalman=_create_kalman(cx, cy),
            )
            trk.history.append((int(cx), int(cy)))
            self._tracks[tid] = trk

        # Prune stale tracks
        stale_ids = [tid for tid, trk in self._tracks.items() if trk.time_since_update > self.max_age]
        for tid in stale_ids:
            del self._tracks[tid]

        active_tracks: list[dict[str, Any]] = []
        for tid, trk in self._tracks.items():
            if trk.time_since_update > 2:
                continue
            speed = round(float(np.hypot(trk.velocity[0], trk.velocity[1])), 2)
            active_tracks.append(
                {
                    "track_id": tid,
                    "label": trk.label,
                    "confidence": trk.confidence,
                    "bbox_xyxy": trk.bbox_xyxy,
                    "speed_px_per_frame": speed,
                    "hits": trk.hits,
                    "trail": list(trk.history),
                }
            )
            if draw:
                pts = list(trk.history)
                for i in range(1, len(pts)):
                    cv2.line(annotated, pts[i - 1], pts[i], (0, 255, 255), 2, cv2.LINE_AA)
                x1, y1, x2, y2 = trk.bbox_xyxy
                cv2.putText(
                    annotated,
                    f"ID:{tid} {trk.label} ({speed:.1f}px/f)",
                    (x1, min(annotated.shape[0] - 8, y2 + 16)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.45,
                    (0, 255, 255),
                    1,
                    cv2.LINE_AA,
                )

        return annotated, active_tracks
