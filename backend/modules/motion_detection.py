"""Module 6: Motion Detection (MOG2/KNN Background Subtraction & Farneback/Lucas-Kanade Optical Flow)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np


@dataclass
class MotionDetectionResult:
    """Container for foreground mask, optical flow heatmap, overlay frame, and motion metrics."""

    annotated_frame: np.ndarray
    foreground_mask: np.ndarray
    optical_flow_map: np.ndarray
    motion_regions: list[dict[str, Any]]
    motion_score: float
    mean_flow_magnitude: float
    motion_detected: bool
    stats: dict[str, Any]


class MotionDetector:
    """Stateful motion analyzer combining Background Subtraction and Dense/Sparse Optical Flow."""

    def __init__(self, bg_method: str = "MOG2", motion_threshold_percent: float = 1.2) -> None:
        self.bg_method = bg_method.upper()
        self.motion_threshold_percent = motion_threshold_percent
        self._bg_subtractor = self._create_subtractor(self.bg_method)
        self._prev_gray: np.ndarray | None = None
        self._prev_pts: np.ndarray | None = None
        self._frame_idx = 0

    @staticmethod
    def _create_subtractor(method: str) -> cv2.BackgroundSubtractor:
        if method == "KNN":
            return cv2.createBackgroundSubtractorKNN(history=300, dist2Threshold=400.0, detectShadows=True)
        return cv2.createBackgroundSubtractorMOG2(history=300, varThreshold=28, detectShadows=True)

    def reset(self, bg_method: str | None = None) -> None:
        """Reset temporal background model and optical flow state."""
        if bg_method:
            self.bg_method = bg_method.upper()
        self._bg_subtractor = self._create_subtractor(self.bg_method)
        self._prev_gray = None
        self._prev_pts = None
        self._frame_idx = 0

    def detect(
        self,
        frame: np.ndarray,
        enable_optical_flow: bool = True,
        min_contour_area: int = 400,
        draw: bool = True,
    ) -> MotionDetectionResult:
        """Analyze motion in a video frame using background subtraction and optical flow."""
        self._frame_idx += 1
        annotated = frame.copy()
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame.copy()
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)

        # 1. Background Subtraction (remove shadow gray=127, keep foreground=255)
        raw_fg = self._bg_subtractor.apply(blurred)
        _, fg_mask = cv2.threshold(raw_fg, 200, 255, cv2.THRESH_BINARY)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_OPEN, kernel, iterations=1)
        fg_mask = cv2.dilate(fg_mask, kernel, iterations=2)

        contours, _ = cv2.findContours(fg_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        motion_regions: list[dict[str, Any]] = []
        for cnt in contours:
            area = float(cv2.contourArea(cnt))
            if area < min_contour_area:
                continue
            x, y, w, h = cv2.boundingRect(cnt)
            motion_regions.append({"bbox": [int(x), int(y), int(w), int(h)], "area": round(area, 1)})
            if draw:
                cv2.rectangle(annotated, (x, y), (x + w, y + h), (0, 140, 255), 2)
                cv2.putText(
                    annotated,
                    "MOTION",
                    (x, max(16, y - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.45,
                    (0, 140, 255),
                    1,
                    cv2.LINE_AA,
                )

        motion_score = float(np.count_nonzero(fg_mask)) / float(fg_mask.size) * 100.0

        # 2. Optical Flow (Farneback dense heatmap + Lucas-Kanade sparse vector arrows)
        flow_map = np.zeros((frame.shape[0], frame.shape[1], 3), dtype=np.uint8)
        mean_flow_mag = 0.0

        if enable_optical_flow and self._prev_gray is not None and self._prev_gray.shape == gray.shape:
            # Farneback dense optical flow on half-resolution for fast real-time speed
            small_prev = cv2.resize(self._prev_gray, (320, 240))
            small_curr = cv2.resize(gray, (320, 240))
            flow = cv2.calcOpticalFlowFarneback(
                small_prev,
                small_curr,
                None,
                pyr_scale=0.5,
                levels=3,
                winsize=15,
                iterations=3,
                poly_n=5,
                poly_sigma=1.2,
                flags=0,
            )
            mag, ang = cv2.cartToPolar(flow[..., 0], flow[..., 1])
            mean_flow_mag = float(np.mean(mag))

            hsv = np.zeros((240, 320, 3), dtype=np.uint8)
            hsv[..., 0] = np.uint8(ang * 180 / np.pi / 2)
            hsv[..., 1] = 255
            hsv[..., 2] = np.uint8(np.clip(mag * 28.0, 0, 255))
            flow_bgr = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
            flow_map = cv2.resize(flow_bgr, (frame.shape[1], frame.shape[0]), interpolation=cv2.INTER_LINEAR)

            # Lucas-Kanade sparse optical flow arrows
            if self._prev_pts is None or len(self._prev_pts) < 15 or self._frame_idx % 10 == 0:
                self._prev_pts = cv2.goodFeaturesToTrack(
                    self._prev_gray,
                    maxCorners=60,
                    qualityLevel=0.25,
                    minDistance=12,
                    blockSize=7,
                )
            if self._prev_pts is not None and len(self._prev_pts) > 0:
                next_pts, status, _ = cv2.calcOpticalFlowPyrLK(
                    self._prev_gray,
                    gray,
                    self._prev_pts,
                    None,
                    winSize=(15, 15),
                    maxLevel=2,
                )
                if next_pts is not None and status is not None:
                    good_new = next_pts[status == 1]
                    good_old = self._prev_pts[status == 1]
                    if draw:
                        for new_pt, old_pt in zip(good_new, good_old):
                            nx, ny = new_pt.ravel()
                            ox, oy = old_pt.ravel()
                            if np.hypot(nx - ox, ny - oy) > 1.5:
                                cv2.arrowedLine(
                                    annotated,
                                    (int(ox), int(oy)),
                                    (int(nx), int(ny)),
                                    (255, 255, 0),
                                    1,
                                    tipLength=0.35,
                                )
                    self._prev_pts = good_new.reshape(-1, 1, 2) if len(good_new) > 0 else None

        self._prev_gray = gray
        motion_detected = (motion_score >= self.motion_threshold_percent) or (len(motion_regions) > 0)

        return MotionDetectionResult(
            annotated_frame=annotated,
            foreground_mask=fg_mask,
            optical_flow_map=flow_map,
            motion_regions=motion_regions,
            motion_score=round(motion_score, 2),
            mean_flow_magnitude=round(mean_flow_mag, 3),
            motion_detected=motion_detected,
            stats={
                "bg_method": self.bg_method,
                "motion_score_percent": round(motion_score, 2),
                "mean_optical_flow": round(mean_flow_mag, 3),
                "motion_regions_count": len(motion_regions),
                "motion_detected": motion_detected,
            },
        )
