"""Module 4: Face Detection (Viola-Jones Haar Cascade Classifier with optional privacy blur)."""

from __future__ import annotations

import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from backend.config import EYE_CASCADE_PATH, FACE_CASCADE_PATH


@dataclass
class FaceDetectionResult:
    """Container for annotated face detection frame and bounding box metadata."""

    annotated_frame: np.ndarray
    faces: list[dict[str, Any]]
    stats: dict[str, Any]


@dataclass
class _HaarStump:
    feature_idx: int
    threshold: float
    left_val: float
    right_val: float


@dataclass
class _HaarStage:
    threshold: float
    stumps: list[_HaarStump]


def _group_rectangles(rects: list[tuple[int, int, int, int]], min_neighbors: int, eps: float = 0.3) -> list[tuple[int, int, int, int]]:
    """Cluster overlapping candidate windows and retain groups with >= min_neighbors hits."""
    if not rects:
        return []
    boxes = np.array(rects, dtype=np.float32)
    used = np.zeros(len(boxes), dtype=bool)
    grouped: list[tuple[int, int, int, int]] = []

    for i in range(len(boxes)):
        if used[i]:
            continue
        bx, by, bw, bh = boxes[i]
        cluster = [boxes[i]]
        used[i] = True
        for j in range(i + 1, len(boxes)):
            if used[j]:
                continue
            jx, jy, jw, jh = boxes[j]
            delta = eps * (max(bw, jw) + max(bh, jh)) * 0.5
            if abs(bx - jx) <= delta and abs(by - jy) <= delta and abs(bw - jw) <= delta and abs(bh - jh) <= delta:
                cluster.append(boxes[j])
                used[j] = True
        if len(cluster) >= max(1, min_neighbors):
            arr = np.mean(cluster, axis=0)
            grouped.append((int(round(arr[0])), int(round(arr[1])), int(round(arr[2])), int(round(arr[3]))))

    final_boxes: list[tuple[int, int, int, int]] = []
    for i, (x1, y1, w1, h1) in enumerate(grouped):
        nested = False
        for j, (x2, y2, w2, h2) in enumerate(grouped):
            if i == j:
                continue
            if x1 >= x2 - 4 and y1 >= y2 - 4 and (x1 + w1) <= (x2 + w2 + 4) and (y1 + h1) <= (y2 + h2 + 4) and (w1 * h1) < (w2 * h2):
                nested = True
                break
        if not nested:
            final_boxes.append((x1, y1, w1, h1))
    return final_boxes


class ViolaJonesHaarCascade:
    """Pure-NumPy Viola-Jones Haar Cascade evaluator reading OpenCV XML models (for OpenCV 5+ compatibility)."""

    def __init__(self, xml_path: Path) -> None:
        tree = ET.parse(str(xml_path))
        cascade = tree.getroot().find("cascade")
        if cascade is None:
            raise ValueError(f"Invalid Haar XML file: {xml_path}")

        self.win_w = int(cascade.findtext("width", "24"))
        self.win_h = int(cascade.findtext("height", "24"))
        self.norm_area = float((self.win_w - 2) * (self.win_h - 2))

        self.features: list[list[tuple[int, int, int, int, float]]] = []
        feats_node = cascade.find("features")
        if feats_node is not None:
            for feat_el in feats_node:
                rects: list[tuple[int, int, int, int, float]] = []
                rects_node = feat_el.find("rects")
                if rects_node is not None:
                    for r_el in rects_node:
                        parts = (r_el.text or "").strip().split()
                        if len(parts) >= 5:
                            rects.append((int(parts[0]), int(parts[1]), int(parts[2]), int(parts[3]), float(parts[4])))
                self.features.append(rects)

        self.stages: list[_HaarStage] = []
        stages_node = cascade.find("stages")
        if stages_node is not None:
            for st_el in stages_node:
                st_thresh = float(st_el.findtext("stageThreshold", "0.0"))
                stumps: list[_HaarStump] = []
                weak_node = st_el.find("weakClassifiers")
                if weak_node is not None:
                    for w_el in weak_node:
                        inodes = (w_el.findtext("internalNodes") or "").strip().split()
                        leaves = (w_el.findtext("leafValues") or "").strip().split()
                        if len(inodes) >= 4 and len(leaves) >= 2:
                            stumps.append(
                                _HaarStump(
                                    feature_idx=int(inodes[2]),
                                    threshold=float(inodes[3]),
                                    left_val=float(leaves[0]),
                                    right_val=float(leaves[1]),
                                )
                            )
                self.stages.append(_HaarStage(threshold=st_thresh, stumps=stumps))

    @staticmethod
    def _rect_sum_vec(ii: np.ndarray, ys: np.ndarray, xs: np.ndarray, rx: int, ry: int, rw: int, rh: int) -> np.ndarray:
        y1, y2 = ys + ry, ys + ry + rh
        x1, x2 = xs + rx, xs + rx + rw
        return ii[y2, x2] - ii[y1, x2] - ii[y2, x1] + ii[y1, x1]

    def detectMultiScale(
        self,
        gray: np.ndarray,
        scaleFactor: float = 1.15,
        minNeighbors: int = 4,
        minSize: tuple[int, int] = (30, 30),
        maxDim: int = 420,
    ) -> np.ndarray:
        """Detect objects across multi-scale pyramid using Integral Images and boosted Haar stages."""
        h_orig, w_orig = gray.shape[:2]
        min_w, min_h = minSize
        scale_factor = max(1.08, float(scaleFactor))

        base_scale = 1.0
        if max(w_orig, h_orig) > maxDim:
            base_scale = float(maxDim) / float(max(w_orig, h_orig))
            work_base = cv2.resize(gray, (int(w_orig * base_scale), int(h_orig * base_scale)), interpolation=cv2.INTER_AREA)
        else:
            work_base = gray

        candidates: list[tuple[int, int, int, int]] = []
        cur_scale = 1.0
        max_scale = min(work_base.shape[1] / float(self.win_w), work_base.shape[0] / float(self.win_h))

        while cur_scale <= max_scale:
            eff_w = int(round((self.win_w * cur_scale) / base_scale))
            eff_h = int(round((self.win_h * cur_scale) / base_scale))
            if eff_w < min_w or eff_h < min_h:
                cur_scale *= scale_factor
                continue

            sw = max(self.win_w, int(round(work_base.shape[1] / cur_scale)))
            sh = max(self.win_h, int(round(work_base.shape[0] / cur_scale)))
            if sw < self.win_w or sh < self.win_h:
                break

            scaled_img = cv2.resize(work_base, (sw, sh), interpolation=cv2.INTER_AREA)
            ii_sum, ii_sq = cv2.integral2(scaled_img)
            ii_sum = ii_sum.astype(np.float64)
            ii_sq = ii_sq.astype(np.float64)

            step = 2 if sw * sh > 30000 else 1
            ys_grid, xs_grid = np.mgrid[0 : sh - self.win_h + 1 : step, 0 : sw - self.win_w + 1 : step]
            ys = ys_grid.ravel()
            xs = xs_grid.ravel()
            if len(ys) == 0:
                cur_scale *= scale_factor
                continue

            nw, nh = self.win_w - 2, self.win_h - 2
            s_win = self._rect_sum_vec(ii_sum, ys, xs, 1, 1, nw, nh)
            sq_win = self._rect_sum_vec(ii_sq, ys, xs, 1, 1, nw, nh)
            mean = s_win / self.norm_area
            var = (sq_win / self.norm_area) - (mean * mean)
            valid = var > 100.0
            if not np.any(valid):
                cur_scale *= scale_factor
                continue

            ys = ys[valid]
            xs = xs[valid]
            inv_norm = 1.0 / (self.norm_area * np.sqrt(var[valid]))

            for stage in self.stages:
                stage_sum = np.zeros(len(ys), dtype=np.float64)
                for stump in stage.stumps:
                    feat_sum = np.zeros(len(ys), dtype=np.float64)
                    for rx, ry, rw, rh, weight in self.features[stump.feature_idx]:
                        feat_sum += weight * self._rect_sum_vec(ii_sum, ys, xs, rx, ry, rw, rh)
                    feat_val = feat_sum * inv_norm
                    stage_sum += np.where(feat_val < stump.threshold, stump.left_val, stump.right_val)

                keep = stage_sum >= stage.threshold
                if not np.any(keep):
                    ys = np.empty(0, dtype=np.int64)
                    break
                ys = ys[keep]
                xs = xs[keep]
                inv_norm = inv_norm[keep]

            if len(ys) > 0:
                total_scale = cur_scale / base_scale
                for y, x in zip(ys, xs):
                    candidates.append(
                        (
                            int(round(x * total_scale)),
                            int(round(y * total_scale)),
                            int(round(self.win_w * total_scale)),
                            int(round(self.win_h * total_scale)),
                        )
                    )
            cur_scale *= scale_factor

        grouped = _group_rectangles(candidates, min_neighbors=minNeighbors)
        return np.array(grouped, dtype=np.int32) if grouped else np.empty((0, 4), dtype=np.int32)


class HaarFaceDetector:
    """Viola-Jones Haar Cascade face and eye detector (native cv2.CascadeClassifier or OpenCV 5 fallback)."""

    def __init__(
        self,
        face_cascade_path: Path = FACE_CASCADE_PATH,
        eye_cascade_path: Path = EYE_CASCADE_PATH,
    ) -> None:
        self.face_cascade_path = Path(face_cascade_path)
        self.eye_cascade_path = Path(eye_cascade_path)
        self._face_cascade: Any = None
        self._eye_cascade: Any = None
        self._backend_name = "native" if hasattr(cv2, "CascadeClassifier") else "viola-jones-numpy"

    @staticmethod
    def _load_cascade(xml_path: Path) -> Any:
        if not xml_path.exists():
            return None
        if hasattr(cv2, "CascadeClassifier"):
            clf = cv2.CascadeClassifier(str(xml_path))
            return clf if not clf.empty() else None
        return ViolaJonesHaarCascade(xml_path)

    def _ensure_loaded(self) -> None:
        if self._face_cascade is None:
            self._face_cascade = self._load_cascade(self.face_cascade_path)
        if self._eye_cascade is None:
            self._eye_cascade = self._load_cascade(self.eye_cascade_path)

    @property
    def is_available(self) -> bool:
        """Return True if the frontal face Haar Cascade XML loaded successfully."""
        self._ensure_loaded()
        return self._face_cascade is not None

    def detect(
        self,
        image: np.ndarray,
        scale_factor: float = 1.15,
        min_neighbors: int = 4,
        min_size: tuple[int, int] = (30, 30),
        detect_eyes: bool = True,
        privacy_blur: bool = False,
        draw: bool = True,
    ) -> FaceDetectionResult:
        """Detect faces (and optionally eyes) using Viola-Jones Haar Cascade."""
        self._ensure_loaded()
        annotated = image.copy()

        if self._face_cascade is None:
            return FaceDetectionResult(
                annotated_frame=annotated,
                faces=[],
                stats={
                    "available": False,
                    "face_count": 0,
                    "eye_count": 0,
                    "error": f"Missing Haar cascade XML at {self.face_cascade_path}",
                },
            )

        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
        gray_eq = cv2.equalizeHist(gray)

        raw_faces = (
            self._face_cascade.detectMultiScale(
                gray_eq,
                scaleFactor=max(1.05, float(scale_factor)),
                minNeighbors=max(1, int(min_neighbors)),
                minSize=min_size,
                maxDim=320 if not detect_eyes else 420,
            )
            if isinstance(self._face_cascade, ViolaJonesHaarCascade)
            else self._face_cascade.detectMultiScale(
                gray_eq,
                scaleFactor=max(1.05, float(scale_factor)),
                minNeighbors=max(1, int(min_neighbors)),
                minSize=min_size,
            )
        )

        faces: list[dict[str, Any]] = []
        total_eyes = 0

        for idx, (x, y, w, h) in enumerate(raw_faces, start=1):
            x, y, w, h = int(x), int(y), int(w), int(h)
            eyes_list: list[list[int]] = []

            if detect_eyes and self._eye_cascade is not None:
                roi_gray = gray_eq[y : y + h, x : x + w]
                if roi_gray.size > 0:
                    raw_eyes = self._eye_cascade.detectMultiScale(
                        roi_gray,
                        scaleFactor=1.15,
                        minNeighbors=2,
                        minSize=(12, 12),
                    )
                    for ex, ey, ew, eh in raw_eyes[:4]:
                        eyes_list.append([int(x + ex), int(y + ey), int(ew), int(eh)])
                    total_eyes += len(eyes_list)

            if privacy_blur:
                roi = annotated[y : y + h, x : x + w]
                if roi.size > 0:
                    annotated[y : y + h, x : x + w] = cv2.GaussianBlur(roi, (35, 35), 18)

            if draw:
                cv2.rectangle(annotated, (x, y), (x + w, y + h), (0, 210, 255), 2)
                label = f"Face #{idx}"
                if eyes_list:
                    label += f" ({len(eyes_list)} eyes)"
                cv2.putText(
                    annotated,
                    label,
                    (x, max(18, y - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (0, 210, 255),
                    2,
                    cv2.LINE_AA,
                )
                if not privacy_blur:
                    for ex, ey, ew, eh in eyes_list:
                        cv2.rectangle(annotated, (ex, ey), (ex + ew, ey + eh), (120, 255, 120), 1)

            faces.append(
                {
                    "id": idx,
                    "bbox": [x, y, w, h],
                    "eyes": eyes_list,
                    "privacy_blurred": privacy_blur,
                }
            )

        return FaceDetectionResult(
            annotated_frame=annotated,
            faces=faces,
            stats={
                "available": True,
                "backend": self._backend_name,
                "face_count": len(faces),
                "eye_count": total_eyes,
                "privacy_blur": privacy_blur,
            },
        )
