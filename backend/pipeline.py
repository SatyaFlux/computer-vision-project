"""Integrated Surveillance Pipeline combining all 9 Computer Vision modules."""

from __future__ import annotations

import base64
import time
from collections import deque
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from backend.config import DEFAULT_RESIZE_HEIGHT, DEFAULT_RESIZE_WIDTH, OUTPUTS_DIR
from backend.modules.analytics import generate_surveillance_report_chart
from backend.modules.face_detection import HaarFaceDetector
from backend.modules.feature_extraction import extract_features
from backend.modules.image_processing import process_image, resize_image
from backend.modules.motion_detection import MotionDetector
from backend.modules.object_detection import YOLOObjectDetector
from backend.modules.object_tracking import MultiObjectTracker
from backend.modules.ocr_engine import OCREngine
from backend.modules.segmentation import segment_objects


@dataclass
class PipelineConfig:
    """Runtime configuration for all 9 integrated CV modules."""

    width: int = DEFAULT_RESIZE_WIDTH
    height: int = DEFAULT_RESIZE_HEIGHT
    enhancement_mode: str = "clahe"
    gamma: float = 1.0
    canny_low: int = 60
    canny_high: int = 160
    kmeans_clusters: int = 4
    enable_yolo: bool = True
    yolo_conf: float = 0.35
    enable_haar: bool = True
    privacy_blur: bool = False
    enable_motion: bool = True
    bg_method: str = "MOG2"
    enable_optical_flow: bool = True
    enable_tracking: bool = True
    enable_segmentation: bool = False
    enable_features: bool = True
    enable_ocr: bool = True
    ocr_interval_frames: int = 10


def encode_image_b64(image: np.ndarray, ext: str = ".jpg", quality: int = 86) -> str:
    """Encode an OpenCV image array to a base64 data URI."""
    img = image
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    params = [int(cv2.IMWRITE_JPEG_QUALITY), quality] if ext == ".jpg" else []
    ok, buf = cv2.imencode(ext, img, params)
    if not ok:
        raise RuntimeError("Failed to encode image frame.")
    mime = "image/jpeg" if ext == ".jpg" else "image/png"
    return f"data:{mime};base64,{base64.b64encode(buf.tobytes()).decode('ascii')}"


class SurveillancePipeline:
    """Unified engine orchestrating preprocessing, segmentation, features, detection, motion, tracking, OCR, and analytics."""

    def __init__(self) -> None:
        self.face_detector = HaarFaceDetector()
        self.yolo_detector = YOLOObjectDetector()
        self.motion_detector = MotionDetector()
        self.tracker = MultiObjectTracker()
        self.ocr_engine = OCREngine()

        self.frame_count = 0
        self.motion_history: deque[float] = deque(maxlen=80)
        self.event_log: deque[dict[str, Any]] = deque(maxlen=40)
        self.last_telemetry: dict[str, Any] = {}
        self.last_annotated_frame: np.ndarray | None = None
        self.last_hog_bins: list[float] = []
        self.last_class_counts: dict[str, int] = {}

    def reset_stream_state(self, bg_method: str = "MOG2") -> None:
        """Reset temporal trackers and motion background state when switching video sources."""
        self.motion_detector.reset(bg_method=bg_method)
        self.tracker.reset()
        self.frame_count = 0
        self.motion_history.clear()
        self.event_log.clear()

    def system_capabilities(self) -> dict[str, Any]:
        """Return availability status of all required stack components."""
        return {
            "opencv_version": cv2.__version__,
            "numpy_version": np.__version__,
            "yolo_available": self.yolo_detector.is_available,
            "haar_available": self.face_detector.is_available,
            "tesseract_available": self.ocr_engine.is_available,
            "scikit_learn_active": True,
            "matplotlib_active": True,
        }

    def _log_event(self, kind: str, message: str) -> None:
        self.event_log.appendleft(
            {
                "timestamp": datetime.now().strftime("%H:%M:%S"),
                "type": kind,
                "message": message,
            }
        )

    def analyze_image(self, bgr_image: np.ndarray, cfg: PipelineConfig | None = None) -> dict[str, Any]:
        """Run all applicable CV modules on a static image and return visual outputs + structured analytics."""
        cfg = cfg or PipelineConfig()
        t0 = time.perf_counter()

        # Module 1: Image Processing
        proc = process_image(
            bgr_image,
            width=cfg.width,
            height=cfg.height,
            enhancement_mode=cfg.enhancement_mode,
            gamma=cfg.gamma,
        )
        base_frame = proc.enhanced

        # Module 2: Image Segmentation
        seg = segment_objects(
            base_frame,
            canny_low=cfg.canny_low,
            canny_high=cfg.canny_high,
            kmeans_clusters=cfg.kmeans_clusters,
        )

        # Module 3: Feature Extraction (HOG + ORB + LBP + Scikit-learn)
        feat = extract_features(base_frame)

        # Module 4: Face Detection (Haar Cascade)
        face_res = self.face_detector.detect(
            base_frame,
            privacy_blur=cfg.privacy_blur,
            draw=True,
        )

        # Module 5: Object Detection (YOLO)
        yolo_res = self.yolo_detector.detect(
            base_frame,
            conf=cfg.yolo_conf,
            draw=True,
        )

        # Module 8: OCR Integration (scan detected ROIs + full frame)
        rois = [d["bbox_xyxy"] for d in yolo_res.detections]
        ocr_res = self.ocr_engine.extract_text(base_frame, rois=rois, draw=True)

        # Unified Composite Frame combining YOLO + Haar + OCR overlays
        composite = base_frame.copy()
        if cfg.enable_haar:
            composite = self.face_detector.detect(
                composite,
                privacy_blur=cfg.privacy_blur,
                draw=True,
            ).annotated_frame
        if cfg.enable_yolo:
            composite = self.yolo_detector.detect(
                composite,
                conf=cfg.yolo_conf,
                draw=True,
            ).annotated_frame
        if cfg.enable_ocr and ocr_res.words:
            for word in ocr_res.words:
                wx, wy, ww, wh = word["bbox"]
                cv2.rectangle(composite, (wx, wy), (wx + ww, wy + wh), (255, 110, 220), 2)
                cv2.putText(
                    composite,
                    word["text"],
                    (wx, max(14, wy - 4)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.45,
                    (255, 110, 220),
                    1,
                    cv2.LINE_AA,
                )

        # Module 9: Matplotlib Analytics Chart
        chart_b64 = generate_surveillance_report_chart(
            base_frame,
            class_counts=yolo_res.class_counts,
            hog_bins=feat.hog_orientation_bins,
            motion_history=list(self.motion_history) or [0.0],
        )

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        self.last_annotated_frame = composite.copy()
        self.last_hog_bins = feat.hog_orientation_bins
        self.last_class_counts = yolo_res.class_counts

        return {
            "latency_ms": elapsed_ms,
            "config": asdict(cfg),
            "capabilities": self.system_capabilities(),
            "images": {
                "original": encode_image_b64(proc.resized),
                "grayscale": encode_image_b64(proc.grayscale),
                "enhanced": encode_image_b64(proc.enhanced),
                "composite": encode_image_b64(composite),
                "canny_edges": encode_image_b64(seg.canny_edges),
                "sobel_edges": encode_image_b64(seg.sobel_edges),
                "otsu_mask": encode_image_b64(seg.otsu_mask),
                "adaptive_mask": encode_image_b64(seg.adaptive_mask),
                "kmeans_segmented": encode_image_b64(seg.kmeans_segmented),
                "contour_overlay": encode_image_b64(seg.contour_overlay),
                "hog_visualization": encode_image_b64(feat.hog_visualization),
                "orb_overlay": encode_image_b64(feat.orb_overlay),
                "face_detection": encode_image_b64(face_res.annotated_frame),
                "yolo_detection": encode_image_b64(yolo_res.annotated_frame),
                "ocr_overlay": encode_image_b64(ocr_res.annotated_frame),
                "matplotlib_report": chart_b64,
            },
            "metrics": {
                "image_processing": proc.stats,
                "segmentation": {**seg.stats, "top_segments": seg.segments[:8]},
                "feature_extraction": feat.stats,
                "face_detection": {**face_res.stats, "faces": face_res.faces},
                "object_detection": {**yolo_res.stats, "detections": yolo_res.detections},
                "ocr": {**ocr_res.stats, "words": ocr_res.words},
            },
        }

    def process_video_frame(self, frame: np.ndarray, cfg: PipelineConfig | None = None) -> tuple[np.ndarray, dict[str, Any]]:
        """Process a single live or recorded video frame across active surveillance modules."""
        cfg = cfg or PipelineConfig()
        t0 = time.perf_counter()
        self.frame_count += 1

        resized = resize_image(frame, width=cfg.width, height=cfg.height, keep_aspect=False)
        proc = process_image(
            resized,
            width=cfg.width,
            height=cfg.height,
            enhancement_mode=cfg.enhancement_mode,
            gamma=cfg.gamma,
        )
        canvas = proc.enhanced.copy()

        # Optional segmentation contour overlay
        seg_count = 0
        if cfg.enable_segmentation:
            seg = segment_objects(canvas, canny_low=cfg.canny_low, canny_high=cfg.canny_high, min_area=600)
            canvas = cv2.addWeighted(canvas, 0.72, seg.contour_overlay, 0.28, 0)
            seg_count = len(seg.segments)

        # Module 6: Motion Detection & Optical Flow
        motion_score = 0.0
        mean_flow = 0.0
        motion_detected = False
        if cfg.enable_motion:
            if self.motion_detector.bg_method != cfg.bg_method.upper():
                self.motion_detector.reset(cfg.bg_method)
            mot = self.motion_detector.detect(
                proc.resized,
                enable_optical_flow=cfg.enable_optical_flow,
                draw=False,
            )
            motion_score = mot.motion_score
            mean_flow = mot.mean_flow_magnitude
            motion_detected = mot.motion_detected
            self.motion_history.append(motion_score)
            for reg in mot.motion_regions:
                mx, my, mw, mh = reg["bbox"]
                cv2.rectangle(canvas, (mx, my), (mx + mw, my + mh), (0, 140, 255), 1)
            if motion_detected and self.frame_count % 25 == 1:
                self._log_event("MOTION", f"Motion activity {motion_score:.1f}% (flow {mean_flow:.2f})")
        else:
            self.motion_history.append(0.0)

        # Module 5: YOLO Object Detection
        detections: list[dict[str, Any]] = []
        class_counts: dict[str, int] = {}
        if cfg.enable_yolo:
            yolo_res = self.yolo_detector.detect(proc.enhanced, conf=cfg.yolo_conf, draw=False)
            detections = yolo_res.detections
            class_counts = yolo_res.class_counts
            for det in detections:
                x1, y1, x2, y2 = det["bbox_xyxy"]
                cv2.rectangle(canvas, (x1, y1), (x2, y2), (56, 224, 140), 2)
                cv2.putText(
                    canvas,
                    f"{det['label']} {det['confidence']:.2f}",
                    (x1, max(16, y1 - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.48,
                    (56, 224, 140),
                    1,
                    cv2.LINE_AA,
                )

        # Module 7: Multi-Object Kalman Tracking
        tracks: list[dict[str, Any]] = []
        if cfg.enable_tracking:
            canvas, tracks = self.tracker.update(canvas, detections, draw=True)

        # Module 4: Haar Face Detection (fast mode in video frames)
        faces_count = 0
        if cfg.enable_haar:
            face_res = self.face_detector.detect(
                canvas,
                scale_factor=1.24,
                min_neighbors=3,
                detect_eyes=False,
                privacy_blur=cfg.privacy_blur,
                draw=True,
            )
            canvas = face_res.annotated_frame
            faces_count = len(face_res.faces)
            if faces_count > 0 and self.frame_count % 30 == 1:
                self._log_event("FACE", f"Detected {faces_count} face(s) via Haar Cascade")

        # Module 8: Periodic OCR on video frames / ROIs
        ocr_text = ""
        if cfg.enable_ocr and (self.frame_count == 1 or self.frame_count % max(1, cfg.ocr_interval_frames) == 0):
            rois = [d["bbox_xyxy"] for d in detections]
            ocr_res = self.ocr_engine.extract_text(proc.resized, rois=rois, draw=False)
            ocr_text = ocr_res.extracted_text
            if ocr_text:
                self._log_event("OCR", f"Text detected: {ocr_text[:60]}")
            for word in ocr_res.words:
                wx, wy, ww, wh = word["bbox"]
                cv2.rectangle(canvas, (wx, wy), (wx + ww, wy + wh), (255, 110, 220), 2)
                cv2.putText(canvas, word["text"], (wx, max(14, wy - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 110, 220), 1)

        # Module 3: Periodic HOG/Scikit-learn scene profiling
        scene_profile = "Monitoring"
        if cfg.enable_features and (self.frame_count == 1 or self.frame_count % 20 == 0):
            feat = extract_features(proc.enhanced)
            self.last_hog_bins = feat.hog_orientation_bins
            scene_profile = feat.predicted_scene_profile

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        fps = round(1000.0 / max(1.0, elapsed_ms), 1)

        # Surveillance HUD Banner
        cv2.rectangle(canvas, (0, 0), (canvas.shape[1], 28), (12, 18, 30), -1)
        hud = (
            f"CAM-01 | {fps:.1f} FPS | Obj:{len(detections)} | Trk:{len(tracks)} | "
            f"Faces:{faces_count} | Motion:{motion_score:.1f}%"
        )
        cv2.putText(canvas, hud, (10, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180, 240, 255), 1, cv2.LINE_AA)
        if motion_detected:
            cv2.circle(canvas, (canvas.shape[1] - 18, 14), 6, (0, 80, 255), -1)

        self.last_annotated_frame = canvas.copy()
        self.last_class_counts = class_counts
        self.last_telemetry = {
            "frame_index": self.frame_count,
            "fps": fps,
            "latency_ms": round(elapsed_ms, 1),
            "object_count": len(detections),
            "class_counts": class_counts,
            "track_count": len(tracks),
            "tracks": tracks,
            "face_count": faces_count,
            "motion_score": motion_score,
            "mean_optical_flow": mean_flow,
            "motion_detected": motion_detected,
            "segmented_regions": seg_count,
            "scene_profile": scene_profile,
            "ocr_text": ocr_text,
            "events": list(self.event_log)[:15],
        }
        return canvas, self.last_telemetry

    def save_snapshot(self, prefix: str = "snapshot") -> Path:
        """Save the most recent annotated frame to outputs/."""
        if self.last_annotated_frame is None:
            raise ValueError("No processed frame is available to save yet.")
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        out_path = OUTPUTS_DIR / f"{prefix}_{ts}.png"
        cv2.imwrite(str(out_path), self.last_annotated_frame)
        self._log_event("SNAPSHOT", f"Saved {out_path.name}")
        return out_path
