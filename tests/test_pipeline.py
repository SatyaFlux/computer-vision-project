"""End-to-end tests covering all 9 CV modules, integrated pipeline, and FastAPI routes."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from fastapi.testclient import TestClient

from backend.config import SAMPLES_DIR
from backend.main import app
from backend.modules.face_detection import HaarFaceDetector
from backend.modules.feature_extraction import extract_features
from backend.modules.image_processing import process_image
from backend.modules.motion_detection import MotionDetector
from backend.modules.object_detection import YOLOObjectDetector
from backend.modules.object_tracking import MultiObjectTracker
from backend.modules.ocr_engine import OCREngine
from backend.modules.segmentation import segment_objects
from backend.pipeline import PipelineConfig, SurveillancePipeline


def _sample_image() -> np.ndarray:
    sample_path = SAMPLES_DIR / "parking_gate_scene.png"
    if sample_path.exists():
        img = cv2.imread(str(sample_path))
        if img is not None:
            return img
    img = np.zeros((480, 640, 3), dtype=np.uint8)
    cv2.rectangle(img, (80, 80), (260, 260), (220, 220, 220), -1)
    cv2.putText(img, "GATE 01", (100, 180), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (20, 20, 20), 2)
    return img


def test_module1_image_processing() -> None:
    img = _sample_image()
    res = process_image(img, width=320, height=240, enhancement_mode="clahe", gamma=1.1)
    assert res.resized.shape == (240, 320, 3)
    assert res.grayscale.shape == (240, 320)
    assert res.enhanced.shape == (240, 320, 3)
    assert "contrast_std_after" in res.stats


def test_module2_segmentation() -> None:
    img = _sample_image()
    res = segment_objects(img, canny_low=50, canny_high=150, min_area=200, kmeans_clusters=3)
    assert res.canny_edges.shape == img.shape[:2]
    assert res.otsu_mask.shape == img.shape[:2]
    assert res.kmeans_segmented.shape == img.shape
    assert res.stats["segmented_regions_count"] >= 1


def test_module3_feature_extraction() -> None:
    img = _sample_image()
    res = extract_features(img)
    assert res.hog_vector_length > 0
    assert len(res.hog_orientation_bins) == 9
    assert len(res.lbp_histogram) == 10
    assert res.predicted_scene_profile in {
        "Sparse / Low Activity",
        "Structured / Geometric",
        "High-Texture / Crowded",
    }


def test_module4_haar_face_detector() -> None:
    from skimage import data

    detector = HaarFaceDetector()
    assert detector.is_available
    portrait = cv2.cvtColor(data.astronaut(), cv2.COLOR_RGB2BGR)
    res = detector.detect(portrait, privacy_blur=True)
    assert res.annotated_frame.shape[:2] == (512, 512)
    assert res.stats["available"] is True
    assert res.stats["face_count"] >= 1


def test_module5_yolo_detector() -> None:
    detector = YOLOObjectDetector()
    assert detector.is_available
    res = detector.detect(_sample_image(), conf=0.25)
    assert res.stats["available"] is True
    assert isinstance(res.detections, list)


def test_module6_and_7_motion_and_tracking() -> None:
    motion = MotionDetector(bg_method="MOG2")
    tracker = MultiObjectTracker()

    frame1 = np.zeros((240, 320, 3), dtype=np.uint8)
    cv2.rectangle(frame1, (20, 80), (70, 130), (255, 255, 255), -1)
    frame2 = np.zeros((240, 320, 3), dtype=np.uint8)
    cv2.rectangle(frame2, (45, 80), (95, 130), (255, 255, 255), -1)

    m1 = motion.detect(frame1)
    m2 = motion.detect(frame2)
    assert m1.foreground_mask.shape == (240, 320)
    assert m2.motion_detected is True
    assert m2.mean_flow_magnitude >= 0.0

    dets_1 = [{"label": "car", "confidence": 0.9, "bbox_xyxy": [20, 80, 70, 130]}]
    dets_2 = [{"label": "car", "confidence": 0.92, "bbox_xyxy": [45, 80, 95, 130]}]
    _, tracks1 = tracker.update(frame1, dets_1)
    _, tracks2 = tracker.update(frame2, dets_2)
    assert len(tracks1) == 1
    assert len(tracks2) == 1
    assert tracks1[0]["track_id"] == tracks2[0]["track_id"]


def test_module8_ocr_graceful() -> None:
    engine = OCREngine()
    res = engine.extract_text(_sample_image())
    assert res.preprocessed_ocr.ndim == 2
    assert "available" in res.stats


def test_integrated_pipeline_and_fastapi() -> None:
    pipe = SurveillancePipeline()
    img = _sample_image()
    analysis = pipe.analyze_image(img, PipelineConfig())
    assert "matplotlib_report" in analysis["images"]
    assert analysis["images"]["matplotlib_report"].startswith("data:image/png;base64,")

    client = TestClient(app)
    health_res = client.get("/api/health")
    assert health_res.status_code == 200
    assert health_res.json()["status"] == "ok"

    img_res = client.post("/api/analyze-image", data={"sample_name": "parking_gate_scene.png"})
    assert img_res.status_code == 200
    payload = img_res.json()
    assert "metrics" in payload and "images" in payload

    snap_res = client.post("/api/snapshot")
    assert snap_res.status_code == 200
    snap_name = snap_res.json()["filename"]
    saved_file = Path("outputs") / snap_name
    assert saved_file.exists()
    saved_file.unlink(missing_ok=True)

    vid_res = client.post(
        "/api/analyze-video",
        data={"sample_name": "surveillance_demo.mp4", "max_frames": "15"},
    )
    assert vid_res.status_code == 200
    vid_json = vid_res.json()
    assert vid_json["frames_processed"] == 15
    out_vid_name = Path(vid_json["output_video_url"]).name
    out_vid_path = Path("outputs") / out_vid_name
    assert out_vid_path.exists()
    out_vid_path.unlink(missing_ok=True)
