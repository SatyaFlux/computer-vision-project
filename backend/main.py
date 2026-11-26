"""FastAPI Server for AI-Powered Smart Surveillance and Object Detection System."""

from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from backend.config import FRONTEND_DIR, OUTPUTS_DIR, SAMPLES_DIR, UPLOADS_DIR
from backend.modules.analytics import generate_surveillance_report_chart
from backend.modules.image_processing import load_image
from backend.pipeline import PipelineConfig, SurveillancePipeline

app = FastAPI(
    title="AI-Powered Smart Surveillance & Object Detection System",
    version="1.0.0",
    description="Integrated Computer Vision application implementing all 9 syllabus modules.",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

pipeline = SurveillancePipeline()
stream_config = PipelineConfig()
active_source: dict[str, str] = {"mode": "sample", "path": str(SAMPLES_DIR / "surveillance_demo.mp4")}


class StreamConfigPayload(BaseModel):
    """Live stream toggle payload."""

    enhancement_mode: str = "clahe"
    gamma: float = 1.0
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
    source_mode: str | None = None
    sample_video: str | None = None


@app.get("/api/health")
def health() -> dict[str, Any]:
    """Check service status, CV library capabilities, and available sample assets."""
    samples_imgs = sorted(p.name for p in SAMPLES_DIR.glob("*.png")) + sorted(p.name for p in SAMPLES_DIR.glob("*.jpg"))
    samples_vids = sorted(p.name for p in SAMPLES_DIR.glob("*.mp4")) + sorted(p.name for p in SAMPLES_DIR.glob("*.avi"))
    return {
        "status": "ok",
        "capabilities": pipeline.system_capabilities(),
        "sample_images": samples_imgs,
        "sample_videos": samples_vids,
        "stream_source": active_source,
    }


@app.get("/api/samples")
def list_samples() -> dict[str, Any]:
    """List sample images, sample videos, and saved output artifacts."""
    return {
        "images": sorted(p.name for p in SAMPLES_DIR.glob("*.png")) + sorted(p.name for p in SAMPLES_DIR.glob("*.jpg")),
        "videos": sorted(p.name for p in SAMPLES_DIR.glob("*.mp4")),
        "outputs": sorted((p.name for p in OUTPUTS_DIR.iterdir() if p.is_file() and p.name != ".gitkeep"), reverse=True),
    }


@app.post("/api/analyze-image")
async def analyze_image_endpoint(
    file: UploadFile | None = File(default=None),
    sample_name: str | None = Form(default=None),
    config_json: str | None = Form(default=None),
) -> JSONResponse:
    """Analyze an uploaded or sample image through all CV modules."""
    if file is not None:
        raw = await file.read()
        try:
            img = load_image(raw)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
    elif sample_name:
        target = SAMPLES_DIR / Path(sample_name).name
        if not target.exists():
            raise HTTPException(status_code=404, detail=f"Sample image '{sample_name}' not found.")
        img = load_image(target)
    else:
        raise HTTPException(status_code=400, detail="Provide either an image file or sample_name.")

    cfg_dict = json.loads(config_json) if config_json else {}
    cfg = PipelineConfig(**{k: v for k, v in cfg_dict.items() if hasattr(PipelineConfig, k)})
    result = pipeline.analyze_image(img, cfg)
    return JSONResponse(result)


@app.post("/api/analyze-video")
async def analyze_video_endpoint(
    file: UploadFile | None = File(default=None),
    sample_name: str | None = Form(default=None),
    max_frames: int = Form(default=90),
    config_json: str | None = Form(default=None),
) -> JSONResponse:
    """Run batch surveillance analysis on a video file and export an annotated MP4 + Matplotlib report."""
    if file is not None:
        dest = UPLOADS_DIR / Path(file.filename or "upload.mp4").name
        dest.write_bytes(await file.read())
        video_path = dest
    elif sample_name:
        video_path = SAMPLES_DIR / Path(sample_name).name
        if not video_path.exists():
            raise HTTPException(status_code=404, detail=f"Sample video '{sample_name}' not found.")
    else:
        raise HTTPException(status_code=400, detail="Provide either a video file or sample_name.")

    cfg_dict = json.loads(config_json) if config_json else {}
    cfg = PipelineConfig(**{k: v for k, v in cfg_dict.items() if hasattr(PipelineConfig, k)})

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise HTTPException(status_code=400, detail="Could not open video file.")

    fps_in = cap.get(cv2.CAP_PROP_FPS) or 15.0
    out_name = f"annotated_{int(time.time())}.mp4"
    out_path = OUTPUTS_DIR / out_name
    writer = cv2.VideoWriter(
        str(out_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        min(20.0, max(8.0, float(fps_in))),
        (cfg.width, cfg.height),
    )

    temp_pipeline = SurveillancePipeline()
    agg_classes: dict[str, int] = {}
    ocr_hits: list[str] = []
    max_tracks = 0
    max_faces = 0
    frames_processed = 0
    last_frame = None

    try:
        while frames_processed < max_frames:
            ok, frame = cap.read()
            if not ok:
                break
            annotated, tel = temp_pipeline.process_video_frame(frame, cfg)
            writer.write(annotated)
            last_frame = annotated
            frames_processed += 1
            max_tracks = max(max_tracks, tel["track_count"])
            max_faces = max(max_faces, tel["face_count"])
            for k, v in tel["class_counts"].items():
                agg_classes[k] = agg_classes.get(k, 0) + v
            if tel["ocr_text"] and tel["ocr_text"] not in ocr_hits:
                ocr_hits.append(tel["ocr_text"])
    finally:
        cap.release()
        writer.release()

    if last_frame is None:
        raise HTTPException(status_code=400, detail="Video contained zero readable frames.")

    chart_b64 = generate_surveillance_report_chart(
        last_frame,
        class_counts=agg_classes,
        hog_bins=temp_pipeline.last_hog_bins,
        motion_history=list(temp_pipeline.motion_history),
    )

    return JSONResponse(
        {
            "frames_processed": frames_processed,
            "output_video_url": f"/api/outputs/{out_name}",
            "peak_active_tracks": max_tracks,
            "peak_faces_detected": max_faces,
            "aggregate_class_detections": agg_classes,
            "ocr_texts_detected": ocr_hits,
            "motion_history": list(temp_pipeline.motion_history),
            "matplotlib_report": chart_b64,
        }
    )


@app.post("/api/stream/config")
def update_stream_config(payload: StreamConfigPayload) -> dict[str, Any]:
    """Update live stream module toggles and optionally switch video/webcam source."""
    global stream_config
    data = payload.model_dump(exclude={"source_mode", "sample_video"})
    for key, val in data.items():
        if hasattr(stream_config, key):
            setattr(stream_config, key, val)

    if payload.source_mode:
        if payload.source_mode == "webcam":
            active_source["mode"] = "webcam"
            active_source["path"] = "0"
            pipeline.reset_stream_state(bg_method=stream_config.bg_method)
        elif payload.source_mode == "sample":
            vid = SAMPLES_DIR / Path(payload.sample_video or "surveillance_demo.mp4").name
            active_source["mode"] = "sample"
            active_source["path"] = str(vid)
            pipeline.reset_stream_state(bg_method=stream_config.bg_method)

    return {"status": "updated", "source": active_source}


@app.get("/api/stream/telemetry")
def get_stream_telemetry() -> dict[str, Any]:
    """Return latest real-time telemetry and Matplotlib summary chart for the active stream."""
    chart_b64 = None
    if pipeline.last_annotated_frame is not None:
        chart_b64 = generate_surveillance_report_chart(
            pipeline.last_annotated_frame,
            class_counts=pipeline.last_class_counts,
            hog_bins=pipeline.last_hog_bins,
            motion_history=list(pipeline.motion_history),
        )
    return {
        "telemetry": pipeline.last_telemetry,
        "matplotlib_report": chart_b64,
    }


@app.post("/api/snapshot")
def take_snapshot() -> dict[str, Any]:
    """Save current annotated surveillance frame to outputs/."""
    try:
        saved = pipeline.save_snapshot()
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"filename": saved.name, "url": f"/api/outputs/{saved.name}"}


def _open_capture() -> cv2.VideoCapture | None:
    if active_source["mode"] == "webcam":
        cap = cv2.VideoCapture(0)
        if cap.isOpened():
            return cap
        cap.release()
    path = Path(active_source["path"])
    if path.exists():
        cap = cv2.VideoCapture(str(path))
        if cap.isOpened():
            return cap
        cap.release()
    return None


def _placeholder_frame(message: str) -> np.ndarray:
    img = np.zeros((480, 640, 3), dtype=np.uint8)
    img[:] = (16, 22, 36)
    cv2.putText(img, message, (40, 240), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (120, 220, 255), 2, cv2.LINE_AA)
    return img


async def _mjpeg_generator():
    cap = _open_capture()
    current_source_snapshot = dict(active_source)
    try:
        while True:
            if active_source != current_source_snapshot:
                if cap is not None:
                    cap.release()
                cap = _open_capture()
                current_source_snapshot = dict(active_source)

            if cap is not None:
                ok, frame = cap.read()
                if not ok:
                    if active_source["mode"] == "sample":
                        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                        ok, frame = cap.read()
                    if not ok:
                        frame = _placeholder_frame("Stream ended or source unavailable")
            else:
                frame = _placeholder_frame("No webcam or sample video found. Run samples/generate_samples.py")

            annotated, _ = pipeline.process_video_frame(frame, stream_config)
            ok_enc, buf = cv2.imencode(".jpg", annotated, [int(cv2.IMWRITE_JPEG_QUALITY), 82])
            if ok_enc:
                yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + buf.tobytes() + b"\r\n"
            await asyncio.sleep(0.04)
    finally:
        if cap is not None:
            cap.release()


@app.get("/api/stream")
async def video_stream() -> StreamingResponse:
    """Serve live annotated MJPEG surveillance video stream."""
    return StreamingResponse(_mjpeg_generator(), media_type="multipart/x-mixed-replace; boundary=frame")


@app.get("/api/outputs/{filename}")
def get_output_file(filename: str) -> FileResponse:
    """Serve a saved snapshot or annotated video from outputs/."""
    target = OUTPUTS_DIR / Path(filename).name
    if not target.exists():
        raise HTTPException(status_code=404, detail="Output file not found.")
    return FileResponse(target)


@app.get("/api/sample-file/{filename}")
def get_sample_file(filename: str) -> FileResponse:
    """Serve a raw sample image or video from samples/."""
    target = SAMPLES_DIR / Path(filename).name
    if not target.exists():
        raise HTTPException(status_code=404, detail="Sample file not found.")
    return FileResponse(target)


if FRONTEND_DIR.exists():
    app.mount("/", StaticFiles(directory=str(FRONTEND_DIR), html=True), name="frontend")
