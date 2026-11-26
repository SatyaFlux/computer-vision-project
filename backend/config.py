"""Central configuration for paths, models, and runtime thresholds."""

from __future__ import annotations

import os
import shutil
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = BASE_DIR / "models"
HAAR_DIR = MODELS_DIR / "haarcascades"
SAMPLES_DIR = BASE_DIR / "samples"
OUTPUTS_DIR = BASE_DIR / "outputs"
UPLOADS_DIR = BASE_DIR / "uploads"
FRONTEND_DIR = BASE_DIR / "frontend"

for _dir in (MODELS_DIR, HAAR_DIR, SAMPLES_DIR, OUTPUTS_DIR, UPLOADS_DIR):
    _dir.mkdir(parents=True, exist_ok=True)

YOLO_MODEL_PATH = os.environ.get("YOLO_MODEL_PATH", str(MODELS_DIR / "yolov8n.pt"))
FACE_CASCADE_PATH = HAAR_DIR / "haarcascade_frontalface_default.xml"
EYE_CASCADE_PATH = HAAR_DIR / "haarcascade_eye.xml"

DEFAULT_RESIZE_WIDTH = 640
DEFAULT_RESIZE_HEIGHT = 480


def find_tesseract_cmd() -> str | None:
    """Locate Tesseract OCR executable across PATH and standard Windows install paths."""
    env_cmd = os.environ.get("TESSERACT_CMD")
    if env_cmd and Path(env_cmd).exists():
        return env_cmd

    which_cmd = shutil.which("tesseract")
    if which_cmd:
        return which_cmd

    windows_candidates = [
        Path(r"C:\Program Files\Tesseract-OCR\tesseract.exe"),
        Path(r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe"),
        Path.home() / "AppData" / "Local" / "Programs" / "Tesseract-OCR" / "tesseract.exe",
    ]
    for candidate in windows_candidates:
        if candidate.exists():
            return str(candidate)
    return None
