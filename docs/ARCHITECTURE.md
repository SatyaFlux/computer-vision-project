# System Architecture

## High-Level Data Flow

```text
Input Source (Image Upload / Video File / Sample CCTV / Live Webcam)
   │
   ▼
[1. Image Processing] ──► Resize, Grayscale, CLAHE / HistEq / Gamma / Denoise
   │
   ├──► [2. Image Segmentation] ──► Canny, Sobel, Laplacian, Otsu, Adaptive, K-Means, Contours
   ├──► [3. Feature Extraction] ──► HOG + ORB + LBP + Scikit-learn RandomForest Scene Classifier
   ├──► [4. Face Detection]     ──► Viola-Jones Haar Cascade (Faces + Eyes + Privacy Blur)
   ├──► [5. Object Detection]   ──► Ultralytics YOLOv8 Multi-Object Bounding Boxes
   ├──► [6. Motion Detection]   ──► MOG2/KNN Background Subtraction + Farneback/LK Optical Flow
   │         │
   │         ▼
   ├──► [7. Object Tracking]    ──► Kalman Filter + Hungarian Assignment (Persistent IDs + Trails)
   ├──► [8. OCR Integration]    ──► ROI Crop -> Upscale -> Denoise -> Otsu -> Tesseract OCR
   │
   ▼
[9. Dashboard & Matplotlib] ──► FastAPI MJPEG/REST + Real-Time Web UI + 2x2 Analytical Charts
```

## API Endpoints (`backend/main.py`)

- `GET /api/health` — Returns capability flags (`opencv`, `yolo_available`, `haar_available`, `tesseract_available`) and sample media lists.
- `POST /api/analyze-image` — Runs static image pipeline across Modules 1, 2, 3, 4, 5, 8, and 9.
- `POST /api/analyze-video` — Processes video frames, exports annotated MP4 to `outputs/`, and builds a Matplotlib summary report.
- `GET /api/stream` — Live MJPEG video stream supporting Sample CCTV loop or Webcam (`0`) with live module toggles.
- `POST /api/stream/config` — Updates live stream module toggles without restarting the server.
- `GET /api/stream/telemetry` — Returns live FPS, object counts, active Kalman tracks, motion energy, OCR hits, event log, and live Matplotlib chart.
- `POST /api/snapshot` — Saves the current annotated frame into `outputs/`.
