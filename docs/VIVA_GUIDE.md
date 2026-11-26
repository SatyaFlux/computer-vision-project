# Viva & Algorithm Study Guide

Use this guide to explain the working principles, math, and implementation choices of all 9 modules during the final demonstration and viva.

---

## 1. Image Processing (`backend/modules/image_processing.py`)
- **Grayscale Conversion**: Converts 3-channel BGR to 1-channel luminance ($Y = 0.299R + 0.587G + 0.114B$), reducing dimensionality by 3x.
- **CLAHE (Contrast Limited Adaptive Histogram Equalization)**: Applied on the `L` channel in CIE LAB color space so local contrast improves in dark surveillance scenes without distorting hue or over-amplifying noise (`clipLimit=2.5`, `tileGridSize=(8,8)`).
- **Bilateral Filtering**: Edge-preserving smoothing that weights neighbors by both spatial distance and intensity similarity.
- **Unsharp Masking**: Sharpens details via $\text{sharp} = (1+\alpha)I - \alpha G_\sigma(I)$.
- **Gamma Correction**: Non-linear LUT mapping $O = 255 \cdot (I/255)^{1/\gamma}$ to brighten shadowed frames ($\gamma > 1$) or tame glare ($\gamma < 1$).

## 2. Image Segmentation (`backend/modules/segmentation.py`)
- **Sobel & Laplacian**: First-order directional gradient magnitude $\sqrt{G_x^2 + G_y^2}$ (Sobel) and second-order isotropic zero-crossing intensity (Laplacian).
- **Canny Edge Detector**: 4-stage pipeline: Gaussian blur $\to$ gradient magnitude/angle $\to$ non-maximum suppression $\to$ hysteresis double thresholding (`canny_low`, `canny_high`).
- **Otsu's Thresholding**: Automatically chooses the threshold $T^*$ that minimizes intra-class pixel variance (equivalently maximizes inter-class variance).
- **Adaptive Gaussian Thresholding**: Computes a local threshold per pixel neighborhood to handle uneven lighting.
- **K-Means Color Segmentation & Contours**: Clusters pixels in RGB space into $K$ dominant regions, and extracts closed object boundaries via morphological closing + `cv2.findContours`.

## 3. Feature Extraction (`backend/modules/feature_extraction.py`)
- **HOG (Histogram of Oriented Gradients)**: Computes gradient magnitudes and angles, accumulates weighted histograms across $16\times16$ pixel cells into 9 orientation bins ($0^\circ\text{--}180^\circ$), and L2-normalizes over $2\times2$ cell blocks for illumination invariance.
- **ORB (Oriented FAST and Rotated BRIEF)**: Fast corner keypoint detector + rotation-invariant binary descriptor (`nfeatures=250`).
- **LBP (Local Binary Patterns)**: Encodes local micro-texture around each pixel into a 10-bin uniform histogram and computes Shannon entropy.
- **Scikit-learn Classification**: Combines HOG statistics, edge energy, LBP entropy, and color dispersion into a `StandardScaler` + `RandomForestClassifier` pipeline to categorize the surveillance scene profile (*Sparse*, *Structured*, or *High-Texture / Crowded*).

## 4. Face Detection — Viola-Jones (`backend/modules/face_detection.py`)
- **Haar-like Features**: Rectangular edge, line, and four-rectangle intensity differences evaluated in $O(1)$ time per window using an **Integral Image**.
- **AdaBoost Cascade**: Stacks progressively stricter stages of weak classifiers so background windows are rejected almost immediately while face candidates undergo full verification.
- **Privacy Blur**: Applies Gaussian blur inside detected face bounding boxes for GDPR/surveillance anonymization.

## 5. Object Detection — YOLOv8 (`backend/modules/object_detection.py`)
- **Single-Stage Anchor-Free Detector**: Predicts bounding box coordinates and 80 COCO class probabilities in a single forward pass using a CSPDarknet-style backbone, PANet feature pyramid neck, and decoupled head.
- **NMS (Non-Maximum Suppression)**: Eliminates overlapping duplicate boxes using `conf` and `iou` thresholds.

## 6. Motion Detection (`backend/modules/motion_detection.py`)
- **Background Subtraction (MOG2 & KNN)**: Models each pixel's background color distribution over time (Gaussian Mixture or K-Nearest Neighbors), separates foreground motion from cast shadows, and cleans noise via morphological opening/dilation.
- **Farneback Dense Optical Flow**: Approximates local neighborhoods with quadratic polynomials to estimate a 2D velocity vector $(u, v)$ at every pixel, visualized in HSV space (Hue = direction, Value = speed).
- **Lucas-Kanade Sparse Optical Flow**: Tracks Shi-Tomasi corner features across frames assuming brightness constancy and small local motion, rendered as motion arrows.

## 7. Object Tracking (`backend/modules/object_tracking.py`)
- **Kalman Filter**: Constant-velocity state vector $[c_x, c_y, v_x, v_y]^T$ predicting where each tracked object moves next and correcting with noisy YOLO measurements.
- **Hungarian Assignment (`linear_sum_assignment`)**: Solves minimum-cost bipartite matching between predicted track states and new detections using Euclidean distance weighted by $(1 - 0.5\cdot\text{IoU})$, preserving persistent IDs and trajectory trails.

## 8. OCR Integration (`backend/modules/ocr_engine.py`)
- **Preprocessing Pipeline**: Crops detected ROIs (vehicles/signs) or full frame $\to$ 2x bicubic upscaling $\to$ bilateral denoising $\to$ Otsu binarization.
- **Tesseract OCR**: LSTM-based recognition engine (`--psm 6`) extracting word bounding boxes and confidence scores.

## 9. Dashboard & Visualization (`backend/modules/analytics.py`, `frontend/`)
- **Matplotlib Report Generator**: Produces a 2x2 dark-themed analytical summary (Pixel Intensity Histogram, YOLO Class Counts, HOG Orientation Spectrum, Motion Energy Timeline).
- **FastAPI + Web UI**: Streams real-time annotated MJPEG video, live Web/REST telemetry, event logs, snapshot export, and static/batch analysis.
