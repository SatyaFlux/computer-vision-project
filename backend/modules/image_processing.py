"""Module 1: Image Processing (loading, resizing, grayscale conversion, enhancement)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np


@dataclass
class ImageProcessingResult:
    """Container for processed image variants and summary metrics."""

    resized: np.ndarray
    grayscale: np.ndarray
    enhanced: np.ndarray
    histogram_eq: np.ndarray
    denoised: np.ndarray
    sharpened: np.ndarray
    stats: dict[str, Any]


def load_image(source: str | Path | bytes) -> np.ndarray:
    """Load a BGR image from a file path or raw encoded bytes."""
    if isinstance(source, (str, Path)):
        img = cv2.imread(str(source), cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError(f"Failed to load image from path: {source}")
        return img

    arr = np.frombuffer(source, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Failed to decode image from provided bytes.")
    return img


def resize_image(
    image: np.ndarray,
    width: int = 640,
    height: int = 480,
    keep_aspect: bool = False,
) -> np.ndarray:
    """Resize an image to target dimensions, optionally preserving aspect ratio with letterboxing."""
    if not keep_aspect:
        return cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)

    h, w = image.shape[:2]
    scale = min(width / w, height / h)
    new_w, new_h = max(1, int(w * scale)), max(1, int(h * scale))
    resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)

    canvas = np.zeros((height, width, 3), dtype=image.dtype) if image.ndim == 3 else np.zeros((height, width), dtype=image.dtype)
    x_offset = (width - new_w) // 2
    y_offset = (height - new_h) // 2
    canvas[y_offset : y_offset + new_h, x_offset : x_offset + new_w] = resized
    return canvas


def to_grayscale(image: np.ndarray) -> np.ndarray:
    """Convert BGR image to single-channel grayscale."""
    if image.ndim == 2:
        return image.copy()
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def apply_clahe(image: np.ndarray, clip_limit: float = 2.5, tile_size: int = 8) -> np.ndarray:
    """Enhance local contrast using CLAHE on luminance channel (LAB) or grayscale."""
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(tile_size, tile_size))
    if image.ndim == 2:
        return clahe.apply(image)
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    l_eq = clahe.apply(l_ch)
    merged = cv2.merge((l_eq, a_ch, b_ch))
    return cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)


def apply_gamma_correction(image: np.ndarray, gamma: float = 1.0) -> np.ndarray:
    """Adjust image brightness non-linearly via lookup-table gamma correction."""
    safe_gamma = max(0.1, float(gamma))
    inv_gamma = 1.0 / safe_gamma
    lut = np.array([((i / 255.0) ** inv_gamma) * 255 for i in range(256)], dtype=np.uint8)
    return cv2.LUT(image, lut)


def apply_sharpening(image: np.ndarray, strength: float = 1.0) -> np.ndarray:
    """Sharpen edges using unsharp masking."""
    blurred = cv2.GaussianBlur(image, (5, 5), sigmaX=1.0)
    return cv2.addWeighted(image, 1.0 + strength, blurred, -strength, 0)


def process_image(
    image: np.ndarray,
    width: int = 640,
    height: int = 480,
    enhancement_mode: str = "clahe",
    gamma: float = 1.0,
    denoise_kernel: int = 5,
) -> ImageProcessingResult:
    """Run the full Module 1 image processing pipeline and compute quality statistics."""
    resized = resize_image(image, width=width, height=height, keep_aspect=False)
    gray = to_grayscale(resized)

    k = denoise_kernel if denoise_kernel % 2 == 1 else denoise_kernel + 1
    k = max(3, k)
    denoised = cv2.bilateralFilter(resized, d=k, sigmaColor=50, sigmaSpace=50)
    hist_eq_gray = cv2.equalizeHist(gray)
    hist_eq_bgr = cv2.cvtColor(hist_eq_gray, cv2.COLOR_GRAY2BGR)
    sharpened = apply_sharpening(denoised, strength=0.6)

    if enhancement_mode == "histogram_eq":
        enhanced = hist_eq_bgr
    elif enhancement_mode == "sharpen":
        enhanced = sharpened
    elif enhancement_mode == "denoise":
        enhanced = denoised
    elif enhancement_mode == "gamma":
        enhanced = apply_gamma_correction(resized, gamma=gamma)
    else:
        enhanced = apply_clahe(denoised)

    if abs(gamma - 1.0) > 1e-3 and enhancement_mode != "gamma":
        enhanced = apply_gamma_correction(enhanced, gamma=gamma)

    lap_var_raw = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    enhanced_gray = to_grayscale(enhanced)
    lap_var_enh = float(cv2.Laplacian(enhanced_gray, cv2.CV_64F).var())

    stats = {
        "input_shape": list(image.shape),
        "output_shape": list(resized.shape),
        "enhancement_mode": enhancement_mode,
        "gamma": round(float(gamma), 2),
        "mean_brightness_before": round(float(np.mean(gray)), 2),
        "mean_brightness_after": round(float(np.mean(enhanced_gray)), 2),
        "contrast_std_before": round(float(np.std(gray)), 2),
        "contrast_std_after": round(float(np.std(enhanced_gray)), 2),
        "sharpness_laplacian_before": round(lap_var_raw, 2),
        "sharpness_laplacian_after": round(lap_var_enh, 2),
    }

    return ImageProcessingResult(
        resized=resized,
        grayscale=gray,
        enhanced=enhanced,
        histogram_eq=hist_eq_bgr,
        denoised=denoised,
        sharpened=sharpened,
        stats=stats,
    )
