"""Module 2: Image Segmentation (edge detection, thresholding, contour & K-Means segmentation)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np


@dataclass
class SegmentationResult:
    """Container for edge maps, binary masks, segmented regions, and object metrics."""

    canny_edges: np.ndarray
    sobel_edges: np.ndarray
    laplacian_edges: np.ndarray
    otsu_mask: np.ndarray
    adaptive_mask: np.ndarray
    kmeans_segmented: np.ndarray
    contour_overlay: np.ndarray
    segments: list[dict[str, Any]]
    stats: dict[str, Any]


def detect_edges(
    gray: np.ndarray,
    canny_low: int = 60,
    canny_high: int = 160,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute Canny, Sobel gradient magnitude, and Laplacian edge maps."""
    blurred = cv2.GaussianBlur(gray, (5, 5), 1.2)
    canny = cv2.Canny(blurred, threshold1=canny_low, threshold2=canny_high)

    grad_x = cv2.Sobel(blurred, cv2.CV_64F, 1, 0, ksize=3)
    grad_y = cv2.Sobel(blurred, cv2.CV_64F, 0, 1, ksize=3)
    sobel_mag = cv2.magnitude(grad_x, grad_y)
    sobel = np.uint8(np.clip(sobel_mag / (sobel_mag.max() + 1e-6) * 255.0, 0, 255))

    lap = np.abs(cv2.Laplacian(blurred, cv2.CV_64F))
    laplacian = np.uint8(np.clip(lap / (lap.max() + 1e-6) * 255.0, 0, 255))
    return canny, sobel, laplacian


def compute_thresholds(gray: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """Compute Otsu global threshold and Adaptive Gaussian threshold masks."""
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    otsu_val, otsu_mask = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    adaptive_mask = cv2.adaptiveThreshold(
        blurred,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        blockSize=15,
        C=4,
    )
    return otsu_mask, adaptive_mask, float(otsu_val)


def kmeans_segment(image: np.ndarray, k: int = 4) -> np.ndarray:
    """Segment an image into K dominant color clusters using K-Means."""
    small = cv2.resize(image, (320, 240), interpolation=cv2.INTER_AREA)
    pixels = small.reshape((-1, 3)).astype(np.float32)
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 15, 1.0)
    _, labels, centers = cv2.kmeans(pixels, k, None, criteria, 3, cv2.KMEANS_PP_CENTERS)
    centers_u8 = np.uint8(centers)
    segmented_small = centers_u8[labels.flatten()].reshape(small.shape)
    return cv2.resize(segmented_small, (image.shape[1], image.shape[0]), interpolation=cv2.INTER_NEAREST)


def segment_objects(
    image: np.ndarray,
    canny_low: int = 60,
    canny_high: int = 160,
    min_area: int = 500,
    kmeans_clusters: int = 4,
) -> SegmentationResult:
    """Run complete edge detection, thresholding, K-Means, and contour-based object segmentation."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image.copy()
    canny, sobel, laplacian = detect_edges(gray, canny_low=canny_low, canny_high=canny_high)
    otsu_mask, adaptive_mask, otsu_thresh = compute_thresholds(gray)
    kmeans_img = kmeans_segment(image if image.ndim == 3 else cv2.cvtColor(image, cv2.COLOR_GRAY2BGR), k=kmeans_clusters)

    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    closed = cv2.morphologyEx(canny, cv2.MORPH_CLOSE, kernel, iterations=2)
    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    overlay = image.copy() if image.ndim == 3 else cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    segments: list[dict[str, Any]] = []
    palette = [
        (0, 255, 170),
        (255, 180, 0),
        (255, 80, 120),
        (110, 200, 255),
        (180, 120, 255),
    ]

    valid_idx = 0
    for cnt in sorted(contours, key=cv2.contourArea, reverse=True):
        area = float(cv2.contourArea(cnt))
        if area < min_area:
            continue
        x, y, w, h = cv2.boundingRect(cnt)
        perimeter = float(cv2.arcLength(cnt, True))
        color = palette[valid_idx % len(palette)]
        cv2.drawContours(overlay, [cnt], -1, color, 2)
        cv2.rectangle(overlay, (x, y), (x + w, y + h), color, 1)
        cv2.putText(
            overlay,
            f"Seg#{valid_idx + 1} ({int(area)}px)",
            (x, max(16, y - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            color,
            1,
            cv2.LINE_AA,
        )
        segments.append(
            {
                "id": valid_idx + 1,
                "bbox": [int(x), int(y), int(w), int(h)],
                "area": round(area, 1),
                "perimeter": round(perimeter, 1),
            }
        )
        valid_idx += 1
        if valid_idx >= 25:
            break

    edge_density = float(np.count_nonzero(canny)) / float(canny.size) * 100.0
    fg_ratio = float(np.count_nonzero(otsu_mask)) / float(otsu_mask.size) * 100.0

    return SegmentationResult(
        canny_edges=canny,
        sobel_edges=sobel,
        laplacian_edges=laplacian,
        otsu_mask=otsu_mask,
        adaptive_mask=adaptive_mask,
        kmeans_segmented=kmeans_img,
        contour_overlay=overlay,
        segments=segments,
        stats={
            "otsu_threshold": round(otsu_thresh, 2),
            "edge_density_percent": round(edge_density, 2),
            "foreground_ratio_percent": round(fg_ratio, 2),
            "segmented_regions_count": len(segments),
            "kmeans_clusters": kmeans_clusters,
        },
    )
