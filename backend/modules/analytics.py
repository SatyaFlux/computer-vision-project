"""Module 9 Analytics: Matplotlib-powered visualizations for Surveillance Dashboard."""

from __future__ import annotations

import base64
import io
from typing import Any

import cv2
import matplotlib
import numpy as np

matplotlib.use("Agg")
from matplotlib.figure import Figure


def _fig_to_base64(fig: Figure) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=115, bbox_inches="tight", facecolor="#0d1321")
    buf.seek(0)
    encoded = base64.b64encode(buf.read()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


def generate_surveillance_report_chart(
    image: np.ndarray,
    class_counts: dict[str, int],
    hog_bins: list[float],
    motion_history: list[float],
) -> str:
    """Create a 2x2 dark-themed Matplotlib figure summarizing intensity, YOLO counts, HOG bins, and motion."""
    fig = Figure(figsize=(10.5, 6.2), facecolor="#0d1321")
    text_color = "#e2e8f0"
    grid_color = "#1e293b"

    # 1. RGB / Luminance Intensity Histogram
    ax1 = fig.add_subplot(2, 2, 1, facecolor="#111827")
    if image.ndim == 3:
        for ch_idx, (col, name) in enumerate(zip(("#38bdf8", "#34d399", "#f87171"), ("Blue", "Green", "Red"))):
            hist = cv2.calcHist([image], [ch_idx], None, [64], [0, 256]).ravel()
            ax1.plot(hist, color=col, linewidth=1.4, label=name)
        ax1.legend(facecolor="#111827", edgecolor=grid_color, labelcolor=text_color, fontsize=8)
    else:
        hist = cv2.calcHist([image], [0], None, [64], [0, 256]).ravel()
        ax1.plot(hist, color="#38bdf8", linewidth=1.5)
    ax1.set_title("Pixel Intensity Histogram", color=text_color, fontsize=10, pad=8)
    ax1.tick_params(colors="#94a3b8", labelsize=8)
    ax1.grid(True, color=grid_color, linestyle="--", alpha=0.5)

    # 2. YOLO Object Class Distribution
    ax2 = fig.add_subplot(2, 2, 2, facecolor="#111827")
    if class_counts:
        labels = list(class_counts.keys())[:8]
        values = [class_counts[k] for k in labels]
        bars = ax2.barh(labels, values, color="#34d399", height=0.55)
        ax2.invert_yaxis()
        for bar, val in zip(bars, values):
            ax2.text(val + 0.08, bar.get_y() + bar.get_height() / 2, str(val), va="center", color=text_color, fontsize=8)
    else:
        ax2.text(0.5, 0.5, "No YOLO Objects Detected", ha="center", va="center", color="#64748b", transform=ax2.transAxes)
    ax2.set_title("YOLO Object Class Counts", color=text_color, fontsize=10, pad=8)
    ax2.tick_params(colors="#94a3b8", labelsize=8)
    ax2.grid(True, axis="x", color=grid_color, linestyle="--", alpha=0.5)

    # 3. HOG Orientation Spectrum
    ax3 = fig.add_subplot(2, 2, 3, facecolor="#111827")
    if hog_bins:
        angles = [f"{i * (180 // len(hog_bins))}°" for i in range(len(hog_bins))]
        ax3.bar(angles, hog_bins, color="#818cf8", width=0.6)
    else:
        ax3.text(0.5, 0.5, "HOG Features Pending", ha="center", va="center", color="#64748b", transform=ax3.transAxes)
    ax3.set_title("HOG Orientation Bin Spectrum", color=text_color, fontsize=10, pad=8)
    ax3.tick_params(colors="#94a3b8", labelsize=8)
    ax3.grid(True, axis="y", color=grid_color, linestyle="--", alpha=0.5)

    # 4. Motion Energy Timeline
    ax4 = fig.add_subplot(2, 2, 4, facecolor="#111827")
    series = motion_history[-50:] if motion_history else [0.0]
    ax4.plot(series, color="#fbbf24", linewidth=1.8)
    ax4.fill_between(range(len(series)), series, color="#fbbf24", alpha=0.18)
    ax4.set_title("Motion Energy Timeline (%)", color=text_color, fontsize=10, pad=8)
    ax4.set_ylim(bottom=0)
    ax4.tick_params(colors="#94a3b8", labelsize=8)
    ax4.grid(True, color=grid_color, linestyle="--", alpha=0.5)

    fig.tight_layout(pad=1.6)
    return _fig_to_base64(fig)
