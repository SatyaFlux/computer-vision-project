"""Module 3: Feature Extraction (HOG, ORB, LBP, Color Histogram, and Scikit-learn classifier)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np
from skimage.feature import hog, local_binary_pattern
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


@dataclass
class FeatureExtractionResult:
    """Container for HOG visualization, ORB overlay, feature vectors, and Scikit-learn classification."""

    hog_visualization: np.ndarray
    orb_overlay: np.ndarray
    hog_vector_length: int
    hog_orientation_bins: list[float]
    orb_keypoints_count: int
    lbp_histogram: list[float]
    predicted_scene_profile: str
    scene_confidence: float
    stats: dict[str, Any]


def _build_scene_classifier() -> Pipeline:
    """Train a lightweight Scikit-learn RandomForest on synthetic HOG/texture summary features."""
    rng = np.random.default_rng(42)
    # Feature vector: [hog_mean, hog_std, hog_max, edge_energy, lbp_entropy, color_std]
    x_samples = []
    y_labels = []

    profiles = {
        "Sparse / Low Activity": ([0.04, 0.05, 0.20, 0.03, 1.5, 18.0], [0.015, 0.015, 0.06, 0.01, 0.3, 6.0]),
        "Structured / Geometric": ([0.11, 0.12, 0.45, 0.12, 2.3, 38.0], [0.025, 0.025, 0.08, 0.03, 0.3, 8.0]),
        "High-Texture / Crowded": ([0.18, 0.17, 0.65, 0.22, 2.9, 58.0], [0.03, 0.03, 0.10, 0.04, 0.3, 10.0]),
    }

    for label, (means, stds) in profiles.items():
        samples = rng.normal(loc=means, scale=stds, size=(60, len(means)))
        samples = np.clip(samples, 0.0, None)
        x_samples.append(samples)
        y_labels.extend([label] * 60)

    x_train = np.vstack(x_samples)
    clf = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("rf", RandomForestClassifier(n_estimators=40, random_state=42)),
        ]
    )
    clf.fit(x_train, y_labels)
    return clf


_SCENE_CLASSIFIER = _build_scene_classifier()
_ORB_DETECTOR = cv2.ORB_create(nfeatures=250)


def extract_features(
    image: np.ndarray,
    orientations: int = 9,
    pixels_per_cell: int = 16,
    cells_per_block: int = 2,
) -> FeatureExtractionResult:
    """Extract HOG, ORB keypoints, LBP texture histogram, and classify scene complexity with Scikit-learn."""
    resized = cv2.resize(image, (320, 240), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY) if resized.ndim == 3 else resized.copy()

    hog_vec, hog_vis = hog(
        gray,
        orientations=orientations,
        pixels_per_cell=(pixels_per_cell, pixels_per_cell),
        cells_per_block=(cells_per_block, cells_per_block),
        visualize=True,
        feature_vector=True,
    )

    hog_vis_norm = np.uint8(np.clip(hog_vis / (hog_vis.max() + 1e-6) * 255.0, 0, 255))
    hog_vis_color = cv2.applyColorMap(hog_vis_norm, cv2.COLORMAP_INFERNO)
    hog_vis_color = cv2.resize(hog_vis_color, (image.shape[1], image.shape[0]), interpolation=cv2.INTER_LINEAR)

    # Aggregate average energy per orientation bin across all cells
    n_blocks_y = (gray.shape[0] // pixels_per_cell) - cells_per_block + 1
    n_blocks_x = (gray.shape[1] // pixels_per_cell) - cells_per_block + 1
    expected_len = max(1, n_blocks_y * n_blocks_x * cells_per_block * cells_per_block * orientations)
    if len(hog_vec) >= orientations:
        reshaped = hog_vec[: (len(hog_vec) // orientations) * orientations].reshape(-1, orientations)
        orientation_bins = [round(float(v), 4) for v in reshaped.mean(axis=0)]
    else:
        orientation_bins = [0.0] * orientations

    # ORB keypoint detection and descriptor extraction
    keypoints, descriptors = _ORB_DETECTOR.detectAndCompute(gray, None)
    orb_small = cv2.drawKeypoints(
        resized,
        keypoints,
        None,
        color=(0, 255, 180),
        flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS,
    )
    orb_overlay = cv2.resize(orb_small, (image.shape[1], image.shape[0]), interpolation=cv2.INTER_LINEAR)

    # Local Binary Pattern (LBP) texture histogram
    lbp = local_binary_pattern(gray, P=8, R=1, method="uniform")
    lbp_hist, _ = np.histogram(lbp.ravel(), bins=10, range=(0, 10), density=True)
    lbp_probs = np.clip(lbp_hist, 1e-9, None)
    lbp_entropy = float(-np.sum(lbp_probs * np.log2(lbp_probs)))

    # Edge density and color dispersion for Scikit-learn scene profile classification
    edges = cv2.Canny(gray, 60, 160)
    edge_energy = float(np.count_nonzero(edges)) / float(edges.size)
    color_std = float(np.std(resized))

    meta_features = np.array(
        [[
            float(np.mean(hog_vec)),
            float(np.std(hog_vec)),
            float(np.max(hog_vec)) if len(hog_vec) else 0.0,
            edge_energy,
            lbp_entropy,
            color_std,
        ]]
    )
    probs = _SCENE_CLASSIFIER.predict_proba(meta_features)[0]
    best_idx = int(np.argmax(probs))
    predicted_label = str(_SCENE_CLASSIFIER.classes_[best_idx])
    confidence = float(probs[best_idx])

    return FeatureExtractionResult(
        hog_visualization=hog_vis_color,
        orb_overlay=orb_overlay,
        hog_vector_length=int(len(hog_vec)) if len(hog_vec) else expected_len,
        hog_orientation_bins=orientation_bins,
        orb_keypoints_count=len(keypoints),
        lbp_histogram=[round(float(x), 4) for x in lbp_hist],
        predicted_scene_profile=predicted_label,
        scene_confidence=round(confidence, 3),
        stats={
            "hog_vector_dim": int(len(hog_vec)),
            "hog_mean_magnitude": round(float(np.mean(hog_vec)), 4),
            "orb_keypoints": len(keypoints),
            "orb_descriptor_shape": list(descriptors.shape) if descriptors is not None else [0, 32],
            "lbp_entropy": round(lbp_entropy, 3),
            "sklearn_scene_profile": predicted_label,
            "sklearn_confidence": round(confidence, 3),
        },
    )
