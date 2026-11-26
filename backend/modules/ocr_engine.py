"""Module 8: OCR Integration (Tesseract OCR text extraction from images and video frame ROIs)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np
import pytesseract

from backend.config import find_tesseract_cmd


@dataclass
class OCRResult:
    """Container for extracted text, word-level bounding boxes, and preprocessed ROI image."""

    annotated_frame: np.ndarray
    preprocessed_ocr: np.ndarray
    extracted_text: str
    words: list[dict[str, Any]]
    stats: dict[str, Any]


class OCREngine:
    """Tesseract OCR wrapper with surveillance text/license-plate preprocessing."""

    def __init__(self) -> None:
        self._cmd = find_tesseract_cmd()
        if self._cmd:
            pytesseract.pytesseract.tesseract_cmd = self._cmd

    @property
    def is_available(self) -> bool:
        """Return True if the Tesseract OCR binary is accessible."""
        if not self._cmd:
            self._cmd = find_tesseract_cmd()
            if self._cmd:
                pytesseract.pytesseract.tesseract_cmd = self._cmd
        return self._cmd is not None

    @staticmethod
    def preprocess_for_ocr(image: np.ndarray) -> np.ndarray:
        """Upscale, denoise, and apply Otsu binarization for crisp OCR accuracy."""
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image.copy()
        upscaled = cv2.resize(gray, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
        denoised = cv2.bilateralFilter(upscaled, 7, 50, 50)
        _, thresh = cv2.threshold(denoised, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        return thresh

    def extract_text(
        self,
        image: np.ndarray,
        min_confidence: int = 40,
        rois: list[list[int]] | None = None,
        draw: bool = True,
    ) -> OCRResult:
        """Extract text from full frame or specified bounding-box ROIs using Tesseract OCR."""
        annotated = image.copy()
        preprocessed = self.preprocess_for_ocr(image)

        if not self.is_available:
            return OCRResult(
                annotated_frame=annotated,
                preprocessed_ocr=preprocessed,
                extracted_text="",
                words=[],
                stats={
                    "available": False,
                    "word_count": 0,
                    "error": "Tesseract OCR binary not found on system PATH. Install UB-Mannheim Tesseract OCR or set TESSERACT_CMD.",
                },
            )

        words: list[dict[str, Any]] = []
        regions_to_scan: list[tuple[int, int, np.ndarray]] = []

        if rois:
            h, w = image.shape[:2]
            for x1, y1, x2, y2 in rois[:6]:
                cx1, cy1 = max(0, int(x1)), max(0, int(y1))
                cx2, cy2 = min(w, int(x2)), min(h, int(y2))
                if (cx2 - cx1) >= 24 and (cy2 - cy1) >= 16:
                    regions_to_scan.append((cx1, cy1, image[cy1:cy2, cx1:cx2]))

        if not regions_to_scan:
            regions_to_scan.append((0, 0, image))

        seen_texts: set[str] = set()
        for ox, oy, crop in regions_to_scan:
            proc = self.preprocess_for_ocr(crop)
            data = pytesseract.image_to_data(proc, output_type=pytesseract.Output.DICT, config="--psm 6")
            n_items = len(data.get("text", []))
            for i in range(n_items):
                txt = str(data["text"][i]).strip()
                if not txt:
                    continue
                try:
                    conf = float(data["conf"][i])
                except (ValueError, TypeError):
                    conf = -1.0
                if conf < min_confidence:
                    continue

                wx = ox + int(data["left"][i] / 2.0)
                wy = oy + int(data["top"][i] / 2.0)
                ww = max(1, int(data["width"][i] / 2.0))
                wh = max(1, int(data["height"][i] / 2.0))

                dedup_key = f"{txt}@{wx // 10}_{wy // 10}"
                if dedup_key in seen_texts:
                    continue
                seen_texts.add(dedup_key)

                words.append(
                    {
                        "text": txt,
                        "confidence": round(conf, 1),
                        "bbox": [wx, wy, ww, wh],
                    }
                )
                if draw:
                    cv2.rectangle(annotated, (wx, wy), (wx + ww, wy + wh), (255, 110, 220), 2)
                    cv2.putText(
                        annotated,
                        txt,
                        (wx, max(14, wy - 4)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.45,
                        (255, 110, 220),
                        1,
                        cv2.LINE_AA,
                    )

        full_text = " ".join(w["text"] for w in words)
        return OCRResult(
            annotated_frame=annotated,
            preprocessed_ocr=preprocessed,
            extracted_text=full_text,
            words=words,
            stats={
                "available": True,
                "word_count": len(words),
                "extracted_text": full_text,
            },
        )
