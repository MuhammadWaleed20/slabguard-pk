"""Optional zero-hardware meter photo digit reader (OpenCV + EasyOCR)."""

from __future__ import annotations

import re
import sys
from pathlib import Path
from typing import Optional


def extract_kwh_from_meter_photo(image_path: str | Path) -> Optional[float]:
    """Extract cumulative kWh reading from a cropped photo of a digital LCD electricity meter.

    Requires optional dependencies: `pip install opencv-python easyocr`.
    """
    try:
        import cv2
        import easyocr
    except ImportError as exc:
        raise RuntimeError(
            "Optional OCR packages not installed. Run: pip install opencv-python easyocr"
        ) from exc

    img = cv2.imread(str(image_path))
    if img is None:
        raise FileNotFoundError(f"Could not read image: {image_path}")

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray)

    reader = easyocr.Reader(["en"], gpu=False)
    results = reader.readtext(enhanced, allowlist="0123456789.", detail=0)
    candidates = []
    for text in results:
        cleaned = re.sub(r"[^0-9.]", "", text)
        if re.fullmatch(r"\d{3,6}(\.\d{1,2})?", cleaned):
            candidates.append(float(cleaned))

    return max(candidates) if candidates else None


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python scripts/meter_photo_ocr.py path/to/meter_photo.jpg")
        sys.exit(1)
    reading = extract_kwh_from_meter_photo(sys.argv[1])
    print(f"Detected meter reading: {reading} kWh" if reading is not None else "No valid kWh reading detected.")
