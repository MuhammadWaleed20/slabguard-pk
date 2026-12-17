"""Smart Meter Photo, 30s Video & Bill Reader for Pakistani Digital Meters (OpenCV + EasyOCR / Tesseract)."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from pathlib import Path
import re
from typing import Any, List, Optional, Tuple

import cv2
import numpy as np

VIDEO_EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v", ".3gp"}
_EASYOCR_READER: Any = None


@dataclass
class PhotoReadResult:
    detected_kwh: Optional[float]
    confidence: float
    method: str
    candidates: List[float]
    qr_payload: Optional[str]
    validation_note: str
    annotated_image_path: Optional[str] = None


def is_video_file(path: str | Path) -> bool:
    return Path(path).suffix.lower() in VIDEO_EXTENSIONS


def preprocess_meter_image(img_bgr: np.ndarray) -> np.ndarray:
    """Enhance contrast and reduce glass glare on Pakistani digital LCD meters."""
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    if w > 1200:
        scale = 1200.0 / w
        gray = cv2.resize(gray, (1200, int(h * scale)), interpolation=cv2.INTER_AREA)

    denoised = cv2.bilateralFilter(gray, d=7, sigmaColor=50, sigmaSpace=50)
    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
    return clahe.apply(denoised)


def decode_bill_qr(img_bgr: np.ndarray) -> Optional[str]:
    """Decode QR code from the new compact Pakistan DISCO electricity bill using OpenCV."""
    detector = cv2.QRCodeDetector()
    data, _, _ = detector.detectAndDecode(img_bgr)
    if data and data.strip():
        return data.strip()
    return None


def parse_kwh_from_qr(qr_text: str) -> Optional[float]:
    """Extract units consumed or present reading if encoded in bill QR text."""
    patterns = [
        r"(?:units[_\s-]*consumed|units|kwh)\s*[:=]\s*(\d+(?:\.\d+)?)",
        r"(?:present[_\s-]*reading)\s*[:=]\s*(\d+(?:\.\d+)?)",
    ]
    for pat in patterns:
        m = re.search(pat, qr_text, flags=re.IGNORECASE)
        if m:
            return float(m.group(1))
    return None


def filter_meter_candidates(
    raw_texts: List[str],
    last_known_kwh: Optional[float] = None,
    max_jump_kwh: float = 350.0,
) -> Tuple[Optional[float], List[float], str]:
    """Pick the true cumulative kWh reading while rejecting cycling Date/Time/Voltage screens."""
    candidates: List[float] = []
    for raw in raw_texts:
        txt = raw.strip()
        if re.search(r"\d{1,2}[-/:]\d{1,2}[-/:]\d{2,4}", txt):
            continue
        if txt.count(".") > 1:
            continue

        cleaned = re.sub(r"[^0-9.]", "", txt)
        if not re.fullmatch(r"\d{2,6}(?:\.\d{1,2})?", cleaned):
            continue
        val = float(cleaned)
        if val <= 0:
            continue
        candidates.append(val)

    unique_candidates = sorted(set(candidates))
    if not unique_candidates:
        return None, [], "No valid numeric kWh digits found—try taking a closer photo or video with less glare."

    if last_known_kwh is not None and last_known_kwh > 0:
        plausible = [
            v for v in unique_candidates
            if (last_known_kwh - 0.5) <= v <= (last_known_kwh + max_jump_kwh)
        ]
        if plausible:
            best = min(plausible, key=lambda v: abs(v - last_known_kwh))
            return best, unique_candidates, f"Validated against previous meter reading ({last_known_kwh:.2f} kWh)."
        return (
            None,
            unique_candidates,
            f"Detected {unique_candidates}, but none matched expected range near {last_known_kwh:.2f} kWh "
            "(meter may have been on Date/Time/Voltage screen).",
        )

    non_voltage = [v for v in unique_candidates if not (200.0 <= v <= 255.0)]
    pool = non_voltage if non_voltage else unique_candidates
    best = max(pool)
    return best, unique_candidates, "Selected largest numeric reading (set your previous meter reading for strict validation)."


def _get_easyocr_reader() -> Any:
    global _EASYOCR_READER
    if _EASYOCR_READER is None:
        import easyocr
        _EASYOCR_READER = easyocr.Reader(["en"], gpu=False, verbose=False)
    return _EASYOCR_READER


def _run_ocr(enhanced_gray: np.ndarray) -> Tuple[List[str], List[float], str]:
    """Run cached EasyOCR -> pytesseract fallback to extract digit strings."""
    try:
        reader = _get_easyocr_reader()
        results = reader.readtext(enhanced_gray, allowlist="0123456789.:-/ ")
        texts = [r[1] for r in results]
        confs = [float(r[2]) for r in results]
        return texts, confs, "easyocr"
    except ImportError:
        pass

    try:
        import pytesseract

        cfg = "--psm 6 -c tessedit_char_whitelist=0123456789.:-/"
        text = pytesseract.image_to_string(enhanced_gray, config=cfg)
        tokens = [t.strip() for t in re.split(r"\s+", text) if t.strip()]
        return tokens, [0.75] * len(tokens), "pytesseract"
    except ImportError:
        pass

    raise RuntimeError(
        "No OCR backend installed. Run `pip install easyocr` (recommended) or `pip install pytesseract`."
    )


def select_video_consensus(
    frame_hits: List[float],
    last_known_kwh: Optional[float] = None,
) -> Tuple[Optional[float], int]:
    """Pick the most consistent kWh reading across sampled video frames."""
    if not frame_hits:
        return None, 0
    # Bucket near-identical readings to 1 decimal place for voting
    rounded = [round(v, 1) for v in frame_hits]
    counts = Counter(rounded)
    max_votes = max(counts.values())
    top_vals = [val for val, cnt in counts.items() if cnt == max_votes]
    if last_known_kwh is not None and last_known_kwh > 0:
        best = min(top_vals, key=lambda v: abs(v - last_known_kwh))
    else:
        best = max(top_vals)
    return best, max_votes


def read_meter_or_bill_photo(
    image_path: str | Path,
    last_known_kwh: Optional[float] = None,
    save_annotated_to: Optional[str | Path] = None,
) -> PhotoReadResult:
    """Read kWh units from a photo of a Pakistani electricity meter LCD or new compact bill."""
    img = cv2.imread(str(image_path))
    if img is None:
        raise FileNotFoundError(f"Could not open image: {image_path}")

    qr_payload = decode_bill_qr(img)
    if qr_payload:
        qr_kwh = parse_kwh_from_qr(qr_payload)
        if qr_kwh is not None:
            return PhotoReadResult(
                detected_kwh=qr_kwh,
                confidence=0.99,
                method="bill_qr_code",
                candidates=[qr_kwh],
                qr_payload=qr_payload,
                validation_note="Decoded directly from electricity bill QR code.",
            )

    enhanced = preprocess_meter_image(img)
    raw_texts, confs, engine = _run_ocr(enhanced)
    best_kwh, candidates, note = filter_meter_candidates(raw_texts, last_known_kwh=last_known_kwh)
    avg_conf = round(float(np.mean(confs)), 2) if confs else 0.0

    annotated_path = None
    if save_annotated_to is not None:
        out = img.copy()
        label = f"Detected: {best_kwh} kWh" if best_kwh is not None else "No valid kWh"
        cv2.putText(out, label, (20, 45), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 220, 120), 3)
        cv2.imwrite(str(save_annotated_to), out)
        annotated_path = str(save_annotated_to)

    return PhotoReadResult(
        detected_kwh=best_kwh,
        confidence=avg_conf,
        method=engine,
        candidates=candidates,
        qr_payload=qr_payload,
        validation_note=note,
        annotated_image_path=annotated_path,
    )


def read_meter_video(
    video_path: str | Path,
    last_known_kwh: Optional[float] = None,
    sample_every_sec: float = 1.5,
    max_frames: int = 24,
) -> PhotoReadResult:
    """Scan a 15-30s video of a cycling Pakistani AMI/digital meter and extract the kWh screen."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    if fps <= 1.0 or fps > 120.0:
        fps = 30.0
    step = max(1, int(round(fps * sample_every_sec)))

    frame_idx = 0
    scanned = 0
    frame_hits: List[float] = []
    all_candidates: List[float] = []
    all_confs: List[float] = []
    engine_used = "easyocr"

    try:
        while scanned < max_frames:
            ok, frame = cap.read()
            if not ok:
                break
            if frame_idx % step == 0:
                scanned += 1
                enhanced = preprocess_meter_image(frame)
                raw_texts, confs, engine_used = _run_ocr(enhanced)
                best_kwh, cands, _ = filter_meter_candidates(raw_texts, last_known_kwh=last_known_kwh)
                all_candidates.extend(cands)
                if best_kwh is not None:
                    frame_hits.append(best_kwh)
                    if confs:
                        all_confs.append(float(np.mean(confs)))
            frame_idx += 1
    finally:
        cap.release()

    unique_cands = sorted(set(all_candidates))
    best_kwh, votes = select_video_consensus(frame_hits, last_known_kwh=last_known_kwh)
    avg_conf = round(float(np.mean(all_confs)), 2) if all_confs else 0.0

    if best_kwh is not None:
        note = f"Scanned {scanned} frames — matched {best_kwh} kWh in {votes} frame(s)."
        if last_known_kwh:
            note += f" Validated against cycle start ({last_known_kwh:.2f} kWh)."
    else:
        note = (
            f"Scanned {scanned} frames (seen digits: {unique_cands[:8]}), but no reading matched near "
            f"{last_known_kwh:.2f} kWh. Hold the phone steady on the LCD for 20-30s."
            if last_known_kwh
            else f"Scanned {scanned} frames without finding a clear kWh screen. Try holding steady with less glare."
        )

    return PhotoReadResult(
        detected_kwh=best_kwh,
        confidence=avg_conf,
        method=f"video_{engine_used}",
        candidates=unique_cands[:15],
        qr_payload=None,
        validation_note=note,
    )


def read_meter_media(
    media_path: str | Path,
    last_known_kwh: Optional[float] = None,
) -> PhotoReadResult:
    """Automatically handle either a meter/bill photo or a 15-30s meter video."""
    if is_video_file(media_path):
        return read_meter_video(media_path, last_known_kwh=last_known_kwh)
    return read_meter_or_bill_photo(media_path, last_known_kwh=last_known_kwh)
