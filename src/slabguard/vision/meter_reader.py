"""Smart Meter Photo, 30s Video & Bill Reader with 3-Pass OpenCV Glare Removal."""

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


def _prepare_gray(img_bgr: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    if w > 1200:
        scale = 1200.0 / w
        gray = cv2.resize(gray, (1200, int(h * scale)), interpolation=cv2.INTER_AREA)
    elif h < 160 and w < 600:
        scale = max(160.0 / max(h, 1), 1.5)
        gray = cv2.resize(gray, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_CUBIC)
    return gray


def remove_glare_and_normalize(gray: np.ndarray) -> np.ndarray:
    """Suppress specular white glare spots and flatten uneven shadows/lighting."""
    # 1. Softly inpaint blown-out pure-white glare patches
    glare_mask = (gray >= 238).astype(np.uint8) * 255
    if np.count_nonzero(glare_mask) > 0 and np.count_nonzero(glare_mask) < (gray.size * 0.25):
        glare_mask = cv2.dilate(glare_mask, np.ones((3, 3), np.uint8), iterations=1)
        work = cv2.inpaint(gray, glare_mask, inpaintRadius=3, flags=cv2.INPAINT_TELEA)
    else:
        work = gray.copy()

    # 2. Estimate uneven illumination/shadow background and divide it out
    kernel_size = max(21, (min(work.shape[:2]) // 10) | 1)
    kernel_size = min(kernel_size, 51)
    bg_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
    bg = cv2.morphologyEx(work, cv2.MORPH_CLOSE, bg_kernel)
    bg = cv2.GaussianBlur(bg, (21, 21), 0)
    bg = np.clip(bg, 1, 255).astype(np.uint8)

    normalized = cv2.divide(work, bg, scale=255)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    return clahe.apply(normalized)


def build_adaptive_7seg(norm_gray: np.ndarray) -> np.ndarray:
    """Adaptive local thresholding + 7-segment bar closing for harsh glare/shadows."""
    blur = cv2.GaussianBlur(norm_gray, (3, 3), 0)
    block = max(15, (min(blur.shape[:2]) // 8) | 1)
    block = min(block, 41)
    binary = cv2.adaptiveThreshold(
        blur,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        blockSize=block,
        C=9,
    )
    # Slightly thicken dark 7-segment bars so tiny segment gaps connect into solid digits
    kernel = np.ones((2, 2), np.uint8)
    closed_digits = cv2.erode(binary, kernel, iterations=1)
    return closed_digits


def preprocess_meter_image(img_bgr: np.ndarray) -> np.ndarray:
    """Default glare-reduced preprocessing for Pakistani digital LCD meters."""
    gray = _prepare_gray(img_bgr)
    return remove_glare_and_normalize(gray)


def build_glare_free_variants(img_bgr: np.ndarray) -> List[Tuple[str, np.ndarray]]:
    """Generate 3 complementary glare-fighting views for robust LCD OCR."""
    gray = _prepare_gray(img_bgr)
    norm = remove_glare_and_normalize(gray)
    seg7 = build_adaptive_7seg(norm)

    denoised = cv2.bilateralFilter(gray, d=7, sigmaColor=50, sigmaSpace=50)
    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8)).apply(denoised)

    return [
        ("glare_norm", norm),
        ("adaptive_7seg", seg7),
        ("clahe", clahe),
    ]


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
        # Strip leading zeros from 8-digit AMI LCD displays (e.g. 00000855 -> 855)
        if "." in cleaned:
            whole, frac = cleaned.split(".", 1)
            cleaned = f"{whole.lstrip('0') or '0'}.{frac}"
        else:
            cleaned = cleaned.lstrip("0")

        if not re.fullmatch(r"\d{2,6}(?:\.\d{1,2})?", cleaned):
            continue
        val = float(cleaned)
        if val <= 0:
            continue
        candidates.append(val)

    unique_candidates = sorted(set(candidates))
    if not unique_candidates:
        return None, [], "No valid numeric kWh digits found—try shading direct sunlight and tilting slightly."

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

    best_kwh: Optional[float] = None
    candidates: List[float] = []
    note = ""
    engine = "easyocr"
    matched_pass = ""
    avg_conf = 0.0

    rotations = [None, cv2.ROTATE_90_COUNTERCLOCKWISE, cv2.ROTATE_90_CLOCKWISE]
    for rot in rotations:
        probe = cv2.rotate(img, rot) if rot is not None else img
        for variant_name, variant_img in build_glare_free_variants(probe):
            raw_texts, confs, engine = _run_ocr(variant_img)
            cand_kwh, cands, cand_note = filter_meter_candidates(raw_texts, last_known_kwh=last_known_kwh)
            if cand_kwh is not None:
                best_kwh, candidates, note = cand_kwh, cands, cand_note
                matched_pass = variant_name
                avg_conf = round(float(np.mean(confs)), 2) if confs else 0.0
                break
            if not candidates and cands:
                candidates, note = cands, cand_note
            elif not note:
                note = cand_note
        if best_kwh is not None:
            break

    if matched_pass:
        note = f"[{matched_pass}] {note}"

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
        method=f"{engine}_{matched_pass}" if matched_pass else engine,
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
    """Scan a 15-30s video of a cycling Pakistani AMI/digital meter with glare removal."""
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
                variants = build_glare_free_variants(frame)[:2]  # glare_norm + adaptive_7seg
                for _, var_img in variants:
                    raw_texts, confs, engine_used = _run_ocr(var_img)
                    best_kwh, cands, _ = filter_meter_candidates(raw_texts, last_known_kwh=last_known_kwh)
                    all_candidates.extend(cands)
                    if best_kwh is not None:
                        frame_hits.append(best_kwh)
                        if confs:
                            all_confs.append(float(np.mean(confs)))
                        break
            frame_idx += 1
    finally:
        cap.release()

    unique_cands = sorted(set(all_candidates))
    best_kwh, votes = select_video_consensus(frame_hits, last_known_kwh=last_known_kwh)
    avg_conf = round(float(np.mean(all_confs)), 2) if all_confs else 0.0

    if best_kwh is not None:
        note = f"Scanned {scanned} glare-cleaned frames — matched {best_kwh} kWh in {votes} frame(s)."
        if last_known_kwh:
            note += f" Validated against cycle start ({last_known_kwh:.2f} kWh)."
    else:
        note = (
            f"Scanned {scanned} frames (seen digits: {unique_cands[:8]}), but no reading matched near "
            f"{last_known_kwh:.2f} kWh. Shade direct sunlight and hold steady on the LCD for 20-30s."
            if last_known_kwh
            else f"Scanned {scanned} frames without finding a clear kWh screen. Shade sunlight and retry."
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
