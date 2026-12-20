"""Smart Meter Photo, 30s Video & IESCO Bill Reader (Gemini Vision Primary + OpenCV Fallback)."""

from __future__ import annotations

import base64
from collections import Counter
from dataclasses import dataclass
import json
import os
from pathlib import Path
import re
from typing import Any, List, Optional, Tuple

import cv2
import numpy as np
import requests

VIDEO_EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v", ".3gp"}
GEMINI_VISION_MODEL = os.getenv("GEMINI_VISION_MODEL", "gemini-2.5-flash")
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


def _prepare_gray(img_bgr: np.ndarray, max_width: int = 640) -> np.ndarray:
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    if w > max_width:
        scale = max_width / float(w)
        gray = cv2.resize(gray, (max_width, max(1, int(h * scale))), interpolation=cv2.INTER_AREA)
    elif h < 120 and w < 400:
        scale = max(120.0 / max(h, 1), 1.5)
        gray = cv2.resize(gray, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_CUBIC)
    return gray


def remove_glare_and_normalize(gray: np.ndarray) -> np.ndarray:
    work = np.minimum(gray, 235).astype(np.uint8)
    bg = cv2.GaussianBlur(work, (31, 31), 0)
    bg = np.clip(bg, 15, 255).astype(np.uint8)
    normalized = cv2.divide(work, bg, scale=245)
    clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8, 8))
    return clahe.apply(normalized)


def preprocess_meter_image(img_bgr: np.ndarray) -> np.ndarray:
    return remove_glare_and_normalize(_prepare_gray(img_bgr))


def _encode_jpeg_b64(img_bgr: np.ndarray, max_dim: int = 1024, quality: int = 85) -> str:
    h, w = img_bgr.shape[:2]
    longest = max(h, w)
    if longest > max_dim:
        scale = max_dim / float(longest)
        img_bgr = cv2.resize(img_bgr, (max(1, int(w * scale)), max(1, int(h * scale))), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", img_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        raise RuntimeError("Failed to encode image as JPEG.")
    return base64.b64encode(buf.tobytes()).decode("ascii")


def _call_gemini_vision(
    img_bgr: np.ndarray,
    last_known_kwh: Optional[float] = None,
    is_contact_sheet: bool = False,
) -> Optional[PhotoReadResult]:
    """Use free Gemini Vision API (GEMINI_API_KEY) to accurately read 7-segment LCDs, rotated photos & bills."""
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        return None

    b64_img = _encode_jpeg_b64(img_bgr, max_dim=1280 if is_contact_sheet else 1024)
    hint = (
        f" The previous meter reading was {last_known_kwh:.2f} kWh, so the new cumulative kWh reading should be >= {last_known_kwh:.2f}."
        if last_known_kwh and last_known_kwh > 0
        else ""
    )
    sheet_note = (
        "This image is a 2x3 grid of frames from a cycling electricity meter video. Find the frame showing cumulative kWh (often labeled kWh, 1.8.0, or 15.8.0) and ignore Date, Time, Voltage (~220-240V), or small kW screens."
        if is_contact_sheet
        else "This image may be rotated 90 degrees or have glass glare. It is either a Pakistani digital/AMI 7-segment electricity meter LCD or an IESCO/DISCO electricity bill."
    )
    prompt = (
        f"{sheet_note}{hint} "
        "Extract the cumulative meter reading in kWh (strip leading zeros, e.g. 000871 -> 871; for a bill, use PRESENT READING). "
        "Respond ONLY with raw JSON (no markdown fences): "
        '{"kwh": <number or null>, "screen_type": "kwh"|"bill"|"voltage"|"date"|"other", "note": "<brief explanation>"}'
    )

    url = f"https://generativelanguage.googleapis.com/v1beta/models/{GEMINI_VISION_MODEL}:generateContent?key={api_key}"
    payload = {
        "contents": [
            {
                "parts": [
                    {"text": prompt},
                    {"inline_data": {"mime_type": "image/jpeg", "data": b64_img}},
                ]
            }
        ],
        "generationConfig": {"temperature": 0.0, "maxOutputTokens": 180},
    }

    try:
        resp = requests.post(url, json=payload, timeout=25)
        resp.raise_for_status()
        body = resp.json()
        text = body["candidates"][0]["content"]["parts"][0]["text"].strip()
        # Strip accidental markdown code fences if present
        text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.IGNORECASE | re.DOTALL).strip()
        parsed = json.loads(text)
    except Exception as exc:
        return PhotoReadResult(
            detected_kwh=None,
            confidence=0.0,
            method="gemini_vision_error",
            candidates=[],
            qr_payload=None,
            validation_note=f"Gemini Vision API error: {exc}",
        )

    raw_kwh = parsed.get("kwh")
    screen_type = str(parsed.get("screen_type", "other"))
    note = str(parsed.get("note", "")).strip()

    if raw_kwh is None:
        return PhotoReadResult(
            detected_kwh=None,
            confidence=0.0,
            method=f"gemini_vision_{screen_type}",
            candidates=[],
            qr_payload=None,
            validation_note=note or f"Detected {screen_type} screen rather than kWh.",
        )

    val = float(raw_kwh)
    return PhotoReadResult(
        detected_kwh=val,
        confidence=0.96,
        method="gemini_vision_video" if is_contact_sheet else f"gemini_vision_{screen_type}",
        candidates=[val],
        qr_payload=None,
        validation_note=note or f"Read {val:g} kWh via Gemini Vision ({screen_type}).",
    )


def _build_video_contact_sheet(video_path: str | Path, num_frames: int = 6) -> np.ndarray:
    """Sample 6 evenly-spaced frames from a 15-30s video and stitch into one 2x3 JPEG grid."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video: {video_path}")

    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    frames: List[np.ndarray] = []
    try:
        if total >= num_frames:
            indices = [int(i * (total - 1) / (num_frames - 1)) for i in range(num_frames)]
            for idx in indices:
                cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
                ok, frame = cap.read()
                if ok and frame is not None:
                    frames.append(frame)
        else:
            while len(frames) < num_frames:
                ok, frame = cap.read()
                if not ok:
                    break
                frames.append(frame)
    finally:
        cap.release()

    if not frames:
        raise RuntimeError("Could not decode any frames from video.")

    tile_w, tile_h = 420, 320
    tiles: List[np.ndarray] = []
    for f in frames[:num_frames]:
        tiles.append(cv2.resize(f, (tile_w, tile_h), interpolation=cv2.INTER_AREA))
    while len(tiles) < 6:
        tiles.append(np.zeros((tile_h, tile_w, 3), dtype=np.uint8))

    row1 = np.hstack(tiles[0:3])
    row2 = np.hstack(tiles[3:6])
    return np.vstack([row1, row2])


def decode_bill_qr(img_bgr: np.ndarray) -> Optional[str]:
    detector = cv2.QRCodeDetector()
    data, _, _ = detector.detectAndDecode(img_bgr)
    return data.strip() if data and data.strip() else None


def parse_kwh_from_qr(qr_text: str) -> Optional[float]:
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
        return None, [], "No valid numeric kWh digits found. Set GEMINI_API_KEY for accurate 7-segment LCD & bill reading."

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
            f"Detected {unique_candidates}, none matched near {last_known_kwh:.2f} kWh.",
        )

    non_voltage = [v for v in unique_candidates if not (200.0 <= v <= 255.0)]
    pool = non_voltage if non_voltage else unique_candidates
    return max(pool), unique_candidates, "Selected largest numeric reading."


def _get_easyocr_reader() -> Any:
    global _EASYOCR_READER
    if _EASYOCR_READER is None:
        import easyocr
        _EASYOCR_READER = easyocr.Reader(["en"], gpu=False, verbose=False)
    return _EASYOCR_READER


def _run_ocr(enhanced_gray: np.ndarray) -> Tuple[List[str], List[float], str]:
    try:
        reader = _get_easyocr_reader()
        results = reader.readtext(enhanced_gray, allowlist="0123456789.:-/ ")
        return [r[1] for r in results], [float(r[2]) for r in results], "easyocr"
    except ImportError:
        pass

    try:
        import pytesseract

        cfg = "--oem 1 --psm 6 -c tessedit_char_whitelist=0123456789.:-/"
        text = pytesseract.image_to_string(enhanced_gray, config=cfg)
        tokens = [t.strip() for t in re.split(r"\s+", text) if t.strip()]
        return tokens, [0.75] * len(tokens), "pytesseract"
    except ImportError:
        pass

    raise RuntimeError("Set GEMINI_API_KEY (recommended) or install pytesseract/easyocr.")


def select_video_consensus(
    frame_hits: List[float],
    last_known_kwh: Optional[float] = None,
) -> Tuple[Optional[float], int]:
    if not frame_hits:
        return None, 0
    rounded = [round(v, 1) for v in frame_hits]
    counts = Counter(rounded)
    max_votes = max(counts.values())
    top_vals = [val for val, cnt in counts.items() if cnt == max_votes]
    if last_known_kwh is not None and last_known_kwh > 0:
        return min(top_vals, key=lambda v: abs(v - last_known_kwh)), max_votes
    return max(top_vals), max_votes


def read_meter_or_bill_photo(
    image_path: str | Path,
    last_known_kwh: Optional[float] = None,
    save_annotated_to: Optional[str | Path] = None,
) -> PhotoReadResult:
    """Read kWh from a meter LCD or bill photo (uses Gemini Vision first when GEMINI_API_KEY is set)."""
    img = cv2.imread(str(image_path))
    if img is None:
        raise FileNotFoundError(f"Could not open image: {image_path}")

    # 1. Primary: Gemini Vision API (handles 7-segment LCDs, 90-deg rotation, glare, and IESCO bills!)
    gem_res = _call_gemini_vision(img, last_known_kwh=last_known_kwh, is_contact_sheet=False)
    if gem_res is not None and gem_res.method != "gemini_vision_error":
        return gem_res

    # 2. Fallback: QR code + local OpenCV/Tesseract OCR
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
    if gem_res is not None and gem_res.method == "gemini_vision_error":
        note = f"{gem_res.validation_note} | Fallback: {note}"

    return PhotoReadResult(
        detected_kwh=best_kwh,
        confidence=avg_conf,
        method=engine,
        candidates=candidates,
        qr_payload=qr_payload,
        validation_note=note,
        annotated_image_path=None,
    )


def read_meter_video(
    video_path: str | Path,
    last_known_kwh: Optional[float] = None,
    sample_every_sec: float = 2.5,
    max_frames: int = 10,
) -> PhotoReadResult:
    """Read kWh from a 15-30s cycling meter video (1 fast Gemini Vision call on a 2x3 frame grid)."""
    if os.getenv("GEMINI_API_KEY", "").strip():
        sheet = _build_video_contact_sheet(video_path, num_frames=6)
        gem_res = _call_gemini_vision(sheet, last_known_kwh=last_known_kwh, is_contact_sheet=True)
        if gem_res is not None and gem_res.method != "gemini_vision_error":
            return gem_res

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
    engine_used = "pytesseract"

    try:
        while scanned < max_frames:
            ok, frame = cap.read()
            if not ok:
                break
            if frame_idx % step == 0:
                scanned += 1
                var_img = preprocess_meter_image(frame)
                raw_texts, confs, engine_used = _run_ocr(var_img)
                best_kwh, cands, _ = filter_meter_candidates(raw_texts, last_known_kwh=last_known_kwh)
                all_candidates.extend(cands)
                if best_kwh is not None:
                    frame_hits.append(best_kwh)
                    if confs:
                        all_confs.append(float(np.mean(confs)))
                    if len(frame_hits) >= 2:
                        break
            frame_idx += 1
    finally:
        cap.release()

    unique_cands = sorted(set(all_candidates))
    best_kwh, votes = select_video_consensus(frame_hits, last_known_kwh=last_known_kwh)
    avg_conf = round(float(np.mean(all_confs)), 2) if all_confs else 0.0
    note = (
        f"Scanned {scanned} frames — matched {best_kwh} kWh in {votes} frame(s)."
        if best_kwh is not None
        else f"Scanned {scanned} frames without finding kWh. Set GEMINI_API_KEY on Render for accurate 7-segment reading."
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
    if is_video_file(media_path):
        return read_meter_video(media_path, last_known_kwh=last_known_kwh)
    return read_meter_or_bill_photo(media_path, last_known_kwh=last_known_kwh)
