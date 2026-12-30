"""Daily Meter Photo, 30s Video & Bill Reader with Auto Brightness/Glare Enhancement + 4-Model Gemini Failover."""

from __future__ import annotations

import base64
from dataclasses import dataclass
import json
import os
from pathlib import Path
import re
from typing import Any, List, Optional, Tuple

import cv2
import numpy as np
import requests

from slabguard.config import GEMINI_VISION_MODELS, load_dotenv_file
from slabguard.vision.video_units_extractor import extract_kwh_units_frame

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
    raw_digits: Optional[str] = None
    model_used: Optional[str] = None
    enhanced_image_b64: Optional[str] = None
    best_frame_index: Optional[int] = None


def is_video_file(path: str | Path) -> bool:
    return Path(path).suffix.lower() in VIDEO_EXTENSIONS


def _apply_rotation(img_bgr: np.ndarray, rotate_deg: int = 0) -> np.ndarray:
    deg = int(rotate_deg) % 360
    if deg == 90:
        return cv2.rotate(img_bgr, cv2.ROTATE_90_CLOCKWISE)
    if deg == 180:
        return cv2.rotate(img_bgr, cv2.ROTATE_180)
    if deg == 270:
        return cv2.rotate(img_bgr, cv2.ROTATE_90_COUNTERCLOCKWISE)
    return img_bgr


def enhance_meter_for_viewing(img_bgr: np.ndarray, max_dim: int = 1024) -> np.ndarray:
    """Auto-adjust brightness, tame glare, boost LCD contrast, and sharpen digits for both humans and Gemini."""
    h, w = img_bgr.shape[:2]
    longest = max(h, w)
    work = img_bgr.copy()
    if longest > max_dim:
        scale = max_dim / float(longest)
        work = cv2.resize(work, (max(1, int(w * scale)), max(1, int(h * scale))), interpolation=cv2.INTER_AREA)

    lab = cv2.cvtColor(work, cv2.COLOR_BGR2LAB)
    l_chan, a_chan, b_chan = cv2.split(lab)
    mean_l = float(np.mean(l_chan))

    if mean_l < 95:
        gamma = 0.62
    elif mean_l < 120:
        gamma = 0.78
    elif mean_l > 195:
        gamma = 1.25
    else:
        gamma = 0.92

    lut = np.array([min(255, int(((i / 255.0) ** gamma) * 255.0)) for i in range(256)], dtype=np.uint8)
    l_gamma = cv2.LUT(l_chan, lut)

    clahe = cv2.createCLAHE(clipLimit=2.4, tileGridSize=(8, 8))
    l_clahe = clahe.apply(l_gamma)

    enhanced = cv2.cvtColor(cv2.merge((l_clahe, a_chan, b_chan)), cv2.COLOR_LAB2BGR)
    blurred = cv2.GaussianBlur(enhanced, (0, 0), sigmaX=1.4)
    sharpened = cv2.addWeighted(enhanced, 1.35, blurred, -0.35, 0)
    return sharpened


def _prepare_gray(img_bgr: np.ndarray, max_width: int = 640) -> np.ndarray:
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    if w > max_width:
        scale = max_width / float(w)
        gray = cv2.resize(gray, (max_width, max(1, int(h * scale))), interpolation=cv2.INTER_AREA)
    return gray


def preprocess_meter_image(img_bgr: np.ndarray) -> np.ndarray:
    enhanced = enhance_meter_for_viewing(img_bgr, max_dim=640)
    return _prepare_gray(enhanced, max_width=640)


def _encode_jpeg_b64(img_bgr: np.ndarray, max_dim: int = 1024, quality: int = 86) -> str:
    h, w = img_bgr.shape[:2]
    longest = max(h, w)
    if longest > max_dim:
        scale = max_dim / float(longest)
        img_bgr = cv2.resize(img_bgr, (max(1, int(w * scale)), max(1, int(h * scale))), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", img_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        raise RuntimeError("Failed to encode image as JPEG.")
    return base64.b64encode(buf.tobytes()).decode("ascii")


def _parse_json_response(text: str) -> Optional[dict]:
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip(), flags=re.IGNORECASE | re.DOTALL).strip()
    try:
        return json.loads(cleaned)
    except Exception:
        match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
        if match:
            try:
                return json.loads(match.group(0))
            except Exception:
                return None
    return None


def _extract_kwh_value(parsed: dict) -> Optional[float]:
    raw_kwh = parsed.get("kwh")
    if raw_kwh is not None and str(raw_kwh).strip() not in ("", "null", "None"):
        try:
            return float(str(raw_kwh).strip().replace(",", ""))
        except ValueError:
            pass
    raw_digits = str(parsed.get("raw_digits") or "").strip()
    cleaned = re.sub(r"[^0-9.]", "", raw_digits)
    if cleaned and cleaned != ".":
        try:
            return float(cleaned)
        except ValueError:
            pass
    return None


def _call_gemini_vision(
    enhanced_bgr: np.ndarray,
    is_contact_sheet: bool = False,
    api_key: Optional[str] = None,
) -> Optional[PhotoReadResult]:
    """Call Gemini Vision API with automatic 4-model failover (1 primary + 3 spare models)."""
    if not os.getenv("GEMINI_API_KEY", "").strip():
        load_dotenv_file()
    effective_key = (api_key or os.getenv("GEMINI_API_KEY", "")).strip()
    if not effective_key or effective_key == "paste_your_gemini_api_key_here":
        return None

    b64_img = _encode_jpeg_b64(enhanced_bgr, max_dim=1280 if is_contact_sheet else 1024)
    sheet_note = (
        "This image is a 2x3 grid of frames from a cycling electricity meter video. Find the frame showing cumulative kWh (labeled kWh, 1.8.0, or 15.8.0) and ignore Date, Time, Voltage (~220-240V), or small kW screens."
        if is_contact_sheet
        else "This brightness-enhanced image is either a Pakistani digital/AMI 7-segment electricity meter LCD (possibly rotated sideways) or an electricity bill."
    )
    prompt = (
        f"{sheet_note} "
        "Carefully inspect every single 7-segment LCD digit one by one (if the meter is rotated 90 degrees clockwise, read the digits from top to bottom). "
        "Do NOT guess or invent decimals if no decimal point is lit. "
        "First transcribe the exact full digit string including leading zeros into raw_digits (for example '000871' or '00000855'), then strip leading zeros for kwh (for a printed bill, use PRESENT READING). "
        "Respond ONLY with JSON: "
        '{"raw_digits": "<string>", "kwh": <number or null>, "screen_type": "kwh"|"bill"|"voltage"|"date"|"other", "best_frame_index": <1-based integer tile index or null>, "note": "<brief explanation>"}'
    )

    payload = {
        "contents": [
            {
                "parts": [
                    {"text": prompt},
                    {"inline_data": {"mime_type": "image/jpeg", "data": b64_img}},
                ]
            }
        ],
        "generationConfig": {
            "temperature": 0.0,
            "maxOutputTokens": 256,
            "responseMimeType": "application/json",
        },
    }
    headers = {
        "Content-Type": "application/json",
        "x-goog-api-key": effective_key,
    }

    models_to_try = list(dict.fromkeys(GEMINI_VISION_MODELS))
    best_null_result: Optional[PhotoReadResult] = None
    errors: List[str] = []

    for idx, model_name in enumerate(models_to_try):
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model_name}:generateContent"
        try:
            resp = requests.post(url, headers=headers, json=payload, timeout=22)
            if resp.status_code in (400, 404, 429, 500, 502, 503, 504):
                errors.append(f"{model_name} (HTTP {resp.status_code})")
                continue
            resp.raise_for_status()
            body = resp.json()
            parts = body.get("candidates", [{}])[0].get("content", {}).get("parts", [])
            text = " ".join(p.get("text", "") for p in parts if isinstance(p, dict) and p.get("text")).strip()
            parsed = _parse_json_response(text)
            if not parsed:
                errors.append(f"{model_name} (invalid JSON)")
                continue

            used_model = model_name if idx == 0 else f"{model_name} (spare #{idx})"
            val = _extract_kwh_value(parsed)
            raw_digits = str(parsed.get("raw_digits") or "").strip() or None
            screen_type = str(parsed.get("screen_type", "other"))
            note = str(parsed.get("note", "")).strip()
            raw_idx = parsed.get("best_frame_index")
            try:
                best_idx = int(raw_idx) if raw_idx is not None else None
            except (TypeError, ValueError):
                best_idx = None

            if val is not None:
                return PhotoReadResult(
                    detected_kwh=val,
                    confidence=0.96,
                    method="gemini_video" if is_contact_sheet else f"gemini_{screen_type}",
                    candidates=[val],
                    qr_payload=None,
                    validation_note=note or f"Read {val:g} kWh.",
                    raw_digits=raw_digits,
                    model_used=used_model,
                    enhanced_image_b64=b64_img,
                    best_frame_index=best_idx,
                )

            # Model returned null — save as fallback but let spare models try too
            if best_null_result is None:
                best_null_result = PhotoReadResult(
                    detected_kwh=None,
                    confidence=0.0,
                    method=f"gemini_{screen_type}",
                    candidates=[],
                    qr_payload=None,
                    validation_note=note or f"Detected {screen_type} screen rather than kWh.",
                    raw_digits=raw_digits,
                    model_used=used_model,
                    enhanced_image_b64=b64_img,
                    best_frame_index=best_idx,
                )
        except Exception as exc:
            errors.append(f"{model_name} ({type(exc).__name__})")
            continue

    if best_null_result is not None:
        return best_null_result

    return PhotoReadResult(
        detected_kwh=None,
        confidence=0.0,
        method="gemini_vision_error",
        candidates=[],
        qr_payload=None,
        validation_note=f"Automatic reader unavailable ({', '.join(errors)}).",
        enhanced_image_b64=b64_img,
    )


def _build_video_contact_sheet(video_path: str | Path, num_frames: int = 6) -> np.ndarray:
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
                    frames.append(enhance_meter_for_viewing(frame, max_dim=480))
        else:
            while len(frames) < num_frames:
                ok, frame = cap.read()
                if not ok:
                    break
                frames.append(enhance_meter_for_viewing(frame, max_dim=480))
    finally:
        cap.release()

    if not frames:
        raise RuntimeError("Could not decode any frames from video.")

    tile_w, tile_h = 420, 320
    tiles = [cv2.resize(f, (tile_w, tile_h), interpolation=cv2.INTER_AREA) for f in frames[:num_frames]]
    while len(tiles) < 6:
        tiles.append(np.zeros((tile_h, tile_w, 3), dtype=np.uint8))

    return np.vstack([np.hstack(tiles[0:3]), np.hstack(tiles[3:6])])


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
    candidates: List[float] = []
    for raw in raw_texts:
        txt = raw.strip()
        if re.search(r"\d{1,2}[-/:]\d{1,2}[-/:]\d{2,4}", txt) or txt.count(".") > 1:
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
        if val > 0:
            candidates.append(val)

    unique = sorted(set(candidates))
    if not unique:
        return None, [], "Could not detect digits offline. Make sure GEMINI_API_KEY is saved in your .env file."

    if last_known_kwh is not None and last_known_kwh > 0:
        plausible = [v for v in unique if (last_known_kwh - 0.5) <= v <= (last_known_kwh + max_jump_kwh)]
        if plausible:
            best = min(plausible, key=lambda v: abs(v - last_known_kwh))
            return best, unique, f"Validated against previous reading ({last_known_kwh:.2f} kWh)."
        return None, unique, f"Detected {unique}, none matched near {last_known_kwh:.2f} kWh."

    non_voltage = [v for v in unique if not (200.0 <= v <= 255.0)]
    return max(non_voltage if non_voltage else unique), unique, "Selected largest numeric reading."


def _run_ocr(enhanced_gray: np.ndarray) -> Tuple[List[str], List[float], str]:
    global _EASYOCR_READER
    try:
        if _EASYOCR_READER is None:
            import easyocr
            _EASYOCR_READER = easyocr.Reader(["en"], gpu=False, verbose=False)
        results = _EASYOCR_READER.readtext(enhanced_gray, allowlist="0123456789.:-/ ")
        return [r[1] for r in results], [float(r[2]) for r in results], "easyocr"
    except ImportError:
        pass

    try:
        import pytesseract
        cfg = "--oem 1 --psm 6 -c tessedit_char_whitelist=0123456789.:-/"
        tokens = [t.strip() for t in re.split(r"\s+", pytesseract.image_to_string(enhanced_gray, config=cfg)) if t.strip()]
        return tokens, [0.75] * len(tokens), "pytesseract"
    except ImportError:
        pass

    return [], [], "none"


def read_meter_or_bill_photo(
    image_path: str | Path,
    last_known_kwh: Optional[float] = None,
    save_annotated_to: Optional[str | Path] = None,
    api_key: Optional[str] = None,
    rotate_deg: int = 0,
) -> PhotoReadResult:
    img = cv2.imread(str(image_path))
    if img is None:
        raise FileNotFoundError(f"Could not open image: {image_path}")

    img = _apply_rotation(img, rotate_deg)
    enhanced_bgr = enhance_meter_for_viewing(img, max_dim=1024)
    enhanced_b64 = _encode_jpeg_b64(enhanced_bgr, max_dim=900)

    # 1. Primary: Gemini Vision with 4-model automatic failover
    gem_res = _call_gemini_vision(enhanced_bgr, is_contact_sheet=False, api_key=api_key)
    if gem_res is not None and gem_res.detected_kwh is not None:
        gem_res.enhanced_image_b64 = enhanced_b64
        return gem_res

    # 2. Fallback: Bill QR + offline OCR
    qr_payload = decode_bill_qr(enhanced_bgr)
    if qr_payload:
        qr_kwh = parse_kwh_from_qr(qr_payload)
        if qr_kwh is not None:
            return PhotoReadResult(
                detected_kwh=qr_kwh,
                confidence=0.99,
                method="bill_qr_code",
                candidates=[qr_kwh],
                qr_payload=qr_payload,
                validation_note="Decoded from bill QR code.",
                enhanced_image_b64=enhanced_b64,
            )

    raw_texts, confs, engine = _run_ocr(_prepare_gray(enhanced_bgr))
    if raw_texts:
        best_kwh, candidates, note = filter_meter_candidates(raw_texts, last_known_kwh=last_known_kwh)
        if best_kwh is not None:
            return PhotoReadResult(
                detected_kwh=best_kwh,
                confidence=round(float(np.mean(confs)), 2) if confs else 0.0,
                method=engine,
                candidates=candidates,
                qr_payload=qr_payload,
                validation_note=note,
                enhanced_image_b64=enhanced_b64,
            )

    if gem_res is None:
        note = "Automatic photo reading is not configured on the server yet (add GEMINI_API_KEY in .env and restart), or enter the reading manually."
    else:
        note = gem_res.validation_note

    return PhotoReadResult(
        detected_kwh=None,
        confidence=0.0,
        method=gem_res.method if gem_res else "no_key",
        candidates=[],
        qr_payload=qr_payload,
        validation_note=note,
        enhanced_image_b64=enhanced_b64,
    )


def _build_distinct_contact_sheet(distinct_frames: List[Tuple[float, np.ndarray, np.ndarray]]) -> np.ndarray:
    tile_w, tile_h = 420, 320
    tiles: List[np.ndarray] = []
    for idx, (ts, frame_bgr, _crop) in enumerate(distinct_frames[:6], start=1):
        enh = enhance_meter_for_viewing(frame_bgr, max_dim=480)
        tile = cv2.resize(enh, (tile_w, tile_h), interpolation=cv2.INTER_AREA)
        cv2.rectangle(tile, (6, 6), (92, 34), (0, 0, 0), -1)
        cv2.putText(tile, f"#{idx} {ts:.1f}s", (12, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (0, 255, 180), 2)
        tiles.append(tile)
    while len(tiles) < 6:
        tiles.append(np.zeros((tile_h, tile_w, 3), dtype=np.uint8))
    return np.vstack([np.hstack(tiles[0:3]), np.hstack(tiles[3:6])])


def read_meter_video(
    video_path: str | Path,
    last_known_kwh: Optional[float] = None,
    api_key: Optional[str] = None,
    rotate_deg: int = 0,
) -> PhotoReadResult:
    """Extract ONLY the sharpest Total kWh Units photo from a cycling meter video and read it."""
    try:
        extracted = extract_kwh_units_frame(video_path, rotate_deg=rotate_deg, sample_fps=2.0)
    except Exception:
        # Fallback to legacy 6-frame contact sheet if video cannot be parsed by extractor
        sheet = _build_video_contact_sheet(video_path, num_frames=6)
        enhanced_b64 = _encode_jpeg_b64(sheet, max_dim=1100)
        gem_res = _call_gemini_vision(sheet, is_contact_sheet=True, api_key=api_key)
        if gem_res is not None and gem_res.detected_kwh is not None:
            gem_res.enhanced_image_b64 = enhanced_b64
            return gem_res
        note = gem_res.validation_note if gem_res else "Add GEMINI_API_KEY in .env to scan 30s meter videos."
        return PhotoReadResult(
            detected_kwh=None, confidence=0.0, method="video_no_key",
            candidates=[], qr_payload=None, validation_note=note, enhanced_image_b64=enhanced_b64,
        )

    # Path A: Verified kWh / 1.8.0 / 15.8.0 Units frame isolated directly!
    if extracted.verified_kwh_screen:
        units_enh = enhance_meter_for_viewing(extracted.frame_bgr, max_dim=1024)
        units_b64 = _encode_jpeg_b64(units_enh, max_dim=960)
        gem_res = _call_gemini_vision(units_enh, is_contact_sheet=False, api_key=api_key)
        if gem_res is not None and gem_res.detected_kwh is not None:
            gem_res.method = "yolo_kwh_video_frame"
            gem_res.enhanced_image_b64 = units_b64
            gem_res.validation_note = (
                f"Extracted kWh Units frame at {extracted.timestamp_s:.1f}s -> {gem_res.detected_kwh:g} kWh."
            )
            return gem_res

        # Offline OCR fallback on the isolated kWh Units frame
        raw_texts, confs, engine = _run_ocr(_prepare_gray(extracted.crop_bgr))
        if raw_texts:
            best_kwh, candidates, note = filter_meter_candidates(raw_texts, last_known_kwh=last_known_kwh)
            if best_kwh is not None:
                return PhotoReadResult(
                    detected_kwh=best_kwh,
                    confidence=round(float(np.mean(confs)), 2) if confs else 0.75,
                    method=f"yolo_kwh_video_{engine}",
                    candidates=candidates,
                    qr_payload=None,
                    validation_note=f"Extracted kWh Units frame at {extracted.timestamp_s:.1f}s. {note}",
                    enhanced_image_b64=units_b64,
                )

        return PhotoReadResult(
            detected_kwh=None,
            confidence=0.0,
            method="yolo_kwh_video_frame",
            candidates=[],
            qr_payload=None,
            validation_note=(
                f"Isolated the kWh Units photo at {extracted.timestamp_s:.1f}s, "
                "but could not read digits automatically (check GEMINI_API_KEY or enter manually)."
            ),
            enhanced_image_b64=units_b64,
        )

    # Path B: Send up to 6 distinct sharpest LCD screens to Gemini and return ONLY the winning Units frame
    distinct = extracted.distinct_frames or [(extracted.timestamp_s, extracted.frame_bgr, extracted.crop_bgr)]
    sheet = _build_distinct_contact_sheet(distinct)
    gem_res = _call_gemini_vision(sheet, is_contact_sheet=True, api_key=api_key)
    if gem_res is not None and gem_res.detected_kwh is not None:
        win_idx = (gem_res.best_frame_index or 1) - 1
        win_idx = max(0, min(len(distinct) - 1, win_idx))
        win_ts, win_frame, _ = distinct[win_idx]
        win_enh = enhance_meter_for_viewing(win_frame, max_dim=1024)
        gem_res.enhanced_image_b64 = _encode_jpeg_b64(win_enh, max_dim=960)
        gem_res.validation_note = (
            f"Extracted kWh Units frame at {win_ts:.1f}s (ignored non-unit screens) -> {gem_res.detected_kwh:g} kWh."
        )
        return gem_res

    single_enh = enhance_meter_for_viewing(extracted.frame_bgr, max_dim=1024)
    return PhotoReadResult(
        detected_kwh=None,
        confidence=0.0,
        method="video_no_key",
        candidates=[],
        qr_payload=None,
        validation_note=gem_res.validation_note if gem_res else "Add GEMINI_API_KEY in .env to scan meter videos.",
        enhanced_image_b64=_encode_jpeg_b64(single_enh, max_dim=960),
    )


def read_meter_media(
    media_path: str | Path,
    last_known_kwh: Optional[float] = None,
    api_key: Optional[str] = None,
    rotate_deg: int = 0,
) -> PhotoReadResult:
    if is_video_file(media_path):
        return read_meter_video(media_path, last_known_kwh=last_known_kwh, api_key=api_key, rotate_deg=rotate_deg)
    return read_meter_or_bill_photo(media_path, last_known_kwh=last_known_kwh, api_key=api_key, rotate_deg=rotate_deg)
