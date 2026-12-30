"""Smart Video Units Extractor — Isolates ONLY the Total kWh Units Frame from Cycling Meter Videos.

Uses the user's trained Stage-1 YOLOv8n ONNX LCD detector (`models/yolov8n_lcd_best.onnx`)
via lightweight `onnxruntime` (Render Free Tier friendly, <150 MB RAM, CPU-only) with
automatic OpenCV fallback, orientation detection, sharpness scoring, and kWh/OBIS filtering.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re
from typing import Any, List, Optional, Tuple

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_YOLO_ONNX = PROJECT_ROOT / "models" / "yolov8n_lcd_best.onnx"

_ORT_SESSION: Any = None
_ORT_LOADED_PATH: Optional[str] = None


@dataclass
class ExtractedUnitsFrame:
    frame_bgr: np.ndarray
    crop_bgr: np.ndarray
    timestamp_s: float
    lcd_box: Tuple[int, int, int, int]
    lcd_conf: float
    sharpness: float
    verified_kwh_screen: bool
    matched_tags: str
    distinct_frames: List[Tuple[float, np.ndarray, np.ndarray]]  # (ts, frame, crop)


def _get_ort_session(onnx_path: Path = DEFAULT_YOLO_ONNX) -> Any:
    """Lazily load YOLOv8n ONNX session if weights exist and onnxruntime is installed."""
    global _ORT_SESSION, _ORT_LOADED_PATH
    if not onnx_path.exists():
        return None
    path_str = str(onnx_path.resolve())
    if _ORT_SESSION is not None and _ORT_LOADED_PATH == path_str:
        return _ORT_SESSION
    try:
        import onnxruntime as ort
        _ORT_SESSION = ort.InferenceSession(path_str, providers=["CPUExecutionProvider"])
        _ORT_LOADED_PATH = path_str
        return _ORT_SESSION
    except Exception:
        return None


def detect_lcd_box_onnx(
    img_bgr: np.ndarray,
    conf_thresh: float = 0.25,
    onnx_path: Path = DEFAULT_YOLO_ONNX,
) -> Tuple[Optional[Tuple[int, int, int, int]], float]:
    """Run trained YOLOv8n ONNX LCD detector on a BGR image (imgsz=416)."""
    sess = _get_ort_session(onnx_path)
    if sess is None:
        return _detect_lcd_box_opencv(img_bgr)

    h, w = img_bgr.shape[:2]
    imgsz = 416
    scale = min(imgsz / w, imgsz / h)
    nw, nh = int(round(w * scale)), int(round(h * scale))
    pad_w, pad_h = (imgsz - nw) // 2, (imgsz - nh) // 2

    resized = cv2.resize(img_bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
    canvas = np.full((imgsz, imgsz, 3), 114, dtype=np.uint8)
    canvas[pad_h : pad_h + nh, pad_w : pad_w + nw] = resized

    blob = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    blob = np.transpose(blob, (2, 0, 1))[None, ...]  # (1, 3, 416, 416)

    input_name = sess.get_inputs()[0].name
    out = sess.run(None, {input_name: blob})[0]  # (1, 5, 3549)
    preds = out[0].T  # (3549, 5) -> cx, cy, bw, bh, conf
    confs = preds[:, 4]
    best_idx = int(np.argmax(confs))
    best_conf = float(confs[best_idx])
    if best_conf < conf_thresh:
        return None, best_conf

    cx, cy, bw, bh = preds[best_idx, :4]
    x1 = int(round((cx - bw / 2.0 - pad_w) / scale))
    y1 = int(round((cy - bh / 2.0 - pad_h) / scale))
    x2 = int(round((cx + bw / 2.0 - pad_w) / scale))
    y2 = int(round((cy + bh / 2.0 - pad_h) / scale))

    x1 = max(0, min(w - 1, x1))
    y1 = max(0, min(h - 1, y1))
    x2 = max(x1 + 1, min(w, x2))
    y2 = max(y1 + 1, min(h, y2))
    return (x1, y1, x2, y2), best_conf


def _detect_lcd_box_opencv(img_bgr: np.ndarray) -> Tuple[Optional[Tuple[int, int, int, int]], float]:
    """Lightweight OpenCV fallback LCD locator when ONNX weights are not yet deployed."""
    h, w = img_bgr.shape[:2]
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    _, bw = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    bw = cv2.morphologyEx(bw, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (9, 5)))
    cnts, _ = cv2.findContours(bw, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    best_score = -1e9
    best_box: Optional[Tuple[int, int, int, int]] = None
    for c in cnts:
        x, y, cw, ch = cv2.boundingRect(c)
        if cw < w * 0.22 or cw > w * 0.88 or ch < h * 0.10 or ch > h * 0.55:
            continue
        ar = cw / max(ch, 1)
        if not (1.8 <= ar <= 5.5):
            continue
        fill = cv2.contourArea(c) / max(cw * ch, 1)
        if fill < 0.55:
            continue
        score = fill * 40.0 + (cw * ch) / (w * h) * 50.0
        if score > best_score:
            best_score = score
            best_box = (max(0, x - 4), max(0, y - 3), min(w, x + cw + 4), min(h, y + ch + 3))

    if best_box is not None:
        return best_box, 0.55
    return (int(w * 0.15), int(h * 0.20), int(w * 0.85), int(h * 0.65)), 0.30


def _rotate_frame(img_bgr: np.ndarray, deg: int) -> np.ndarray:
    d = int(deg) % 360
    if d == 90:
        return cv2.rotate(img_bgr, cv2.ROTATE_90_CLOCKWISE)
    if d == 180:
        return cv2.rotate(img_bgr, cv2.ROTATE_180)
    if d == 270:
        return cv2.rotate(img_bgr, cv2.ROTATE_90_COUNTERCLOCKWISE)
    return img_bgr


def _ocr_lcd_labels(crop_bgr: np.ndarray) -> str:
    """Quickly read small indicator labels ('kWh', '1.8.0', '15.8.0', 'kW') inside LCD crop."""
    gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
    up = cv2.resize(gray, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
    clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8, 8)).apply(up)

    # Try pytesseract (lightweight, already in requirements-render.txt)
    try:
        import pytesseract
        txt = pytesseract.image_to_string(clahe, config="--oem 1 --psm 6")
        if txt and txt.strip():
            return txt.strip().lower()
    except Exception:
        pass
    return ""


def _score_kwh_text(text: str) -> Tuple[int, bool]:
    """Return (kwh_score, is_rejected_screen) from OCR text on an LCD crop.

    - Rejects LCD self-test (`88888888`).
    - Positively scores `kWh` (not bare `kW`), and IEC OBIS codes `1.8.0` / `15.8.0`.
    - Penalizes bare `kW`, `kVar`, `Hz`, or clock/date screens.
    """
    compact = re.sub(r"\s+", "", text.lower())
    if "88888" in compact:
        return -10, True

    score = 0
    has_kwh = "kwh" in compact
    has_obis = bool(re.search(r"(?:15|1)[\.\s]?8[\.\s]?0", text.lower()))
    has_bare_kw = ("kw" in compact) and (not has_kwh)

    if has_kwh:
        score += 4
    if has_obis:
        score += 4
    if has_bare_kw:
        score -= 3
    if any(tok in compact for tok in ("kvar", "pf", "hz")):
        score -= 3
    return score, False


def _detect_video_rotation(cap: cv2.VideoCapture, user_rotate_deg: int = 0) -> int:
    """Use user-specified rotation, or auto-detect upright orientation on sideways phone videos."""
    if int(user_rotate_deg) % 360 != 0:
        return int(user_rotate_deg) % 360

    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(total * 0.5))
    ok, frame = cap.read()
    if not ok or frame is None:
        return 0

    h, w = frame.shape[:2]
    # If already landscape and YOLO finds LCD cleanly at 0 deg, keep 0 deg
    if w >= h:
        box0, conf0 = detect_lcd_box_onnx(frame, conf_thresh=0.35)
        if box0 is not None and conf0 >= 0.45:
            return 0

    # Otherwise check 0, 270 (90CCW), 90 (90CW), 180 — tie-break using upright label text
    best_deg, best_metric = 0, -1.0
    for deg in (0, 270, 90, 180):
        rf = _rotate_frame(frame, deg)
        box, conf = detect_lcd_box_onnx(rf, conf_thresh=0.15)
        metric = conf
        if box is not None:
            x1, y1, x2, y2 = box
            crop = rf[y1:y2, x1:x2]
            if crop.size > 0:
                txt = _ocr_lcd_labels(crop)
                if "kwh" in txt.replace(" ", "") or "iesco" in txt:
                    metric += 0.50
        if metric > best_metric:
            best_metric, best_deg = metric, deg
    return best_deg


def extract_kwh_units_frame(
    video_path: str | Path,
    rotate_deg: int = 0,
    sample_fps: float = 2.0,
    max_distinct: int = 6,
) -> ExtractedUnitsFrame:
    """Scan a cycling meter video and isolate ONLY the sharpest Total kWh Units frame."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video: {video_path}")

    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
        eff_rot = _detect_video_rotation(cap, user_rotate_deg=rotate_deg)
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        step = max(1, int(round(fps / max(sample_fps, 0.5))))

        verified_kwh: List[Tuple[int, float, float, Tuple[int, int, int, int], float, np.ndarray, np.ndarray, str]] = []
        distinct_screens: List[Tuple[float, float, Tuple[int, int, int, int], float, np.ndarray, np.ndarray, np.ndarray]] = []

        frame_idx = 0
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            if frame_idx % step == 0:
                rf = _rotate_frame(frame, eff_rot)
                box, conf = detect_lcd_box_onnx(rf, conf_thresh=0.20)
                if box is not None:
                    x1, y1, x2, y2 = box
                    crop = rf[y1:y2, x1:x2]
                    if crop.size > 0:
                        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
                        sharp = float(cv2.Laplacian(gray, cv2.CV_64F).var())
                        ts = frame_idx / fps

                        txt = _ocr_lcd_labels(crop)
                        kwh_score, rejected = _score_kwh_text(txt)
                        if rejected:
                            frame_idx += 1
                            continue

                        if kwh_score >= 4:
                            verified_kwh.append((kwh_score, sharp, ts, box, conf, rf.copy(), crop.copy(), txt))

                        # Track distinct LCD screens by downsampled crop fingerprint (skip duplicates)
                        thumb = cv2.resize(gray, (48, 20), interpolation=cv2.INTER_AREA).astype(np.float32)
                        matched_cluster = False
                        for idx_c, item in enumerate(distinct_screens):
                            prev_thumb = item[6]
                            mad = float(np.mean(np.abs(thumb - prev_thumb)))
                            if mad < 14.0:
                                matched_cluster = True
                                # Keep the sharper frame for this screen
                                if sharp > item[1]:
                                    distinct_screens[idx_c] = (ts, sharp, box, conf, rf.copy(), crop.copy(), thumb)
                                break
                        if not matched_cluster:
                            distinct_screens.append((ts, sharp, box, conf, rf.copy(), crop.copy(), thumb))
            frame_idx += 1
    finally:
        cap.release()

    distinct_out = [(it[0], it[4], it[5]) for it in sorted(distinct_screens, key=lambda x: x[1], reverse=True)[:max_distinct]]

    # 1. Best case: explicit kWh / 1.8.0 / 15.8.0 screen verified!
    if verified_kwh:
        verified_kwh.sort(key=lambda x: (x[0], x[1]), reverse=True)
        _, sharp, ts, box, conf, best_frame, best_crop, tags = verified_kwh[0]
        return ExtractedUnitsFrame(
            frame_bgr=best_frame,
            crop_bgr=best_crop,
            timestamp_s=ts,
            lcd_box=box,
            lcd_conf=conf,
            sharpness=sharp,
            verified_kwh_screen=True,
            matched_tags=tags[:80],
            distinct_frames=distinct_out,
        )

    # 2. Fallback: return sharpest distinct LCD frame + distinct candidates for Gemini selection
    if distinct_screens:
        distinct_screens.sort(key=lambda x: x[1], reverse=True)
        ts, sharp, box, conf, best_frame, best_crop, _ = distinct_screens[0]
        return ExtractedUnitsFrame(
            frame_bgr=best_frame,
            crop_bgr=best_crop,
            timestamp_s=ts,
            lcd_box=box,
            lcd_conf=conf,
            sharpness=sharp,
            verified_kwh_screen=False,
            matched_tags="",
            distinct_frames=distinct_out,
        )

    raise RuntimeError("Could not detect any readable meter LCD frame in the uploaded video.")
