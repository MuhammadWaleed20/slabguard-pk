from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import re
import shutil
from typing import Any, List, Optional, Tuple
import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_YOLO_ONNX = PROJECT_ROOT / "models" / "yolov8n_lcd_best.onnx"

_ORT_SESSION: Any = None
_ORT_LOADED_PATH: Optional[str] = None
_HAS_TESSERACT: Optional[bool] = None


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


def _has_tesseract() -> bool:
    global _HAS_TESSERACT
    if _HAS_TESSERACT is None:
        _HAS_TESSERACT = shutil.which("tesseract") is not None
    return _HAS_TESSERACT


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
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        opts.inter_op_num_threads = 1
        _ORT_SESSION = ort.InferenceSession(path_str, sess_options=opts, providers=["CPUExecutionProvider"])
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
    blob = np.transpose(blob, (2, 0, 1))[None, ...]

    input_name = sess.get_inputs()[0].name
    out = sess.run(None, {input_name: blob})[0]
    preds = out[0].T
    confs = preds[:, 4]
    best_idx = int(np.argmax(confs))
    best_conf = float(confs[best_idx])
    if best_conf < conf_thresh:
        return None, best_conf

    cx, cy, bw, bh = preds[best_idx, :4]
    x1 = max(0, min(w - 1, int(round((cx - bw / 2.0 - pad_w) / scale))))
    y1 = max(0, min(h - 1, int(round((cy - bh / 2.0 - pad_h) / scale))))
    x2 = max(x1 + 1, min(w, int(round((cx + bw / 2.0 - pad_w) / scale))))
    y2 = max(y1 + 1, min(h, int(round((cy + bh / 2.0 - pad_h) / scale))))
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
    """Quickly read small indicator labels ('kWh', '1.8.0', '15.8.0', 'kW') if tesseract exists."""
    if not _has_tesseract():
        return ""
    gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
    up = cv2.resize(gray, None, fx=1.8, fy=1.8, interpolation=cv2.INTER_CUBIC)
    clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8, 8)).apply(up)
    try:
        import pytesseract
        txt = pytesseract.image_to_string(clahe, config="--oem 1 --psm 6", timeout=3)
        return txt.strip().lower() if txt else ""
    except Exception:
        return ""


def _score_kwh_text(text: str) -> Tuple[int, bool]:
    """Score kWh / OBIS 1.8.0 / 15.8.0 while rejecting 88888888 self-test and bare kW screens."""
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


def _detect_video_rotation(sample_frame: np.ndarray, user_rotate_deg: int = 0) -> int:
    """Fast auto-orientation on a single mid-video frame (prefers 270 CCW on vertical phone video)."""
    if int(user_rotate_deg) % 360 != 0:
        return int(user_rotate_deg) % 360

    h, w = sample_frame.shape[:2]
    if w >= h:
        box0, conf0 = detect_lcd_box_onnx(sample_frame, conf_thresh=0.35)
        if box0 is not None and conf0 >= 0.45:
            return 0

    best_deg, best_conf = 270 if h > w else 0, -1.0
    for deg in (0, 270, 90, 180):
        rf = _rotate_frame(sample_frame, deg)
        _, conf = detect_lcd_box_onnx(rf, conf_thresh=0.15)
        # Slight tie-break preference for 270 (standard phone portrait-left rotation) over 90
        score = conf + (0.04 if deg == 270 and h > w else 0.0)
        if score > best_conf:
            best_conf, best_deg = score, deg
    return best_deg


def extract_kwh_units_frame(
    video_path: str | Path,
    rotate_deg: int = 0,
    sample_fps: float = 2.0,
    max_samples: int = 14,
    max_distinct: int = 6,
) -> ExtractedUnitsFrame:
    """Fast frame-seek scanner: samples <=14 frames, deduplicates to <=6 screens, isolates kWh."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video: {video_path}")

    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

        # Pick <= max_samples evenly spaced frame indices via fast direct seek
        if total > 0:
            n_frames = min(max_samples, max(6, int((total / max(fps, 1.0)) * sample_fps)))
            indices = sorted(set(int(i * (total - 1) / max(n_frames - 1, 1)) for i in range(n_frames)))
            cap.set(cv2.CAP_PROP_POS_FRAMES, indices[len(indices) // 2])
            ok_mid, mid_frame = cap.read()
        else:
            indices = []
            ok_mid, mid_frame = cap.read()

        eff_rot = _detect_video_rotation(mid_frame, user_rotate_deg=rotate_deg) if (ok_mid and mid_frame is not None) else (int(rotate_deg) % 360)

        distinct_screens: List[Tuple[float, float, Tuple[int, int, int, int], float, np.ndarray, np.ndarray, np.ndarray]] = []

        def process_frame(frame: np.ndarray, ts: float) -> None:
            # Downscale huge 1080p/4K frames early for speed & low RAM on Render
            fh, fw = frame.shape[:2]
            if max(fh, fw) > 800:
                sc = 800.0 / max(fh, fw)
                frame = cv2.resize(frame, (int(fw * sc), int(fh * sc)), interpolation=cv2.INTER_AREA)

            rf = _rotate_frame(frame, eff_rot)
            box, conf = detect_lcd_box_onnx(rf, conf_thresh=0.18)
            if box is None:
                return
            x1, y1, x2, y2 = box
            crop = rf[y1:y2, x1:x2]
            if crop.size == 0:
                return

            gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
            sharp = float(cv2.Laplacian(gray, cv2.CV_64F).var())
            thumb = cv2.resize(gray, (48, 20), interpolation=cv2.INTER_AREA).astype(np.float32)

            for idx_c, item in enumerate(distinct_screens):
                if float(np.mean(np.abs(thumb - item[6]))) < 14.0:
                    if sharp > item[1]:
                        distinct_screens[idx_c] = (ts, sharp, box, conf, rf, crop, thumb)
                    return
            distinct_screens.append((ts, sharp, box, conf, rf, crop, thumb))

        if indices:
            for idx in indices:
                cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
                ok, frame = cap.read()
                if ok and frame is not None:
                    process_frame(frame, idx / max(fps, 1.0))
        else:
            step = max(1, int(round(fps / max(sample_fps, 0.5))))
            f_i = 0
            while len(distinct_screens) < max_samples:
                ok, frame = cap.read()
                if not ok or frame is None:
                    break
                if f_i % step == 0:
                    process_frame(frame, f_i / max(fps, 1.0))
                f_i += 1
    finally:
        cap.release()

    if not distinct_screens:
        raise RuntimeError("Could not detect any readable meter LCD frame in the uploaded video.")

    # Run lightweight label OCR ONLY on the <=6 distinct sharpest screens (NOT all 60+ frames!)
    top_distinct = sorted(distinct_screens, key=lambda x: x[1], reverse=True)[:max_distinct]
    verified_kwh = []
    filtered_distinct: List[Tuple[float, np.ndarray, np.ndarray]] = []

    for ts, sharp, box, conf, rf, crop, _ in top_distinct:
        txt = _ocr_lcd_labels(crop)
        kwh_score, rejected = _score_kwh_text(txt)
        if rejected:
            continue
        filtered_distinct.append((ts, rf, crop))
        if kwh_score >= 4:
            verified_kwh.append((kwh_score, sharp, ts, box, conf, rf, crop, txt))

    if not filtered_distinct:
        filtered_distinct = [(it[0], it[4], it[5]) for it in top_distinct]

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
            distinct_frames=filtered_distinct,
        )

    ts, sharp, box, conf, best_frame, best_crop, _ = top_distinct[0]
    return ExtractedUnitsFrame(
        frame_bgr=best_frame,
        crop_bgr=best_crop,
        timestamp_s=ts,
        lcd_box=box,
        lcd_conf=conf,
        sharpness=sharp,
        verified_kwh_screen=False,
        matched_tags="",
        distinct_frames=filtered_distinct,
    )