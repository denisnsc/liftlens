"""
Local desktop preview runner for LiftLens (1-to-1 visual parity with Android OverlayRenderer).
Supports both:
  - `--backend nlf_onnx` (DEFAULT when FP16 ONNX models are present): exact production
    YOLOX-tiny locked envelope + NLF-L 21-point 3D FP16 ONNX + RF-DETR plate_320_fp16 ONNX
  - `--backend blazepose`: legacy MediaPipe BlazePose Heavy 2D fallback

Usage:
    python tools/preview_video.py "samples/bench_side.mp4" --backend nlf_onnx --model-dir <onnx_dir> --lift AUTO --lang EN
"""
import argparse
import bisect
import json
import math
import os
import subprocess
import urllib.request
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

LL_21_NAMES = [
    "nose", "leftShoulder", "rightShoulder", "leftElbow", "rightElbow",
    "leftWrist", "rightWrist", "leftHip", "rightHip", "leftKnee", "rightKnee",
    "leftAnkle", "rightAnkle", "leftHeel", "rightHeel", "leftFootIndex", "rightFootIndex",
    "leftThighCrease", "rightThighCrease", "leftPatellaTop", "rightPatellaTop",
]

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = os.path.join(REPO_ROOT, "preview_out")
MODEL_DIR = os.path.join(OUT_DIR, ".models")
MODEL_PATH = os.path.join(MODEL_DIR, "pose_landmarker_heavy.task")
MODEL_URL = "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_heavy/float16/1/pose_landmarker_heavy.task"

LM_MAP = {
    "nose": 0, "leftShoulder": 11, "rightShoulder": 12,
    "leftElbow": 13, "rightElbow": 14, "leftWrist": 15, "rightWrist": 16,
    "leftHip": 23, "rightHip": 24, "leftKnee": 25, "rightKnee": 26,
    "leftAnkle": 27, "rightAnkle": 28, "leftHeel": 29, "rightHeel": 30,
    "leftFootIndex": 31, "rightFootIndex": 32,
}
ARM_KEYS = {"leftShoulder", "rightShoulder", "leftElbow", "rightElbow", "leftWrist", "rightWrist"}

PHASE_COLORS = {
    "ECCENTRIC": (34, 211, 238),
    "BOTTOM_PAUSE": (250, 204, 21),
    "CONCENTRIC": (249, 115, 22),
    "LOCKOUT": (74, 222, 128),
    "IDLE": (148, 163, 184),
}

VERDICT_COLORS = {
    "GOOD_LIFT": (22, 163, 74),
    "BORDERLINE": (202, 138, 4),
    "NO_LIFT": (220, 38, 38),
    "INSUFFICIENT_DATA": (100, 116, 139),
}


def ensure_model():
    os.makedirs(MODEL_DIR, exist_ok=True)
    if not os.path.exists(MODEL_PATH):
        print("Downloading BlazePose Heavy model...")
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)


def extract_trace_nlf_onnx(video_path: str, trace_path: str, model_dir: str):
    """Exact 1-to-1 desktop mirror of Android's PoseFrameExtractor + Nlf3dPoseExtractor + BarbellPlateDetector."""
    import onnxruntime as ort

    nlf_path = os.path.join(model_dir, "nlf_l_21pt_fp16.onnx")
    yolox_path = os.path.join(model_dir, "yolox_tiny_person_fp16.onnx")
    plate_path = os.path.join(model_dir, "plate_320_fp16.onnx")
    for p in (nlf_path, yolox_path):
        if not os.path.exists(p):
            raise FileNotFoundError(f"Missing ONNX model: {p} (export via tools/export_nlf_onnx.py)")

    providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
    nlf_sess = ort.InferenceSession(nlf_path, providers=providers)
    yolox_sess = ort.InferenceSession(yolox_path, providers=providers)
    plate_sess = ort.InferenceSession(plate_path, providers=providers) if os.path.exists(plate_path) else None

    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    scale = min(1.0, 720.0 / max(w, h))
    aw = max(128, (int(w * scale) // 4) * 4)
    ah = max(128, (int(h * scale) // 4) * 4)
    min_interval_us = 45_000

    # Sample frames once into memory (compact 720p) for two-pass locked-envelope parity
    sampled = []
    last_ts = -1
    idx = 0
    while True:
        ret, bgr = cap.read()
        if not ret:
            break
        ts_us = int((idx / fps) * 1_000_000)
        if last_ts < 0 or (ts_us - last_ts) >= min_interval_us:
            last_ts = ts_us
            if aw != w or ah != h:
                bgr = cv2.resize(bgr, (aw, ah), interpolation=cv2.INTER_LINEAR)
            sampled.append((ts_us, bgr))
        idx += 1
    cap.release()

    # Pass 1A: YOLOX-tiny person detections + locked full-set envelope
    y_in = yolox_sess.get_inputs()[0].name
    per_frame_dets = []
    for _, bgr in sampled:
        r = min(416.0 / aw, 416.0 / ah)
        dw, dh = int(aw * r), int(ah * r)
        pad = np.full((416, 416, 3), 114, dtype=np.uint8)
        pad[:dh, :dw] = cv2.resize(bgr, (dw, dh))
        inp = pad.astype(np.float32).transpose(2, 0, 1)[None]
        dets = yolox_sess.run(None, {y_in: inp})[0][0]
        boxes = []
        for x0, y0, x1, y1, sc in dets:
            if sc >= 0.35 and (x1 - x0) / r >= aw * 0.08 and (y1 - y0) / r >= ah * 0.10:
                boxes.append((max(0.0, x0 / r), max(0.0, y0 / r), min(float(aw), x1 / r), min(float(ah), y1 / r), float(sc)))
        per_frame_dets.append(boxes)

    def iou(a, b):
        ix0, iy0 = max(a[0], b[0]), max(a[1], b[1])
        ix1, iy1 = min(a[2], b[2]), min(a[3], b[3])
        inter = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
        union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
        return inter / union if union > 1e-3 else 0.0

    # Global multi-track association (exact mirror of NlfPinholeMath.buildLockedEnvelopeBoxes)
    tracks = []
    for i, boxes in enumerate(per_frame_dets):
        if not boxes:
            continue
        used_t = set()
        for det in sorted(boxes, key=lambda b: b[4] * math.sqrt((b[2] - b[0]) * (b[3] - b[1])), reverse=True):
            best_ti, best_ms = -1, -1e9
            for ti, tr in enumerate(tracks):
                if ti in used_t:
                    continue
                gap = i - tr["last_i"]
                if gap <= 0 or gap > 15:
                    continue
                lb = tr["last_b"]
                ov = iou(lb, det)
                dn = math.hypot(((det[0] + det[2]) * 0.5 - (lb[0] + lb[2]) * 0.5) / aw,
                                ((det[1] + det[3]) * 0.5 - (lb[1] + lb[3]) * 0.5) / ah)
                if ov < 0.05 and dn > 0.22:
                    continue
                ms = ov * 2.5 + (1.0 - dn) + 0.3 * det[4]
                if ms > best_ms:
                    best_ms, best_ti = ms, ti
            if best_ti >= 0:
                tracks[best_ti]["frames"].append((i, det))
                tracks[best_ti]["last_i"] = i
                tracks[best_ti]["last_b"] = det
                used_t.add(best_ti)
            else:
                tracks.append({"frames": [(i, det)], "last_i": i, "last_b": det})
                used_t.add(len(tracks) - 1)

    tracked = [None] * len(sampled)
    if tracks:
        max_dim = max(float(aw), float(ah), 1.0)
        def score_track(tr):
            bs = [b for _, b in tr["frames"]]
            cnt = len(bs)
            areas = sorted((b[2] - b[0]) * (b[3] - b[1]) for b in bs)
            scs = sorted(b[4] for b in bs)
            cxs = sorted((b[0] + b[2]) * 0.5 for b in bs)
            cys = sorted((b[1] + b[3]) * 0.5 for b in bs)
            dx = abs(cxs[cnt // 2] - aw * 0.5) / aw
            dy = abs(cys[cnt // 2] - ah * 0.52) / ah
            c_bonus = max(0.15, 1.25 - 1.4 * dx - 0.45 * dy)
            if cnt >= 5:
                y0s = sorted(b[1] for b in bs); x0s = sorted(b[0] for b in bs)
                lo_m, hi_m = int(cnt * 0.05), min(cnt - 1, int(cnt * 0.95))
                m_bonus = 0.20 if ((y0s[hi_m] - y0s[lo_m]) + (x0s[hi_m] - x0s[lo_m])) < max_dim * 0.03 else 1.0
            else:
                m_bonus = 0.85
            return cnt * scs[cnt // 2] * math.sqrt(areas[cnt // 2]) * c_bonus * m_bonus
        best_tr = max(tracks, key=score_track)
        for fi, b in best_tr["frames"]:
            tracked[fi] = b

    valid_b = [b for b in tracked if b is not None]
    envelope = None
    if valid_b:
        areas = sorted((b[2] - b[0]) * (b[3] - b[1]) for b in valid_b)
        med_area = areas[len(areas) // 2]
        set_b = [b for b in valid_b if (b[2] - b[0]) * (b[3] - b[1]) <= med_area * 2.2]
        if len(set_b) < max(3, int(len(valid_b) * 0.45)):
            set_b = valid_b
        x0s = sorted(b[0] for b in set_b); y0s = sorted(b[1] for b in set_b)
        x1s = sorted(b[2] for b in set_b); y1s = sorted(b[3] for b in set_b)
        lo = int(len(set_b) * 0.10) if len(set_b) >= 5 else 0
        hi = min(len(set_b) - 1, int(len(set_b) * 0.90)) if len(set_b) >= 5 else len(set_b) - 1
        px, py = (x1s[hi] - x0s[lo]) * 0.10, (y1s[hi] - y0s[lo]) * 0.10
        envelope = (max(0.0, x0s[lo] - px), max(0.0, y0s[lo] - py), min(float(aw), x1s[hi] + px), min(float(ah), y1s[hi] + py))

    # Pinhole intrinsics for aw x ah
    f_len = max(aw, ah) / (2.0 * math.tan(math.radians(55.0) * 0.5))
    K_full = np.array([[f_len, 0.0, (aw - 1) * 0.5], [0.0, f_len, (ah - 1) * 0.5], [0.0, 0.0, 1.0]], dtype=np.float64)
    inv_K = np.linalg.inv(K_full)

    def make_crop_params(box):
        x0, y0, x1, y1 = box
        cx, cy = (x0 + x1) * 0.5, (y0 + y1) * 0.5
        pts = np.array([[cx, cy, 1], [cx, y0, 1], [x1, cy, 1], [cx, y1, 1], [x0, cy, 1]], dtype=np.float64)
        cam = (inv_K @ pts.T).T
        cam[:, 2] = 1.0
        nz = cam[0] / np.linalg.norm(cam[0])
        nx = np.cross(nz, np.array([0.0, -1.0, 0.0]))
        nx = nx / np.linalg.norm(nx) if np.linalg.norm(nx) > 1e-9 else np.array([1.0, 0.0, 0.0])
        ny = np.cross(nz, nx)
        R = np.stack([nx, ny, nz], axis=0)
        sp = (K_full @ R @ cam[1:].T).T
        sp = sp[:, :2] / np.maximum(1e-6, sp[:, 2:3])
        bs = max(np.linalg.norm(sp[0] - sp[2]), np.linalg.norm(sp[1] - sp[3]), 1.0)
        sc = 384.0 / bs
        K_crop = np.array([[f_len * sc, 0.0, 192.0], [0.0, f_len * sc, 192.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        H_c2s = K_full @ R.T @ np.linalg.inv(K_crop)
        return K_crop, R, H_c2s

    mean_p = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 3, 1, 1)
    std_p = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 3, 1, 1)
    nlf_in = nlf_sess.get_inputs()[0].name
    plate_in = plate_sess.get_inputs()[0].name if plate_sess else None

    first_p = next((i for i, b in enumerate(tracked) if b is not None), len(sampled))
    last_p = max((i for i, b in enumerate(tracked) if b is not None), default=-1)
    frames_out = []

    for i, (ts_us, bgr) in enumerate(sampled):
        box = None
        if first_p <= i <= last_p:
            if tracked[i] is not None or any(tracked[k] is not None for k in range(max(first_p, i - 8), min(last_p, i + 8) + 1)):
                box = envelope or tracked[i][:4]

        p2_dict, p3_dict, bar_arr = None, None, None
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

        if box is not None:
            K_crop, R, H_c2s = make_crop_params(box)
            crop = cv2.warpPerspective(rgb, H_c2s, (384, 384), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderValue=(0, 0, 0))
            inp = (crop.astype(np.float32) / 255.0).transpose(2, 0, 1)[None]
            c2, c3, u_m = nlf_sess.run(None, {nlf_in: inp})
            c2, c3, u_m = c2[0].astype(np.float64), c3[0].astype(np.float64), u_m[0].astype(np.float64)
            inv_Kc = np.linalg.inv(K_crop)
            c2_norm = (np.concatenate([c2, np.ones((21, 1))], axis=-1) @ inv_Kc.T)[:, :2]
            valid = (c2[:, 0] >= 32.0) & (c2[:, 0] <= 352.0) & (c2[:, 1] >= 32.0) & (c2[:, 1] <= 352.0) & (u_m < 0.90)
            if valid.sum() < 3:
                valid[:] = True
            mf = valid.astype(np.float64)[:, None]
            den = max(valid.sum() * 2.0, 1e-8)
            s2d = math.sqrt(float(np.sum((c2_norm ** 2) * mf)) / den + 1e-10)
            rel_bp = c2_norm * c3[:, 2:3] - c3[:, :2]
            sbp = math.sqrt(float(np.sum((rel_bp ** 2) * mf)) / den + 1e-10)
            A = np.zeros((42, 3), dtype=np.float64)
            r2d = (c2_norm / s2d).reshape(-1)
            for k in range(21):
                A[2 * k, 0] = 1.0; A[2 * k, 2] = -r2d[2 * k]
                A[2 * k + 1, 1] = 1.0; A[2 * k + 1, 2] = -r2d[2 * k + 1]
            wv = np.repeat(valid.astype(np.float64) + 1e-8, 2)
            Aw = A * wv[:, None]
            ref_s = np.linalg.solve(Aw.T @ A + np.eye(3) * 1e-4, Aw.T @ (rel_bp / sbp).reshape(-1))
            ref = np.array([ref_s[0] * sbp, ref_s[1] * sbp, ref_s[2] * (sbp / s2d)])
            abs3d = c3 + ref[None, :]
            abs2d = np.concatenate([c2_norm, np.ones((21, 1))], axis=-1) * (c3[:, 2:3] + ref[2])
            mixed = 0.5 * abs3d + 0.5 * abs2d
            pm = (abs3d / np.maximum(0.1, abs3d[:, 2:3])) @ K_crop[:2].T
            in2 = (pm[:, 0] >= 19.2) & (pm[:, 0] <= 364.8) & (pm[:, 1] >= 19.2) & (pm[:, 1] <= 364.8) & (abs3d[:, 2] > 0.001)
            cam_mm = (np.where(in2[:, None], mixed, abs3d) * 1000.0) @ R
            proj = (cam_mm / np.maximum(100.0, cam_mm[:, 2:3])) @ K_full[:2].T
            unc_mm = u_m * 1000.0
            p2_dict, p3_dict = {}, {}
            for k, name in enumerate(LL_21_NAMES):
                nx = float(np.clip(proj[k, 0] / aw, 0.0, 1.0))
                ny = float(np.clip(proj[k, 1] / ah, 0.0, 1.0))
                conf = float(np.clip(math.exp(-((max(0.0, unc_mm[k]) / 260.0) ** 2)), 0.05, 0.99))
                p2_dict[name] = [round(nx, 5), round(ny, 5), round(conf, 3)]
                p3_dict[name] = [round(float(cam_mm[k, 0]), 1), round(float(cam_mm[k, 1]), 1), round(float(cam_mm[k, 2]), 1), round(float(unc_mm[k]), 1)]

        if plate_sess is not None:
            ps = 320.0 / max(aw, ah)
            pw, ph = int(round(aw * ps)), int(round(ah * ps))
            pad_p = np.full((320, 320, 3), 114, dtype=np.uint8)
            px, py = (320 - pw) // 2, (320 - ph) // 2
            pad_p[py:py + ph, px:px + pw] = cv2.resize(rgb, (pw, ph))
            pinp = ((pad_p.astype(np.float32) / 255.0).transpose(2, 0, 1)[None] - mean_p) / std_p
            dets_p, logits_p = plate_sess.run(None, {plate_in: pinp})
            probs = 1.0 / (1.0 + np.exp(-logits_p[0, :, 0]))
            bi = int(np.argmax(probs))
            if float(probs[bi]) >= 0.45:
                cx_p, cy_p = float(dets_p[0, bi, 0]) * 320.0, float(dets_p[0, bi, 1]) * 320.0
                bx = float(np.clip((cx_p - px) / ps / aw, 0.0, 1.0))
                by = float(np.clip((cy_p - py) / ps / ah, 0.0, 1.0))
                bar_arr = [round(bx, 5), round(by, 5), round(float(probs[bi]), 3)]

        entry = {"t": ts_us, "p": p2_dict}
        if p3_dict is not None:
            entry["p3d"] = p3_dict
        if bar_arr is not None:
            entry["bar"] = bar_arr
        frames_out.append(entry)

    with open(trace_path, "w", encoding="utf-8") as f:
        json.dump({"video": os.path.basename(video_path), "width": w, "height": h, "fps": fps, "frames": frames_out}, f)


def extract_trace(video_path: str, trace_path: str, lift: str = "AUTO"):
    import mediapipe as mp
    ensure_model()

    def make_det(mode):
        return mp.tasks.vision.PoseLandmarker.create_from_options(
            mp.tasks.vision.PoseLandmarkerOptions(
                base_options=mp.tasks.BaseOptions(model_asset_path=MODEL_PATH),
                running_mode=mode,
                num_poses=1,
                min_pose_detection_confidence=0.2,
                min_pose_presence_confidence=0.2,
                min_tracking_confidence=0.2,
            )
        )

    def to_dict(lms, x0=0, y0=0, rw=1, rh=1, fw=1, fh=1, bench_arm_presence=False):
        out = {}
        for k, li in LM_MAP.items():
            lm = lms[li]
            vis = float(getattr(lm, "visibility", 1.0))
            pres = float(getattr(lm, "presence", vis))
            in_bounds = 0.015 <= lm.x <= 0.985 and 0.015 <= lm.y <= 0.985
            keep = vis >= 0.15 or (bench_arm_presence and k in ARM_KEYS and pres >= 0.55 and in_bounds)
            if keep:
                nx = (x0 + lm.x * rw) / fw
                ny = (y0 + lm.y * rh) / fh
                conf = max(vis, pres * 0.85) if (bench_arm_presence and k in ARM_KEYS) else vis
                out[k] = [round(max(0.0, min(1.0, nx)), 5), round(max(0.0, min(1.0, ny)), 5), round(conf, 3)]
        return out

    def torso_cx(p):
        pts = [p[k] for k in ["leftShoulder", "rightShoulder", "leftHip", "rightHip"] if k in p]
        return sum(x[0] for x in pts) / len(pts) if pts else None

    def pose_bbox(p):
        xs = [v[0] for v in p.values()]
        ys = [v[1] for v in p.values()]
        return min(xs), min(ys), max(xs), max(ys)

    def has_complete_bench_arms(p):
        if not p:
            return False
        for k in ["leftElbow", "rightElbow", "leftWrist", "rightWrist"]:
            if k not in p:
                return False
        sh_ys = [p[k][1] for k in ["leftShoulder", "rightShoulder"] if k in p]
        sh_y = min(sh_ys) if sh_ys else 1.0
        lw, rw = p["leftWrist"], p["rightWrist"]
        le, re = p["leftElbow"], p["rightElbow"]
        return lw[1] < sh_y and rw[1] < sh_y and abs(lw[0] - rw[0]) >= 0.10 and abs(le[0] - re[0]) >= 0.10

    def bench_arm_score(p):
        if not p:
            return 0
        s = 0
        sh_ys = [p[k][1] for k in ["leftShoulder", "rightShoulder"] if k in p]
        sh_y = min(sh_ys) if sh_ys else 1.0
        if "leftElbow" in p:
            s += 2
        if "rightElbow" in p:
            s += 2
        if "leftWrist" in p and p["leftWrist"][1] < sh_y:
            s += 3
        if "rightWrist" in p and p["rightWrist"][1] < sh_y:
            s += 3
        if "leftWrist" in p and "rightWrist" in p and abs(p["leftWrist"][0] - p["rightWrist"][0]) >= 0.10:
            s += 4
        if "leftElbow" in p and "rightElbow" in p and abs(p["leftElbow"][0] - p["rightElbow"][0]) >= 0.10:
            s += 4
        return s

    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    # Match Android PoseFrameExtractor MIN_ANALYSIS_INTERVAL_US = 45ms (~22 fps)
    min_interval_us = 45_000

    det_video = make_det(mp.tasks.vision.RunningMode.VIDEO)
    det_roi = make_det(mp.tasks.vision.RunningMode.IMAGE)

    is_bench = (lift == "BENCH")
    frames_out = []
    locked_bbox = None
    locked_cx = None
    locked_count = 0
    spotter_x = None
    last_ts_us = -1
    idx = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        ts_us = int((idx / fps) * 1_000_000)
        if last_ts_us < 0 or (ts_us - last_ts_us) >= min_interval_us:
            last_ts_us = ts_us
            scale = min(1.0, 720.0 / max(w, h))
            sw, sh = int(w * scale), int(h * scale)
            rgb = cv2.cvtColor(cv2.resize(frame, (sw, sh)), cv2.COLOR_BGR2RGB)
            res = det_video.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), ts_us // 1000)
            p = to_dict(res.pose_landmarks[0], bench_arm_presence=is_bench) if res.pose_landmarks else None
            cx = torso_cx(p) if p else None

            jumped = locked_cx is not None and locked_count >= 4 and (cx is None or abs(cx - locked_cx) > 0.18)
            if jumped and cx is not None and abs(cx - locked_cx) > 0.18:
                spotter_x = cx
            bench_needs_arms = is_bench and locked_cx is not None and locked_count >= 3 and not has_complete_bench_arms(p)

            if jumped or bench_needs_arms:
                bx0, by0, bx1, by1 = locked_bbox
                pad_x = max(0.08, (bx1 - bx0) * 0.22)
                pad_y = max(0.10, (by1 - by0) * 0.22)
                rx0 = max(0, int((bx0 - pad_x) * sw))
                rx1 = min(sw, int((bx1 + pad_x) * sw))
                ry0 = max(0, int((by0 - pad_y) * sh))
                if is_bench:
                    bench_max_y = min(0.92, max(by0 + 0.28, by0 + (by1 - by0) * 0.68))
                    ry1 = min(sh, int(bench_max_y * sh))
                else:
                    ry1 = min(sh, int((by1 + pad_y) * sh))

                sp_x = cx if (jumped and cx is not None) else spotter_x
                if sp_x is not None and sp_x < locked_cx - 0.18:
                    rx0 = max(rx0, int((sp_x + 0.18) * sw))
                elif sp_x is not None and sp_x > locked_cx + 0.18:
                    rx1 = min(rx1, int((sp_x - 0.18) * sw))

                if rx1 - rx0 >= 100 and ry1 - ry0 >= 100:
                    crop = rgb[ry0:ry1, rx0:rx1].copy()
                    r2 = det_roi.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=crop))
                    if r2.pose_landmarks:
                        p2 = to_dict(r2.pose_landmarks[0], rx0, ry0, rx1 - rx0, ry1 - ry0, sw, sh, bench_arm_presence=is_bench)
                        if is_bench:
                            for lk in ["leftAnkle", "rightAnkle", "leftHeel", "rightHeel", "leftFootIndex", "rightFootIndex", "leftKnee", "rightKnee"]:
                                p2.pop(lk, None)
                        cx2 = torso_cx(p2)
                        if cx2 is not None and abs(cx2 - locked_cx) <= 0.18:
                            if jumped:
                                p, cx = p2, cx2
                            elif bench_arm_score(p2) > bench_arm_score(p):
                                merged = dict(p) if p else {}
                                for ak in ARM_KEYS:
                                    if ak in p2:
                                        merged[ak] = p2[ak]
                                p, cx = merged, torso_cx(merged) or cx2

            if p and cx is not None:
                if locked_cx is None:
                    if abs(cx - 0.5) < 0.30 or len(frames_out) >= 5:
                        locked_cx = cx
                        locked_bbox = pose_bbox(p)
                        locked_count = 1
                elif abs(cx - locked_cx) <= 0.18 and not (is_bench and jumped):
                    locked_cx = locked_cx * 0.90 + cx * 0.10
                    nb = pose_bbox(p)
                    if is_bench and nb[3] < locked_bbox[3] - 0.08:
                        nb = (nb[0], nb[1], nb[2], locked_bbox[3])
                    locked_bbox = tuple(locked_bbox[i] * 0.9 + nb[i] * 0.1 for i in range(4))
                    locked_count += 1

            frames_out.append({"t": ts_us, "p": p})
        idx += 1

    cap.release()
    det_video.close()
    det_roi.close()

    with open(trace_path, "w", encoding="utf-8") as f:
        json.dump({"video": os.path.basename(video_path), "width": w, "height": h, "fps": fps, "frames": frames_out}, f)


def run_kotlin_analyzer(trace_path: str, result_path: str, lift: str, lang: str):
    env = os.environ.copy()
    if "JAVA_HOME" not in env or not os.path.exists(env["JAVA_HOME"]):
        jdk = r"C:\Users\Denis\.jdks\openjdk-20.0.2"
        if os.path.exists(jdk):
            env["JAVA_HOME"] = jdk
    gradlew = os.path.join(REPO_ROOT, "gradlew.bat" if os.name == "nt" else "gradlew")
    cmd = [
        gradlew, ":app:runLocalAnalysis",
        f"-PtraceFile={trace_path}",
        f"-PoutFile={result_path}",
        f"-Plift={lift}",
        f"-Plang={lang}",
        "--quiet", "--no-daemon"
    ]
    subprocess.run(cmd, cwd=REPO_ROOT, env=env, check=True)


def load_font(size: int, bold: bool = True):
    cands = (
        [r"C:\Windows\Fonts\segoeuib.ttf", r"C:\Windows\Fonts\arialbd.ttf"]
        if bold else
        [r"C:\Windows\Fonts\segoeui.ttf", r"C:\Windows\Fonts\arial.ttf"]
    )
    for cand in cands:
        if os.path.exists(cand):
            return ImageFont.truetype(cand, size)
    return ImageFont.load_default()


def draw_dashed_line(draw, x1, y1, x2, y2, fill, width, dash=12, gap=10):
    dist = math.hypot(x2 - x1, y2 - y1)
    if dist < 1:
        return
    ux, uy = (x2 - x1) / dist, (y2 - y1) / dist
    cur = 0.0
    while cur < dist:
        end = min(dist, cur + dash)
        draw.line(
            [(x1 + ux * cur, y1 + uy * cur), (x1 + ux * end, y1 + uy * end)],
            fill=fill,
            width=width
        )
        cur += dash + gap


def draw_pill(draw, cx, cy, text, bg_rgba, font, sc, out_w, out_h):
    bbox = draw.textbbox((0, 0), text, font=font)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    pad_x, pad_y = 12 * sc, 7 * sc
    hw, hh = tw * 0.5 + pad_x, th * 0.5 + pad_y
    cx = max(hw + 10, min(out_w - hw - 10, cx))
    cy = max(hh + 10, min(out_h - hh - 10, cy))
    draw.rounded_rectangle(
        [(cx - hw, cy - hh), (cx + hw, cy + hh)],
        radius=int(12 * sc),
        fill=bg_rgba,
        outline=(148, 163, 184, 125),
        width=max(1, int(1.8 * sc)),
    )
    draw.text((cx - tw * 0.5 - bbox[0], cy - th * 0.5 - bbox[1]), text, fill=(255, 255, 255, 255), font=font)


def draw_joint_arc(draw, a, b, c, radius, out_w, out_h, sc):
    bx, by = b[0] * out_w, b[1] * out_h
    a1 = math.degrees(math.atan2(a[1] * out_h - by, a[0] * out_w - bx))
    a2 = math.degrees(math.atan2(c[1] * out_h - by, c[0] * out_w - bx))
    sweep = a2 - a1
    while sweep > 180:
        sweep -= 360
    while sweep < -180:
        sweep += 360
    start, end = (a1, a1 + sweep) if sweep >= 0 else (a1 + sweep, a1)
    draw.arc(
        [(bx - radius, by - radius), (bx + radius, by + radius)],
        start=start,
        end=end,
        fill=(34, 211, 238, 235),
        width=max(2, int(4.2 * sc)),
    )


def format_signed_deg(deg: float) -> str:
    sign = "+" if deg > 0.05 else ""
    return f"{sign}{deg:.1f}°"


def open_video_writer(out_mp4: str, fps: float, out_w: int, out_h: int):
    for fourcc_str in ("avc1", "H264", "mp4v"):
        writer = cv2.VideoWriter(out_mp4, cv2.VideoWriter_fourcc(*fourcc_str), fps, (out_w, out_h))
        if writer.isOpened():
            return writer
    return cv2.VideoWriter(out_mp4, cv2.VideoWriter_fourcc(*"mp4v"), fps, (out_w, out_h))


def render_annotated_video(video_path: str, result_path: str, out_mp4: str):
    with open(result_path, "r", encoding="utf-8") as f:
        res = json.load(f)

    frames = res["frames"]
    reps = res["reps"]
    timestamps = [fr["t"] for fr in frames]
    active_side = res["activeSide"]
    camera_view = res.get("cameraView", "PROFILE")
    lift = res["detectedLift"]
    lift_label = res.get("liftLabel", lift)
    unit_mps = res.get("unitMps", "m/s")

    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    src_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    src_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    scale_out = min(1.0, 960.0 / max(src_w, src_h))
    out_w = ((int(src_w * scale_out) + 8) // 16) * 16
    out_h = ((int(src_h * scale_out) + 8) // 16) * 16
    out_w = max(256, out_w)
    out_h = max(256, out_h)
    sc = min(out_w, out_h) / 720.0
    aspect = out_w / max(1, out_h)

    font_title = load_font(max(14, int(26 * sc)), bold=True)
    font_sub = load_font(max(12, int(20 * sc)), bold=False)
    font_vel = load_font(max(15, int(28 * sc)), bold=True)
    font_callout = load_font(max(13, int(23 * sc)), bold=True)
    font_small = load_font(max(11, int(19 * sc)), bold=True)

    writer = open_video_writer(out_mp4, fps, out_w, out_h)
    idx = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        ts_us = int((idx / fps) * 1_000_000)
        if out_w != src_w or out_h != src_h:
            frame = cv2.resize(frame, (out_w, out_h), interpolation=cv2.INTER_AREA)

        pil = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)).convert("RGBA")
        overlay = Image.new("RGBA", (out_w, out_h), (0, 0, 0, 0))
        draw = ImageDraw.Draw(overlay)

        if frames:
            pos = bisect.bisect_left(timestamps, ts_us)
            if pos >= len(frames):
                pos = len(frames) - 1
            elif pos > 0 and abs(timestamps[pos - 1] - ts_us) < abs(timestamps[pos] - ts_us):
                pos -= 1
            fr = frames[pos]

            # 1. Ghost paths for completed reps
            for r in reps:
                if r["endFrameIdx"] < pos:
                    pts = []
                    for i in range(r["startFrameIdx"], r["endFrameIdx"] + 1):
                        b = frames[i]["bar"]
                        if b:
                            pts.append((b[0] * out_w, b[1] * out_h))
                    if len(pts) >= 2:
                        draw.line(pts, fill=(203, 213, 225, 95), width=max(2, int(4.2 * sc)))

            # 2. Active rep dashed plumb line + glowing dual-layer bar trajectory
            active_rep = next((r for r in reps if r["repNumber"] == fr["rep"]), None)
            if active_rep:
                s_bar = frames[active_rep["startFrameIdx"]]["bar"]
                if s_bar:
                    rx = s_bar[0] * out_w
                    top_y = max(out_h * 0.12, s_bar[1] * out_h - out_h * 0.12)
                    bot_y = min(out_h * 0.88, s_bar[1] * out_h + out_h * 0.45)
                    draw_dashed_line(draw, rx, top_y, rx, bot_y, (226, 232, 240, 175), max(1, int(2.8 * sc)), int(12 * sc), int(10 * sc))
                prev_b = None
                prev_t = -1
                for i in range(active_rep["startFrameIdx"], pos + 1):
                    b = frames[i]["bar"]
                    if not b:
                        prev_b = None
                        continue
                    if prev_b and prev_t >= 0:
                        jump = math.hypot(b[0] - prev_b[0], b[1] - prev_b[1])
                        if jump <= 0.09 and (frames[i]["t"] - prev_t) <= 250_000:
                            col = PHASE_COLORS.get(frames[i]["phase"], (34, 211, 238))
                            seg = [(prev_b[0] * out_w, prev_b[1] * out_h), (b[0] * out_w, b[1] * out_h)]
                            draw.line(seg, fill=col + (95,), width=max(5, int(14 * sc)))
                            draw.line(seg, fill=col + (245,), width=max(3, int(6.2 * sc)))
                    prev_b = b
                    prev_t = frames[i]["t"]

            # 3. Current bar reticle + live speed pill next to bar
            if fr["bar"]:
                bx, by = fr["bar"][0] * out_w, fr["bar"][1] * out_h
                col = PHASE_COLORS.get(fr["phase"], (34, 211, 238))
                r_halo = max(9, int(20 * sc))
                r_core = max(5, int(9.5 * sc))
                draw.ellipse([(bx - r_halo, by - r_halo), (bx + r_halo, by + r_halo)], fill=col + (105,))
                draw.ellipse([(bx - r_core, by - r_core), (bx + r_core, by + r_core)], fill=col + (250,), outline=(255, 255, 255, 255), width=max(2, int(2.6 * sc)))
                if fr["vel"] is not None and abs(fr["vel"]) >= 0.06:
                    draw_pill(draw, bx + 68 * sc, by - 26 * sc, f"{abs(fr['vel']):.2f} {unit_mps}", (15, 23, 42, 215), font_small, sc, out_w, out_h)

            # 4. Lift-specific skeleton & angle overlays (exact mirror of Squat/Bench/DeadliftOverlay.kt)
            pose = fr["pose"]
            if pose:
                def bone(a, b, col, w_px, casing=True):
                    seg = [(a[0] * out_w, a[1] * out_h), (b[0] * out_w, b[1] * out_h)]
                    if casing:
                        draw.line(seg, fill=(10, 14, 20, 175), width=w_px + max(3, int(4.3 * sc)))
                    draw.line(seg, fill=col, width=w_px)

                def jdot(pt, r_px, col):
                    px, py = pt[0] * out_w, pt[1] * out_h
                    draw.ellipse([(px - r_px, py - r_px), (px + r_px, py + r_px)], fill=col, outline=(255, 255, 255, 255), width=max(2, int(2.6 * sc)))

                def draw_full_body():
                    if "leftShoulder" in pose and "rightShoulder" in pose:
                        bone(pose["leftShoulder"], pose["rightShoulder"], (148, 163, 184, 140), max(2, int(3.6 * sc)), casing=False)
                    if "leftHip" in pose and "rightHip" in pose:
                        bone(pose["leftHip"], pose["rightHip"], (148, 163, 184, 140), max(2, int(3.6 * sc)), casing=False)
                    for s_name, is_act in [("left", active_side == "LEFT"), ("right", active_side == "RIGHT")]:
                        col = (248, 250, 252, 245) if is_act else (148, 163, 184, 140)
                        bw = max(2, int((5.2 if is_act else 3.6) * sc))
                        for k1, k2 in [
                            (f"{s_name}Shoulder", f"{s_name}Elbow"),
                            (f"{s_name}Elbow", f"{s_name}Wrist"),
                            (f"{s_name}Shoulder", f"{s_name}Hip"),
                            (f"{s_name}Hip", f"{s_name}Knee"),
                            (f"{s_name}Knee", f"{s_name}Ankle"),
                            (f"{s_name}Ankle", f"{s_name}Heel"),
                            (f"{s_name}Heel", f"{s_name}FootIndex"),
                        ]:
                            if k1 in pose and k2 in pose:
                                bone(pose[k1], pose[k2], col, bw, casing=is_act)
                        if is_act:
                            for jk in [f"{s_name}Shoulder", f"{s_name}Elbow", f"{s_name}Wrist", f"{s_name}Hip", f"{s_name}Knee", f"{s_name}Ankle"]:
                                if jk in pose:
                                    jdot(pose[jk], max(4, int(8.0 * sc)), (34, 211, 238, 250))

                pref = "left" if active_side == "LEFT" else "right"
                hip = pose.get(f"{pref}Hip") or pose.get("leftHip") or pose.get("rightHip")
                knee = pose.get(f"{pref}Knee") or pose.get("leftKnee") or pose.get("rightKnee")
                shoulder = pose.get(f"{pref}Shoulder") or pose.get("leftShoulder") or pose.get("rightShoulder")
                elbow = pose.get(f"{pref}Elbow") or pose.get("leftElbow") or pose.get("rightElbow")
                wrist = pose.get(f"{pref}Wrist") or pose.get("leftWrist") or pose.get("rightWrist")
                ankle = pose.get(f"{pref}Ankle") or pose.get("leftAnkle") or pose.get("rightAnkle")

                if lift == "BENCH":
                    bar_y = fr["bar"][1] if fr["bar"] else None

                    def valid_forearm(e, w_pt):
                        if e is None or w_pt is None:
                            return False
                        if w_pt[1] > e[1] + 0.025:
                            return False
                        if bar_y is not None and abs(w_pt[1] - bar_y) > 0.095:
                            return False
                        return math.hypot(w_pt[0] - e[0], w_pt[1] - e[1]) <= 0.32

                    if camera_view != "FRONT":
                        draw_full_body()
                        if valid_forearm(elbow, wrist):
                            ex, ey = elbow[0] * out_w, elbow[1] * out_h
                            draw_dashed_line(draw, ex, ey - out_h * 0.18, ex, ey + out_h * 0.04, (250, 204, 21, 235), max(2, int(3.6 * sc)), int(10 * sc), int(8 * sc))
                            bone(elbow, wrist, (34, 211, 238, 250), max(4, int(8.5 * sc)))
                            jdot(elbow, max(6, int(9.5 * sc)), (250, 204, 21, 250))
                            jdot(wrist, max(5, int(8.0 * sc)), (34, 211, 238, 250))
                        if fr["pAng"] is not None and shoulder and elbow and wrist:
                            draw_joint_arc(draw, shoulder, elbow, wrist, 32 * sc, out_w, out_h, sc)
                            draw_pill(draw, elbow[0] * out_w, elbow[1] * out_h + 36 * sc, f"{int(fr['pAng'])}°", (14, 116, 144, 225), font_callout, sc, out_w, out_h)
                    else:
                        # Clean anatomical leg joints (hip -> knee -> ankle, NO crotch dot, NO green bars)
                        def valid_leg(u, l):
                            return u is not None and l is not None and l[1] >= u[1] - 0.03 and math.hypot(l[0] - u[0], l[1] - u[1]) <= 0.34

                        for h_pt, k_pt, a_pt in [
                            (pose.get("leftHip"), pose.get("leftKnee"), pose.get("leftAnkle")),
                            (pose.get("rightHip"), pose.get("rightKnee"), pose.get("rightAnkle")),
                        ]:
                            t_ok = valid_leg(h_pt, k_pt)
                            s_ok = valid_leg(k_pt, a_pt)
                            if t_ok:
                                bone(h_pt, k_pt, (248, 250, 252, 235), max(3, int(5.2 * sc)))
                            if s_ok:
                                bone(k_pt, a_pt, (248, 250, 252, 235), max(3, int(5.2 * sc)))
                            if t_ok and h_pt:
                                jdot(h_pt, max(4, int(7.0 * sc)), (34, 211, 238, 245))
                            if (t_ok or s_ok) and k_pt:
                                jdot(k_pt, max(4, int(7.0 * sc)), (34, 211, 238, 245))
                            if s_ok and a_pt:
                                jdot(a_pt, max(4, int(7.0 * sc)), (34, 211, 238, 245))

                        # Highlighted forearms, elbows, grip points & level barbell shaft span
                        lw, rw = pose.get("leftWrist"), pose.get("rightWrist")
                        le, re = pose.get("leftElbow"), pose.get("rightElbow")
                        l_ok, r_ok = valid_forearm(le, lw), valid_forearm(re, rw)

                        if l_ok and r_ok and bar_y is not None:
                            grip_shift_y = max(0.0, min(0.05, (lw[1] + rw[1]) * 0.5 - bar_y))
                        elif l_ok and bar_y is not None:
                            grip_shift_y = max(0.0, min(0.05, lw[1] - bar_y))
                        elif r_ok and bar_y is not None:
                            grip_shift_y = max(0.0, min(0.05, rw[1] - bar_y))
                        else:
                            f_lens = []
                            if l_ok:
                                f_lens.append(math.hypot((lw[0] - le[0]) * aspect, lw[1] - le[1]))
                            if r_ok:
                                f_lens.append(math.hypot((rw[0] - re[0]) * aspect, rw[1] - re[1]))
                            grip_shift_y = max(0.0, min(0.045, (sum(f_lens) / len(f_lens)) * 0.285)) if f_lens else 0.0

                        def grip_pt(el, wr):
                            if el is None or wr is None or grip_shift_y <= 0.0:
                                return wr
                            dy_el = el[1] - wr[1]
                            slope_x = max(-0.45, min(0.45, (wr[0] - el[0]) / dy_el)) if dy_el > 0.02 else 0.0
                            return [max(0.01, min(0.99, wr[0] + slope_x * grip_shift_y)), max(0.01, wr[1] - grip_shift_y)]

                        lg = grip_pt(le, lw) if l_ok else None
                        rg = grip_pt(re, rw) if r_ok else None

                        if lg and rg and abs(lw[1] - rw[1]) <= 0.045 and abs(lw[0] - rw[0]) >= 0.12:
                            bone(lg, rg, (224, 242, 254, 195), max(3, int(4.5 * sc)))
                        for el, wr, gr in [(le, lw, lg), (re, rw, rg)]:
                            if el is None or wr is None or gr is None:
                                continue
                            bone(el, gr, (34, 211, 238, 250), max(4, int(8.5 * sc)))
                            jdot(el, max(6, int(10.0 * sc)), (250, 204, 21, 250))
                            jdot(gr, max(5, int(8.0 * sc)), (34, 211, 238, 250))
                            dx = (wr[0] - el[0]) * aspect
                            dy = el[1] - wr[1]
                            if dy > 1e-4:
                                tilt = abs(math.degrees(math.atan2(dx, dy)))
                                if tilt <= 60:
                                    off_x = -36 * sc if el[0] < 0.5 else 36 * sc
                                    draw_pill(draw, el[0] * out_w + off_x, el[1] * out_h + 6 * sc, f"{int(tilt)}°", (14, 116, 144, 215), font_small, sc, out_w, out_h)

                elif lift == "DEADLIFT":
                    draw_full_body()
                    if hip and shoulder:
                        bone(hip, shoulder, (249, 115, 22, 250), max(4, int(8.5 * sc)))
                        if fr["pAng"] is not None:
                            mx = ((hip[0] + shoulder[0]) * 0.5) * out_w
                            my = ((hip[1] + shoulder[1]) * 0.5) * out_h - 26 * sc
                            draw_pill(draw, mx, my, f"{int(fr['pAng'])}°", (194, 65, 12, 225), font_callout, sc, out_w, out_h)
                    if fr["sAng"] is not None and shoulder and hip and knee:
                        draw_joint_arc(draw, shoulder, hip, knee, 34 * sc, out_w, out_h, sc)

                else:  # SQUAT / AUTO
                    draw_full_body()
                    depth = fr["pAng"]
                    if hip and knee:
                        kx, ky = knee[0] * out_w, knee[1] * out_h
                        span = out_w * 0.22
                        draw_dashed_line(draw, kx - span, ky, kx + span, ky, (250, 204, 21, 235), max(2, int(3.6 * sc)), int(10 * sc), int(8 * sc))
                        seg_col = (74, 222, 128, 250) if (depth is not None and depth <= -2.0) else ((250, 204, 21, 250) if (depth is not None and depth <= 2.5) else (56, 189, 248, 250))
                        bone(hip, knee, seg_col, max(4, int(8.5 * sc)))
                        if depth is not None:
                            mid_x = ((hip[0] + knee[0]) * 0.5) * out_w
                            mid_y = ((hip[1] + knee[1]) * 0.5) * out_h - 30 * sc
                            bg = (22, 163, 74, 230) if depth <= -2.0 else ((202, 138, 4, 230) if depth <= 2.5 else (30, 41, 59, 220))
                            ipf_cm = fr.get("ipfCm")
                            if ipf_cm is not None:
                                sign_cm = "+" if ipf_cm > 0.05 else ""
                                lbl = f"{format_signed_deg(depth)} ({sign_cm}{ipf_cm:.1f} cm)"
                            else:
                                lbl = format_signed_deg(depth)
                            draw_pill(draw, mid_x, mid_y, lbl, bg, font_callout, sc, out_w, out_h)
                    crease = pose.get(f"{pref}ThighCrease") or pose.get("leftThighCrease") or pose.get("rightThighCrease")
                    patella = pose.get(f"{pref}PatellaTop") or pose.get("leftPatellaTop") or pose.get("rightPatellaTop")
                    if crease:
                        jdot(crease, max(3, int(6.2 * sc)), (52, 211, 153, 250))
                    if patella:
                        jdot(patella, max(3, int(6.2 * sc)), (250, 204, 21, 250))
                    if fr["kAng"] is not None and hip and knee and ankle:
                        draw_joint_arc(draw, hip, knee, ankle, 34 * sc, out_w, out_h, sc)
                        draw_pill(draw, knee[0] * out_w + 44 * sc, knee[1] * out_h + 22 * sc, f"{int(fr['kAng'])}°", (14, 116, 144, 210), font_small, sc, out_w, out_h)
                    if fr["sAng"] is not None and hip and shoulder and fr["sAng"] > 10:
                        draw_pill(draw, ((hip[0] + shoulder[0]) * 0.5) * out_w - 38 * sc, ((hip[1] + shoulder[1]) * 0.5) * out_h, f"{int(fr['sAng'])}°", (51, 65, 85, 210), font_small, sc, out_w, out_h)

            # 5. Top HUD card + floating localized verdict pill + localized bottom bar
            m = int(18 * sc)
            th = int(104 * sc)
            draw.rounded_rectangle([(m, m), (out_w - m, m + th)], radius=int(20 * sc), fill=(13, 17, 23, 198), outline=(148, 163, 184, 125), width=max(1, int(1.8 * sc)))

            draw.text((m + int(20 * sc), m + int(14 * sc)), lift_label, fill=(255, 255, 255, 255), font=font_title)
            draw.text((m + int(20 * sc), m + int(54 * sc)), fr.get("hudRep", ""), fill=(203, 213, 225, 255), font=font_sub)

            vel_txt = f"{abs(fr['vel']):.2f} {unit_mps}" if fr["vel"] is not None else "—"
            vb = draw.textbbox((0, 0), vel_txt, font=font_vel)
            draw.text((out_w - m - int(20 * sc) - (vb[2] - vb[0]), m + int(16 * sc)), vel_txt, fill=(34, 211, 238, 255), font=font_vel)

            drift_txt = fr.get("hudDrift", "")
            db = draw.textbbox((0, 0), drift_txt, font=font_sub)
            draw.text((out_w - m - int(20 * sc) - (db[2] - db[0]), m + int(58 * sc)), drift_txt, fill=(203, 213, 225, 255), font=font_sub)

            if fr["verdict"] and fr.get("verdictBadge"):
                vc = VERDICT_COLORS.get(fr["verdict"], (100, 116, 139))
                bw_v, bh_v = int(178 * sc), int(42 * sc)
                vx0, vy0 = out_w - m - bw_v, m + th + int(10 * sc)
                draw.rounded_rectangle([(vx0, vy0), (vx0 + bw_v, vy0 + bh_v)], radius=int(14 * sc), fill=vc + (235,))
                tb = draw.textbbox((0, 0), fr["verdictBadge"], font=font_callout)
                tw_v, th_v = tb[2] - tb[0], tb[3] - tb[1]
                draw.text((vx0 + (bw_v - tw_v) * 0.5 - tb[0], vy0 + (bh_v - th_v) * 0.5 - tb[1]), fr["verdictBadge"], fill=(255, 255, 255, 255), font=font_callout)

            bh = int(76 * sc)
            draw.rounded_rectangle([(m, out_h - m - bh), (out_w - m, out_h - m)], radius=int(18 * sc), fill=(13, 17, 23, 198), outline=(148, 163, 184, 125), width=max(1, int(1.8 * sc)))
            bot_txt = fr.get("hudBottom", "")
            bb = draw.textbbox((0, 0), bot_txt, font=font_sub)
            bw_t, bh_t = bb[2] - bb[0], bb[3] - bb[1]
            tx = max(m + int(14 * sc), (out_w - bw_t) * 0.5)
            draw.text((tx - bb[0], out_h - m - bh + (bh - bh_t) * 0.5 - bb[1]), bot_txt, fill=(203, 213, 225, 255), font=font_sub)

        comp = Image.alpha_composite(pil, overlay).convert("RGB")
        writer.write(cv2.cvtColor(np.array(comp), cv2.COLOR_RGB2BGR))
        idx += 1

    cap.release()
    writer.release()


def main():
    parser = argparse.ArgumentParser(description="Run LiftLens analysis locally and render phone-parity preview MP4.")
    parser.add_argument("video", help="Path to input .mp4 video")
    parser.add_argument("--lift", default="AUTO", choices=["AUTO", "SQUAT", "BENCH", "DEADLIFT"])
    parser.add_argument("--lang", default="EN", choices=["EN", "DE", "RU"])
    parser.add_argument("--backend", default="nlf_onnx", choices=["nlf_onnx", "blazepose"])
    parser.add_argument("--model-dir", default=MODEL_DIR, help="Directory holding exported FP16 ONNX models")
    args = parser.parse_args()

    os.makedirs(OUT_DIR, exist_ok=True)
    stem = os.path.splitext(os.path.basename(args.video))[0]
    trace_path = os.path.join(OUT_DIR, f"{stem}_trace.json")
    result_path = os.path.join(OUT_DIR, f"{stem}_result.json")
    out_mp4 = os.path.join(OUT_DIR, f"{stem}_analyzed.mp4")
    out_txt = os.path.join(OUT_DIR, f"{stem}_report.txt")

    if args.backend == "nlf_onnx":
        print(f"[1/3] Extracting 3D NLF-L FP16 ONNX + plate trace (~22 fps) from {args.video}...")
        extract_trace_nlf_onnx(args.video, trace_path, args.model_dir)
    else:
        print(f"[1/3] Extracting BlazePose trace (~22 fps) from {args.video}...")
        extract_trace(args.video, trace_path, args.lift)
    print(f"[2/3] Running production Kotlin PowerliftingAnalyzer ({args.lift}, {args.lang})...")
    run_kotlin_analyzer(trace_path, result_path, args.lift, args.lang)
    with open(result_path, "r", encoding="utf-8") as f:
        report = json.load(f)["reportText"]
    with open(out_txt, "w", encoding="utf-8") as f:
        f.write(report + "\n")
    print(f"[3/3] Rendering phone-parity preview video -> {out_mp4}...")
    render_annotated_video(args.video, result_path, out_mp4)
    print(f"\nDone! Video: {out_mp4}\nReport: {out_txt}")


if __name__ == "__main__":
    main()
