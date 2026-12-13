"""
Local desktop preview runner for LiftLens.
Runs BlazePose Heavy (with tight ROI spotter guard) + the EXACT production Kotlin
PowerliftingAnalyzer via Gradle, then renders an annotated MP4 video and text report
into `preview_out/` so you can inspect results right on your PC.

Usage:
    python tools/preview_video.py "samples/squat_front.mp4" --lift AUTO --lang RU
"""
import argparse
import bisect
import json
import math
import os
import subprocess
import sys
import urllib.request
import cv2
import mediapipe as mp
import numpy as np
from PIL import Image, ImageDraw, ImageFont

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


ARM_KEYS = {"leftShoulder", "rightShoulder", "leftElbow", "rightElbow", "leftWrist", "rightWrist"}


def extract_trace(video_path: str, trace_path: str, lift: str = "AUTO"):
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
    stride = max(1, int(round(fps / 18.0)))

    det_video = make_det(mp.tasks.vision.RunningMode.VIDEO)
    det_roi = make_det(mp.tasks.vision.RunningMode.IMAGE)

    is_bench = (lift == "BENCH")
    frames_out = []
    locked_bbox = None
    locked_cx = None
    locked_count = 0
    spotter_x = None
    idx = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if idx % stride == 0:
            ts_us = int((idx / fps) * 1_000_000)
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
                        # Upper-body bench crop clips legs/feet -> never emit hallucinated knees/ankles from it
                        if is_bench:
                            for lk in ["leftAnkle", "rightAnkle", "leftHeel", "rightHeel", "leftFootIndex", "rightFootIndex", "leftKnee", "rightKnee"]:
                                p2.pop(lk, None)
                        cx2 = torso_cx(p2)
                        if cx2 is not None and abs(cx2 - locked_cx) <= 0.18:
                            if jumped:
                                p, cx = p2, cx2
                            elif bench_arm_score(p2) > bench_arm_score(p):
                                # Merge clean upper-body ROI arms with full-frame unclipped hips & feet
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
                    # Keep full vertical envelope so bench upper-body crop doesn't shrink locked_bbox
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


def load_font(size: int):
    for cand in [r"C:\Windows\Fonts\segoeuib.ttf", r"C:\Windows\Fonts\arialbd.ttf", r"C:\Windows\Fonts\arial.ttf"]:
        if os.path.exists(cand):
            return ImageFont.truetype(cand, size)
    return ImageFont.load_default()


def render_annotated_video(video_path: str, result_path: str, out_mp4: str):
    with open(result_path, "r", encoding="utf-8") as f:
        res = json.load(f)

    frames = res["frames"]
    reps = res["reps"]
    timestamps = [fr["t"] for fr in frames]
    active_side = res["activeSide"]
    camera_view = res.get("cameraView", "PROFILE")
    lift = res["detectedLift"]

    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    src_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    src_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    scale_out = min(1.0, 960.0 / max(src_w, src_h))
    out_w = int(src_w * scale_out) // 2 * 2
    out_h = int(src_h * scale_out) // 2 * 2
    sc = min(out_w, out_h) / 720.0

    font_title = load_font(max(14, int(24 * sc)))
    font_sub = load_font(max(12, int(18 * sc)))
    font_pill = load_font(max(12, int(20 * sc)))

    writer = cv2.VideoWriter(out_mp4, cv2.VideoWriter_fourcc(*"mp4v"), fps, (out_w, out_h))
    idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        ts_us = int((idx / fps) * 1_000_000)
        if out_w != src_w or out_h != src_h:
            frame = cv2.resize(frame, (out_w, out_h))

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
                        draw.line(pts, fill=(203, 213, 225, 95), width=max(2, int(4 * sc)))

            # 2. Active rep bar path + plumb line
            active_rep = next((r for r in reps if r["repNumber"] == fr["rep"]), None)
            if active_rep:
                s_bar = frames[active_rep["startFrameIdx"]]["bar"]
                if s_bar:
                    rx = s_bar[0] * out_w
                    draw.line([(rx, out_h * 0.12), (rx, out_h * 0.88)], fill=(226, 232, 240, 140), width=max(1, int(2 * sc)))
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
                            draw.line([(prev_b[0] * out_w, prev_b[1] * out_h), (b[0] * out_w, b[1] * out_h)], fill=col + (240,), width=max(3, int(6 * sc)))
                    prev_b = b
                    prev_t = frames[i]["t"]

            # 3. Skeleton / Lift-specific anatomy overlay (mirrors OverlayRenderer.kt)
            pose = fr["pose"]
            if pose:
                def bone(a, b, col, w_px):
                    draw.line([(a[0] * out_w, a[1] * out_h), (b[0] * out_w, b[1] * out_h)], fill=(10, 14, 20, 185), width=w_px + 4)
                    draw.line([(a[0] * out_w, a[1] * out_h), (b[0] * out_w, b[1] * out_h)], fill=col, width=w_px)

                def jdot(pt, r_px, col):
                    px, py = pt[0] * out_w, pt[1] * out_h
                    draw.ellipse([(px - r_px, py - r_px), (px + r_px, py + r_px)], fill=col, outline=(255, 255, 255, 255), width=max(2, int(2.5 * sc)))

                if lift == "BENCH":
                    # Clean Bench overlay: NO lower-body/torso skeleton; highlight clean forearms, elbows, wrists & barbell span
                    bar_y = fr["bar"][1] if fr["bar"] else None

                    def valid_forearm(e, w_pt):
                        if e is None or w_pt is None:
                            return False
                        if w_pt[1] > e[1] + 0.025:
                            return False
                        if bar_y is not None and abs(w_pt[1] - bar_y) > 0.08:
                            return False
                        return math.hypot(w_pt[0] - e[0], w_pt[1] - e[1]) <= 0.32

                    if camera_view == "PROFILE":
                        s_pref = "left" if active_side == "LEFT" else "right"
                        sh = pose.get(f"{s_pref}Shoulder") or pose.get("leftShoulder") or pose.get("rightShoulder")
                        el = pose.get(f"{s_pref}Elbow") or pose.get("leftElbow") or pose.get("rightElbow")
                        wr = pose.get(f"{s_pref}Wrist") or pose.get("leftWrist") or pose.get("rightWrist")
                        if sh and el:
                            bone(sh, el, (248, 250, 252, 240), max(3, int(5 * sc)))
                        if valid_forearm(el, wr):
                            bone(el, wr, (34, 211, 238, 245), max(4, int(8 * sc)))
                        if sh:
                            jdot(sh, max(5, int(8 * sc)), (34, 211, 238, 240))
                        if el:
                            jdot(el, max(6, int(10 * sc)), (250, 204, 21, 245))
                        if wr:
                            jdot(wr, max(5, int(8.5 * sc)), (34, 211, 238, 245))
                        hip_p = pose.get(f"{s_pref}Hip") or pose.get("leftHip") or pose.get("rightHip")
                        if hip_p:
                            hx, hy = hip_p[0] * out_w, hip_p[1] * out_h
                            hw = 26 * sc
                            draw.line([(hx - hw, hy), (hx + hw, hy)], fill=(10, 14, 20, 185), width=max(4, int(9 * sc)))
                            draw.line([(hx - hw, hy), (hx + hw, hy)], fill=(74, 222, 128, 235), width=max(3, int(5 * sc)))
                            jdot(hip_p, max(4, int(6 * sc)), (74, 222, 128, 240))
                        ank_p = pose.get(f"{s_pref}Ankle") or pose.get("leftAnkle") or pose.get("rightAnkle")
                        if ank_p:
                            ax, ay = ank_p[0] * out_w, ank_p[1] * out_h
                            fw_pad = 20 * sc
                            draw.line([(ax - fw_pad, ay), (ax + fw_pad, ay)], fill=(10, 14, 20, 185), width=max(4, int(9 * sc)))
                            draw.line([(ax - fw_pad, ay), (ax + fw_pad, ay)], fill=(74, 222, 128, 235), width=max(3, int(5 * sc)))
                            jdot(ank_p, max(4, int(5.5 * sc)), (74, 222, 128, 240))
                    else:
                        lw, rw = pose.get("leftWrist"), pose.get("rightWrist")
                        le, re = pose.get("leftElbow"), pose.get("rightElbow")
                        l_ok, r_ok = valid_forearm(le, lw), valid_forearm(re, rw)
                        if l_ok and r_ok and abs(lw[1] - rw[1]) <= 0.045 and abs(lw[0] - rw[0]) >= 0.12:
                            bone(lw, rw, (224, 242, 254, 195), max(3, int(4.5 * sc)))
                        for el, wr in [(le, lw), (re, rw)]:
                            if not valid_forearm(el, wr):
                                continue
                            bone(el, wr, (34, 211, 238, 245), max(4, int(8.5 * sc)))
                            jdot(el, max(6, int(10.0 * sc)), (250, 204, 21, 245))
                            jdot(wr, max(5, int(8.0 * sc)), (34, 211, 238, 245))

                        # Calm hip-contact bench-seat tick
                        lh, rh = pose.get("leftHip"), pose.get("rightHip")
                        hip_c = ((lh[0] + rh[0]) * 0.5, (lh[1] + rh[1]) * 0.5) if (lh and rh) else (lh or rh)
                        if hip_c:
                            hx, hy = hip_c[0] * out_w, hip_c[1] * out_h
                            hw = 30 * sc
                            draw.line([(hx - hw, hy), (hx + hw, hy)], fill=(10, 14, 20, 185), width=max(4, int(9 * sc)))
                            draw.line([(hx - hw, hy), (hx + hw, hy)], fill=(74, 222, 128, 235), width=max(3, int(5 * sc)))
                            jdot(hip_c, max(4, int(6 * sc)), (74, 222, 128, 240))

                        # Calm foot-placement ground pads
                        for ak in ["leftAnkle", "rightAnkle"]:
                            ank = pose.get(ak)
                            if not ank:
                                continue
                            if hip_c and ank[1] < hip_c[1] + 0.03:
                                continue
                            ax, ay = ank[0] * out_w, ank[1] * out_h
                            fw_pad = 20 * sc
                            draw.line([(ax - fw_pad, ay), (ax + fw_pad, ay)], fill=(10, 14, 20, 185), width=max(4, int(9 * sc)))
                            draw.line([(ax - fw_pad, ay), (ax + fw_pad, ay)], fill=(74, 222, 128, 235), width=max(3, int(5 * sc)))
                            jdot(ank, max(4, int(5.5 * sc)), (74, 222, 128, 240))
                else:
                    def bone_k(k1, k2, col, w_px):
                        if k1 in pose and k2 in pose:
                            bone(pose[k1], pose[k2], col, w_px)

                    bone_k("leftShoulder", "rightShoulder", (148, 163, 184, 150), max(2, int(3 * sc)))
                    bone_k("leftHip", "rightHip", (148, 163, 184, 150), max(2, int(3 * sc)))
                    for side_name, is_act in [("left", active_side == "LEFT"), ("right", active_side == "RIGHT")]:
                        col = (248, 250, 252, 240) if is_act else (148, 163, 184, 130)
                        bw = max(2, int((5 if is_act else 3) * sc))
                        bone_k(f"{side_name}Shoulder", f"{side_name}Elbow", col, bw)
                        bone_k(f"{side_name}Elbow", f"{side_name}Wrist", col, bw)
                        bone_k(f"{side_name}Shoulder", f"{side_name}Hip", col, bw)
                        bone_k(f"{side_name}Hip", f"{side_name}Knee", col, bw)
                        bone_k(f"{side_name}Knee", f"{side_name}Ankle", col, bw)
                        if is_act:
                            for jk in [f"{side_name}Shoulder", f"{side_name}Hip", f"{side_name}Knee", f"{side_name}Ankle"]:
                                if jk in pose:
                                    jdot(pose[jk], max(4, int(7 * sc)), (34, 211, 238, 240))

            # 4. Current bar reticle
            if fr["bar"]:
                bx, by = fr["bar"][0] * out_w, fr["bar"][1] * out_h
                col = PHASE_COLORS.get(fr["phase"], (34, 211, 238))
                r_px = max(5, int(9 * sc))
                draw.ellipse([(bx - r_px, by - r_px), (bx + r_px, by + r_px)], fill=col + (240,), outline=(255, 255, 255, 255), width=2)

            # 5. Top HUD + Verdict + Bottom bar
            m = int(16 * sc)
            th = int(92 * sc)
            draw.rounded_rectangle([(m, m), (out_w - m, m + th)], radius=int(16 * sc), fill=(13, 17, 23, 200), outline=(148, 163, 184, 130), width=2)
            rep_lbl = f"Rep {fr['rep']}/{len(reps)} • {fr['phase']}" if fr["rep"] else f"Reps: {len(reps)} • {fr['phase']}"
            draw.text((m + int(16 * sc), m + int(12 * sc)), lift, fill=(255, 255, 255, 255), font=font_title)
            draw.text((m + int(16 * sc), m + int(48 * sc)), rep_lbl, fill=(203, 213, 225, 255), font=font_sub)

            vel_txt = f"{abs(fr['vel']):.2f} m/s" if fr["vel"] is not None else "—"
            drift_txt = f"Drift: {fr['drift']:+.1f} cm"
            draw.text((out_w - m - int(155 * sc), m + int(12 * sc)), vel_txt, fill=(34, 211, 238, 255), font=font_title)
            draw.text((out_w - m - int(175 * sc), m + int(48 * sc)), drift_txt, fill=(203, 213, 225, 255), font=font_sub)

            if fr["verdict"]:
                vc = VERDICT_COLORS.get(fr["verdict"], (100, 116, 139))
                bw_v, bh_v = int(185 * sc), int(38 * sc)
                vx0, vy0 = out_w - m - bw_v, m + th + int(8 * sc)
                draw.rounded_rectangle([(vx0, vy0), (vx0 + bw_v, vy0 + bh_v)], radius=int(10 * sc), fill=vc + (235,))
                draw.text((vx0 + int(16 * sc), vy0 + int(8 * sc)), fr["verdict"], fill=(255, 255, 255, 255), font=font_pill)

            bh = int(62 * sc)
            draw.rounded_rectangle([(m, out_h - m - bh), (out_w - m, out_h - m)], radius=int(14 * sc), fill=(13, 17, 23, 200), outline=(148, 163, 184, 130), width=2)
            p_str = f"{fr['pAng']:+.1f}°" if fr["pAng"] is not None else "—"
            s_str = f"{int(fr['sAng'])}°" if fr["sAng"] is not None else "—"
            k_str = f"{int(fr['kAng'])}°" if fr["kAng"] is not None else "—"
            bot_txt = f"Primary: {p_str}  |  Secondary: {s_str}  |  Knee: {k_str}"
            draw.text((m + int(18 * sc), out_h - m - bh + int(18 * sc)), bot_txt, fill=(226, 232, 240, 255), font=font_sub)

        comp = Image.alpha_composite(pil, overlay).convert("RGB")
        writer.write(cv2.cvtColor(np.array(comp), cv2.COLOR_RGB2BGR))
        idx += 1

    cap.release()
    writer.release()


def main():
    parser = argparse.ArgumentParser(description="Run LiftLens analysis locally and render preview MP4.")
    parser.add_argument("video", help="Path to input .mp4 video")
    parser.add_argument("--lift", default="AUTO", choices=["AUTO", "SQUAT", "BENCH", "DEADLIFT"])
    parser.add_argument("--lang", default="EN", choices=["EN", "DE", "RU"])
    args = parser.parse_args()

    os.makedirs(OUT_DIR, exist_ok=True)
    stem = os.path.splitext(os.path.basename(args.video))[0]
    trace_path = os.path.join(OUT_DIR, f"{stem}_trace.json")
    result_path = os.path.join(OUT_DIR, f"{stem}_result.json")
    out_mp4 = os.path.join(OUT_DIR, f"{stem}_analyzed.mp4")
    out_txt = os.path.join(OUT_DIR, f"{stem}_report.txt")

    print(f"[1/3] Extracting BlazePose trace from {args.video}...")
    extract_trace(args.video, trace_path, args.lift)
    print(f"[2/3] Running production Kotlin PowerliftingAnalyzer ({args.lift}, {args.lang})...")
    run_kotlin_analyzer(trace_path, result_path, args.lift, args.lang)
    with open(result_path, "r", encoding="utf-8") as f:
        report = json.load(f)["reportText"]
    with open(out_txt, "w", encoding="utf-8") as f:
        f.write(report + "\n")
    print(f"[3/3] Rendering preview video -> {out_mp4}...")
    render_annotated_video(args.video, result_path, out_mp4)
    print(f"\nDone! Video: {out_mp4}\nReport: {out_txt}")


if __name__ == "__main__":
    main()
