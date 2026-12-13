# LiftLens 🏋️‍♂️

[![Android CI](https://github.com/denisnsc/liftlens/actions/workflows/android-ci.yml/badge.svg)](https://github.com/denisnsc/liftlens/actions/workflows/android-ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-22d3ee.svg)](LICENSE)
[![Platform: Android](https://img.shields.io/badge/Android-8.0%2B%20(API%2026)-4ade80.svg)](#installation)
[![Offline](https://img.shields.io/badge/100%25-Offline%20On--Device-f97316.svg)](#architecture)

**Offline Android powerlifting video analyzer built for Telegram chats.**  
Share a **Squat**, **Bench Press**, or **Deadlift** video (single or multi-rep) directly from Telegram — LiftLens runs 100% locally on your device (no servers, no API keys, no subscriptions) and renders an annotated MP4 video with barbell trajectory, skeleton overlay, joint angles, velocity, and an IPF-style technique breakdown ready to send straight back to the chat.

---

## Features

- **Multi-Language Support (`EN` / `DE` / `RU`) & Adaptive Theme** — English by default with an instant in-app language switcher, plus automatic **System / Light / Dark** theme switching that follows your phone's theme or lets you override manually.
- **Persistent Background Analysis Queue & History** — analyses run inside an Android Foreground Service with live notification progress so switching apps or locking your phone never drops progress, and all past sets (annotated video, metrics, report) are persisted locally on device.
- **Native 3D On-Device AI with Switchable Models & Snapdragon NPU/GPU Acceleration** — slim APK downloads a one-time FP16 ONNX pack on first launch, with an in-app switcher between **Fast 3D (`NLF-S`, 42 MB, ~9× faster)** and **Precision 3D (`NLF-L`, 237 MB)** plus **YOLOX-tiny** locked-envelope lifter tracking and **RF-DETR** barbell near-plate detection. Accelerated on Qualcomm Snapdragon **Hexagon HTP NPU / Adreno GPU** (including Snapdragon 8 Elite / Galaxy S25 Ultra) via `onnxruntime-android-qnn` with automatic XNNPACK CPU fallback. Zero servers or API keys.
- **Two-Way Telegram Workflow**
  - **Telegram → LiftLens**: tap **Share → LiftLens** on any video inside a Telegram chat.
  - **LiftLens → Telegram**: one-tap **Send to Telegram** shares the rendered H.264 MP4 (preserving original audio) together with the formatted technique breakdown (and copies the text to the clipboard as a backup).
- **Multi-Rep Set Segmentation** — automatically detects `1..N` reps while trimming walkout, unrack, bracing, and walking off the platform.
- **Viewpoint-Invariant 3D Auto Exercise & Camera Angle Detection** — automatically classifies **Squat**, **Bench Press**, or **Deadlift** using 3D torso orientation (accurate even from foot-end or 3/4 angles) and adapts overlays to profile vs. front views.
- **Hardware-Accelerated Video Overlay (OpenGL ES + MediaCodec)**
  - Phase-colored glowing **bar path** (eccentric = cyan, pause = yellow, concentric = orange, lockout = green) + ghost trails of previous reps + vertical plumb reference line.
  - Occlusion-aware 3D pose skeleton (dims/dashes joints hidden behind 20 kg plates) with **Squat parallel line**, IPF hip-crease & patella-top surface markers, and signed depth callouts (e.g. `-7.2° (-3.4 cm)`).
  - Live top & bottom telemetry HUD (rep counter, phase, metric velocity in m/s, horizontal drift in cm, instant verdict).
- **Native 3D IPF-Style Technique Analysis**
  - **Squat**: true 3D hip-to-parallel thigh angle + literal cm **IPF surface depth** (anterior hip crease vs. top of patella), 3D torso lean, 3D knee angle, early hip rise (good-morning check), horizontal bar drift, tempo & velocity.
  - **Bench Press**: dedicated barbell near-plate tracking through 20 kg plate wrist occlusion, chest pause duration (strict IPF vs. regular), viewpoint-invariant 3D elbow lockout with occlusion gating, forearm verticality, hip/foot stability, and J-curve travel.
  - **Deadlift**: barbell plate tracking, 3D start back angle vs. floor, 3D hip & knee lockout angles, early hip shoot-up, hitching/dip detection, and bar drift off shins.

---

## Telegram Workflow

1. Open a lift video in any Telegram chat (or pick a video from your Gallery inside **LiftLens**).
2. Tap **Share → LiftLens**.
3. Pick the lift (or leave **Auto**), optionally adjust lifter height and **Strict IPF Judge** mode, then tap **Analyze**.
4. Review the annotated video and per-rep breakdown cards (tapping any rep card seeks the video player straight to that rep).
5. Tap **Send to Telegram** to post the annotated video and technique summary back into the chat.

---

## Architecture

```mermaid
flowchart LR
    A["Input Video (Telegram / Gallery)"] --> B["Pass 1A: MediaCodec GL + YOLOX-tiny Envelope"]
    B --> C["Pass 1B: NLF-L 3D (21 pts) + RF-DETR Plate Detector"]
    C --> D["Pure-Kotlin 3D Biomechanics Engine"]
    D --> E["Pass 2: MediaCodec + OpenGL Compositor"]
    E --> F["H.264 MP4 + Original Audio + Report"]
    F --> G["One-Tap Share to Telegram / Gallery"]
```

### Project Layout

- `app/src/main/java/com/liftlens/app/domain/` — Pure Kotlin 2D/3D models, signal smoothing, metric 3D geometry (`Geometry3DUtils`), 3D auto lift classifier, multi-rep segmenter, IPF rule engine, and report generator (100% JVM unit-testable).
- `app/src/main/java/com/liftlens/app/vision/` — On-start FP16 model downloader (`ModelManager`), pure-Kotlin NLF pinhole reconstruction (`NlfPinholeMath`), ONNX Runtime 3D pose & barbell plate extractors (`Nlf3dPoseExtractor`, `BarbellPlateDetector`), hardware OpenGL ES + MediaCodec transcoder, and occlusion-aware overlay renderer.
- `app/src/main/java/com/liftlens/app/tasks/` — Atomic disk-backed persistent task store (`AnalysisTaskStore`), sequential background worker (`AnalysisTaskCoordinator`), and Android Foreground Service (`AnalysisForegroundService`).
- `app/src/main/java/com/liftlens/app/ui/` — Adaptive Dark/Light Jetpack Compose UI with persistent task history, on-start model download card, Media3 ExoPlayer, and interactive per-rep seeking.
- `app/src/main/java/com/liftlens/app/share/` — Telegram-first sharing via `FileProvider` + `MediaStore` Gallery export.
- `app/src/test/` — Synthetic 2D/3D multi-rep tests, pinhole math golden parity tests, localization parity tests, and real anonymized gym/meet validation traces.
- `tools/` — FP16 ONNX model pack exporter (`export_nlf_onnx.py`) and local desktop preview tool (`preview_video.py`).

---

## Installation

Download the latest **`LiftLens-arm64-v8a.apk`** (for modern 64-bit Android 8.0+ devices; includes Qualcomm QNN Hexagon NPU/GPU runtime libraries, no AI model weights bundled) from the [Releases](https://github.com/denisnsc/liftlens/releases) page (or **Actions → Artifacts**) and install it on your Android device. On first launch, LiftLens automatically downloads the default **Fast 3D** FP16 ONNX pack (~113 MB, with optional **Precision 3D** ~237 MB upgrade) once for offline use.

### Build from Source

Requirements: **JDK 17+** and **Android SDK 35**.

```bash
# Run unit tests + real-video biomechanics validation
./gradlew testDebugUnitTest

# Build split APKs (arm64-v8a + universal)
./gradlew assembleDebug
```

Output APKs are generated in `app/build/outputs/apk/debug/`.

---

## License & Third-Party Models

- **LiftLens Source Code:** Licensed under the **MIT License** — see [LICENSE](LICENSE).
- **Downloaded Model Weights & Third-Party Libraries:** Model weights are **not** bundled in this repository or APK and are downloaded separately at runtime under their respective upstream licenses. In particular, the pretrained **NLF-L v0.3.2** weights (and derived SMPL/SMPL-X canonical mappings) are restricted to **non-commercial research / personal use only**, while the **RF-DETR barbell plate detector** and **YOLOX-tiny** detector are **Apache-2.0**. See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for full details and citations.
