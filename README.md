# LiftLens 🏋️‍♂️

[![Android CI](https://github.com/denisnsc/liftlens/actions/workflows/android-ci.yml/badge.svg)](https://github.com/denisnsc/liftlens/actions/workflows/android-ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-22d3ee.svg)](LICENSE)
[![Platform: Android](https://img.shields.io/badge/Android-8.0%2B%20(API%2026)-4ade80.svg)](#installation)
[![Offline](https://img.shields.io/badge/100%25-Offline%20On--Device-f97316.svg)](#architecture)

**Offline Android powerlifting video analyzer built for Telegram chats.**  
Share a **Squat**, **Bench Press**, or **Deadlift** video (single or multi-rep) directly from Telegram — LiftLens runs 100% locally on your device (no servers, no API keys, no subscriptions) and renders an annotated MP4 video with barbell trajectory, skeleton overlay, joint angles, velocity, and an IPF-style technique breakdown ready to send straight back to the chat.

---

## Features

- **Multi-Language Support (`EN` / `DE` / `RU`)** — English by default, with an instant in-app switcher translating the UI, video HUD overlay, and Telegram technique breakdown.
- **100% Offline On-Device ML** — bundled 33-point **ML Kit Pose Detection Accurate** (BlazePose) + local barbell sleeve contrast refiner. Zero internet required.
- **Two-Way Telegram Workflow**
  - **Telegram → LiftLens**: tap **Share → LiftLens** on any video inside a Telegram chat.
  - **LiftLens → Telegram**: one-tap **Send to Telegram** shares the rendered H.264 MP4 (preserving original audio) together with the formatted technique breakdown (and copies the text to the clipboard as a backup).
- **Multi-Rep Set Segmentation** — automatically detects `1..N` reps while trimming walkout, unrack, bracing, and walking off the platform.
- **Auto Exercise & Camera Angle Detection** — automatically classifies **Squat**, **Bench Press**, or **Deadlift**, and adapts to profile vs. front camera views.
- **Hardware-Accelerated Video Overlay (OpenGL ES + MediaCodec)**
  - Phase-colored glowing **bar path** (eccentric = cyan, pause = yellow, concentric = orange, lockout = green) + ghost trails of previous reps + vertical plumb reference line.
  - Pose skeleton with **Squat parallel line** and signed depth angle callouts (e.g. `-7.2°` below parallel).
  - Live top & bottom telemetry HUD (rep counter, phase, estimated velocity in m/s, horizontal drift in cm, instant verdict).
- **Offline IPF-Style Technique Analysis**
  - **Squat**: perspective-invariant hip-to-parallel depth angle (`-7°` = below parallel), torso lean, knee angle, early hip rise (good-morning check), horizontal bar drift, tempo & velocity.
  - **Bench Press**: chest pause duration (strict IPF vs. regular), elbow lockout angle, forearm verticality, J-curve travel.
  - **Deadlift**: start back angle vs. floor, hip & knee lockout angles, early hip shoot-up, hitching/dip detection, bar drift off shins.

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
    A["Input Video (Telegram / Gallery)"] --> B["Pass 1: MediaCodec + OpenGL Pbuffer"]
    B --> C["ML Kit Pose Accurate (33 pts) + BarRefiner"]
    C --> D["Pure-Kotlin Biomechanics Engine"]
    D --> E["Pass 2: MediaCodec + OpenGL Compositor"]
    E --> F["H.264 MP4 + Original Audio + Report"]
    F --> G["One-Tap Share to Telegram / Gallery"]
```

### Project Layout

- `app/src/main/java/com/liftlens/app/domain/` — Pure Kotlin models, signal smoothing, perspective-invariant geometry, auto lift classifier, multi-rep segmenter, IPF rule engine, and report generator (100% JVM unit-testable).
- `app/src/main/java/com/liftlens/app/vision/` — Hardware-accelerated OpenGL ES + MediaCodec two-pass decoder/encoder, offline ML Kit Pose extractor, local barbell refiner, and Canvas telemetry overlay renderer.
- `app/src/main/java/com/liftlens/app/ui/` — Dark-themed Jetpack Compose UI with built-in Media3 ExoPlayer and interactive per-rep seeking.
- `app/src/main/java/com/liftlens/app/share/` — Telegram-first sharing via `FileProvider` + `MediaStore` Gallery export.
- `app/src/test/` — Synthetic multi-rep tests + real anonymized gym/meet BlazePose validation traces.

---

## Installation

Download the latest **`LiftLens-arm64-v8a.apk`** (~51 MB, for modern Android 8.0+ devices) from the [Releases](https://github.com/denisnsc/liftlens/releases) page (or **Actions → Artifacts**) and install it on your Android device.

### Build from Source

Requirements: **JDK 17+** and **Android SDK 35**.

```bash
# Run unit tests + real-video biomechanics validation
./gradlew testDebugUnitTest

# Build split APKs (arm64-v8a, armeabi-v7a, universal)
./gradlew assembleDebug
```

Output APKs are generated in `app/build/outputs/apk/debug/`.

---

## License

This project is licensed under the **MIT License** — see [LICENSE](LICENSE) for details.
