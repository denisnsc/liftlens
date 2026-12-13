# LiftLens 🏋️‍♂️

[![Android CI](https://github.com/denisnsc/liftlens/actions/workflows/android-ci.yml/badge.svg)](https://github.com/denisnsc/liftlens/actions/workflows/android-ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-22d3ee.svg)](LICENSE)
[![Platform: Android](https://img.shields.io/badge/Android-8.0%2B%20(API%2026)-4ade80.svg)](#installation)
[![Offline](https://img.shields.io/badge/100%25-Offline%20On--Device-f97316.svg)](#architecture)

**Offline Android powerlifting video analyzer built for Telegram chats.**  
Drop a **Squat**, **Bench Press**, or **Deadlift** video (single or multi-rep) right from Telegram — LiftLens runs 100% locally on your phone (no servers, no API keys, no subscriptions) and renders an annotated MP4 video with barbell trajectory, skeleton, joint angles, velocity, and an IPF-style Russian technique breakdown ready to share back to the chat.

> **Офлайн Android-приложение для разбора техники приседа, жима лёжа и становой тяги с прямой интеграцией Telegram.**  
> Работает полностью локально на телефоне без серверов и LLM API: считает все повторы в подходе, рисует траекторию штанги, скелет, углы и формирует готовый вердикт для отправки обратно в чат.

---

## Features / Возможности

- **100% Offline On-Device ML** — bundled 33-point **ML Kit Pose Detection Accurate** (BlazePose) + local barbell sleeve contrast refiner. Zero internet required.
- **Two-Way Telegram Workflow**
  - **Telegram → LiftLens**: tap *Share → LiftLens* on any video inside a Telegram chat.
  - **LiftLens → Telegram**: one-tap *«Отправить видео и разбор в Telegram»* sends the rendered H.264 MP4 (preserving original audio) together with the formatted technique report (and copies the text to clipboard as a backup).
- **Multi-Rep Set Segmentation** — automatically detects 1..N reps while trimming walkout, unrack, bracing, and walking off the platform.
- **Auto Exercise & Angle Detection** — detects **Squat**, **Bench Press**, or **Deadlift**, plus profile vs. front camera view.
- **Hardware-Accelerated Video Overlay (OpenGL ES + MediaCodec)**
  - Phase-colored glowing **bar path** (eccentric = cyan, pause = yellow, concentric = orange, lockout = green) + ghost trails of previous reps + vertical plumb reference line.
  - Pose skeleton with **Squat parallel line** and signed depth angle callouts (e.g. `-7.2°` below parallel).
  - Live top & bottom telemetry HUD (rep counter, phase, estimated speed in m/s, drift in cm, instant verdict).
- **Offline IPF-Style Technique Coaching**
  - **Присед (Squat)**: perspective-invariant hip-to-parallel angle (`-7°` = below parallel), torso lean, knee angle, early hip rise («клёвок»), bar horizontal drift, tempo & velocity.
  - **Жим лёжа (Bench Press)**: chest pause duration (strict IPF vs. regular), elbow lockout angle, forearm verticality, J-curve travel.
  - **Становая тяга (Deadlift)**: start back angle vs. floor, hip & knee lockout angles, early hip shoot-up, hitching/dip detection, bar drift off shins.

---

## Telegram Workflow / Как пользоваться с Telegram

1. Открой видео подхода в чате Telegram (или выбери видео из галереи внутри **LiftLens**).
2. Нажми **«Поделиться» → LiftLens**.
3. Выбери упражнение (или оставь **Авто**), при желании скорректируй рост атлета и режим *«Строгий судья IPF»*, нажми **«Анализировать подход»**.
4. Посмотри видео с наложенной траекторией и разбором по каждому повтору (нажатие на карточку повтора перематывает видео к началу повтора).
5. Нажми **«Отправить видео и разбор в Telegram»** — готовый ролик и текстовый вердикт улетят прямо в чат!

---

## Architecture / Архитектура

```mermaid
flowchart LR
    A["Input Video (Telegram / Gallery)"] --> B["Pass 1: MediaCodec + OpenGL Pbuffer"]
    B --> C["ML Kit Pose Accurate (33 pts) + BarRefiner"]
    C --> D["Pure-Kotlin Biomechanics Engine\n(Smoothing • Classifier • RepSegmenter • IPF Rules)"]
    D --> E["Pass 2: MediaCodec + OpenGL Compositor\n(Video OES + Canvas HUD/Skeleton/BarPath)"]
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

## Installation / Установка

Download the latest **`LiftLens-arm64-v8a.apk`** (~40 MB, works on modern Android 8.0+ phones) from the **Releases** tab (or **Actions → Artifacts**) and install it on your Android device.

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
