# Contributing to LiftLens

Contributions, bug reports, and biomechanical threshold improvements are very welcome!

## Development Setup

1. Install **JDK 17+** (or JDK 20) and **Android SDK Platform 35** (`compileSdk = 35`, `minSdk = 26`).
2. Clone the repository and open it in Android Studio, or build from CLI:
   ```bash
   ./gradlew testDebugUnitTest assembleDebug
   ```

## Testing Biomechanics Changes

All pose smoothing, rep segmentation, angle calculations, and IPF rule evaluations live in pure Kotlin under `app/src/main/java/com/liftlens/app/domain/biomechanics/` and can be tested on the JVM without an Android device:

- [PowerliftingAnalyzerTest.kt](app/src/test/java/com/liftlens/app/domain/biomechanics/PowerliftingAnalyzerTest.kt) — synthetic multi-rep Squat, Bench Press, and Deadlift scenarios + aspect-ratio geometry checks.
- [RealVideoValidationTest.kt](app/src/test/java/com/liftlens/app/domain/biomechanics/RealVideoValidationTest.kt) — real anonymized BlazePose 2D traces from gym and meet footage across profile and front camera angles.

## Pull Request Guidelines

- Keep the app **100% offline** (no mandatory cloud backends or third-party LLM API keys).
- Run `./gradlew testDebugUnitTest` before opening a PR.
- Never commit personal videos (`.mp4`, `.mov`) into the repository.
