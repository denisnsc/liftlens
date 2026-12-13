package com.liftlens.app.domain.biomechanics

import com.liftlens.app.domain.model.AnalysisConfig
import com.liftlens.app.domain.model.AppLanguage
import com.liftlens.app.domain.model.LiftType
import com.liftlens.app.domain.model.Point2D
import com.liftlens.app.domain.model.PoseLandmarks
import com.liftlens.app.domain.model.RawFrameData
import com.liftlens.app.domain.model.Verdict
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import kotlin.math.PI
import kotlin.math.cos
import kotlin.math.sin
import kotlin.math.tan

class PowerliftingAnalyzerTest {

    @Test
    fun geometryRespectsPortraitAspectRatio() {
        val aspect = 720f / 1280f // 0.5625
        val knee = Point2D(0.60f, 0.70f)
        // Place hip 0.10 normalized Y units horizontally behind knee (in isotropic units)
        // dx_norm = 0.10 / aspect
        val dxNorm = 0.10f / aspect
        // -7 degrees below parallel => hip.y is BELOW knee.y (larger screen Y) by 0.10 * tan(7°)
        val dyBelow = 0.10f * tan(Math.toRadians(7.0)).toFloat()
        val hip = Point2D(knee.x - dxNorm, knee.y + dyBelow)

        val signedDeg = GeometryUtils.squatHipToParallelSignedDeg(hip, knee, aspect)
        assertEquals(-7.0f, signedDeg, 0.25f)
    }

    @Test
    fun multiRepSquatDetectsAllThreeRepsAndEvaluatesDepth() {
        val width = 720
        val height = 1280
        val aspect = width.toFloat() / height.toFloat()
        val fps = 20
        val dtUs = 1_000_000L / fps

        // Build 3 reps: Rep 1 deep (-7°), Rep 2 high (+9°), Rep 3 deep (-6°)
        val targetBottomDepths = listOf(-7.5f, +9.0f, -6.5f)
        val frames = mutableListOf<RawFrameData>()
        var frameIndex = 0

        fun addStandingFrames(count: Int) {
            repeat(count) {
                frames += RawFrameData(
                    timestampUs = frameIndex++ * dtUs,
                    pose = makeSquatPose(progress = 0f, bottomDepthDeg = -7f, aspect = aspect)
                )
            }
        }

        addStandingFrames(12)
        for (depthTarget in targetBottomDepths) {
            // Descent (24 frames = 1.2s)
            for (k in 1..24) {
                val p = sin((k / 24f) * (PI / 2)).toFloat()
                frames += RawFrameData(
                    timestampUs = frameIndex++ * dtUs,
                    pose = makeSquatPose(progress = p, bottomDepthDeg = depthTarget, aspect = aspect)
                )
            }
            // Brief bottom turnaround (4 frames = 0.2s)
            repeat(4) {
                frames += RawFrameData(
                    timestampUs = frameIndex++ * dtUs,
                    pose = makeSquatPose(progress = 1f, bottomDepthDeg = depthTarget, aspect = aspect)
                )
            }
            // Ascent (20 frames = 1.0s)
            for (k in 1..20) {
                val p = cos((k / 20f) * (PI / 2)).toFloat()
                frames += RawFrameData(
                    timestampUs = frameIndex++ * dtUs,
                    pose = makeSquatPose(progress = p, bottomDepthDeg = depthTarget, aspect = aspect)
                )
            }
            addStandingFrames(12)
        }

        val result = PowerliftingAnalyzer.analyze(
            rawFrames = frames,
            videoWidth = width,
            videoHeight = height,
            config = AnalysisConfig(selectedLift = LiftType.AUTO, strictIpfJudgeMode = true)
        )

        assertEquals(LiftType.SQUAT, result.detectedLift)
        assertEquals(3, result.reps.size)

        val rep1 = result.reps[0]
        val rep2 = result.reps[1]
        val rep3 = result.reps[2]

        assertTrue("Rep 1 should be below parallel, got ${rep1.squatDepthDeg}", (rep1.squatDepthDeg ?: 0f) < -3f)
        assertEquals(Verdict.GOOD_LIFT, rep1.verdict)

        assertTrue("Rep 2 should be above parallel, got ${rep2.squatDepthDeg}", (rep2.squatDepthDeg ?: 0f) > 4f)
        assertEquals(Verdict.NO_LIFT, rep2.verdict)

        assertTrue("Rep 3 should be below parallel, got ${rep3.squatDepthDeg}", (rep3.squatDepthDeg ?: 0f) < -3f)
        assertEquals(Verdict.GOOD_LIFT, rep3.verdict)

        assertEquals(Verdict.NO_LIFT, result.overallVerdict)
        // Default language is EN
        assertTrue(result.reportText.contains("Rep 1"))
        assertTrue(result.reportText.contains("Rep 2"))
        assertTrue(result.reportText.contains("Rep 3"))
        assertTrue(result.reportText.contains("High squat"))

        // Verify DE localization
        val resultDe = PowerliftingAnalyzer.analyze(
            rawFrames = frames,
            videoWidth = width,
            videoHeight = height,
            config = AnalysisConfig(selectedLift = LiftType.AUTO, language = AppLanguage.DE, strictIpfJudgeMode = true)
        )
        assertTrue(resultDe.reportText.contains("Kniebeuge"))
        assertTrue(resultDe.reportText.contains("Wdh. 1"))
        assertTrue(resultDe.reportText.contains("Zu hoch"))

        // Verify RU localization
        val resultRu = PowerliftingAnalyzer.analyze(
            rawFrames = frames,
            videoWidth = width,
            videoHeight = height,
            config = AnalysisConfig(selectedLift = LiftType.AUTO, language = AppLanguage.RU, strictIpfJudgeMode = true)
        )
        assertTrue(resultRu.reportText.contains("Повтор 1"))
        assertTrue(resultRu.reportText.contains("Недосед"))
    }

    @Test
    fun multiRepBenchPressDetectsPauseVsTouchAndGo() {
        val width = 1280
        val height = 720
        val fps = 20
        val dtUs = 1_000_000L / fps
        val frames = mutableListOf<RawFrameData>()
        var idx = 0

        fun addBenchFrames(progress: Float, count: Int) {
            repeat(count) {
                frames += RawFrameData(
                    timestampUs = idx++ * dtUs,
                    pose = makeBenchPose(progress)
                )
            }
        }

        addBenchFrames(0f, 10)
        // Rep 1: controlled descent + 0.75s pause (15 frames) + press
        for (k in 1..18) addBenchFrames(k / 18f, 1)
        addBenchFrames(1f, 15)
        for (k in 1..16) addBenchFrames(1f - k / 16f, 1)
        addBenchFrames(0f, 14)

        // Rep 2: touch-and-go (0 extra pause frames)
        for (k in 1..16) addBenchFrames(k / 16f, 1)
        for (k in 1..16) addBenchFrames(1f - k / 16f, 1)
        addBenchFrames(0f, 12)

        val result = PowerliftingAnalyzer.analyze(
            rawFrames = frames,
            videoWidth = width,
            videoHeight = height,
            config = AnalysisConfig(selectedLift = LiftType.AUTO, strictIpfJudgeMode = true)
        )

        assertEquals(LiftType.BENCH, result.detectedLift)
        assertEquals(2, result.reps.size)
        assertTrue("Rep 1 should have solid pause, got ${result.reps[0].benchPauseSec}", (result.reps[0].benchPauseSec ?: 0f) >= 0.55f)
        assertEquals(Verdict.GOOD_LIFT, result.reps[0].verdict)
        assertTrue("Rep 2 pause should be shorter than Rep 1", (result.reps[1].benchPauseSec ?: 1f) < (result.reps[0].benchPauseSec ?: 0f))
    }

    @Test
    fun multiRepDeadliftSegmentsTwoPullsAndChecksLockout() {
        val width = 720
        val height = 1280
        val fps = 20
        val dtUs = 1_000_000L / fps
        val frames = mutableListOf<RawFrameData>()
        var idx = 0

        fun addDl(progress: Float, count: Int) {
            repeat(count) {
                frames += RawFrameData(
                    timestampUs = idx++ * dtUs,
                    pose = makeDeadliftPose(progress)
                )
            }
        }

        // Start on floor (progress = 0), pull to lockout (progress = 1), return to floor
        addDl(0f, 10)
        repeat(2) {
            for (k in 1..20) addDl(k / 20f, 1)
            addDl(1f, 8)
            for (k in 1..18) addDl(1f - k / 18f, 1)
            addDl(0f, 12)
        }

        val result = PowerliftingAnalyzer.analyze(
            rawFrames = frames,
            videoWidth = width,
            videoHeight = height,
            config = AnalysisConfig(selectedLift = LiftType.AUTO, strictIpfJudgeMode = true)
        )

        assertEquals(LiftType.DEADLIFT, result.detectedLift)
        assertEquals(2, result.reps.size)
        assertEquals(Verdict.GOOD_LIFT, result.reps[0].verdict)
        assertEquals(Verdict.GOOD_LIFT, result.reps[1].verdict)
        assertTrue((result.reps[0].lockoutHipAngleDeg ?: 0f) >= 168f)
    }

    private fun makeSquatPose(progress: Float, bottomDepthDeg: Float, aspect: Float): PoseLandmarks {
        val ankle = Point2D(0.50f, 0.85f)
        val heel = Point2D(0.47f, 0.86f)
        val toe = Point2D(0.56f, 0.86f)
        val knee = Point2D(0.51f + 0.08f * progress, 0.67f + 0.02f * progress)

        // At standing (progress=0): hip is high above knee at y=0.47
        // At bottom (progress=1): hip is positioned behind knee at exact bottomDepthDeg
        val dxHipBehindKneeNorm = 0.13f / aspect
        val bottomHipX = knee.x - dxHipBehindKneeNorm
        val bottomHipY = knee.y - 0.13f * tan(Math.toRadians(bottomDepthDeg.toDouble())).toFloat()

        val hipX = 0.50f + (bottomHipX - 0.50f) * progress
        val hipY = 0.47f + (bottomHipY - 0.47f) * progress
        val hip = Point2D(hipX, hipY)

        // Torso leans forward slightly (~28°) at bottom while keeping bar over midfoot (~x=0.50)
        val shoulderX = 0.50f + 0.01f * progress
        val shoulderY = hipY - (0.24f - 0.035f * progress)
        val shoulder = Point2D(shoulderX, shoulderY)
        val wrist = Point2D(shoulderX - 0.02f, shoulderY + 0.01f)
        val elbow = Point2D(shoulderX - 0.04f, shoulderY + 0.09f)
        val nose = Point2D(shoulderX + 0.06f, shoulderY - 0.05f)

        return PoseLandmarks(
            nose = nose,
            rightShoulder = shoulder,
            rightElbow = elbow,
            rightWrist = wrist,
            rightHip = hip,
            rightKnee = knee,
            rightAnkle = ankle,
            rightHeel = heel,
            rightFootIndex = toe
        )
    }

    private fun makeBenchPose(progress: Float): PoseLandmarks {
        // Lifter lying horizontally on bench, head on left, hips on right
        val shoulder = Point2D(0.35f, 0.62f)
        val hip = Point2D(0.65f, 0.63f)
        val knee = Point2D(0.80f, 0.66f)
        val ankle = Point2D(0.82f, 0.85f)
        val nose = Point2D(0.27f, 0.58f)

        // progress=0 => lockout (arms straight up above shoulder); progress=1 => bar on chest
        val wristX = 0.36f + 0.05f * progress
        val wristY = 0.34f + 0.22f * progress
        val elbowX = 0.36f + 0.05f * progress
        val elbowY = 0.48f + 0.22f * progress

        return PoseLandmarks(
            nose = nose,
            rightShoulder = shoulder,
            rightElbow = Point2D(elbowX, elbowY),
            rightWrist = Point2D(wristX, wristY),
            rightHip = hip,
            rightKnee = knee,
            rightAnkle = ankle
        )
    }

    private fun makeDeadliftPose(progress: Float): PoseLandmarks {
        // progress=0 => bent over gripping bar near shins; progress=1 => standing upright lockout
        val ankle = Point2D(0.50f, 0.86f)
        val heel = Point2D(0.47f, 0.87f)
        val toe = Point2D(0.56f, 0.87f)

        val knee = Point2D(0.55f - 0.05f * progress, 0.70f - 0.02f * progress)
        val hip = Point2D(0.38f + 0.12f * progress, 0.59f - 0.11f * progress)
        val shoulder = Point2D(0.52f - 0.02f * progress, 0.44f - 0.20f * progress)
        val elbow = Point2D(0.51f - 0.01f * progress, 0.58f - 0.20f * progress)
        val wrist = Point2D(0.51f - 0.01f * progress, 0.73f - 0.22f * progress)
        val nose = Point2D(shoulder.x + 0.05f, shoulder.y - 0.04f)

        return PoseLandmarks(
            nose = nose,
            rightShoulder = shoulder,
            rightElbow = elbow,
            rightWrist = wrist,
            rightHip = hip,
            rightKnee = knee,
            rightAnkle = ankle,
            rightHeel = heel,
            rightFootIndex = toe
        )
    }
}
