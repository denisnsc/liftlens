package com.liftlens.app.domain.biomechanics

import com.liftlens.app.domain.model.AnalysisConfig
import com.liftlens.app.domain.model.AppLanguage
import com.liftlens.app.domain.model.LiftType
import com.liftlens.app.domain.model.Point2D
import com.liftlens.app.domain.model.PoseLandmarks
import com.liftlens.app.domain.model.RawFrameData
import com.liftlens.app.domain.model.Verdict
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.cos
import kotlin.math.sin
import kotlin.math.tan

/**
 * Deterministic JVM regression tests covering all four handoff review findings:
 * 1) Unknown squat depth -> INSUFFICIENT_DATA (never GOOD_LIFT), propagated to set & EN/DE/RU reports
 * 2) In-rep knee isolation & timestamp-bounded gaps at 30fps and 60fps
 * 3) Velocity dropout stability (no spikes after reacquisition, no fabricated zeros, irregular timestamps)
 * 4) Outlier-resistant squat depth via temporal support + moving median (strict & relaxed modes)
 */
class HandoffRegressionTest {

    private val width = 720
    private val height = 1280
    private val aspect = width.toFloat() / height.toFloat()

    // --- Issue 1: Prevent a passing squat verdict when depth is unknown ---

    @Test
    fun issue1_missingDepthProducesInsufficientDataAndPropagatesToSetAndLocales() {
        val frames = buildSquatSequence(
            reps = listOf(
                SquatRepSpec(bottomDepthDeg = -7f, dropKnees = true)
            ),
            fps = 30
        )

        for (lang in AppLanguage.entries) {
            val res = PowerliftingAnalyzer.analyze(
                rawFrames = frames,
                videoWidth = width,
                videoHeight = height,
                config = AnalysisConfig(selectedLift = LiftType.SQUAT, language = lang, strictIpfJudgeMode = true)
            )
            assertEquals("Rep should remain detectable without knees", 1, res.reps.size)
            val rep = res.reps[0]
            assertNull("Depth must be null when knees are absent", rep.squatDepthDeg)
            assertEquals("Unknown depth must yield INSUFFICIENT_DATA", Verdict.INSUFFICIENT_DATA, rep.verdict)
            assertEquals("Set verdict must not appear successful", Verdict.INSUFFICIENT_DATA, res.overallVerdict)
            assertTrue("Issue must explain missing depth in $lang", rep.issues.isNotEmpty())
            assertTrue("Report must include insufficient-data indicator in $lang", res.reportText.contains("❓"))
        }

        // Mixed set: 1 good rep + 1 unassessable rep must NOT appear entirely successful
        val mixedFrames = buildSquatSequence(
            reps = listOf(
                SquatRepSpec(bottomDepthDeg = -7.5f, dropKnees = false),
                SquatRepSpec(bottomDepthDeg = -7.5f, dropKnees = true)
            ),
            fps = 30
        )
        val mixedRes = PowerliftingAnalyzer.analyze(
            rawFrames = mixedFrames,
            videoWidth = width,
            videoHeight = height,
            config = AnalysisConfig(selectedLift = LiftType.SQUAT, strictIpfJudgeMode = true)
        )
        assertEquals(2, mixedRes.reps.size)
        assertEquals(Verdict.GOOD_LIFT, mixedRes.reps[0].verdict)
        assertEquals(Verdict.INSUFFICIENT_DATA, mixedRes.reps[1].verdict)
        assertNotEquals(Verdict.GOOD_LIFT, mixedRes.overallVerdict)
        assertEquals(Verdict.INSUFFICIENT_DATA, mixedRes.overallVerdict)

        // Control: clearly deep passes, clearly high fails
        val controlFrames = buildSquatSequence(
            reps = listOf(
                SquatRepSpec(bottomDepthDeg = -7.5f),
                SquatRepSpec(bottomDepthDeg = +9.5f)
            ),
            fps = 30
        )
        val controlRes = PowerliftingAnalyzer.analyze(
            rawFrames = controlFrames,
            videoWidth = width,
            videoHeight = height,
            config = AnalysisConfig(selectedLift = LiftType.SQUAT, strictIpfJudgeMode = true)
        )
        assertEquals(Verdict.GOOD_LIFT, controlRes.reps[0].verdict)
        assertEquals(Verdict.NO_LIFT, controlRes.reps[1].verdict)
    }

    // --- Issue 2: Keep knee estimates strictly within the current rep & short timestamp window ---

    @Test
    fun issue2_kneeEstimatesNeverBleedAcrossRepsAndRespectTimestampWindowAt30And60Fps() {
        // Adjacent reps: rep 1 has knees, rep 2 has NO knees -> changing rep 1's knee height must have zero effect on rep 2
        val seqA = buildSquatSequence(
            reps = listOf(
                SquatRepSpec(bottomDepthDeg = -8f, kneeBaseY = 0.65f, dropKnees = false),
                SquatRepSpec(bottomDepthDeg = -8f, kneeBaseY = 0.72f, dropKnees = true)
            ),
            fps = 30
        )
        val seqB = buildSquatSequence(
            reps = listOf(
                SquatRepSpec(bottomDepthDeg = -8f, kneeBaseY = 0.58f, dropKnees = false),
                SquatRepSpec(bottomDepthDeg = -8f, kneeBaseY = 0.72f, dropKnees = true)
            ),
            fps = 30
        )
        val resA = PowerliftingAnalyzer.analyze(seqA, width, height, AnalysisConfig(selectedLift = LiftType.SQUAT))
        val resB = PowerliftingAnalyzer.analyze(seqB, width, height, AnalysisConfig(selectedLift = LiftType.SQUAT))

        assertEquals(2, resA.reps.size)
        assertEquals(2, resB.reps.size)
        assertNull("Rep 2 depth must stay null (no bleed from Rep 1)", resA.reps[1].squatDepthDeg)
        assertNull("Rep 2 depth must stay null when Rep 1 knees change", resB.reps[1].squatDepthDeg)
        assertEquals(Verdict.INSUFFICIENT_DATA, resA.reps[1].verdict)
        assertEquals(Verdict.INSUFFICIENT_DATA, resB.reps[1].verdict)

        // Short vs long knee gap at both 30fps and 60fps
        for (fps in listOf(30, 60)) {
            // Short 100ms gap inside bottom window (<= 250ms, still surrounded by observed samples) -> passes
            val shortGapFrames = buildSquatSequence(
                reps = listOf(SquatRepSpec(bottomDepthDeg = -7f, kneeDropoutMsAtBottom = 100L)),
                fps = fps
            )
            val shortRes = PowerliftingAnalyzer.analyze(shortGapFrames, width, height, AnalysisConfig(selectedLift = LiftType.SQUAT))
            assertEquals(1, shortRes.reps.size)
            assertNotNull("Short 100ms knee gap at ${fps}fps should still measure depth", shortRes.reps[0].squatDepthDeg)
            assertEquals(Verdict.GOOD_LIFT, shortRes.reps[0].verdict)

            // Long 700ms gap wiping out the entire bottom window -> INSUFFICIENT_DATA
            val longGapFrames = buildSquatSequence(
                reps = listOf(SquatRepSpec(bottomDepthDeg = -7f, kneeDropoutMsAtBottom = 700L)),
                fps = fps
            )
            val longRes = PowerliftingAnalyzer.analyze(longGapFrames, width, height, AnalysisConfig(selectedLift = LiftType.SQUAT))
            assertEquals(1, longRes.reps.size)
            assertNull("Long 700ms knee gap at ${fps}fps must not invent depth", longRes.reps[0].squatDepthDeg)
            assertEquals(Verdict.INSUFFICIENT_DATA, longRes.reps[0].verdict)
        }
    }

    // --- Issue 3: Prevent velocity spikes & fabricated zeros after tracking loss ---

    @Test
    fun issue3_velocityHandlesShortAndLongDropoutsAndIrregularTimestampsWithoutSpikes() {
        val cmPerNormY = 250f // 1.0 normY = 2.5m => dy/dt = -0.20 normY/s => +0.50 m/s exact constant upward speed
        val fps = 30
        val n = 60 // 2.0 seconds
        val timestamps = LongArray(n) { i ->
            // Slightly irregular jitter (+/- 3ms)
            val jitter = if (i % 2 == 0) 2_000L else -2_000L
            (i * 1_000_000L / fps) + (if (i > 0) jitter else 0L)
        }
        val basePoints = List(n) { i ->
            val tSec = timestamps[i] / 1_000_000f
            Point2D(0.5f, 0.80f - 0.20f * tSec, 1f)
        }

        fun evalVelocity(points: List<Point2D?>): SignalSmoothing.ValidatedSeries {
            val smoothed = SignalSmoothing.smoothPointsByTime(points, timestamps, radius = 2, maxGapUs = PowerliftingAnalyzer.MAX_BAR_GAP_US)
            val y = FloatArray(n) { i -> smoothed[i]?.y ?: Float.NaN }
            val valid = BooleanArray(n) { i -> smoothed[i] != null }
            val sy = SignalSmoothing.smoothFloatSeriesWithValidity(y, valid, timestamps, radius = 2, maxNeighborSpanUs = PowerliftingAnalyzer.MAX_BAR_GAP_US)
            return SignalSmoothing.computeUpwardVelocityWithValidity(sy.values, sy.valid, timestamps, cmPerNormY, maxWindowUs = PowerliftingAnalyzer.MAX_VEL_WINDOW_US)
        }

        val cleanVel = evalVelocity(basePoints)
        val cleanValidVals = cleanVel.values.indices.filter { cleanVel.valid[it] }.map { cleanVel.values[it] }
        val cleanMean = cleanValidVals.average().toFloat()
        assertEquals(0.50f, cleanMean, 0.03f)

        // Short gap (3 frames = ~100ms <= 200ms) -> speed preserved accurately without spike
        val shortDrop = basePoints.toMutableList<Point2D?>()
        for (i in 25..27) shortDrop[i] = null
        val shortVel = evalVelocity(shortDrop)
        val shortVals = shortVel.values.indices.filter { shortVel.valid[it] }.map { shortVel.values[it] }
        assertTrue("Short gap peak should stay near 0.50 m/s, got ${shortVals.maxOrNull()}", (shortVals.maxOrNull() ?: 99f) < 0.62f)
        assertEquals(0.50f, shortVals.average().toFloat(), 0.05f)

        // Long gap (15 frames = 500ms > 200ms) + leading & trailing dropouts
        val longDrop = basePoints.toMutableList<Point2D?>()
        for (i in 0..3) longDrop[i] = null // leading dropout
        for (i in 22..36) longDrop[i] = null // 500ms mid dropout
        for (i in 56..59) longDrop[i] = null // trailing dropout
        val longVel = evalVelocity(longDrop)

        // Leading, trailing, and mid-dropout frames must remain INVALID (no fabricated 0 m/s!)
        for (i in 0..3) assertFalse("Leading dropout frame $i must be invalid", longVel.valid[i])
        for (i in 23..35) assertFalse("Mid long-dropout frame $i must be invalid", longVel.valid[i])
        for (i in 56..59) assertFalse("Trailing dropout frame $i must be invalid", longVel.valid[i])

        // Reacquisition must produce NO artificial velocity spike!
        val longValidVals = longVel.values.indices.filter { longVel.valid[it] }.map { longVel.values[it] }
        val longPeak = longValidVals.maxOrNull() ?: 0f
        assertTrue(
            "Reacquisition after 500ms dropout must not create a velocity spike (expected <= 0.62, got $longPeak)",
            longPeak <= 0.62f
        )
        assertTrue("Mean valid speed should stay near 0.50 m/s", abs(longValidVals.average().toFloat() - 0.50f) < 0.06f)
    }

    // --- Issue 4: Make squat depth robust to isolated single-frame outliers ---

    @Test
    fun issue4_singleDeepOutlierCannotPassHighSquatWhileSupportedBriefBottomStillPasses() {
        for (strictMode in listOf(true, false)) {
            // Clearly high squat (+9° above parallel) with ONE implausible -25° glitch frame at turnaround
            val outlierFrames = buildSquatSequence(
                reps = listOf(SquatRepSpec(bottomDepthDeg = +9.0f, singleOutlierDepthDeg = -25.0f)),
                fps = 30
            )
            val outlierRes = PowerliftingAnalyzer.analyze(
                rawFrames = outlierFrames,
                videoWidth = width,
                videoHeight = height,
                config = AnalysisConfig(selectedLift = LiftType.SQUAT, strictIpfJudgeMode = strictMode)
            )
            assertEquals(1, outlierRes.reps.size)
            assertEquals(
                "Single deep outlier must NOT turn a high squat into GOOD_LIFT (strict=$strictMode)",
                Verdict.NO_LIFT,
                outlierRes.reps[0].verdict
            )
            assertTrue(
                "Reported depth should reflect high squat (> +4°), got ${outlierRes.reps[0].squatDepthDeg}",
                (outlierRes.reps[0].squatDepthDeg ?: -99f) > 4f
            )

            // Genuinely brief deep bottom (~130ms supported by neighboring frames) -> still passes!
            val briefDeepFrames = buildSquatSequence(
                reps = listOf(SquatRepSpec(bottomDepthDeg = -5.5f, bottomHoldFrames = 3)),
                fps = 30
            )
            val briefRes = PowerliftingAnalyzer.analyze(
                rawFrames = briefDeepFrames,
                videoWidth = width,
                videoHeight = height,
                config = AnalysisConfig(selectedLift = LiftType.SQUAT, strictIpfJudgeMode = strictMode)
            )
            assertEquals(1, briefRes.reps.size)
            assertEquals(
                "Supported brief deep bottom must still pass (strict=$strictMode)",
                Verdict.GOOD_LIFT,
                briefRes.reps[0].verdict
            )
        }
    }

    // --- Round 2 P1: Knee outlier with missing neighbors must NEVER pass via interpolation amplification ---

    @Test
    fun round2_kneeOutlierWithMissingNeighborsMustNotPass() {
        for (fps in listOf(15, 20, 30, 60)) {
            val base = buildSquatSequence(listOf(SquatRepSpec(9f)), fps)
            val center = (fps * 0.6f).toInt() + fps + 2
            for (missingRadius in listOf(1, 2)) {
                val frames = base.mapIndexed { i, f ->
                    val p = requireNotNull(f.pose)
                    when {
                        i == center -> {
                            val k = requireNotNull(p.rightKnee)
                            f.copy(pose = p.copy(rightKnee = k.copy(y = k.y - 0.06f)))
                        }
                        i in (center - missingRadius)..(center + missingRadius) -> {
                            f.copy(pose = p.copy(rightKnee = null))
                        }
                        else -> f
                    }
                }
                for (strict in listOf(true, false)) {
                    val result = PowerliftingAnalyzer.analyze(
                        frames, width, height,
                        AnalysisConfig(selectedLift = LiftType.SQUAT, strictIpfJudgeMode = strict)
                    )
                    val rep = result.reps.single()
                    assertNotEquals(
                        "fps=$fps missingRadius=$missingRadius strict=$strict depth=${rep.squatDepthDeg}",
                        Verdict.GOOD_LIFT,
                        rep.verdict
                    )
                    assertNotEquals(Verdict.GOOD_LIFT, result.overallVerdict)
                }
            }
        }
    }

    // --- Round 2 P1: Whole-phase time-weighted mean concentric velocity includes stalls & requires >=50% coverage ---

    @Test
    fun round2_meanConcentricVelocityReflectsStallsSampleRateAndCoverage() {
        // 1. Compare clean ascent vs stalled ascent (same ROM, stall doubles concentric time -> mean velocity drops clearly)
        val smooth30 = buildLinearAscentSquat(fps = 30, stallFrames = 0)
        val smooth60 = buildLinearAscentSquat(fps = 60, stallFrames = 0)
        val stalled30 = buildLinearAscentSquat(fps = 30, stallFrames = 24) // 0.8s mid-ascent stall

        val resSmooth30 = PowerliftingAnalyzer.analyze(smooth30, width, height, AnalysisConfig(selectedLift = LiftType.SQUAT))
        val resSmooth60 = PowerliftingAnalyzer.analyze(smooth60, width, height, AnalysisConfig(selectedLift = LiftType.SQUAT))
        val resStalled30 = PowerliftingAnalyzer.analyze(stalled30, width, height, AnalysisConfig(selectedLift = LiftType.SQUAT))

        val mean30 = requireNotNull(resSmooth30.reps.single().meanConcentricVelocityMps)
        val mean60 = requireNotNull(resSmooth60.reps.single().meanConcentricVelocityMps)
        val meanStalled = requireNotNull(resStalled30.reps.single().meanConcentricVelocityMps)

        // Equivalent motion at 30fps vs 60fps should agree closely
        assertEquals("30fps vs 60fps mean concentric speed should match", mean30, mean60, 0.06f)
        // Stalled ascent must report a meaningfully lower whole-phase mean speed than smooth ascent
        assertTrue(
            "Stalled ascent mean ($meanStalled) should be notably lower than smooth ($mean30)",
            meanStalled < mean30 * 0.72f
        )

        // 2. Concentric with > 55% missing bar tracking -> velocity must be reported as unavailable (null)
        val repSeg = resSmooth30.reps.single()
        val concStart = repSeg.turnaroundFrameIdx
        val concEnd = repSeg.endFrameIdx
        val dropStart = concStart + ((concEnd - concStart) * 0.15f).toInt()
        val dropEnd = concStart + ((concEnd - concStart) * 0.82f).toInt()
        val brokenFrames = smooth30.mapIndexed { i, f ->
            if (i in dropStart..dropEnd) f.copy(pose = null) else f
        }
        val resBroken = PowerliftingAnalyzer.analyze(brokenFrames, width, height, AnalysisConfig(selectedLift = LiftType.SQUAT))
        if (resBroken.reps.isNotEmpty()) {
            assertNull("Mean velocity must be null when >55% of concentric is missing", resBroken.reps[0].meanConcentricVelocityMps)
            assertNull("Peak velocity must be null when >55% of concentric is missing", resBroken.reps[0].peakConcentricVelocityMps)
        }
    }

    // --- Round 2 P2: Video verdict badge never conflicts with final rep verdict ---

    @Test
    fun round2_videoBadgeNeverContradictsRepVerdict() {
        for (strict in listOf(true, false)) {
            val frames = buildSquatSequence(
                reps = listOf(SquatRepSpec(bottomDepthDeg = +9.0f, singleOutlierDepthDeg = -25.0f)),
                fps = 30
            )
            val res = PowerliftingAnalyzer.analyze(
                frames, width, height,
                AnalysisConfig(selectedLift = LiftType.SQUAT, strictIpfJudgeMode = strict)
            )
            val rep = res.reps.single()
            assertEquals(Verdict.NO_LIFT, rep.verdict)
            for (i in rep.startFrameIdx..rep.endFrameIdx) {
                val badge = res.frames[i].instantVerdict
                assertNotEquals(
                    "Frame $i badge must not show GOOD_LIFT on a NO_LIFT rep (strict=$strict)",
                    Verdict.GOOD_LIFT,
                    badge
                )
            }
        }
    }

    // --- Bench regression: wrist-below-shoulder glitch + sitting up off bench must NOT create fake reps ---

    @Test
    fun benchWristGlitchAndSitUpDoNotCreateFakeReps() {
        val fps = 20
        val dtUs = 1_000_000L / fps
        val frames = mutableListOf<RawFrameData>()
        var idx = 0

        fun addBench(progress: Float, wristGlitch: Boolean = false, sitUpProgress: Float = 0f) {
            val shY = 0.64f - 0.22f * sitUpProgress
            val hipY = 0.58f
            val baseWristY = 0.49f + 0.09f * progress + 0.10f * sitUpProgress
            val lwY = if (wristGlitch) 0.72f else baseWristY
            val rwY = if (wristGlitch) 0.69f else baseWristY
            frames += RawFrameData(
                timestampUs = idx++ * dtUs,
                pose = PoseLandmarks(
                    leftShoulder = Point2D(0.58f, shY),
                    rightShoulder = Point2D(0.42f, shY),
                    leftElbow = Point2D(0.62f, shY - 0.05f),
                    rightElbow = Point2D(0.38f, shY - 0.05f),
                    leftWrist = Point2D(0.60f, lwY),
                    rightWrist = Point2D(0.40f, rwY),
                    leftHip = Point2D(0.55f, hipY),
                    rightHip = Point2D(0.45f, hipY),
                    leftKnee = Point2D(0.60f, 0.74f),
                    rightKnee = Point2D(0.40f, 0.74f)
                )
            )
        }

        // Hold at lockout + brief 3-frame wrist glitch below shoulder/bench level
        repeat(10) { addBench(0f) }
        repeat(3) { addBench(0f, wristGlitch = true) }
        repeat(15) { addBench(0f) }

        // 1 real bench rep: descent (1.0s) + chest pause (0.65s) + press (1.2s)
        for (k in 1..20) addBench(k / 20f)
        repeat(13) { addBench(1f) }
        for (k in 1..24) addBench(1f - k / 24f)
        repeat(16) { addBench(0f) }

        // Sit up off the bench (shoulders rise 0.64 -> 0.42 while hands drop)
        for (k in 1..20) addBench(0f, sitUpProgress = k / 20f)
        repeat(10) { addBench(0f, sitUpProgress = 1f) }

        val res = PowerliftingAnalyzer.analyze(
            frames, 720, 1280,
            AnalysisConfig(selectedLift = LiftType.BENCH, strictIpfJudgeMode = true)
        )
        assertEquals("Should detect exactly 1 real bench rep (no glitch or sit-up reps)", 1, res.reps.size)
        assertTrue("Real rep should have chest pause >= 0.45s, got ${res.reps[0].benchPauseSec}", (res.reps[0].benchPauseSec ?: 0f) >= 0.45f)
    }

    /**
     * Regression for front-view bench press where one wrist intermittently drops out while
     * shoulders collapse horizontally: bar X must stay anchored on the stable bench center
     * instead of snapping sideways onto the remaining wrist and inflating horizontal drift.
     */
    @Test
    fun benchSingleWristDropoutDoesNotTeleportBarHorizontally() {
        val dtUs = 50_000L // 20 fps
        val frames = mutableListOf<RawFrameData>()
        var idx = 0

        fun addBench(depthFrac: Float, dropLeftWrist: Boolean = false) {
            val barY = 0.46f + 0.11f * depthFrac
            val elY = 0.56f + 0.06f * depthFrac
            frames += RawFrameData(
                timestampUs = idx++ * dtUs,
                pose = PoseLandmarks(
                    // Simulate collapsed shoulders during single-wrist dropout
                    leftShoulder = Point2D(if (dropLeftWrist) 0.39f else 0.62f, 0.65f, 0.95f),
                    rightShoulder = Point2D(0.41f, 0.65f, 0.95f),
                    leftElbow = if (dropLeftWrist) null else Point2D(0.71f, elY, 0.9f),
                    rightElbow = Point2D(0.40f, elY, 0.9f),
                    leftWrist = if (dropLeftWrist) null else Point2D(0.73f, barY, 0.95f),
                    rightWrist = Point2D(0.39f, barY, 0.95f),
                    leftHip = Point2D(0.60f, 0.72f, 0.9f),
                    rightHip = Point2D(0.44f, 0.72f, 0.9f),
                    leftKnee = Point2D(0.64f, 0.80f, 0.9f),
                    rightKnee = Point2D(0.38f, 0.80f, 0.9f)
                )
            )
        }

        repeat(15) { addBench(0f, dropLeftWrist = false) }
        for (k in 1..20) addBench(k / 20f, dropLeftWrist = k in 8..16)
        repeat(12) { addBench(1f, dropLeftWrist = true) }
        for (k in 1..22) addBench(1f - k / 22f, dropLeftWrist = k in 1..10)
        repeat(15) { addBench(0f, dropLeftWrist = false) }

        val res = PowerliftingAnalyzer.analyze(
            frames, 720, 1280,
            AnalysisConfig(selectedLift = LiftType.BENCH, strictIpfJudgeMode = true)
        )
        assertEquals("Should detect exactly 1 bench rep", 1, res.reps.size)
        val driftCm = res.reps[0].totalHorizontalDriftCm
        assertTrue("Single-wrist dropout must not cause horizontal bar teleport; got drift=${driftCm} cm", driftCm < 6.0f)
    }

    private fun buildLinearAscentSquat(fps: Int, stallFrames: Int): List<RawFrameData> {
        val dtUs = 1_000_000L / fps
        val frames = mutableListOf<RawFrameData>()
        var idx = 0
        val stand = (fps * 0.5f).toInt()
        val desc = (fps * 0.9f).toInt()
        val hold = (fps * 0.15f).toInt().coerceAtLeast(3)
        val halfAsc = (fps * 0.5f).toInt()

        repeat(stand) { frames += RawFrameData(idx++ * dtUs, makePose(0f, -7f, 0.67f, false)) }
        for (k in 1..desc) frames += RawFrameData(idx++ * dtUs, makePose(k.toFloat() / desc, -7f, 0.67f, false))
        repeat(hold) { frames += RawFrameData(idx++ * dtUs, makePose(1f, -7f, 0.67f, false)) }
        for (k in 1..halfAsc) frames += RawFrameData(idx++ * dtUs, makePose(1f - 0.5f * k / halfAsc, -7f, 0.67f, false))
        repeat(stallFrames) { frames += RawFrameData(idx++ * dtUs, makePose(0.5f, -7f, 0.67f, false)) }
        for (k in 1..halfAsc) frames += RawFrameData(idx++ * dtUs, makePose(0.5f - 0.5f * k / halfAsc, -7f, 0.67f, false))
        repeat(stand) { frames += RawFrameData(idx++ * dtUs, makePose(0f, -7f, 0.67f, false)) }
        return frames
    }

    // --- Synthetic helper ---

    private data class SquatRepSpec(
        val bottomDepthDeg: Float,
        val kneeBaseY: Float = 0.67f,
        val bottomHoldFrames: Int = 5,
        val dropKnees: Boolean = false,
        val kneeDropoutMsAtBottom: Long = 0L,
        val singleOutlierDepthDeg: Float? = null
    )

    private fun buildSquatSequence(reps: List<SquatRepSpec>, fps: Int): List<RawFrameData> {
        val dtUs = 1_000_000L / fps
        val frames = mutableListOf<RawFrameData>()
        var idx = 0

        fun addStanding(count: Int, kneeBaseY: Float, dropKnees: Boolean) {
            repeat(count) {
                frames += RawFrameData(
                    timestampUs = idx++ * dtUs,
                    pose = makePose(0f, -7f, kneeBaseY, dropKnees)
                )
            }
        }

        val standFrames = (fps * 0.6f).toInt()
        val descentFrames = (fps * 1.0f).toInt()
        val ascentFrames = (fps * 0.9f).toInt()

        addStanding(standFrames, reps.first().kneeBaseY, reps.first().dropKnees)
        for (spec in reps) {
            val repFrames = mutableListOf<Pair<Float, Float>>() // (progress, depthTarget)
            for (k in 1..descentFrames) {
                val p = sin((k.toFloat() / descentFrames) * (PI / 2)).toFloat()
                repFrames += p to spec.bottomDepthDeg
            }
            val turnLocalIdx = repFrames.size + spec.bottomHoldFrames / 2
            repeat(spec.bottomHoldFrames) {
                repFrames += 1f to spec.bottomDepthDeg
            }
            for (k in 1..ascentFrames) {
                val p = cos((k.toFloat() / ascentFrames) * (PI / 2)).toFloat()
                repFrames += p to spec.bottomDepthDeg
            }

            val halfDropoutFrames = ((spec.kneeDropoutMsAtBottom / 1000f) * fps * 0.5f).toInt()
            for ((localIdx, pair) in repFrames.withIndex()) {
                val (p, depthTarget) = pair
                val isSingleOutlier = spec.singleOutlierDepthDeg != null && localIdx == turnLocalIdx
                val inBottomKneeDropout = spec.kneeDropoutMsAtBottom > 0L && abs(localIdx - turnLocalIdx) <= halfDropoutFrames
                val effectiveDepth = if (isSingleOutlier) spec.singleOutlierDepthDeg!! else depthTarget
                frames += RawFrameData(
                    timestampUs = idx++ * dtUs,
                    pose = makePose(p, effectiveDepth, spec.kneeBaseY, spec.dropKnees || inBottomKneeDropout)
                )
            }
            addStanding(standFrames, spec.kneeBaseY, spec.dropKnees)
        }
        return frames
    }

    private fun makePose(progress: Float, bottomDepthDeg: Float, kneeBaseY: Float, dropKnees: Boolean): PoseLandmarks {
        val ankle = Point2D(0.50f, 0.86f)
        val heel = Point2D(0.47f, 0.87f)
        val toe = Point2D(0.56f, 0.87f)
        val knee = Point2D(0.51f + 0.08f * progress, kneeBaseY + 0.02f * progress)

        val dxHipBehindKneeNorm = 0.13f / aspect
        val bottomHipX = knee.x - dxHipBehindKneeNorm
        val bottomHipY = knee.y - 0.13f * tan(Math.toRadians(bottomDepthDeg.toDouble())).toFloat()

        val hipX = 0.50f + (bottomHipX - 0.50f) * progress
        val hipY = 0.47f + (bottomHipY - 0.47f) * progress
        val hip = Point2D(hipX, hipY)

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
            rightKnee = if (dropKnees) null else knee,
            rightAnkle = ankle,
            rightHeel = heel,
            rightFootIndex = toe
        )
    }
}
