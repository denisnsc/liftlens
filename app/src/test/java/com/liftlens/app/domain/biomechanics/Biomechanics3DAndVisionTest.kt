package com.liftlens.app.domain.biomechanics

import com.liftlens.app.domain.model.AnalysisConfig
import com.liftlens.app.domain.model.AppLanguage
import com.liftlens.app.domain.model.LiftType
import com.liftlens.app.domain.model.Point2D
import com.liftlens.app.domain.model.Point3D
import com.liftlens.app.domain.model.PoseLandmarks
import com.liftlens.app.domain.model.PoseLandmarks3D
import com.liftlens.app.domain.model.RawFrameData
import com.liftlens.app.domain.model.Verdict
import com.liftlens.app.vision.NlfPinholeMath
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import kotlin.math.PI
import kotlin.math.cos
import kotlin.math.sin
import kotlin.math.tan

class Biomechanics3DAndVisionTest {

    @Test
    fun nlfPinholeCropTransformMatchesPyTorchGoldenReference() {
        // Golden reference from PyTorch nlf_l_multi_0.3.2.patch6.torchscript on 1080x1920 squat_side f=267
        val tx = NlfPinholeMath.computeCropTransform(
            imageWidth = 1080,
            imageHeight = 1920,
            boxX = 300f,
            boxY = 560f,
            boxW = 380f,
            boxH = 560f,
            fovDegrees = 55.0
        )

        assertEquals(1844.1428, tx.kFull[0, 0], 0.01)
        assertEquals(0.688774, tx.boxScale, 1e-4)
        assertEquals(0.9996399, tx.rMat[0, 0], 1e-4)
        assertEquals(0.02683206, tx.rMat[0, 2], 1e-4)
        assertEquals(0.9979085, tx.rMat[1, 1], 1e-4)
        assertEquals(0.06461767, tx.rMat[1, 2], 1e-4)
        assertEquals(0.99754924, tx.rMat[2, 2], 1e-4)
    }

    @Test
    fun nlfReconstructAbsoluteRoundTripsKnown3DCameraPose() {
        val tx = NlfPinholeMath.computeCropTransform(
            imageWidth = 1080,
            imageHeight = 1920,
            boxX = 280f,
            boxY = 480f,
            boxW = 420f,
            boxH = 760f
        )

        // Generate 21 synthetic points in crop camera space centered at Z = 3.2m
        val refM = doubleArrayOf(0.05, -0.02, 3.20)
        val n = 21
        val coords3dRelM = FloatArray(n * 3)
        val coords2dPx = FloatArray(n * 2)
        val uncM = FloatArray(n) { 0.08f }
        val trueCropMm = FloatArray(n * 3)

        for (k in 0 until n) {
            val rx = ((k % 5) - 2) * 0.14
            val ry = ((k / 5) - 2) * 0.22
            val rz = ((k % 3) - 1) * 0.12
            coords3dRelM[3 * k] = rx.toFloat()
            coords3dRelM[3 * k + 1] = ry.toFloat()
            coords3dRelM[3 * k + 2] = rz.toFloat()

            val ax = rx + refM[0]
            val ay = ry + refM[1]
            val az = rz + refM[2]
            trueCropMm[3 * k] = (ax * 1000.0).toFloat()
            trueCropMm[3 * k + 1] = (ay * 1000.0).toFloat()
            trueCropMm[3 * k + 2] = (az * 1000.0).toFloat()

            // Project exact crop pixel through K_crop
            coords2dPx[2 * k] = (tx.kCrop[0, 0] * (ax / az) + tx.kCrop[0, 2]).toFloat()
            coords2dPx[2 * k + 1] = (tx.kCrop[1, 1] * (ay / az) + tx.kCrop[1, 2]).toFloat()
        }

        val recon = NlfPinholeMath.reconstructAbsolute(coords2dPx, coords3dRelM, uncM, tx)
        // Rotate trueCropMm to original camera space and verify < 1.5 mm error across all 21 joints
        for (k in 0 until n) {
            val expCam = tx.rMat.mulRowVec(
                trueCropMm[3 * k].toDouble(),
                trueCropMm[3 * k + 1].toDouble(),
                trueCropMm[3 * k + 2].toDouble()
            )
            assertEquals("Joint $k X mismatch", expCam[0].toFloat(), recon.coords3dCamMm[3 * k], 1.5f)
            assertEquals("Joint $k Y mismatch", expCam[1].toFloat(), recon.coords3dCamMm[3 * k + 1], 1.5f)
            assertEquals("Joint $k Z mismatch", expCam[2].toFloat(), recon.coords3dCamMm[3 * k + 2], 1.5f)
            assertEquals(80f, recon.uncertaintiesMm[k], 0.1f)
        }
    }

    @Test
    fun lockedEnvelopePreventsMidRepPlateShrinkageAndGatesEmptyFrames() {
        val w = 720
        val h = 1280
        val fullLifter = NlfPinholeMath.DetectionBox(120f, 380f, 680f, 920f, 0.92f)
        val plateShrunk = NlfPinholeMath.DetectionBox(360f, 480f, 680f, 920f, 0.85f)
        val edgeSpotter = NlfPinholeMath.DetectionBox(0f, 200f, 110f, 800f, 0.90f)

        val dets = mutableListOf<List<NlfPinholeMath.DetectionBox>>()
        // 3 walk-in empty frames
        repeat(3) { dets.add(emptyList()) }
        // 10 full-lifter frames + spotter near left edge
        repeat(10) { dets.add(listOf(fullLifter, edgeSpotter)) }
        // 4 mid-rep frames where 20 kg plate clips the left half of the lifter box
        repeat(4) { dets.add(listOf(plateShrunk)) }
        // 6 full-lifter frames
        repeat(6) { dets.add(listOf(fullLifter)) }
        // 4 walk-out empty frames
        repeat(4) { dets.add(emptyList()) }

        val locked = NlfPinholeMath.buildLockedEnvelopeBoxes(dets, w, h)
        assertEquals(dets.size, locked.size)
        // Walk-in and walk-out frames must stay null
        assertNull(locked[0])
        assertNull(locked[2])
        assertNull(locked.last())

        // Mid-rep plate-occluded frame (index 15) must retain full-body left boundary (<= 120px),
        // NOT the plate-shrunk 360px boundary!
        val midRepBox = locked[15]
        assertNotNull(midRepBox)
        assertTrue("Expected locked envelope left edge <= 120px, got ${midRepBox!!.x0}", midRepBox.x0 <= 120f)
        assertTrue("Expected locked envelope right edge >= 680px, got ${midRepBox.x1}", midRepBox.x1 >= 680f)
    }

    @Test
    fun nlfS256ReconstructAndSparsePass1AEnvelopeWorkAccurately() {
        // Verify 256x256 NLF-S crop transform & round-trip pinhole reconstruction
        val tx256 = NlfPinholeMath.computeCropTransform(
            imageWidth = 1080,
            imageHeight = 1920,
            boxX = 280f,
            boxY = 480f,
            boxW = 420f,
            boxH = 760f,
            inputResolution = 256
        )
        assertEquals(256, tx256.inputResolution)
        assertEquals(128.0, tx256.kCrop[0, 2], 1e-6)

        val n = 21
        val coords3dRelM = FloatArray(n * 3)
        val coords2dPx = FloatArray(n * 2)
        val uncM = FloatArray(n) { 0.08f }
        val refM = doubleArrayOf(0.03, -0.01, 3.0)
        for (k in 0 until n) {
            val rx = ((k % 5) - 2) * 0.12
            val ry = ((k / 5) - 2) * 0.20
            val rz = ((k % 3) - 1) * 0.10
            coords3dRelM[3 * k] = rx.toFloat()
            coords3dRelM[3 * k + 1] = ry.toFloat()
            coords3dRelM[3 * k + 2] = rz.toFloat()
            coords2dPx[2 * k] = (tx256.kCrop[0, 0] * ((rx + refM[0]) / (rz + refM[2])) + tx256.kCrop[0, 2]).toFloat()
            coords2dPx[2 * k + 1] = (tx256.kCrop[1, 1] * ((ry + refM[1]) / (rz + refM[2])) + tx256.kCrop[1, 2]).toFloat()
        }
        val recon = NlfPinholeMath.reconstructAbsolute(coords2dPx, coords3dRelM, uncM, tx256)
        assertEquals(n * 3, recon.coords3dCamMm.size)
        for (k in 0 until n) {
            val exp = tx256.rMat.mulRowVec(
                (coords3dRelM[3 * k] + refM[0]) * 1000.0,
                (coords3dRelM[3 * k + 1] + refM[1]) * 1000.0,
                (coords3dRelM[3 * k + 2] + refM[2]) * 1000.0
            )
            assertEquals(exp[2].toFloat(), recon.coords3dCamMm[3 * k + 2], 1.5f)
        }

        // Verify 3-fps sparse Pass 1A envelope lookup on 22-fps Pass 1B timestamps
        val sparseTs = longArrayOf(0L, 330_000L, 660_000L, 1_000_000L, 1_330_000L, 1_660_000L, 2_000_000L)
        val lifter = NlfPinholeMath.DetectionBox(140f, 380f, 640f, 940f, 0.9f)
        val dets = listOf(
            emptyList(),
            listOf(lifter),
            listOf(lifter),
            listOf(lifter),
            listOf(lifter),
            emptyList(),
            emptyList()
        )
        val plan = NlfPinholeMath.buildSparseEnvelopePlan(sparseTs, dets, 720, 1280)
        assertNotNull(plan.envelope)
        assertNotNull("Active mid-set 22fps timestamp must resolve locked envelope", plan.boxForTimestamp(800_000L))
        assertNull("Post walk-out timestamp outside margin must return null", plan.boxForTimestamp(2_500_000L))
    }

    @Test
    fun native3DAutoClassifierDetectsFootEndBenchDespiteForeshortened2DTorso() {
        val dtUs = 50_000L
        val frames = List(40) { i ->
            // In 2D foot-end camera view, shoulder (0.50, 0.42) and hip (0.50, 0.56) look vertical (~0°)!
            // In true 3D camera space, the lifter is lying supine along +Z (torso ~88° from vertical).
            val pose2d = PoseLandmarks(
                leftShoulder = Point2D(0.42f, 0.42f), rightShoulder = Point2D(0.58f, 0.42f),
                leftElbow = Point2D(0.36f, 0.34f), rightElbow = Point2D(0.64f, 0.34f),
                leftWrist = Point2D(0.38f, 0.24f), rightWrist = Point2D(0.62f, 0.24f),
                leftHip = Point2D(0.45f, 0.56f), rightHip = Point2D(0.55f, 0.56f),
                leftKnee = Point2D(0.40f, 0.72f), rightKnee = Point2D(0.60f, 0.72f),
                leftAnkle = Point2D(0.38f, 0.88f), rightAnkle = Point2D(0.62f, 0.88f)
            )
            val pose3d = PoseLandmarks3D(
                leftShoulder = Point3D(-190f, 100f, 2800f, 70f),
                rightShoulder = Point3D(190f, 100f, 2800f, 70f),
                leftHip = Point3D(-130f, 115f, 2300f, 75f),
                rightHip = Point3D(130f, 115f, 2300f, 75f),
                leftWrist = Point3D(-320f, -450f, 2780f, 80f),
                rightWrist = Point3D(320f, -450f, 2780f, 80f)
            )
            RawFrameData(timestampUs = i * dtUs, pose = pose2d, pose3d = pose3d)
        }

        val lift = LiftClassifier.classifyLift(
            poses = frames.map { it.pose },
            activeSide = com.liftlens.app.domain.model.BodySide.RIGHT,
            aspectRatio = 720f / 1280f,
            poses3d = frames.map { it.pose3d }
        )
        assertEquals("3D supine torso must classify foot-end bench as BENCH", LiftType.BENCH, lift)
    }

    @Test
    fun native3DSquatComputesTrueDepthAndIpfSurfaceCmAcrossLanguages() {
        val width = 720
        val height = 1280
        val dtUs = 50_000L
        val frames = mutableListOf<RawFrameData>()
        var idx = 0

        fun addSquatFrame(progress: Float) {
            // Standing: hip 450mm above knee; Bottom: hip 70mm BELOW knee (yMm larger => -9.6° 3D)
            // Surface crease at bottom: 32mm BELOW patella top => -3.2 cm IPF legal depth!
            val kneeYmm = 650f
            val hipYmm = 200f + 520f * progress // 200 (standing) -> 720 (70mm below knee)
            val hipXmm = -410f * progress
            val shYmm = hipYmm - 480f + 80f * progress
            val shXmm = hipXmm + 210f * progress
            val creaseYmm = hipYmm + 12f
            val patellaYmm = kneeYmm + 50f - 12f * progress // at p=1: 688mm vs crease 732mm => -4.4 cm

            val pose2d = PoseLandmarks(
                nose = Point2D(0.54f, 0.25f + 0.20f * progress),
                rightShoulder = Point2D(0.50f, 0.30f + 0.20f * progress),
                rightElbow = Point2D(0.47f, 0.38f + 0.20f * progress),
                rightWrist = Point2D(0.49f, 0.31f + 0.20f * progress),
                rightHip = Point2D(0.50f - 0.14f * progress, 0.48f + 0.21f * progress),
                rightKnee = Point2D(0.52f + 0.06f * progress, 0.67f),
                rightAnkle = Point2D(0.50f, 0.86f),
                rightHeel = Point2D(0.48f, 0.87f),
                rightFootIndex = Point2D(0.55f, 0.87f),
                rightThighCrease = Point2D(0.50f - 0.10f * progress, 0.50f + 0.20f * progress),
                rightPatellaTop = Point2D(0.52f + 0.06f * progress, 0.66f)
            )
            val pose3d = PoseLandmarks3D(
                rightShoulder = Point3D(shXmm, shYmm, 3000f, 70f),
                rightHip = Point3D(hipXmm, hipYmm, 3000f, 75f),
                rightKnee = Point3D(0f, kneeYmm, 3000f, 70f),
                rightAnkle = Point3D(-40f, 1080f, 3000f, 65f),
                rightWrist = Point3D(shXmm - 20f, shYmm + 20f, 3000f, 80f),
                rightThighCrease = Point3D(hipXmm + 60f, creaseYmm, 3000f, 80f),
                rightPatellaTop = Point3D(20f, patellaYmm, 3000f, 75f)
            )
            frames += RawFrameData(timestampUs = idx++ * dtUs, pose = pose2d, pose3d = pose3d)
        }

        repeat(10) { addSquatFrame(0f) }
        for (k in 1..20) addSquatFrame(sin((k / 20f) * (PI / 2)).toFloat())
        repeat(5) { addSquatFrame(1f) }
        for (k in 1..20) addSquatFrame(cos((k / 20f) * (PI / 2)).toFloat())
        repeat(10) { addSquatFrame(0f) }

        val resEn = PowerliftingAnalyzer.analyze(
            rawFrames = frames,
            videoWidth = width,
            videoHeight = height,
            config = AnalysisConfig(selectedLift = LiftType.AUTO, language = AppLanguage.EN, strictIpfJudgeMode = true)
        )
        assertEquals(LiftType.SQUAT, resEn.detectedLift)
        assertTrue(resEn.used3DMetrics)
        assertEquals(1, resEn.reps.size)
        val rep = resEn.reps[0]
        assertEquals(Verdict.GOOD_LIFT, rep.verdict)
        assertTrue("Expected 3D depth < -5°, got ${rep.squatDepthDeg}", (rep.squatDepthDeg ?: 0f) < -5f)
        assertNotNull("Expected IPF surface depth cm", rep.squatIpfSurfaceDepthCm)
        assertTrue("Expected IPF surface depth < -2 cm, got ${rep.squatIpfSurfaceDepthCm}", rep.squatIpfSurfaceDepthCm!! < -2f)
        assertTrue("EN report should include IPF surface cm: ${resEn.reportText}", resEn.reportText.contains("IPF surface:"))

        val resRu = PowerliftingAnalyzer.analyze(
            rawFrames = frames,
            videoWidth = width,
            videoHeight = height,
            config = AnalysisConfig(selectedLift = LiftType.AUTO, language = AppLanguage.RU, strictIpfJudgeMode = true)
        )
        assertTrue("RU report should include Поверхность IPF: ${resRu.reportText}", resRu.reportText.contains("Поверхность IPF:"))
    }

    @Test
    fun sideBenchWithOccludedWristsTracksBarViaPlateDetectorWithoutHallucinatedLockoutFail() {
        val width = 720
        val height = 1280
        val dtUs = 50_000L
        val frames = mutableListOf<RawFrameData>()
        var idx = 0

        fun addSideBenchFrame(progress: Float) {
            // Plate detector cleanly tracks barbell center from y=0.36 (lockout) to y=0.56 (chest)
            val plateY = 0.36f + 0.20f * progress
            val plateX = 0.36f + 0.04f * progress

            // Meanwhile, NLF-L wrists are occluded behind the 20 kg plate -> uncMm = 420 mm (> 220 mm)!
            // Even if the raw occluded wrist sits at a bent angle (~110°), occlusion gating must NOT fail lockout.
            val pose2d = PoseLandmarks(
                nose = Point2D(0.25f, 0.62f),
                rightShoulder = Point2D(0.35f, 0.64f),
                rightElbow = Point2D(0.38f, 0.60f),
                rightWrist = Point2D(0.45f, 0.54f, confidence = 0.12f),
                rightHip = Point2D(0.66f, 0.64f),
                rightKnee = Point2D(0.80f, 0.68f),
                rightAnkle = Point2D(0.82f, 0.88f)
            )
            val pose3d = PoseLandmarks3D(
                rightShoulder = Point3D(-220f, 200f, 2200f, 90f),
                rightElbow = Point3D(-160f, 150f, 2200f, 180f),
                rightWrist = Point3D(-60f, 120f, 2200f, 420f), // OCCLUDED behind 20 kg plate!
                rightHip = Point3D(260f, 205f, 2200f, 80f),
                rightKnee = Point3D(500f, 260f, 2200f, 75f),
                rightAnkle = Point3D(520f, 650f, 2200f, 70f)
            )
            frames += RawFrameData(
                timestampUs = idx++ * dtUs,
                pose = pose2d,
                refinedBarPoint = Point2D(plateX, plateY, confidence = 0.97f),
                pose3d = pose3d,
                barConfidence = 0.97f
            )
        }

        repeat(10) { addSideBenchFrame(0f) }
        for (k in 1..18) addSideBenchFrame(k / 18f)
        repeat(14) { addSideBenchFrame(1f) } // 0.70s clear IPF chest pause
        for (k in 1..16) addSideBenchFrame(1f - k / 16f)
        repeat(12) { addSideBenchFrame(0f) }

        val res = PowerliftingAnalyzer.analyze(
            rawFrames = frames,
            videoWidth = width,
            videoHeight = height,
            config = AnalysisConfig(selectedLift = LiftType.AUTO, strictIpfJudgeMode = true)
        )

        assertEquals(LiftType.BENCH, res.detectedLift)
        assertEquals(1, res.reps.size)
        val rep = res.reps[0]
        assertTrue("Expected clear chest pause >= 0.50s via plate detector, got ${rep.benchPauseSec}", (rep.benchPauseSec ?: 0f) >= 0.50f)
        assertTrue("Expected occludedWarning when wrists uncMm=420mm", rep.occludedWarning)
        assertNull("Occluded wrists must not fabricate lockoutElbowAngleDeg", rep.lockoutElbowAngleDeg)
        assertEquals("Clean pause + planted hips/feet with occluded wrists should be GOOD_LIFT", Verdict.GOOD_LIFT, rep.verdict)
    }

    @Test
    fun squatWithHeavilyOccluded3DKneeReportsInsufficientDataInsteadOfHallucinating() {
        val width = 720
        val height = 1280
        val dtUs = 50_000L
        val frames = mutableListOf<RawFrameData>()
        var idx = 0

        fun addFrame(progress: Float) {
            val isBottom = progress > 0.7f
            val pose2d = PoseLandmarks(
                rightShoulder = Point2D(0.50f, 0.30f + 0.22f * progress),
                rightHip = Point2D(0.45f, 0.48f + 0.22f * progress),
                rightKnee = Point2D(0.54f, 0.67f),
                rightAnkle = Point2D(0.50f, 0.86f)
            )
            val pose3d = PoseLandmarks3D(
                rightShoulder = Point3D(0f, -200f + 450f * progress, 3000f, 75f),
                rightHip = Point3D(-150f, 250f + 450f * progress, 3000f, 80f),
                rightKnee = Point3D(50f, 650f, 3000f, if (isBottom) 360f else 80f), // occluded at bottom!
                rightAnkle = Point3D(0f, 1080f, 3000f, 70f)
            )
            frames += RawFrameData(timestampUs = idx++ * dtUs, pose = pose2d, pose3d = pose3d)
        }

        repeat(10) { addFrame(0f) }
        for (k in 1..18) addFrame(sin((k / 18f) * (PI / 2)).toFloat())
        repeat(6) { addFrame(1f) }
        for (k in 1..18) addFrame(cos((k / 18f) * (PI / 2)).toFloat())
        repeat(10) { addFrame(0f) }

        val res = PowerliftingAnalyzer.analyze(
            rawFrames = frames,
            videoWidth = width,
            videoHeight = height,
            config = AnalysisConfig(selectedLift = LiftType.SQUAT, strictIpfJudgeMode = true)
        )
        assertEquals(1, res.reps.size)
        assertNull("Occluded 3D knee at bottom must yield null depth", res.reps[0].squatDepthDeg)
        assertEquals(Verdict.INSUFFICIENT_DATA, res.reps[0].verdict)
        assertTrue(res.reps[0].occludedWarning)
    }

    @Test
    fun bench3DDepthBreathingAndCameraPanDoNotTriggerFalseFootOrHipFaultsWhileRealFaultsStillCatch() {
        val width = 720
        val height = 1280
        val dtUs = 50_000L

        fun runFrontBench(
            depthBreathingMm: Float = 0f,
            cameraPanNormX: Float = 0f,
            realLeftFootShiftMm: Float = 0f,
            realHipLiftMm: Float = 0f,
            occludeAnklesWithWild2D: Boolean = false
        ): com.liftlens.app.domain.model.SetAnalysisResult {
            val frames = mutableListOf<RawFrameData>()
            var idx = 0
            val baseZ = 3500f
            val fPx = height / (2.0 * tan(55.0 * PI / 360.0)).toFloat()

            fun project2D(xMm: Float, yMm: Float, zMm: Float, panX: Float = 0f): Point2D {
                val u = (fPx * (xMm / zMm) + width * 0.5f) / width + panX
                val v = (fPx * (yMm / zMm) + height * 0.5f) / height
                return Point2D(u.coerceIn(0.01f, 0.99f), v.coerceIn(0.01f, 0.99f), 0.95f)
            }

            fun addFrame(progress: Float, fracTime: Float) {
                val zShift = depthBreathingMm * progress
                val panX = cameraPanNormX * fracTime
                val panMmX = panX * (width / fPx) * (baseZ + zShift)
                val hipUp = realHipLiftMm * progress
                val footShiftX = realLeftFootShiftMm * progress

                fun pt3(baseX: Float, baseY: Float, zOff: Float = 0f, unc: Float = 80f): Point3D {
                    val z = baseZ + zOff + zShift
                    // Simulate radial camera-space pinhole scaling from monocular refZ breathing
                    val scale = z / (baseZ + zOff)
                    return Point3D(baseX * scale + panMmX, baseY * scale, z, unc)
                }

                // Supine lifter viewed from foot end: wrists move down/up vertically with bar
                val wristY = -120f + 260f * progress
                val elbowY = wristY + 250f
                val sh3L = pt3(220f, 320f, 400f)
                val sh3R = pt3(-220f, 320f, 400f)
                val el3L = pt3(330f, elbowY, 320f)
                val el3R = pt3(-330f, elbowY, 320f)
                val wr3L = pt3(340f, wristY, 320f)
                val wr3R = pt3(-340f, wristY, 320f)
                val hp3L = pt3(120f, 360f - hipUp, 0f)
                val hp3R = pt3(-120f, 360f - hipUp, 0f)
                val kn3L = pt3(300f, 650f, -200f)
                val kn3R = pt3(-300f, 650f, -200f)
                val ankUnc = if (occludeAnklesWithWild2D) 360f else 85f
                val an3L = pt3(260f + footShiftX, 920f, 0f, ankUnc)
                val an3R = pt3(-260f, 920f, 0f, ankUnc)

                val p2AnkL = if (occludeAnklesWithWild2D) {
                    Point2D((0.60f + 0.25f * progress).coerceIn(0.05f, 0.95f), 0.78f - 0.15f * progress, 0.2f)
                } else project2D(an3L.xMm, an3L.yMm, an3L.zMm)

                val pose2d = PoseLandmarks(
                    leftShoulder = project2D(sh3L.xMm, sh3L.yMm, sh3L.zMm),
                    rightShoulder = project2D(sh3R.xMm, sh3R.yMm, sh3R.zMm),
                    leftElbow = project2D(el3L.xMm, el3L.yMm, el3L.zMm),
                    rightElbow = project2D(el3R.xMm, el3R.yMm, el3R.zMm),
                    leftWrist = project2D(wr3L.xMm, wr3L.yMm, wr3L.zMm),
                    rightWrist = project2D(wr3R.xMm, wr3R.yMm, wr3R.zMm),
                    leftHip = project2D(hp3L.xMm, hp3L.yMm, hp3L.zMm),
                    rightHip = project2D(hp3R.xMm, hp3R.yMm, hp3R.zMm),
                    leftKnee = project2D(kn3L.xMm, kn3L.yMm, kn3L.zMm),
                    rightKnee = project2D(kn3R.xMm, kn3R.yMm, kn3R.zMm),
                    leftAnkle = p2AnkL,
                    rightAnkle = project2D(an3R.xMm, an3R.yMm, an3R.zMm)
                )
                val pose3d = PoseLandmarks3D(
                    leftShoulder = sh3L, rightShoulder = sh3R,
                    leftElbow = el3L, rightElbow = el3R,
                    leftWrist = wr3L, rightWrist = wr3R,
                    leftHip = hp3L, rightHip = hp3R,
                    leftKnee = kn3L, rightKnee = kn3R,
                    leftAnkle = an3L, rightAnkle = an3R
                )
                frames += RawFrameData(timestampUs = idx++ * dtUs, pose = pose2d, pose3d = pose3d)
            }

            val total = 10 + 18 + 14 + 18 + 12
            var step = 0
            repeat(10) { addFrame(0f, step++ / total.toFloat()) }
            for (k in 1..18) addFrame(k / 18f, step++ / total.toFloat())
            repeat(14) { addFrame(1f, step++ / total.toFloat()) } // 0.70s clear IPF chest pause
            for (k in 1..18) addFrame(1f - k / 18f, step++ / total.toFloat())
            repeat(12) { addFrame(0f, step++ / total.toFloat()) }

            return PowerliftingAnalyzer.analyze(
                rawFrames = frames,
                videoWidth = width,
                videoHeight = height,
                config = AnalysisConfig(selectedLift = LiftType.BENCH, language = AppLanguage.EN, strictIpfJudgeMode = true)
            )
        }

        // 1. Clean rep with massive 220 mm monocular Z-breathing + handheld camera pan:
        //    must pass cleanly with ZERO foot movement / hip lift false positives,
        //    and barPoint must sit above the wrist midpoint on the gripped barbell shaft!
        val breathingRes = runFrontBench(depthBreathingMm = 220f, cameraPanNormX = 0.025f)
        assertEquals(1, breathingRes.reps.size)
        val cleanRep = breathingRes.reps[0]
        assertTrue("220mm Z-breathing + pan must not report foot movement: ${cleanRep.issues}",
            cleanRep.issues.none { it.contains("Foot", ignoreCase = true) })
        assertTrue("220mm Z-breathing + pan must not report hip lift: ${cleanRep.issues}",
            cleanRep.issues.none { it.contains("Hips", ignoreCase = true) })
        val midFrame = breathingRes.frames[cleanRep.turnaroundFrameIdx]
        val lwY = requireNotNull(midFrame.pose?.leftWrist?.y)
        val rwY = requireNotNull(midFrame.pose?.rightWrist?.y)
        val barY = requireNotNull(midFrame.barPoint?.y)
        val wristMidY = (lwY + rwY) * 0.5f
        assertTrue("Bar anchor ($barY) should be shifted upward onto the barbell shaft above wrists ($wristMidY)",
            wristMidY - barY in 0.010f..0.045f)

        // 2. Genuine 12 cm foot slide must still be detected accurately
        val footSlideRes = runFrontBench(realLeftFootShiftMm = 120f)
        assertEquals(1, footSlideRes.reps.size)
        assertTrue("Genuine 12cm foot slide must be flagged: ${footSlideRes.reps[0].issues}",
            footSlideRes.reps[0].issues.any { it.contains("Foot", ignoreCase = true) })

        // 3. Genuine 10 cm hip lift must be caught WITHOUT falsely blaming stationary feet
        val hipLiftRes = runFrontBench(realHipLiftMm = 100f)
        assertEquals(1, hipLiftRes.reps.size)
        assertTrue("Genuine 10cm hip lift must be flagged: ${hipLiftRes.reps[0].issues}",
            hipLiftRes.reps[0].issues.any { it.contains("Hips", ignoreCase = true) })
        assertTrue("Hip lift on stationary feet must NOT falsely blame feet: ${hipLiftRes.reps[0].issues}",
            hipLiftRes.reps[0].issues.none { it.contains("Foot", ignoreCase = true) })

        // 4. Occluded 3D ankles must NOT fall back to wild 2D ankle hallucinations
        val occludedRes = runFrontBench(occludeAnklesWithWild2D = true)
        assertEquals(1, occludedRes.reps.size)
        assertTrue("Occluded 3D ankles must not trigger 2D fallback foot warning: ${occludedRes.reps[0].issues}",
            occludedRes.reps[0].issues.none { it.contains("Foot", ignoreCase = true) })
    }
}
