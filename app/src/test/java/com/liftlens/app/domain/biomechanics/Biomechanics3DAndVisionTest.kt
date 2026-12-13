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

    @Test
    fun deadlift3DSagittalLockoutIgnoresShoulderVTaperAndLaybackWhileCatchingRealIncompleteLockout() {
        // Side-view conventional deadlift facing +X with realistic 18 cm coronal shoulder V-taper
        // (left/right shoulders ±190 mm laterally vs hips ±90 mm) and long bent-over setup (70% of frames).
        fun runConvDeadlift(lockoutTorsoFwdMm: Float): com.liftlens.app.domain.model.SetAnalysisResult {
            val dtUs = 50_000L
            val frames = mutableListOf<RawFrameData>()
            var idx = 0

            fun addFrame(progress: Float) {
                // progress=0: bent over gripping bar near floor; progress=1: top lockout
                val shX = 280f * (1f - progress) + lockoutTorsoFwdMm * progress
                val shY = -280f - 450f * progress
                val hpX = -260f * (1f - progress) - 165f * progress
                val hpY = -120f - 100f * progress
                val knX = -60f * (1f - progress) - 160f * progress
                val knY = 170f
                val anX = -175f
                val anY = 565f
                val wrX = -110f // barbell stays vertically over midfoot, hanging below shoulders
                val wrY = shY + 520f

                // Facing +X => left is far (+Z = 2400 + offset), right is near (-Z = 2400 - offset)
                val zMid = 2400f
                val pose3d = PoseLandmarks3D(
                    leftShoulder = Point3D(shX, shY, zMid + 195f, 45f),
                    rightShoulder = Point3D(shX, shY, zMid - 195f, 45f),
                    leftHip = Point3D(hpX, hpY, zMid + 85f, 35f),
                    rightHip = Point3D(hpX, hpY, zMid - 85f, 35f),
                    leftKnee = Point3D(knX, knY, zMid + 105f, 55f),
                    rightKnee = Point3D(knX, knY, zMid - 105f, 55f),
                    leftAnkle = Point3D(anX, anY, zMid + 95f, 60f),
                    rightAnkle = Point3D(anX, anY, zMid - 95f, 60f),
                    leftWrist = Point3D(wrX, wrY, zMid + 210f, 65f),
                    rightWrist = Point3D(wrX, wrY, zMid - 210f, 65f)
                )
                fun to2(p: Point3D): Point2D = Point2D(
                    x = (0.5f + p.xMm / 1400f).coerceIn(0.05f, 0.95f),
                    y = (0.55f + p.yMm / 1800f).coerceIn(0.05f, 0.95f),
                    confidence = 0.95f
                )
                val pose2d = PoseLandmarks(
                    nose = Point2D(to2(pose3d.rightShoulder!!).x + 0.06f, to2(pose3d.rightShoulder!!).y - 0.05f),
                    leftShoulder = to2(pose3d.leftShoulder!!), rightShoulder = to2(pose3d.rightShoulder!!),
                    leftHip = to2(pose3d.leftHip!!), rightHip = to2(pose3d.rightHip!!),
                    leftKnee = to2(pose3d.leftKnee!!), rightKnee = to2(pose3d.rightKnee!!),
                    leftAnkle = to2(pose3d.leftAnkle!!), rightAnkle = to2(pose3d.rightAnkle!!),
                    leftWrist = to2(pose3d.leftWrist!!), rightWrist = to2(pose3d.rightWrist!!)
                )
                frames += RawFrameData(timestampUs = idx++ * dtUs, pose = pose2d, pose3d = pose3d)
            }

            // Long bent-over setup (60 frames = 3s) so median torso is bent > 55° (must still AUTO-classify DEADLIFT!)
            repeat(60) { addFrame(0f) }
            for (k in 1..20) addFrame(k / 20f)
            repeat(12) { addFrame(1f) }
            for (k in 1..18) addFrame(1f - k / 18f)
            repeat(10) { addFrame(0f) }

            return PowerliftingAnalyzer.analyze(
                rawFrames = frames,
                videoWidth = 544,
                videoHeight = 960,
                config = AnalysisConfig(selectedLift = LiftType.AUTO, strictIpfJudgeMode = true)
            )
        }

        // 1. Clean lockout with shoulders 40 mm behind hip (layback) + 195 mm coronal shoulder width:
        //    raw 3D angle would be ~158°, but sagittal 3D angle must be 180° -> GOOD_LIFT!
        val cleanRes = runConvDeadlift(lockoutTorsoFwdMm = -205f)
        assertEquals("Long bent-over deadlift setup must AUTO-classify as DEADLIFT, not BENCH", LiftType.DEADLIFT, cleanRes.detectedLift)
        assertEquals(1, cleanRes.reps.size)
        assertEquals(Verdict.GOOD_LIFT, cleanRes.reps[0].verdict)
        assertTrue("Clean sagittal lockout must reach >= 175°, got ${cleanRes.reps[0].lockoutHipAngleDeg}",
            (cleanRes.reps[0].lockoutHipAngleDeg ?: 0f) >= 175f)

        // 2. Genuine incomplete hip lockout (shoulders still 230 mm forward of hips -> ~153° sagittal):
        //    must still be caught as NO_LIFT!
        val softRes = runConvDeadlift(lockoutTorsoFwdMm = 65f)
        assertEquals(1, softRes.reps.size)
        assertEquals(Verdict.NO_LIFT, softRes.reps[0].verdict)
        assertTrue("Incomplete hip lockout should be < 164°, got ${softRes.reps[0].lockoutHipAngleDeg}",
            (softRes.reps[0].lockoutHipAngleDeg ?: 999f) < 164f)
    }

    @Test
    fun sumoFrontDeadliftPassesCleanLockoutAndRejectsPostSetBeltUnfasteningPhantomRep() {
        val dtUs = 50_000L
        val frames = mutableListOf<RawFrameData>()
        var idx = 0

        fun addSumoFrame(progress: Float, beltUnfasten: Boolean = false) {
            // At setup (progress=0): torso hinges forward (~48° to floor); at lockout (progress=1): upright!
            val shY = -50f - 240f * progress
            val hpY = 260f - 45f * progress
            val knY = 520f
            val anY = 900f
            // Wide sumo abduction (±150mm knees, ±230mm ankles) + typical front-view Z bias at lockout
            val shZ = 2120f + 450f * progress
            val hpZ = 2470f
            val knZ = 2310f
            val anZ = 2250f
            // During real pull, wrists hang near hip height; when unfastening belt, wrists rise 24 cm above hips!
            val wrY = if (beltUnfasten) hpY - 240f * progress else 580f - 390f * progress

            val pose3d = PoseLandmarks3D(
                leftShoulder = Point3D(165f, shY, shZ, 35f), rightShoulder = Point3D(-165f, shY, shZ, 35f),
                leftHip = Point3D(65f, hpY, hpZ, 30f), rightHip = Point3D(-65f, hpY, hpZ, 30f),
                leftKnee = Point3D(220f, knY, knZ, 45f), rightKnee = Point3D(-220f, knY, knZ, 45f),
                leftAnkle = Point3D(330f, anY, anZ, 65f), rightAnkle = Point3D(-330f, anY, anZ, 65f),
                leftWrist = Point3D(120f, wrY, 2320f, 55f), rightWrist = Point3D(-120f, wrY, 2320f, 55f)
            )
            fun to2(p: Point3D): Point2D = Point2D(
                x = (0.5f + p.xMm / 1400f).coerceIn(0.05f, 0.95f),
                y = (0.50f + p.yMm / 1800f).coerceIn(0.05f, 0.95f),
                confidence = 0.95f
            )
            val pose2d = PoseLandmarks(
                nose = Point2D(0.50f, to2(pose3d.leftShoulder!!).y - 0.08f),
                leftShoulder = to2(pose3d.leftShoulder!!), rightShoulder = to2(pose3d.rightShoulder!!),
                leftHip = to2(pose3d.leftHip!!), rightHip = to2(pose3d.rightHip!!),
                leftKnee = to2(pose3d.leftKnee!!), rightKnee = to2(pose3d.rightKnee!!),
                leftAnkle = to2(pose3d.leftAnkle!!), rightAnkle = to2(pose3d.rightAnkle!!),
                leftWrist = to2(pose3d.leftWrist!!), rightWrist = to2(pose3d.rightWrist!!)
            )
            frames += RawFrameData(timestampUs = idx++ * dtUs, pose = pose2d, pose3d = pose3d)
        }

        // 1 real sumo rep
        repeat(10) { addSumoFrame(0f) }
        for (k in 1..20) addSumoFrame(k / 20f)
        repeat(12) { addSumoFrame(1f) }
        for (k in 1..18) addSumoFrame(1f - k / 18f)
        repeat(10) { addSumoFrame(0f) }

        // Post-set empty-handed stand-up to unfasten belt (bar never returns to floor, hands rise high above hips)
        for (k in 1..18) addSumoFrame(k / 18f, beltUnfasten = true)
        repeat(10) { addSumoFrame(1f, beltUnfasten = true) }

        val res = PowerliftingAnalyzer.analyze(
            rawFrames = frames,
            videoWidth = 960,
            videoHeight = 880,
            config = AnalysisConfig(selectedLift = LiftType.AUTO, strictIpfJudgeMode = true)
        )
        assertEquals(LiftType.DEADLIFT, res.detectedLift)
        assertEquals(com.liftlens.app.domain.model.CameraView.FRONT, res.cameraView)
        assertEquals("Belt-unfastening stand-up must NOT create a phantom 2nd rep", 1, res.reps.size)
        assertEquals("Clean front-view sumo lockout must pass", Verdict.GOOD_LIFT, res.reps[0].verdict)
    }

    @Test
    fun sideObliqueBenchPreservesDiagonalBarbellAndDenoisesMonocularElbowZNoise() {
        val dtUs = 50_000L
        val frames = mutableListOf<RawFrameData>()
        var idx = 0

        fun addObliqueBenchFrame(progress: Float, sporadicPlate: Boolean = false) {
            // Side-oblique bench (head on right, feet on left, medianShRatio ~ 0.37 => OBLIQUE_3Q):
            // Near (left) wrist moves y=0.25 -> 0.45, far (right) wrist sits lower y=0.39 -> 0.43 (diagonal bar!).
            // At lockout (progress=0), near arm is straight in XY (177°) with -68 mm monocular Z-noise (unc=110 mm).
            val lwY = 0.255f + 0.195f * progress
            val leY = 0.405f + 0.165f * progress
            val lwX = 0.570f + 0.025f * progress
            val leX = 0.558f + 0.020f * progress
            val rwY = 0.395f + 0.035f * progress
            val reY = 0.495f + 0.010f * progress

            val lSh3 = Point3D(112f, 120f, 2264f, 74f)
            val lEl3 = Point3D(
                129f + 60f * progress,
                -158f + 270f * progress,
                2166f - 120f * progress, // -68mm Z-bow at lockout (progress=0), vertical forearm at chest!
                110f
            )
            val lWr3 = Point3D(165f + 35f * progress, -420f + 350f * progress, 2202f - 140f * progress, 96f)
            val rSh3 = Point3D(-79f, 130f, 2529f, 90f)
            val rEl3 = Point3D(-264f, -5f + 60f * progress, 2636f, 140f)
            val rWr3 = Point3D(-283f, -210f + 90f * progress, 2578f, 140f)

            val pose2d = PoseLandmarks(
                nose = Point2D(0.58f, 0.57f),
                leftShoulder = Point2D(0.547f, 0.567f, 0.92f),
                rightShoulder = Point2D(0.469f, 0.565f, 0.85f),
                leftElbow = Point2D(leX, leY, 0.88f),
                rightElbow = Point2D(0.403f, reY, 0.80f),
                leftWrist = Point2D(lwX, lwY, 0.90f),
                rightWrist = Point2D(0.394f, rwY, 0.80f),
                leftHip = Point2D(0.320f, 0.570f, 0.94f),
                rightHip = Point2D(0.295f, 0.566f, 0.92f),
                leftKnee = Point2D(0.180f, 0.570f, 0.94f),
                rightKnee = Point2D(0.090f, 0.630f, 0.90f),
                leftAnkle = Point2D(0.210f, 0.860f, 0.93f),
                rightAnkle = Point2D(0.125f, 0.865f, 0.90f)
            )
            val pose3d = PoseLandmarks3D(
                leftShoulder = lSh3, rightShoulder = rSh3,
                leftElbow = lEl3, rightElbow = rEl3,
                leftWrist = lWr3, rightWrist = rWr3,
                leftHip = Point3D(-350f, 112f, 1933f, 75f), rightHip = Point3D(-429f, 113f, 2036f, 80f),
                leftKnee = Point3D(-630f, 115f, 1940f, 75f), rightKnee = Point3D(-790f, 220f, 2040f, 80f),
                leftAnkle = Point3D(-570f, 590f, 1940f, 80f), rightAnkle = Point3D(-720f, 600f, 2040f, 85f)
            )
            // Inject occasional sporadic RF-DETR plate detection at the outer near plate (x=0.72)
            val platePt = if (sporadicPlate) Point2D(0.72f, lwY - 0.04f, 0.82f) else null
            frames += RawFrameData(
                timestampUs = idx++ * dtUs,
                pose = pose2d,
                refinedBarPoint = platePt,
                pose3d = pose3d,
                barConfidence = if (sporadicPlate) 0.82f else 0f
            )
        }

        repeat(12) { addObliqueBenchFrame(0f) }
        for (k in 1..20) addObliqueBenchFrame(k / 20f, sporadicPlate = (k == 18))
        repeat(12) { addObliqueBenchFrame(1f, sporadicPlate = (it == 5)) } // 0.60s pause
        for (k in 1..20) addObliqueBenchFrame(1f - k / 20f)
        repeat(12) { addObliqueBenchFrame(0f) }

        val res = PowerliftingAnalyzer.analyze(
            rawFrames = frames,
            videoWidth = 960,
            videoHeight = 720,
            config = AnalysisConfig(selectedLift = LiftType.AUTO, strictIpfJudgeMode = true)
        )
        assertEquals(LiftType.BENCH, res.detectedLift)
        assertEquals(com.liftlens.app.domain.model.CameraView.OBLIQUE_3Q, res.cameraView)
        assertEquals(1, res.reps.size)
        val rep = res.reps[0]
        assertEquals("Clean oblique bench lockout + pause must pass", Verdict.GOOD_LIFT, rep.verdict)
        assertTrue("Denoised elbow lockout should be >= 170°, got ${rep.lockoutElbowAngleDeg}",
            (rep.lockoutElbowAngleDeg ?: 0f) >= 170f)
        assertTrue("Sporadic plate detection must not teleport bar drift, got ${rep.totalHorizontalDriftCm} cm",
            rep.totalHorizontalDriftCm < 12f)
        // Bar anchor at lockout must track near leftWrist (~0.57), NOT float over torso centroid (~0.40)!
        val lockoutBarX = requireNotNull(res.frames[5].barPoint?.x)
        assertTrue("Bar X ($lockoutBarX) must stay near active wrist (~0.57), not float over belly",
            lockoutBarX in 0.53f..0.62f)
    }

    @Test
    fun portraitObliqueDeadliftRetainsOuterForegroundPlateAtLockoutAndIgnoresCameraPanDrift() {
        // Reproduces 9:16 portrait 3/4 deadlift where foreground 20 kg plate sits 0.21 normX outside
        // the lifter's upright torso bbox at lockout (which old hardcoded +0.18f deleted, causing 0 reps)
        // and the handheld camera pans gently left during the lockout hold & eccentric.
        val dtUs = 50_000L
        val frames = mutableListOf<RawFrameData>()
        var idx = 0

        fun addFrame(progress: Float, cameraPanX: Float = 0f) {
            val shX = (-240f * (1f - progress) + 30f * progress)
            val shY = -280f - 440f * progress
            val hpX = 240f * (1f - progress) + 0f * progress
            val hpY = -120f - 90f * progress
            val knX = 80f * (1f - progress) - 10f * progress
            val knY = 170f
            val anX = 10f
            val anY = 560f
            val wrX = -40f
            val wrY = shY + 510f

            // Facing -X (left) => right is far (+Z), left is near (-Z)
            val zMid = 2400f
            val pose3d = PoseLandmarks3D(
                leftShoulder = Point3D(shX, shY, zMid - 180f, 45f),
                rightShoulder = Point3D(shX + 70f, shY, zMid + 180f, 45f),
                leftHip = Point3D(hpX, hpY, zMid - 85f, 35f),
                rightHip = Point3D(hpX + 40f, hpY, zMid + 85f, 35f),
                leftKnee = Point3D(knX, knY, zMid - 95f, 50f),
                rightKnee = Point3D(knX + 35f, knY, zMid + 95f, 50f),
                leftAnkle = Point3D(anX, anY, zMid - 90f, 55f),
                rightAnkle = Point3D(anX + 35f, anY, zMid + 90f, 55f),
                leftWrist = Point3D(wrX, wrY, zMid - 190f, 65f),
                rightWrist = Point3D(wrX + 40f, wrY, zMid + 190f, 65f)
            )
            // Portrait 544x960: upright body spans x in [0.43, 0.58], foreground plate sits at x=0.79 (+0.21 past bodyMaxX!)
            fun to2(p: Point3D): Point2D = Point2D(
                x = (0.50f + p.xMm / 1500f - cameraPanX).coerceIn(0.05f, 0.95f),
                y = (0.55f + p.yMm / 1900f).coerceIn(0.05f, 0.95f),
                confidence = 0.95f
            )
            val pose2d = PoseLandmarks(
                nose = Point2D(to2(pose3d.leftShoulder!!).x - 0.05f, to2(pose3d.leftShoulder!!).y - 0.05f),
                leftShoulder = to2(pose3d.leftShoulder!!), rightShoulder = to2(pose3d.rightShoulder!!),
                leftHip = to2(pose3d.leftHip!!), rightHip = to2(pose3d.rightHip!!),
                leftKnee = to2(pose3d.leftKnee!!), rightKnee = to2(pose3d.rightKnee!!),
                leftAnkle = to2(pose3d.leftAnkle!!), rightAnkle = to2(pose3d.rightAnkle!!),
                leftWrist = to2(pose3d.leftWrist!!), rightWrist = to2(pose3d.rightWrist!!)
            )
            val plateY = 0.70f - 0.20f * progress
            val plateX = (0.79f - cameraPanX).coerceIn(0.05f, 0.95f)
            frames += RawFrameData(
                timestampUs = idx++ * dtUs,
                pose = pose2d,
                refinedBarPoint = Point2D(plateX, plateY, 0.88f),
                pose3d = pose3d,
                barConfidence = 0.88f
            )
        }

        repeat(20) { addFrame(0f) }
        for (k in 1..20) addFrame(k / 20f, cameraPanX = 0.02f * (k / 20f))
        // Hold upright lockout for 2.0s (40 frames) while handheld camera pans 0.075 normX (~13 cm!)
        for (k in 1..40) addFrame(1f, cameraPanX = 0.02f + 0.055f * (k / 40f))
        for (k in 1..16) addFrame(1f - k / 16f, cameraPanX = 0.075f)
        repeat(12) { addFrame(0f, cameraPanX = 0.075f) }

        val res = PowerliftingAnalyzer.analyze(
            rawFrames = frames,
            videoWidth = 544,
            videoHeight = 960,
            config = AnalysisConfig(selectedLift = LiftType.AUTO, strictIpfJudgeMode = true)
        )
        assertEquals(LiftType.DEADLIFT, res.detectedLift)
        assertEquals("Outer foreground plate at lockout must not be gated out (0-rep bug)", 1, res.reps.size)
        val rep = res.reps[0]
        assertEquals("Clean portrait 3/4 deadlift with handheld camera pan must pass", Verdict.GOOD_LIFT, rep.verdict)
        // Verify barPoint stayed continuously tracked throughout the upright lockout hold
        val lockoutTracked = (rep.turnaroundFrameIdx - 5..rep.turnaroundFrameIdx + 5).count {
            res.frames.getOrNull(it)?.barPoint != null
        }
        assertEquals("Lockout bar tracking must have zero gated dropouts", 11, lockoutTracked)
    }

    @Test
    fun frontBenchIgnoresPingPongPlatesAndDownwardCameraPitchForearmTilt() {
        val width = 960
        val height = 928
        val dtUs = 50_000L
        val frames = mutableListOf<RawFrameData>()
        var idx = 0

        fun addFrame(progress: Float) {
            // Vertical forearms in 2D coronal plane (~3 deg), but downward camera pitch introduces
            // +160 mm Z offset between elbow and wrist in camera space (raw 3D tilt ~32 deg!).
            val wristY = 0.30f + 0.14f * progress
            val elbowY = wristY + 0.16f
            val pose2d = PoseLandmarks(
                leftShoulder = Point2D(0.60f, 0.54f), rightShoulder = Point2D(0.40f, 0.54f),
                leftElbow = Point2D(0.68f, elbowY), rightElbow = Point2D(0.32f, elbowY),
                leftWrist = Point2D(0.69f, wristY), rightWrist = Point2D(0.31f, wristY),
                leftHip = Point2D(0.57f, 0.53f), rightHip = Point2D(0.43f, 0.53f),
                leftKnee = Point2D(0.70f, 0.72f), rightKnee = Point2D(0.30f, 0.72f),
                leftAnkle = Point2D(0.64f, 0.90f), rightAnkle = Point2D(0.36f, 0.90f)
            )
            // Straight locked-out arms at progress=0 (~171 deg), bent (~98 deg) at chest progress=1
            val wristYmm = -390f + 310f * progress
            val elbowYmm = -120f + 320f * progress
            val elbowXmm = 290f + 60f * progress
            val pose3d = PoseLandmarks3D(
                leftShoulder = Point3D(160f, 110f, 2050f, 95f),
                rightShoulder = Point3D(-160f, 110f, 2050f, 95f),
                leftElbow = Point3D(elbowXmm, elbowYmm, 1980f, 95f),
                rightElbow = Point3D(-elbowXmm, elbowYmm, 1980f, 95f),
                leftWrist = Point3D(410f, wristYmm, 2150f, 95f),
                rightWrist = Point3D(-410f, wristYmm, 2150f, 95f),
                leftHip = Point3D(130f, 120f, 1650f, 80f),
                rightHip = Point3D(-130f, 120f, 1650f, 80f),
                leftKnee = Point3D(290f, 340f, 1380f, 75f),
                rightKnee = Point3D(-290f, 340f, 1380f, 75f),
                leftAnkle = Point3D(240f, 720f, 1420f, 75f),
                rightAnkle = Point3D(-240f, 720f, 1420f, 75f)
            )
            // Simulate RF-DETR ping-ponging wildly between LEFT plate (x=0.12) and RIGHT plate (x=0.84)
            // and dropping out at lockout — previously zeroed out ALL reps on bad05!
            val pingPongPlate = when {
                progress < 0.25f -> null
                (idx / 4) % 2 == 0 -> Point2D(0.12f, wristY, 0.91f)
                else -> Point2D(0.84f, wristY, 0.91f)
            }
            frames += RawFrameData(
                timestampUs = idx++ * dtUs,
                pose = pose2d,
                refinedBarPoint = pingPongPlate,
                pose3d = pose3d,
                barConfidence = pingPongPlate?.confidence ?: 0f
            )
        }

        repeat(10) { addFrame(0f) }
        for (k in 1..18) addFrame(k / 18f)
        repeat(12) { addFrame(1f) }
        for (k in 1..18) addFrame(1f - k / 18f)
        repeat(12) { addFrame(0f) }

        val res = PowerliftingAnalyzer.analyze(
            rawFrames = frames,
            videoWidth = width,
            videoHeight = height,
            config = AnalysisConfig(selectedLift = LiftType.AUTO, language = AppLanguage.EN, strictIpfJudgeMode = true)
        )
        assertEquals(LiftType.BENCH, res.detectedLift)
        assertEquals(com.liftlens.app.domain.model.CameraView.FRONT, res.cameraView)
        assertEquals("Front bench must ignore left/right ping-pong plates and detect rep cleanly", 1, res.reps.size)
        val rep = res.reps[0]
        assertEquals("Clean front bench with vertical 2D forearms despite camera Z-pitch must pass", Verdict.GOOD_LIFT, rep.verdict)
        assertTrue("Must not fabricate 3D camera-pitch forearm tilt: ${rep.issues}",
            rep.issues.none { it.contains("Forearm", ignoreCase = true) })
        assertTrue("Coronal forearm deviation should stay < 10 deg, got ${rep.forearmDeviationDeg}",
            (rep.forearmDeviationDeg ?: 0f) < 10f)
    }

    @Test
    fun stationaryFloorPlateDecoyIsStrippedAndPoseFallbackRescuesBrokenPlateTrack() {
        val width = 1080
        val height = 1920
        val dtUs = 50_000L

        fun buildSideDeadliftFrames(injectDecoyCluster: Boolean, breakPlateTrackCompletely: Boolean): List<RawFrameData> {
            val frames = mutableListOf<RawFrameData>()
            var idx = 0
            fun addFrame(progress: Float) {
                val shX = 240f * (1f - progress) - 20f * progress
                val shY = -280f - 440f * progress
                val hpX = -220f * (1f - progress)
                val hpY = -120f - 90f * progress
                val knX = -60f * (1f - progress) + 10f * progress
                val knY = 170f
                val anX = 0f
                val anY = 560f
                val wrX = 40f
                val wrY = shY + 500f
                val zMid = 2000f
                val pose3d = PoseLandmarks3D(
                    leftShoulder = Point3D(shX, shY, zMid + 170f, 50f),
                    rightShoulder = Point3D(shX, shY, zMid - 170f, 50f),
                    leftHip = Point3D(hpX, hpY, zMid + 90f, 45f),
                    rightHip = Point3D(hpX, hpY, zMid - 90f, 45f),
                    leftKnee = Point3D(knX, knY, zMid + 90f, 50f),
                    rightKnee = Point3D(knX, knY, zMid - 90f, 50f),
                    leftAnkle = Point3D(anX, anY, zMid + 90f, 55f),
                    rightAnkle = Point3D(anX, anY, zMid - 90f, 55f),
                    leftWrist = Point3D(wrX, wrY, zMid + 190f, 65f),
                    rightWrist = Point3D(wrX, wrY, zMid - 190f, 65f)
                )
                fun to2(p: Point3D) = Point2D(
                    x = (0.58f + p.xMm / 1900f).coerceIn(0.05f, 0.95f),
                    y = (0.58f + p.yMm / 2100f).coerceIn(0.05f, 0.95f),
                    confidence = 0.95f
                )
                val pose2d = PoseLandmarks(
                    nose = Point2D(to2(pose3d.rightShoulder!!).x + 0.05f, to2(pose3d.rightShoulder!!).y - 0.05f),
                    leftShoulder = to2(pose3d.leftShoulder!!), rightShoulder = to2(pose3d.rightShoulder!!),
                    leftHip = to2(pose3d.leftHip!!), rightHip = to2(pose3d.rightHip!!),
                    leftKnee = to2(pose3d.leftKnee!!), rightKnee = to2(pose3d.rightKnee!!),
                    leftAnkle = to2(pose3d.leftAnkle!!), rightAnkle = to2(pose3d.rightAnkle!!),
                    leftWrist = to2(pose3d.leftWrist!!), rightWrist = to2(pose3d.rightWrist!!)
                )
                val truePlateY = 0.72f - 0.24f * progress
                val plate = when {
                    breakPlateTrackCompletely -> Point2D(0.40f, 0.84f, 0.96f) // stuck 100% on floor plate!
                    injectDecoyCluster && progress < 0.15f && idx % 2 == 0 -> Point2D(0.38f, 0.84f, 0.96f) // floor decoy!
                    else -> Point2D(0.68f, truePlateY, 0.95f)
                }
                frames += RawFrameData(
                    timestampUs = idx++ * dtUs,
                    pose = pose2d,
                    refinedBarPoint = plate,
                    pose3d = pose3d,
                    barConfidence = plate.confidence
                )
            }
            repeat(12) { addFrame(0f) }
            for (k in 1..18) addFrame(k / 18f)
            repeat(10) { addFrame(1f) }
            for (k in 1..16) addFrame(1f - k / 16f)
            repeat(12) { addFrame(0f) }
            return frames
        }

        // 1. Stationary green floor plate decoy cluster must be stripped by sanitizePlateTrack
        val decoyRes = PowerliftingAnalyzer.analyze(
            rawFrames = buildSideDeadliftFrames(injectDecoyCluster = true, breakPlateTrackCompletely = false),
            videoWidth = width,
            videoHeight = height,
            config = AnalysisConfig(selectedLift = LiftType.DEADLIFT, strictIpfJudgeMode = true)
        )
        assertEquals("Decoy floor plate must be stripped and rep detected cleanly", 1, decoyRes.reps.size)
        assertEquals(Verdict.GOOD_LIFT, decoyRes.reps[0].verdict)
        // Pinhole foreground plate scale (~0.61 at z=2000mm) must keep ROM realistic (< 75 cm, not 105+ cm)
        assertTrue("Parallax-corrected deadlift ROM should be realistic (< 75 cm), got ${decoyRes.reps[0].romCm}",
            decoyRes.reps[0].romCm < 75f)

        // 2. If RF-DETR locks 100% onto a stationary floor plate (yielding 0 reps), pose-anchor fallback must rescue!
        val fallbackRes = PowerliftingAnalyzer.analyze(
            rawFrames = buildSideDeadliftFrames(injectDecoyCluster = false, breakPlateTrackCompletely = true),
            videoWidth = width,
            videoHeight = height,
            config = AnalysisConfig(selectedLift = LiftType.DEADLIFT, strictIpfJudgeMode = true)
        )
        assertEquals("Automatic pose-anchor fallback must rescue rep when plate track stalls on floor plate", 1, fallbackRes.reps.size)
        assertEquals(Verdict.GOOD_LIFT, fallbackRes.reps[0].verdict)
    }

    @Test
    fun squatTrueBottomOcclusionGuardAnd3DRerackRejectionAndContinuousEnvelope() {
        val width = 1080
        val height = 1920
        val dtUs = 50_000L
        val frames = mutableListOf<RawFrameData>()
        var idx = 0

        fun addSquatFrame(progress: Float, occludeBottom: Boolean = false, kneeOverrideDeg: Boolean = false) {
            val kneeYmm = 650f
            val hipYmm = 200f + 510f * progress // bottom = 710mm (below knee -> -8.5 deg)
            val hipXmm = -390f * progress
            val shYmm = hipYmm - 480f + 70f * progress
            val shXmm = hipXmm + 180f * progress
            val isTrueBottom = progress >= 0.78f
            val hipUnc = if (occludeBottom && isTrueBottom) 340f else 70f
            val kneeUnc = if (occludeBottom && isTrueBottom) 380f else 70f
            val ankXmm = if (kneeOverrideDeg) -220f else -30f

            val pose2d = PoseLandmarks(
                nose = Point2D(0.54f, 0.25f + 0.20f * progress),
                rightShoulder = Point2D(0.50f, 0.30f + 0.22f * progress),
                rightElbow = Point2D(0.47f, 0.38f + 0.22f * progress),
                rightWrist = Point2D(0.49f, 0.31f + 0.22f * progress),
                rightHip = Point2D(0.50f - 0.12f * progress, 0.48f + 0.22f * progress),
                rightKnee = Point2D(0.52f + 0.06f * progress, 0.67f),
                rightAnkle = Point2D(0.50f, 0.86f)
            )
            val pose3d = PoseLandmarks3D(
                rightShoulder = Point3D(shXmm, shYmm, 3000f, 70f),
                rightHip = Point3D(hipXmm, hipYmm, 3000f, hipUnc),
                rightKnee = Point3D(0f, kneeYmm, 3000f, kneeUnc),
                rightAnkle = Point3D(ankXmm, 1080f, 3000f, 65f),
                rightWrist = Point3D(shXmm - 20f, shYmm + 20f, 3000f, 80f)
            )
            frames += RawFrameData(timestampUs = idx++ * dtUs, pose = pose2d, pose3d = pose3d)
        }

        // Rep 1: true bottom occluded behind safety rail, but half-stood-up edges (progress=0.55) visible!
        repeat(10) { addSquatFrame(0f) }
        for (k in 1..14) addSquatFrame(k / 14f, occludeBottom = true)
        repeat(4) { addSquatFrame(1f, occludeBottom = true) }
        for (k in 1..14) addSquatFrame(1f - k / 14f, occludeBottom = true)
        repeat(10) { addSquatFrame(0f) }
        // Post-set rerack dip: bar dips slightly (progress=0.32 -> +52 deg thigh!) while stepping forward
        for (k in 1..10) addSquatFrame(0.32f * (k / 10f), kneeOverrideDeg = true)
        repeat(4) { addSquatFrame(0.32f, kneeOverrideDeg = true) }
        for (k in 1..10) addSquatFrame(0.32f * (1f - k / 10f), kneeOverrideDeg = true)
        repeat(10) { addSquatFrame(0f) }

        val res = PowerliftingAnalyzer.analyze(
            rawFrames = frames,
            videoWidth = width,
            videoHeight = height,
            config = AnalysisConfig(selectedLift = LiftType.SQUAT, strictIpfJudgeMode = true)
        )
        assertEquals("Standing rerack dip at +52 deg must be rejected even if one knee steps", 1, res.reps.size)
        assertNull("Occluded true bottom must NOT accept half-stood-up edge frames as high squat", res.reps[0].squatDepthDeg)
        assertEquals(Verdict.INSUFFICIENT_DATA, res.reps[0].verdict)

        // Also verify Pass 1A continuous envelope never punches holes during a 4-second supine YOLOX dropout
        val sparseTs = LongArray(20) { it * 330_000L }
        val lifter = NlfPinholeMath.DetectionBox(120f, 200f, 600f, 680f, 0.7f)
        val dets = List(20) { i -> if (i == 2 || i == 17) listOf(lifter) else emptyList() }
        val plan = NlfPinholeMath.buildSparseEnvelopePlan(sparseTs, dets, 720, 1280)
        assertNotNull("Mid-set 4s YOLOX dropout must still resolve locked envelope", plan.boxForTimestamp(3_000_000L))
        assertNull("Pre-walk-in timestamp outside margin stays null", plan.boxForTimestamp(0L))

        // All-empty YOLOX detections fall back safely to full-frame box instead of returning 0 poses
        val emptyPlan = NlfPinholeMath.buildSparseEnvelopePlan(sparseTs, List(20) { emptyList() }, 720, 1280)
        assertNotNull("All-empty Pass 1A must fall back to full-frame box", emptyPlan.boxForTimestamp(3_000_000L))

        // Close-up "press REC / press STOP" frames (> 2.2x median area) must NOT blow up the locked crop
        val distantLifter = NlfPinholeMath.DetectionBox(150f, 220f, 280f, 460f, 0.9f) // 130x240
        val closeupCamera = NlfPinholeMath.DetectionBox(0f, 0f, 404f, 718f, 0.95f)   // 404x718 (9.3x area!)
        val recStopDets = List(30) { i ->
            if (i < 3 || i >= 27) listOf(closeupCamera) else listOf(distantLifter)
        }
        val recStopLocked = NlfPinholeMath.buildLockedEnvelopeBoxes(recStopDets, 404, 720)
        val envBox = requireNotNull(recStopLocked[15])
        assertTrue("REC/STOP close-ups must not blow up envelope width (got ${envBox.width})", envBox.width < 200f)
        assertTrue("REC/STOP close-ups must not blow up envelope height (got ${envBox.height})", envBox.height < 350f)

        // Frame-0 static edge false positive (e.g. black weight tree on left edge) must NOT hijack
        // Pass 1A away from the real moving central lifter who appears from frame 2 onward!
        val staticEdgeDecoy = NlfPinholeMath.DetectionBox(25f, 385f, 88f, 495f, 0.85f)
        val multiTrackDets = List(25) { i ->
            if (i < 2) {
                listOf(staticEdgeDecoy)
            } else {
                val dy = if (i in 10..15) 90f else 0f
                val centralLifter = NlfPinholeMath.DetectionBox(130f, 190f + dy, 285f, 540f, 0.90f)
                listOf(staticEdgeDecoy, centralLifter)
            }
        }
        val multiLocked = NlfPinholeMath.buildLockedEnvelopeBoxes(multiTrackDets, 404, 720)
        val picked = requireNotNull(multiLocked[12])
        assertTrue("Multi-track Pass 1A must pick central moving lifter, not Frame-0 static edge decoy (got cx=${picked.cx})",
            picked.cx in 140f..260f && picked.width > 120f)
    }

    @Test
    fun squat3DHipShiftDetectsRightAndLeftOnFrontAndRearViewsCancelsRollAndIgnoresSideViews() {
        val width = 720
        val height = 1280
        val dtUs = 50_000L

        fun runFrontOrRearSquat(
            shiftTowardLeftMm: Float,
            rearView: Boolean = false,
            cameraRollDeg: Float = 0f,
            singleFrameSpikeMm: Float = 0f,
            yawDeg: Float = 0f,
            lang: AppLanguage = AppLanguage.EN
        ): com.liftlens.app.domain.model.SetAnalysisResult {
            val frames = mutableListOf<RawFrameData>()
            var idx = 0
            val sign = if (rearView) -1f else 1f
            val rollRad = Math.toRadians(cameraRollDeg.toDouble())
            val cosR = kotlin.math.cos(rollRad).toFloat()
            val sinR = kotlin.math.sin(rollRad).toFloat()
            val yawRad = Math.toRadians(yawDeg.toDouble())
            val cosY = kotlin.math.cos(yawRad).toFloat()
            val sinY = kotlin.math.sin(yawRad).toFloat()

            fun transformPt(localX: Float, localY: Float, localZ: Float): Point3D {
                // First yaw around Y (lifter orientation relative to camera), then roll in camera XY
                val yx = localX * cosY + localZ * sinY
                val yz = -localX * sinY + localZ * cosY + 2600f
                val rx = yx * cosR - localY * sinR
                val ry = yx * sinR + localY * cosR
                return Point3D(rx, ry, yz, 55f)
            }

            fun addFrame(progress: Float, spikeMm: Float = 0f) {
                // Pelvis moves down (+Y) and backward (toward +Z for front view, -Z for rear view)
                val hipY = 100f + 460f * progress // bottom = 560 > knee 500 -> below parallel (-8.6 deg)
                val hipBack = -240f * progress
                val kneeY = 500f
                val kneeFwd = 140f * progress
                val ankY = 920f
                val shY = hipY - 460f + 60f * progress
                val shBack = hipBack + 120f * progress

                // Anatomical lateral shift (+ = toward lifter's LEFT leg, - = toward RIGHT leg)
                // In local coords: +localX is anatomical LEFT when frontView (sign=+1), -localX when rearView (sign=-1)
                val shiftLat = (shiftTowardLeftMm * progress + spikeMm) * sign
                val zSign = sign // front view: forward is -Z; rear view: forward is +Z

                val lHip = transformPt(110f * sign + shiftLat, hipY, -hipBack * zSign)
                val rHip = transformPt(-110f * sign + shiftLat, hipY, -hipBack * zSign)
                val lSh = transformPt(185f * sign + shiftLat * 0.2f, shY, -shBack * zSign)
                val rSh = transformPt(-185f * sign + shiftLat * 0.2f, shY, -shBack * zSign)
                val lKn = transformPt(190f * sign + shiftLat * 0.3f, kneeY, -kneeFwd * zSign)
                val rKn = transformPt(-190f * sign + shiftLat * 0.3f, kneeY, -kneeFwd * zSign)
                val lAnk = transformPt(180f * sign, ankY, 0f)
                val rAnk = transformPt(-180f * sign, ankY, 0f)

                val p3 = PoseLandmarks3D(
                    leftShoulder = lSh, rightShoulder = rSh,
                    leftHip = lHip, rightHip = rHip,
                    leftKnee = lKn, rightKnee = rKn,
                    leftAnkle = lAnk, rightAnkle = rAnk,
                    leftWrist = lSh.copy(xMm = lSh.xMm + 90f * sign, yMm = lSh.yMm + 20f),
                    rightWrist = rSh.copy(xMm = rSh.xMm - 90f * sign, yMm = rSh.yMm + 20f)
                )
                fun to2(p: Point3D) = Point2D(
                    x = (0.5f + p.xMm / 1300f).coerceIn(0.05f, 0.95f),
                    y = (0.45f + p.yMm / 2100f).coerceIn(0.05f, 0.95f),
                    confidence = 0.95f
                )
                val p2 = PoseLandmarks(
                    nose = Point2D(0.5f, to2(lSh).y - 0.08f),
                    leftShoulder = to2(lSh), rightShoulder = to2(rSh),
                    leftHip = to2(lHip), rightHip = to2(rHip),
                    leftKnee = to2(lKn), rightKnee = to2(rKn),
                    leftAnkle = to2(lAnk), rightAnkle = to2(rAnk),
                    leftWrist = to2(p3.leftWrist!!), rightWrist = to2(p3.rightWrist!!)
                )
                frames += RawFrameData(timestampUs = idx++ * dtUs, pose = p2, pose3d = p3)
            }

            repeat(10) { addFrame(0f) }
            for (k in 1..16) addFrame(k / 16f)
            for (k in 0 until 6) addFrame(1f, spikeMm = if (k == 2) singleFrameSpikeMm else 0f)
            for (k in 1..16) addFrame(1f - k / 16f)
            repeat(10) { addFrame(0f) }

            return PowerliftingAnalyzer.analyze(
                rawFrames = frames,
                videoWidth = width,
                videoHeight = height,
                config = AnalysisConfig(selectedLift = LiftType.SQUAT, language = lang, strictIpfJudgeMode = true)
            )
        }

        // 1. Front view, -4.5 cm shift toward anatomical RIGHT leg (even with centered bar!)
        val frontRight = runFrontOrRearSquat(shiftTowardLeftMm = -45f, rearView = false, lang = AppLanguage.RU)
        assertEquals(1, frontRight.reps.size)
        val frRep = frontRight.reps[0]
        assertNotNull("Front squat must report 3D hip shift", frRep.squatHipShiftCm)
        assertTrue("Expected right-leg shift <= -3.5 cm, got ${frRep.squatHipShiftCm}", frRep.squatHipShiftCm!! <= -3.5f)
        assertEquals(Verdict.BORDERLINE, frRep.verdict)
        assertTrue("RU report must flag right-leg hip shift: ${frontRight.reportText}",
            frontRight.reportText.contains("к правой ноге"))
        assertTrue("Symmetrical bar highlight must be suppressed when hip shift is detected: ${frRep.highlights}",
            frRep.highlights.none { it.contains("симметрич", ignoreCase = true) })

        // 2. Rear view, SAME anatomical RIGHT leg shift (-4.5 cm, opposite screen X!) -> SAME negative sign!
        val rearRight = runFrontOrRearSquat(shiftTowardLeftMm = -45f, rearView = true, lang = AppLanguage.EN)
        assertEquals(1, rearRight.reps.size)
        val rrRep = rearRight.reps[0]
        assertNotNull("Rear squat must also report 3D hip shift", rrRep.squatHipShiftCm)
        assertTrue("Rear view right-leg shift must stay negative (<= -3.5 cm), got ${rrRep.squatHipShiftCm}",
            rrRep.squatHipShiftCm!! <= -3.5f)
        assertEquals(Verdict.BORDERLINE, rrRep.verdict)
        assertTrue("EN report must flag right leg on rear view too: ${rearRight.reportText}",
            rearRight.reportText.contains("toward right leg"))

        // 3. Front view, +4.8 cm shift toward anatomical LEFT leg -> positive sign + left-leg warning
        val frontLeft = runFrontOrRearSquat(shiftTowardLeftMm = +48f, rearView = false, lang = AppLanguage.DE)
        assertEquals(1, frontLeft.reps.size)
        val flRep = frontLeft.reps[0]
        assertTrue("Expected left-leg shift >= +3.8 cm, got ${flRep.squatHipShiftCm}", (flRep.squatHipShiftCm ?: 0f) >= 3.8f)
        assertEquals(Verdict.BORDERLINE, flRep.verdict)
        assertTrue("DE report must flag left leg: ${frontLeft.reportText}",
            frontLeft.reportText.contains("linkes Bein"))

        // 4. Symmetric squat filmed on a 4-degree rolled tripod -> floor roll cancellation keeps shift ~0 cm -> GOOD_LIFT!
        val rolledClean = runFrontOrRearSquat(shiftTowardLeftMm = 0f, cameraRollDeg = 4.0f)
        assertEquals(1, rolledClean.reps.size)
        assertNotNull(rolledClean.reps[0].squatHipShiftCm)
        assertTrue("4-deg camera roll must be cancelled (< 1.5 cm), got ${rolledClean.reps[0].squatHipShiftCm}",
            kotlin.math.abs(rolledClean.reps[0].squatHipShiftCm!!) < 1.5f)
        assertEquals(Verdict.GOOD_LIFT, rolledClean.reps[0].verdict)

        // 5. Symmetric squat with a single-frame 90 mm glitch spike -> suppressed by median-3 + sustained guard!
        val singleSpike = runFrontOrRearSquat(shiftTowardLeftMm = 0f, singleFrameSpikeMm = -90f)
        assertEquals(1, singleSpike.reps.size)
        assertTrue("Single-frame spike must not trigger hip shift (got ${singleSpike.reps[0].squatHipShiftCm})",
            kotlin.math.abs(singleSpike.reps[0].squatHipShiftCm ?: 0f) < 1.5f)
        assertEquals(Verdict.GOOD_LIFT, singleSpike.reps[0].verdict)

        // 6. Oblique 3/4 squat (40-deg yaw => |latX| ~ 0.77 < 0.90) -> squatHipShiftCm must be null!
        val oblique = runFrontOrRearSquat(shiftTowardLeftMm = -50f, yawDeg = 40f)
        assertEquals(1, oblique.reps.size)
        assertNull("Oblique 3/4 view must NOT report monocular Z-contaminated hip shift", oblique.reps[0].squatHipShiftCm)
    }
}
