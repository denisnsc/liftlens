package com.liftlens.app.domain.biomechanics

import com.liftlens.app.domain.biomechanics.bench.BenchAnalyzer
import com.liftlens.app.domain.biomechanics.common.BiomechanicsCommon
import com.liftlens.app.domain.biomechanics.common.FrameAngles
import com.liftlens.app.domain.biomechanics.deadlift.DeadliftAnalyzer
import com.liftlens.app.domain.biomechanics.squat.SquatAnalyzer
import com.liftlens.app.domain.localization.JvmXmlTextProvider
import com.liftlens.app.domain.localization.TextProvider
import com.liftlens.app.domain.model.AnalysisConfig
import com.liftlens.app.domain.model.AnalyzedFrame
import com.liftlens.app.domain.model.BodySide
import com.liftlens.app.domain.model.CameraView
import com.liftlens.app.domain.model.LiftType
import com.liftlens.app.domain.model.MovementPhase
import com.liftlens.app.domain.model.Point2D
import com.liftlens.app.domain.model.PoseLandmarks
import com.liftlens.app.domain.model.PoseLandmarks3D
import com.liftlens.app.domain.model.RawFrameData
import com.liftlens.app.domain.model.RepMetrics
import com.liftlens.app.domain.model.SetAnalysisResult
import com.liftlens.app.domain.model.Verdict
import kotlin.math.abs
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sqrt

/**
 * Slim top-level biomechanics coordinator that delegates lift-specific analysis to
 * [SquatAnalyzer], [BenchAnalyzer], and [DeadliftAnalyzer] with shared helpers in [BiomechanicsCommon].
 */
object PowerliftingAnalyzer {

    const val MAX_BAR_GAP_US = BiomechanicsCommon.MAX_BAR_GAP_US
    const val MAX_VEL_WINDOW_US = BiomechanicsCommon.MAX_VEL_WINDOW_US
    const val MAX_IN_REP_KNEE_GAP_US = SquatAnalyzer.MAX_IN_REP_KNEE_GAP_US
    const val SQUAT_BOTTOM_WINDOW_HALF_US = SquatAnalyzer.BOTTOM_WINDOW_HALF_US
    const val MIN_OBSERVED_DEPTH_SAMPLES = SquatAnalyzer.MIN_OBSERVED_DEPTH_SAMPLES

    fun analyze(
        rawFrames: List<RawFrameData>,
        videoWidth: Int,
        videoHeight: Int,
        config: AnalysisConfig = AnalysisConfig(),
        texts: TextProvider = JvmXmlTextProvider.forLanguage(config.language)
    ): SetAnalysisResult {
        val safeWidth = videoWidth.coerceAtLeast(1)
        val safeHeight = videoHeight.coerceAtLeast(1)
        val aspectRatio = safeWidth.toFloat() / safeHeight.toFloat()

        if (rawFrames.isEmpty()) {
            return SetAnalysisResult(
                detectedLift = if (config.selectedLift == LiftType.AUTO) LiftType.SQUAT else config.selectedLift,
                facingRight = true,
                activeSide = BodySide.RIGHT,
                cameraView = CameraView.PROFILE,
                videoWidth = safeWidth,
                videoHeight = safeHeight,
                durationSec = 0f,
                cmPerNormY = config.lifterHeightCm / 0.72f,
                frames = emptyList(),
                reps = emptyList(),
                overallVerdict = Verdict.INSUFFICIENT_DATA,
                reportText = texts.get("report_empty_frames")
            )
        }

        val n = rawFrames.size
        val timestampsUs = LongArray(n) { rawFrames[it].timestampUs }
        val durationSec = ((timestampsUs.last() - timestampsUs.first()).coerceAtLeast(0L)) / 1_000_000f

        // 1. Center-weighted subject lock: reject stray frames where single-pose jumped onto a spotter
        val subjectPoses = BiomechanicsCommon.filterSubjectOutliers(rawFrames.map { it.pose })
        val rawSubjectPoses3d = List(n) { i ->
            if (subjectPoses[i] != null) rawFrames[i].pose3d else null
        }
        val has3DPoses = rawSubjectPoses3d.any { it != null }

        // 2. Baseline timestamp-bounded pose smoothing (both 2D and native 3D when available)
        val baseSmoothedPoses = SignalSmoothing.smoothPoseSequenceByTime(
            poses = subjectPoses,
            timestampsUs = timestampsUs,
            radius = 2,
            maxGapUs = 220_000L
        )
        val smoothedPoses3d = if (has3DPoses) {
            SignalSmoothing.smoothPose3DSequenceByTime(
                poses3d = rawSubjectPoses3d,
                timestampsUs = timestampsUs,
                radius = 2,
                maxGapUs = 220_000L
            )
        } else emptyList()

        // 3. Orientation & lift classification (uses 60°-margin native 3D torso orientation when available)
        val orientation = LiftClassifier.detectOrientation(baseSmoothedPoses, aspectRatio)
        val activeSide = orientation.activeSide
        val facingRight = orientation.facingRight
        val cameraView = orientation.cameraView
        val isFrontOrOblique = cameraView != CameraView.PROFILE
        val isFrontBench = cameraView == CameraView.FRONT

        val detectedLift = if (config.selectedLift == LiftType.AUTO) {
            LiftClassifier.classifyLift(baseSmoothedPoses, activeSide, aspectRatio, smoothedPoses3d)
        } else {
            config.selectedLift
        }
        val effectiveBilateralAnchor = if (detectedLift == LiftType.BENCH) isFrontBench else isFrontOrOblique

        // Lift-specific kinematic stabilization (Bench grip-anchor outlier rejection & smoother arms)
        val effectiveSubjectPoses = if (detectedLift == LiftType.BENCH) {
            BenchAnalyzer.stabilizePoses(subjectPoses, isFrontBench)
        } else {
            subjectPoses
        }
        val effectiveSmoothedPoses = if (detectedLift == LiftType.BENCH) {
            SignalSmoothing.smoothPoseSequenceByTime(
                poses = effectiveSubjectPoses,
                timestampsUs = timestampsUs,
                radius = 3,
                maxGapUs = 320_000L
            )
        } else {
            baseSmoothedPoses
        }

        // Prefer true camera-calibrated metric 3D bone scale when NLF-L 3D poses exist
        val cmPerNormY = (if (has3DPoses) {
            Geometry3DUtils.estimateCmPerNormYFrom3D(effectiveSmoothedPoses, smoothedPoses3d, aspectRatio)
        } else null) ?: BiomechanicsCommon.estimateCmPerNormY(effectiveSmoothedPoses, aspectRatio, config.lifterHeightCm)
        val calibratedFemurNormY = (config.lifterHeightCm * 0.245f) / cmPerNormY

        // 4. Bar trajectory & validity-preserving velocity
        val stableBenchCenterX = if (detectedLift == LiftType.BENCH && isFrontBench) {
            BenchAnalyzer.estimateStableCenterX(effectiveSubjectPoses)
        } else null
        val benchGripOffsetNormY = if (detectedLift == LiftType.BENCH) {
            BenchAnalyzer.estimateGripOffsetNormY(effectiveSubjectPoses, aspectRatio)
        } else 0f

        // Dedicated barbell plate detector (RF-DETR) overrides occluded pose wrists on side/3-4
        // Bench and Deadlift views. NEVER enable it on FRONT views (two symmetric plates sit at
        // opposite frame edges while wrists/shoulders are fully unoccluded) or on SQUAT (where
        // shoulders sit at exact body depth z_body without foreground-plate parallax or rack-plate
        // teleports). Gate detections against the lifter's pose and strip stationary floor/rack
        // decoy clusters and single-frame teleports before trusting the plate track.
        fun isPlateNearLifter(plate: Point2D, pose: PoseLandmarks): Boolean {
            val pts = listOfNotNull(
                pose.leftShoulder, pose.rightShoulder, pose.leftElbow, pose.rightElbow,
                pose.leftWrist, pose.rightWrist, pose.leftHip, pose.rightHip,
                pose.leftKnee, pose.rightKnee, pose.leftAnkle, pose.rightAnkle
            )
            if (pts.isEmpty()) return false
            // Metric half-barbell horizontal allowance (~110 cm from body edge to foreground plate sleeve),
            // corrected for portrait vs landscape aspect ratio so 3/4 portrait deadlifts/benches don't
            // clip the foreground plate at upright lockout when the lifter's body bbox narrows.
            val marginX = ((110f / cmPerNormY) / aspectRatio).coerceIn(0.22f, 0.45f)
            val minX = pts.minOf { it.x } - marginX
            val maxX = pts.maxOf { it.x } + marginX
            val minY = pts.minOf { it.y } - 0.25f
            val maxY = pts.maxOf { it.y } + 0.15f
            return plate.x in minX..maxX && plate.y in minY..maxY
        }

        val allowDedicatedPlateDetector = cameraView != CameraView.FRONT && detectedLift != LiftType.SQUAT
        val rawGatedPlatePoints = if (allowDedicatedPlateDetector) {
            List(n) { i ->
                val rawFrame = rawFrames[i]
                val pose = effectiveSubjectPoses[i]
                val plate = rawFrame.refinedBarPoint
                if (pose != null && plate != null && rawFrame.barConfidence >= 0.45f && isPlateNearLifter(plate, pose)) {
                    plate
                } else null
            }
        } else {
            List(n) { null }
        }
        val gatedPlatePoints = if (allowDedicatedPlateDetector) {
            sanitizePlateTrack(rawGatedPlatePoints, timestampsUs)
        } else rawGatedPlatePoints

        val validPoseFrames = effectiveSubjectPoses.count { it != null }.coerceAtLeast(1)
        val dedicatedPlateFrames = gatedPlatePoints.count { it != null }
        val useDedicatedPlateDetector = allowDedicatedPlateDetector &&
            dedicatedPlateFrames >= 10 &&
            (dedicatedPlateFrames.toFloat() / validPoseFrames.toFloat()) >= 0.35f

        val plateDepthScale = if (has3DPoses) {
            Geometry3DUtils.estimateForegroundPlateScale(smoothedPoses3d, cameraView)
        } else 1f

        class TrajectoryAttempt(
            val usedPlates: Boolean,
            val barCmPerNormY: Float,
            val smoothedBarPoints: List<Point2D?>,
            val velSeries: SignalSmoothing.ValidatedSeries,
            val validSegments: List<RepSegmenter.RawRepSegment>
        )

        fun buildAndSegment(usePlates: Boolean): TrajectoryAttempt {
            val effectiveBarCmPerNormY = if (usePlates) cmPerNormY * plateDepthScale else cmPerNormY
            val rawBarPoints = List(n) { i ->
                if (usePlates) {
                    // Keep a single consistent coordinate source (plate center); short dropouts
                    // are cleanly interpolated by SignalSmoothing instead of teleporting to wrists.
                    gatedPlatePoints[i]
                } else {
                    val poseAnchor = deriveBarAnchor(effectiveSubjectPoses[i], detectedLift, activeSide, effectiveBilateralAnchor, stableBenchCenterX, benchGripOffsetNormY)
                    // Only blend local BarRefiner refinements (barConfidence < 0.45); sporadic RF-DETR plate
                    // detections (barConfidence >= 0.45) sit at the outer plate sleeve and would teleport the bar.
                    val refined = if (effectiveSubjectPoses[i] != null && rawFrames[i].barConfidence < 0.45f) {
                        rawFrames[i].refinedBarPoint
                    } else null
                    if (refined != null && poseAnchor != null && cameraView == CameraView.PROFILE) {
                        val dist = GeometryUtils.distanceNormY(refined, poseAnchor, aspectRatio)
                        if (dist <= 0.045f) refined else poseAnchor
                    } else {
                        poseAnchor ?: refined
                    }
                }
            }
            val smoothedPts = SignalSmoothing.smoothPointsByTime(
                points = rawBarPoints,
                timestampsUs = timestampsUs,
                radius = 2,
                maxGapUs = MAX_BAR_GAP_US
            )

            val barX = FloatArray(n) { Float.NaN }
            val barY = FloatArray(n) { Float.NaN }
            val validMask = BooleanArray(n)
            for (i in 0 until n) {
                val pt = smoothedPts[i]
                if (pt != null && pt.x.isFinite() && pt.y.isFinite()) {
                    barX[i] = pt.x
                    barY[i] = pt.y
                    validMask[i] = true
                }
            }

            val smoothBarYSeries = SignalSmoothing.smoothFloatSeriesWithValidity(
                values = barY,
                validMask = validMask,
                timestampsUs = timestampsUs,
                radius = 2,
                maxNeighborSpanUs = MAX_BAR_GAP_US
            )

            val vel = SignalSmoothing.computeUpwardVelocityWithValidity(
                ySeries = smoothBarYSeries.values,
                validMask = smoothBarYSeries.valid,
                timestampsUs = timestampsUs,
                cmPerNormY = effectiveBarCmPerNormY,
                maxWindowUs = MAX_VEL_WINDOW_US
            )

            val segBarY = FloatArray(n) { i -> if (smoothBarYSeries.valid[i]) smoothBarYSeries.values[i] else 0f }
            val segBarX = FloatArray(n) { i -> if (validMask[i]) barX[i] else 0.5f }

            val minRomCm = when (detectedLift) {
                LiftType.BENCH -> if (isFrontBench) 11f else 15f
                LiftType.SQUAT -> 26f
                LiftType.DEADLIFT, LiftType.AUTO -> 24f
            }
            val minRomNormY = (minRomCm / effectiveBarCmPerNormY).coerceIn(0.042f, 0.28f)
            val maxHorizSpanNormY = (38f / effectiveBarCmPerNormY).coerceIn(0.08f, 0.25f)
            val rawSegments = RepSegmenter.segmentReps(
                liftType = detectedLift,
                barY = segBarY,
                barX = segBarX,
                timestampsUs = timestampsUs,
                validMask = smoothBarYSeries.valid,
                minRomNormY = minRomNormY,
                maxHorizSpanNormY = maxHorizSpanNormY,
                aspectRatio = aspectRatio
            )

            val validSegs = rawSegments.filter { seg ->
                // Reject phantom reps dominated by missing bar tracking (>45% dropouts)
                var validBarInRep = 0
                val repLen = (seg.endIdx - seg.startIdx + 1).coerceAtLeast(1)
                for (k in seg.startIdx..seg.endIdx) {
                    if (smoothedPts[k] != null) validBarInRep++
                }
                if (validBarInRep.toFloat() / repLen.toFloat() < 0.55f) return@filter false

                when (detectedLift) {
                    LiftType.DEADLIFT -> DeadliftAnalyzer.isValidRepSegment(
                        seg, effectiveSmoothedPoses, activeSide, aspectRatio, smoothedPoses3d, usePlates
                    )
                    LiftType.BENCH -> BenchAnalyzer.isValidRepSegment(seg, effectiveSmoothedPoses, timestampsUs, activeSide)
                    LiftType.SQUAT, LiftType.AUTO -> SquatAnalyzer.isValidRepSegment(seg, effectiveSmoothedPoses, timestampsUs, activeSide, aspectRatio, smoothedPoses3d)
                }
            }

            return TrajectoryAttempt(
                usedPlates = usePlates,
                barCmPerNormY = effectiveBarCmPerNormY,
                smoothedBarPoints = smoothedPts,
                velSeries = vel,
                validSegments = validSegs
            )
        }

        // Primary trajectory + automatic pose-anchor fallback so a broken/occluded plate track can
        // never zero out reps when NLF's 3D skeleton clearly tracked the lift.
        val primaryAttempt = buildAndSegment(useDedicatedPlateDetector)
        val chosenAttempt = if (useDedicatedPlateDetector && primaryAttempt.validSegments.isEmpty()) {
            val poseFallback = buildAndSegment(usePlates = false)
            if (poseFallback.validSegments.isNotEmpty()) poseFallback else primaryAttempt
        } else {
            primaryAttempt
        }

        val barCmPerNormY = chosenAttempt.barCmPerNormY
        val smoothedBarPoints = chosenAttempt.smoothedBarPoints
        val velSeries = chosenAttempt.velSeries

        val frameRepNumbers = arrayOfNulls<Int>(n)
        val framePhases = Array(n) { MovementPhase.IDLE }
        val frameRefX = FloatArray(n) { idx -> smoothedBarPoints[idx]?.x ?: 0.5f }
        val frameInstantVerdicts = arrayOfNulls<Verdict>(n)
        val repMetricsList = mutableListOf<RepMetrics>()

        for (seg in chosenAttempt.validSegments) {
            val assignedNumber = repMetricsList.size + 1
            val numberedSeg = seg.copy(repNumber = assignedNumber)
            val common = BiomechanicsCommon.computeRepCommonStats(
                liftType = detectedLift,
                seg = numberedSeg,
                barPoints = smoothedBarPoints,
                timestampsUs = timestampsUs,
                velSeries = velSeries,
                facingRight = facingRight,
                aspectRatio = aspectRatio,
                cmPerNormY = barCmPerNormY
            )

            val repMetrics = when (detectedLift) {
                LiftType.SQUAT, LiftType.AUTO -> SquatAnalyzer.evaluateRep(
                    numberedSeg, effectiveSubjectPoses, effectiveSmoothedPoses, timestampsUs,
                    activeSide, cameraView, aspectRatio, calibratedFemurNormY, common,
                    config.strictIpfJudgeMode, texts,
                    rawPoses3d = rawSubjectPoses3d,
                    smoothedPoses3d = smoothedPoses3d,
                    barPoints = smoothedBarPoints
                )
                LiftType.BENCH -> BenchAnalyzer.evaluateRep(
                    numberedSeg, effectiveSmoothedPoses, smoothedBarPoints,
                    activeSide, cameraView, aspectRatio, cmPerNormY, common,
                    config.strictIpfJudgeMode, texts,
                    poses3d = smoothedPoses3d,
                    rawPoses3d = rawSubjectPoses3d
                )
                LiftType.DEADLIFT -> DeadliftAnalyzer.evaluateRep(
                    numberedSeg, effectiveSmoothedPoses, smoothedBarPoints, velSeries,
                    activeSide, facingRight, aspectRatio, barCmPerNormY, common,
                    config.strictIpfJudgeMode, texts,
                    poses3d = smoothedPoses3d,
                    cameraView = cameraView
                )
            }
            repMetricsList += repMetrics

            val refX = smoothedBarPoints[numberedSeg.startIdx]?.x
                ?: smoothedBarPoints[numberedSeg.turnaroundIdx]?.x
                ?: 0.5f

            for (i in numberedSeg.startIdx..numberedSeg.endIdx) {
                frameRepNumbers[i] = assignedNumber
                frameRefX[i] = refX
                framePhases[i] = when (detectedLift) {
                    LiftType.DEADLIFT -> when {
                        i < numberedSeg.pauseStartIdx -> MovementPhase.CONCENTRIC
                        i in numberedSeg.pauseStartIdx..numberedSeg.pauseEndIdx -> MovementPhase.LOCKOUT
                        else -> MovementPhase.ECCENTRIC
                    }
                    else -> when {
                        i < numberedSeg.pauseStartIdx -> MovementPhase.ECCENTRIC
                        i in numberedSeg.pauseStartIdx..numberedSeg.pauseEndIdx -> MovementPhase.BOTTOM_PAUSE
                        else -> MovementPhase.CONCENTRIC
                    }
                }
            }

            val highlightStart = max(numberedSeg.startIdx, numberedSeg.turnaroundIdx - 5)
            val highlightEnd = min(numberedSeg.endIdx, numberedSeg.endIdx)
            for (i in highlightStart..highlightEnd) {
                frameInstantVerdicts[i] = repMetrics.verdict
            }
        }

        val analyzedFrames = List(n) { i ->
            val pose = effectiveSmoothedPoses[i]
            val pose3d = smoothedPoses3d.getOrNull(i)
            val bar = smoothedBarPoints[i]
            val angles = computeFrameAngles(pose, pose3d, detectedLift, activeSide, cameraView, aspectRatio, calibratedFemurNormY)
            val driftCm = if (bar != null) {
                GeometryUtils.signedForwardDriftNormY(bar.x, frameRefX[i], facingRight, aspectRatio) * barCmPerNormY
            } else 0f

            AnalyzedFrame(
                timestampUs = timestampsUs[i],
                pose = pose,
                barPoint = bar,
                phase = framePhases[i],
                repNumber = frameRepNumbers[i],
                velocityMps = if (velSeries.valid[i]) velSeries.values[i] else null,
                primaryAngleDeg = angles.primaryAngleDeg,
                secondaryAngleDeg = angles.secondaryAngleDeg,
                kneeAngleDeg = angles.kneeAngleDeg,
                barDriftCm = driftCm,
                instantVerdict = frameInstantVerdicts[i],
                pose3d = pose3d,
                ipfSurfaceDepthCm = angles.ipfSurfaceDepthCm,
                is3D = pose3d != null
            )
        }

        val overallVerdict = BiomechanicsCommon.computeOverallVerdict(repMetricsList)
        val reportText = TechniqueReportGenerator.generate(
            liftType = detectedLift,
            reps = repMetricsList,
            overallVerdict = overallVerdict,
            config = config,
            texts = texts
        )

        return SetAnalysisResult(
            detectedLift = detectedLift,
            facingRight = facingRight,
            activeSide = activeSide,
            cameraView = cameraView,
            videoWidth = safeWidth,
            videoHeight = safeHeight,
            durationSec = durationSec,
            cmPerNormY = cmPerNormY,
            frames = analyzedFrames,
            reps = repMetricsList,
            overallVerdict = overallVerdict,
            reportText = reportText,
            used3DMetrics = has3DPoses
        )
    }

    internal fun computeOverallVerdict(reps: List<RepMetrics>): Verdict =
        BiomechanicsCommon.computeOverallVerdict(reps)

    internal fun filterSubjectOutliers(poses: List<PoseLandmarks?>): List<PoseLandmarks?> =
        BiomechanicsCommon.filterSubjectOutliers(poses)

    fun deriveBarAnchor(
        pose: PoseLandmarks?,
        liftType: LiftType,
        side: BodySide,
        isFrontOrOblique: Boolean = false,
        stableBenchCenterX: Float? = null,
        gripOffsetNormY: Float = 0f
    ): Point2D? {
        if (pose == null) return null
        return when (liftType) {
            LiftType.SQUAT, LiftType.AUTO -> SquatAnalyzer.deriveBarAnchor(pose, side, isFrontOrOblique)
            LiftType.BENCH -> BenchAnalyzer.deriveBarAnchor(pose, side, isFrontOrOblique, stableBenchCenterX, gripOffsetNormY)
            LiftType.DEADLIFT -> DeadliftAnalyzer.deriveBarAnchor(pose, side, isFrontOrOblique)
        }
    }

    /**
     * Clip-level barbell plate sanitizer:
     * 1. When RF-DETR jumps between a moving barbell plate and a stationary floor/rack decoy plate
     *    (bimodal X distribution or >= 2 large X teleports), keeps ONLY the spatially coherent
     *    cluster with real vertical lift motion (strongly penalizing stationary decoys).
     * 2. Drops residual single-frame teleport spikes (> 0.16 norm jump within 350 ms).
     */
    internal fun sanitizePlateTrack(
        plates: List<Point2D?>,
        timestampsUs: LongArray
    ): List<Point2D?> {
        val validPts = plates.filterNotNull()
        if (validPts.size < 10) return plates

        val xs = validPts.map { it.x }.sorted()
        val spreadX = xs.last() - xs.first()

        var teleportCount = 0
        var prevPt: Point2D? = null
        var prevTs = -1L
        for (i in plates.indices) {
            val pt = plates[i] ?: continue
            if (prevPt != null && (timestampsUs[i] - prevTs) <= 400_000L && abs(pt.x - prevPt.x) > 0.16f) {
                teleportCount++
            }
            prevPt = pt
            prevTs = timestampsUs[i]
        }

        var filtered: List<Point2D?> = plates
        if (spreadX >= 0.22f) {
            val binPts = Array(10) { mutableListOf<Point2D>() }
            for (pt in validPts) {
                val b = (pt.x * 10f).toInt().coerceIn(0, 9)
                binPts[b] += pt
            }
            val popThresh = max(4, (validPts.size * 0.06f).toInt())
            val firstPop = binPts.indexOfFirst { it.size >= popThresh }
            val lastPop = binPts.indexOfLast { it.size >= popThresh }
            val hasBimodalValley = firstPop >= 0 && lastPop - firstPop >= 2 &&
                ((firstPop + 1) until lastPop).any { binPts[it].size <= (validPts.size * 0.03f).toInt() }

            if (hasBimodalValley || teleportCount >= 2) {
                var bestCenterX = 0.5f
                var bestScore = -1f
                for (b in 0..9) {
                    val cluster = mutableListOf<Point2D>()
                    for (k in max(0, b - 1)..min(9, b + 1)) {
                        cluster += binPts[k]
                    }
                    if (cluster.size < max(6, (validPts.size * 0.15f).toInt())) continue
                    val ys = cluster.map { it.y }.sorted()
                    val lo = (ys.size * 0.05f).toInt().coerceIn(0, ys.lastIndex)
                    val hi = (ys.size * 0.95f).toInt().coerceIn(0, ys.lastIndex)
                    val vertRange = (ys[hi] - ys[lo]).coerceAtLeast(0f)
                    // Stationary floor/rack plates have near-zero vertical range (< 0.045)
                    val motionWeight = if (vertRange < 0.045f) 0.08f else 1.0f
                    val score = (vertRange + 0.01f) * motionWeight * sqrt(cluster.size.toDouble()).toFloat()
                    if (score > bestScore) {
                        bestScore = score
                        bestCenterX = cluster.map { it.x }.average().toFloat()
                    }
                }
                if (bestScore > 0f) {
                    filtered = List(plates.size) { i ->
                        val pt = plates[i]
                        if (pt != null && abs(pt.x - bestCenterX) <= 0.18f) pt else null
                    }
                }
            }
        }

        // Second pass: drop isolated single-frame teleport outliers relative to recent valid points
        val out = arrayOfNulls<Point2D>(filtered.size)
        val recentX = ArrayDeque<Float>(4)
        val recentY = ArrayDeque<Float>(4)
        var lastAcceptedTs = -1L
        for (i in filtered.indices) {
            val pt = filtered[i] ?: continue
            val ts = timestampsUs[i]
            if (recentX.isNotEmpty() && lastAcceptedTs >= 0L && (ts - lastAcceptedTs) <= 350_000L) {
                val mx = recentX.sorted()[recentX.size / 2]
                val my = recentY.sorted()[recentY.size / 2]
                val jump = hypot((pt.x - mx).toDouble(), (pt.y - my).toDouble()).toFloat()
                if (jump > 0.16f) continue
            }
            out[i] = pt
            lastAcceptedTs = ts
            if (recentX.size >= 3) {
                recentX.removeFirst()
                recentY.removeFirst()
            }
            recentX.addLast(pt.x)
            recentY.addLast(pt.y)
        }
        return out.toList()
    }

    private fun computeFrameAngles(
        pose: PoseLandmarks?,
        pose3d: PoseLandmarks3D?,
        liftType: LiftType,
        side: BodySide,
        cameraView: CameraView,
        aspectRatio: Float,
        calibratedFemurNormY: Float
    ): FrameAngles {
        if (pose == null) return FrameAngles(null, null, null)
        return when (liftType) {
            LiftType.SQUAT, LiftType.AUTO -> SquatAnalyzer.computeFrameAngles(pose, side, cameraView, aspectRatio, calibratedFemurNormY, pose3d)
            LiftType.BENCH -> BenchAnalyzer.computeFrameAngles(pose, side, aspectRatio, pose3d, cameraView)
            LiftType.DEADLIFT -> DeadliftAnalyzer.computeFrameAngles(pose, side, aspectRatio, pose3d)
        }
    }

    fun formatSignedDeg(deg: Float): String = BiomechanicsCommon.formatSignedDeg(deg)
}
