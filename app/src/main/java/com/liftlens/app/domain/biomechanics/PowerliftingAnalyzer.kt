package com.liftlens.app.domain.biomechanics

import com.liftlens.app.domain.model.AnalysisConfig
import com.liftlens.app.domain.model.AnalyzedFrame
import com.liftlens.app.domain.model.AppLanguage
import com.liftlens.app.domain.model.BodySide
import com.liftlens.app.domain.model.CameraView
import com.liftlens.app.domain.model.LiftType
import com.liftlens.app.domain.model.MovementPhase
import com.liftlens.app.domain.model.Point2D
import com.liftlens.app.domain.model.PoseLandmarks
import com.liftlens.app.domain.model.RawFrameData
import com.liftlens.app.domain.model.RepMetrics
import com.liftlens.app.domain.model.SetAnalysisResult
import com.liftlens.app.domain.model.Verdict
import java.util.Locale
import kotlin.math.abs
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.min

/**
 * Core offline powerlifting biomechanics analyzer for Squat, Bench Press, and Deadlift.
 * Supports single-rep and multi-rep videos across profile, 3/4, and front camera angles,
 * with localized EN / DE / RU technique feedback.
 *
 * Key timing windows & tolerances:
 * - Bar gap interpolation: <= 200ms (timestamp-bounded; longer dropouts remain invalid).
 * - Velocity differentiation span: <= 350ms contiguous valid window (no spikes after reacquisition).
 * - In-rep knee interpolation: <= 250ms strictly inside [rep.startIdx..rep.endIdx], same side only.
 * - Squat bottom window: +/- 300ms around turnaround, requiring >= 2 directly observed hip-knee
 *   pairs and 3-sample moving median filtering to reject isolated single-frame outliers.
 */
object PowerliftingAnalyzer {

    const val MAX_BAR_GAP_US = 200_000L
    const val MAX_VEL_WINDOW_US = 350_000L
    const val MAX_IN_REP_KNEE_GAP_US = 250_000L
    const val SQUAT_BOTTOM_WINDOW_HALF_US = 300_000L
    const val MIN_OBSERVED_DEPTH_SAMPLES = 2

    fun analyze(
        rawFrames: List<RawFrameData>,
        videoWidth: Int,
        videoHeight: Int,
        config: AnalysisConfig = AnalysisConfig()
    ): SetAnalysisResult {
        val safeWidth = videoWidth.coerceAtLeast(1)
        val safeHeight = videoHeight.coerceAtLeast(1)
        val aspectRatio = safeWidth.toFloat() / safeHeight.toFloat()
        val lang = config.language

        if (rawFrames.isEmpty()) {
            val emptyMsg = when (lang) {
                AppLanguage.EN -> "Could not detect frames in this video. Try a side or 3/4-angle clip."
                AppLanguage.DE -> "Es konnten keine Frames erkannt werden. Probiere ein Video aus Seiten- oder 3/4-Perspektive."
                AppLanguage.RU -> "Не удалось распознать кадры видео. Попробуй другое видео в профиль или под углом 3/4."
            }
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
                reportText = emptyMsg
            )
        }

        val n = rawFrames.size
        val timestampsUs = LongArray(n) { rawFrames[it].timestampUs }
        val durationSec = ((timestampsUs.last() - timestampsUs.first()).coerceAtLeast(0L)) / 1_000_000f

        // 1. Center-weighted subject lock: reject stray frames where single-pose jumped onto a spotter
        val rawPoses = rawFrames.map { it.pose }
        val subjectPoses = filterSubjectOutliers(rawPoses)

        // 2. Smooth poses using a short timestamp-bounded gap limit (never bridges across reps)
        val smoothedPoses = SignalSmoothing.smoothPoseSequenceByTime(
            poses = subjectPoses,
            timestampsUs = timestampsUs,
            radius = 2,
            maxGapUs = 220_000L
        )

        // 3. Orientation & Lift classification
        val orientation = LiftClassifier.detectOrientation(smoothedPoses, aspectRatio)
        val activeSide = orientation.activeSide
        val facingRight = orientation.facingRight
        val cameraView = orientation.cameraView
        val isFrontOrOblique = cameraView != CameraView.PROFILE

        val detectedLift = if (config.selectedLift == LiftType.AUTO) {
            LiftClassifier.classifyLift(smoothedPoses, activeSide, aspectRatio)
        } else {
            config.selectedLift
        }

        val cmPerNormY = estimateCmPerNormY(smoothedPoses, activeSide, aspectRatio, config.lifterHeightCm)
        val calibratedFemurNormY = (config.lifterHeightCm * 0.245f) / cmPerNormY

        // 4. Build bar trajectory with timestamp-bounded gap interpolation (no hold-last-value distortion)
        val stableBenchCenterX = if (detectedLift == LiftType.BENCH && isFrontOrOblique) {
            estimateStableBenchCenterX(subjectPoses)
        } else null
        val rawBarPoints = List(n) { i ->
            val poseAnchor = deriveBarAnchor(subjectPoses[i], detectedLift, activeSide, isFrontOrOblique, stableBenchCenterX)
            val refined = if (subjectPoses[i] != null) rawFrames[i].refinedBarPoint else null
            if (refined != null && poseAnchor != null && cameraView == CameraView.PROFILE) {
                val dist = GeometryUtils.distanceNormY(refined, poseAnchor, aspectRatio)
                if (dist <= 0.045f) refined else poseAnchor
            } else {
                poseAnchor ?: refined
            }
        }
        val smoothedBarPoints = SignalSmoothing.smoothPointsByTime(
            points = rawBarPoints,
            timestampsUs = timestampsUs,
            radius = 2,
            maxGapUs = MAX_BAR_GAP_US
        )

        val barX = FloatArray(n) { Float.NaN }
        val barY = FloatArray(n) { Float.NaN }
        val validMask = BooleanArray(n)
        for (i in 0 until n) {
            val pt = smoothedBarPoints[i]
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

        // 5. Compute validity-preserving vertical velocity (m/s, NaN across long gaps)
        val velSeries = SignalSmoothing.computeUpwardVelocityWithValidity(
            ySeries = smoothBarYSeries.values,
            validMask = smoothBarYSeries.valid,
            timestampsUs = timestampsUs,
            cmPerNormY = cmPerNormY,
            maxWindowUs = MAX_VEL_WINDOW_US
        )

        // Prepare finite arrays for RepSegmenter (RepSegmenter strictly guards every access with validMask)
        val segBarY = FloatArray(n) { i -> if (smoothBarYSeries.valid[i]) smoothBarYSeries.values[i] else 0f }
        val segBarX = FloatArray(n) { i -> if (validMask[i]) barX[i] else 0.5f }

        // 6. Segment multi-rep set
        val minRomCm = when (detectedLift) {
            LiftType.BENCH -> if (cameraView != CameraView.PROFILE) 11f else 15f
            LiftType.SQUAT -> 26f
            LiftType.DEADLIFT -> 24f
            LiftType.AUTO -> 24f
        }
        val minRomNormY = (minRomCm / cmPerNormY).coerceIn(0.042f, 0.28f)
        val maxHorizSpanNormY = (38f / cmPerNormY).coerceIn(0.08f, 0.25f)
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

        val frameRepNumbers = arrayOfNulls<Int>(n)
        val framePhases = Array(n) { MovementPhase.IDLE }
        val frameRefX = FloatArray(n) { idx -> smoothedBarPoints[idx]?.x ?: 0.5f }
        val frameInstantVerdicts = arrayOfNulls<Verdict>(n)

        val repMetricsList = mutableListOf<RepMetrics>()

        for (seg in rawSegments) {
            // Reject phantom reps dominated by missing bar tracking (>45% dropouts inside rep)
            var validBarInRep = 0
            val repLen = (seg.endIdx - seg.startIdx + 1).coerceAtLeast(1)
            for (k in seg.startIdx..seg.endIdx) {
                if (smoothedBarPoints[k] != null) validBarInRep++
            }
            if (validBarInRep.toFloat() / repLen.toFloat() < 0.55f) continue

            if (detectedLift == LiftType.DEADLIFT) {
                val startPose = smoothedPoses[seg.startIdx]
                val s = startPose?.shoulder(activeSide) ?: startPose?.leftShoulder ?: startPose?.rightShoulder
                val h = startPose?.hip(activeSide) ?: startPose?.leftHip ?: startPose?.rightHip
                if (s != null && h != null) {
                    val startBack = GeometryUtils.angleFromHorizontalDeg(h, s, aspectRatio)
                    if (startBack > 68f) continue
                }
            }

            // For Bench Press, reject sitting up / getting off the bench:
            // Shoulders stay pinned to the bench throughout a real rep (15th..85th percentile range < 0.085).
            if (detectedLift == LiftType.BENCH) {
                val shYs = mutableListOf<Float>()
                for (k in seg.startIdx..seg.endIdx) {
                    val p = smoothedPoses[k] ?: continue
                    val shY = when {
                        p.leftShoulder != null && p.rightShoulder != null -> (p.leftShoulder.y + p.rightShoulder.y) * 0.5f
                        else -> (p.shoulder(activeSide) ?: p.leftShoulder ?: p.rightShoulder)?.y
                    } ?: continue
                    shYs += shY
                }
                val shRange = if (shYs.size >= 4) {
                    shYs.sort()
                    val lo = shYs[(shYs.size * 0.15f).toInt().coerceIn(0, shYs.lastIndex)]
                    val hi = shYs[(shYs.size * 0.85f).toInt().coerceIn(0, shYs.lastIndex)]
                    hi - lo
                } else 0f
                if (shRange > 0.085f) continue
            }

            val assignedNumber = repMetricsList.size + 1
            val numberedSeg = seg.copy(repNumber = assignedNumber)

            val repMetrics = analyzeSingleRep(
                liftType = detectedLift,
                seg = numberedSeg,
                rawSubjectPoses = subjectPoses,
                smoothedPoses = smoothedPoses,
                barPoints = smoothedBarPoints,
                timestampsUs = timestampsUs,
                velSeries = velSeries,
                activeSide = activeSide,
                facingRight = facingRight,
                cameraView = cameraView,
                aspectRatio = aspectRatio,
                cmPerNormY = cmPerNormY,
                calibratedFemurNormY = calibratedFemurNormY,
                strictIpf = config.strictIpfJudgeMode,
                lang = lang
            )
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
            val pose = smoothedPoses[i]
            val bar = smoothedBarPoints[i]
            val angles = computeFrameAngles(pose, detectedLift, activeSide, cameraView, aspectRatio, calibratedFemurNormY)
            val driftCm = if (bar != null) {
                GeometryUtils.signedForwardDriftNormY(bar.x, frameRefX[i], facingRight, aspectRatio) * cmPerNormY
            } else {
                0f
            }

            // Keep the video verdict badge strictly consistent with the rep's final filtered verdict
            // (live instantaneous depth is already shown separately on the thigh angle callout pill).
            val liveVerdict = frameInstantVerdicts[i]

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
                instantVerdict = liveVerdict
            )
        }

        val overallVerdict = computeOverallVerdict(repMetricsList)

        val reportText = TechniqueReportGenerator.generate(
            liftType = detectedLift,
            reps = repMetricsList,
            overallVerdict = overallVerdict,
            config = config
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
            reportText = reportText
        )
    }

    internal fun computeOverallVerdict(reps: List<RepMetrics>): Verdict = when {
        reps.isEmpty() -> Verdict.INSUFFICIENT_DATA
        reps.any { it.verdict == Verdict.NO_LIFT } -> Verdict.NO_LIFT
        reps.any { it.verdict == Verdict.INSUFFICIENT_DATA } -> Verdict.INSUFFICIENT_DATA
        reps.any { it.verdict == Verdict.BORDERLINE } -> Verdict.BORDERLINE
        else -> Verdict.GOOD_LIFT
    }

    /**
     * Filters out stray single-pose detections that jumped onto a spotter or bystander near the frame edge.
     * Clusters torso centroids along X and selects the strongest center-weighted cluster, discarding frames
     * that deviate far from the primary lifter's spatial region.
     */
    internal fun filterSubjectOutliers(poses: List<PoseLandmarks?>): List<PoseLandmarks?> {
        val centroids = arrayOfNulls<Point2D>(poses.size)
        val validCentroids = mutableListOf<Point2D>()
        for (i in poses.indices) {
            val c = torsoCentroid(poses[i])
            centroids[i] = c
            if (c != null) validCentroids += c
        }
        if (validCentroids.size < 10) return poses

        // Check if any detections jump far in X (even a few spotter frames < 10% of clip!)
        val xs = validCentroids.map { it.x }.sorted()
        val fullSpreadX = xs.last() - xs.first()
        if (fullSpreadX < 0.24f) {
            return poses
        }

        // Build 10 X-bins (0.10 wide each) and check for a genuine multi-person bimodal split
        // (two separated clusters with a low-density gap between them, or abrupt single-frame teleports > 0.20).
        // Continuous walkout / walk-on-platform by a single lifter stays intact.
        val bins = IntArray(10)
        val binSumX = FloatArray(10)
        for (c in validCentroids) {
            val b = (c.x * 10f).toInt().coerceIn(0, 9)
            bins[b]++
            binSumX[b] += c.x
        }

        var teleportCount = 0
        var prevC: Point2D? = null
        for (i in centroids.indices) {
            val c = centroids[i]
            if (c != null && prevC != null && abs(c.x - prevC.x) > 0.20f) {
                teleportCount++
            }
            if (c != null) prevC = c
        }

        // Check if there are two distinct populated peaks separated by an empty/near-empty valley
        val populatedThreshold = max(4, (validCentroids.size * 0.08f).toInt())
        val firstPop = bins.indexOfFirst { it >= populatedThreshold }
        val lastPop = bins.indexOfLast { it >= populatedThreshold }
        val hasBimodalValley = firstPop >= 0 && lastPop - firstPop >= 2 &&
            ((firstPop + 1) until lastPop).any { bins[it] <= (validCentroids.size * 0.03f).toInt() }

        if (!hasBimodalValley && teleportCount < 2) {
            return poses
        }

        var bestCenterX = 0.5f
        var bestScore = -1f
        for (b in 0..9) {
            var count = 0
            var sx = 0f
            for (k in max(0, b - 1)..min(9, b + 1)) {
                count += bins[k]
                sx += binSumX[k]
            }
            if (count < validCentroids.size * 0.22f) continue
            val cx = sx / count.toFloat()
            val centerWeight = (1.0f - 1.45f * abs(cx - 0.5f)).coerceAtLeast(0.25f)
            val score = count.toFloat() * centerWeight
            if (score > bestScore) {
                bestScore = score
                bestCenterX = cx
            }
        }

        if (bestScore < 0f) return poses

        return List(poses.size) { i ->
            val c = centroids[i]
            if (c == null || abs(c.x - bestCenterX) <= 0.22f) {
                poses[i]
            } else {
                null
            }
        }
    }

    private fun torsoCentroid(pose: PoseLandmarks?): Point2D? {
        if (pose == null) return null
        val pts = listOfNotNull(pose.leftShoulder, pose.rightShoulder, pose.leftHip, pose.rightHip)
        if (pts.isEmpty()) return null
        var sx = 0f
        var sy = 0f
        for (p in pts) {
            sx += p.x
            sy += p.y
        }
        return Point2D(sx / pts.size, sy / pts.size)
    }

    private data class FrameAngles(
        val primaryAngleDeg: Float?,
        val secondaryAngleDeg: Float?,
        val kneeAngleDeg: Float?
    )

    private fun computeFrameAngles(
        pose: PoseLandmarks?,
        liftType: LiftType,
        side: BodySide,
        cameraView: CameraView,
        aspectRatio: Float,
        calibratedFemurNormY: Float
    ): FrameAngles {
        if (pose == null) return FrameAngles(null, null, null)
        val shoulder = pose.shoulder(side) ?: pose.leftShoulder ?: pose.rightShoulder
        val elbow = pose.elbow(side) ?: pose.leftElbow ?: pose.rightElbow
        val wrist = pose.wrist(side) ?: pose.leftWrist ?: pose.rightWrist
        val hip = pose.hip(side) ?: pose.leftHip ?: pose.rightHip
        val knee = pose.knee(side) ?: pose.leftKnee ?: pose.rightKnee
        val ankle = pose.ankle(side) ?: pose.leftAnkle ?: pose.rightAnkle

        val kneeAngle = if (hip != null && knee != null && ankle != null) {
            GeometryUtils.jointAngleDeg(hip, knee, ankle, aspectRatio)
        } else null

        return when (liftType) {
            LiftType.SQUAT, LiftType.AUTO -> {
                val depthDeg = computeSymmetricOrSideSquatDepth(
                    pose = pose,
                    activeSide = side,
                    cameraView = cameraView,
                    aspectRatio = aspectRatio,
                    calibratedFemurNormY = calibratedFemurNormY
                )
                val torsoLeanDeg = if (hip != null && shoulder != null) {
                    GeometryUtils.angleFromVerticalUpDeg(hip, shoulder, aspectRatio)
                } else null
                FrameAngles(depthDeg, torsoLeanDeg, kneeAngle)
            }
            LiftType.BENCH -> {
                val elbowAngle = if (shoulder != null && elbow != null && wrist != null) {
                    GeometryUtils.jointAngleDeg(shoulder, elbow, wrist, aspectRatio)
                } else null
                val forearmFromVert = if (elbow != null && wrist != null) {
                    GeometryUtils.angleFromVerticalUpDeg(elbow, wrist, aspectRatio)
                } else null
                FrameAngles(elbowAngle, forearmFromVert, kneeAngle)
            }
            LiftType.DEADLIFT -> {
                val backAngleHoriz = if (hip != null && shoulder != null) {
                    GeometryUtils.angleFromHorizontalDeg(hip, shoulder, aspectRatio)
                } else null
                val hipAngle = if (shoulder != null && hip != null && knee != null) {
                    GeometryUtils.jointAngleDeg(shoulder, hip, knee, aspectRatio)
                } else null
                FrameAngles(backAngleHoriz, hipAngle, kneeAngle)
            }
        }
    }

    /**
     * Computes squat depth from same-frame (hip, knee) pairs.
     * - Averages left and right thighs ONLY when both have comparable horizontal projection
     *   (true symmetric front view) and agree within 15°.
     * - When one thigh is occluded/foreshortened (e.g. pointing straight at the camera behind
     *   a rack upright, dx near 0) while the other is clearly sideways, picks the profile-oriented thigh.
     */
    private fun computeSymmetricOrSideSquatDepth(
        pose: PoseLandmarks,
        activeSide: BodySide,
        cameraView: CameraView,
        aspectRatio: Float,
        calibratedFemurNormY: Float
    ): Float? {
        val leftDepth = if (pose.leftHip != null && pose.leftKnee != null) {
            GeometryUtils.squatHipToParallelSignedDeg(pose.leftHip, pose.leftKnee, aspectRatio, calibratedFemurNormY)
        } else null
        val rightDepth = if (pose.rightHip != null && pose.rightKnee != null) {
            GeometryUtils.squatHipToParallelSignedDeg(pose.rightHip, pose.rightKnee, aspectRatio, calibratedFemurNormY)
        } else null

        if (leftDepth != null && rightDepth != null) {
            val dxL = abs((pose.leftHip!!.x - pose.leftKnee!!.x) * aspectRatio)
            val dxR = abs((pose.rightHip!!.x - pose.rightKnee!!.x) * aspectRatio)
            val maxDx = max(dxL, dxR)
            val minDx = min(dxL, dxR)
            if (cameraView == CameraView.FRONT && maxDx > 1e-4f && minDx >= maxDx * 0.45f && abs(leftDepth - rightDepth) <= 15f) {
                return (leftDepth + rightDepth) * 0.5f
            }
            // If one thigh is much more profile-oriented (less foreshortened / unobstructed), trust it!
            if (dxL > dxR * 1.6f) return leftDepth
            if (dxR > dxL * 1.6f) return rightDepth
            if (cameraView != CameraView.PROFILE && abs(leftDepth - rightDepth) <= 15f) {
                return (leftDepth + rightDepth) * 0.5f
            }
        }
        return if (activeSide == BodySide.LEFT) {
            leftDepth ?: rightDepth
        } else {
            rightDepth ?: leftDepth
        }
    }

    private fun estimateStableBenchCenterX(poses: List<PoseLandmarks?>): Float? {
        val wristMidXs = mutableListOf<Float>()
        val torsoXs = mutableListOf<Float>()
        for (p in poses) {
            if (p == null) continue
            val lw = p.leftWrist
            val rw = p.rightWrist
            val shY = listOfNotNull(p.leftShoulder?.y, p.rightShoulder?.y).minOrNull()
            val lwOk = lw != null && (shY == null || lw.y <= shY - 0.01f)
            val rwOk = rw != null && (shY == null || rw.y <= shY - 0.01f)
            if (lwOk && rwOk && abs(lw!!.x - rw!!.x) >= 0.10f) {
                wristMidXs += (lw.x + rw.x) * 0.5f
            }
            torsoCentroid(p)?.let { torsoXs += it.x }
        }
        val source = if (wristMidXs.size >= 3) wristMidXs else torsoXs
        if (source.isEmpty()) return null
        source.sort()
        return source[source.size / 2]
    }

    fun deriveBarAnchor(
        pose: PoseLandmarks?,
        liftType: LiftType,
        side: BodySide,
        isFrontOrOblique: Boolean = false,
        stableBenchCenterX: Float? = null
    ): Point2D? {
        if (pose == null) return null

        // Helper for Bench Press: reject stray wrist detections that glitched below the shoulders/elbows
        fun validBenchWrist(w: Point2D?, elbow: Point2D?): Point2D? {
            if (w == null) return null
            val shY = listOfNotNull(pose.leftShoulder?.y, pose.rightShoulder?.y).minOrNull()
            // In bench press (foot-of-bench / front view), the bar stays above shoulder-blade Y and above the elbow
            val maxAllowedY = if (isFrontOrOblique && shY != null) shY - 0.015f else shY?.plus(0.05f)
            if (maxAllowedY != null && w.y > maxAllowedY) return null
            if (elbow != null && w.y > elbow.y + 0.025f) return null
            return w
        }

        if (isFrontOrOblique) {
            return when (liftType) {
                LiftType.SQUAT, LiftType.AUTO -> {
                    val ls = pose.leftShoulder
                    val rs = pose.rightShoulder
                    when {
                        ls != null && rs != null -> Point2D(
                            x = (ls.x + rs.x) * 0.5f,
                            y = (ls.y + rs.y) * 0.5f,
                            confidence = min(ls.confidence, rs.confidence)
                        )
                        else -> pose.shoulder(side) ?: ls ?: rs
                    }
                }
                LiftType.BENCH -> {
                    val lw = validBenchWrist(pose.leftWrist, pose.leftElbow)
                    val rw = validBenchWrist(pose.rightWrist, pose.rightElbow)
                    val ls = pose.leftShoulder
                    val rs = pose.rightShoulder
                    val centerX = when {
                        ls != null && rs != null && abs(ls.x - rs.x) >= 0.08f -> (ls.x + rs.x) * 0.5f
                        else -> null
                    }
                    val anchorX = stableBenchCenterX ?: centerX
                    when {
                        lw != null && rw != null && abs(lw.x - rw.x) >= 0.10f -> {
                            // A horizontal barbell keeps both wrists at similar Y; if one wrist glitched low, trust the higher wrist!
                            val barY = if (abs(lw.y - rw.y) > 0.06f) min(lw.y, rw.y) else (lw.y + rw.y) * 0.5f
                            val barX = if (abs(lw.y - rw.y) > 0.06f) (anchorX ?: ((lw.x + rw.x) * 0.5f)) else (lw.x + rw.x) * 0.5f
                            Point2D(barX, barY, min(lw.confidence, rw.confidence))
                        }
                        lw != null && rw != null -> {
                            // Both wrists collapsed horizontally -> keep stable horizontal center, use higher wrist Y
                            Point2D(anchorX ?: ((lw.x + rw.x) * 0.5f), min(lw.y, rw.y), min(lw.confidence, rw.confidence) * 0.85f)
                        }
                        lw != null -> Point2D(anchorX ?: lw.x, lw.y, lw.confidence * 0.85f)
                        rw != null -> Point2D(anchorX ?: rw.x, rw.y, rw.confidence * 0.85f)
                        else -> null
                    }
                }
                LiftType.DEADLIFT -> {
                    val lw = pose.leftWrist
                    val rw = pose.rightWrist
                    val ls = pose.leftShoulder
                    val rs = pose.rightShoulder
                    val centerX = when {
                        ls != null && rs != null -> (ls.x + rs.x) * 0.5f
                        else -> (ls ?: rs)?.x
                    }
                    when {
                        lw != null && rw != null -> Point2D(
                            x = (lw.x + rw.x) * 0.5f,
                            y = (lw.y + rw.y) * 0.5f,
                            confidence = min(lw.confidence, rw.confidence)
                        )
                        lw != null -> Point2D(centerX ?: lw.x, lw.y, lw.confidence * 0.85f)
                        rw != null -> Point2D(centerX ?: rw.x, rw.y, rw.confidence * 0.85f)
                        else -> null
                    }
                }
            }
        }

        val shoulder = pose.shoulder(side) ?: pose.leftShoulder ?: pose.rightShoulder
        val wrist = if (liftType == LiftType.BENCH) validBenchWrist(pose.wrist(side), pose.elbow(side)) else pose.wrist(side)

        return when (liftType) {
            LiftType.SQUAT, LiftType.AUTO -> {
                when {
                    shoulder != null && wrist != null && wrist.confidence > 0.55f -> Point2D(
                        x = shoulder.x * 0.80f + wrist.x * 0.20f,
                        y = shoulder.y * 0.84f + wrist.y * 0.16f,
                        confidence = min(shoulder.confidence, wrist.confidence)
                    )
                    shoulder != null -> shoulder
                    else -> wrist
                }
            }
            LiftType.BENCH -> {
                wrist ?: validBenchWrist(pose.leftWrist, pose.leftElbow) ?: validBenchWrist(pose.rightWrist, pose.rightElbow)
            }
            LiftType.DEADLIFT -> {
                wrist ?: pose.leftWrist ?: pose.rightWrist
            }
        }
    }

    /**
     * Calibrate normalized-Y to centimeters using the 90th-percentile (un-foreshortened)
     * observed torso and femur lengths across both sides so angled/squatting frames never
     * artificially inflate cmPerNormY or exaggerate drift/angles.
     */
    private fun estimateCmPerNormY(
        poses: List<PoseLandmarks?>,
        side: BodySide,
        aspectRatio: Float,
        lifterHeightCm: Float
    ): Float {
        val torsoLengths = mutableListOf<Float>()
        val femurLengths = mutableListOf<Float>()
        val expectedTorsoCm = lifterHeightCm * 0.295f
        val expectedFemurCm = lifterHeightCm * 0.245f

        for (pose in poses) {
            if (pose == null) continue
            val lt = if (pose.leftShoulder != null && pose.leftHip != null) {
                GeometryUtils.distanceNormY(pose.leftShoulder, pose.leftHip, aspectRatio)
            } else 0f
            val rt = if (pose.rightShoulder != null && pose.rightHip != null) {
                GeometryUtils.distanceNormY(pose.rightShoulder, pose.rightHip, aspectRatio)
            } else 0f
            val bestTorso = max(lt, rt)
            if (bestTorso in 0.08f..0.55f) torsoLengths += bestTorso

            val lf = if (pose.leftHip != null && pose.leftKnee != null) {
                GeometryUtils.distanceNormY(pose.leftHip, pose.leftKnee, aspectRatio)
            } else 0f
            val rf = if (pose.rightHip != null && pose.rightKnee != null) {
                GeometryUtils.distanceNormY(pose.rightHip, pose.rightKnee, aspectRatio)
            } else 0f
            val bestFemur = max(lf, rf)
            if (bestFemur in 0.06f..0.45f) femurLengths += bestFemur
        }

        val scaleCandidates = mutableListOf<Float>()
        if (torsoLengths.isNotEmpty()) {
            torsoLengths.sort()
            val p90Torso = torsoLengths[(torsoLengths.size * 0.90f).toInt().coerceIn(0, torsoLengths.lastIndex)]
            scaleCandidates += expectedTorsoCm / p90Torso
        }
        if (femurLengths.isNotEmpty()) {
            femurLengths.sort()
            val p90Femur = femurLengths[(femurLengths.size * 0.90f).toInt().coerceIn(0, femurLengths.lastIndex)]
            scaleCandidates += expectedFemurCm / p90Femur
        }

        if (scaleCandidates.isEmpty()) return lifterHeightCm / 0.70f
        return scaleCandidates.average().toFloat().coerceIn(110f, 550f)
    }

    private fun analyzeSingleRep(
        liftType: LiftType,
        seg: RepSegmenter.RawRepSegment,
        rawSubjectPoses: List<PoseLandmarks?>,
        smoothedPoses: List<PoseLandmarks?>,
        barPoints: List<Point2D?>,
        timestampsUs: LongArray,
        velSeries: SignalSmoothing.ValidatedSeries,
        activeSide: BodySide,
        facingRight: Boolean,
        cameraView: CameraView,
        aspectRatio: Float,
        cmPerNormY: Float,
        calibratedFemurNormY: Float,
        strictIpf: Boolean,
        lang: AppLanguage
    ): RepMetrics {
        val startTimeSec = timestampsUs[seg.startIdx] / 1_000_000f
        val endTimeSec = timestampsUs[seg.endIdx] / 1_000_000f
        val pauseDurationSec = ((timestampsUs[seg.pauseEndIdx] - timestampsUs[seg.pauseStartIdx]).coerceAtLeast(0L)) / 1_000_000f

        val eccentricSec: Float
        val concentricSec: Float
        val concentricRange: IntRange

        if (liftType == LiftType.DEADLIFT) {
            concentricSec = ((timestampsUs[seg.pauseStartIdx] - timestampsUs[seg.startIdx]).coerceAtLeast(0L)) / 1_000_000f
            eccentricSec = ((timestampsUs[seg.endIdx] - timestampsUs[seg.pauseEndIdx]).coerceAtLeast(0L)) / 1_000_000f
            concentricRange = seg.startIdx..seg.pauseStartIdx
        } else {
            eccentricSec = ((timestampsUs[seg.pauseStartIdx] - timestampsUs[seg.startIdx]).coerceAtLeast(0L)) / 1_000_000f
            concentricSec = ((timestampsUs[seg.endIdx] - timestampsUs[seg.pauseEndIdx]).coerceAtLeast(0L)) / 1_000_000f
            concentricRange = seg.pauseEndIdx..seg.endIdx
        }

        // Whole-phase time-weighted mean concentric velocity (includes stalls and brief reversals,
        // excludes bottom pause and invalid dropout intervals; requires >= 50% valid time coverage).
        var peakVel = Float.NEGATIVE_INFINITY
        var weightedVelSum = 0.0
        var validDurSec = 0.0
        var validVelSamples = 0
        val totalConcentricDurSec = ((timestampsUs[concentricRange.last] - timestampsUs[concentricRange.first]).coerceAtLeast(0L)) / 1_000_000.0

        for (i in concentricRange) {
            if (!velSeries.valid[i]) continue
            validVelSamples++
            val v = velSeries.values[i]
            if (v > peakVel) peakVel = v

            // Assign time weight strictly within [concentricRange] without crossing long dropout gaps
            val dtLeft = if (i > concentricRange.first && velSeries.valid[i - 1]) {
                val d = timestampsUs[i] - timestampsUs[i - 1]
                if (d in 1L..MAX_VEL_WINDOW_US) d / 2_000_000.0 else 0.0
            } else 0.0
            val dtRight = if (i < concentricRange.last && velSeries.valid[i + 1]) {
                val d = timestampsUs[i + 1] - timestampsUs[i]
                if (d in 1L..MAX_VEL_WINDOW_US) d / 2_000_000.0 else 0.0
            } else 0.0
            val dt = dtLeft + dtRight
            if (dt > 0.0) {
                weightedVelSum += v.toDouble() * dt
                validDurSec += dt
            }
        }

        val coverageOk = if (totalConcentricDurSec > 0.05) {
            (validDurSec / totalConcentricDurSec) >= 0.50
        } else {
            validVelSamples >= 2
        }
        val velocityAvailable = validVelSamples >= 2 && validDurSec > 0.0 && coverageOk && peakVel > 0.02f
        val peakVelOut: Float? = if (velocityAvailable) peakVel else null
        val meanVelOut: Float? = if (velocityAvailable) (weightedVelSum / validDurSec).toFloat().coerceAtLeast(0f) else null

        val startBar = barPoints[seg.startIdx] ?: barPoints[seg.turnaroundIdx]
        val turnBar = barPoints[seg.turnaroundIdx] ?: startBar
        val romCm = if (startBar != null && turnBar != null) {
            abs(turnBar.y - startBar.y) * cmPerNormY
        } else 0f

        val refX = startBar?.x ?: 0.5f
        var maxFwdCm = 0f
        var maxBackCm = 0f
        for (i in seg.startIdx..seg.endIdx) {
            val pt = barPoints[i] ?: continue
            val signedCm = GeometryUtils.signedForwardDriftNormY(pt.x, refX, facingRight, aspectRatio) * cmPerNormY
            if (signedCm > maxFwdCm) maxFwdCm = signedCm
            if (signedCm < maxBackCm) maxBackCm = signedCm
        }
        val totalDriftCm = maxFwdCm - maxBackCm

        val issues = mutableListOf<String>()
        val highlights = mutableListOf<String>()

        return when (liftType) {
            LiftType.SQUAT, LiftType.AUTO -> evaluateSquatRep(
                seg, rawSubjectPoses, smoothedPoses, timestampsUs, activeSide, cameraView,
                aspectRatio, calibratedFemurNormY,
                startTimeSec, endTimeSec, eccentricSec, pauseDurationSec, concentricSec,
                peakVelOut, meanVelOut, romCm, maxFwdCm, maxBackCm, totalDriftCm, strictIpf, lang, issues, highlights
            )
            LiftType.BENCH -> evaluateBenchRep(
                seg, smoothedPoses, barPoints, activeSide, cameraView, aspectRatio, cmPerNormY,
                startTimeSec, endTimeSec, eccentricSec, pauseDurationSec, concentricSec,
                peakVelOut, meanVelOut, romCm, maxFwdCm, maxBackCm, totalDriftCm, strictIpf, lang, issues, highlights
            )
            LiftType.DEADLIFT -> evaluateDeadliftRep(
                seg, smoothedPoses, velSeries, activeSide, aspectRatio, cmPerNormY,
                startTimeSec, endTimeSec, eccentricSec, pauseDurationSec, concentricSec,
                peakVelOut, meanVelOut, romCm, maxFwdCm, maxBackCm, totalDriftCm, strictIpf, lang, issues, highlights
            )
        }
    }

    private data class DepthSample(
        val deg: Float,
        val directlyObserved: Boolean
    )

    private fun evaluateSquatRep(
        seg: RepSegmenter.RawRepSegment,
        rawSubjectPoses: List<PoseLandmarks?>,
        smoothedPoses: List<PoseLandmarks?>,
        timestampsUs: LongArray,
        activeSide: BodySide,
        cameraView: CameraView,
        aspectRatio: Float,
        calibratedFemurNormY: Float,
        startTimeSec: Float,
        endTimeSec: Float,
        eccentricSec: Float,
        pauseDurationSec: Float,
        concentricSec: Float,
        peakVel: Float?,
        meanVel: Float?,
        romCm: Float,
        maxFwdCm: Float,
        maxBackCm: Float,
        totalDriftCm: Float,
        strictIpf: Boolean,
        lang: AppLanguage,
        issues: MutableList<String>,
        highlights: MutableList<String>
    ): RepMetrics {
        // 1. Collect bottom-window depth samples strictly within [seg.startIdx..seg.endIdx]
        // and +/- 300ms around turnaroundIdx, preferring same-frame same-side pairs.
        val turnTs = timestampsUs[seg.turnaroundIdx]
        val bottomDepthSamples = mutableListOf<DepthSample>()

        for (i in seg.startIdx..seg.endIdx) {
            if (abs(timestampsUs[i] - turnTs) > SQUAT_BOTTOM_WINDOW_HALF_US) continue
            val sample = measureInRepSquatDepth(
                rawPoses = rawSubjectPoses,
                timestampsUs = timestampsUs,
                frameIdx = i,
                repStartIdx = seg.startIdx,
                repEndIdx = seg.endIdx,
                activeSide = activeSide,
                cameraView = cameraView,
                aspectRatio = aspectRatio,
                calibratedFemurNormY = calibratedFemurNormY
            )
            if (sample != null) {
                bottomDepthSamples += sample
            }
        }

        // Require independent temporal support: compute moving median strictly over DIRECTLY OBSERVED
        // hip-knee pairs so a single bad knee coordinate can never infect adjacent interpolated frames!
        val observedDepths = bottomDepthSamples.filter { it.directlyObserved }.map { it.deg }
        val depthValue: Float? = if (observedDepths.size >= MIN_OBSERVED_DEPTH_SAMPLES) {
            SignalSmoothing.movingMedian3(observedDepths).minOrNull()
        } else {
            null
        }

        var maxTorsoLean = 0f
        var minKneeDeg = Float.POSITIVE_INFINITY
        val bottomLeans = mutableListOf<Float>()

        for (i in seg.startIdx..seg.endIdx) {
            val p = smoothedPoses[i] ?: continue
            val shoulder = p.shoulder(activeSide) ?: p.leftShoulder ?: p.rightShoulder
            val hip = p.hip(activeSide) ?: p.leftHip ?: p.rightHip
            val knee = p.knee(activeSide) ?: p.leftKnee ?: p.rightKnee
            val ankle = p.ankle(activeSide) ?: p.leftAnkle ?: p.rightAnkle

            if (hip != null && shoulder != null) {
                val lean = GeometryUtils.angleFromVerticalUpDeg(hip, shoulder, aspectRatio)
                if (lean > maxTorsoLean) maxTorsoLean = lean
                if (abs(timestampsUs[i] - turnTs) <= SQUAT_BOTTOM_WINDOW_HALF_US) bottomLeans += lean
            }
            if (hip != null && knee != null && ankle != null) {
                val kneeAng = GeometryUtils.jointAngleDeg(hip, knee, ankle, aspectRatio)
                if (kneeAng < minKneeDeg) minKneeDeg = kneeAng
            }
        }

        val isProfile = cameraView == CameraView.PROFILE
        val bottomTorsoLean = if (bottomLeans.isNotEmpty()) {
            bottomLeans.sorted()[bottomLeans.size / 2]
        } else 0f
        val earlyAscentEnd = min(seg.endIdx, seg.turnaroundIdx + max(2, (seg.endIdx - seg.turnaroundIdx) / 2))
        var maxEarlyAscentLean = bottomTorsoLean
        for (i in seg.turnaroundIdx..earlyAscentEnd) {
            val p = smoothedPoses[i] ?: continue
            val shoulder = p.shoulder(activeSide) ?: p.leftShoulder ?: p.rightShoulder
            val hip = p.hip(activeSide) ?: p.leftHip ?: p.rightHip
            if (shoulder != null && hip != null) {
                val lean = GeometryUtils.angleFromVerticalUpDeg(hip, shoulder, aspectRatio)
                if (lean > maxEarlyAscentLean) maxEarlyAscentLean = lean
            }
        }
        val hipRiseBeforeShoulders = isProfile &&
            maxEarlyAscentLean >= 38f &&
            (maxEarlyAscentLean - bottomTorsoLean) >= 12f

        val kneeValue = if (minKneeDeg.isFinite()) minKneeDeg else null

        // Evaluate non-depth biomechanical cues first, then apply depth verdict so missing depth NEVER passes!
        var verdict = Verdict.GOOD_LIFT

        if (isProfile && maxTorsoLean > 52f) {
            if (verdict == Verdict.GOOD_LIFT) verdict = Verdict.BORDERLINE
            issues += when (lang) {
                AppLanguage.EN -> "Excessive forward torso lean (${maxTorsoLean.toInt()}°)"
                AppLanguage.DE -> "Starke Vorlage des Oberkörpers (${maxTorsoLean.toInt()}°)"
                AppLanguage.RU -> "Сильный наклон корпуса вперёд (${maxTorsoLean.toInt()}°)"
            }
        }
        if (hipRiseBeforeShoulders) {
            if (verdict == Verdict.GOOD_LIFT) verdict = Verdict.BORDERLINE
            issues += when (lang) {
                AppLanguage.EN -> "Hips rise faster than shoulders out of the hole (good-morning pattern)"
                AppLanguage.DE -> "Hüfte steigt schneller als die Schultern aus dem Loch (Good-Morning-Tendenz)"
                AppLanguage.RU -> "Таз уходит вверх быстрее плеч на выходе из нижней точки («клёвок»)"
            }
        }

        when (cameraView) {
            CameraView.FRONT -> {
                if (totalDriftCm > 9.5f) {
                    if (verdict == Verdict.GOOD_LIFT) verdict = Verdict.BORDERLINE
                    issues += when (lang) {
                        AppLanguage.EN -> "Noticeable lateral bar shift (${fmt1(totalDriftCm)} cm) — focus on symmetry"
                        AppLanguage.DE -> "Deutliche seitliche Hantelabweichung (${fmt1(totalDriftCm)} cm) — auf Symmetrie achten"
                        AppLanguage.RU -> "Заметное боковое смещение грифа (${fmt1(totalDriftCm)} см) — контролируй симметрию"
                    }
                } else if (totalDriftCm in 0.1f..6.0f) {
                    highlights += when (lang) {
                        AppLanguage.EN -> "Balanced symmetrical bar path (${fmt1(totalDriftCm)} cm spread)"
                        AppLanguage.DE -> "Symmetrischer Hantelpfad (${fmt1(totalDriftCm)} cm Abweichung)"
                        AppLanguage.RU -> "Ровное симметричное движение грифа (разброс ${fmt1(totalDriftCm)} см)"
                    }
                }
            }
            CameraView.PROFILE -> {
                if (maxFwdCm > 8.5f) {
                    if (verdict == Verdict.GOOD_LIFT) verdict = Verdict.BORDERLINE
                    issues += when (lang) {
                        AppLanguage.EN -> "Bar drifts forward by ${fmt1(maxFwdCm)} cm — keep balance over midfoot"
                        AppLanguage.DE -> "Hantel wandert ${fmt1(maxFwdCm)} cm nach vorne — Druck auf Mittelfuß halten"
                        AppLanguage.RU -> "Смещение грифа вперёд на ${fmt1(maxFwdCm)} см — держи центр тяжести на середине стопы"
                    }
                } else if (totalDriftCm in 0.1f..6.5f) {
                    highlights += when (lang) {
                        AppLanguage.EN -> "Straight vertical bar path (${fmt1(totalDriftCm)} cm spread)"
                        AppLanguage.DE -> "Sauberer vertikaler Hantelpfad (${fmt1(totalDriftCm)} cm Abweichung)"
                        AppLanguage.RU -> "Ровная вертикальная траектория грифа (разброс ${fmt1(totalDriftCm)} см)"
                    }
                }
            }
            CameraView.OBLIQUE_3Q -> {
                // In 3/4 diagonal views, horizontal X combines sagittal lean and lateral shift,
                // so only flag extreme shift (> 18 cm) rather than calling normal torso lean lateral drift.
                if (totalDriftCm > 18.0f) {
                    if (verdict == Verdict.GOOD_LIFT) verdict = Verdict.BORDERLINE
                    issues += when (lang) {
                        AppLanguage.EN -> "Large horizontal bar shift (${fmt1(totalDriftCm)} cm)"
                        AppLanguage.DE -> "Große horizontale Hantelbewegung (${fmt1(totalDriftCm)} cm)"
                        AppLanguage.RU -> "Большое горизонтальное смещение грифа (${fmt1(totalDriftCm)} см)"
                    }
                }
            }
        }

        // Depth evaluation (explicit INSUFFICIENT_DATA when hip-knee measurement is unavailable)
        val goodDepthCutoff = if (strictIpf) -2.0f else 0.0f
        val borderlineCutoff = if (strictIpf) 2.5f else 4.5f

        if (depthValue == null) {
            if (verdict != Verdict.NO_LIFT) {
                verdict = Verdict.INSUFFICIENT_DATA
            }
            issues.add(
                0,
                when (lang) {
                    AppLanguage.EN -> "Squat depth could not be measured reliably (hip or knee occluded at bottom)"
                    AppLanguage.DE -> "Kniebeugentiefe nicht sicher messbar (Hüfte oder Knie im Tiefpunkt verdeckt)"
                    AppLanguage.RU -> "Не удалось надёжно измерить глубину приседа (таз или колено перекрыты в нижней точке)"
                }
            )
        } else {
            val dStr = formatSignedDeg(depthValue)
            when {
                depthValue <= goodDepthCutoff -> {
                    highlights += when (lang) {
                        AppLanguage.EN -> "Solid depth ($dStr below parallel)"
                        AppLanguage.DE -> "Klare Tiefe ($dStr unter Parallel)"
                        AppLanguage.RU -> "Уверенный досед ($dStr к параллели)"
                    }
                }
                depthValue <= borderlineCutoff -> {
                    if (verdict == Verdict.GOOD_LIFT) verdict = Verdict.BORDERLINE
                    issues += when (lang) {
                        AppLanguage.EN -> "Borderline depth ($dStr) — IPF judges may call it high"
                        AppLanguage.DE -> "Grenzwertige Tiefe ($dStr) — IPF-Kampfrichter könnten abwinken"
                        AppLanguage.RU -> "Глубина на грани параллели ($dStr) — судьи IPF могут не засчитать"
                    }
                }
                else -> {
                    verdict = Verdict.NO_LIFT
                    issues += when (lang) {
                        AppLanguage.EN -> "High squat ($dStr above parallel)"
                        AppLanguage.DE -> "Zu hoch ($dStr über Parallel)"
                        AppLanguage.RU -> "Недосед ($dStr выше параллели)"
                    }
                }
            }
        }

        return RepMetrics(
            repNumber = seg.repNumber,
            startFrameIdx = seg.startIdx,
            turnaroundFrameIdx = seg.turnaroundIdx,
            endFrameIdx = seg.endIdx,
            startTimeSec = startTimeSec,
            endTimeSec = endTimeSec,
            eccentricDurationSec = eccentricSec,
            pauseDurationSec = pauseDurationSec,
            concentricDurationSec = concentricSec,
            peakConcentricVelocityMps = peakVel,
            meanConcentricVelocityMps = meanVel,
            romCm = romCm,
            maxForwardDriftCm = maxFwdCm,
            maxBackwardDriftCm = maxBackCm,
            totalHorizontalDriftCm = totalDriftCm,
            squatDepthDeg = depthValue,
            maxTorsoLeanDeg = if (isProfile && maxTorsoLean > 0f) maxTorsoLean else null,
            minKneeAngleDeg = kneeValue,
            hipRiseBeforeShoulders = hipRiseBeforeShoulders,
            verdict = verdict,
            issues = issues,
            highlights = highlights
        )
    }

    /**
     * Measures squat depth at [frameIdx] strictly within [repStartIdx..repEndIdx].
     * - Prefers same-frame, same-side (hip, knee) pairs.
     * - In OBLIQUE_3Q / FRONT views, averages left and right thighs when both are valid
     *   to cancel perspective tilt between near and far legs.
     * - Allows short timestamp-bounded interpolation (<= 250ms) ONLY from reliable same-side
     *   bracketing knee samples inside the current rep; never crosses rep boundaries.
     */
    private fun measureInRepSquatDepth(
        rawPoses: List<PoseLandmarks?>,
        timestampsUs: LongArray,
        frameIdx: Int,
        repStartIdx: Int,
        repEndIdx: Int,
        activeSide: BodySide,
        cameraView: CameraView,
        aspectRatio: Float,
        calibratedFemurNormY: Float
    ): DepthSample? {
        fun measureSide(side: BodySide): Pair<DepthSample, Float>? {
            val pose = rawPoses[frameIdx] ?: return null
            val hip = pose.hip(side) ?: return null
            val directKnee = pose.knee(side)
            if (directKnee != null) {
                val deg = GeometryUtils.squatHipToParallelSignedDeg(hip, directKnee, aspectRatio, calibratedFemurNormY)
                val dx = abs((hip.x - directKnee.x) * aspectRatio)
                return DepthSample(deg, directlyObserved = true) to dx
            }
            val interpKnee = interpolateKneeInRep(
                rawPoses = rawPoses,
                timestampsUs = timestampsUs,
                frameIdx = frameIdx,
                repStartIdx = repStartIdx,
                repEndIdx = repEndIdx,
                side = side,
                maxGapUs = MAX_IN_REP_KNEE_GAP_US
            ) ?: return null
            val deg = GeometryUtils.squatHipToParallelSignedDeg(hip, interpKnee, aspectRatio, calibratedFemurNormY)
            val dx = abs((hip.x - interpKnee.x) * aspectRatio)
            return DepthSample(deg, directlyObserved = false) to dx
        }

        val leftPair = measureSide(BodySide.LEFT)
        val rightPair = measureSide(BodySide.RIGHT)

        if (leftPair != null && rightPair != null) {
            val (left, dxL) = leftPair
            val (right, dxR) = rightPair
            val maxDx = max(dxL, dxR)
            val minDx = min(dxL, dxR)
            if (cameraView == CameraView.FRONT && maxDx > 1e-4f && minDx >= maxDx * 0.45f && abs(left.deg - right.deg) <= 15f) {
                return DepthSample(
                    deg = (left.deg + right.deg) * 0.5f,
                    directlyObserved = left.directlyObserved && right.directlyObserved
                )
            }
            // Prefer the clearly profile-oriented, unobstructed thigh when the opposite leg points at the camera
            if (dxL > dxR * 1.6f) return left
            if (dxR > dxL * 1.6f) return right
            if (cameraView != CameraView.PROFILE && abs(left.deg - right.deg) <= 15f) {
                return DepthSample(
                    deg = (left.deg + right.deg) * 0.5f,
                    directlyObserved = left.directlyObserved && right.directlyObserved
                )
            }
        }
        return if (activeSide == BodySide.LEFT) {
            leftPair?.first ?: rightPair?.first
        } else {
            rightPair?.first ?: leftPair?.first
        }
    }

    /**
     * Linearly interpolates a missing same-side knee strictly from reliable bracketing samples
     * inside [repStartIdx..repEndIdx] whose total time span is <= [maxGapUs].
     */
    private fun interpolateKneeInRep(
        rawPoses: List<PoseLandmarks?>,
        timestampsUs: LongArray,
        frameIdx: Int,
        repStartIdx: Int,
        repEndIdx: Int,
        side: BodySide,
        maxGapUs: Long
    ): Point2D? {
        var lo = frameIdx - 1
        while (lo >= repStartIdx && rawPoses[lo]?.knee(side) == null) lo--
        if (lo < repStartIdx) return null

        var hi = frameIdx + 1
        while (hi <= repEndIdx && rawPoses[hi]?.knee(side) == null) hi++
        if (hi > repEndIdx) return null

        val spanUs = timestampsUs[hi] - timestampsUs[lo]
        if (spanUs <= 0L || spanUs > maxGapUs) return null

        val kLo = rawPoses[lo]?.knee(side) ?: return null
        val kHi = rawPoses[hi]?.knee(side) ?: return null
        val t = ((timestampsUs[frameIdx] - timestampsUs[lo]).toFloat() / spanUs.toFloat()).coerceIn(0f, 1f)
        return Point2D(
            x = kLo.x + (kHi.x - kLo.x) * t,
            y = kLo.y + (kHi.y - kLo.y) * t,
            confidence = min(kLo.confidence, kHi.confidence) * 0.85f
        )
    }

    private fun evaluateBenchRep(
        seg: RepSegmenter.RawRepSegment,
        poses: List<PoseLandmarks?>,
        barPoints: List<Point2D?>,
        activeSide: BodySide,
        cameraView: CameraView,
        aspectRatio: Float,
        cmPerNormY: Float,
        startTimeSec: Float,
        endTimeSec: Float,
        eccentricSec: Float,
        pauseDurationSec: Float,
        concentricSec: Float,
        peakVel: Float?,
        meanVel: Float?,
        romCm: Float,
        maxFwdCm: Float,
        maxBackCm: Float,
        totalDriftCm: Float,
        strictIpf: Boolean,
        lang: AppLanguage,
        issues: MutableList<String>,
        highlights: MutableList<String>
    ): RepMetrics {
        val isProfile = cameraView == CameraView.PROFILE
        var minElbowDeg = Float.POSITIVE_INFINITY
        var bottomForearmDev = 0f
        var lockoutElbowDeg = 0f

        for (i in seg.startIdx..seg.endIdx) {
            val p = poses[i] ?: continue
            val shoulder = p.shoulder(activeSide) ?: p.leftShoulder ?: p.rightShoulder
            val elbow = p.elbow(activeSide) ?: p.leftElbow ?: p.rightElbow
            val wrist = p.wrist(activeSide) ?: p.leftWrist ?: p.rightWrist

            if (shoulder != null && elbow != null && wrist != null) {
                val elbowAng = GeometryUtils.jointAngleDeg(shoulder, elbow, wrist, aspectRatio)
                if (elbowAng < minElbowDeg) minElbowDeg = elbowAng
                if (i >= seg.endIdx - 3 && elbowAng > lockoutElbowDeg) {
                    lockoutElbowDeg = elbowAng
                }
            }
            if (isProfile && elbow != null && wrist != null && i == seg.turnaroundIdx) {
                bottomForearmDev = GeometryUtils.angleFromVerticalUpDeg(elbow, wrist, aspectRatio)
            }
        }

        val bottomBar = barPoints[seg.turnaroundIdx]
        val endBar = barPoints[seg.endIdx]
        val jCurveCm = if (isProfile && bottomBar != null && endBar != null) {
            abs(endBar.x - bottomBar.x) * aspectRatio * cmPerNormY
        } else null

        var verdict = Verdict.GOOD_LIFT

        val pauseCutoff = if (strictIpf) 0.45f else 0.25f
        val pStr = fmt2(pauseDurationSec)
        when {
            pauseDurationSec >= pauseCutoff -> {
                highlights += when (lang) {
                    AppLanguage.EN -> "Clear chest pause (${pStr}s)"
                    AppLanguage.DE -> "Saubere Pause auf der Brust (${pStr}s)"
                    AppLanguage.RU -> "Чёткая пауза на груди (${pStr}с)"
                }
            }
            pauseDurationSec >= 0.20f -> {
                verdict = Verdict.BORDERLINE
                issues += when (lang) {
                    AppLanguage.EN -> "Short chest pause (${pStr}s) — competition bench requires a distinct pause"
                    AppLanguage.DE -> "Kurze Brustpause (${pStr}s) — im Wettkampf ist ein klarer Stopp nötig"
                    AppLanguage.RU -> "Короткая пауза на груди (${pStr}с) — для соревновательного жима нужна чёткая фиксация"
                }
            }
            else -> {
                verdict = if (strictIpf) Verdict.NO_LIFT else Verdict.BORDERLINE
                issues += when (lang) {
                    AppLanguage.EN -> "Touch-and-go / no pause on chest (${pStr}s)"
                    AppLanguage.DE -> "Touch-and-Go / keine Pause auf der Brust (${pStr}s)"
                    AppLanguage.RU -> "Жим в отбив / без паузы (${pStr}с)"
                }
            }
        }

        // In front/foot-end view, locked-out arms foreshorten in 2D (~135-155 deg), so only fail clearly bent elbows
        val lockoutFailMaxDeg = if (isProfile) 158f else 128f
        if (lockoutElbowDeg in 60f..lockoutFailMaxDeg) {
            verdict = Verdict.NO_LIFT
            issues += when (lang) {
                AppLanguage.EN -> "Incomplete elbow lockout at top (${lockoutElbowDeg.toInt()}°)"
                AppLanguage.DE -> "Kein voller Ellbogen-Lockout oben (${lockoutElbowDeg.toInt()}°)"
                AppLanguage.RU -> "Нет полного локаута локтей вверху (${lockoutElbowDeg.toInt()}°)"
            }
        } else if (lockoutElbowDeg >= if (isProfile) 165f else 140f) {
            highlights += when (lang) {
                AppLanguage.EN -> "Solid elbow lockout (${lockoutElbowDeg.toInt()}°)"
                AppLanguage.DE -> "Sicherer Lockout (${lockoutElbowDeg.toInt()}°)"
                AppLanguage.RU -> "Уверенный локаут (${lockoutElbowDeg.toInt()}°)"
            }
        }

        if (isProfile && bottomForearmDev in 18f..65f) {
            if (verdict == Verdict.GOOD_LIFT) verdict = Verdict.BORDERLINE
            issues += when (lang) {
                AppLanguage.EN -> "Forearm off vertical by ${bottomForearmDev.toInt()}° at chest"
                AppLanguage.DE -> "Unterarm im unteren Punkt um ${bottomForearmDev.toInt()}° aus der Vertikalen"
                AppLanguage.RU -> "Предплечье завалено от вертикали на ${bottomForearmDev.toInt()}° в нижней точке"
            }
        }

        return RepMetrics(
            repNumber = seg.repNumber,
            startFrameIdx = seg.startIdx,
            turnaroundFrameIdx = seg.turnaroundIdx,
            endFrameIdx = seg.endIdx,
            startTimeSec = startTimeSec,
            endTimeSec = endTimeSec,
            eccentricDurationSec = eccentricSec,
            pauseDurationSec = pauseDurationSec,
            concentricDurationSec = concentricSec,
            peakConcentricVelocityMps = peakVel,
            meanConcentricVelocityMps = meanVel,
            romCm = romCm,
            maxForwardDriftCm = maxFwdCm,
            maxBackwardDriftCm = maxBackCm,
            totalHorizontalDriftCm = totalDriftCm,
            benchPauseSec = pauseDurationSec,
            minElbowAngleDeg = if (minElbowDeg.isFinite()) minElbowDeg else null,
            forearmDeviationDeg = if (bottomForearmDev in 1f..65f) bottomForearmDev else null,
            lockoutElbowAngleDeg = if (lockoutElbowDeg >= 60f) lockoutElbowDeg else null,
            jCurveTowardHeadCm = jCurveCm,
            verdict = verdict,
            issues = issues,
            highlights = highlights
        )
    }

    private fun evaluateDeadliftRep(
        seg: RepSegmenter.RawRepSegment,
        poses: List<PoseLandmarks?>,
        velSeries: SignalSmoothing.ValidatedSeries,
        activeSide: BodySide,
        aspectRatio: Float,
        cmPerNormY: Float,
        startTimeSec: Float,
        endTimeSec: Float,
        eccentricSec: Float,
        pauseDurationSec: Float,
        concentricSec: Float,
        peakVel: Float?,
        meanVel: Float?,
        romCm: Float,
        maxFwdCm: Float,
        maxBackCm: Float,
        totalDriftCm: Float,
        strictIpf: Boolean,
        lang: AppLanguage,
        issues: MutableList<String>,
        highlights: MutableList<String>
    ): RepMetrics {
        val startPose = poses[seg.startIdx]
        val startShoulder = startPose?.shoulder(activeSide) ?: startPose?.leftShoulder ?: startPose?.rightShoulder
        val startHip = startPose?.hip(activeSide) ?: startPose?.leftHip ?: startPose?.rightHip
        val startBackAngle = if (startShoulder != null && startHip != null) {
            GeometryUtils.angleFromHorizontalDeg(startHip, startShoulder, aspectRatio)
        } else null

        val topLo = max(seg.startIdx, seg.turnaroundIdx - 3)
        val topHi = min(seg.endIdx, seg.turnaroundIdx + 3)
        var maxLockoutHip = 0f
        var maxLockoutKnee = 0f
        for (i in topLo..topHi) {
            val p = poses[i] ?: continue
            val s = p.shoulder(activeSide) ?: p.leftShoulder ?: p.rightShoulder
            val h = p.hip(activeSide) ?: p.leftHip ?: p.rightHip
            val k = p.knee(activeSide) ?: p.leftKnee ?: p.rightKnee
            val a = p.ankle(activeSide) ?: p.leftAnkle ?: p.rightAnkle
            if (s != null && h != null && k != null) {
                val hipAng = GeometryUtils.jointAngleDeg(s, h, k, aspectRatio)
                if (hipAng > maxLockoutHip) maxLockoutHip = hipAng
            }
            if (h != null && k != null && a != null) {
                val kneeAng = GeometryUtils.jointAngleDeg(h, k, a, aspectRatio)
                if (kneeAng > maxLockoutKnee) maxLockoutKnee = kneeAng
            }
        }

        val earlyIdx = min(seg.turnaroundIdx, seg.startIdx + max(2, (seg.turnaroundIdx - seg.startIdx) / 3))
        val earlyPose = poses[earlyIdx]
        val earlyShoulder = earlyPose?.shoulder(activeSide) ?: earlyPose?.leftShoulder ?: earlyPose?.rightShoulder
        val earlyHip = earlyPose?.hip(activeSide) ?: earlyPose?.leftHip ?: earlyPose?.rightHip
        val hipsShotUpEarly = if (startHip != null && earlyHip != null && startShoulder != null && earlyShoulder != null) {
            val hipRiseCm = (startHip.y - earlyHip.y) * cmPerNormY
            val shoulderRiseCm = (startShoulder.y - earlyShoulder.y) * cmPerNormY
            hipRiseCm > 6.0f && (hipRiseCm - shoulderRiseCm) > 5.5f
        } else false

        var hitchingDetected = false
        val pullLen = seg.turnaroundIdx - seg.startIdx
        if (pullLen >= 8) {
            val midLo = seg.startIdx + pullLen / 4
            val midHi = seg.turnaroundIdx - pullLen / 4
            var negativeRun = 0
            for (i in midLo..midHi) {
                if (velSeries.valid[i] && velSeries.values[i] < -0.16f) {
                    negativeRun++
                    if (negativeRun >= 3) {
                        hitchingDetected = true
                        break
                    }
                } else {
                    negativeRun = 0
                }
            }
        }

        var verdict = Verdict.GOOD_LIFT

        val lockoutHipCutoff = if (strictIpf) 166f else 160f
        val lockoutKneeCutoff = if (strictIpf) 166f else 160f

        if (maxLockoutHip in 1f..lockoutHipCutoff) {
            verdict = Verdict.NO_LIFT
            issues += when (lang) {
                AppLanguage.EN -> "Incomplete hip lockout at top (${maxLockoutHip.toInt()}°)"
                AppLanguage.DE -> "Hüfte oben nicht vollständig gestreckt (${maxLockoutHip.toInt()}°)"
                AppLanguage.RU -> "Недотяг в тазу на локауте (${maxLockoutHip.toInt()}°)"
            }
        }
        if (maxLockoutKnee in 1f..lockoutKneeCutoff) {
            verdict = Verdict.NO_LIFT
            issues += when (lang) {
                AppLanguage.EN -> "Soft knees at lockout (${maxLockoutKnee.toInt()}°)"
                AppLanguage.DE -> "Weiche Knie im Lockout (${maxLockoutKnee.toInt()}°)"
                AppLanguage.RU -> "Мягкие колени в верхней точке (${maxLockoutKnee.toInt()}°)"
            }
        }
        if (maxLockoutHip >= lockoutHipCutoff && maxLockoutKnee >= lockoutKneeCutoff) {
            highlights += when (lang) {
                AppLanguage.EN -> "Clean lockout (hips ${maxLockoutHip.toInt()}°, knees ${maxLockoutKnee.toInt()}°)"
                AppLanguage.DE -> "Sauberer Lockout (Hüfte ${maxLockoutHip.toInt()}°, Knie ${maxLockoutKnee.toInt()}°)"
                AppLanguage.RU -> "Чёткий локаут (таз ${maxLockoutHip.toInt()}°, колени ${maxLockoutKnee.toInt()}°)"
            }
        }
        if (hitchingDetected) {
            verdict = Verdict.NO_LIFT
            issues += when (lang) {
                AppLanguage.EN -> "Downward bar dip / hitching detected during the pull"
                AppLanguage.DE -> "Absacken der Hantel / Hitching während des Zuges erkannt"
                AppLanguage.RU -> "Замечено проседание грифа / подбив по ходу подъёма"
            }
        }
        if (hipsShotUpEarly) {
            if (verdict == Verdict.GOOD_LIFT) verdict = Verdict.BORDERLINE
            issues += when (lang) {
                AppLanguage.EN -> "Hips shoot up before bar breaks off — pull the slack out and engage lats"
                AppLanguage.DE -> "Hüfte schießt vor dem Abheben hoch — Spannung aufbauen und Lat aktivieren"
                AppLanguage.RU -> "Таз улетает вверх раньше отрыва штанги — выбери люфт грифа и напряги широчайшие на старте"
            }
        }
        if (maxFwdCm > 7.5f) {
            if (verdict == Verdict.GOOD_LIFT) verdict = Verdict.BORDERLINE
            issues += when (lang) {
                AppLanguage.EN -> "Bar drifts forward off shins by ${fmt1(maxFwdCm)} cm"
                AppLanguage.DE -> "Hantel wandert ${fmt1(maxFwdCm)} cm von den Schienbeinen weg"
                AppLanguage.RU -> "Гриф уходит от голеней вперёд на ${fmt1(maxFwdCm)} см"
            }
        } else if (totalDriftCm in 0.1f..6.5f) {
            highlights += when (lang) {
                AppLanguage.EN -> "Bar stays tight along legs (${fmt1(totalDriftCm)} cm spread)"
                AppLanguage.DE -> "Hantel bleibt eng an den Beinen (${fmt1(totalDriftCm)} cm Abweichung)"
                AppLanguage.RU -> "Гриф идёт плотно вдоль ног (отклонение ${fmt1(totalDriftCm)} см)"
            }
        }

        return RepMetrics(
            repNumber = seg.repNumber,
            startFrameIdx = seg.startIdx,
            turnaroundFrameIdx = seg.turnaroundIdx,
            endFrameIdx = seg.endIdx,
            startTimeSec = startTimeSec,
            endTimeSec = endTimeSec,
            eccentricDurationSec = eccentricSec,
            pauseDurationSec = pauseDurationSec,
            concentricDurationSec = concentricSec,
            peakConcentricVelocityMps = peakVel,
            meanConcentricVelocityMps = meanVel,
            romCm = romCm,
            maxForwardDriftCm = maxFwdCm,
            maxBackwardDriftCm = maxBackCm,
            totalHorizontalDriftCm = totalDriftCm,
            startBackAngleDeg = startBackAngle,
            lockoutHipAngleDeg = if (maxLockoutHip > 0f) maxLockoutHip else null,
            lockoutKneeAngleDeg = if (maxLockoutKnee > 0f) maxLockoutKnee else null,
            hipsShotUpEarly = hipsShotUpEarly,
            hitchingDetected = hitchingDetected,
            verdict = verdict,
            issues = issues,
            highlights = highlights
        )
    }

    fun formatSignedDeg(deg: Float): String {
        val sign = if (deg > 0.05f) "+" else ""
        return "$sign${String.format(Locale.US, "%.1f", deg)}°"
    }

    private fun fmt1(v: Float): String = String.format(Locale.US, "%.1f", v)
    private fun fmt2(v: Float): String = String.format(Locale.US, "%.2f", v)
}
