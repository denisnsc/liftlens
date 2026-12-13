package com.liftlens.app.domain.biomechanics

import com.liftlens.app.domain.model.AnalysisConfig
import com.liftlens.app.domain.model.AnalyzedFrame
import com.liftlens.app.domain.model.AppLanguage
import com.liftlens.app.domain.model.BodySide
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
import kotlin.math.max
import kotlin.math.min

/**
 * Core offline powerlifting biomechanics analyzer for Squat, Bench Press, and Deadlift.
 * Supports single-rep and multi-rep videos across profile, 3/4, and front camera angles,
 * with localized EN / DE / RU technique feedback.
 */
object PowerliftingAnalyzer {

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
                videoWidth = safeWidth,
                videoHeight = safeHeight,
                durationSec = 0f,
                cmPerNormY = config.lifterHeightCm / 0.72f,
                frames = emptyList(),
                reps = emptyList(),
                overallVerdict = Verdict.BORDERLINE,
                reportText = emptyMsg
            )
        }

        val n = rawFrames.size
        val timestampsUs = LongArray(n) { rawFrames[it].timestampUs }
        val durationSec = ((timestampsUs.last() - timestampsUs.first()).coerceAtLeast(0L)) / 1_000_000f

        val smoothedPoses = SignalSmoothing.smoothPoseSequence(
            rawFrames.map { it.pose },
            radius = 2,
            maxGapFrames = 24
        )

        val orientation = LiftClassifier.detectOrientation(smoothedPoses, aspectRatio)
        val activeSide = orientation.activeSide
        val facingRight = orientation.facingRight
        val isFrontView = orientation.isFrontView

        val detectedLift = if (config.selectedLift == LiftType.AUTO) {
            LiftClassifier.classifyLift(smoothedPoses, activeSide, aspectRatio)
        } else {
            config.selectedLift
        }

        val cmPerNormY = estimateCmPerNormY(smoothedPoses, activeSide, aspectRatio, config.lifterHeightCm)
        val calibratedFemurNormY = (config.lifterHeightCm * 0.245f) / cmPerNormY

        // 4. Build smoothed bar trajectory (pose anchor + tightly gated visual refinement if close)
        val rawBarPoints = List(n) { i ->
            val poseAnchor = deriveBarAnchor(smoothedPoses[i], detectedLift, activeSide, isFrontView)
            val refined = rawFrames[i].refinedBarPoint
            if (refined != null && poseAnchor != null && !isFrontView) {
                val dist = GeometryUtils.distanceNormY(refined, poseAnchor, aspectRatio)
                if (dist <= 0.045f) refined else poseAnchor
            } else {
                poseAnchor ?: refined
            }
        }
        val smoothedBarPoints = SignalSmoothing.smoothPoints(rawBarPoints, radius = 2, maxGapFrames = 18)

        val barX = FloatArray(n)
        val barY = FloatArray(n)
        val validMask = BooleanArray(n)
        var lastValidX = 0.5f
        var lastValidY = 0.5f
        for (i in 0 until n) {
            val pt = smoothedBarPoints[i]
            if (pt != null) {
                barX[i] = pt.x
                barY[i] = pt.y
                validMask[i] = true
                lastValidX = pt.x
                lastValidY = pt.y
            } else {
                barX[i] = lastValidX
                barY[i] = lastValidY
                validMask[i] = false
            }
        }
        val smoothBarY = SignalSmoothing.smoothFloatSeries(barY, radius = 2)
        val velocityMps = SignalSmoothing.computeUpwardVelocity(smoothBarY, timestampsUs, cmPerNormY)

        val minRomCm = when (detectedLift) {
            LiftType.BENCH -> 16f
            LiftType.SQUAT -> 26f
            LiftType.DEADLIFT -> 24f
            LiftType.AUTO -> 24f
        }
        val minRomNormY = (minRomCm / cmPerNormY).coerceIn(0.055f, 0.28f)
        val maxHorizSpanNormY = (38f / cmPerNormY).coerceIn(0.08f, 0.25f)
        val rawSegments = RepSegmenter.segmentReps(
            liftType = detectedLift,
            barY = smoothBarY,
            barX = barX,
            timestampsUs = timestampsUs,
            validMask = validMask,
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
            if (detectedLift == LiftType.DEADLIFT) {
                val startPose = smoothedPoses[seg.startIdx]
                val s = startPose?.shoulder(activeSide) ?: startPose?.leftShoulder ?: startPose?.rightShoulder
                val h = startPose?.hip(activeSide) ?: startPose?.leftHip ?: startPose?.rightHip
                if (s != null && h != null) {
                    val startBack = GeometryUtils.angleFromHorizontalDeg(h, s, aspectRatio)
                    if (startBack > 68f) continue
                }
            }

            val assignedNumber = repMetricsList.size + 1
            val numberedSeg = seg.copy(repNumber = assignedNumber)

            val repMetrics = analyzeSingleRep(
                liftType = detectedLift,
                seg = numberedSeg,
                poses = smoothedPoses,
                barPoints = smoothedBarPoints,
                timestampsUs = timestampsUs,
                velocityMps = velocityMps,
                activeSide = activeSide,
                facingRight = facingRight,
                isFrontView = isFrontView,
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
            val angles = computeFrameAngles(pose, detectedLift, activeSide, aspectRatio, calibratedFemurNormY)
            val driftCm = if (bar != null) {
                GeometryUtils.signedForwardDriftNormY(bar.x, frameRefX[i], facingRight, aspectRatio) * cmPerNormY
            } else {
                0f
            }

            val liveVerdict = if (detectedLift == LiftType.SQUAT && angles.primaryAngleDeg != null &&
                (framePhases[i] == MovementPhase.BOTTOM_PAUSE || framePhases[i] == MovementPhase.ECCENTRIC)
            ) {
                when {
                    angles.primaryAngleDeg <= -2f -> Verdict.GOOD_LIFT
                    angles.primaryAngleDeg <= 3f -> Verdict.BORDERLINE
                    else -> frameInstantVerdicts[i]
                }
            } else {
                frameInstantVerdicts[i]
            }

            AnalyzedFrame(
                timestampUs = timestampsUs[i],
                pose = pose,
                barPoint = bar,
                phase = framePhases[i],
                repNumber = frameRepNumbers[i],
                velocityMps = velocityMps[i],
                primaryAngleDeg = angles.primaryAngleDeg,
                secondaryAngleDeg = angles.secondaryAngleDeg,
                kneeAngleDeg = angles.kneeAngleDeg,
                barDriftCm = driftCm,
                instantVerdict = liveVerdict
            )
        }

        val overallVerdict = when {
            repMetricsList.isEmpty() -> Verdict.BORDERLINE
            repMetricsList.all { it.verdict == Verdict.GOOD_LIFT } -> Verdict.GOOD_LIFT
            repMetricsList.any { it.verdict == Verdict.NO_LIFT } -> Verdict.NO_LIFT
            else -> Verdict.BORDERLINE
        }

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

    private data class FrameAngles(
        val primaryAngleDeg: Float?,
        val secondaryAngleDeg: Float?,
        val kneeAngleDeg: Float?
    )

    private fun computeFrameAngles(
        pose: PoseLandmarks?,
        liftType: LiftType,
        side: BodySide,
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
                val depthDeg = if (hip != null && knee != null) {
                    GeometryUtils.squatHipToParallelSignedDeg(hip, knee, aspectRatio, calibratedFemurNormY)
                } else null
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

    fun deriveBarAnchor(
        pose: PoseLandmarks?,
        liftType: LiftType,
        side: BodySide,
        isFrontView: Boolean = false
    ): Point2D? {
        if (pose == null) return null

        if (isFrontView) {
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
                LiftType.BENCH, LiftType.DEADLIFT -> {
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
                        lw != null -> Point2D(
                            x = centerX ?: lw.x,
                            y = lw.y,
                            confidence = lw.confidence * 0.85f
                        )
                        rw != null -> Point2D(
                            x = centerX ?: rw.x,
                            y = rw.y,
                            confidence = rw.confidence * 0.85f
                        )
                        else -> null
                    }
                }
            }
        }

        val shoulder = pose.shoulder(side) ?: pose.leftShoulder ?: pose.rightShoulder
        val wrist = pose.wrist(side)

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
            LiftType.BENCH, LiftType.DEADLIFT -> {
                wrist ?: pose.leftWrist ?: pose.rightWrist
            }
        }
    }

    private fun estimateCmPerNormY(
        poses: List<PoseLandmarks?>,
        side: BodySide,
        aspectRatio: Float,
        lifterHeightCm: Float
    ): Float {
        val estimates = mutableListOf<Float>()
        val expectedTorsoCm = lifterHeightCm * 0.295f
        val expectedFemurCm = lifterHeightCm * 0.245f

        for (pose in poses) {
            if (pose == null) continue
            val shoulder = pose.shoulder(side) ?: pose.leftShoulder ?: pose.rightShoulder
            val hip = pose.hip(side) ?: pose.leftHip ?: pose.rightHip
            val knee = pose.knee(side) ?: pose.leftKnee ?: pose.rightKnee
            if (shoulder != null && hip != null) {
                val torsoNorm = GeometryUtils.distanceNormY(shoulder, hip, aspectRatio)
                if (torsoNorm in 0.08f..0.55f) {
                    estimates += expectedTorsoCm / torsoNorm
                }
            }
            if (hip != null && knee != null) {
                val femurNorm = GeometryUtils.distanceNormY(hip, knee, aspectRatio)
                if (femurNorm in 0.06f..0.45f) {
                    estimates += expectedFemurCm / femurNorm
                }
            }
        }
        if (estimates.isEmpty()) return lifterHeightCm / 0.70f
        estimates.sort()
        return estimates[estimates.size / 2].coerceIn(110f, 650f)
    }

    private fun analyzeSingleRep(
        liftType: LiftType,
        seg: RepSegmenter.RawRepSegment,
        poses: List<PoseLandmarks?>,
        barPoints: List<Point2D?>,
        timestampsUs: LongArray,
        velocityMps: FloatArray,
        activeSide: BodySide,
        facingRight: Boolean,
        isFrontView: Boolean,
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
            concentricRange = seg.startIdx..seg.turnaroundIdx
        } else {
            eccentricSec = ((timestampsUs[seg.pauseStartIdx] - timestampsUs[seg.startIdx]).coerceAtLeast(0L)) / 1_000_000f
            concentricSec = ((timestampsUs[seg.endIdx] - timestampsUs[seg.pauseEndIdx]).coerceAtLeast(0L)) / 1_000_000f
            concentricRange = seg.turnaroundIdx..seg.endIdx
        }

        var peakVel = 0f
        var velSum = 0f
        var velCount = 0
        for (i in concentricRange) {
            val v = velocityMps[i]
            if (v > 0.03f) {
                if (v > peakVel) peakVel = v
                velSum += v
                velCount++
            }
        }
        val meanVel = if (velCount > 0) velSum / velCount else 0f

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
                seg, poses, activeSide, isFrontView, aspectRatio, calibratedFemurNormY,
                startTimeSec, endTimeSec, eccentricSec, pauseDurationSec, concentricSec,
                peakVel, meanVel, romCm, maxFwdCm, maxBackCm, totalDriftCm, strictIpf, lang, issues, highlights
            )
            LiftType.BENCH -> evaluateBenchRep(
                seg, poses, barPoints, activeSide, isFrontView, aspectRatio, cmPerNormY,
                startTimeSec, endTimeSec, eccentricSec, pauseDurationSec, concentricSec,
                peakVel, meanVel, romCm, maxFwdCm, maxBackCm, totalDriftCm, strictIpf, lang, issues, highlights
            )
            LiftType.DEADLIFT -> evaluateDeadliftRep(
                seg, poses, velocityMps, activeSide, aspectRatio, cmPerNormY,
                startTimeSec, endTimeSec, eccentricSec, pauseDurationSec, concentricSec,
                peakVel, meanVel, romCm, maxFwdCm, maxBackCm, totalDriftCm, strictIpf, lang, issues, highlights
            )
        }
    }

    private fun evaluateSquatRep(
        seg: RepSegmenter.RawRepSegment,
        poses: List<PoseLandmarks?>,
        activeSide: BodySide,
        isFrontView: Boolean,
        aspectRatio: Float,
        calibratedFemurNormY: Float,
        startTimeSec: Float,
        endTimeSec: Float,
        eccentricSec: Float,
        pauseDurationSec: Float,
        concentricSec: Float,
        peakVel: Float,
        meanVel: Float,
        romCm: Float,
        maxFwdCm: Float,
        maxBackCm: Float,
        totalDriftCm: Float,
        strictIpf: Boolean,
        lang: AppLanguage,
        issues: MutableList<String>,
        highlights: MutableList<String>
    ): RepMetrics {
        val windowLo = max(seg.startIdx, seg.turnaroundIdx - 3)
        val windowHi = min(seg.endIdx, seg.turnaroundIdx + 3)

        val fallbackKnee = findNearestKnee(poses, seg.turnaroundIdx, seg.startIdx, seg.endIdx, activeSide)

        var minDepthDeg = Float.POSITIVE_INFINITY
        var maxTorsoLean = 0f
        var minKneeDeg = Float.POSITIVE_INFINITY
        val bottomLeans = mutableListOf<Float>()

        for (i in seg.startIdx..seg.endIdx) {
            val p = poses[i] ?: continue
            val shoulder = p.shoulder(activeSide) ?: p.leftShoulder ?: p.rightShoulder
            val hip = p.hip(activeSide) ?: p.leftHip ?: p.rightHip
            val knee = p.knee(activeSide) ?: p.leftKnee ?: p.rightKnee
            val ankle = p.ankle(activeSide) ?: p.leftAnkle ?: p.rightAnkle

            if (hip != null && i in windowLo..windowHi) {
                val effectiveKnee = knee ?: fallbackKnee
                if (effectiveKnee != null) {
                    val depth = GeometryUtils.squatHipToParallelSignedDeg(
                        hip, effectiveKnee, aspectRatio, calibratedFemurNormY
                    )
                    if (depth < minDepthDeg) minDepthDeg = depth
                }
            }
            if (hip != null && shoulder != null) {
                val lean = GeometryUtils.angleFromVerticalUpDeg(hip, shoulder, aspectRatio)
                if (lean > maxTorsoLean) maxTorsoLean = lean
                if (i in windowLo..windowHi) bottomLeans += lean
            }
            if (hip != null && knee != null && ankle != null) {
                val kneeAng = GeometryUtils.jointAngleDeg(hip, knee, ankle, aspectRatio)
                if (kneeAng < minKneeDeg) minKneeDeg = kneeAng
            }
        }

        val bottomTorsoLean = if (bottomLeans.isNotEmpty()) {
            bottomLeans.sorted()[bottomLeans.size / 2]
        } else 0f
        val earlyAscentEnd = min(seg.endIdx, seg.turnaroundIdx + max(2, (seg.endIdx - seg.turnaroundIdx) / 2))
        var maxEarlyAscentLean = bottomTorsoLean
        for (i in seg.turnaroundIdx..earlyAscentEnd) {
            val p = poses[i] ?: continue
            val shoulder = p.shoulder(activeSide) ?: p.leftShoulder ?: p.rightShoulder
            val hip = p.hip(activeSide) ?: p.leftHip ?: p.rightHip
            if (shoulder != null && hip != null) {
                val lean = GeometryUtils.angleFromVerticalUpDeg(hip, shoulder, aspectRatio)
                if (lean > maxEarlyAscentLean) maxEarlyAscentLean = lean
            }
        }
        val hipRiseBeforeShoulders = !isFrontView &&
            maxEarlyAscentLean >= 38f &&
            (maxEarlyAscentLean - bottomTorsoLean) >= 12f

        val depthValue = if (minDepthDeg.isFinite()) minDepthDeg else null
        val kneeValue = if (minKneeDeg.isFinite()) minKneeDeg else null

        var verdict = Verdict.GOOD_LIFT

        val goodDepthCutoff = if (strictIpf) -2.0f else 0.0f
        val borderlineCutoff = if (strictIpf) 2.5f else 4.5f

        if (depthValue != null) {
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
                    verdict = Verdict.BORDERLINE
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

        if (!isFrontView && maxTorsoLean > 52f) {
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
        if (isFrontView) {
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
        } else {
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
            maxTorsoLeanDeg = if (!isFrontView && maxTorsoLean > 0f) maxTorsoLean else null,
            minKneeAngleDeg = kneeValue,
            hipRiseBeforeShoulders = hipRiseBeforeShoulders,
            verdict = verdict,
            issues = issues,
            highlights = highlights
        )
    }

    private fun findNearestKnee(
        poses: List<PoseLandmarks?>,
        centerIdx: Int,
        startIdx: Int,
        endIdx: Int,
        side: BodySide
    ): Point2D? {
        val maxRadius = max(centerIdx - startIdx, endIdx - centerIdx).coerceAtLeast(30)
        for (d in 0..maxRadius) {
            val lo = centerIdx - d
            if (lo >= 0) {
                val p = poses[lo]
                val k = p?.knee(side) ?: p?.leftKnee ?: p?.rightKnee
                if (k != null) return k
            }
            val hi = centerIdx + d
            if (hi < poses.size) {
                val p = poses[hi]
                val k = p?.knee(side) ?: p?.leftKnee ?: p?.rightKnee
                if (k != null) return k
            }
        }
        return null
    }

    private fun evaluateBenchRep(
        seg: RepSegmenter.RawRepSegment,
        poses: List<PoseLandmarks?>,
        barPoints: List<Point2D?>,
        activeSide: BodySide,
        isFrontView: Boolean,
        aspectRatio: Float,
        cmPerNormY: Float,
        startTimeSec: Float,
        endTimeSec: Float,
        eccentricSec: Float,
        pauseDurationSec: Float,
        concentricSec: Float,
        peakVel: Float,
        meanVel: Float,
        romCm: Float,
        maxFwdCm: Float,
        maxBackCm: Float,
        totalDriftCm: Float,
        strictIpf: Boolean,
        lang: AppLanguage,
        issues: MutableList<String>,
        highlights: MutableList<String>
    ): RepMetrics {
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
            if (!isFrontView && elbow != null && wrist != null && i == seg.turnaroundIdx) {
                bottomForearmDev = GeometryUtils.angleFromVerticalUpDeg(elbow, wrist, aspectRatio)
            }
        }

        val bottomBar = barPoints[seg.turnaroundIdx]
        val endBar = barPoints[seg.endIdx]
        val jCurveCm = if (!isFrontView && bottomBar != null && endBar != null) {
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

        if (lockoutElbowDeg in 60f..158f) {
            verdict = Verdict.NO_LIFT
            issues += when (lang) {
                AppLanguage.EN -> "Incomplete elbow lockout at top (${lockoutElbowDeg.toInt()}°)"
                AppLanguage.DE -> "Kein voller Ellbogen-Lockout oben (${lockoutElbowDeg.toInt()}°)"
                AppLanguage.RU -> "Нет полного локаута локтей вверху (${lockoutElbowDeg.toInt()}°)"
            }
        } else if (lockoutElbowDeg >= 165f) {
            highlights += when (lang) {
                AppLanguage.EN -> "Solid elbow lockout (${lockoutElbowDeg.toInt()}°)"
                AppLanguage.DE -> "Sicherer Lockout (${lockoutElbowDeg.toInt()}°)"
                AppLanguage.RU -> "Уверенный локаут (${lockoutElbowDeg.toInt()}°)"
            }
        }

        if (!isFrontView && bottomForearmDev in 18f..65f) {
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
        velocityMps: FloatArray,
        activeSide: BodySide,
        aspectRatio: Float,
        cmPerNormY: Float,
        startTimeSec: Float,
        endTimeSec: Float,
        eccentricSec: Float,
        pauseDurationSec: Float,
        concentricSec: Float,
        peakVel: Float,
        meanVel: Float,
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
                if (velocityMps[i] < -0.16f) {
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
