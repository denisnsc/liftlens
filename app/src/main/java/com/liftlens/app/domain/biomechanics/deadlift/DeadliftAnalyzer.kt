package com.liftlens.app.domain.biomechanics.deadlift

import com.liftlens.app.domain.biomechanics.Geometry3DUtils
import com.liftlens.app.domain.biomechanics.GeometryUtils
import com.liftlens.app.domain.biomechanics.RepSegmenter
import com.liftlens.app.domain.biomechanics.SignalSmoothing
import com.liftlens.app.domain.biomechanics.common.BiomechanicsCommon
import com.liftlens.app.domain.biomechanics.common.FrameAngles
import com.liftlens.app.domain.biomechanics.common.RepCommonStats
import com.liftlens.app.domain.localization.TextProvider
import com.liftlens.app.domain.model.BodySide
import com.liftlens.app.domain.model.CameraView
import com.liftlens.app.domain.model.Point2D
import com.liftlens.app.domain.model.PoseLandmarks
import com.liftlens.app.domain.model.PoseLandmarks3D
import com.liftlens.app.domain.model.RepMetrics
import com.liftlens.app.domain.model.Verdict
import kotlin.math.max
import kotlin.math.min

/**
 * Deadlift biomechanics: bar anchoring, start back angle, hip/knee lockout,
 * early hip rise, hitching detection, and bar tightness off shins.
 */
object DeadliftAnalyzer {

    fun deriveBarAnchor(
        pose: PoseLandmarks,
        side: BodySide,
        isFrontOrOblique: Boolean
    ): Point2D? {
        if (isFrontOrOblique) {
            val lw = pose.leftWrist
            val rw = pose.rightWrist
            val ls = pose.leftShoulder
            val rs = pose.rightShoulder
            val centerX = when {
                ls != null && rs != null -> (ls.x + rs.x) * 0.5f
                else -> (ls ?: rs)?.x
            }
            return when {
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
        return pose.wrist(side) ?: pose.leftWrist ?: pose.rightWrist
    }

    internal fun isValidRepSegment(
        seg: RepSegmenter.RawRepSegment,
        poses: List<PoseLandmarks?>,
        activeSide: BodySide,
        aspectRatio: Float,
        poses3d: List<PoseLandmarks3D?> = emptyList(),
        useDedicatedPlateDetector: Boolean = false
    ): Boolean {
        val startPose3d = poses3d.getOrNull(seg.startIdx)
        val turnPose3d = poses3d.getOrNull(seg.turnaroundIdx)
        if (poses3d.isNotEmpty()) {
            // In 3D mode, require reliable lifter torso landmarks at start and top lockout so
            // walk-in / empty-frame plate glitches (uncMm > 280mm) are rejected cleanly.
            val s3 = startPose3d?.let { Geometry3DUtils.pickReliable(it.leftShoulder, it.rightShoulder, maxUncMm = 280f) }
            val h3 = startPose3d?.let { Geometry3DUtils.pickReliable(it.leftHip, it.rightHip, maxUncMm = 280f) }
            val topS3 = turnPose3d?.let { Geometry3DUtils.pickReliable(it.leftShoulder, it.rightShoulder, maxUncMm = 280f) }
            val topH3 = turnPose3d?.let { Geometry3DUtils.pickReliable(it.leftHip, it.rightHip, maxUncMm = 280f) }
            if (s3 == null || h3 == null || topS3 == null || topH3 == null) return false
            val startBack3d = Geometry3DUtils.angleFromHorizontal3DDeg(h3, s3)
            if (startBack3d > 68f) return false
            // Lifter's shoulders must actually rise materially from setup to lockout (>= 12 cm)
            if ((s3.yMm - topS3.yMm) < 120f) return false
            // When tracking bar via wrists (no dedicated plate detector), reject post-set empty-handed
            // stand-ups (e.g. unfastening a lever belt / reaching for camera) where hands rise high above hips.
            if (!useDedicatedPlateDetector) {
                val topW3 = turnPose3d.let { Geometry3DUtils.pickReliable(it.leftWrist, it.rightWrist, maxUncMm = 280f) }
                if (topW3 != null) {
                    val torsoMm = Geometry3DUtils.distanceMm(topS3, topH3).coerceAtLeast(250f)
                    val wristAboveHipMm = topH3.yMm - topW3.yMm
                    if (wristAboveHipMm > torsoMm * 0.28f) return false
                }
            }
            return true
        }
        val startPose = poses[seg.startIdx] ?: return true
        val s = startPose.shoulder(activeSide) ?: startPose.leftShoulder ?: startPose.rightShoulder
        val h = startPose.hip(activeSide) ?: startPose.leftHip ?: startPose.rightHip
        if (s != null && h != null) {
            val startBack = GeometryUtils.angleFromHorizontalDeg(h, s, aspectRatio)
            if (startBack > 68f) return false
        }
        if (!useDedicatedPlateDetector) {
            val turnPose = poses[seg.turnaroundIdx]
            val ts = turnPose?.shoulder(activeSide) ?: turnPose?.leftShoulder ?: turnPose?.rightShoulder
            val th = turnPose?.hip(activeSide) ?: turnPose?.leftHip ?: turnPose?.rightHip
            val tw = when {
                turnPose?.leftWrist != null && turnPose.rightWrist != null ->
                    Point2D((turnPose.leftWrist.x + turnPose.rightWrist.x) * 0.5f, (turnPose.leftWrist.y + turnPose.rightWrist.y) * 0.5f)
                else -> turnPose?.wrist(activeSide) ?: turnPose?.leftWrist ?: turnPose?.rightWrist
            }
            if (ts != null && th != null && tw != null) {
                val torsoNorm = GeometryUtils.distanceNormY(ts, th, aspectRatio).coerceAtLeast(0.08f)
                if ((th.y - tw.y) > torsoNorm * 0.28f) return false
            }
        }
        return true
    }

    internal fun computeFrameAngles(
        pose: PoseLandmarks,
        side: BodySide,
        aspectRatio: Float,
        pose3d: PoseLandmarks3D? = null
    ): FrameAngles {
        if (pose3d != null) {
            val sh3 = Geometry3DUtils.pickReliable(pose3d.leftShoulder, pose3d.rightShoulder)
            val hip3 = Geometry3DUtils.pickReliable(pose3d.leftHip, pose3d.rightHip)
            val back3d = if (hip3 != null && sh3 != null) Geometry3DUtils.angleFromHorizontal3DDeg(hip3, sh3) else null
            val hipAng3d = Geometry3DUtils.deadliftHipAngle3DDeg(pose3d, side)
            val knee3d = Geometry3DUtils.deadliftKneeAngle3DDeg(pose3d, side)
            if (back3d != null || hipAng3d != null || knee3d != null) {
                return FrameAngles(back3d, hipAng3d, knee3d)
            }
        }
        val shoulder = pose.shoulder(side) ?: pose.leftShoulder ?: pose.rightShoulder
        val hip = pose.hip(side) ?: pose.leftHip ?: pose.rightHip
        val knee = pose.knee(side) ?: pose.leftKnee ?: pose.rightKnee
        val backAngleHoriz = if (hip != null && shoulder != null) {
            GeometryUtils.angleFromHorizontalDeg(hip, shoulder, aspectRatio)
        } else null
        val hipAngle = if (shoulder != null && hip != null && knee != null) {
            GeometryUtils.jointAngleDeg(shoulder, hip, knee, aspectRatio)
        } else null
        val kneeAngle = BiomechanicsCommon.kneeAngleDeg(pose, side, aspectRatio)
        return FrameAngles(backAngleHoriz, hipAngle, kneeAngle)
    }

    internal fun evaluateRep(
        seg: RepSegmenter.RawRepSegment,
        poses: List<PoseLandmarks?>,
        barPoints: List<Point2D?>,
        velSeries: SignalSmoothing.ValidatedSeries,
        activeSide: BodySide,
        facingRight: Boolean,
        aspectRatio: Float,
        cmPerNormY: Float,
        common: RepCommonStats,
        strictIpf: Boolean,
        texts: TextProvider,
        poses3d: List<PoseLandmarks3D?> = emptyList(),
        cameraView: CameraView = CameraView.PROFILE
    ): RepMetrics {
        val issues = mutableListOf<String>()
        val highlights = mutableListOf<String>()

        var used3D = false
        val startPose3d = poses3d.getOrNull(seg.startIdx)
        val startSh3 = startPose3d?.let { Geometry3DUtils.pickReliable(it.leftShoulder, it.rightShoulder) }
        val startHip3 = startPose3d?.let { Geometry3DUtils.pickReliable(it.leftHip, it.rightHip) }

        val startPose = poses[seg.startIdx]
        val startShoulder = startPose?.shoulder(activeSide) ?: startPose?.leftShoulder ?: startPose?.rightShoulder
        val startHip = startPose?.hip(activeSide) ?: startPose?.leftHip ?: startPose?.rightHip
        val startBackAngle = when {
            startSh3 != null && startHip3 != null -> {
                used3D = true
                Geometry3DUtils.angleFromHorizontal3DDeg(startHip3, startSh3)
            }
            startShoulder != null && startHip != null -> GeometryUtils.angleFromHorizontalDeg(startHip, startShoulder, aspectRatio)
            else -> null
        }

        val topLo = min(seg.pauseStartIdx, max(seg.startIdx, seg.turnaroundIdx - 3))
        val topHi = max(seg.pauseEndIdx, min(seg.endIdx, seg.turnaroundIdx + 3))
        var maxLockoutHip = 0f
        var maxLockoutKnee = 0f
        var maxLockoutBack = 0f
        for (i in topLo..topHi) {
            val p3 = poses3d.getOrNull(i)
            if (p3 != null) {
                Geometry3DUtils.deadliftHipAngle3DDeg(p3, activeSide)?.let { hipAng ->
                    used3D = true
                    if (hipAng > maxLockoutHip) maxLockoutHip = hipAng
                }
                Geometry3DUtils.deadliftKneeAngle3DDeg(p3, activeSide)?.let { kneeAng ->
                    used3D = true
                    if (kneeAng > maxLockoutKnee) maxLockoutKnee = kneeAng
                }
                val sh3 = Geometry3DUtils.pickReliable(p3.leftShoulder, p3.rightShoulder)
                val hp3 = Geometry3DUtils.pickReliable(p3.leftHip, p3.rightHip)
                if (sh3 != null && hp3 != null) {
                    val backAng = Geometry3DUtils.angleFromHorizontal3DDeg(hp3, sh3)
                    if (backAng > maxLockoutBack) maxLockoutBack = backAng
                }
                continue
            }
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
            if (s != null && h != null) {
                val backAng = GeometryUtils.angleFromHorizontalDeg(h, s, aspectRatio)
                if (backAng > maxLockoutBack) maxLockoutBack = backAng
            }
        }

        val earlyIdx = min(seg.turnaroundIdx, seg.startIdx + max(2, (seg.turnaroundIdx - seg.startIdx) / 3))
        val earlyPose3d = poses3d.getOrNull(earlyIdx)
        val earlySh3 = earlyPose3d?.let { Geometry3DUtils.pickReliable(it.leftShoulder, it.rightShoulder) }
        val earlyHip3 = earlyPose3d?.let { Geometry3DUtils.pickReliable(it.leftHip, it.rightHip) }
        val earlyPose = poses[earlyIdx]
        val earlyShoulder = earlyPose?.shoulder(activeSide) ?: earlyPose?.leftShoulder ?: earlyPose?.rightShoulder
        val earlyHip = earlyPose?.hip(activeSide) ?: earlyPose?.leftHip ?: earlyPose?.rightHip
        val hipsShotUpEarly = when {
            startHip3 != null && earlyHip3 != null && startSh3 != null && earlySh3 != null -> {
                val hipRiseCm = (startHip3.yMm - earlyHip3.yMm) / 10f
                val shoulderRiseCm = (startSh3.yMm - earlySh3.yMm) / 10f
                hipRiseCm > 6.0f && (hipRiseCm - shoulderRiseCm) > 5.5f
            }
            startHip != null && earlyHip != null && startShoulder != null && earlyShoulder != null -> {
                val hipRiseCm = (startHip.y - earlyHip.y) * cmPerNormY
                val shoulderRiseCm = (startShoulder.y - earlyShoulder.y) * cmPerNormY
                hipRiseCm > 6.0f && (hipRiseCm - shoulderRiseCm) > 5.5f
            }
            else -> false
        }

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
        // In straight-on FRONT view (especially wide-stance sumo deadlift), sagittal hip and knee
        // flexion lie perpendicular to the image plane (pure monocular optical Z), introducing a
        // ~15-20° systematic downward Z-depth floor on locked-out knees/hips. Use front-view
        // depth-aware cutoffs alongside upright torso verification while preserving strict IPF
        // cutoffs in PROFILE and OBLIQUE_3Q views where sagittal lockout is directly observable.
        val isFrontView = cameraView == CameraView.FRONT
        val lockoutHipCutoff = when {
            isFrontView && strictIpf -> 150f
            isFrontView -> 144f
            strictIpf -> 166f
            else -> 160f
        }
        val lockoutKneeCutoff = when {
            isFrontView && strictIpf -> 144f
            isFrontView -> 138f
            strictIpf -> 166f
            else -> 160f
        }

        val incompleteHip = (maxLockoutHip >= 1f && maxLockoutHip < lockoutHipCutoff) ||
            (isFrontView && maxLockoutBack in 1f..66f)
        val softKnees = maxLockoutKnee >= 1f && maxLockoutKnee < lockoutKneeCutoff

        if (incompleteHip) {
            verdict = Verdict.NO_LIFT
            issues += texts.get("fb_deadlift_incomplete_hip", maxLockoutHip.toInt())
        }
        if (softKnees) {
            verdict = Verdict.NO_LIFT
            issues += texts.get("fb_deadlift_soft_knees", maxLockoutKnee.toInt())
        }
        if (!incompleteHip && !softKnees && maxLockoutHip >= lockoutHipCutoff && maxLockoutKnee >= lockoutKneeCutoff) {
            highlights += texts.get("fb_deadlift_clean_lockout", maxLockoutHip.toInt(), maxLockoutKnee.toInt())
        }
        if (hitchingDetected) {
            verdict = Verdict.NO_LIFT
            issues += texts.get("fb_deadlift_hitching")
        }
        if (hipsShotUpEarly) {
            if (verdict == Verdict.GOOD_LIFT) verdict = Verdict.BORDERLINE
            issues += texts.get("fb_deadlift_hips_early")
        }

        // Measure forward bar drift off the shins specifically during the concentric pull
        // (start -> lockout onset), not during eccentric lowering/dropping or handheld camera pan.
        // Cross-check against reliably visible planted ankles (uncMm <= 120 mm) so handheld camera
        // panning during the pull never fabricates fake forward bar drift.
        val pullEndIdx = seg.pauseStartIdx.coerceIn(seg.startIdx, seg.endIdx)
        val pullStartBar = barPoints.getOrNull(seg.startIdx) ?: barPoints.getOrNull(seg.turnaroundIdx)
        val pullMaxFwdCm = if (pullStartBar != null) {
            fun reliableAnkleX(idx: Int): Float? {
                val p = poses.getOrNull(idx) ?: return null
                val p3 = poses3d.getOrNull(idx)
                val lOk = p.leftAnkle != null && (p3 == null || p3.leftAnkle?.isReliable(120f) == true)
                val rOk = p.rightAnkle != null && (p3 == null || p3.rightAnkle?.isReliable(120f) == true)
                return when {
                    lOk && rOk -> (p.leftAnkle!!.x + p.rightAnkle!!.x) * 0.5f
                    else -> null
                }
            }
            val baseAnkles = (seg.startIdx..min(pullEndIdx, seg.startIdx + 3)).mapNotNull { reliableAnkleX(it) }.sorted()
            val refAnkleX = if (baseAnkles.isNotEmpty()) baseAnkles[baseAnkles.size / 2] else null

            var rawPullFwd = 0f
            var relPullFwd = 0f
            var relSamples = 0
            for (i in seg.startIdx..pullEndIdx) {
                val pt = barPoints.getOrNull(i) ?: continue
                val rawCm = GeometryUtils.signedForwardDriftNormY(pt.x, pullStartBar.x, facingRight, aspectRatio) * cmPerNormY
                if (rawCm > rawPullFwd) rawPullFwd = rawCm
                val ax = reliableAnkleX(i)
                if (refAnkleX != null && ax != null) {
                    relSamples++
                    val stabX = pt.x - (ax - refAnkleX)
                    val relCm = GeometryUtils.signedForwardDriftNormY(stabX, pullStartBar.x, facingRight, aspectRatio) * cmPerNormY
                    if (relCm > relPullFwd) relPullFwd = relCm
                }
            }
            if (relSamples >= 4) min(rawPullFwd, relPullFwd) else rawPullFwd
        } else {
            common.maxFwdCm
        }

        val fwdDriftCutoffCm = when (cameraView) {
            CameraView.PROFILE -> 8.5f
            CameraView.OBLIQUE_3Q -> 15.0f
            CameraView.FRONT -> Float.POSITIVE_INFINITY
        }
        if (pullMaxFwdCm > fwdDriftCutoffCm) {
            if (verdict == Verdict.GOOD_LIFT) verdict = Verdict.BORDERLINE
            issues += texts.get("fb_deadlift_bar_drift", BiomechanicsCommon.fmt1(pullMaxFwdCm))
        } else if (common.totalDriftCm in 0.1f..6.5f) {
            highlights += texts.get("fb_deadlift_tight_bar", BiomechanicsCommon.fmt1(common.totalDriftCm))
        }

        return RepMetrics(
            repNumber = seg.repNumber,
            startFrameIdx = seg.startIdx,
            turnaroundFrameIdx = seg.turnaroundIdx,
            endFrameIdx = seg.endIdx,
            startTimeSec = common.startTimeSec,
            endTimeSec = common.endTimeSec,
            eccentricDurationSec = common.eccentricSec,
            pauseDurationSec = common.pauseDurationSec,
            concentricDurationSec = common.concentricSec,
            peakConcentricVelocityMps = common.peakConcentricVel,
            meanConcentricVelocityMps = common.meanConcentricVel,
            romCm = common.romCm,
            maxForwardDriftCm = common.maxFwdCm,
            maxBackwardDriftCm = common.maxBackCm,
            totalHorizontalDriftCm = common.totalDriftCm,
            startBackAngleDeg = startBackAngle,
            lockoutHipAngleDeg = if (maxLockoutHip > 0f) maxLockoutHip else null,
            lockoutKneeAngleDeg = if (maxLockoutKnee > 0f) maxLockoutKnee else null,
            hipsShotUpEarly = hipsShotUpEarly,
            hitchingDetected = hitchingDetected,
            verdict = verdict,
            issues = issues,
            highlights = highlights,
            used3DMetrics = used3D
        )
    }
}
