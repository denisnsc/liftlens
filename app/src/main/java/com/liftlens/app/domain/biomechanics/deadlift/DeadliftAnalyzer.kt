package com.liftlens.app.domain.biomechanics.deadlift

import com.liftlens.app.domain.biomechanics.GeometryUtils
import com.liftlens.app.domain.biomechanics.RepSegmenter
import com.liftlens.app.domain.biomechanics.SignalSmoothing
import com.liftlens.app.domain.biomechanics.common.BiomechanicsCommon
import com.liftlens.app.domain.biomechanics.common.FrameAngles
import com.liftlens.app.domain.biomechanics.common.RepCommonStats
import com.liftlens.app.domain.localization.TextProvider
import com.liftlens.app.domain.model.BodySide
import com.liftlens.app.domain.model.Point2D
import com.liftlens.app.domain.model.PoseLandmarks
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
        aspectRatio: Float
    ): Boolean {
        val startPose = poses[seg.startIdx] ?: return true
        val s = startPose.shoulder(activeSide) ?: startPose.leftShoulder ?: startPose.rightShoulder
        val h = startPose.hip(activeSide) ?: startPose.leftHip ?: startPose.rightHip
        if (s != null && h != null) {
            val startBack = GeometryUtils.angleFromHorizontalDeg(h, s, aspectRatio)
            if (startBack > 68f) return false
        }
        return true
    }

    internal fun computeFrameAngles(
        pose: PoseLandmarks,
        side: BodySide,
        aspectRatio: Float
    ): FrameAngles {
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
        velSeries: SignalSmoothing.ValidatedSeries,
        activeSide: BodySide,
        aspectRatio: Float,
        cmPerNormY: Float,
        common: RepCommonStats,
        strictIpf: Boolean,
        texts: TextProvider
    ): RepMetrics {
        val issues = mutableListOf<String>()
        val highlights = mutableListOf<String>()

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
            issues += texts.get("fb_deadlift_incomplete_hip", maxLockoutHip.toInt())
        }
        if (maxLockoutKnee in 1f..lockoutKneeCutoff) {
            verdict = Verdict.NO_LIFT
            issues += texts.get("fb_deadlift_soft_knees", maxLockoutKnee.toInt())
        }
        if (maxLockoutHip >= lockoutHipCutoff && maxLockoutKnee >= lockoutKneeCutoff) {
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
        if (common.maxFwdCm > 7.5f) {
            if (verdict == Verdict.GOOD_LIFT) verdict = Verdict.BORDERLINE
            issues += texts.get("fb_deadlift_bar_drift", BiomechanicsCommon.fmt1(common.maxFwdCm))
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
            highlights = highlights
        )
    }
}
