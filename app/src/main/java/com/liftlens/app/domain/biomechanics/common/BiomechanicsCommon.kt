package com.liftlens.app.domain.biomechanics.common

import com.liftlens.app.domain.biomechanics.GeometryUtils
import com.liftlens.app.domain.biomechanics.RepSegmenter
import com.liftlens.app.domain.biomechanics.SignalSmoothing
import com.liftlens.app.domain.model.BodySide
import com.liftlens.app.domain.model.LiftType
import com.liftlens.app.domain.model.Point2D
import com.liftlens.app.domain.model.PoseLandmarks
import com.liftlens.app.domain.model.RepMetrics
import com.liftlens.app.domain.model.Verdict
import java.util.Locale
import kotlin.math.abs
import kotlin.math.max
import kotlin.math.min

internal data class FrameAngles(
    val primaryAngleDeg: Float?,
    val secondaryAngleDeg: Float?,
    val kneeAngleDeg: Float?,
    val ipfSurfaceDepthCm: Float? = null
)

internal data class RepCommonStats(
    val startTimeSec: Float,
    val endTimeSec: Float,
    val eccentricSec: Float,
    val pauseDurationSec: Float,
    val concentricSec: Float,
    val peakConcentricVel: Float?,
    val meanConcentricVel: Float?,
    val romCm: Float,
    val maxFwdCm: Float,
    val maxBackCm: Float,
    val totalDriftCm: Float
)

/**
 * Lift-agnostic biomechanics helpers shared by Squat, Bench Press, and Deadlift analyzers.
 */
object BiomechanicsCommon {

    const val MAX_BAR_GAP_US = 200_000L
    const val MAX_VEL_WINDOW_US = 350_000L

    fun computeOverallVerdict(reps: List<RepMetrics>): Verdict = when {
        reps.isEmpty() -> Verdict.INSUFFICIENT_DATA
        reps.any { it.verdict == Verdict.NO_LIFT } -> Verdict.NO_LIFT
        reps.any { it.verdict == Verdict.INSUFFICIENT_DATA } -> Verdict.INSUFFICIENT_DATA
        reps.any { it.verdict == Verdict.BORDERLINE } -> Verdict.BORDERLINE
        else -> Verdict.GOOD_LIFT
    }

    /**
     * Filters out stray single-pose detections that jumped onto a spotter or bystander near the frame edge.
     * Clusters torso centroids along X and selects the strongest center-weighted cluster.
     */
    fun filterSubjectOutliers(poses: List<PoseLandmarks?>): List<PoseLandmarks?> {
        val centroids = arrayOfNulls<Point2D>(poses.size)
        val validCentroids = mutableListOf<Point2D>()
        for (i in poses.indices) {
            val c = torsoCentroid(poses[i])
            centroids[i] = c
            if (c != null) validCentroids += c
        }
        if (validCentroids.size < 10) return poses

        val xs = validCentroids.map { it.x }.sorted()
        val fullSpreadX = xs.last() - xs.first()
        if (fullSpreadX < 0.24f) return poses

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

        val populatedThreshold = max(4, (validCentroids.size * 0.08f).toInt())
        val firstPop = bins.indexOfFirst { it >= populatedThreshold }
        val lastPop = bins.indexOfLast { it >= populatedThreshold }
        val hasBimodalValley = firstPop >= 0 && lastPop - firstPop >= 2 &&
            ((firstPop + 1) until lastPop).any { bins[it] <= (validCentroids.size * 0.03f).toInt() }

        if (!hasBimodalValley && teleportCount < 2) return poses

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
            if (c == null || abs(c.x - bestCenterX) <= 0.22f) poses[i] else null
        }
    }

    fun torsoCentroid(pose: PoseLandmarks?): Point2D? {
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

    /**
     * Calibrate normalized-Y to centimeters using the 90th-percentile (un-foreshortened)
     * observed torso and femur lengths across both sides.
     */
    fun estimateCmPerNormY(
        poses: List<PoseLandmarks?>,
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

    internal fun computeRepCommonStats(
        liftType: LiftType,
        seg: RepSegmenter.RawRepSegment,
        barPoints: List<Point2D?>,
        timestampsUs: LongArray,
        velSeries: SignalSmoothing.ValidatedSeries,
        facingRight: Boolean,
        aspectRatio: Float,
        cmPerNormY: Float
    ): RepCommonStats {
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

        return RepCommonStats(
            startTimeSec = startTimeSec,
            endTimeSec = endTimeSec,
            eccentricSec = eccentricSec,
            pauseDurationSec = pauseDurationSec,
            concentricSec = concentricSec,
            peakConcentricVel = peakVelOut,
            meanConcentricVel = meanVelOut,
            romCm = romCm,
            maxFwdCm = maxFwdCm,
            maxBackCm = maxBackCm,
            totalDriftCm = totalDriftCm
        )
    }

    fun kneeAngleDeg(pose: PoseLandmarks, side: BodySide, aspectRatio: Float): Float? {
        val hip = pose.hip(side) ?: pose.leftHip ?: pose.rightHip
        val knee = pose.knee(side) ?: pose.leftKnee ?: pose.rightKnee
        val ankle = pose.ankle(side) ?: pose.leftAnkle ?: pose.rightAnkle
        return if (hip != null && knee != null && ankle != null) {
            GeometryUtils.jointAngleDeg(hip, knee, ankle, aspectRatio)
        } else null
    }

    fun formatSignedDeg(deg: Float): String {
        val sign = if (deg > 0.05f) "+" else ""
        return "$sign${String.format(Locale.US, "%.1f", deg)}°"
    }

    fun formatSignedCm(cm: Float): String {
        val sign = if (cm > 0.05f) "+" else ""
        return "$sign${String.format(Locale.US, "%.1f", cm)}"
    }

    fun fmt1(v: Float): String = String.format(Locale.US, "%.1f", v)
    fun fmt2(v: Float): String = String.format(Locale.US, "%.2f", v)
}
