package com.liftlens.app.domain.biomechanics

import com.liftlens.app.domain.model.Point2D
import com.liftlens.app.domain.model.PoseLandmarks
import kotlin.math.abs
import kotlin.math.max
import kotlin.math.min

/**
 * Signal smoothing and gap interpolation for pose keypoints and barbell trajectories.
 */
object SignalSmoothing {

    /**
     * Fill short missing gaps (up to [maxGapFrames]) in a nullable point series via linear interpolation.
     */
    fun interpolateGaps(points: List<Point2D?>, maxGapFrames: Int = 6): List<Point2D?> {
        if (points.isEmpty()) return points
        val out = points.toMutableList()
        var i = 0
        while (i < out.size) {
            if (out[i] != null) {
                i++
                continue
            }
            val gapStart = i
            while (i < out.size && out[i] == null) i++
            val gapEnd = i - 1
            val gapLen = gapEnd - gapStart + 1
            val prev = if (gapStart > 0) out[gapStart - 1] else null
            val next = if (i < out.size) out[i] else null
            if (prev != null && next != null && gapLen <= maxGapFrames) {
                for (k in gapStart..gapEnd) {
                    val t = (k - gapStart + 1).toFloat() / (gapLen + 1).toFloat()
                    out[k] = Point2D(
                        x = prev.x + (next.x - prev.x) * t,
                        y = prev.y + (next.y - prev.y) * t,
                        confidence = min(prev.confidence, next.confidence) * 0.85f
                    )
                }
            }
        }
        return out
    }

    /**
     * Zero-phase triangular-weighted moving average (forward + backward feel, preserves turnaround peaks).
     */
    fun smoothFloatSeries(values: FloatArray, radius: Int = 2): FloatArray {
        if (values.size <= 2 || radius <= 0) return values.copyOf()
        val out = FloatArray(values.size)
        for (i in values.indices) {
            var sum = 0f
            var weightSum = 0f
            val lo = max(0, i - radius)
            val hi = min(values.lastIndex, i + radius)
            for (j in lo..hi) {
                val w = (radius + 1 - abs(j - i)).toFloat()
                sum += values[j] * w
                weightSum += w
            }
            out[i] = if (weightSum > 0f) sum / weightSum else values[i]
        }
        return out
    }

    /**
     * Smooth a nullable 2D point series while preserving long null gaps.
     */
    fun smoothPoints(points: List<Point2D?>, radius: Int = 2, maxGapFrames: Int = 24): List<Point2D?> {
        if (points.size <= 2 || radius <= 0) return points
        val filled = interpolateGaps(points, maxGapFrames = maxGapFrames)
        val out = arrayOfNulls<Point2D>(filled.size)
        for (i in filled.indices) {
            val center = filled[i] ?: continue
            var sx = 0f
            var sy = 0f
            var wSum = 0f
            val lo = max(0, i - radius)
            val hi = min(filled.lastIndex, i + radius)
            for (j in lo..hi) {
                val pt = filled[j] ?: continue
                val w = (radius + 1 - abs(j - i)).toFloat() * pt.confidence.coerceIn(0.2f, 1f)
                sx += pt.x * w
                sy += pt.y * w
                wSum += w
            }
            out[i] = if (wSum > 0f) {
                Point2D(sx / wSum, sy / wSum, center.confidence)
            } else {
                center
            }
        }
        return out.toList()
    }

    /**
     * Smooth every joint across the entire video pose sequence.
     */
    fun smoothPoseSequence(
        poses: List<PoseLandmarks?>,
        radius: Int = 2,
        maxGapFrames: Int = 24
    ): List<PoseLandmarks?> {
        if (poses.isEmpty()) return poses
        val n = poses.size

        fun smoothJoint(selector: (PoseLandmarks) -> Point2D?): List<Point2D?> {
            val raw = List(n) { idx -> poses[idx]?.let(selector) }
            return smoothPoints(raw, radius = radius, maxGapFrames = maxGapFrames)
        }

        val nose = smoothJoint { it.nose }
        val ls = smoothJoint { it.leftShoulder }
        val rs = smoothJoint { it.rightShoulder }
        val le = smoothJoint { it.leftElbow }
        val re = smoothJoint { it.rightElbow }
        val lw = smoothJoint { it.leftWrist }
        val rw = smoothJoint { it.rightWrist }
        val lh = smoothJoint { it.leftHip }
        val rh = smoothJoint { it.rightHip }
        val lk = smoothJoint { it.leftKnee }
        val rk = smoothJoint { it.rightKnee }
        val la = smoothJoint { it.leftAnkle }
        val ra = smoothJoint { it.rightAnkle }
        val lHeel = smoothJoint { it.leftHeel }
        val rHeel = smoothJoint { it.rightHeel }
        val lFoot = smoothJoint { it.leftFootIndex }
        val rFoot = smoothJoint { it.rightFootIndex }

        return List(n) { i ->
            if (poses[i] == null && ls[i] == null && rs[i] == null && lh[i] == null && rh[i] == null) {
                null
            } else {
                PoseLandmarks(
                    nose = nose[i],
                    leftShoulder = ls[i],
                    rightShoulder = rs[i],
                    leftElbow = le[i],
                    rightElbow = re[i],
                    leftWrist = lw[i],
                    rightWrist = rw[i],
                    leftHip = lh[i],
                    rightHip = rh[i],
                    leftKnee = lk[i],
                    rightKnee = rk[i],
                    leftAnkle = la[i],
                    rightAnkle = ra[i],
                    leftHeel = lHeel[i],
                    rightHeel = rHeel[i],
                    leftFootIndex = lFoot[i],
                    rightFootIndex = rFoot[i]
                )
            }
        }
    }

    /**
     * Compute smoothed vertical velocity (positive = moving UPWARD in real world, i.e. decreasing screen Y).
     */
    fun computeUpwardVelocity(
        ySeries: FloatArray,
        timestampsUs: LongArray,
        cmPerNormY: Float
    ): FloatArray {
        val n = ySeries.size
        val velMps = FloatArray(n)
        if (n < 2) return velMps

        for (i in 0 until n) {
            val prev = max(0, i - 1)
            val next = min(n - 1, i + 1)
            val dtSec = (timestampsUs[next] - timestampsUs[prev]) / 1_000_000f
            if (dtSec > 1e-4f) {
                // Decreasing screen Y = moving upward
                val dyNorm = ySeries[prev] - ySeries[next]
                val dyMeters = (dyNorm * cmPerNormY) / 100f
                velMps[i] = dyMeters / dtSec
            }
        }
        return smoothFloatSeries(velMps, radius = 2)
    }
}
