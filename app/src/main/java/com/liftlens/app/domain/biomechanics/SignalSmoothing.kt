package com.liftlens.app.domain.biomechanics

import com.liftlens.app.domain.model.Point2D
import com.liftlens.app.domain.model.Point3D
import com.liftlens.app.domain.model.PoseLandmarks
import com.liftlens.app.domain.model.PoseLandmarks3D
import kotlin.math.abs
import kotlin.math.max
import kotlin.math.min

/**
 * Signal smoothing, timestamp-bounded gap interpolation, and validity-aware velocity estimation
 * for pose keypoints and barbell trajectories.
 */
object SignalSmoothing {

    const val DEFAULT_MAX_BAR_GAP_US = 200_000L // 200ms max gap for timestamp-based interpolation
    const val DEFAULT_MAX_VEL_WINDOW_US = 350_000L // 350ms max derivative span

    data class ValidatedSeries(
        val values: FloatArray,
        val valid: BooleanArray
    )

    /**
     * Fill short missing gaps (duration <= [maxGapUs]) using actual timestamps.
     * Never extrapolates leading/trailing gaps and leaves long dropouts null.
     */
    fun interpolateGapsByTime(
        points: List<Point2D?>,
        timestampsUs: LongArray,
        maxGapUs: Long = DEFAULT_MAX_BAR_GAP_US
    ): List<Point2D?> {
        if (points.isEmpty() || points.size != timestampsUs.size) return points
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
            val prevIdx = gapStart - 1
            val nextIdx = i
            if (prevIdx >= 0 && nextIdx < out.size) {
                val prev = out[prevIdx]
                val next = out[nextIdx]
                val spanUs = timestampsUs[nextIdx] - timestampsUs[prevIdx]
                if (prev != null && next != null && spanUs in 1L..maxGapUs) {
                    for (k in gapStart..gapEnd) {
                        val t = ((timestampsUs[k] - timestampsUs[prevIdx]).toFloat() / spanUs.toFloat()).coerceIn(0f, 1f)
                        out[k] = Point2D(
                            x = prev.x + (next.x - prev.x) * t,
                            y = prev.y + (next.y - prev.y) * t,
                            confidence = min(prev.confidence, next.confidence) * 0.85f
                        )
                    }
                }
            }
        }
        return out
    }

    /**
     * Zero-phase triangular-weighted moving average over only VALID samples.
     * Invalid samples stay invalid (Float.NaN) and never blend across long dropouts.
     */
    fun smoothFloatSeriesWithValidity(
        values: FloatArray,
        validMask: BooleanArray,
        timestampsUs: LongArray,
        radius: Int = 2,
        maxNeighborSpanUs: Long = DEFAULT_MAX_BAR_GAP_US
    ): ValidatedSeries {
        val n = values.size
        val outVals = FloatArray(n) { Float.NaN }
        val outValid = BooleanArray(n)
        if (n == 0) return ValidatedSeries(outVals, outValid)

        for (i in 0 until n) {
            if (!validMask[i] || !values[i].isFinite()) continue
            // Use a symmetric contiguous radius around i so linear ramps stay unbiased near dropout edges
            var leftContig = 0
            while (leftContig < radius && i - leftContig - 1 >= 0) {
                val idx = i - leftContig - 1
                if (!validMask[idx] || !values[idx].isFinite() ||
                    abs(timestampsUs[i] - timestampsUs[idx]) > maxNeighborSpanUs
                ) break
                leftContig++
            }
            var rightContig = 0
            while (rightContig < radius && i + rightContig + 1 < n) {
                val idx = i + rightContig + 1
                if (!validMask[idx] || !values[idx].isFinite() ||
                    abs(timestampsUs[idx] - timestampsUs[i]) > maxNeighborSpanUs
                ) break
                rightContig++
            }
            val effRadius = min(leftContig, rightContig)
            var sum = 0f
            var weightSum = 0f
            for (j in (i - effRadius)..(i + effRadius)) {
                val w = (effRadius + 1 - abs(j - i)).toFloat()
                sum += values[j] * w
                weightSum += w
            }
            if (weightSum > 0f) {
                outVals[i] = sum / weightSum
                outValid[i] = true
            }
        }
        return ValidatedSeries(outVals, outValid)
    }

    /**
     * Smooth a nullable 2D point series using timestamp-bounded gap filling.
     */
    fun smoothPointsByTime(
        points: List<Point2D?>,
        timestampsUs: LongArray,
        radius: Int = 2,
        maxGapUs: Long = DEFAULT_MAX_BAR_GAP_US
    ): List<Point2D?> {
        if (points.size <= 2 || radius <= 0) return points
        val filled = interpolateGapsByTime(points, timestampsUs, maxGapUs)
        val out = arrayOfNulls<Point2D>(filled.size)
        for (i in filled.indices) {
            val center = filled[i] ?: continue
            var leftContig = 0
            while (leftContig < radius && i - leftContig - 1 >= 0) {
                val idx = i - leftContig - 1
                if (filled[idx] == null || abs(timestampsUs[i] - timestampsUs[idx]) > maxGapUs) break
                leftContig++
            }
            var rightContig = 0
            while (rightContig < radius && i + rightContig + 1 < filled.size) {
                val idx = i + rightContig + 1
                if (filled[idx] == null || abs(timestampsUs[idx] - timestampsUs[i]) > maxGapUs) break
                rightContig++
            }
            val effRadius = min(leftContig, rightContig)
            var sx = 0f
            var sy = 0f
            var wSum = 0f
            for (j in (i - effRadius)..(i + effRadius)) {
                val pt = filled[j] ?: continue
                val w = (effRadius + 1 - abs(j - i)).toFloat() * pt.confidence.coerceIn(0.2f, 1f)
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
     * Smooth every joint across the pose sequence using a bounded timestamp gap limit
     * so landmarks never bleed across different reps or long tracking dropouts.
     */
    fun smoothPoseSequenceByTime(
        poses: List<PoseLandmarks?>,
        timestampsUs: LongArray,
        radius: Int = 2,
        maxGapUs: Long = 220_000L
    ): List<PoseLandmarks?> {
        if (poses.isEmpty()) return poses
        val n = poses.size

        fun smoothJoint(selector: (PoseLandmarks) -> Point2D?): List<Point2D?> {
            val raw = List(n) { idx -> poses[idx]?.let(selector) }
            return smoothPointsByTime(raw, timestampsUs, radius = radius, maxGapUs = maxGapUs)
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
        val lCrease = smoothJoint { it.leftThighCrease }
        val rCrease = smoothJoint { it.rightThighCrease }
        val lPatella = smoothJoint { it.leftPatellaTop }
        val rPatella = smoothJoint { it.rightPatellaTop }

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
                    rightFootIndex = rFoot[i],
                    leftThighCrease = lCrease[i],
                    rightThighCrease = rCrease[i],
                    leftPatellaTop = lPatella[i],
                    rightPatellaTop = rPatella[i]
                )
            }
        }
    }

    /**
     * Smooth a nullable 3D point series using inverse-uncertainty weights over a symmetric
     * timestamp-bounded window. Preserves each frame's calibrated raw `uncMm` so occluded
     * points never falsely appear high-confidence.
     */
    fun smoothPoints3DByTime(
        points: List<Point3D?>,
        timestampsUs: LongArray,
        radius: Int = 2,
        maxGapUs: Long = 220_000L
    ): List<Point3D?> {
        if (points.size <= 2 || radius <= 0) return points
        val out = arrayOfNulls<Point3D>(points.size)
        for (i in points.indices) {
            val center = points[i] ?: continue
            var leftContig = 0
            while (leftContig < radius && i - leftContig - 1 >= 0) {
                val idx = i - leftContig - 1
                if (points[idx] == null || abs(timestampsUs[i] - timestampsUs[idx]) > maxGapUs) break
                leftContig++
            }
            var rightContig = 0
            while (rightContig < radius && i + rightContig + 1 < points.size) {
                val idx = i + rightContig + 1
                if (points[idx] == null || abs(timestampsUs[idx] - timestampsUs[i]) > maxGapUs) break
                rightContig++
            }
            val effRadius = min(leftContig, rightContig)
            var sx = 0f
            var sy = 0f
            var sz = 0f
            var wSum = 0f
            for (j in (i - effRadius)..(i + effRadius)) {
                val pt = points[j] ?: continue
                val invUnc = 100f / pt.uncMm.coerceAtLeast(35f)
                val w = (effRadius + 1 - abs(j - i)).toFloat() * invUnc
                sx += pt.xMm * w
                sy += pt.yMm * w
                sz += pt.zMm * w
                wSum += w
            }
            out[i] = if (wSum > 0f) {
                Point3D(sx / wSum, sy / wSum, sz / wSum, center.uncMm)
            } else {
                center
            }
        }
        return out.toList()
    }

    /**
     * Smooth all 21 3D landmarks across the sequence without bleeding across gaps or altering raw uncertainty.
     */
    fun smoothPose3DSequenceByTime(
        poses3d: List<PoseLandmarks3D?>,
        timestampsUs: LongArray,
        radius: Int = 2,
        maxGapUs: Long = 220_000L
    ): List<PoseLandmarks3D?> {
        if (poses3d.isEmpty() || poses3d.all { it == null }) return poses3d
        val n = poses3d.size
        fun smoothJoint(selector: (PoseLandmarks3D) -> Point3D?): List<Point3D?> {
            val raw = List(n) { idx -> poses3d[idx]?.let(selector) }
            return smoothPoints3DByTime(raw, timestampsUs, radius = radius, maxGapUs = maxGapUs)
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
        val lCrease = smoothJoint { it.leftThighCrease }
        val rCrease = smoothJoint { it.rightThighCrease }
        val lPatella = smoothJoint { it.leftPatellaTop }
        val rPatella = smoothJoint { it.rightPatellaTop }

        return List(n) { i ->
            if (poses3d[i] == null) null else PoseLandmarks3D(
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
                rightFootIndex = rFoot[i],
                leftThighCrease = lCrease[i],
                rightThighCrease = rCrease[i],
                leftPatellaTop = lPatella[i],
                rightPatellaTop = rPatella[i]
            )
        }
    }

    /**
     * Compute smoothed upward velocity (m/s, positive = moving UP = decreasing screen Y)
     * strictly over valid, contiguous intervals.
     *
     * Never differentiates across missing dropouts or spans > [maxWindowUs], preventing both
     * reacquisition velocity spikes and fabricated zero-speed intervals during dropouts.
     */
    fun computeUpwardVelocityWithValidity(
        ySeries: FloatArray,
        validMask: BooleanArray,
        timestampsUs: LongArray,
        cmPerNormY: Float,
        maxWindowUs: Long = DEFAULT_MAX_VEL_WINDOW_US
    ): ValidatedSeries {
        val n = ySeries.size
        val rawVel = FloatArray(n) { Float.NaN }
        val velValid = BooleanArray(n)
        if (n < 2) return ValidatedSeries(rawVel, velValid)

        for (i in 0 until n) {
            if (!validMask[i] || !ySeries[i].isFinite()) continue
            val prevOk = i > 0 && validMask[i - 1] && ySeries[i - 1].isFinite() &&
                (timestampsUs[i] - timestampsUs[i - 1]) in 1L..maxWindowUs
            val nextOk = i < n - 1 && validMask[i + 1] && ySeries[i + 1].isFinite() &&
                (timestampsUs[i + 1] - timestampsUs[i]) in 1L..maxWindowUs

            val lo: Int
            val hi: Int
            when {
                prevOk && nextOk && (timestampsUs[i + 1] - timestampsUs[i - 1]) <= maxWindowUs -> {
                    lo = i - 1
                    hi = i + 1
                }
                prevOk -> {
                    lo = i - 1
                    hi = i
                }
                nextOk -> {
                    lo = i
                    hi = i + 1
                }
                else -> continue
            }

            val dtSec = (timestampsUs[hi] - timestampsUs[lo]) / 1_000_000f
            if (dtSec > 1e-4f) {
                val dyNorm = ySeries[lo] - ySeries[hi]
                val dyMeters = (dyNorm * cmPerNormY) / 100f
                rawVel[i] = dyMeters / dtSec
                velValid[i] = true
            }
        }

        // Smooth velocity strictly inside contiguous valid segments (never bleeding across dropouts)
        return smoothFloatSeriesWithValidity(
            values = rawVel,
            validMask = velValid,
            timestampsUs = timestampsUs,
            radius = 2,
            maxNeighborSpanUs = maxWindowUs
        )
    }

    /**
     * 3-sample moving median over a list of finite floats.
     * - Size >= 3: returns sliding 3-sample medians (rejects any isolated single-frame outlier).
     * - Size == 2: returns single conservative max (less deep) value so 1 outlier cannot pass.
     * - Size < 2: empty (insufficient temporal support).
     */
    fun movingMedian3(values: List<Float>): List<Float> {
        if (values.size < 2) return emptyList()
        if (values.size == 2) return listOf(max(values[0], values[1]))
        val out = ArrayList<Float>(values.size - 2)
        for (i in 1 until values.lastIndex) {
            val a = values[i - 1]
            val b = values[i]
            val c = values[i + 1]
            val med = a + b + c - min(a, min(b, c)) - max(a, max(b, c))
            out += med
        }
        return out
    }
}
