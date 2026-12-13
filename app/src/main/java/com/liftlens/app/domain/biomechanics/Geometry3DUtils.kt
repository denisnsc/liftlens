package com.liftlens.app.domain.biomechanics

import com.liftlens.app.domain.model.BodySide
import com.liftlens.app.domain.model.Point3D
import com.liftlens.app.domain.model.PoseLandmarks
import com.liftlens.app.domain.model.PoseLandmarks3D
import kotlin.math.PI
import kotlin.math.acos
import kotlin.math.asin
import kotlin.math.max
import kotlin.math.sqrt

/**
 * Pure 3D metric biomechanics math operating on camera-space coordinates in millimeters:
 * +X right, +Y down (gravity direction), +Z forward away from camera.
 *
 * Angles computed here are viewpoint-invariant — immune to 2D perspective foreshortening
 * from oblique, 3/4, front, or foot-end camera placements.
 */
object Geometry3DUtils {

    const val MAX_RELIABLE_UNC_MM = Point3D.DEFAULT_MAX_RELIABLE_UNC_MM

    fun distanceMm(a: Point3D, b: Point3D): Float {
        val dx = a.xMm - b.xMm
        val dy = a.yMm - b.yMm
        val dz = a.zMm - b.zMm
        return sqrt(dx * dx + dy * dy + dz * dz)
    }

    fun distanceCm(a: Point3D, b: Point3D): Float = distanceMm(a, b) / 10f

    fun midpoint(a: Point3D, b: Point3D): Point3D = Point3D(
        xMm = (a.xMm + b.xMm) * 0.5f,
        yMm = (a.yMm + b.yMm) * 0.5f,
        zMm = (a.zMm + b.zMm) * 0.5f,
        uncMm = max(a.uncMm, b.uncMm)
    )

    /**
     * True 3D interior angle at vertex [b] formed by segments b->a and b->c, in degrees [0, 180].
     */
    fun jointAngle3DDeg(a: Point3D, b: Point3D, c: Point3D): Float {
        val v1x = a.xMm - b.xMm
        val v1y = a.yMm - b.yMm
        val v1z = a.zMm - b.zMm

        val v2x = c.xMm - b.xMm
        val v2y = c.yMm - b.yMm
        val v2z = c.zMm - b.zMm

        val mag1 = sqrt(v1x * v1x + v1y * v1y + v1z * v1z)
        val mag2 = sqrt(v2x * v2x + v2y * v2y + v2z * v2z)
        if (mag1 < 1e-3f || mag2 < 1e-3f) return 0f

        val dot = v1x * v2x + v1y * v2y + v1z * v2z
        val cosTheta = (dot / (mag1 * mag2)).coerceIn(-1f, 1f)
        return (acos(cosTheta.toDouble()) * 180.0 / PI).toFloat()
    }

    /**
     * 3D angle in degrees [0, 180] between segment (from -> to) and world vertical UP (0, -1, 0).
     * 0° = pointing straight up (standing torso), 90° = horizontal (bench torso), 180° = straight down.
     */
    fun angleFromVerticalUp3DDeg(from: Point3D, to: Point3D): Float {
        val dx = to.xMm - from.xMm
        val dy = to.yMm - from.yMm
        val dz = to.zMm - from.zMm
        val mag = sqrt(dx * dx + dy * dy + dz * dz)
        if (mag < 1e-3f) return 0f
        // Dot with vertical UP (0, -1, 0) is -dy
        val cosTheta = (-dy / mag).coerceIn(-1f, 1f)
        return (acos(cosTheta.toDouble()) * 180.0 / PI).toFloat()
    }

    /**
     * 3D angle in degrees [0, 90] between segment (from -> to) and the horizontal floor plane (XZ).
     * 0° = completely horizontal, 90° = completely vertical.
     */
    fun angleFromHorizontal3DDeg(from: Point3D, to: Point3D): Float {
        val fromVert = angleFromVerticalUp3DDeg(from, to)
        return (90f - fromVert).coerceIn(0f, 90f)
    }

    /**
     * Signed 3D squat thigh angle relative to the horizontal XZ plane:
     * - Negative (e.g. -8°): hip is BELOW knee (legal IPF depth below parallel)
     * - Zero (0°): thigh strictly parallel to floor
     * - Positive (e.g. +5°): hip is ABOVE knee (high squat)
     *
     * Because +Y points down in camera space:
     *   hip below knee => hip.yMm > knee.yMm => (knee.yMm - hip.yMm) < 0 => negative angle.
     */
    fun squatThighAngle3DDeg(hip: Point3D, knee: Point3D): Float {
        val dist = distanceMm(hip, knee)
        if (dist < 1e-3f) return 0f
        val sinTheta = ((knee.yMm - hip.yMm) / dist).coerceIn(-1f, 1f)
        return (asin(sinTheta.toDouble()) * 180.0 / PI).toFloat()
    }

    /**
     * Literal IPF Rulebook squat surface depth in centimeters:
     * vertical difference between anterior hip/thigh crease and superior patella top.
     * - Negative (e.g. -3.2 cm): thigh crease is 3.2 cm BELOW top of patella (IPF legal depth)
     * - Positive (e.g. +2.0 cm): thigh crease is 2.0 cm ABOVE top of patella (high)
     */
    fun ipfSurfaceDepthCm(thighCrease: Point3D, patellaTop: Point3D): Float {
        return (patellaTop.yMm - thighCrease.yMm) / 10f
    }

    /**
     * Select best reliable side or midpoint for a joint pair in 3D.
     */
    fun pickReliable(
        a: Point3D?,
        b: Point3D?,
        maxUncMm: Float = MAX_RELIABLE_UNC_MM
    ): Point3D? {
        val aOk = a != null && a.isReliable(maxUncMm)
        val bOk = b != null && b.isReliable(maxUncMm)
        return when {
            aOk && bOk -> midpoint(a!!, b!!)
            aOk -> a
            bOk -> b
            else -> null
        }
    }

    /**
     * Pick a reliable side joint preferring [preferredSide], falling back to opposite side if reliable.
     */
    fun sideOrFallback(
        pose3d: PoseLandmarks3D,
        preferredSide: BodySide,
        selector: (PoseLandmarks3D, BodySide) -> Point3D?,
        maxUncMm: Float = MAX_RELIABLE_UNC_MM
    ): Point3D? {
        val primary = selector(pose3d, preferredSide)
        if (primary != null && primary.isReliable(maxUncMm)) return primary
        val other = if (preferredSide == BodySide.LEFT) BodySide.RIGHT else BodySide.LEFT
        val fallback = selector(pose3d, other)
        return if (fallback != null && fallback.isReliable(maxUncMm)) fallback else null
    }

    /**
     * True metric 3D knee angle (hip-knee-ankle) preferring [side] when all 3 joints are reliable.
     */
    fun kneeAngle3DDeg(
        pose3d: PoseLandmarks3D,
        side: BodySide,
        maxUncMm: Float = MAX_RELIABLE_UNC_MM
    ): Float? {
        fun trySide(s: BodySide): Float? {
            val h = pose3d.hip(s)?.takeIf { it.isReliable(maxUncMm) } ?: return null
            val k = pose3d.knee(s)?.takeIf { it.isReliable(maxUncMm) } ?: return null
            val a = pose3d.ankle(s)?.takeIf { it.isReliable(maxUncMm) } ?: return null
            return jointAngle3DDeg(h, k, a)
        }
        val other = if (side == BodySide.LEFT) BodySide.RIGHT else BodySide.LEFT
        return trySide(side) ?: trySide(other)
    }

    /**
     * Estimate metric camera scale (`cmPerNormY`) directly from paired 2D + 3D skeletal bone lengths
     * (torso & femurs) without depending on the user's height slider. Returns null if fewer than
     * 5 reliable paired segments exist.
     */
    fun estimateCmPerNormYFrom3D(
        poses2d: List<PoseLandmarks?>,
        poses3d: List<PoseLandmarks3D?>,
        aspectRatio: Float,
        maxUncMm: Float = MAX_RELIABLE_UNC_MM
    ): Float? {
        val ratios = mutableListOf<Float>()
        val n = minOf(poses2d.size, poses3d.size)
        for (i in 0 until n) {
            val p2 = poses2d[i] ?: continue
            val p3 = poses3d[i] ?: continue

            fun addBone(a2: com.liftlens.app.domain.model.Point2D?, b2: com.liftlens.app.domain.model.Point2D?, a3: Point3D?, b3: Point3D?) {
                if (a2 == null || b2 == null || a3 == null || b3 == null) return
                if (!a3.isReliable(maxUncMm) || !b3.isReliable(maxUncMm)) return
                val d2 = GeometryUtils.distanceNormY(a2, b2, aspectRatio)
                val d3Cm = distanceCm(a3, b3)
                // Only use segments that are not strongly foreshortened in 2D
                val dzRatio = kotlin.math.abs(a3.zMm - b3.zMm) / max(distanceMm(a3, b3), 1f)
                if (d2 in 0.06f..0.60f && d3Cm in 20f..80f && dzRatio < 0.55f) {
                    ratios += (d3Cm / d2)
                }
            }

            addBone(p2.leftShoulder, p2.leftHip, p3.leftShoulder, p3.leftHip)
            addBone(p2.rightShoulder, p2.rightHip, p3.rightShoulder, p3.rightHip)
            addBone(p2.leftHip, p2.leftKnee, p3.leftHip, p3.leftKnee)
            addBone(p2.rightHip, p2.rightKnee, p3.rightHip, p3.rightKnee)
        }
        if (ratios.size < 5) return null
        ratios.sort()
        return ratios[ratios.size / 2].coerceIn(100f, 550f)
    }
}
