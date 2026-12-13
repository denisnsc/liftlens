package com.liftlens.app.domain.biomechanics

import com.liftlens.app.domain.model.Point2D
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.acos
import kotlin.math.atan2
import kotlin.math.hypot

/**
 * Aspect-ratio-corrected 2D geometry utilities.
 * All normalized coordinates (x in [0,1], y in [0,1]) are projected into isotropic space
 * (x * aspectRatio, y) where aspectRatio = videoWidth / videoHeight so every angle and distance
 * is geometrically accurate in both portrait (9:16) and landscape (16:9) videos.
 */
object GeometryUtils {

    private const val RAD_TO_DEG = (180.0 / PI).toFloat()

    /**
     * Interior angle at vertex [b] formed by segments b->a and b->c, in degrees [0..180].
     */
    fun jointAngleDeg(
        a: Point2D,
        b: Point2D,
        c: Point2D,
        aspectRatio: Float
    ): Float {
        val bax = (a.x - b.x) * aspectRatio
        val bay = a.y - b.y
        val bcx = (c.x - b.x) * aspectRatio
        val bcy = c.y - b.y

        val len1 = hypot(bax, bay)
        val len2 = hypot(bcx, bcy)
        if (len1 < 1e-6f || len2 < 1e-6f) return 0f

        val cosTheta = ((bax * bcx + bay * bcy) / (len1 * len2)).coerceIn(-1f, 1f)
        return acos(cosTheta) * RAD_TO_DEG
    }

    /**
     * Angle of segment [from -> to] relative to vertical UP vector (0, -1), in [0..180] degrees.
     * E.g. upright torso (hip -> shoulder) = 0°, horizontal back = 90°.
     */
    fun angleFromVerticalUpDeg(
        from: Point2D,
        to: Point2D,
        aspectRatio: Float
    ): Float {
        val dx = (to.x - from.x) * aspectRatio
        val dy = to.y - from.y // note: up is negative y
        val len = hypot(dx, dy)
        if (len < 1e-6f) return 0f
        // dot with (0, -1) is -dy
        val cosTheta = (-dy / len).coerceIn(-1f, 1f)
        return acos(cosTheta) * RAD_TO_DEG
    }

    /**
     * Angle of segment [from -> to] relative to horizontal axis, unsigned in [0..90] degrees.
     * E.g. deadlift back angle vs floor: horizontal back = 0°, upright = 90°.
     */
    fun angleFromHorizontalDeg(
        from: Point2D,
        to: Point2D,
        aspectRatio: Float
    ): Float {
        val dx = abs((to.x - from.x) * aspectRatio)
        val dy = abs(to.y - from.y)
        if (dx < 1e-6f && dy < 1e-6f) return 0f
        return atan2(dy, dx) * RAD_TO_DEG
    }

    /**
     * Signed squat depth angle (thigh angle relative to horizontal parallel).
     * Convention matching powerlifting apps & judges:
     *   - NEGATIVE (e.g. -7°) => hip crease is BELOW knee level (deep / parallel broken!)
     *   - 0° => hip and knee are exactly horizontal (parallel)
     *   - POSITIVE (e.g. +8°) => hip is ABOVE knee level (above parallel / high)
     *
     * When [calibratedFemurNormY] is provided, uses the perspective-invariant formula
     * asin(dy / max(observedFemurLen, calibratedFemurNormY)) so 3/4 and front-view squats
     * do not artificially exaggerate depth angles due to horizontal foreshortening.
     */
    fun squatHipToParallelSignedDeg(
        hip: Point2D,
        knee: Point2D,
        aspectRatio: Float,
        calibratedFemurNormY: Float? = null
    ): Float {
        val dx = abs((hip.x - knee.x) * aspectRatio)
        // In screen coordinates y increases downward:
        // If hip.y > knee.y => hip is LOWER than knee => negative angle (below parallel)
        // If hip.y < knee.y => hip is HIGHER than knee => positive angle (above parallel)
        val dyUp = knee.y - hip.y
        if (calibratedFemurNormY != null && calibratedFemurNormY > 1e-4f) {
            val observedLen = hypot(dx, dyUp)
            val effectiveFemur = maxOf(observedLen, calibratedFemurNormY * 0.90f)
            val sinTheta = (dyUp / effectiveFemur).coerceIn(-1f, 1f)
            return (kotlin.math.asin(sinTheta) * RAD_TO_DEG)
        }
        return atan2(dyUp, dx.coerceAtLeast(1e-4f)) * RAD_TO_DEG
    }

    /**
     * Isotropic Euclidean distance in normalized Y units.
     */
    fun distanceNormY(a: Point2D, b: Point2D, aspectRatio: Float): Float {
        val dx = (a.x - b.x) * aspectRatio
        val dy = a.y - b.y
        return hypot(dx, dy)
    }

    /**
     * Signed horizontal offset of [point] relative to [referenceX] in normalized Y units.
     * Positive = forward in lifter's facing direction.
     */
    fun signedForwardDriftNormY(
        pointX: Float,
        referenceX: Float,
        facingRight: Boolean,
        aspectRatio: Float
    ): Float {
        val rawDx = (pointX - referenceX) * aspectRatio
        return if (facingRight) rawDx else -rawDx
    }
}
