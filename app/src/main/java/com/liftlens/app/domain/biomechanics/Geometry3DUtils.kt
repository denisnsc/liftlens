package com.liftlens.app.domain.biomechanics

import com.liftlens.app.domain.model.BodySide
import com.liftlens.app.domain.model.CameraView
import com.liftlens.app.domain.model.Point3D
import com.liftlens.app.domain.model.PoseLandmarks
import com.liftlens.app.domain.model.PoseLandmarks3D
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.acos
import kotlin.math.asin
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sign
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
     * Horizontal lifter coordinate frame in camera XZ plane:
     * - `(latX, 0, latZ)` points from lifter's right hip/shoulder to left hip/shoulder.
     * - `(fwdX, 0, fwdZ) = lat x (0, -1, 0) = (latZ, 0, -latX)` points anteriorly (forward).
     */
    data class SagittalBasis(
        val fwdX: Float,
        val fwdZ: Float
    )

    fun sagittalBasis(
        pose3d: PoseLandmarks3D,
        maxUncMm: Float = MAX_RELIABLE_UNC_MM
    ): SagittalBasis? {
        val lh = pose3d.leftHip?.takeIf { it.isReliable(maxUncMm) }
        val rh = pose3d.rightHip?.takeIf { it.isReliable(maxUncMm) }
        val ls = pose3d.leftShoulder?.takeIf { it.isReliable(maxUncMm) }
        val rs = pose3d.rightShoulder?.takeIf { it.isReliable(maxUncMm) }

        var dx = 0f
        var dz = 0f
        var hasPair = false
        if (lh != null && rh != null) {
            dx += (lh.xMm - rh.xMm)
            dz += (lh.zMm - rh.zMm)
            hasPair = true
        }
        if (ls != null && rs != null) {
            val weight = if (hasPair) 0.5f else 1f
            dx += (ls.xMm - rs.xMm) * weight
            dz += (ls.zMm - rs.zMm) * weight
            hasPair = true
        }
        if (!hasPair) return null
        val len = hypot(dx, dz)
        if (len < 20f) return null
        val latX = dx / len
        val latZ = dz / len
        // lat x (0, -1, 0) = (latZ, 0, -latX) points forward in camera space (+X right, +Y down, +Z away)
        return SagittalBasis(fwdX = latZ, fwdZ = -latX)
    }

    /**
     * Pure sagittal-plane 3D deadlift hip extension angle in degrees `[0, 180]`.
     *
     * Projecting torso (`hip -> shoulder`) and thigh (`hip -> knee`) onto the lifter's anatomical
     * sagittal plane removes both the ~15-19° anatomical shoulder-vs-hip coronal V-taper (which
     * caps raw 3D `shoulder-hip-knee` at ~158-161° even on a textbook conventional lockout) and
     * the ~30-42° coronal hip abduction of wide-stance sumo deadlifts (which caps raw 3D at ~136°).
     * Mild hyperextension / layback (hips thrust through, shoulders pulled back behind hips) is
     * clamped to 180° instead of folding back below 180°.
     */
    fun deadliftHipAngle3DDeg(
        pose3d: PoseLandmarks3D,
        preferredSide: BodySide,
        maxUncMm: Float = MAX_RELIABLE_UNC_MM
    ): Float? {
        val basis = sagittalBasis(pose3d, maxUncMm)
        if (basis != null) {
            val sh = pickReliable(pose3d.leftShoulder, pose3d.rightShoulder, maxUncMm)
            val hp = pickReliable(pose3d.leftHip, pose3d.rightHip, maxUncMm)
            val kn = pickReliable(pose3d.leftKnee, pose3d.rightKnee, maxUncMm)
            if (sh != null && hp != null && kn != null) {
                val ux = (sh.xMm - hp.xMm) * basis.fwdX + (sh.zMm - hp.zMm) * basis.fwdZ
                val uy = -(sh.yMm - hp.yMm) // +up
                val vx = (kn.xMm - hp.xMm) * basis.fwdX + (kn.zMm - hp.zMm) * basis.fwdZ
                val vy = -(kn.yMm - hp.yMm) // +up
                val mu = hypot(ux, uy)
                val mv = hypot(vx, vy)
                if (mu > 10f && mv > 10f) {
                    val cosTheta = ((ux * vx + uy * vy) / (mu * mv)).coerceIn(-1f, 1f)
                    val ang = (acos(cosTheta.toDouble()) * 180.0 / PI).toFloat()
                    // Flexed deadlift: torso (+fwd, +up), thigh (+fwd, -up) => cross = ux*vy - uy*vx < 0.
                    // Locked out / laid back: cross > 0 => full extension (180°).
                    val cross = ux * vy - uy * vx
                    return if (cross > 0f) 180f else ang
                }
            }
        }
        val sSide = sideOrFallback(pose3d, preferredSide, { p, s -> p.shoulder(s) }, maxUncMm)
        val hSide = sideOrFallback(pose3d, preferredSide, { p, s -> p.hip(s) }, maxUncMm)
        val kSide = sideOrFallback(pose3d, preferredSide, { p, s -> p.knee(s) }, maxUncMm)
        return if (sSide != null && hSide != null && kSide != null) {
            jointAngle3DDeg(sSide, hSide, kSide)
        } else null
    }

    /**
     * Pure sagittal-plane 3D deadlift knee extension angle in degrees `[0, 180]`.
     * Removes coronal abduction / varus-valgus bias in wide-stance sumo deadlifts and clamps
     * slight knee hyperextension to 180°.
     */
    fun deadliftKneeAngle3DDeg(
        pose3d: PoseLandmarks3D,
        preferredSide: BodySide,
        maxUncMm: Float = MAX_RELIABLE_UNC_MM
    ): Float? {
        val basis = sagittalBasis(pose3d, maxUncMm)
        if (basis != null) {
            val hp = pickReliable(pose3d.leftHip, pose3d.rightHip, maxUncMm)
            val kn = pickReliable(pose3d.leftKnee, pose3d.rightKnee, maxUncMm)
            val an = pickReliable(pose3d.leftAnkle, pose3d.rightAnkle, maxUncMm)
            if (hp != null && kn != null && an != null) {
                val ux = (hp.xMm - kn.xMm) * basis.fwdX + (hp.zMm - kn.zMm) * basis.fwdZ
                val uy = -(hp.yMm - kn.yMm) // +up
                val vx = (an.xMm - kn.xMm) * basis.fwdX + (an.zMm - kn.zMm) * basis.fwdZ
                val vy = -(an.yMm - kn.yMm) // +up
                val mu = hypot(ux, uy)
                val mv = hypot(vx, vy)
                if (mu > 10f && mv > 10f) {
                    val cosTheta = ((ux * vx + uy * vy) / (mu * mv)).coerceIn(-1f, 1f)
                    val ang = (acos(cosTheta.toDouble()) * 180.0 / PI).toFloat()
                    // Flexed knee: knee forward of hip & ankle => u=(-fwd, +up), v=(-fwd, -up) => cross > 0.
                    // Fully locked / mild recurvatum: cross < 0 => 180°.
                    val cross = ux * vy - uy * vx
                    return if (cross < 0f) 180f else ang
                }
            }
        }
        return kneeAngle3DDeg(pose3d, preferredSide, maxUncMm)
    }

    /**
     * Uncertainty-denoised 3D bench press elbow angle in degrees `[0, 180]`.
     *
     * Near full elbow lockout (180° boundary), monocular depth noise along the camera optical
     * Z-axis (`dz` of 50-90 mm, well inside NLF's own calibrated `uncMm = 100-180 mm`) one-sidedly
     * bends a straight 177° arm down to ~145-153°. Soft-thresholding ONLY the out-of-plane Z
     * deflection of the elbow relative to the shoulder->wrist chord within the calibrated depth
     * noise floor (`min(0.75 * elbow.uncMm, 95 mm)`) preserves genuine image-plane and large
     * out-of-plane elbow flexion while eliminating false lockout failures on locked arms.
     */
    fun benchElbowAngle3DDeg(
        shoulder: Point3D,
        elbow: Point3D,
        wrist: Point3D
    ): Float {
        if (elbow.uncMm <= 1f) return jointAngle3DDeg(shoulder, elbow, wrist)
        val swx = wrist.xMm - shoulder.xMm
        val swy = wrist.yMm - shoulder.yMm
        val swz = wrist.zMm - shoulder.zMm
        val swSq = swx * swx + swy * swy + swz * swz
        if (swSq < 1e-3f) return jointAngle3DDeg(shoulder, elbow, wrist)

        val t = (((elbow.xMm - shoulder.xMm) * swx +
            (elbow.yMm - shoulder.yMm) * swy +
            (elbow.zMm - shoulder.zMm) * swz) / swSq).coerceIn(0.15f, 0.85f)
        val chordZ = shoulder.zMm + t * swz
        val dz = elbow.zMm - chordZ
        val margin = min(elbow.uncMm * 0.75f, 95f)
        val dzClean = if (abs(dz) <= margin) 0f else sign(dz) * (abs(dz) - margin)
        return jointAngle3DDeg(shoulder, elbow.copy(zMm = chordZ + dzClean), wrist)
    }

    /**
     * Estimate metric camera scale (`cmPerNormY`) directly from paired 2D + 3D skeletal bone lengths
     * (torso, femurs, tibiae, shoulder span, forearms) without depending on the user's height slider.
     * Including tibiae, shoulder width, and forearms ensures foot-end bench views (where torso and
     * femurs point along the camera Z-axis) still obtain accurate metric calibration.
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

            fun addBone(
                a2: com.liftlens.app.domain.model.Point2D?,
                b2: com.liftlens.app.domain.model.Point2D?,
                a3: Point3D?,
                b3: Point3D?,
                minCm: Float = 20f,
                maxCm: Float = 80f
            ) {
                if (a2 == null || b2 == null || a3 == null || b3 == null) return
                if (!a3.isReliable(maxUncMm) || !b3.isReliable(maxUncMm)) return
                val d2 = GeometryUtils.distanceNormY(a2, b2, aspectRatio)
                val d3Cm = distanceCm(a3, b3)
                // Only use segments that are not strongly foreshortened in 2D
                val dzRatio = abs(a3.zMm - b3.zMm) / max(distanceMm(a3, b3), 1f)
                if (d2 in 0.06f..0.60f && d3Cm in minCm..maxCm && dzRatio < 0.55f) {
                    ratios += (d3Cm / d2)
                }
            }

            addBone(p2.leftShoulder, p2.leftHip, p3.leftShoulder, p3.leftHip)
            addBone(p2.rightShoulder, p2.rightHip, p3.rightShoulder, p3.rightHip)
            addBone(p2.leftHip, p2.leftKnee, p3.leftHip, p3.leftKnee)
            addBone(p2.rightHip, p2.rightKnee, p3.rightHip, p3.rightKnee)
            addBone(p2.leftKnee, p2.leftAnkle, p3.leftKnee, p3.leftAnkle)
            addBone(p2.rightKnee, p2.rightAnkle, p3.rightKnee, p3.rightAnkle)
            addBone(p2.leftShoulder, p2.rightShoulder, p3.leftShoulder, p3.rightShoulder, minCm = 24f, maxCm = 65f)
            addBone(p2.leftElbow, p2.leftWrist, p3.leftElbow, p3.leftWrist, minCm = 18f, maxCm = 42f)
            addBone(p2.rightElbow, p2.rightWrist, p3.rightElbow, p3.rightWrist, minCm = 18f, maxCm = 42f)
        }
        if (ratios.size < 5) return null
        ratios.sort()
        return ratios[ratios.size / 2].coerceIn(100f, 550f)
    }

    /**
     * Pinhole perspective depth-ratio scaling factor `(z_plate / z_body)` when tracking the
     * foreground barbell plate sleeve (~780 mm laterally from the lifter's midline) instead of
     * body-plane landmarks.
     *
     * Because `cmPerNormY` is calibrated at the lifter's body depth `z_body`, raw plate motion in
     * side/3-4 views is magnified by `z_body / (z_body - 780 * |latZ|)`. Multiplying `cmPerNormY`
     * by this factor restores true metric ROM, bar velocity, and horizontal bar drift even on
     * close-up side deadlifts and benches.
     */
    fun estimateForegroundPlateScale(
        poses3d: List<PoseLandmarks3D?>,
        cameraView: CameraView,
        maxUncMm: Float = MAX_RELIABLE_UNC_MM
    ): Float {
        if (cameraView == CameraView.FRONT || poses3d.isEmpty()) return 1f
        val bodyZs = mutableListOf<Float>()
        val absLatZs = mutableListOf<Float>()
        for (p3 in poses3d) {
            if (p3 == null) continue
            val hip = pickReliable(p3.leftHip, p3.rightHip, maxUncMm)
            val sh = pickReliable(p3.leftShoulder, p3.rightShoulder, maxUncMm)
            val midZ = when {
                hip != null && sh != null -> (hip.zMm + sh.zMm) * 0.5f
                hip != null -> hip.zMm
                sh != null -> sh.zMm
                else -> null
            }
            if (midZ != null && midZ > 900f) {
                bodyZs += midZ
            }
            val basis = sagittalBasis(p3, maxUncMm)
            if (basis != null) {
                // basis.fwdX = latZ = sin(angle from front view) along the barbell shaft axis
                absLatZs += abs(basis.fwdX).coerceIn(0f, 1f)
            }
        }
        if (bodyZs.size < 5) return 1f
        bodyZs.sort()
        val medZ = bodyZs[bodyZs.size / 2]
        val medAbsLatZ = if (absLatZs.size >= 5) {
            absLatZs.sort()
            absLatZs[absLatZs.size / 2]
        } else {
            if (cameraView == CameraView.PROFILE) 0.95f else 0.65f
        }
        val sleeveOffsetMm = 780f * medAbsLatZ
        return ((medZ - sleeveOffsetMm) / medZ).coerceIn(0.50f, 1.0f)
    }
}
