package com.liftlens.app.domain.biomechanics.bench

import com.liftlens.app.domain.biomechanics.Geometry3DUtils
import com.liftlens.app.domain.biomechanics.GeometryUtils
import com.liftlens.app.domain.biomechanics.RepSegmenter
import com.liftlens.app.domain.biomechanics.common.BiomechanicsCommon
import com.liftlens.app.domain.biomechanics.common.FrameAngles
import com.liftlens.app.domain.biomechanics.common.RepCommonStats
import com.liftlens.app.domain.localization.TextProvider
import com.liftlens.app.domain.model.BodySide
import com.liftlens.app.domain.model.CameraView
import com.liftlens.app.domain.model.Point2D
import com.liftlens.app.domain.model.Point3D
import com.liftlens.app.domain.model.PoseLandmarks
import com.liftlens.app.domain.model.PoseLandmarks3D
import com.liftlens.app.domain.model.RepMetrics
import com.liftlens.app.domain.model.Verdict
import kotlin.math.abs
import kotlin.math.max
import kotlin.math.min

/**
 * Bench Press biomechanics: grip-anchor kinematic stabilization, horizontal bar anchor,
 * sit-up / dismount filtering, chest pause, elbow lockout, forearm verticality,
 * hip-on-bench contact, and foot placement stability.
 */
object BenchAnalyzer {

    /**
     * Kinematic outlier filter for Bench Press:
     * - Locks clip-level grip anchors (left/right wrist X and barbell Y envelope) from clean paired frames.
     * - Strips wrists/elbows that jump onto the stomach/groin or tilt diagonally off the rigid barbell.
     * - Strips teleporting hip/ankle outliers while preserving real hip-lift or foot-slide motion.
     */
    fun stabilizePoses(
        poses: List<PoseLandmarks?>,
        isFrontBench: Boolean
    ): List<PoseLandmarks?> {
        val lwXs = mutableListOf<Float>()
        val rwXs = mutableListOf<Float>()
        val barYs = mutableListOf<Float>()
        val lwBarYs = mutableListOf<Float>()
        val rwBarYs = mutableListOf<Float>()
        val lhXs = mutableListOf<Float>(); val lhYs = mutableListOf<Float>()
        val rhXs = mutableListOf<Float>(); val rhYs = mutableListOf<Float>()
        val lkXs = mutableListOf<Float>(); val lkYs = mutableListOf<Float>()
        val rkXs = mutableListOf<Float>(); val rkYs = mutableListOf<Float>()
        val laXs = mutableListOf<Float>(); val laYs = mutableListOf<Float>()
        val raXs = mutableListOf<Float>(); val raYs = mutableListOf<Float>()

        for (p in poses) {
            if (p == null) continue
            val lw = p.leftWrist
            val rw = p.rightWrist
            val le = p.leftElbow
            val re = p.rightElbow
            val shY = listOfNotNull(p.leftShoulder?.y, p.rightShoulder?.y).minOrNull()
            if (isFrontBench) {
                if (lw != null && rw != null &&
                    (shY == null || (lw.y < shY - 0.01f && rw.y < shY - 0.01f)) &&
                    abs(lw.x - rw.x) >= 0.14f &&
                    abs(lw.y - rw.y) <= 0.045f &&
                    (le == null || lw.y <= le.y + 0.025f) &&
                    (re == null || rw.y <= re.y + 0.025f)
                ) {
                    lwXs += lw.x
                    rwXs += rw.x
                    barYs += (lw.y + rw.y) * 0.5f
                }
            } else {
                // In side / side-oblique views the barbell runs diagonally in perspective, so
                // left and right wrists occupy different screen-Y ranges and must be bounded independently.
                if (lw != null && (shY == null || lw.y <= shY + 0.05f) && (le == null || lw.y <= le.y + 0.025f)) {
                    lwBarYs += lw.y
                }
                if (rw != null && (shY == null || rw.y <= shY + 0.05f) && (re == null || rw.y <= re.y + 0.025f)) {
                    rwBarYs += rw.y
                }
            }
            p.leftHip?.let { lhXs += it.x; lhYs += it.y }
            p.rightHip?.let { rhXs += it.x; rhYs += it.y }
            p.leftKnee?.let { lkXs += it.x; lkYs += it.y }
            p.rightKnee?.let { rkXs += it.x; rkYs += it.y }
            p.leftAnkle?.let { laXs += it.x; laYs += it.y }
            p.rightAnkle?.let { raXs += it.x; raYs += it.y }
        }

        fun medianOf(list: MutableList<Float>): Float? {
            if (list.size < 3) return null
            list.sort()
            return list[list.size / 2]
        }

        fun p75Of(list: MutableList<Float>): Float? {
            if (list.size < 3) return null
            list.sort()
            return list[(list.size * 0.75f).toInt().coerceIn(0, list.lastIndex)]
        }

        fun topBotOf(list: MutableList<Float>): Pair<Float?, Float?> {
            if (list.size < 3) return null to null
            list.sort()
            val top = list[(list.size * 0.12f).toInt().coerceIn(0, list.lastIndex)]
            val bot = list[(list.size * 0.96f).toInt().coerceIn(0, list.lastIndex)]
            return top to bot
        }

        val lwAnchorX = medianOf(lwXs)
        val rwAnchorX = medianOf(rwXs)
        val (frontTopY, frontBotY) = topBotOf(barYs)
        val (lwTopY, lwBotY) = if (isFrontBench) (frontTopY to frontBotY) else topBotOf(lwBarYs)
        val (rwTopY, rwBotY) = if (isFrontBench) (frontTopY to frontBotY) else topBotOf(rwBarYs)

        val lhMedX = medianOf(lhXs); val lhMedY = medianOf(lhYs)
        val rhMedX = medianOf(rhXs); val rhMedY = medianOf(rhYs)
        val lkMedX = medianOf(lkXs); val lkMedY = medianOf(lkYs)
        val rkMedX = medianOf(rkXs); val rkMedY = medianOf(rkYs)
        val laMedX = medianOf(laXs); val laFloorY = p75Of(laYs)
        val raMedX = medianOf(raXs); val raFloorY = p75Of(raYs)

        fun keepNear(pt: Point2D?, mx: Float?, my: Float?, tolX: Float, tolY: Float): Point2D? {
            if (pt == null) return null
            if (mx != null && abs(pt.x - mx) > tolX) return null
            if (my != null && abs(pt.y - my) > tolY) return null
            return pt
        }

        return poses.map { p ->
            if (p == null) return@map null
            val shY = listOfNotNull(p.leftShoulder?.y, p.rightShoulder?.y).minOrNull()

            var lw = p.leftWrist
            var rw = p.rightWrist
            var le = p.leftElbow
            var re = p.rightElbow

            fun filterWrist(w: Point2D?, anchorX: Float?, elbow: Point2D?, topY: Float?, botY: Float?): Point2D? {
                if (w == null) return null
                if (isFrontBench && anchorX != null && abs(w.x - anchorX) > 0.065f) return null
                if (topY != null && botY != null) {
                    if (w.y < topY - 0.055f || w.y > botY + 0.055f) return null
                }
                if (isFrontBench && shY != null && w.y > shY - 0.01f) return null
                if (elbow != null && w.y > elbow.y + 0.025f) return null
                return w
            }

            lw = filterWrist(lw, lwAnchorX, le, lwTopY, lwBotY)
            rw = filterWrist(rw, rwAnchorX, re, rwTopY, rwBotY)

            // Rigid steel barbell invariant applies only in FRONT view where the bar is horizontal in 2D
            if (isFrontBench && lw != null && rw != null && abs(lw.y - rw.y) > 0.04f) {
                if (lw.y > rw.y) lw = null else rw = null
            }

            fun filterElbow(e: Point2D?, anchorX: Float?, wrist: Point2D?, topY: Float?, botY: Float?): Point2D? {
                if (e == null) return null
                if (isFrontBench && anchorX != null && abs(e.x - anchorX) > 0.10f) return null
                if (topY != null && botY != null) {
                    if (e.y < topY - 0.01f || e.y > botY + 0.15f) return null
                }
                if (wrist != null && e.y < wrist.y - 0.025f) return null
                return e
            }

            le = filterElbow(le, lwAnchorX, lw, lwTopY, lwBotY)
            re = filterElbow(re, rwAnchorX, rw, rwTopY, rwBotY)

            val lh = keepNear(p.leftHip, lhMedX, lhMedY, 0.09f, 0.09f)
            val rh = keepNear(p.rightHip, rhMedX, rhMedY, 0.09f, 0.09f)
            val lk = keepNear(p.leftKnee, lkMedX, lkMedY, 0.08f, 0.08f)
            val rk = keepNear(p.rightKnee, rkMedX, rkMedY, 0.08f, 0.08f)
            val la = keepNear(p.leftAnkle, laMedX, laFloorY, 0.07f, 0.055f)
            val ra = keepNear(p.rightAnkle, raMedX, raFloorY, 0.07f, 0.055f)

            p.copy(
                leftElbow = le,
                rightElbow = re,
                leftWrist = lw,
                rightWrist = rw,
                leftHip = lh,
                rightHip = rh,
                leftKnee = lk,
                rightKnee = rk,
                leftAnkle = la,
                rightAnkle = ra
            )
        }
    }

    fun estimateStableCenterX(poses: List<PoseLandmarks?>): Float? {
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
            BiomechanicsCommon.torsoCentroid(p)?.let { torsoXs += it.x }
        }
        val source = if (wristMidXs.size >= 3) wristMidXs else torsoXs
        if (source.isEmpty()) return null
        source.sort()
        return source[source.size / 2]
    }

    /**
     * Anatomical ratio from radiocarpal wrist joint upward to center of a gripped 29 mm barbell shaft
     * (~7.0 cm / ~24.5 cm forearm length). Used as a single clip-median constant so bar velocity,
     * ROM, and trajectory smoothness stay identical while the overlay sits directly on the bar shaft.
     */
    private const val GRIP_TO_FOREARM_RATIO = 0.285f

    /**
     * Estimates a clip-stable upward vertical offset (in normalized image Y) from the anatomical
     * wrist joint center to the center of the gripped barbell shaft.
     */
    fun estimateGripOffsetNormY(
        poses: List<PoseLandmarks?>,
        aspectRatio: Float
    ): Float {
        val forearmLens = mutableListOf<Float>()
        for (p in poses) {
            if (p == null) continue
            for ((el, wr) in listOf(p.leftElbow to p.leftWrist, p.rightElbow to p.rightWrist)) {
                if (el == null || wr == null) continue
                if (wr.y >= el.y - 0.015f) continue
                val len = GeometryUtils.distanceNormY(el, wr, aspectRatio)
                if (len in 0.03f..0.28f) {
                    forearmLens += len
                }
            }
        }
        if (forearmLens.size < 3) return 0f
        forearmLens.sort()
        val medForearm = forearmLens[forearmLens.size / 2]
        return (medForearm * GRIP_TO_FOREARM_RATIO).coerceIn(0.008f, 0.045f)
    }

    fun deriveBarAnchor(
        pose: PoseLandmarks,
        side: BodySide,
        isFrontOrOblique: Boolean,
        stableBenchCenterX: Float? = null,
        gripOffsetNormY: Float = 0f
    ): Point2D? {
        fun validWrist(w: Point2D?, elbow: Point2D?): Point2D? {
            if (w == null) return null
            val shY = listOfNotNull(pose.leftShoulder?.y, pose.rightShoulder?.y).minOrNull()
            val maxAllowedY = if (isFrontOrOblique && shY != null) shY - 0.015f else shY?.plus(0.05f)
            if (maxAllowedY != null && w.y > maxAllowedY) return null
            if (elbow != null && w.y > elbow.y + 0.025f) return null
            return w
        }

        val rawAnchor = if (isFrontOrOblique) {
            val lw = validWrist(pose.leftWrist, pose.leftElbow)
            val rw = validWrist(pose.rightWrist, pose.rightElbow)
            val ls = pose.leftShoulder
            val rs = pose.rightShoulder
            val centerX = if (ls != null && rs != null && abs(ls.x - rs.x) >= 0.08f) {
                (ls.x + rs.x) * 0.5f
            } else null
            val anchorX = stableBenchCenterX ?: centerX

            when {
                lw != null && rw != null && abs(lw.x - rw.x) >= 0.10f -> {
                    val barY = if (abs(lw.y - rw.y) > 0.06f) min(lw.y, rw.y) else (lw.y + rw.y) * 0.5f
                    val barX = if (abs(lw.y - rw.y) > 0.06f) (anchorX ?: ((lw.x + rw.x) * 0.5f)) else (lw.x + rw.x) * 0.5f
                    Point2D(barX, barY, min(lw.confidence, rw.confidence))
                }
                lw != null && rw != null -> {
                    Point2D(anchorX ?: ((lw.x + rw.x) * 0.5f), min(lw.y, rw.y), min(lw.confidence, rw.confidence) * 0.85f)
                }
                lw != null -> Point2D(anchorX ?: lw.x, lw.y, lw.confidence * 0.85f)
                rw != null -> Point2D(anchorX ?: rw.x, rw.y, rw.confidence * 0.85f)
                else -> null
            }
        } else {
            validWrist(pose.wrist(side), pose.elbow(side))
                ?: validWrist(pose.leftWrist, pose.leftElbow)
                ?: validWrist(pose.rightWrist, pose.rightElbow)
        }

        return rawAnchor?.let { pt ->
            if (gripOffsetNormY > 0f) pt.copy(y = (pt.y - gripOffsetNormY).coerceAtLeast(0.01f)) else pt
        }
    }

    /** Rejects sit-ups, dismounts, and sub-second rerack bumps on the bench. */
    internal fun isValidRepSegment(
        seg: RepSegmenter.RawRepSegment,
        poses: List<PoseLandmarks?>,
        timestampsUs: LongArray,
        activeSide: BodySide
    ): Boolean {
        val shYs = mutableListOf<Float>()
        val hpYs = mutableListOf<Float>()
        for (k in seg.startIdx..seg.endIdx) {
            val p = poses[k] ?: continue
            val shY = when {
                p.leftShoulder != null && p.rightShoulder != null -> (p.leftShoulder.y + p.rightShoulder.y) * 0.5f
                else -> (p.shoulder(activeSide) ?: p.leftShoulder ?: p.rightShoulder)?.y
            }
            if (shY != null) shYs += shY
            val hpY = when {
                p.leftHip != null && p.rightHip != null -> (p.leftHip.y + p.rightHip.y) * 0.5f
                else -> (p.hip(activeSide) ?: p.leftHip ?: p.rightHip)?.y
            }
            if (hpY != null) hpYs += hpY
        }

        fun robustRange(list: MutableList<Float>): Float {
            if (list.size < 4) return 0f
            list.sort()
            val lo = list[(list.size * 0.15f).toInt().coerceIn(0, list.lastIndex)]
            val hi = list[(list.size * 0.85f).toInt().coerceIn(0, list.lastIndex)]
            return hi - lo
        }

        if (robustRange(shYs) > 0.085f) return false
        if (robustRange(hpYs) > 0.095f) return false

        val segDurSec = (timestampsUs[seg.endIdx] - timestampsUs[seg.startIdx]) / 1_000_000f
        val pauseSec = (timestampsUs[seg.pauseEndIdx] - timestampsUs[seg.pauseStartIdx]) / 1_000_000f
        if (segDurSec < 0.95f && pauseSec < 0.05f) return false
        return true
    }

    private fun coronalForearmDeviation2DDeg(
        pose: PoseLandmarks?,
        pose3d: PoseLandmarks3D?,
        side: BodySide,
        aspectRatio: Float
    ): Float? {
        if (pose == null) return null
        fun sideTilt(s: BodySide): Float? {
            if (pose3d != null) {
                val e3 = pose3d.elbow(s)
                val w3 = pose3d.wrist(s)
                if (e3 == null || w3 == null || !e3.isReliable() || !w3.isReliable()) return null
            }
            val e2 = pose.elbow(s) ?: return null
            val w2 = pose.wrist(s) ?: return null
            if (w2.y > e2.y + 0.025f) return null
            return GeometryUtils.angleFromVerticalUpDeg(e2, w2, aspectRatio)
        }
        val l = sideTilt(BodySide.LEFT)
        val r = sideTilt(BodySide.RIGHT)
        return when {
            l != null && r != null -> (l + r) * 0.5f
            side == BodySide.LEFT -> l ?: r
            else -> r ?: l
        }
    }

    internal fun computeFrameAngles(
        pose: PoseLandmarks,
        side: BodySide,
        aspectRatio: Float,
        pose3d: PoseLandmarks3D? = null,
        cameraView: CameraView = CameraView.PROFILE
    ): FrameAngles {
        if (pose3d != null) {
            val arm3d = reliableBenchArm3D(pose3d, side)
            val elbow3d = arm3d?.let { (s, e, w) -> Geometry3DUtils.benchElbowAngle3DDeg(s, e, w) }
            // In FRONT (foot-end) view, downward camera pitch tilts camera-space [0, -1, 0] away
            // from true gravity, inflating vertical forearms to 29-50 deg in 3D. Measure coronal
            // forearm tilt in the 2D image plane instead (matching on-screen forearm callouts).
            val forearmDev = if (cameraView == CameraView.FRONT) {
                coronalForearmDeviation2DDeg(pose, pose3d, side, aspectRatio)
            } else {
                arm3d?.let { (_, e, w) -> Geometry3DUtils.angleFromVerticalUp3DDeg(e, w) }
            }
            val knee3d = Geometry3DUtils.kneeAngle3DDeg(pose3d, side)
            // When 3D pose exists, respect calibrated occlusion gating: if wrists are hidden behind a
            // 20 kg plate (uncMm > 220 mm), return null rather than hallucinating fake 2D elbow angles.
            return FrameAngles(elbow3d, forearmDev, knee3d)
        }
        val shoulder = pose.shoulder(side) ?: pose.leftShoulder ?: pose.rightShoulder
        val elbow = pose.elbow(side) ?: pose.leftElbow ?: pose.rightElbow
        val wrist = pose.wrist(side) ?: pose.leftWrist ?: pose.rightWrist
        val elbowAngle = if (shoulder != null && elbow != null && wrist != null) {
            GeometryUtils.jointAngleDeg(shoulder, elbow, wrist, aspectRatio)
        } else null
        val forearmFromVert = if (elbow != null && wrist != null) {
            GeometryUtils.angleFromVerticalUpDeg(elbow, wrist, aspectRatio)
        } else null
        val kneeAngle = BiomechanicsCommon.kneeAngleDeg(pose, side, aspectRatio)
        return FrameAngles(elbowAngle, forearmFromVert, kneeAngle)
    }

    private fun reliableArmForSide3D(
        pose3d: PoseLandmarks3D,
        side: BodySide
    ): Triple<Point3D, Point3D, Point3D>? {
        val sh = pose3d.shoulder(side)?.takeIf { it.isReliable() } ?: return null
        val el = pose3d.elbow(side)?.takeIf { it.isReliable() } ?: return null
        val wr = pose3d.wrist(side)?.takeIf { it.isReliable() } ?: return null
        return Triple(sh, el, wr)
    }

    private fun reliableBenchArm3D(
        pose3d: PoseLandmarks3D,
        preferredSide: BodySide
    ): Triple<Point3D, Point3D, Point3D>? {
        val other = if (preferredSide == BodySide.LEFT) BodySide.RIGHT else BodySide.LEFT
        return reliableArmForSide3D(pose3d, preferredSide) ?: reliableArmForSide3D(pose3d, other)
    }

    internal fun evaluateRep(
        seg: RepSegmenter.RawRepSegment,
        poses: List<PoseLandmarks?>,
        barPoints: List<Point2D?>,
        activeSide: BodySide,
        cameraView: CameraView,
        aspectRatio: Float,
        cmPerNormY: Float,
        common: RepCommonStats,
        strictIpf: Boolean,
        texts: TextProvider,
        poses3d: List<PoseLandmarks3D?> = emptyList(),
        rawPoses3d: List<PoseLandmarks3D?> = emptyList()
    ): RepMetrics {
        val issues = mutableListOf<String>()
        val highlights = mutableListOf<String>()

        val isSideOrOblique = cameraView != CameraView.FRONT
        var minElbowDeg = Float.POSITIVE_INFINITY
        var bottomForearmDev = 0f
        var lockoutElbowDeg = 0f
        var hasAny3DInRep = false
        var reliableArm3DCount = 0

        // Extend top lockout scan up to 3 frames past seg.endIdx while bar stays near top lockout,
        // because RepSegmenter ends a rep at 8% below the post-rep baseline (~2-3 cm before full lock).
        val endBarY = barPoints.getOrNull(seg.endIdx)?.y
        var lockoutHi = seg.endIdx
        if (endBarY != null) {
            val maxExt = min(poses.lastIndex, seg.endIdx + 3)
            for (k in (seg.endIdx + 1)..maxExt) {
                val by = barPoints.getOrNull(k)?.y ?: break
                if (by <= endBarY + 0.02f) lockoutHi = k else break
            }
        }
        val lockoutLo = max(seg.startIdx, seg.endIdx - 3)

        // Pick one consistent 3D arm side for the rep so a brief near-arm occlusion behind a safety
        // bar never falls back to a foreshortened/occluded far arm at lockout (while still using an
        // unoccluded far arm when the near arm is hidden behind a 20 kg plate all rep).
        val otherSide = if (activeSide == BodySide.LEFT) BodySide.RIGHT else BodySide.LEFT
        var activeArmCount = 0
        var otherArmCount = 0
        for (i in seg.startIdx..lockoutHi) {
            val p3 = poses3d.getOrNull(i) ?: continue
            hasAny3DInRep = true
            if (reliableArmForSide3D(p3, activeSide) != null) activeArmCount++
            if (reliableArmForSide3D(p3, otherSide) != null) otherArmCount++
        }
        val chosenArmSide: BodySide? = when {
            activeArmCount >= 3 -> activeSide
            otherArmCount >= 3 -> otherSide
            else -> null
        }

        for (i in seg.startIdx..lockoutHi) {
            val p3 = poses3d.getOrNull(i)
            if (p3 != null) {
                val arm = chosenArmSide?.let { reliableArmForSide3D(p3, it) }
                if (arm != null) {
                    if (i <= seg.endIdx) reliableArm3DCount++
                    val (s, e, w) = arm
                    val elbowAng = Geometry3DUtils.benchElbowAngle3DDeg(s, e, w)
                    if (i <= seg.endIdx && elbowAng < minElbowDeg) minElbowDeg = elbowAng
                    if (i in lockoutLo..lockoutHi && elbowAng > lockoutElbowDeg) {
                        lockoutElbowDeg = elbowAng
                    }
                    if (i == seg.turnaroundIdx) {
                        bottomForearmDev = if (cameraView == CameraView.FRONT) {
                            coronalForearmDeviation2DDeg(poses.getOrNull(i), p3, chosenArmSide, aspectRatio) ?: 0f
                        } else {
                            Geometry3DUtils.angleFromVerticalUp3DDeg(e, w)
                        }
                    }
                }
                // Check un-smoothed raw 3D pose at top lockout so radius-2 temporal smoothing does
                // not flatten brief 1-frame touch-and-go lockouts between consecutive reps.
                if (i in lockoutLo..lockoutHi && chosenArmSide != null) {
                    val rawArm = rawPoses3d.getOrNull(i)?.let { reliableArmForSide3D(it, chosenArmSide) }
                    if (rawArm != null) {
                        val rawElbow = Geometry3DUtils.benchElbowAngle3DDeg(rawArm.first, rawArm.second, rawArm.third)
                        if (rawElbow > lockoutElbowDeg) lockoutElbowDeg = rawElbow
                    }
                }
                continue
            }
            val p = poses[i] ?: continue
            val shoulder = p.shoulder(activeSide) ?: p.leftShoulder ?: p.rightShoulder
            val elbow = p.elbow(activeSide) ?: p.leftElbow ?: p.rightElbow
            val wrist = p.wrist(activeSide) ?: p.leftWrist ?: p.rightWrist

            if (shoulder != null && elbow != null && wrist != null) {
                val elbowAng = GeometryUtils.jointAngleDeg(shoulder, elbow, wrist, aspectRatio)
                if (i <= seg.endIdx && elbowAng < minElbowDeg) minElbowDeg = elbowAng
                if (i in lockoutLo..lockoutHi && elbowAng > lockoutElbowDeg) {
                    lockoutElbowDeg = elbowAng
                }
            }
            if (isSideOrOblique && elbow != null && wrist != null && i == seg.turnaroundIdx) {
                bottomForearmDev = GeometryUtils.angleFromVerticalUpDeg(elbow, wrist, aspectRatio)
            }
        }

        val used3DArm = hasAny3DInRep && chosenArmSide != null && reliableArm3DCount >= 3
        val armsOccluded3D = hasAny3DInRep && !used3DArm

        val bottomBar = barPoints[seg.turnaroundIdx]
        val endBar = barPoints[seg.endIdx]
        val jCurveCm = if (isSideOrOblique && bottomBar != null && endBar != null) {
            abs(endBar.x - bottomBar.x) * aspectRatio * cmPerNormY
        } else null

        var verdict = Verdict.GOOD_LIFT

        val pauseCutoff = if (strictIpf) 0.45f else 0.25f
        val pStr = BiomechanicsCommon.fmt2(common.pauseDurationSec)
        when {
            common.pauseDurationSec >= pauseCutoff -> {
                highlights += texts.get("fb_bench_clear_pause", pStr)
            }
            common.pauseDurationSec >= 0.20f -> {
                verdict = Verdict.BORDERLINE
                issues += texts.get("fb_bench_short_pause", pStr)
            }
            else -> {
                verdict = if (strictIpf) Verdict.NO_LIFT else Verdict.BORDERLINE
                issues += texts.get("fb_bench_no_pause", pStr)
            }
        }

        // In 3D mode, elbow lockout is viewpoint-invariant (~165°+ even in foot-end / front view!).
        // In legacy 2D front/foot-end view, locked-out arms foreshorten (~135-155 deg).
        // When wrists are occluded behind 20 kg plates in side view (armsOccluded3D), skip lockout failure.
        val lockoutFailMaxDeg = if (used3DArm || isSideOrOblique) 158f else 128f
        val lockoutGoodMinDeg = if (used3DArm || isSideOrOblique) 165f else 140f
        if (!armsOccluded3D) {
            if (lockoutElbowDeg in 60f..lockoutFailMaxDeg) {
                verdict = Verdict.NO_LIFT
                issues += texts.get("fb_bench_incomplete_lockout", lockoutElbowDeg.toInt())
            } else if (lockoutElbowDeg >= lockoutGoodMinDeg) {
                highlights += texts.get("fb_bench_solid_lockout", lockoutElbowDeg.toInt())
            }

            if ((used3DArm || isSideOrOblique) && bottomForearmDev in 18f..65f) {
                if (verdict == Verdict.GOOD_LIFT) verdict = Verdict.BORDERLINE
                issues += texts.get("fb_bench_forearm_off_vertical", bottomForearmDev.toInt())
            }
        }

        // Consistent 3D reference selector (prevents midpoint<->single-side jumps when one side drops out)
        fun buildConsistentRef3D(
            startI: Int,
            endI: Int,
            leftSel: (PoseLandmarks3D) -> Point3D?,
            rightSel: (PoseLandmarks3D) -> Point3D?
        ): (PoseLandmarks3D) -> Point3D? {
            var bothCount = 0
            var leftCount = 0
            var rightCount = 0
            for (i in startI..endI) {
                val p3 = poses3d.getOrNull(i) ?: continue
                val lOk = leftSel(p3)?.isReliable() == true
                val rOk = rightSel(p3)?.isReliable() == true
                if (lOk && rOk) bothCount++
                if (lOk) leftCount++
                if (rOk) rightCount++
            }
            return when {
                bothCount >= 6 -> { p3 ->
                    val l = leftSel(p3)?.takeIf { it.isReliable() }
                    val r = rightSel(p3)?.takeIf { it.isReliable() }
                    if (l != null && r != null) Geometry3DUtils.midpoint(l, r) else null
                }
                leftCount >= rightCount -> { p3 -> leftSel(p3)?.takeIf { it.isReliable() } }
                else -> { p3 -> rightSel(p3)?.takeIf { it.isReliable() } }
            }
        }

        // Convert camera-space 3D point to pinhole ray (x/z, y/z) so multiplying by a clip-median
        // depth `baseZ` yields true metric mm in the image plane without monocular global-Z breathing.
        fun rayXY(pt: Point3D): Pair<Float, Float> =
            if (pt.zMm > 100f) (pt.xMm / pt.zMm) to (pt.yMm / pt.zMm) else pt.xMm to pt.yMm

        // IPF Hip / glute contact on bench check:
        // Uses depth-pinned metric Y `(hip.yMm / hip.zMm) * baseHipZ` when 3D poses exist so
        // monocular global-Z breathing never triggers fake hip lifts, cross-checked against
        // ankle-relative vertical lift to reject handheld camera vertical tilt.
        if (hasAny3DInRep) {
            val hipRefSel = buildConsistentRef3D(seg.startIdx, seg.endIdx, { it.leftHip }, { it.rightHip })
            val ankleRefSel = buildConsistentRef3D(seg.startIdx, seg.endIdx, { it.leftAnkle }, { it.rightAnkle })

            val hipRawRaysY = mutableListOf<Float>()
            val hipRelRaysY = mutableListOf<Float>()
            val hipDepthsMm = mutableListOf<Float>()
            for (i in seg.startIdx..seg.endIdx) {
                val p3 = poses3d.getOrNull(i) ?: continue
                val h3 = hipRefSel(p3) ?: continue
                val (_, hyRay) = rayXY(h3)
                hipRawRaysY += hyRay
                if (h3.zMm > 100f) hipDepthsMm += h3.zMm
                val a3 = ankleRefSel(p3)
                if (a3 != null && (h3.zMm > 100f) == (a3.zMm > 100f)) {
                    val (_, ayRay) = rayXY(a3)
                    hipRelRaysY += (hyRay - ayRay)
                }
            }
            if (hipRawRaysY.size >= 6) {
                val scaleMm = if (hipDepthsMm.size >= 3) {
                    hipDepthsMm.sort()
                    hipDepthsMm[hipDepthsMm.size / 2]
                } else 1f
                fun liftCmFromRays(rays: List<Float>): Float {
                    val baseEnd = min(rays.size - 1, 3)
                    val startVals = rays.subList(0, baseEnd + 1).sorted()
                    val baseY = startVals[startVals.size / 2]
                    val sorted = rays.sorted()
                    val peakHighY = sorted[(sorted.size * 0.10f).toInt().coerceIn(0, sorted.lastIndex)]
                    return ((baseY - peakHighY) * scaleMm / 10f).coerceAtLeast(0f)
                }
                val rawLiftCm = liftCmFromRays(hipRawRaysY)
                val hipLiftCm = if (hipRelRaysY.size >= 6) {
                    min(rawLiftCm, liftCmFromRays(hipRelRaysY))
                } else rawLiftCm

                if (hipLiftCm >= 6.5f) {
                    verdict = if (strictIpf) Verdict.NO_LIFT else if (verdict == Verdict.GOOD_LIFT) Verdict.BORDERLINE else verdict
                    issues += texts.get("fb_bench_hips_lifted", BiomechanicsCommon.fmt1(hipLiftCm))
                } else if (hipLiftCm <= 3.5f) {
                    highlights += texts.get("fb_bench_hips_planted")
                }
            }
        } else {
            val repHipYs = mutableListOf<Float>()
            for (i in seg.startIdx..seg.endIdx) {
                val p = poses[i] ?: continue
                val hy = when {
                    p.leftHip != null && p.rightHip != null -> (p.leftHip.y + p.rightHip.y) * 0.5f
                    else -> (p.hip(activeSide) ?: p.leftHip ?: p.rightHip)?.y
                } ?: continue
                repHipYs += hy
            }
            if (repHipYs.size >= 6) {
                val baseEnd = min(repHipYs.size - 1, 3)
                val startHips = repHipYs.subList(0, baseEnd + 1).sorted()
                val baseHipY = startHips[startHips.size / 2]
                val sortedHips = repHipYs.sorted()
                val peakHighHipY = sortedHips[(sortedHips.size * 0.10f).toInt().coerceIn(0, sortedHips.lastIndex)]
                val hipLiftNormY = (baseHipY - peakHighHipY).coerceAtLeast(0f)
                val hipLiftCm = hipLiftNormY * cmPerNormY
                if (hipLiftCm >= 6.5f && hipLiftNormY >= 0.045f) {
                    verdict = if (strictIpf) Verdict.NO_LIFT else if (verdict == Verdict.GOOD_LIFT) Verdict.BORDERLINE else verdict
                    issues += texts.get("fb_bench_hips_lifted", BiomechanicsCommon.fmt1(hipLiftCm))
                } else if (hipLiftNormY <= 0.025f) {
                    highlights += texts.get("fb_bench_hips_planted")
                }
            }
        }

        // IPF Foot placement stability check:
        // In 3D mode, pin each reliable ankle's camera ray `(x/z, y/z)` to its clip-median metric depth
        // `baseZ` to eliminate monocular global-Z breathing (which otherwise invents 10-20 cm of fake
        // foot motion when arms move). Taking `min(rawPinned, hipRelativePinned)` eliminates handheld
        // camera pan while preventing a real hip lift from falsely blaming stationary feet.
        // Never fall back to un-gated 2D ankles when 3D poses exist and mark the ankles occluded.
        val endCheck = (seg.endIdx - 2).coerceAtLeast(seg.startIdx)
        if (hasAny3DInRep) {
            val hipRefSel = buildConsistentRef3D(seg.startIdx, endCheck, { it.leftHip }, { it.rightHip })

            fun measureFootShift3DCm(selector: (PoseLandmarks3D) -> Point3D?): Float? {
                val rawRays = mutableListOf<Pair<Float, Float>>()
                val relRays = mutableListOf<Pair<Float, Float>>()
                val depthsMm = mutableListOf<Float>()
                for (i in seg.startIdx..endCheck) {
                    val p3 = poses3d.getOrNull(i) ?: continue
                    val pt = selector(p3)?.takeIf { it.isReliable() } ?: continue
                    val (ax, ay) = rayXY(pt)
                    rawRays += ax to ay
                    if (pt.zMm > 100f) depthsMm += pt.zMm
                    val h3 = hipRefSel(p3)
                    if (h3 != null && (pt.zMm > 100f) == (h3.zMm > 100f)) {
                        val (hx, hy) = rayXY(h3)
                        relRays += (ax - hx) to (ay - hy)
                    }
                }
                if (rawRays.size < 6) return null
                val scaleMm = if (depthsMm.size >= 3) {
                    depthsMm.sort()
                    depthsMm[depthsMm.size / 2]
                } else 1f

                fun p90DistCm(rays: List<Pair<Float, Float>>): Float {
                    val basePts = rays.take(4)
                    val bx = basePts.map { it.first }.sorted()[basePts.size / 2]
                    val by = basePts.map { it.second }.sorted()[basePts.size / 2]
                    val distsCm = rays.map { (x, y) ->
                        kotlin.math.hypot((x - bx).toDouble(), (y - by).toDouble()).toFloat() * scaleMm / 10f
                    }.sorted()
                    return distsCm[(distsCm.size * 0.90f).toInt().coerceIn(0, distsCm.lastIndex)]
                }

                val rawCm = p90DistCm(rawRays)
                return if (relRays.size >= 6) min(rawCm, p90DistCm(relRays)) else rawCm
            }

            val footShifts3DCm = listOfNotNull(
                measureFootShift3DCm { it.leftAnkle },
                measureFootShift3DCm { it.rightAnkle }
            )
            if (footShifts3DCm.isNotEmpty()) {
                val maxFootShiftCm = footShifts3DCm.max()
                if (maxFootShiftCm >= 7.5f) {
                    if (verdict == Verdict.GOOD_LIFT) verdict = Verdict.BORDERLINE
                    issues += texts.get("fb_bench_foot_movement", BiomechanicsCommon.fmt1(maxFootShiftCm))
                } else if (maxFootShiftCm <= 3.5f) {
                    highlights += texts.get("fb_bench_stable_feet")
                }
            }
        } else {
            fun consistentHip2D(p: PoseLandmarks?): Point2D? {
                if (p == null) return null
                return if (p.leftHip != null && p.rightHip != null) {
                    Point2D((p.leftHip.x + p.rightHip.x) * 0.5f, (p.leftHip.y + p.rightHip.y) * 0.5f, 1f)
                } else null
            }

            fun measureFootShiftNormY(selector: (PoseLandmarks) -> Point2D?): Float? {
                val rawPts = mutableListOf<Point2D>()
                val relPts = mutableListOf<Point2D>()
                for (i in seg.startIdx..endCheck) {
                    val p = poses[i] ?: continue
                    val pt = selector(p) ?: continue
                    rawPts += pt
                    val hp = consistentHip2D(p)
                    if (hp != null) {
                        relPts += Point2D(pt.x - hp.x, pt.y - hp.y, 1f)
                    }
                }
                if (rawPts.size < 6) return null
                fun p90Norm(pts: List<Point2D>): Float {
                    val bx = pts.take(4).map { it.x }.sorted()[min(3, pts.size - 1) / 2]
                    val by = pts.take(4).map { it.y }.sorted()[min(3, pts.size - 1) / 2]
                    val dists = pts.map {
                        GeometryUtils.distanceNormY(it, Point2D(bx, by, 1f), aspectRatio)
                    }.sorted()
                    return dists[(dists.size * 0.90f).toInt().coerceIn(0, dists.lastIndex)]
                }
                val rawShift = p90Norm(rawPts)
                return if (relPts.size >= 6) min(rawShift, p90Norm(relPts)) else rawShift
            }

            val footNormShifts = listOfNotNull(
                measureFootShiftNormY { it.leftAnkle },
                measureFootShiftNormY { it.rightAnkle }
            )
            if (footNormShifts.isNotEmpty()) {
                val maxNormShift = footNormShifts.max()
                val maxFootShiftCm = maxNormShift * cmPerNormY
                if (maxFootShiftCm >= 7.5f && maxNormShift >= 0.055f) {
                    if (verdict == Verdict.GOOD_LIFT) verdict = Verdict.BORDERLINE
                    issues += texts.get("fb_bench_foot_movement", BiomechanicsCommon.fmt1(maxFootShiftCm))
                } else if (maxNormShift <= 0.025f) {
                    highlights += texts.get("fb_bench_stable_feet")
                }
            }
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
            benchPauseSec = common.pauseDurationSec,
            minElbowAngleDeg = if (!armsOccluded3D && minElbowDeg.isFinite()) minElbowDeg else null,
            forearmDeviationDeg = if (!armsOccluded3D && bottomForearmDev in 1f..65f) bottomForearmDev else null,
            lockoutElbowAngleDeg = if (!armsOccluded3D && lockoutElbowDeg >= 60f) lockoutElbowDeg else null,
            jCurveTowardHeadCm = jCurveCm,
            verdict = verdict,
            issues = issues,
            highlights = highlights,
            used3DMetrics = hasAny3DInRep,
            occludedWarning = armsOccluded3D
        )
    }
}
