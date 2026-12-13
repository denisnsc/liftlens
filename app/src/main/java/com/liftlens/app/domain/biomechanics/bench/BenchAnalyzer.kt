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
        isFrontOrOblique: Boolean
    ): List<PoseLandmarks?> {
        val lwXs = mutableListOf<Float>()
        val rwXs = mutableListOf<Float>()
        val barYs = mutableListOf<Float>()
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
            if (isFrontOrOblique) {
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
                val w = lw ?: rw
                val e = if (lw != null) le else re
                if (w != null && (shY == null || w.y <= shY + 0.05f) && (e == null || w.y <= e.y + 0.025f)) {
                    barYs += w.y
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

        val lwAnchorX = medianOf(lwXs)
        val rwAnchorX = medianOf(rwXs)
        barYs.sort()
        val barTopY = if (barYs.size >= 3) barYs[(barYs.size * 0.12f).toInt().coerceIn(0, barYs.lastIndex)] else null
        val barBotY = if (barYs.size >= 3) barYs[(barYs.size * 0.96f).toInt().coerceIn(0, barYs.lastIndex)] else null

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

            fun filterWrist(w: Point2D?, anchorX: Float?, elbow: Point2D?): Point2D? {
                if (w == null) return null
                if (isFrontOrOblique && anchorX != null && abs(w.x - anchorX) > 0.065f) return null
                if (barTopY != null && barBotY != null) {
                    if (w.y < barTopY - 0.055f || w.y > barBotY + 0.055f) return null
                }
                if (isFrontOrOblique && shY != null && w.y > shY - 0.01f) return null
                if (elbow != null && w.y > elbow.y + 0.025f) return null
                return w
            }

            lw = filterWrist(lw, lwAnchorX, le)
            rw = filterWrist(rw, rwAnchorX, re)

            // Rigid steel barbell invariant: drop lower glitched wrist if hands diverge vertically > 0.04
            if (isFrontOrOblique && lw != null && rw != null && abs(lw.y - rw.y) > 0.04f) {
                if (lw.y > rw.y) lw = null else rw = null
            }

            fun filterElbow(e: Point2D?, anchorX: Float?, wrist: Point2D?): Point2D? {
                if (e == null) return null
                if (isFrontOrOblique && anchorX != null && abs(e.x - anchorX) > 0.10f) return null
                if (barTopY != null && barBotY != null) {
                    if (e.y < barTopY - 0.01f || e.y > barBotY + 0.15f) return null
                }
                if (wrist != null && e.y < wrist.y - 0.025f) return null
                return e
            }

            le = filterElbow(le, lwAnchorX, lw)
            re = filterElbow(re, rwAnchorX, rw)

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

    fun deriveBarAnchor(
        pose: PoseLandmarks,
        side: BodySide,
        isFrontOrOblique: Boolean,
        stableBenchCenterX: Float? = null
    ): Point2D? {
        fun validWrist(w: Point2D?, elbow: Point2D?): Point2D? {
            if (w == null) return null
            val shY = listOfNotNull(pose.leftShoulder?.y, pose.rightShoulder?.y).minOrNull()
            val maxAllowedY = if (isFrontOrOblique && shY != null) shY - 0.015f else shY?.plus(0.05f)
            if (maxAllowedY != null && w.y > maxAllowedY) return null
            if (elbow != null && w.y > elbow.y + 0.025f) return null
            return w
        }

        if (isFrontOrOblique) {
            val lw = validWrist(pose.leftWrist, pose.leftElbow)
            val rw = validWrist(pose.rightWrist, pose.rightElbow)
            val ls = pose.leftShoulder
            val rs = pose.rightShoulder
            val centerX = if (ls != null && rs != null && abs(ls.x - rs.x) >= 0.08f) {
                (ls.x + rs.x) * 0.5f
            } else null
            val anchorX = stableBenchCenterX ?: centerX

            return when {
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
        }

        return validWrist(pose.wrist(side), pose.elbow(side))
            ?: validWrist(pose.leftWrist, pose.leftElbow)
            ?: validWrist(pose.rightWrist, pose.rightElbow)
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

    internal fun computeFrameAngles(
        pose: PoseLandmarks,
        side: BodySide,
        aspectRatio: Float,
        pose3d: PoseLandmarks3D? = null
    ): FrameAngles {
        if (pose3d != null) {
            val arm3d = reliableBenchArm3D(pose3d, side)
            val elbow3d = arm3d?.let { (s, e, w) -> Geometry3DUtils.jointAngle3DDeg(s, e, w) }
            val forearm3d = arm3d?.let { (_, e, w) -> Geometry3DUtils.angleFromVerticalUp3DDeg(e, w) }
            val knee3d = Geometry3DUtils.kneeAngle3DDeg(pose3d, side)
            // When 3D pose exists, respect calibrated occlusion gating: if wrists are hidden behind a
            // 20 kg plate (uncMm > 220 mm), return null rather than hallucinating fake 2D elbow angles.
            return FrameAngles(elbow3d, forearm3d, knee3d)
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

    private fun reliableBenchArm3D(
        pose3d: PoseLandmarks3D,
        preferredSide: BodySide
    ): Triple<Point3D, Point3D, Point3D>? {
        fun trySide(s: BodySide): Triple<Point3D, Point3D, Point3D>? {
            val sh = pose3d.shoulder(s)?.takeIf { it.isReliable() } ?: return null
            val el = pose3d.elbow(s)?.takeIf { it.isReliable() } ?: return null
            val wr = pose3d.wrist(s)?.takeIf { it.isReliable() } ?: return null
            return Triple(sh, el, wr)
        }
        val other = if (preferredSide == BodySide.LEFT) BodySide.RIGHT else BodySide.LEFT
        return trySide(preferredSide) ?: trySide(other)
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
        poses3d: List<PoseLandmarks3D?> = emptyList()
    ): RepMetrics {
        val issues = mutableListOf<String>()
        val highlights = mutableListOf<String>()

        val isProfile = cameraView == CameraView.PROFILE
        var minElbowDeg = Float.POSITIVE_INFINITY
        var bottomForearmDev = 0f
        var lockoutElbowDeg = 0f
        var hasAny3DInRep = false
        var reliableArm3DCount = 0
        var total3DFramesInRep = 0

        for (i in seg.startIdx..seg.endIdx) {
            val p3 = poses3d.getOrNull(i)
            if (p3 != null) {
                hasAny3DInRep = true
                total3DFramesInRep++
                val arm = reliableBenchArm3D(p3, activeSide)
                if (arm != null) {
                    reliableArm3DCount++
                    val (s, e, w) = arm
                    val elbowAng = Geometry3DUtils.jointAngle3DDeg(s, e, w)
                    if (elbowAng < minElbowDeg) minElbowDeg = elbowAng
                    if (i >= seg.endIdx - 3 && elbowAng > lockoutElbowDeg) {
                        lockoutElbowDeg = elbowAng
                    }
                    if (i == seg.turnaroundIdx) {
                        bottomForearmDev = Geometry3DUtils.angleFromVerticalUp3DDeg(e, w)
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
                if (elbowAng < minElbowDeg) minElbowDeg = elbowAng
                if (i >= seg.endIdx - 3 && elbowAng > lockoutElbowDeg) {
                    lockoutElbowDeg = elbowAng
                }
            }
            if (isProfile && elbow != null && wrist != null && i == seg.turnaroundIdx) {
                bottomForearmDev = GeometryUtils.angleFromVerticalUpDeg(elbow, wrist, aspectRatio)
            }
        }

        val used3DArm = hasAny3DInRep && reliableArm3DCount >= 3
        val armsOccluded3D = hasAny3DInRep && !used3DArm

        val bottomBar = barPoints[seg.turnaroundIdx]
        val endBar = barPoints[seg.endIdx]
        val jCurveCm = if (isProfile && bottomBar != null && endBar != null) {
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
        val lockoutFailMaxDeg = if (used3DArm || isProfile) 158f else 128f
        val lockoutGoodMinDeg = if (used3DArm || isProfile) 165f else 140f
        if (!armsOccluded3D) {
            if (lockoutElbowDeg in 60f..lockoutFailMaxDeg) {
                verdict = Verdict.NO_LIFT
                issues += texts.get("fb_bench_incomplete_lockout", lockoutElbowDeg.toInt())
            } else if (lockoutElbowDeg >= lockoutGoodMinDeg) {
                highlights += texts.get("fb_bench_solid_lockout", lockoutElbowDeg.toInt())
            }

            if ((used3DArm || isProfile) && bottomForearmDev in 18f..65f) {
                if (verdict == Verdict.GOOD_LIFT) verdict = Verdict.BORDERLINE
                issues += texts.get("fb_bench_forearm_off_vertical", bottomForearmDev.toInt())
            }
        }

        // IPF Hip / glute contact on bench check (prefer true 3D metric vertical lift when available)
        val repHip3DYmm = mutableListOf<Float>()
        for (i in seg.startIdx..seg.endIdx) {
            val p3 = poses3d.getOrNull(i) ?: continue
            val h3 = Geometry3DUtils.pickReliable(p3.leftHip, p3.rightHip) ?: continue
            repHip3DYmm += h3.yMm
        }
        if (repHip3DYmm.size >= 6) {
            val baseEnd = min(repHip3DYmm.size - 1, 3)
            val startHips = repHip3DYmm.subList(0, baseEnd + 1).sorted()
            val baseHipMm = startHips[startHips.size / 2]
            val sortedHips = repHip3DYmm.sorted()
            val peakHighHipMm = sortedHips[(sortedHips.size * 0.10f).toInt().coerceIn(0, sortedHips.lastIndex)]
            val hipLiftCm = ((baseHipMm - peakHighHipMm) / 10f).coerceAtLeast(0f)
            if (hipLiftCm >= 6.5f) {
                verdict = if (strictIpf) Verdict.NO_LIFT else if (verdict == Verdict.GOOD_LIFT) Verdict.BORDERLINE else verdict
                issues += texts.get("fb_bench_hips_lifted", BiomechanicsCommon.fmt1(hipLiftCm))
            } else if (hipLiftCm <= 3.5f) {
                highlights += texts.get("fb_bench_hips_planted")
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

        // IPF Foot placement stability check (prefer 3D metric shift when reliable ankles exist)
        fun measureFootShift3DCm(selector: (PoseLandmarks3D) -> Point3D?): Float? {
            val pts = mutableListOf<Point3D>()
            val endCheck = (seg.endIdx - 2).coerceAtLeast(seg.startIdx)
            for (i in seg.startIdx..endCheck) {
                val pt = poses3d.getOrNull(i)?.let(selector)?.takeIf { it.isReliable() } ?: continue
                pts += pt
            }
            if (pts.size < 6) return null
            val basePts = pts.take(4)
            val bx = basePts.map { it.xMm }.sorted()[basePts.size / 2]
            val by = basePts.map { it.yMm }.sorted()[basePts.size / 2]
            val bz = basePts.map { it.zMm }.sorted()[basePts.size / 2]
            val basePt = Point3D(bx, by, bz)
            val distsCm = pts.map { Geometry3DUtils.distanceCm(it, basePt) }.sorted()
            return distsCm[(distsCm.size * 0.90f).toInt().coerceIn(0, distsCm.lastIndex)]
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
        } else {
            fun measureFootShiftNormY(selector: (PoseLandmarks) -> Point2D?): Float? {
                val pts = mutableListOf<Point2D>()
                val endCheck = (seg.endIdx - 2).coerceAtLeast(seg.startIdx)
                for (i in seg.startIdx..endCheck) {
                    val pt = poses[i]?.let(selector) ?: continue
                    pts += pt
                }
                if (pts.size < 6) return null
                val bx = pts.take(4).map { it.x }.sorted()[min(3, pts.size - 1) / 2]
                val by = pts.take(4).map { it.y }.sorted()[min(3, pts.size - 1) / 2]
                val dists = pts.map {
                    GeometryUtils.distanceNormY(it, Point2D(bx, by, 1f), aspectRatio)
                }.sorted()
                return dists[(dists.size * 0.90f).toInt().coerceIn(0, dists.lastIndex)]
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
