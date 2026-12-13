package com.liftlens.app.domain.biomechanics.squat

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
import kotlin.math.abs
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.min

/**
 * Squat-specific biomechanics: bar anchoring, symmetric/profile depth measurement,
 * in-rep knee interpolation, good-morning detection, and IPF depth judging.
 */
object SquatAnalyzer {

    const val MAX_IN_REP_KNEE_GAP_US = 250_000L
    const val BOTTOM_WINDOW_HALF_US = 300_000L
    const val MIN_OBSERVED_DEPTH_SAMPLES = 2
    const val HIP_SHIFT_WARN_CM = 3.2f
    private const val HIP_SHIFT_MIN_FRONT_LAT_X = 0.90f

    private data class DepthSample(
        val deg: Float,
        val directlyObserved: Boolean
    )

    fun deriveBarAnchor(
        pose: PoseLandmarks,
        side: BodySide,
        isFrontOrOblique: Boolean
    ): Point2D? {
        if (isFrontOrOblique) {
            val ls = pose.leftShoulder
            val rs = pose.rightShoulder
            return when {
                ls != null && rs != null -> Point2D(
                    x = (ls.x + rs.x) * 0.5f,
                    y = (ls.y + rs.y) * 0.5f,
                    confidence = min(ls.confidence, rs.confidence)
                )
                else -> pose.shoulder(side) ?: ls ?: rs
            }
        }
        val shoulder = pose.shoulder(side) ?: pose.leftShoulder ?: pose.rightShoulder
        val wrist = pose.wrist(side)
        return when {
            shoulder != null && wrist != null && wrist.confidence > 0.55f -> Point2D(
                x = shoulder.x * 0.80f + wrist.x * 0.20f,
                y = shoulder.y * 0.84f + wrist.y * 0.16f,
                confidence = min(shoulder.confidence, wrist.confidence)
            )
            shoulder != null -> shoulder
            else -> wrist
        }
    }

    /**
     * Rejects phantom standing bar bumps / rack-plate glitches where the lifter is observed
     * standing completely upright throughout the turnaround bottom window.
     * If knees/hips are occluded at the bottom (no bottom observations), keeps the rep so
     * [evaluateRep] accurately reports [Verdict.INSUFFICIENT_DATA].
     */
    internal fun isValidRepSegment(
        seg: RepSegmenter.RawRepSegment,
        poses: List<PoseLandmarks?>,
        timestampsUs: LongArray,
        activeSide: BodySide,
        aspectRatio: Float,
        poses3d: List<PoseLandmarks3D?> = emptyList()
    ): Boolean {
        val turnTs = timestampsUs[seg.turnaroundIdx]
        var bottomObserved = 0
        var minBottomKneeDeg = Float.POSITIVE_INFINITY
        var minBottomDepthDeg = Float.POSITIVE_INFINITY

        for (i in seg.startIdx..seg.endIdx) {
            if (abs(timestampsUs[i] - turnTs) > BOTTOM_WINDOW_HALF_US) continue
            val p3 = poses3d.getOrNull(i)
            if (p3 != null) {
                val k3 = Geometry3DUtils.kneeAngle3DDeg(p3, activeSide)
                val d3 = compute3DDepthDeg(p3, activeSide)
                if (k3 != null || d3 != null) bottomObserved++
                if (k3 != null && k3 < minBottomKneeDeg) minBottomKneeDeg = k3
                if (d3 != null && d3 < minBottomDepthDeg) minBottomDepthDeg = d3
                continue
            }
            val p = poses[i] ?: continue
            val k2 = BiomechanicsCommon.kneeAngleDeg(p, activeSide, aspectRatio)
            val h = p.hip(activeSide) ?: p.leftHip ?: p.rightHip
            val k = p.knee(activeSide) ?: p.leftKnee ?: p.rightKnee
            val d2 = if (h != null && k != null) GeometryUtils.squatHipToParallelSignedDeg(h, k, aspectRatio) else null
            if (k2 != null || d2 != null) bottomObserved++
            if (k2 != null && k2 < minBottomKneeDeg) minBottomKneeDeg = k2
            if (d2 != null && d2 < minBottomDepthDeg) minBottomDepthDeg = d2
        }
        // Only reject when bottom landmarks ARE directly observed AND prove the lifter stood upright.
        // In native 3D mode (viewpoint-invariant), a post-set rerack dip onto J-cups stays > 45°
        // above horizontal even if one leg steps forward (bending one knee to ~120°), whereas in
        // legacy 2D oblique views foreshortening needs the wider 55°/145° guard.
        if (bottomObserved >= 2 && minBottomDepthDeg.isFinite()) {
            val isStanding3D = poses3d.isNotEmpty() && (
                minBottomDepthDeg > 45f ||
                    (minBottomDepthDeg > 35f && (!minBottomKneeDeg.isFinite() || minBottomKneeDeg > 135f))
                )
            val isStanding2D = poses3d.isEmpty() &&
                minBottomDepthDeg > 55f &&
                (!minBottomKneeDeg.isFinite() || minBottomKneeDeg > 145f)
            if (isStanding3D || isStanding2D) {
                return false
            }
        }
        return true
    }

    internal fun computeFrameAngles(
        pose: PoseLandmarks,
        side: BodySide,
        cameraView: CameraView,
        aspectRatio: Float,
        calibratedFemurNormY: Float,
        pose3d: PoseLandmarks3D? = null
    ): FrameAngles {
        if (pose3d != null) {
            val depth3d = compute3DDepthDeg(pose3d, side)
            val ipfCm = compute3DIpfSurfaceDepthCm(pose3d, side)
            val sh3 = Geometry3DUtils.pickReliable(pose3d.leftShoulder, pose3d.rightShoulder)
            val hip3 = Geometry3DUtils.pickReliable(pose3d.leftHip, pose3d.rightHip)
            val torsoLean3d = if (sh3 != null && hip3 != null) {
                Geometry3DUtils.angleFromVerticalUp3DDeg(hip3, sh3)
            } else null
            val knee3d = Geometry3DUtils.kneeAngle3DDeg(pose3d, side)
            if (depth3d != null || torsoLean3d != null || knee3d != null) {
                return FrameAngles(
                    primaryAngleDeg = depth3d ?: computeSymmetricOrSideDepth(pose, side, cameraView, aspectRatio, calibratedFemurNormY),
                    secondaryAngleDeg = torsoLean3d ?: run {
                        val s = pose.shoulder(side) ?: pose.leftShoulder ?: pose.rightShoulder
                        val h = pose.hip(side) ?: pose.leftHip ?: pose.rightHip
                        if (h != null && s != null) GeometryUtils.angleFromVerticalUpDeg(h, s, aspectRatio) else null
                    },
                    kneeAngleDeg = knee3d ?: BiomechanicsCommon.kneeAngleDeg(pose, side, aspectRatio),
                    ipfSurfaceDepthCm = ipfCm
                )
            }
        }
        val shoulder = pose.shoulder(side) ?: pose.leftShoulder ?: pose.rightShoulder
        val hip = pose.hip(side) ?: pose.leftHip ?: pose.rightHip
        val depthDeg = computeSymmetricOrSideDepth(pose, side, cameraView, aspectRatio, calibratedFemurNormY)
        val torsoLeanDeg = if (hip != null && shoulder != null) {
            GeometryUtils.angleFromVerticalUpDeg(hip, shoulder, aspectRatio)
        } else null
        val kneeAngle = BiomechanicsCommon.kneeAngleDeg(pose, side, aspectRatio)
        return FrameAngles(depthDeg, torsoLeanDeg, kneeAngle, null)
    }

    internal fun evaluateRep(
        seg: RepSegmenter.RawRepSegment,
        rawSubjectPoses: List<PoseLandmarks?>,
        smoothedPoses: List<PoseLandmarks?>,
        timestampsUs: LongArray,
        activeSide: BodySide,
        cameraView: CameraView,
        aspectRatio: Float,
        calibratedFemurNormY: Float,
        common: RepCommonStats,
        strictIpf: Boolean,
        texts: TextProvider,
        rawPoses3d: List<PoseLandmarks3D?> = emptyList(),
        smoothedPoses3d: List<PoseLandmarks3D?> = emptyList(),
        barPoints: List<Point2D?> = emptyList()
    ): RepMetrics {
        val issues = mutableListOf<String>()
        val highlights = mutableListOf<String>()

        // 1. Collect bottom-window depth samples strictly within [seg.startIdx..seg.endIdx]
        //    and physically near the bottom of the rep (within 22% of rep vertical ROM from
        //    turnaround bar height) so when the true bottom is occluded behind a horizontal safety
        //    rail, half-stood-up edge frames 0.3s later are NEVER misread as "high squat".
        val turnTs = timestampsUs[seg.turnaroundIdx]
        val bottomBarY = barPoints.getOrNull(seg.turnaroundIdx)?.y
        val topBarY = listOfNotNull(
            barPoints.getOrNull(seg.startIdx)?.y,
            barPoints.getOrNull(seg.endIdx)?.y
        ).minOrNull()
        val repVertRomNormY = if (bottomBarY != null && topBarY != null) {
            (bottomBarY - topBarY).coerceAtLeast(0.03f)
        } else null
        val minBottomBarY = if (bottomBarY != null && repVertRomNormY != null) {
            bottomBarY - repVertRomNormY * 0.22f
        } else null

        val bottomDepthSamples3d = mutableListOf<Float>()
        val bottomIpfSurfaceSamplesCm = mutableListOf<Float>()
        val bottomDepthSamples2d = mutableListOf<DepthSample>()
        var occludedBottomFrames = 0
        var totalBottom3dFrames = 0

        for (i in seg.startIdx..seg.endIdx) {
            if (abs(timestampsUs[i] - turnTs) > BOTTOM_WINDOW_HALF_US) continue
            val frameBarY = barPoints.getOrNull(i)?.y
            if (minBottomBarY != null && frameBarY != null && frameBarY < minBottomBarY) continue
            val p3 = rawPoses3d.getOrNull(i)
            if (p3 != null) {
                totalBottom3dFrames++
                val d3 = compute3DDepthDeg(p3, activeSide)
                if (d3 != null) {
                    bottomDepthSamples3d += d3
                } else {
                    occludedBottomFrames++
                }
                compute3DIpfSurfaceDepthCm(p3, activeSide)?.let { bottomIpfSurfaceSamplesCm += it }
            }
            val sample = measureInRepDepth(
                rawPoses = rawSubjectPoses,
                timestampsUs = timestampsUs,
                frameIdx = i,
                repStartIdx = seg.startIdx,
                repEndIdx = seg.endIdx,
                activeSide = activeSide,
                cameraView = cameraView,
                aspectRatio = aspectRatio,
                calibratedFemurNormY = calibratedFemurNormY
            )
            if (sample != null) bottomDepthSamples2d += sample
        }

        val used3D = bottomDepthSamples3d.size >= MIN_OBSERVED_DEPTH_SAMPLES
        val occluded3D = totalBottom3dFrames >= MIN_OBSERVED_DEPTH_SAMPLES && !used3D

        // In 3D mode, use calibrated 3D depth; if 3D landmarks were heavily occluded at bottom,
        // avoid hallucinating 2D depth from occluded estimates — report INSUFFICIENT_DATA.
        val depthValue: Float? = when {
            used3D -> SignalSmoothing.movingMedian3(bottomDepthSamples3d).minOrNull()
            occluded3D -> null
            else -> {
                val observedDepths = bottomDepthSamples2d.filter { it.directlyObserved }.map { it.deg }
                if (observedDepths.size >= MIN_OBSERVED_DEPTH_SAMPLES) {
                    SignalSmoothing.movingMedian3(observedDepths).minOrNull()
                } else null
            }
        }

        val ipfSurfaceDepthCm: Float? = if (bottomIpfSurfaceSamplesCm.size >= MIN_OBSERVED_DEPTH_SAMPLES) {
            SignalSmoothing.movingMedian3(bottomIpfSurfaceSamplesCm).minOrNull()
        } else null

        var maxTorsoLean = 0f
        var minKneeDeg = Float.POSITIVE_INFINITY
        val bottomLeans = mutableListOf<Float>()
        var has3DTorso = false

        for (i in seg.startIdx..seg.endIdx) {
            val p3 = smoothedPoses3d.getOrNull(i)
            if (p3 != null) {
                val sh3 = Geometry3DUtils.pickReliable(p3.leftShoulder, p3.rightShoulder)
                val hip3 = Geometry3DUtils.pickReliable(p3.leftHip, p3.rightHip)
                if (sh3 != null && hip3 != null) {
                    has3DTorso = true
                    val lean = Geometry3DUtils.angleFromVerticalUp3DDeg(hip3, sh3)
                    if (lean > maxTorsoLean) maxTorsoLean = lean
                    if (abs(timestampsUs[i] - turnTs) <= BOTTOM_WINDOW_HALF_US) bottomLeans += lean
                }
                Geometry3DUtils.kneeAngle3DDeg(p3, activeSide)?.let { kneeAng ->
                    if (kneeAng < minKneeDeg) minKneeDeg = kneeAng
                }
                continue
            }
            val p = smoothedPoses[i] ?: continue
            val shoulder = p.shoulder(activeSide) ?: p.leftShoulder ?: p.rightShoulder
            val hip = p.hip(activeSide) ?: p.leftHip ?: p.rightHip
            val knee = p.knee(activeSide) ?: p.leftKnee ?: p.rightKnee
            val ankle = p.ankle(activeSide) ?: p.leftAnkle ?: p.rightAnkle

            if (hip != null && shoulder != null) {
                val lean = GeometryUtils.angleFromVerticalUpDeg(hip, shoulder, aspectRatio)
                if (lean > maxTorsoLean) maxTorsoLean = lean
                if (abs(timestampsUs[i] - turnTs) <= BOTTOM_WINDOW_HALF_US) bottomLeans += lean
            }
            if (hip != null && knee != null && ankle != null) {
                val kneeAng = GeometryUtils.jointAngleDeg(hip, knee, ankle, aspectRatio)
                if (kneeAng < minKneeDeg) minKneeDeg = kneeAng
            }
        }

        // In 3D mode, torso lean & good-morning check are valid from ANY camera angle (not just profile!)
        val torsoValid = cameraView == CameraView.PROFILE || has3DTorso
        val bottomTorsoLean = if (bottomLeans.isNotEmpty()) {
            bottomLeans.sorted()[bottomLeans.size / 2]
        } else 0f
        val earlyAscentEnd = min(seg.endIdx, seg.turnaroundIdx + max(2, (seg.endIdx - seg.turnaroundIdx) / 2))
        var maxEarlyAscentLean = bottomTorsoLean
        for (i in seg.turnaroundIdx..earlyAscentEnd) {
            val p3 = smoothedPoses3d.getOrNull(i)
            if (p3 != null) {
                val sh3 = Geometry3DUtils.pickReliable(p3.leftShoulder, p3.rightShoulder)
                val hip3 = Geometry3DUtils.pickReliable(p3.leftHip, p3.rightHip)
                if (sh3 != null && hip3 != null) {
                    val lean = Geometry3DUtils.angleFromVerticalUp3DDeg(hip3, sh3)
                    if (lean > maxEarlyAscentLean) maxEarlyAscentLean = lean
                }
                continue
            }
            val p = smoothedPoses[i] ?: continue
            val shoulder = p.shoulder(activeSide) ?: p.leftShoulder ?: p.rightShoulder
            val hip = p.hip(activeSide) ?: p.leftHip ?: p.rightHip
            if (shoulder != null && hip != null) {
                val lean = GeometryUtils.angleFromVerticalUpDeg(hip, shoulder, aspectRatio)
                if (lean > maxEarlyAscentLean) maxEarlyAscentLean = lean
            }
        }
        val hipRiseBeforeShoulders = torsoValid &&
            maxEarlyAscentLean >= 38f &&
            (maxEarlyAscentLean - bottomTorsoLean) >= 12f

        val kneeValue = if (minKneeDeg.isFinite()) minKneeDeg else null
        val hipShiftCm = compute3DHipShiftCm(
            seg = seg,
            poses3d = rawPoses3d.ifEmpty { smoothedPoses3d },
            cameraView = cameraView
        )
        val hipShiftDetected = hipShiftCm != null && abs(hipShiftCm) >= HIP_SHIFT_WARN_CM
        var verdict = Verdict.GOOD_LIFT

        if (torsoValid && maxTorsoLean > 52f) {
            if (verdict == Verdict.GOOD_LIFT) verdict = Verdict.BORDERLINE
            issues += texts.get("fb_squat_torso_lean", maxTorsoLean.toInt())
        }
        if (hipRiseBeforeShoulders) {
            if (verdict == Verdict.GOOD_LIFT) verdict = Verdict.BORDERLINE
            issues += texts.get("fb_squat_good_morning")
        }
        if (hipShiftDetected) {
            if (verdict == Verdict.GOOD_LIFT) verdict = Verdict.BORDERLINE
            val shiftKey = if (hipShiftCm!! > 0f) "fb_squat_hip_shift_left" else "fb_squat_hip_shift_right"
            issues += texts.get(shiftKey, BiomechanicsCommon.fmt1(abs(hipShiftCm)))
        }

        when (cameraView) {
            CameraView.FRONT -> {
                if (common.totalDriftCm > 9.5f) {
                    if (verdict == Verdict.GOOD_LIFT) verdict = Verdict.BORDERLINE
                    issues += texts.get("fb_squat_lateral_shift", BiomechanicsCommon.fmt1(common.totalDriftCm))
                } else if (!hipShiftDetected && common.totalDriftCm in 0.1f..6.0f) {
                    highlights += texts.get("fb_squat_symmetrical_bar", BiomechanicsCommon.fmt1(common.totalDriftCm))
                }
            }
            CameraView.PROFILE -> {
                if (common.maxFwdCm > 8.5f) {
                    if (verdict == Verdict.GOOD_LIFT) verdict = Verdict.BORDERLINE
                    issues += texts.get("fb_squat_forward_drift", BiomechanicsCommon.fmt1(common.maxFwdCm))
                } else if (common.totalDriftCm in 0.1f..6.5f) {
                    highlights += texts.get("fb_squat_vertical_bar", BiomechanicsCommon.fmt1(common.totalDriftCm))
                }
            }
            CameraView.OBLIQUE_3Q -> {
                if (common.totalDriftCm > 18.0f) {
                    if (verdict == Verdict.GOOD_LIFT) verdict = Verdict.BORDERLINE
                    issues += texts.get("fb_squat_large_shift", BiomechanicsCommon.fmt1(common.totalDriftCm))
                }
            }
        }

        val goodDepthCutoff = if (strictIpf) -2.0f else 0.0f
        val borderlineCutoff = if (strictIpf) 2.5f else 4.5f

        if (depthValue == null) {
            if (verdict != Verdict.NO_LIFT) verdict = Verdict.INSUFFICIENT_DATA
            issues.add(0, texts.get("fb_squat_depth_unmeasurable"))
        } else {
            val dStr = BiomechanicsCommon.formatSignedDeg(depthValue)
            when {
                depthValue <= goodDepthCutoff -> {
                    highlights += texts.get("fb_squat_solid_depth", dStr)
                }
                depthValue <= borderlineCutoff -> {
                    if (verdict == Verdict.GOOD_LIFT) verdict = Verdict.BORDERLINE
                    issues += texts.get("fb_squat_borderline_depth", dStr)
                }
                else -> {
                    verdict = Verdict.NO_LIFT
                    issues += texts.get("fb_squat_high", dStr)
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
            squatDepthDeg = depthValue,
            squatIpfSurfaceDepthCm = ipfSurfaceDepthCm,
            maxTorsoLeanDeg = if (torsoValid && maxTorsoLean > 0f) maxTorsoLean else null,
            minKneeAngleDeg = kneeValue,
            hipRiseBeforeShoulders = hipRiseBeforeShoulders,
            squatHipShiftCm = hipShiftCm,
            verdict = verdict,
            issues = issues,
            highlights = highlights,
            used3DMetrics = used3D || has3DTorso,
            occludedWarning = occluded3D || occludedBottomFrames > totalBottom3dFrames / 2
        )
    }

    /**
     * Measures signed 3D lateral pelvis shift (`midHip` relative to `midAnkle`) along the lifter's
     * anatomical right-to-left axis during a front or rear squat, in centimeters:
     * - Positive (`+cm`): pelvis shifts toward the lifter's anatomical LEFT leg.
     * - Negative (`-cm`): pelvis shifts toward the lifter's anatomical RIGHT leg.
     *
     * Strictly gated to `CameraView.FRONT` (which covers both front and rear views) AND
     * `|avgLatX| >= 0.90` (camera within ~25° of straight front/rear) so monocular depth noise
     * along camera Z on oblique/profile views can never produce phantom hip shifts.
     * Compensates mild camera roll using the planted floor ankle line and requires a sustained
     * (>= 2 frame) smoothed shift relative to the standing start of the rep.
     */
    internal fun compute3DHipShiftCm(
        seg: RepSegmenter.RawRepSegment,
        poses3d: List<PoseLandmarks3D?>,
        cameraView: CameraView
    ): Float? {
        if (cameraView != CameraView.FRONT || poses3d.isEmpty()) return null

        data class Sample(
            val dxMm: Float,
            val dyMm: Float,
            val dzMm: Float
        )

        val samples = mutableListOf<Sample>()
        val ankleSlopes = mutableListOf<Float>()
        var sumLatX = 0f
        var sumLatZ = 0f
        var latCount = 0

        val start = seg.startIdx.coerceIn(0, poses3d.lastIndex)
        val end = seg.endIdx.coerceIn(start, poses3d.lastIndex)
        for (i in start..end) {
            val p3 = poses3d[i] ?: continue
            val lh = p3.leftHip?.takeIf { it.isReliable() } ?: continue
            val rh = p3.rightHip?.takeIf { it.isReliable() } ?: continue
            val la = p3.leftAnkle?.takeIf { it.isReliable() } ?: continue
            val ra = p3.rightAnkle?.takeIf { it.isReliable() } ?: continue

            var lx = lh.xMm - rh.xMm
            var lz = lh.zMm - rh.zMm
            val ls = p3.leftShoulder?.takeIf { it.isReliable() }
            val rs = p3.rightShoulder?.takeIf { it.isReliable() }
            if (ls != null && rs != null) {
                lx += (ls.xMm - rs.xMm) * 0.5f
                lz += (ls.zMm - rs.zMm) * 0.5f
            }
            val len = hypot(lx, lz)
            if (len < 20f) continue
            sumLatX += lx / len
            sumLatZ += lz / len
            latCount++

            val ankleDx = la.xMm - ra.xMm
            if (abs(ankleDx) > 100f) {
                ankleSlopes += (la.yMm - ra.yMm) / ankleDx
            }

            val midHip = Geometry3DUtils.midpoint(lh, rh)
            val midAnkle = Geometry3DUtils.midpoint(la, ra)
            samples += Sample(
                dxMm = midHip.xMm - midAnkle.xMm,
                dyMm = midHip.yMm - midAnkle.yMm,
                dzMm = midHip.zMm - midAnkle.zMm
            )
        }

        if (samples.size < 5 || latCount < 5) return null
        val avgLen = hypot(sumLatX, sumLatZ)
        if (avgLen < 1e-3f) return null
        val avgLatX = sumLatX / avgLen
        val avgLatZ = sumLatZ / avgLen
        if (abs(avgLatX) < HIP_SHIFT_MIN_FRONT_LAT_X) return null

        val rollSlope = if (ankleSlopes.size >= 3) {
            ankleSlopes.sort()
            ankleSlopes[ankleSlopes.size / 2].coerceIn(-0.18f, 0.18f)
        } else 0f
        val invRollNorm = 1f / hypot(1f, rollSlope)

        val latCm = samples.map { s ->
            val dxLevelMm = (s.dxMm + rollSlope * s.dyMm) * invRollNorm
            (dxLevelMm * avgLatX + s.dzMm * avgLatZ) / 10f
        }

        val standCount = min(3, latCm.size)
        val baselineCm = latCm.subList(0, standCount).sorted()[standCount / 2]
        val smoothedDelta = SignalSmoothing.movingMedian3(latCm.map { it - baselineCm })

        val activeStart = if (smoothedDelta.size >= 6) 1 else 0
        val activeEnd = if (smoothedDelta.size >= 6) smoothedDelta.lastIndex - 1 else smoothedDelta.lastIndex
        val active = smoothedDelta.subList(activeStart, activeEnd + 1)
        if (active.isEmpty()) return null

        val peak = active.maxByOrNull { abs(it) } ?: return null
        val dirSign = if (peak >= 0f) 1f else -1f
        val sameSideMags = active.filter { it * dirSign > 0f }.map { abs(it) }.sortedDescending()
        val sustainedMag = when {
            sameSideMags.size >= 2 -> sameSideMags[1]
            sameSideMags.size == 1 -> sameSideMags[0]
            else -> 0f
        }
        return dirSign * sustainedMag
    }

    private fun compute3DDepthDeg(pose3d: PoseLandmarks3D, activeSide: BodySide): Float? {
        val lHip = pose3d.leftHip?.takeIf { it.isReliable() }
        val lKnee = pose3d.leftKnee?.takeIf { it.isReliable() }
        val rHip = pose3d.rightHip?.takeIf { it.isReliable() }
        val rKnee = pose3d.rightKnee?.takeIf { it.isReliable() }
        val leftD = if (lHip != null && lKnee != null) Geometry3DUtils.squatThighAngle3DDeg(lHip, lKnee) else null
        val rightD = if (rHip != null && rKnee != null) Geometry3DUtils.squatThighAngle3DDeg(rHip, rKnee) else null
        return when {
            leftD != null && rightD != null && abs(leftD - rightD) <= 18f -> (leftD + rightD) * 0.5f
            leftD != null && rightD != null -> {
                val lUnc = max(lHip!!.uncMm, lKnee!!.uncMm)
                val rUnc = max(rHip!!.uncMm, rKnee!!.uncMm)
                if (lUnc <= rUnc) leftD else rightD
            }
            activeSide == BodySide.LEFT -> leftD ?: rightD
            else -> rightD ?: leftD
        }
    }

    private fun compute3DIpfSurfaceDepthCm(pose3d: PoseLandmarks3D, activeSide: BodySide): Float? {
        val lC = pose3d.leftThighCrease?.takeIf { it.isReliable() }
        val lP = pose3d.leftPatellaTop?.takeIf { it.isReliable() }
        val rC = pose3d.rightThighCrease?.takeIf { it.isReliable() }
        val rP = pose3d.rightPatellaTop?.takeIf { it.isReliable() }
        val leftCm = if (lC != null && lP != null) Geometry3DUtils.ipfSurfaceDepthCm(lC, lP) else null
        val rightCm = if (rC != null && rP != null) Geometry3DUtils.ipfSurfaceDepthCm(rC, rP) else null
        return when {
            leftCm != null && rightCm != null && abs(leftCm - rightCm) <= 12f -> (leftCm + rightCm) * 0.5f
            leftCm != null && rightCm != null -> {
                val lUnc = max(lC!!.uncMm, lP!!.uncMm)
                val rUnc = max(rC!!.uncMm, rP!!.uncMm)
                if (lUnc <= rUnc) leftCm else rightCm
            }
            activeSide == BodySide.LEFT -> leftCm ?: rightCm
            else -> rightCm ?: leftCm
        }
    }

    private fun computeSymmetricOrSideDepth(
        pose: PoseLandmarks,
        activeSide: BodySide,
        cameraView: CameraView,
        aspectRatio: Float,
        calibratedFemurNormY: Float
    ): Float? {
        val leftDepth = if (pose.leftHip != null && pose.leftKnee != null) {
            GeometryUtils.squatHipToParallelSignedDeg(pose.leftHip, pose.leftKnee, aspectRatio, calibratedFemurNormY)
        } else null
        val rightDepth = if (pose.rightHip != null && pose.rightKnee != null) {
            GeometryUtils.squatHipToParallelSignedDeg(pose.rightHip, pose.rightKnee, aspectRatio, calibratedFemurNormY)
        } else null

        if (leftDepth != null && rightDepth != null) {
            val dxL = abs((pose.leftHip!!.x - pose.leftKnee!!.x) * aspectRatio)
            val dxR = abs((pose.rightHip!!.x - pose.rightKnee!!.x) * aspectRatio)
            val maxDx = max(dxL, dxR)
            val minDx = min(dxL, dxR)
            if (cameraView == CameraView.FRONT && maxDx > 1e-4f && minDx >= maxDx * 0.45f && abs(leftDepth - rightDepth) <= 15f) {
                return (leftDepth + rightDepth) * 0.5f
            }
            if (dxL > dxR * 1.6f) return leftDepth
            if (dxR > dxL * 1.6f) return rightDepth
            if (cameraView != CameraView.PROFILE && abs(leftDepth - rightDepth) <= 15f) {
                return (leftDepth + rightDepth) * 0.5f
            }
        }
        return if (activeSide == BodySide.LEFT) leftDepth ?: rightDepth else rightDepth ?: leftDepth
    }

    private fun measureInRepDepth(
        rawPoses: List<PoseLandmarks?>,
        timestampsUs: LongArray,
        frameIdx: Int,
        repStartIdx: Int,
        repEndIdx: Int,
        activeSide: BodySide,
        cameraView: CameraView,
        aspectRatio: Float,
        calibratedFemurNormY: Float
    ): DepthSample? {
        fun measureSide(side: BodySide): Pair<DepthSample, Float>? {
            val pose = rawPoses[frameIdx] ?: return null
            val hip = pose.hip(side) ?: return null
            val directKnee = pose.knee(side)
            if (directKnee != null) {
                val deg = GeometryUtils.squatHipToParallelSignedDeg(hip, directKnee, aspectRatio, calibratedFemurNormY)
                val dx = abs((hip.x - directKnee.x) * aspectRatio)
                return DepthSample(deg, directlyObserved = true) to dx
            }
            val interpKnee = interpolateKneeInRep(
                rawPoses, timestampsUs, frameIdx, repStartIdx, repEndIdx, side, MAX_IN_REP_KNEE_GAP_US
            ) ?: return null
            val deg = GeometryUtils.squatHipToParallelSignedDeg(hip, interpKnee, aspectRatio, calibratedFemurNormY)
            val dx = abs((hip.x - interpKnee.x) * aspectRatio)
            return DepthSample(deg, directlyObserved = false) to dx
        }

        val leftPair = measureSide(BodySide.LEFT)
        val rightPair = measureSide(BodySide.RIGHT)

        if (leftPair != null && rightPair != null) {
            val (left, dxL) = leftPair
            val (right, dxR) = rightPair
            val maxDx = max(dxL, dxR)
            val minDx = min(dxL, dxR)
            if (cameraView == CameraView.FRONT && maxDx > 1e-4f && minDx >= maxDx * 0.45f && abs(left.deg - right.deg) <= 15f) {
                return DepthSample((left.deg + right.deg) * 0.5f, left.directlyObserved && right.directlyObserved)
            }
            if (dxL > dxR * 1.6f) return left
            if (dxR > dxL * 1.6f) return right
            if (cameraView != CameraView.PROFILE && abs(left.deg - right.deg) <= 15f) {
                return DepthSample((left.deg + right.deg) * 0.5f, left.directlyObserved && right.directlyObserved)
            }
        }
        return if (activeSide == BodySide.LEFT) leftPair?.first ?: rightPair?.first else rightPair?.first ?: leftPair?.first
    }

    private fun interpolateKneeInRep(
        rawPoses: List<PoseLandmarks?>,
        timestampsUs: LongArray,
        frameIdx: Int,
        repStartIdx: Int,
        repEndIdx: Int,
        side: BodySide,
        maxGapUs: Long
    ): Point2D? {
        var lo = frameIdx - 1
        while (lo >= repStartIdx && rawPoses[lo]?.knee(side) == null) lo--
        if (lo < repStartIdx) return null

        var hi = frameIdx + 1
        while (hi <= repEndIdx && rawPoses[hi]?.knee(side) == null) hi++
        if (hi > repEndIdx) return null

        val spanUs = timestampsUs[hi] - timestampsUs[lo]
        if (spanUs <= 0L || spanUs > maxGapUs) return null

        val kLo = rawPoses[lo]?.knee(side) ?: return null
        val kHi = rawPoses[hi]?.knee(side) ?: return null
        val t = ((timestampsUs[frameIdx] - timestampsUs[lo]).toFloat() / spanUs.toFloat()).coerceIn(0f, 1f)
        return Point2D(
            x = kLo.x + (kHi.x - kLo.x) * t,
            y = kLo.y + (kHi.y - kLo.y) * t,
            confidence = min(kLo.confidence, kHi.confidence) * 0.85f
        )
    }
}
