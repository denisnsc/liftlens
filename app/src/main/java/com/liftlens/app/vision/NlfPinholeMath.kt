package com.liftlens.app.vision

import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sqrt
import kotlin.math.tan

/**
 * Pure-JVM mathematical core for NLF-L (v0.3.2) perspective crop warping,
 * pinhole 3D absolute reconstruction (`ptu3d.reconstruct_absolute`), and
 * full-set locked envelope lifter tracking.
 *
 * Kept strictly free of Android framework types so unit tests can verify bit-level
 * numerical parity directly against PyTorch NLF-L reference outputs.
 */
object NlfPinholeMath {

    const val INPUT_RESOLUTION = 384
    const val STRIDE_TEST = 32
    const val DEFAULT_FOV_DEGREES = 55.0
    const val MIX_3D_INSIDE_FOV = 0.5
    const val BORDER_FACTOR_1 = 1.0
    const val BORDER_FACTOR_2 = 0.6
    // Note: nlf_l_21pt_fp16.onnx outputs uncertainties_m ALREADY scaled by uncert_factor=3.0;
    // original NLF checks raw unc < 0.30 m, which equals scaled uncertainties_m < 0.90 m.
    const val MAX_VALID_SCALED_UNC_M = 0.90

    data class Mat3(val m: DoubleArray) {
        operator fun get(r: Int, c: Int): Double = m[r * 3 + c]

        fun transpose(): Mat3 = Mat3(
            doubleArrayOf(
                m[0], m[3], m[6],
                m[1], m[4], m[7],
                m[2], m[5], m[8]
            )
        )

        fun mul(other: Mat3): Mat3 {
            val out = DoubleArray(9)
            for (r in 0..2) {
                for (c in 0..2) {
                    out[r * 3 + c] =
                        this[r, 0] * other[0, c] +
                        this[r, 1] * other[1, c] +
                        this[r, 2] * other[2, c]
                }
            }
            return Mat3(out)
        }

        fun mulVec(x: Double, y: Double, z: Double): DoubleArray = doubleArrayOf(
            m[0] * x + m[1] * y + m[2] * z,
            m[3] * x + m[4] * y + m[5] * z,
            m[6] * x + m[7] * y + m[8] * z
        )

        /** Row-vector multiply: [x, y, z] * M (equivalent to M^T * v). */
        fun mulRowVec(x: Double, y: Double, z: Double): DoubleArray = doubleArrayOf(
            x * m[0] + y * m[3] + z * m[6],
            x * m[1] + y * m[4] + z * m[7],
            x * m[2] + y * m[5] + z * m[8]
        )

        fun inverse(): Mat3 {
            val a = m[0]; val b = m[1]; val c = m[2]
            val d = m[3]; val e = m[4]; val f = m[5]
            val g = m[6]; val h = m[7]; val i = m[8]

            val c00 = e * i - f * h
            val c01 = -(d * i - f * g)
            val c02 = d * h - e * g
            val c10 = -(b * i - c * h)
            val c11 = a * i - c * g
            val c12 = -(a * h - b * g)
            val c20 = b * f - c * e
            val c21 = -(a * f - c * d)
            val c22 = a * e - b * d

            val det = a * c00 + b * c01 + c * c02
            require(abs(det) > 1e-12) { "Singular 3x3 matrix (det=$det)" }
            val invDet = 1.0 / det
            return Mat3(
                doubleArrayOf(
                    c00 * invDet, c10 * invDet, c20 * invDet,
                    c01 * invDet, c11 * invDet, c21 * invDet,
                    c02 * invDet, c12 * invDet, c22 * invDet
                )
            )
        }
    }

    data class CropTransform(
        val kFull: Mat3,
        val kCrop: Mat3,
        val rMat: Mat3,
        /** Perspective homography mapping crop pixel [u, v, 1] -> source image pixel [sx, sy, sw]. */
        val hCropToSrc: Mat3,
        val boxScale: Double,
        val inputResolution: Int = INPUT_RESOLUTION
    )

    data class ReconstructedPose(
        /** [21 * 3] flattened camera-space 3D coordinates in millimeters (+X right, +Y down, +Z forward). */
        val coords3dCamMm: FloatArray,
        /** [21 * 2] flattened full-frame 2D pixel coordinates. */
        val coords2dFullPx: FloatArray,
        /** [21] calibrated 3D uncertainties in millimeters. */
        val uncertaintiesMm: FloatArray
    )

    /**
     * Exact replica of `ptu3d.intrinsic_matrix_from_field_of_view(fov_degrees, [H, W])`.
     */
    fun intrinsicMatrixFromFov(
        width: Int,
        height: Int,
        fovDegrees: Double = DEFAULT_FOV_DEGREES
    ): Mat3 {
        val largerSide = max(width, height).toDouble()
        val fovRad = fovDegrees * PI / 180.0
        val f = largerSide / (2.0 * tan(fovRad * 0.5))
        val cx = (width - 1).toDouble() * 0.5
        val cy = (height - 1).toDouble() * 0.5
        return Mat3(
            doubleArrayOf(
                f, 0.0, cx,
                0.0, f, cy,
                0.0, 0.0, 1.0
            )
        )
    }

    /**
     * Exact replica of `ptu3d.lookat_matrix(forward, up=[0, -1, 0])`.
     */
    fun lookatMatrix(fwdX: Double, fwdY: Double, fwdZ: Double): Mat3 {
        val fNorm = sqrt(fwdX * fwdX + fwdY * fwdY + fwdZ * fwdZ).coerceAtLeast(1e-9)
        val zx = fwdX / fNorm
        val zy = fwdY / fNorm
        val zz = fwdZ / fNorm

        // cross(new_z, [0, -1, 0]) = (zz, 0, -zx)
        var xx = zz
        var xy = 0.0
        var xz = -zx
        val xNorm = sqrt(xx * xx + xy * xy + xz * xz)
        if (xNorm < 1e-9) {
            xx = 1.0; xy = 0.0; xz = 0.0
        } else {
            xx /= xNorm; xy /= xNorm; xz /= xNorm
        }

        // new_y = cross(new_z, new_x)
        val yx = zy * xz - zz * xy
        val yy = zz * xx - zx * xz
        val yz = zx * xy - zy * xx

        return Mat3(
            doubleArrayOf(
                xx, xy, xz,
                yx, yy, yz,
                zx, zy, zz
            )
        )
    }

    /**
     * Exact replica of `MultipersonNLF._get_new_rotation_and_scale_nodist` + `_get_crops`
     * for single-crop inference (`num_aug = 1`, `distortion = 0`).
     */
    fun computeCropTransform(
        imageWidth: Int,
        imageHeight: Int,
        boxX: Float,
        boxY: Float,
        boxW: Float,
        boxH: Float,
        fovDegrees: Double = DEFAULT_FOV_DEGREES,
        inputResolution: Int = INPUT_RESOLUTION
    ): CropTransform {
        val kFull = intrinsicMatrixFromFov(imageWidth, imageHeight, fovDegrees)
        val invK = kFull.inverse()

        val cx = boxX.toDouble() + boxW.toDouble() * 0.5
        val cy = boxY.toDouble() + boxH.toDouble() * 0.5
        val ptsPx = arrayOf(
            doubleArrayOf(cx, cy),                         // center
            doubleArrayOf(cx, boxY.toDouble()),            // top
            doubleArrayOf(boxX.toDouble() + boxW, cy),     // right
            doubleArrayOf(cx, boxY.toDouble() + boxH),     // bottom
            doubleArrayOf(boxX.toDouble(), cy)             // left
        )

        val camPts = Array(5) { idx ->
            val v = invK.mulVec(ptsPx[idx][0], ptsPx[idx][1], 1.0)
            doubleArrayOf(v[0], v[1], 1.0)
        }

        val rMat = lookatMatrix(camPts[0][0], camPts[0][1], camPts[0][2])
        val kr = kFull.mul(rMat)

        val sideProj = Array(4) { idx ->
            val p = kr.mulVec(camPts[idx + 1][0], camPts[idx + 1][1], camPts[idx + 1][2])
            val denom = p[2].coerceAtLeast(1e-6)
            doubleArrayOf(p[0] / denom, p[1] / denom)
        }
        val vertSize = hypot2(sideProj[0][0] - sideProj[2][0], sideProj[0][1] - sideProj[2][1])
        val horizSize = hypot2(sideProj[1][0] - sideProj[3][0], sideProj[1][1] - sideProj[3][1])
        val boxSizeNew = max(vertSize, horizSize).coerceAtLeast(1.0)
        val boxScale = inputResolution.toDouble() / boxSizeNew

        val fCrop = kFull[0, 0] * boxScale
        val halfRes = inputResolution.toDouble() * 0.5
        val kCrop = Mat3(
            doubleArrayOf(
                fCrop, 0.0, halfRes,
                0.0, fCrop, halfRes,
                0.0, 0.0, 1.0
            )
        )

        // Crop pixel -> source pixel homography: K_full * R^T * K_crop^-1
        val hCropToSrc = kFull.mul(rMat.transpose()).mul(kCrop.inverse())
        return CropTransform(kFull, kCrop, rMat, hCropToSrc, boxScale, inputResolution)
    }

    /**
     * Exact replica of `ptu3d.reconstruct_absolute` + inverse crop rotation (`poses @ R`) + projection.
     *
     * @param coords2dPx flattened `[N * 2]` predicted 2D coordinates in `[0, inputResolution]` crop pixels
     * @param coords3dRelM flattened `[N * 3]` predicted root-relative 3D coordinates in meters
     * @param uncertaintiesM `[N]` calibrated 3D uncertainties in meters (already scaled by 3.0)
     */
    fun reconstructAbsolute(
        coords2dPx: FloatArray,
        coords3dRelM: FloatArray,
        uncertaintiesM: FloatArray,
        transform: CropTransform
    ): ReconstructedPose {
        val n = uncertaintiesM.size
        val procSide = transform.inputResolution
        val invKCrop = transform.kCrop.inverse()

        // 1. Normalized 2D coordinates in crop camera plane
        val norm2dX = DoubleArray(n)
        val norm2dY = DoubleArray(n)
        val valid = BooleanArray(n)
        val lo1 = STRIDE_TEST * BORDER_FACTOR_1
        val hi1 = procSide - STRIDE_TEST * BORDER_FACTOR_1

        var validCount = 0
        for (k in 0 until n) {
            val u = coords2dPx[2 * k].toDouble()
            val v = coords2dPx[2 * k + 1].toDouble()
            val p = invKCrop.mulVec(u, v, 1.0)
            norm2dX[k] = p[0]
            norm2dY[k] = p[1]
            val ok = u >= lo1 && u <= hi1 && v >= lo1 && v <= hi1 &&
                uncertaintiesM[k].toDouble() < MAX_VALID_SCALED_UNC_M
            valid[k] = ok
            if (ok) validCount++
        }
        if (validCount < 3) {
            for (k in 0 until n) valid[k] = true
            validCount = n
        }

        // 2. RMS normalization matching `ptu3d.rms_normalize_and_reshape`
        var sumSq2d = 0.0
        val relBpX = DoubleArray(n)
        val relBpY = DoubleArray(n)
        var sumSqBp = 0.0
        for (k in 0 until n) {
            val rx = coords3dRelM[3 * k].toDouble()
            val ry = coords3dRelM[3 * k + 1].toDouble()
            val rz = coords3dRelM[3 * k + 2].toDouble()
            relBpX[k] = norm2dX[k] * rz - rx
            relBpY[k] = norm2dY[k] * rz - ry
            if (valid[k]) {
                sumSq2d += norm2dX[k] * norm2dX[k] + norm2dY[k] * norm2dY[k]
                sumSqBp += relBpX[k] * relBpX[k] + relBpY[k] * relBpY[k]
            }
        }
        val denom = max(validCount * 2.0, 1e-8)
        val scale2d = sqrt(sumSq2d / denom + 1e-10)
        val scaleBp = sqrt(sumSqBp / denom + 1e-10)

        // 3. Weighted normal equations (A^T W A + 1e-4 * I) * ref_s = A^T W b
        //    where row 2k is [1, 0, -norm2dX/scale2d], row 2k+1 is [0, 1, -norm2dY/scale2d]
        var g00 = 1e-4; var g02 = 0.0
        var g11 = 1e-4; var g12 = 0.0
        var g22 = 1e-4
        var rhs0 = 0.0; var rhs1 = 0.0; var rhs2 = 0.0

        for (k in 0 until n) {
            val w = (if (valid[k]) 1.0 else 0.0) + 1e-8
            val a02 = -norm2dX[k] / scale2d
            val a12 = -norm2dY[k] / scale2d
            val b0 = relBpX[k] / scaleBp
            val b1 = relBpY[k] / scaleBp

            g00 += w
            g02 += w * a02
            g11 += w
            g12 += w * a12
            g22 += w * (a02 * a02 + a12 * a12)

            rhs0 += w * b0
            rhs1 += w * b1
            rhs2 += w * (a02 * b0 + a12 * b1)
        }

        val refS = solve3x3Symmetric(g00, 0.0, g02, g11, g12, g22, rhs0, rhs1, rhs2)
        val refX = refS[0] * scaleBp
        val refY = refS[1] * scaleBp
        val refZ = refS[2] * (scaleBp / scale2d)

        // 4. Mix 3D-based & 2D-backprojected estimates inside FOV (border_factor2 = 0.6),
        //    scale to mm, rotate back to original camera frame, and project to full-frame 2D pixels.
        val lo2 = STRIDE_TEST * BORDER_FACTOR_2
        val hi2 = procSide - STRIDE_TEST * BORDER_FACTOR_2
        val out3dMm = FloatArray(n * 3)
        val out2dPx = FloatArray(n * 2)
        val outUncMm = FloatArray(n) { uncertaintiesM[it] * 1000f }

        val kCrop = transform.kCrop
        val kFull = transform.kFull
        val rMat = transform.rMat

        for (k in 0 until n) {
            val a3x = coords3dRelM[3 * k].toDouble() + refX
            val a3y = coords3dRelM[3 * k + 1].toDouble() + refY
            val a3z = coords3dRelM[3 * k + 2].toDouble() + refZ

            val zBack = coords3dRelM[3 * k + 2].toDouble() + refZ
            val a2x = norm2dX[k] * zBack
            val a2y = norm2dY[k] * zBack
            val a2z = zBack

            val projZ = max(0.1, a3z)
            val pu = kCrop[0, 0] * (a3x / projZ) + kCrop[0, 2]
            val pv = kCrop[1, 1] * (a3y / projZ) + kCrop[1, 2]
            val inFov2 = pu >= lo2 && pu <= hi2 && pv >= lo2 && pv <= hi2 && a3z > 0.001

            val cxM: Double
            val cyM: Double
            val czM: Double
            if (inFov2) {
                cxM = MIX_3D_INSIDE_FOV * a3x + (1.0 - MIX_3D_INSIDE_FOV) * a2x
                cyM = MIX_3D_INSIDE_FOV * a3y + (1.0 - MIX_3D_INSIDE_FOV) * a2y
                czM = MIX_3D_INSIDE_FOV * a3z + (1.0 - MIX_3D_INSIDE_FOV) * a2z
            } else {
                cxM = a3x; cyM = a3y; czM = a3z
            }

            // poses_orig_camspace = poses_crop_mm @ R
            val camMm = rMat.mulRowVec(cxM * 1000.0, cyM * 1000.0, czM * 1000.0)
            out3dMm[3 * k] = camMm[0].toFloat()
            out3dMm[3 * k + 1] = camMm[1].toFloat()
            out3dMm[3 * k + 2] = camMm[2].toFloat()

            // Project to full upright frame pixels via K_full
            val czSafe = max(100.0, camMm[2])
            out2dPx[2 * k] = (kFull[0, 0] * (camMm[0] / czSafe) + kFull[0, 2]).toFloat()
            out2dPx[2 * k + 1] = (kFull[1, 1] * (camMm[1] / czSafe) + kFull[1, 2]).toFloat()
        }

        return ReconstructedPose(out3dMm, out2dPx, outUncMm)
    }

    /**
     * Exact Cholesky / analytical solver for 3x3 symmetric positive-definite linear system.
     */
    private fun solve3x3Symmetric(
        a00: Double, a01: Double, a02: Double,
        a11: Double, a12: Double, a22: Double,
        b0: Double, b1: Double, b2: Double
    ): DoubleArray {
        val m = Mat3(
            doubleArrayOf(
                a00, a01, a02,
                a01, a11, a12,
                a02, a12, a22
            )
        )
        return m.inverse().mulVec(b0, b1, b2)
    }

    private fun hypot2(dx: Double, dy: Double): Double = sqrt(dx * dx + dy * dy)

    // -------------------------------------------------------------------------
    // Full-Set Locked Envelope Lifter Tracker (prevents 20 kg plate box shrinkage!)
    // -------------------------------------------------------------------------

    data class DetectionBox(
        val x0: Float,
        val y0: Float,
        val x1: Float,
        val y1: Float,
        val score: Float
    ) {
        val width: Float get() = (x1 - x0).coerceAtLeast(0f)
        val height: Float get() = (y1 - y0).coerceAtLeast(0f)
        val cx: Float get() = (x0 + x1) * 0.5f
        val cy: Float get() = (y0 + y1) * 0.5f
        val area: Float get() = width * height
    }

    /**
     * Given per-frame person detections (in image pixel coordinates), tracks the primary lifter
     * (rejecting background bystanders and edge spotters) and returns a single locked full-set
     * envelope bounding box per valid frame.
     *
     * Locking the envelope across the active set fixes the side-view bench/deadlift pathology
     * where a 20 kg plate passing across the upper body shrinks the per-frame person box mid-rep.
     */
    fun buildLockedEnvelopeBoxes(
        frameDetections: List<List<DetectionBox>>,
        imageWidth: Int,
        imageHeight: Int
    ): List<DetectionBox?> {
        val n = frameDetections.size
        if (n == 0) return emptyList()

        val w = imageWidth.toFloat()
        val h = imageHeight.toFloat()
        val perFrameTracked = arrayOfNulls<DetectionBox>(n)

        var prev: DetectionBox? = null
        var missedStreak = 0

        for (i in 0 until n) {
            val dets = frameDetections[i].filter { it.width >= w * 0.08f && it.height >= h * 0.10f }
            if (dets.isEmpty()) {
                missedStreak++
                continue
            }
            val chosen = if (prev == null || missedStreak >= 15) {
                // Pick central, prominent lifter box (weight score * sqrt(area) * center proximity)
                dets.maxByOrNull { b ->
                    val dx = abs(b.cx - w * 0.5f) / w
                    val dy = abs(b.cy - h * 0.55f) / h
                    val centerBonus = (1.15f - 1.1f * dx - 0.5f * dy).coerceAtLeast(0.25f)
                    b.score * sqrt(b.area.toDouble()).toFloat() * centerBonus
                }
            } else {
                // Track continuity: highest IoU + proximity to previous lifter box
                dets.mapNotNull { b ->
                    val iou = boxIoU(prev!!, b)
                    val distNorm = hypot2(
                        ((b.cx - prev!!.cx) / w).toDouble(),
                        ((b.cy - prev!!.cy) / h).toDouble()
                    ).toFloat()
                    if (iou < 0.05f && distNorm > 0.25f) null
                    else b to (iou * 2.5f + (1f - distNorm) + 0.3f * b.score)
                }.maxByOrNull { it.second }?.first
            }

            if (chosen != null) {
                perFrameTracked[i] = chosen
                prev = chosen
                missedStreak = 0
            } else {
                missedStreak++
            }
        }

        val validBoxes = perFrameTracked.filterNotNull()
        if (validBoxes.size < 3) {
            return perFrameTracked.toList()
        }

        // Robust full-set envelope using 5th/95th percentiles of tracked lifter edges + 8% padding
        // so one bad outlier box cannot blow up the crop, while plate occlusion can never shrink it.
        val x0s = validBoxes.map { it.x0 }.sorted()
        val y0s = validBoxes.map { it.y0 }.sorted()
        val x1s = validBoxes.map { it.x1 }.sorted()
        val y1s = validBoxes.map { it.y1 }.sorted()

        val loIdx = (validBoxes.size * 0.05f).toInt().coerceIn(0, validBoxes.lastIndex)
        val hiIdx = (validBoxes.size * 0.95f).toInt().coerceIn(0, validBoxes.lastIndex)

        val envX0 = x0s[loIdx]
        val envY0 = y0s[loIdx]
        val envX1 = x1s[hiIdx]
        val envY1 = y1s[hiIdx]
        val padX = (envX1 - envX0) * 0.08f
        val padY = (envY1 - envY0) * 0.08f

        val envelope = DetectionBox(
            x0 = (envX0 - padX).coerceIn(0f, w - 16f),
            y0 = (envY0 - padY).coerceIn(0f, h - 16f),
            x1 = (envX1 + padX).coerceIn(16f, w),
            y1 = (envY1 + padY).coerceIn(16f, h),
            score = 1f
        )

        // Emit the locked envelope on frames where the lifter is present (or bridged within <= 6 frames
        // inside the active clip), leaving empty pre-walk-in / post-walk-out frames null.
        val firstPresent = perFrameTracked.indexOfFirst { it != null }
        val lastPresent = perFrameTracked.indexOfLast { it != null }
        return List(n) { i ->
            when {
                i < firstPresent || i > lastPresent -> null
                perFrameTracked[i] != null -> envelope
                else -> {
                    // Bridge short occlusions (up to 8 frames) inside active set
                    val hasNear = ((max(firstPresent, i - 8))..(min(lastPresent, i + 8)))
                        .any { perFrameTracked[it] != null }
                    if (hasNear) envelope else null
                }
            }
        }
    }

    data class SparseEnvelopePlan(
        val envelope: DetectionBox?,
        val activeTimestampsUs: LongArray
    ) {
        /** Returns the locked envelope when [tsUs] lies within [marginUs] of an active lifter sample. */
        fun boxForTimestamp(tsUs: Long, marginUs: Long = 500_000L): DetectionBox? {
            val env = envelope ?: return null
            if (activeTimestampsUs.isEmpty()) return null
            if (tsUs < activeTimestampsUs.first() - marginUs || tsUs > activeTimestampsUs.last() + marginUs) {
                return null
            }
            // Binary search nearest active timestamp
            var lo = 0
            var hi = activeTimestampsUs.lastIndex
            while (lo < hi) {
                val mid = (lo + hi) ushr 1
                if (activeTimestampsUs[mid] < tsUs) lo = mid + 1 else hi = mid
            }
            val dCur = abs(activeTimestampsUs[lo] - tsUs)
            val dPrev = if (lo > 0) abs(activeTimestampsUs[lo - 1] - tsUs) else Long.MAX_VALUE
            return if (min(dCur, dPrev) <= marginUs * 2L) env else null
        }
    }

    /**
     * Builds a locked full-set lifter envelope from sparse Pass 1A person detections (~3 fps)
     * so Pass 1A runs ~7x faster while giving every Pass 1B frame (~22 fps) the exact same
     * full-set locked crop box.
     */
    fun buildSparseEnvelopePlan(
        timestampsUs: LongArray,
        frameDetections: List<List<DetectionBox>>,
        imageWidth: Int,
        imageHeight: Int
    ): SparseEnvelopePlan {
        if (timestampsUs.isEmpty() || frameDetections.isEmpty()) {
            return SparseEnvelopePlan(null, LongArray(0))
        }
        val locked = buildLockedEnvelopeBoxes(frameDetections, imageWidth, imageHeight)
        val env = locked.firstOrNull { it != null }
        val activeTs = ArrayList<Long>(locked.size)
        for (i in locked.indices) {
            if (locked[i] != null && i < timestampsUs.size) {
                activeTs += timestampsUs[i]
            }
        }
        return SparseEnvelopePlan(env, activeTs.toLongArray())
    }

    fun boxIoU(a: DetectionBox, b: DetectionBox): Float {
        val ix0 = max(a.x0, b.x0)
        val iy0 = max(a.y0, b.y0)
        val ix1 = min(a.x1, b.x1)
        val iy1 = min(a.y1, b.y1)
        val inter = (ix1 - ix0).coerceAtLeast(0f) * (iy1 - iy0).coerceAtLeast(0f)
        val union = a.area + b.area - inter
        return if (union > 1e-3f) inter / union else 0f
    }
}
