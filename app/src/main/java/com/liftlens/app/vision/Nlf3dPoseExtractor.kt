package com.liftlens.app.vision

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import android.content.Context
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Rect
import com.liftlens.app.domain.model.Point2D
import com.liftlens.app.domain.model.Point3D
import com.liftlens.app.domain.model.PoseLandmarks
import com.liftlens.app.domain.model.PoseLandmarks3D
import java.io.Closeable
import java.nio.FloatBuffer
import kotlin.math.exp
import kotlin.math.min
import kotlin.math.roundToInt

/**
 * On-device ONNX Runtime inference engine for:
 * 1) `yolox_tiny_person_fp16.onnx` (416x416 top-left letterbox person detector)
 * 2) `nlf_l_21pt_fp16.onnx` (384x384 perspective-warped 21-point 3D pose + SMPL IPF surface model)
 *
 * All model files are loaded from [ModelManager]'s local cache (never bundled in the APK).
 */
class Nlf3dPoseExtractor private constructor(
    private val env: OrtEnvironment,
    private val personSession: OrtSession,
    private val nlfSession: OrtSession
) : Closeable {

    private val personInputName: String = personSession.inputNames.first()
    private val nlfInputName: String = nlfSession.inputNames.first()

    // Reusable buffers to avoid GC churn across video frames
    private val yoloxBitmap = Bitmap.createBitmap(YOLOX_SIZE, YOLOX_SIZE, Bitmap.Config.ARGB_8888)
    private val yoloxCanvas = Canvas(yoloxBitmap)
    private val yoloxPixels = IntArray(YOLOX_SIZE * YOLOX_SIZE)
    private val yoloxInput = FloatArray(3 * YOLOX_SIZE * YOLOX_SIZE)

    private val nlfInput = FloatArray(3 * NLF_SIZE * NLF_SIZE)
    private var srcPixels = IntArray(0)

    data class PoseExtractionOutput(
        val pose2d: PoseLandmarks,
        val pose3d: PoseLandmarks3D
    )

    /**
     * Detects person bounding boxes in upright [bitmap] pixel coordinates using YOLOX-tiny.
     */
    fun detectPersons(bitmap: Bitmap, scoreThreshold: Float = 0.35f): List<NlfPinholeMath.DetectionBox> {
        val srcW = bitmap.width
        val srcH = bitmap.height
        val ratio = min(YOLOX_SIZE.toFloat() / srcW.toFloat(), YOLOX_SIZE.toFloat() / srcH.toFloat())
        val dstW = (srcW * ratio).toInt().coerceIn(1, YOLOX_SIZE)
        val dstH = (srcH * ratio).toInt().coerceIn(1, YOLOX_SIZE)

        // Exact rtmlib YOLOX preprocessing: top-left 114-padded BGR float32 in [0, 255]
        yoloxCanvas.drawColor(Color.rgb(114, 114, 114))
        yoloxCanvas.drawBitmap(bitmap, Rect(0, 0, srcW, srcH), Rect(0, 0, dstW, dstH), null)
        yoloxBitmap.getPixels(yoloxPixels, 0, YOLOX_SIZE, 0, 0, YOLOX_SIZE, YOLOX_SIZE)

        val planeSize = YOLOX_SIZE * YOLOX_SIZE
        for (i in 0 until planeSize) {
            val px = yoloxPixels[i]
            // YOLOX HumanArt expects BGR channel order in [0..255]
            yoloxInput[i] = (px and 0xFF).toFloat()
            yoloxInput[planeSize + i] = ((px ushr 8) and 0xFF).toFloat()
            yoloxInput[2 * planeSize + i] = ((px ushr 16) and 0xFF).toFloat()
        }

        val shape = longArrayOf(1L, 3L, YOLOX_SIZE.toLong(), YOLOX_SIZE.toLong())
        OnnxTensor.createTensor(env, FloatBuffer.wrap(yoloxInput), shape).use { inputTensor ->
            personSession.run(mapOf(personInputName to inputTensor)).use { outputs ->
                val detsTensor = outputs[0] as OnnxTensor
                val detShape = detsTensor.info.shape
                if (detShape.size < 3 || detShape[1] <= 0L) return emptyList()
                val numDets = detShape[1].toInt()
                val buf = detsTensor.floatBuffer
                val flat = FloatArray(numDets * 5)
                buf.get(flat)

                val invRatio = 1f / ratio
                val out = ArrayList<NlfPinholeMath.DetectionBox>(numDets)
                for (d in 0 until numDets) {
                    val base = d * 5
                    val score = flat[base + 4]
                    if (score < scoreThreshold) continue
                    val x0 = (flat[base] * invRatio).coerceIn(0f, srcW.toFloat())
                    val y0 = (flat[base + 1] * invRatio).coerceIn(0f, srcH.toFloat())
                    val x1 = (flat[base + 2] * invRatio).coerceIn(0f, srcW.toFloat())
                    val y1 = (flat[base + 3] * invRatio).coerceIn(0f, srcH.toFloat())
                    if (x1 > x0 + 8f && y1 > y0 + 8f) {
                        out += NlfPinholeMath.DetectionBox(x0, y0, x1, y1, score)
                    }
                }
                return out
            }
        }
    }

    /**
     * Runs NLF-L 21-point 3D pose estimation on [bitmap] using the perspective-warped crop for [box].
     */
    fun estimatePose3D(bitmap: Bitmap, box: NlfPinholeMath.DetectionBox): PoseExtractionOutput? {
        val w = bitmap.width
        val h = bitmap.height
        val transform = NlfPinholeMath.computeCropTransform(
            imageWidth = w,
            imageHeight = h,
            boxX = box.x0,
            boxY = box.y0,
            boxW = box.width,
            boxH = box.height
        )

        if (srcPixels.size != w * h) {
            srcPixels = IntArray(w * h)
        }
        bitmap.getPixels(srcPixels, 0, w, 0, 0, w, h)

        // Bilinear perspective warp matching NLF crop homography H_cropToSrc (384x384 RGB in [0, 1])
        warpPerspectiveRgbToNchw(
            src = srcPixels,
            srcW = w,
            srcH = h,
            hMat = transform.hCropToSrc,
            dstNchw = nlfInput,
            dstSize = NLF_SIZE
        )

        val shape = longArrayOf(1L, 3L, NLF_SIZE.toLong(), NLF_SIZE.toLong())
        val c2Flat = FloatArray(NUM_POINTS * 2)
        val c3Flat = FloatArray(NUM_POINTS * 3)
        val uncFlat = FloatArray(NUM_POINTS)

        OnnxTensor.createTensor(env, FloatBuffer.wrap(nlfInput), shape).use { inputTensor ->
            nlfSession.run(mapOf(nlfInputName to inputTensor)).use { outputs ->
                (outputs[0] as OnnxTensor).floatBuffer.get(c2Flat)
                (outputs[1] as OnnxTensor).floatBuffer.get(c3Flat)
                (outputs[2] as OnnxTensor).floatBuffer.get(uncFlat)
            }
        }

        val recon = NlfPinholeMath.reconstructAbsolute(c2Flat, c3Flat, uncFlat, transform)
        return buildPoseLandmarks(recon, w.toFloat(), h.toFloat())
    }

    private fun buildPoseLandmarks(
        recon: NlfPinholeMath.ReconstructedPose,
        fullW: Float,
        fullH: Float
    ): PoseExtractionOutput {
        fun pt2(idx: Int): Point2D {
            val nx = (recon.coords2dFullPx[2 * idx] / fullW).coerceIn(0f, 1f)
            val ny = (recon.coords2dFullPx[2 * idx + 1] / fullH).coerceIn(0f, 1f)
            val uncMm = recon.uncertaintiesMm[idx]
            // Calibrated smooth confidence mapping: 60mm -> ~0.95, 220mm -> ~0.50, 450mm -> ~0.08
            val conf = exp(-((uncMm.coerceAtLeast(0f) / 260f) * (uncMm.coerceAtLeast(0f) / 260f))).coerceIn(0.05f, 0.99f)
            return Point2D(nx, ny, conf)
        }

        fun pt3(idx: Int): Point3D = Point3D(
            xMm = recon.coords3dCamMm[3 * idx],
            yMm = recon.coords3dCamMm[3 * idx + 1],
            zMm = recon.coords3dCamMm[3 * idx + 2],
            uncMm = recon.uncertaintiesMm[idx]
        )

        // Exact 21-point ordering frozen in tools/export_nlf_onnx.py (LL_21_NAMES)
        val pose2d = PoseLandmarks(
            nose = pt2(0),
            leftShoulder = pt2(1),
            rightShoulder = pt2(2),
            leftElbow = pt2(3),
            rightElbow = pt2(4),
            leftWrist = pt2(5),
            rightWrist = pt2(6),
            leftHip = pt2(7),
            rightHip = pt2(8),
            leftKnee = pt2(9),
            rightKnee = pt2(10),
            leftAnkle = pt2(11),
            rightAnkle = pt2(12),
            leftHeel = pt2(13),
            rightHeel = pt2(14),
            leftFootIndex = pt2(15),
            rightFootIndex = pt2(16),
            leftThighCrease = pt2(17),
            rightThighCrease = pt2(18),
            leftPatellaTop = pt2(19),
            rightPatellaTop = pt2(20)
        )

        val pose3d = PoseLandmarks3D(
            nose = pt3(0),
            leftShoulder = pt3(1),
            rightShoulder = pt3(2),
            leftElbow = pt3(3),
            rightElbow = pt3(4),
            leftWrist = pt3(5),
            rightWrist = pt3(6),
            leftHip = pt3(7),
            rightHip = pt3(8),
            leftKnee = pt3(9),
            rightKnee = pt3(10),
            leftAnkle = pt3(11),
            rightAnkle = pt3(12),
            leftHeel = pt3(13),
            rightHeel = pt3(14),
            leftFootIndex = pt3(15),
            rightFootIndex = pt3(16),
            leftThighCrease = pt3(17),
            rightThighCrease = pt3(18),
            leftPatellaTop = pt3(19),
            rightPatellaTop = pt3(20)
        )

        return PoseExtractionOutput(pose2d, pose3d)
    }

    override fun close() {
        yoloxBitmap.recycle()
        runCatching { personSession.close() }
        runCatching { nlfSession.close() }
    }

    companion object {
        private const val YOLOX_SIZE = 416
        private const val NLF_SIZE = NlfPinholeMath.INPUT_RESOLUTION
        private const val NUM_POINTS = 21

        fun create(context: Context): Nlf3dPoseExtractor {
            val personFile = ModelManager.resolveModelFile(context, ModelManager.PERSON_DETECTOR)
                ?: error("Person detector model not downloaded yet")
            val nlfFile = ModelManager.resolveModelFile(context, ModelManager.NLF_L_POSE)
                ?: error("NLF-L 3D pose model not downloaded yet")

            val env = OrtEnvironment.getEnvironment()
            val threads = Runtime.getRuntime().availableProcessors().coerceIn(2, 6)

            fun buildOptions(): OrtSession.SessionOptions = OrtSession.SessionOptions().apply {
                setIntraOpNumThreads(threads)
                setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
                runCatching { addXnnpack(emptyMap()) }
            }

            val personSession = buildOptions().use { opts ->
                env.createSession(personFile.absolutePath, opts)
            }
            val nlfSession = try {
                buildOptions().use { opts ->
                    env.createSession(nlfFile.absolutePath, opts)
                }
            } catch (e: Exception) {
                personSession.close()
                throw e
            }

            return Nlf3dPoseExtractor(env, personSession, nlfSession)
        }

        /**
         * Fast bilinear perspective warp from ARGB source pixels to `[1, 3, dstSize, dstSize]` RGB [0, 1].
         */
        internal fun warpPerspectiveRgbToNchw(
            src: IntArray,
            srcW: Int,
            srcH: Int,
            hMat: NlfPinholeMath.Mat3,
            dstNchw: FloatArray,
            dstSize: Int
        ) {
            val h00 = hMat[0, 0]; val h01 = hMat[0, 1]; val h02 = hMat[0, 2]
            val h10 = hMat[1, 0]; val h11 = hMat[1, 1]; val h12 = hMat[1, 2]
            val h20 = hMat[2, 0]; val h21 = hMat[2, 1]; val h22 = hMat[2, 2]

            val plane = dstSize * dstSize
            val maxX = srcW - 1
            val maxY = srcH - 1
            val inv255 = 1f / 255f

            var idx = 0
            for (v in 0 until dstSize) {
                val vd = v.toDouble()
                val bx = h01 * vd + h02
                val by = h11 * vd + h12
                val bw = h21 * vd + h22
                for (u in 0 until dstSize) {
                    val ud = u.toDouble()
                    val sw = h20 * ud + bw
                    val sx = (h00 * ud + bx) / sw
                    val sy = (h10 * ud + by) / sw

                    if (sx < 0.0 || sy < 0.0 || sx > maxX.toDouble() || sy > maxY.toDouble()) {
                        dstNchw[idx] = 0f
                        dstNchw[plane + idx] = 0f
                        dstNchw[2 * plane + idx] = 0f
                    } else {
                        val x0 = sx.toInt()
                        val y0 = sy.toInt()
                        val x1 = if (x0 < maxX) x0 + 1 else maxX
                        val y1 = if (y0 < maxY) y0 + 1 else maxY
                        val fx = (sx - x0).toFloat()
                        val fy = (sy - y0).toFloat()
                        val w00 = (1f - fx) * (1f - fy)
                        val w10 = fx * (1f - fy)
                        val w01 = (1f - fx) * fy
                        val w11 = fx * fy

                        val row0 = y0 * srcW
                        val row1 = y1 * srcW
                        val p00 = src[row0 + x0]
                        val p10 = src[row0 + x1]
                        val p01 = src[row1 + x0]
                        val p11 = src[row1 + x1]

                        val r = ((p00 ushr 16) and 0xFF) * w00 +
                            ((p10 ushr 16) and 0xFF) * w10 +
                            ((p01 ushr 16) and 0xFF) * w01 +
                            ((p11 ushr 16) and 0xFF) * w11
                        val g = ((p00 ushr 8) and 0xFF) * w00 +
                            ((p10 ushr 8) and 0xFF) * w10 +
                            ((p01 ushr 8) and 0xFF) * w01 +
                            ((p11 ushr 8) and 0xFF) * w11
                        val b = (p00 and 0xFF) * w00 +
                            (p10 and 0xFF) * w10 +
                            (p01 and 0xFF) * w01 +
                            (p11 and 0xFF) * w11

                        dstNchw[idx] = r * inv255
                        dstNchw[plane + idx] = g * inv255
                        dstNchw[2 * plane + idx] = b * inv255
                    }
                    idx++
                }
            }
        }
    }
}
