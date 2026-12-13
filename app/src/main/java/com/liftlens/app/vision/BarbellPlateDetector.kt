package com.liftlens.app.vision

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import android.content.Context
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Rect
import com.liftlens.app.domain.model.AcceleratorPreference
import com.liftlens.app.domain.model.Point2D
import java.io.Closeable
import java.nio.FloatBuffer
import kotlin.math.exp
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.roundToInt

/**
 * Dedicated RF-DETR near-plate barbell detector (`plate_320_fp16.onnx`, Apache 2.0).
 *
 * Tracks the foreground 20 kg plate / barbell sleeve center cleanly on side-view Bench Press,
 * Deadlift, and Squat clips even when the plate completely occludes the lifter's wrists,
 * while automatically staying silent (< 0.05 confidence) on front/foot-end views where
 * NLF-L's unoccluded 3D wrists track the bar directly.
 */
class BarbellPlateDetector private constructor(
    private val env: OrtEnvironment,
    private val session: OrtSession
) : Closeable {

    private val inputName: String = session.inputNames.first()
    private val letterboxBitmap = Bitmap.createBitmap(INPUT_SIZE, INPUT_SIZE, Bitmap.Config.ARGB_8888)
    private val letterboxCanvas = Canvas(letterboxBitmap)
    private val pixels = IntArray(INPUT_SIZE * INPUT_SIZE)
    private val inputNchw = FloatArray(3 * INPUT_SIZE * INPUT_SIZE)
    private val detsFlat = FloatArray(NUM_QUERIES * 4)
    private val logitsFlat = FloatArray(NUM_QUERIES * NUM_CLASSES)

    private var prevCenter: Point2D? = null
    private var missedFrames = 0

    data class PlateDetection(
        val center: Point2D,
        val boxWidthNorm: Float,
        val boxHeightNorm: Float,
        val score: Float
    )

    fun resetTracker() {
        prevCenter = null
        missedFrames = 0
    }

    /**
     * Detects the foreground barbell plate center in upright normalized [0, 1] coordinates.
     * Returns null when no plate exceeds [minScore] (e.g. front/foot-end views or walk-in frames).
     */
    fun detectPlate(bitmap: Bitmap, minScore: Float = DEFAULT_MIN_SCORE): PlateDetection? {
        val srcW = bitmap.width
        val srcH = bitmap.height
        val scale = INPUT_SIZE.toFloat() / max(srcW, srcH).toFloat()
        val dstW = (srcW * scale).roundToInt().coerceIn(1, INPUT_SIZE)
        val dstH = (srcH * scale).roundToInt().coerceIn(1, INPUT_SIZE)
        val padX = (INPUT_SIZE - dstW) / 2
        val padY = (INPUT_SIZE - dstH) / 2

        // Centered 114-padded letterbox + RGB ImageNet normalization
        letterboxCanvas.drawColor(Color.rgb(114, 114, 114))
        letterboxCanvas.drawBitmap(
            bitmap,
            Rect(0, 0, srcW, srcH),
            Rect(padX, padY, padX + dstW, padY + dstH),
            null
        )
        letterboxBitmap.getPixels(pixels, 0, INPUT_SIZE, 0, 0, INPUT_SIZE, INPUT_SIZE)

        val plane = INPUT_SIZE * INPUT_SIZE
        val inv255 = 1f / 255f
        for (i in 0 until plane) {
            val px = pixels[i]
            val r = ((px ushr 16) and 0xFF) * inv255
            val g = ((px ushr 8) and 0xFF) * inv255
            val b = (px and 0xFF) * inv255
            inputNchw[i] = (r - MEAN_R) / STD_R
            inputNchw[plane + i] = (g - MEAN_G) / STD_G
            inputNchw[2 * plane + i] = (b - MEAN_B) / STD_B
        }

        val shape = longArrayOf(1L, 3L, INPUT_SIZE.toLong(), INPUT_SIZE.toLong())
        OnnxTensor.createTensor(env, FloatBuffer.wrap(inputNchw), shape).use { inputTensor ->
            session.run(mapOf(inputName to inputTensor)).use { outputs ->
                (outputs[0] as OnnxTensor).floatBuffer.get(detsFlat)
                (outputs[1] as OnnxTensor).floatBuffer.get(logitsFlat)
            }
        }

        // Collect all candidates above minScore on class 0 (near barbell plate)
        var best: PlateDetection? = null
        var bestRank = Float.NEGATIVE_INFINITY
        val prev = prevCenter

        for (q in 0 until NUM_QUERIES) {
            val logit0 = logitsFlat[q * NUM_CLASSES]
            val score = sigmoid(logit0)
            if (score < minScore) continue

            val cxLb = detsFlat[q * 4] * INPUT_SIZE
            val cyLb = detsFlat[q * 4 + 1] * INPUT_SIZE
            val bwLb = detsFlat[q * 4 + 2] * INPUT_SIZE
            val bhLb = detsFlat[q * 4 + 3] * INPUT_SIZE

            val cxNorm = ((cxLb - padX) / scale / srcW).coerceIn(0f, 1f)
            val cyNorm = ((cyLb - padY) / scale / srcH).coerceIn(0f, 1f)
            val bwNorm = (bwLb / scale / srcW).coerceIn(0.01f, 1f)
            val bhNorm = (bhLb / scale / srcH).coerceIn(0.01f, 1f)

            // Reject sudden teleports to stationary background rack plates when already tracking
            if (prev != null && missedFrames < 8) {
                val dist = hypot((cxNorm - prev.x).toDouble(), (cyNorm - prev.y).toDouble()).toFloat()
                if (dist > 0.22f && score < 0.88f) continue
                val rank = score - dist * 0.65f
                if (rank > bestRank) {
                    bestRank = rank
                    best = PlateDetection(Point2D(cxNorm, cyNorm, score), bwNorm, bhNorm, score)
                }
            } else {
                // Initial acquisition: prefer largest, highest-confidence foreground plate
                val rank = score + (bwNorm * bhNorm).coerceAtMost(0.25f) * 0.4f
                if (rank > bestRank) {
                    bestRank = rank
                    best = PlateDetection(Point2D(cxNorm, cyNorm, score), bwNorm, bhNorm, score)
                }
            }
        }

        if (best != null) {
            prevCenter = best.center
            missedFrames = 0
        } else {
            missedFrames++
            if (missedFrames >= 12) prevCenter = null
        }

        return best
    }

    override fun close() {
        letterboxBitmap.recycle()
        runCatching { session.close() }
    }

    companion object {
        private const val INPUT_SIZE = 320
        private const val NUM_QUERIES = 300
        private const val NUM_CLASSES = 2
        const val DEFAULT_MIN_SCORE = 0.45f

        private const val MEAN_R = 0.485f
        private const val MEAN_G = 0.456f
        private const val MEAN_B = 0.406f
        private const val STD_R = 0.229f
        private const val STD_G = 0.224f
        private const val STD_B = 0.225f

        private fun sigmoid(x: Float): Float = (1.0 / (1.0 + exp(-x.toDouble()))).toFloat()

        fun create(
            context: Context,
            accelerator: AcceleratorPreference = AcceleratorPreference.AUTO
        ): BarbellPlateDetector? {
            val file = ModelManager.resolveModelFile(context, ModelManager.BARBELL_PLATE) ?: return null
            val env = OrtEnvironment.getEnvironment()
            val managed = OrtSessionFactory.createSession(
                context = context,
                env = env,
                modelFile = file,
                preference = accelerator,
                allowQnn = true,
                cacheKey = ModelManager.BARBELL_PLATE.id
            )
            return BarbellPlateDetector(env, managed.session)
        }
    }
}
