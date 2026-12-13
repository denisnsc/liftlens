package com.liftlens.app.vision

import android.content.Context
import android.graphics.Bitmap
import android.media.MediaCodec
import android.media.MediaExtractor
import android.media.MediaFormat
import android.media.MediaMetadataRetriever
import android.net.Uri
import android.opengl.GLES20
import com.liftlens.app.domain.biomechanics.PowerliftingAnalyzer
import com.liftlens.app.domain.model.AcceleratorPreference
import com.liftlens.app.domain.model.BodySide
import com.liftlens.app.domain.model.LiftType
import com.liftlens.app.domain.model.Point2D
import com.liftlens.app.domain.model.PoseLandmarks
import com.liftlens.app.domain.model.PoseModelTier
import com.liftlens.app.domain.model.RawFrameData
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.ensureActive
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.coroutines.coroutineContext
import kotlin.math.abs
import kotlin.math.max
import kotlin.math.min

data class VideoMetadata(
    val rawWidth: Int,
    val rawHeight: Int,
    val rotationDegrees: Int,
    val uprightWidth: Int,
    val uprightHeight: Int,
    val durationUs: Long,
    val frameRate: Float
)

/**
 * Two-pass offline video vision extractor powered by downloaded FP16 ONNX models:
 * - Pass 1A (0% -> 18%): Hardware OpenGL decode + YOLOX-tiny person detector -> builds a
 *   full-set locked envelope lifter box so occluding 20 kg plates can never shrink the crop mid-rep.
 * - Pass 1B (18% -> 100%): Hardware OpenGL decode + NLF-L 21-point 3D pose model (with 4 SMPL
 *   IPF squat surface vertices) + RF-DETR near-plate barbell detector for rock-solid bar tracking.
 */
object PoseFrameExtractor {

    private const val MAX_ANALYSIS_DIM = 720
    private const val PASS1A_INTERVAL_US = 330_000L // ~3 fps sparse person detection for fast envelope lock
    private const val MIN_ANALYSIS_INTERVAL_US = 45_000L // full ~22 fps analysis rate in Pass 1B

    fun readMetadata(context: Context, uri: Uri): VideoMetadata {
        val retriever = MediaMetadataRetriever()
        try {
            retriever.setDataSource(context, uri)
            val rawW = retriever.extractMetadata(MediaMetadataRetriever.METADATA_KEY_VIDEO_WIDTH)?.toIntOrNull() ?: 720
            val rawH = retriever.extractMetadata(MediaMetadataRetriever.METADATA_KEY_VIDEO_HEIGHT)?.toIntOrNull() ?: 1280
            val rot = retriever.extractMetadata(MediaMetadataRetriever.METADATA_KEY_VIDEO_ROTATION)?.toIntOrNull() ?: 0
            val durMs = retriever.extractMetadata(MediaMetadataRetriever.METADATA_KEY_DURATION)?.toLongOrNull() ?: 0L
            val fps = retriever.extractMetadata(MediaMetadataRetriever.METADATA_KEY_CAPTURE_FRAMERATE)?.toFloatOrNull() ?: 30f

            val isRotated = (rot % 180) != 0
            val uprightW = if (isRotated) rawH else rawW
            val uprightH = if (isRotated) rawW else rawH

            return VideoMetadata(
                rawWidth = rawW,
                rawHeight = rawH,
                rotationDegrees = ((rot % 360) + 360) % 360,
                uprightWidth = uprightW.coerceAtLeast(16),
                uprightHeight = uprightH.coerceAtLeast(16),
                durationUs = durMs * 1000L,
                frameRate = fps.coerceIn(15f, 60f)
            )
        } finally {
            retriever.release()
        }
    }

    suspend fun extractPoses(
        context: Context,
        uri: Uri,
        metadata: VideoMetadata,
        selectedLift: LiftType,
        poseTier: PoseModelTier = PoseModelTier.FAST_3D,
        accelerator: AcceleratorPreference = AcceleratorPreference.AUTO,
        onAcceleratorActive: (ActiveAccelerator) -> Unit = {},
        onProgress: (Float) -> Unit
    ): List<RawFrameData> {
        val scale = min(1f, MAX_ANALYSIS_DIM.toFloat() / max(metadata.uprightWidth, metadata.uprightHeight).toFloat())
        val analysisW = ((metadata.uprightWidth * scale).toInt() / 4 * 4).coerceAtLeast(128)
        val analysisH = ((metadata.uprightHeight * scale).toInt() / 4 * 4).coerceAtLeast(128)

        val nlfExtractor = Nlf3dPoseExtractor.create(context, poseTier, accelerator)
        onAcceleratorActive(nlfExtractor.poseAccelerator)
        val plateDetector = BarbellPlateDetector.create(context, accelerator)

        try {
            // Pass 1A (~3 fps sparse sampling): fast YOLOX-tiny person detection to lock full-set envelope
            val pass1Ts = ArrayList<Long>()
            val pass1Detections = mutableListOf<List<NlfPinholeMath.DetectionBox>>()
            decodeSampledFrames(
                context = context,
                uri = uri,
                metadata = metadata,
                analysisW = analysisW,
                analysisH = analysisH,
                minIntervalUs = PASS1A_INTERVAL_US,
                onFrame = { tsUs, bitmap ->
                    pass1Ts += tsUs
                    pass1Detections += nlfExtractor.detectPersons(bitmap)
                    if (metadata.durationUs > 0L) {
                        val frac = (tsUs.toFloat() / metadata.durationUs.toFloat()).coerceIn(0f, 1f)
                        onProgress(frac * 0.12f)
                    }
                }
            )

            val envelopePlan = NlfPinholeMath.buildSparseEnvelopePlan(
                timestampsUs = pass1Ts.toLongArray(),
                frameDetections = pass1Detections,
                imageWidth = analysisW,
                imageHeight = analysisH
            )

            // Pass 1B (full ~22 fps): selected 3D pose model (NLF-S or NLF-L) + full-frame RF-DETR plate detector
            val results = ArrayList<RawFrameData>()
            var previousVisualBar: Point2D? = null
            plateDetector?.resetTracker()

            decodeSampledFrames(
                context = context,
                uri = uri,
                metadata = metadata,
                analysisW = analysisW,
                analysisH = analysisH,
                minIntervalUs = MIN_ANALYSIS_INTERVAL_US,
                onFrame = { tsUs, bitmap ->
                    val cropBox = envelopePlan.boxForTimestamp(tsUs)
                    val nlfOut = if (cropBox != null) {
                        nlfExtractor.estimatePose3D(bitmap, cropBox)
                    } else null

                    // Primary barbell tracker: dedicated RF-DETR near-plate detector (works in AUTO too!)
                    val plateDet = plateDetector?.detectPlate(bitmap)
                    var barPoint: Point2D? = plateDet?.center
                    val barConf = plateDet?.score ?: 0f

                    // Fallback local visual refinement if plate detector stayed silent & lift is known
                    if (barPoint == null && selectedLift != LiftType.AUTO && nlfOut != null) {
                        val roughSide = pickSide(nlfOut.pose2d)
                        val anchor = PowerliftingAnalyzer.deriveBarAnchor(nlfOut.pose2d, selectedLift, roughSide)
                        if (anchor != null) {
                            barPoint = BarRefiner.refineBarPoint(bitmap, anchor, previousVisualBar)
                            if (barPoint != null) previousVisualBar = barPoint
                        }
                    }

                    results += RawFrameData(
                        timestampUs = tsUs,
                        pose = nlfOut?.pose2d,
                        refinedBarPoint = barPoint,
                        pose3d = nlfOut?.pose3d,
                        barConfidence = barConf
                    )

                    if (metadata.durationUs > 0L) {
                        val frac = (tsUs.toFloat() / metadata.durationUs.toFloat()).coerceIn(0f, 1f)
                        onProgress(0.12f + frac * 0.88f)
                    }
                }
            )

            onProgress(1f)
            return results
        } catch (ce: CancellationException) {
            throw ce
        } finally {
            runCatching { nlfExtractor.close() }
            runCatching { plateDetector?.close() }
        }
    }

    /**
     * Hardware-decodes sampled upright frames into a reusable ARGB Bitmap via OpenGL Pbuffer.
     */
    private suspend fun decodeSampledFrames(
        context: Context,
        uri: Uri,
        metadata: VideoMetadata,
        analysisW: Int,
        analysisH: Int,
        minIntervalUs: Long,
        onFrame: (timestampUs: Long, bitmap: Bitmap) -> Unit
    ) {
        val extractor = MediaExtractor()
        var decoder: MediaCodec? = null
        var eglContext: GlEglContext? = null
        var decoderSurface: GlDecoderOutputSurface? = null
        var compositor: GlQuadCompositor? = null

        val pixelBuffer = ByteBuffer.allocateDirect(analysisW * analysisH * 4).order(ByteOrder.nativeOrder())
        val reusableBitmap = Bitmap.createBitmap(analysisW, analysisH, Bitmap.Config.ARGB_8888)
        val stMatrix = FloatArray(16)

        try {
            extractor.setDataSource(context, uri, null)
            val videoTrackIdx = findTrackIndex(extractor, "video/")
            require(videoTrackIdx >= 0) { "No video track found in file" }
            extractor.selectTrack(videoTrackIdx)
            val inputFormat = extractor.getTrackFormat(videoTrackIdx)
            val mime = inputFormat.getString(MediaFormat.KEY_MIME) ?: "video/avc"
            if (inputFormat.containsKey(MediaFormat.KEY_ROTATION)) {
                inputFormat.setInteger(MediaFormat.KEY_ROTATION, 0)
            }

            eglContext = GlEglContext.createPbufferSurface(analysisW, analysisH)
            eglContext.makeCurrent()
            decoderSurface = GlDecoderOutputSurface()
            compositor = GlQuadCompositor()

            decoder = MediaCodec.createDecoderByType(mime)
            decoder.configure(inputFormat, decoderSurface.surface, null, 0)
            decoder.start()

            val bufferInfo = MediaCodec.BufferInfo()
            var inputDone = false
            var outputDone = false
            var lastAnalyzedTs = -1L

            while (!outputDone) {
                coroutineContext.ensureActive()

                if (!inputDone) {
                    val inIdx = decoder.dequeueInputBuffer(10_000L)
                    if (inIdx >= 0) {
                        val inBuf = decoder.getInputBuffer(inIdx)!!
                        val sampleSize = extractor.readSampleData(inBuf, 0)
                        if (sampleSize < 0) {
                            decoder.queueInputBuffer(inIdx, 0, 0, 0L, MediaCodec.BUFFER_FLAG_END_OF_STREAM)
                            inputDone = true
                        } else {
                            val sampleTime = extractor.sampleTime
                            decoder.queueInputBuffer(inIdx, 0, sampleSize, sampleTime, 0)
                            extractor.advance()
                        }
                    }
                }

                val outIdx = decoder.dequeueOutputBuffer(bufferInfo, 10_000L)
                when {
                    outIdx == MediaCodec.INFO_TRY_AGAIN_LATER -> Unit
                    outIdx == MediaCodec.INFO_OUTPUT_FORMAT_CHANGED -> Unit
                    outIdx >= 0 -> {
                        val isEos = (bufferInfo.flags and MediaCodec.BUFFER_FLAG_END_OF_STREAM) != 0
                        val tsUs = bufferInfo.presentationTimeUs
                        val shouldAnalyze = bufferInfo.size > 0 &&
                            (lastAnalyzedTs < 0L || (tsUs - lastAnalyzedTs) >= minIntervalUs)

                        decoder.releaseOutputBuffer(outIdx, shouldAnalyze)

                        if (shouldAnalyze && decoderSurface.awaitNewImage(2500L)) {
                            decoderSurface.getTransformMatrix(stMatrix)
                            val stAlreadyRotated = abs(stMatrix[1]) > 0.5f || abs(stMatrix[4]) > 0.5f
                            val effectiveRot = if (stAlreadyRotated) 0 else metadata.rotationDegrees

                            compositor.drawVideoFrame(
                                oesTextureId = decoderSurface.textureId,
                                stMatrix = stMatrix,
                                rotationDegrees = effectiveRot,
                                flipYForReadback = true,
                                viewportWidth = analysisW,
                                viewportHeight = analysisH
                            )
                            GLES20.glFinish()

                            pixelBuffer.rewind()
                            GLES20.glReadPixels(
                                0, 0, analysisW, analysisH,
                                GLES20.GL_RGBA, GLES20.GL_UNSIGNED_BYTE, pixelBuffer
                            )
                            pixelBuffer.rewind()
                            reusableBitmap.copyPixelsFromBuffer(pixelBuffer)

                            onFrame(tsUs, reusableBitmap)
                            lastAnalyzedTs = tsUs
                        }

                        if (isEos) outputDone = true
                    }
                }
            }
        } finally {
            reusableBitmap.recycle()
            runCatching { decoder?.stop() }
            runCatching { decoder?.release() }
            runCatching { extractor.release() }
            runCatching { compositor?.release() }
            runCatching { decoderSurface?.release() }
            runCatching { eglContext?.release() }
        }
    }

    private fun pickSide(pose: PoseLandmarks?): BodySide {
        if (pose == null) return BodySide.RIGHT
        val l = (pose.leftShoulder?.confidence ?: 0f) + (pose.leftHip?.confidence ?: 0f)
        val r = (pose.rightShoulder?.confidence ?: 0f) + (pose.rightHip?.confidence ?: 0f)
        return if (l >= r) BodySide.LEFT else BodySide.RIGHT
    }

    internal fun findTrackIndex(extractor: MediaExtractor, mimePrefix: String): Int {
        for (i in 0 until extractor.trackCount) {
            val format = extractor.getTrackFormat(i)
            val mime = format.getString(MediaFormat.KEY_MIME) ?: continue
            if (mime.startsWith(mimePrefix)) return i
        }
        return -1
    }
}
