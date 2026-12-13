package com.liftlens.app.vision

import android.content.Context
import android.graphics.Bitmap
import android.graphics.Canvas
import android.media.MediaCodec
import android.media.MediaCodecInfo
import android.media.MediaExtractor
import android.media.MediaFormat
import android.media.MediaMuxer
import android.net.Uri
import com.liftlens.app.domain.model.AnalysisConfig
import com.liftlens.app.domain.model.SetAnalysisResult
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.ensureActive
import java.io.File
import java.nio.ByteBuffer
import kotlin.coroutines.coroutineContext
import kotlin.math.abs
import kotlin.math.max
import kotlin.math.min

/**
 * Pass 2: Hardware-accelerated video transcoder that decodes the source video,
 * composites our powerlifting telemetry Canvas overlay in OpenGL ES,
 * encodes a Telegram-ready H.264 MP4 with exact timestamps, and preserves original audio.
 */
object GlVideoTranscoder {

    private const val MAX_OUTPUT_LONG_EDGE = 960
    private const val VIDEO_BITRATE = 4_200_000

    suspend fun renderAnnotatedVideo(
        context: Context,
        inputUri: Uri,
        metadata: VideoMetadata,
        result: SetAnalysisResult,
        config: AnalysisConfig,
        outputFile: File,
        onProgress: (Float) -> Unit
    ): File {
        outputFile.parentFile?.mkdirs()
        if (outputFile.exists()) outputFile.delete()

        val scale = min(1f, MAX_OUTPUT_LONG_EDGE.toFloat() / max(metadata.uprightWidth, metadata.uprightHeight).toFloat())
        // Round to multiples of 16 for universal hardware H.264 encoder compatibility
        val outW = (((metadata.uprightWidth * scale).toInt() + 8) / 16 * 16).coerceAtLeast(256)
        val outH = (((metadata.uprightHeight * scale).toInt() + 8) / 16 * 16).coerceAtLeast(256)

        val videoExtractor = MediaExtractor()
        val audioExtractor = MediaExtractor()
        var decoder: MediaCodec? = null
        var encoder: MediaCodec? = null
        var muxer: MediaMuxer? = null
        var eglContext: GlEglContext? = null
        var decoderSurface: GlDecoderOutputSurface? = null
        var compositor: GlQuadCompositor? = null

        val overlayBitmap = Bitmap.createBitmap(outW, outH, Bitmap.Config.ARGB_8888)
        val overlayCanvas = Canvas(overlayBitmap)
        val overlayRenderer = OverlayRenderer(outW, outH, result, config)
        val stMatrix = FloatArray(16)

        try {
            videoExtractor.setDataSource(context, inputUri, null)
            val videoTrackIdx = PoseFrameExtractor.findTrackIndex(videoExtractor, "video/")
            require(videoTrackIdx >= 0) { "Видеодорожка не найдена" }
            videoExtractor.selectTrack(videoTrackIdx)
            val inputVideoFormat = videoExtractor.getTrackFormat(videoTrackIdx)
            val inputMime = inputVideoFormat.getString(MediaFormat.KEY_MIME) ?: "video/avc"
            if (inputVideoFormat.containsKey(MediaFormat.KEY_ROTATION)) {
                inputVideoFormat.setInteger(MediaFormat.KEY_ROTATION, 0)
            }

            // Check optional audio track to pass through untouched
            audioExtractor.setDataSource(context, inputUri, null)
            val audioTrackIdx = PoseFrameExtractor.findTrackIndex(audioExtractor, "audio/")
            val inputAudioFormat = if (audioTrackIdx >= 0) {
                audioExtractor.selectTrack(audioTrackIdx)
                audioExtractor.getTrackFormat(audioTrackIdx)
            } else null

            // Configure H.264 hardware encoder
            val encFormat = MediaFormat.createVideoFormat(MediaFormat.MIMETYPE_VIDEO_AVC, outW, outH).apply {
                setInteger(MediaFormat.KEY_COLOR_FORMAT, MediaCodecInfo.CodecCapabilities.COLOR_FormatSurface)
                setInteger(MediaFormat.KEY_BIT_RATE, VIDEO_BITRATE)
                setInteger(MediaFormat.KEY_FRAME_RATE, metadata.frameRate.toInt().coerceIn(24, 60))
                setInteger(MediaFormat.KEY_I_FRAME_INTERVAL, 1)
            }
            encoder = MediaCodec.createEncoderByType(MediaFormat.MIMETYPE_VIDEO_AVC)
            encoder.configure(encFormat, null, null, MediaCodec.CONFIGURE_FLAG_ENCODE)
            val encoderInputSurface = encoder.createInputSurface()
            encoder.start()

            eglContext = GlEglContext.createWindowSurface(encoderInputSurface)
            eglContext.makeCurrent()
            decoderSurface = GlDecoderOutputSurface()
            compositor = GlQuadCompositor()

            decoder = MediaCodec.createDecoderByType(inputMime)
            decoder.configure(inputVideoFormat, decoderSurface.surface, null, 0)
            decoder.start()

            muxer = MediaMuxer(outputFile.absolutePath, MediaMuxer.OutputFormat.MUXER_OUTPUT_MPEG_4)
            muxer.setOrientationHint(0) // Already physically upright

            var muxerVideoTrack = -1
            var muxerAudioTrack = -1
            var muxerStarted = false

            val decInfo = MediaCodec.BufferInfo()
            val encInfo = MediaCodec.BufferInfo()
            var decInputDone = false
            var decOutputDone = false
            var encOutputDone = false

            fun drainEncoder(endOfStream: Boolean) {
                if (endOfStream) {
                    encoder.signalEndOfInputStream()
                }
                while (true) {
                    val outIdx = encoder.dequeueOutputBuffer(encInfo, if (endOfStream) 10_000L else 0L)
                    when {
                        outIdx == MediaCodec.INFO_TRY_AGAIN_LATER -> {
                            if (!endOfStream) break
                        }
                        outIdx == MediaCodec.INFO_OUTPUT_FORMAT_CHANGED -> {
                            check(!muxerStarted) { "Encoder format changed twice" }
                            muxerVideoTrack = muxer.addTrack(encoder.outputFormat)
                            if (inputAudioFormat != null) {
                                muxerAudioTrack = runCatching { muxer.addTrack(inputAudioFormat) }.getOrDefault(-1)
                            }
                            muxer.start()
                            muxerStarted = true
                        }
                        outIdx >= 0 -> {
                            val encodedData = encoder.getOutputBuffer(outIdx)!!
                            if ((encInfo.flags and MediaCodec.BUFFER_FLAG_CODEC_CONFIG) != 0) {
                                encInfo.size = 0
                            }
                            if (encInfo.size > 0 && muxerStarted) {
                                encodedData.position(encInfo.offset)
                                encodedData.limit(encInfo.offset + encInfo.size)
                                muxer.writeSampleData(muxerVideoTrack, encodedData, encInfo)
                            }
                            encoder.releaseOutputBuffer(outIdx, false)
                            if ((encInfo.flags and MediaCodec.BUFFER_FLAG_END_OF_STREAM) != 0) {
                                encOutputDone = true
                                break
                            }
                        }
                    }
                }
            }

            while (!encOutputDone) {
                coroutineContext.ensureActive()

                if (!decInputDone) {
                    val inIdx = decoder.dequeueInputBuffer(10_000L)
                    if (inIdx >= 0) {
                        val inBuf = decoder.getInputBuffer(inIdx)!!
                        val sampleSize = videoExtractor.readSampleData(inBuf, 0)
                        if (sampleSize < 0) {
                            decoder.queueInputBuffer(inIdx, 0, 0, 0L, MediaCodec.BUFFER_FLAG_END_OF_STREAM)
                            decInputDone = true
                        } else {
                            decoder.queueInputBuffer(inIdx, 0, sampleSize, videoExtractor.sampleTime, 0)
                            videoExtractor.advance()
                        }
                    }
                }

                if (!decOutputDone) {
                    val outIdx = decoder.dequeueOutputBuffer(decInfo, 10_000L)
                    when {
                        outIdx == MediaCodec.INFO_TRY_AGAIN_LATER -> Unit
                        outIdx == MediaCodec.INFO_OUTPUT_FORMAT_CHANGED -> Unit
                        outIdx >= 0 -> {
                            val isEos = (decInfo.flags and MediaCodec.BUFFER_FLAG_END_OF_STREAM) != 0
                            val doRender = decInfo.size > 0
                            decoder.releaseOutputBuffer(outIdx, doRender)

                            if (doRender && decoderSurface.awaitNewImage(2500L)) {
                                decoderSurface.getTransformMatrix(stMatrix)
                                val stAlreadyRotated = abs(stMatrix[1]) > 0.5f || abs(stMatrix[4]) > 0.5f
                                val effectiveRot = if (stAlreadyRotated) 0 else metadata.rotationDegrees

                                // 1. Draw hardware-decoded video frame upright
                                compositor.drawVideoFrame(
                                    oesTextureId = decoderSurface.textureId,
                                    stMatrix = stMatrix,
                                    rotationDegrees = effectiveRot,
                                    flipYForReadback = false,
                                    viewportWidth = outW,
                                    viewportHeight = outH
                                )

                                // 2. Draw telemetry overlay onto reusable Bitmap and composite in GL
                                overlayRenderer.renderFrame(overlayCanvas, decInfo.presentationTimeUs)
                                compositor.drawOverlayBitmap(overlayBitmap)

                                // 3. Stamp exact frame timestamp & submit to H.264 encoder
                                eglContext.setPresentationTimeNs(decInfo.presentationTimeUs * 1000L)
                                eglContext.swapBuffers()

                                drainEncoder(endOfStream = false)

                                if (metadata.durationUs > 0L) {
                                    onProgress((decInfo.presentationTimeUs.toFloat() / metadata.durationUs.toFloat()).coerceIn(0f, 0.95f))
                                }
                            }

                            if (isEos) {
                                decOutputDone = true
                                drainEncoder(endOfStream = true)
                            }
                        }
                    }
                } else {
                    drainEncoder(endOfStream = false)
                }
            }

            // Copy original audio track verbatim if present
            if (muxerStarted && muxerAudioTrack >= 0) {
                copyAudioTrack(audioExtractor, muxer, muxerAudioTrack)
            }

            onProgress(1f)
            return outputFile
        } catch (ce: CancellationException) {
            outputFile.delete()
            throw ce
        } finally {
            overlayBitmap.recycle()
            runCatching { decoder?.stop() }
            runCatching { decoder?.release() }
            runCatching { encoder?.stop() }
            runCatching { encoder?.release() }
            runCatching { muxer?.stop() }
            runCatching { muxer?.release() }
            runCatching { videoExtractor.release() }
            runCatching { audioExtractor.release() }
            runCatching { compositor?.release() }
            runCatching { decoderSurface?.release() }
            runCatching { eglContext?.release() }
        }
    }

    private fun copyAudioTrack(
        audioExtractor: MediaExtractor,
        muxer: MediaMuxer,
        muxerAudioTrack: Int
    ) {
        val buf = ByteBuffer.allocateDirect(256 * 1024)
        val info = MediaCodec.BufferInfo()
        audioExtractor.seekTo(0L, MediaExtractor.SEEK_TO_CLOSEST_SYNC)
        while (true) {
            buf.clear()
            val sampleSize = audioExtractor.readSampleData(buf, 0)
            if (sampleSize < 0) break
            info.offset = 0
            info.size = sampleSize
            info.presentationTimeUs = audioExtractor.sampleTime
            info.flags = if ((audioExtractor.sampleFlags and MediaExtractor.SAMPLE_FLAG_SYNC) != 0) {
                MediaCodec.BUFFER_FLAG_KEY_FRAME
            } else 0
            muxer.writeSampleData(muxerAudioTrack, buf, info)
            audioExtractor.advance()
        }
    }
}
