package com.liftlens.app.vision

import android.content.Context
import android.graphics.Bitmap
import android.media.MediaCodec
import android.media.MediaExtractor
import android.media.MediaFormat
import android.media.MediaMetadataRetriever
import android.net.Uri
import android.opengl.GLES20
import com.google.mlkit.vision.common.InputImage
import com.google.mlkit.vision.pose.Pose
import com.google.mlkit.vision.pose.PoseDetection
import com.google.mlkit.vision.pose.PoseLandmark
import com.google.mlkit.vision.pose.accurate.AccuratePoseDetectorOptions
import com.liftlens.app.domain.biomechanics.PowerliftingAnalyzer
import com.liftlens.app.domain.model.BodySide
import com.liftlens.app.domain.model.LiftType
import com.liftlens.app.domain.model.Point2D
import com.liftlens.app.domain.model.PoseLandmarks
import com.liftlens.app.domain.model.RawFrameData
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.tasks.await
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
 * Pass 1: Hardware-decodes video frames into compact upright Bitmaps via OpenGL Pbuffer
 * and runs bundled offline ML Kit Accurate Pose Detection + local barbell center refinement.
 */
object PoseFrameExtractor {

    private const val MAX_ANALYSIS_DIM = 720
    private const val MIN_ANALYSIS_INTERVAL_US = 45_000L // ~22 fps max analysis rate (fast & smooth)
    private const val MIN_LANDMARK_CONFIDENCE = 0.15f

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
        onProgress: (Float) -> Unit
    ): List<RawFrameData> {
        val scale = min(1f, MAX_ANALYSIS_DIM.toFloat() / max(metadata.uprightWidth, metadata.uprightHeight).toFloat())
        val analysisW = ((metadata.uprightWidth * scale).toInt() / 4 * 4).coerceAtLeast(128)
        val analysisH = ((metadata.uprightHeight * scale).toInt() / 4 * 4).coerceAtLeast(128)

        val poseOptions = AccuratePoseDetectorOptions.Builder()
            .setDetectorMode(AccuratePoseDetectorOptions.STREAM_MODE)
            .build()
        val poseDetector = PoseDetection.getClient(poseOptions)
        val roiFallbackDetector = PoseDetection.getClient(
            AccuratePoseDetectorOptions.Builder()
                .setDetectorMode(AccuratePoseDetectorOptions.SINGLE_IMAGE_MODE)
                .build()
        )

        val extractor = MediaExtractor()
        var decoder: MediaCodec? = null
        var eglContext: GlEglContext? = null
        var decoderSurface: GlDecoderOutputSurface? = null
        var compositor: GlQuadCompositor? = null

        val pixelBuffer = ByteBuffer.allocateDirect(analysisW * analysisH * 4).order(ByteOrder.nativeOrder())
        val reusableBitmap = Bitmap.createBitmap(analysisW, analysisH, Bitmap.Config.ARGB_8888)
        val stMatrix = FloatArray(16)
        val results = mutableListOf<RawFrameData>()

        try {
            extractor.setDataSource(context, uri, null)
            val videoTrackIdx = findTrackIndex(extractor, "video/")
            require(videoTrackIdx >= 0) { "No video track found in file" }
            extractor.selectTrack(videoTrackIdx)
            val inputFormat = extractor.getTrackFormat(videoTrackIdx)
            val mime = inputFormat.getString(MediaFormat.KEY_MIME) ?: "video/avc"
            // Force raw unrotated decoder output so we control rotation deterministically in GL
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
            var previousBar: Point2D? = null
            var lockedSubjectX: Float? = null
            var lockedMinX = 0.25f
            var lockedMinY = 0.20f
            var lockedMaxX = 0.75f
            var lockedMaxY = 0.90f
            var lockedFrameCount = 0
            var spotterX: Float? = null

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
                            (lastAnalyzedTs < 0L || (tsUs - lastAnalyzedTs) >= MIN_ANALYSIS_INTERVAL_US)

                        decoder.releaseOutputBuffer(outIdx, shouldAnalyze)

                        if (shouldAnalyze) {
                            if (decoderSurface.awaitNewImage(2500L)) {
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

                                // Pass an immutable snapshot to ML Kit so STREAM_MODE never reads mutated memory
                                val frameBitmap = reusableBitmap.copy(Bitmap.Config.ARGB_8888, false)
                                var landmarks = try {
                                    val mlPose = poseDetector.process(InputImage.fromBitmap(frameBitmap, 0)).await()
                                    convertPose(mlPose, analysisW.toFloat(), analysisH.toFloat())
                                } finally {
                                    frameBitmap.recycle()
                                }

                                // Spotter-guard + Bench upper-body arm refinement:
                                // 1) If single-pose jumped > 0.18 horizontally away from the locked lifter (spotter), OR
                                // 2) In Bench Press, if arm landmarks are incomplete/collapsed (legs/shorts distracted BlazePose),
                                // crop tightly to the lifter (upper body for Bench) and re-run SINGLE_IMAGE_MODE.
                                val detCenterX = torsoCenterX(landmarks)
                                val anchorX = lockedSubjectX
                                val jumpedToSpotter = anchorX != null && lockedFrameCount >= 4 &&
                                    (detCenterX == null || abs(detCenterX - anchorX) > 0.18f)
                                if (jumpedToSpotter && detCenterX != null && anchorX != null && abs(detCenterX - anchorX) > 0.18f) {
                                    spotterX = detCenterX
                                }
                                val benchNeedsArms = selectedLift == LiftType.BENCH &&
                                    anchorX != null && lockedFrameCount >= 3 &&
                                    !hasCompleteBenchArms(landmarks)

                                if (jumpedToSpotter || benchNeedsArms) {
                                    val padX = max(0.08f, (lockedMaxX - lockedMinX) * 0.22f)
                                    val padY = max(0.10f, (lockedMaxY - lockedMinY) * 0.22f)
                                    var rx0 = ((lockedMinX - padX) * analysisW).toInt().coerceIn(0, analysisW - 1)
                                    var rx1 = ((lockedMaxX + padX) * analysisW).toInt().coerceIn(rx0 + 1, analysisW)
                                    val ry0 = ((lockedMinY - padY) * analysisH).toInt().coerceIn(0, analysisH - 1)
                                    // For Bench Press, cut off lower legs below hips so BlazePose centers cleanly on arms + chest
                                    val benchMaxY = (lockedMinY + (lockedMaxY - lockedMinY) * 0.68f).coerceIn(lockedMinY + 0.28f, 0.92f)
                                    val targetMaxY = if (selectedLift == LiftType.BENCH) benchMaxY else (lockedMaxY + padY)
                                    val ry1 = (targetMaxY * analysisH).toInt().coerceIn(ry0 + 1, analysisH)

                                    val spX = if (jumpedToSpotter && detCenterX != null) detCenterX else spotterX
                                    if (spX != null && anchorX != null && spX < anchorX - 0.18f) {
                                        // Spotter is on the LEFT -> push crop left edge past spotter
                                        rx0 = max(rx0, ((spX + 0.18f) * analysisW).toInt().coerceAtMost(rx1 - 100))
                                    } else if (spX != null && anchorX != null && spX > anchorX + 0.18f) {
                                        // Spotter is on the RIGHT -> pull crop right edge before spotter
                                        rx1 = min(rx1, ((spX - 0.18f) * analysisW).toInt().coerceAtLeast(rx0 + 100))
                                    }

                                    val rw = rx1 - rx0
                                    val rh = ry1 - ry0
                                    if (rw >= 100 && rh >= 100) {
                                        val crop = Bitmap.createBitmap(reusableBitmap, rx0, ry0, rw, rh)
                                        val roiLandmarks = try {
                                            val roiPose = roiFallbackDetector.process(InputImage.fromBitmap(crop, 0)).await()
                                            convertPoseFromRoi(
                                                roiPose,
                                                rx0.toFloat(), ry0.toFloat(),
                                                rw.toFloat(), rh.toFloat(),
                                                analysisW.toFloat(), analysisH.toFloat()
                                            )
                                        } finally {
                                            crop.recycle()
                                        }
                                        val roiCx = torsoCenterX(roiLandmarks)
                                        if (roiCx != null && anchorX != null && abs(roiCx - anchorX) <= 0.18f) {
                                            val cleanRoi = if (selectedLift == LiftType.BENCH && roiLandmarks != null) {
                                                // Upper-body bench crop clips the legs/feet -> never emit hallucinated knees/ankles from it
                                                roiLandmarks.copy(
                                                    leftKnee = null, rightKnee = null,
                                                    leftAnkle = null, rightAnkle = null,
                                                    leftHeel = null, rightHeel = null,
                                                    leftFootIndex = null, rightFootIndex = null
                                                )
                                            } else roiLandmarks
                                            if (jumpedToSpotter) {
                                                landmarks = cleanRoi
                                            } else if (benchArmScore(cleanRoi) > benchArmScore(landmarks)) {
                                                // Merge clean upper-body ROI arms with full-frame unclipped hips & feet
                                                landmarks = mergeBenchUpperArms(base = landmarks, upper = cleanRoi)
                                            }
                                        }
                                    }
                                }

                                // Update running subject lock & bbox when detection is consistent
                                val finalCx = torsoCenterX(landmarks)
                                val bbox = poseBoundingBox(landmarks)
                                if (finalCx != null && bbox != null) {
                                    if (lockedSubjectX == null) {
                                        if (abs(finalCx - 0.5f) < 0.30f || results.size >= 5) {
                                            lockedSubjectX = finalCx
                                            lockedMinX = bbox[0]
                                            lockedMinY = bbox[1]
                                            lockedMaxX = bbox[2]
                                            lockedMaxY = bbox[3]
                                            lockedFrameCount = 1
                                        }
                                    } else if (abs(finalCx - lockedSubjectX!!) <= 0.18f && !(selectedLift == LiftType.BENCH && jumpedToSpotter)) {
                                        lockedSubjectX = lockedSubjectX!! * 0.90f + finalCx * 0.10f
                                        lockedMinX = lockedMinX * 0.90f + bbox[0] * 0.10f
                                        lockedMinY = lockedMinY * 0.90f + bbox[1] * 0.10f
                                        lockedMaxX = lockedMaxX * 0.90f + bbox[2] * 0.10f
                                        val nextMaxY = if (selectedLift == LiftType.BENCH && bbox[3] < lockedMaxY - 0.08f) lockedMaxY else bbox[3]
                                        lockedMaxY = lockedMaxY * 0.90f + nextMaxY * 0.10f
                                        lockedFrameCount++
                                    }
                                }

                                // Only run visual plate refinement when lift type is explicitly known;
                                // for AUTO mode let PowerliftingAnalyzer derive the exact lift- & view-aware anchor.
                                val refinedBar = if (selectedLift != LiftType.AUTO && landmarks != null) {
                                    val roughSide = pickSide(landmarks)
                                    val anchor = PowerliftingAnalyzer.deriveBarAnchor(landmarks, selectedLift, roughSide)
                                    if (anchor != null) {
                                        BarRefiner.refineBarPoint(reusableBitmap, anchor, previousBar)
                                    } else null
                                } else null
                                if (refinedBar != null) previousBar = refinedBar

                                results += RawFrameData(
                                    timestampUs = tsUs,
                                    pose = landmarks,
                                    refinedBarPoint = refinedBar
                                )
                                lastAnalyzedTs = tsUs

                                if (metadata.durationUs > 0L) {
                                    onProgress((tsUs.toFloat() / metadata.durationUs.toFloat()).coerceIn(0f, 1f))
                                }
                            }
                        }

                        if (isEos) {
                            outputDone = true
                        }
                    }
                }
            }

            onProgress(1f)
            return results
        } catch (ce: CancellationException) {
            throw ce
        } finally {
            reusableBitmap.recycle()
            runCatching { decoder?.stop() }
            runCatching { decoder?.release() }
            runCatching { extractor.release() }
            runCatching { compositor?.release() }
            runCatching { decoderSurface?.release() }
            runCatching { eglContext?.release() }
            runCatching { poseDetector.close() }
            runCatching { roiFallbackDetector.close() }
        }
    }

    private fun mergeBenchUpperArms(base: PoseLandmarks?, upper: PoseLandmarks?): PoseLandmarks? {
        if (upper == null) return base
        if (base == null) return upper
        return base.copy(
            leftShoulder = upper.leftShoulder ?: base.leftShoulder,
            rightShoulder = upper.rightShoulder ?: base.rightShoulder,
            leftElbow = upper.leftElbow ?: base.leftElbow,
            rightElbow = upper.rightElbow ?: base.rightElbow,
            leftWrist = upper.leftWrist ?: base.leftWrist,
            rightWrist = upper.rightWrist ?: base.rightWrist
        )
    }

    private fun hasCompleteBenchArms(pose: PoseLandmarks?): Boolean {
        if (pose == null) return false
        val elL = pose.leftElbow ?: return false
        val elR = pose.rightElbow ?: return false
        val wrL = pose.leftWrist ?: return false
        val wrR = pose.rightWrist ?: return false
        val shY = listOfNotNull(pose.leftShoulder?.y, pose.rightShoulder?.y).minOrNull() ?: 1f
        return wrL.y < shY && wrR.y < shY && abs(wrL.x - wrR.x) >= 0.10f && abs(elL.x - elR.x) >= 0.10f
    }

    private fun benchArmScore(pose: PoseLandmarks?): Int {
        if (pose == null) return 0
        var score = 0
        val shY = listOfNotNull(pose.leftShoulder?.y, pose.rightShoulder?.y).minOrNull() ?: 1f
        if (pose.leftElbow != null) score += 2
        if (pose.rightElbow != null) score += 2
        if (pose.leftWrist != null && pose.leftWrist.y < shY) score += 3
        if (pose.rightWrist != null && pose.rightWrist.y < shY) score += 3
        if (pose.leftWrist != null && pose.rightWrist != null && abs(pose.leftWrist.x - pose.rightWrist.x) >= 0.10f) {
            score += 4
        }
        return score
    }

    private fun torsoCenterX(pose: PoseLandmarks?): Float? {
        if (pose == null) return null
        val pts = listOfNotNull(pose.leftShoulder, pose.rightShoulder, pose.leftHip, pose.rightHip)
        if (pts.isEmpty()) return null
        var sum = 0f
        for (p in pts) sum += p.x
        return sum / pts.size
    }

    private fun poseBoundingBox(pose: PoseLandmarks?): FloatArray? {
        if (pose == null) return null
        val pts = listOfNotNull(
            pose.nose, pose.leftShoulder, pose.rightShoulder, pose.leftElbow, pose.rightElbow,
            pose.leftWrist, pose.rightWrist, pose.leftHip, pose.rightHip,
            pose.leftKnee, pose.rightKnee, pose.leftAnkle, pose.rightAnkle
        )
        if (pts.isEmpty()) return null
        var minX = 1f; var minY = 1f; var maxX = 0f; var maxY = 0f
        for (p in pts) {
            if (p.x < minX) minX = p.x
            if (p.y < minY) minY = p.y
            if (p.x > maxX) maxX = p.x
            if (p.y > maxY) maxY = p.y
        }
        return floatArrayOf(minX, minY, maxX, maxY)
    }

    private fun convertPoseFromRoi(
        pose: Pose,
        roiX0: Float,
        roiY0: Float,
        roiW: Float,
        roiH: Float,
        fullW: Float,
        fullH: Float
    ): PoseLandmarks? {
        fun lm(type: Int): Point2D? {
            val landmark = pose.getPoseLandmark(type) ?: return null
            if (landmark.inFrameLikelihood < MIN_LANDMARK_CONFIDENCE) return null
            val nx = ((roiX0 + landmark.position.x.coerceIn(0f, roiW)) / fullW).coerceIn(0f, 1f)
            val ny = ((roiY0 + landmark.position.y.coerceIn(0f, roiH)) / fullH).coerceIn(0f, 1f)
            return Point2D(nx, ny, landmark.inFrameLikelihood)
        }
        val ls = lm(PoseLandmark.LEFT_SHOULDER)
        val rs = lm(PoseLandmark.RIGHT_SHOULDER)
        val lh = lm(PoseLandmark.LEFT_HIP)
        val rh = lm(PoseLandmark.RIGHT_HIP)
        if (ls == null && rs == null && lh == null && rh == null) return null
        return PoseLandmarks(
            nose = lm(PoseLandmark.NOSE),
            leftShoulder = ls,
            rightShoulder = rs,
            leftElbow = lm(PoseLandmark.LEFT_ELBOW),
            rightElbow = lm(PoseLandmark.RIGHT_ELBOW),
            leftWrist = lm(PoseLandmark.LEFT_WRIST),
            rightWrist = lm(PoseLandmark.RIGHT_WRIST),
            leftHip = lh,
            rightHip = rh,
            leftKnee = lm(PoseLandmark.LEFT_KNEE),
            rightKnee = lm(PoseLandmark.RIGHT_KNEE),
            leftAnkle = lm(PoseLandmark.LEFT_ANKLE),
            rightAnkle = lm(PoseLandmark.RIGHT_ANKLE),
            leftHeel = lm(PoseLandmark.LEFT_HEEL),
            rightHeel = lm(PoseLandmark.RIGHT_HEEL),
            leftFootIndex = lm(PoseLandmark.LEFT_FOOT_INDEX),
            rightFootIndex = lm(PoseLandmark.RIGHT_FOOT_INDEX)
        )
    }

    private fun pickSide(pose: PoseLandmarks?): BodySide {
        if (pose == null) return BodySide.RIGHT
        val l = (pose.leftShoulder?.confidence ?: 0f) + (pose.leftHip?.confidence ?: 0f)
        val r = (pose.rightShoulder?.confidence ?: 0f) + (pose.rightHip?.confidence ?: 0f)
        return if (l >= r) BodySide.LEFT else BodySide.RIGHT
    }

    private fun convertPose(pose: Pose, width: Float, height: Float): PoseLandmarks? {
        fun lm(type: Int): Point2D? {
            val landmark = pose.getPoseLandmark(type) ?: return null
            if (landmark.inFrameLikelihood < MIN_LANDMARK_CONFIDENCE) return null
            val nx = (landmark.position.x / width).coerceIn(0f, 1f)
            val ny = (landmark.position.y / height).coerceIn(0f, 1f)
            return Point2D(nx, ny, landmark.inFrameLikelihood)
        }

        val ls = lm(PoseLandmark.LEFT_SHOULDER)
        val rs = lm(PoseLandmark.RIGHT_SHOULDER)
        val lh = lm(PoseLandmark.LEFT_HIP)
        val rh = lm(PoseLandmark.RIGHT_HIP)
        if (ls == null && rs == null && lh == null && rh == null) return null

        return PoseLandmarks(
            nose = lm(PoseLandmark.NOSE),
            leftShoulder = ls,
            rightShoulder = rs,
            leftElbow = lm(PoseLandmark.LEFT_ELBOW),
            rightElbow = lm(PoseLandmark.RIGHT_ELBOW),
            leftWrist = lm(PoseLandmark.LEFT_WRIST),
            rightWrist = lm(PoseLandmark.RIGHT_WRIST),
            leftHip = lh,
            rightHip = rh,
            leftKnee = lm(PoseLandmark.LEFT_KNEE),
            rightKnee = lm(PoseLandmark.RIGHT_KNEE),
            leftAnkle = lm(PoseLandmark.LEFT_ANKLE),
            rightAnkle = lm(PoseLandmark.RIGHT_ANKLE),
            leftHeel = lm(PoseLandmark.LEFT_HEEL),
            rightHeel = lm(PoseLandmark.RIGHT_HEEL),
            leftFootIndex = lm(PoseLandmark.LEFT_FOOT_INDEX),
            rightFootIndex = lm(PoseLandmark.RIGHT_FOOT_INDEX)
        )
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
