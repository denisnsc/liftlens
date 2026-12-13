package com.liftlens.app.vision

import android.content.Context
import android.net.Uri
import com.liftlens.app.R
import com.liftlens.app.domain.biomechanics.PowerliftingAnalyzer
import com.liftlens.app.domain.model.AnalysisConfig
import com.liftlens.app.domain.model.RawFrameData
import com.liftlens.app.domain.model.SetAnalysisResult
import com.liftlens.app.localization.AndroidTextProvider
import com.liftlens.app.localization.LocaleManager
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import java.io.File

data class AnalysisProgress(
    val stageTitle: String,
    val fraction: Float
)

data class PipelineOutput(
    val analysis: SetAnalysisResult,
    val outputVideoFile: File,
    val rawFrames: List<RawFrameData>,
    val metadata: VideoMetadata
)

/**
 * End-to-end offline 3D analysis pipeline:
 * 0) Verify downloaded FP16 ONNX models are cached locally
 * 1) Two-pass hardware decode + YOLOX locked envelope + NLF-L 3D pose + RF-DETR plate detector (0% -> 55%)
 * 2) Native 3D multi-rep biomechanics & IPF rule evaluation (55% -> 62%)
 * 3) Hardware OpenGL overlay rendering + H.264 MP4 encoding + audio copy (62% -> 100%)
 */
object VideoAnalysisPipeline {

    suspend fun run(
        context: Context,
        inputUri: Uri,
        config: AnalysisConfig,
        outputFile: File? = null,
        onProgress: (AnalysisProgress) -> Unit
    ): PipelineOutput = withContext(Dispatchers.Default) {
        val localizedCtx = LocaleManager.localizedContext(context, config.language)
        val texts = AndroidTextProvider(localizedCtx)

        if (!ModelManager.isReady(context, config.poseModel)) {
            error(localizedCtx.getString(R.string.error_models_not_ready))
        }

        onProgress(AnalysisProgress(localizedCtx.getString(R.string.stage_reading_metadata), 0.02f))
        val metadata = PoseFrameExtractor.readMetadata(context, inputUri)

        var activeAccelLabel = ""
        onProgress(AnalysisProgress(localizedCtx.getString(R.string.stage_detecting_pose), 0.05f))
        val rawFrames = PoseFrameExtractor.extractPoses(
            context = context,
            uri = inputUri,
            metadata = metadata,
            selectedLift = config.selectedLift,
            poseTier = config.poseModel,
            accelerator = config.accelerator,
            onAcceleratorActive = { accel ->
                activeAccelLabel = accel.shortLabel
                onProgress(
                    AnalysisProgress(
                        "${localizedCtx.getString(R.string.stage_detecting_pose)} • ${accel.shortLabel}",
                        0.06f
                    )
                )
            },
            onProgress = { p ->
                val base = localizedCtx.getString(R.string.stage_analyzing_pose_pct, (p * 100).toInt())
                val stageTitle = if (activeAccelLabel.isNotEmpty()) "$base • $activeAccelLabel" else base
                onProgress(
                    AnalysisProgress(
                        stageTitle,
                        0.05f + p * 0.50f
                    )
                )
            }
        )

        onProgress(AnalysisProgress(localizedCtx.getString(R.string.stage_computing_metrics), 0.58f))
        val analysis = PowerliftingAnalyzer.analyze(
            rawFrames = rawFrames,
            videoWidth = metadata.uprightWidth,
            videoHeight = metadata.uprightHeight,
            config = config,
            texts = texts
        )

        val outFile = if (outputFile != null) {
            outputFile.parentFile?.mkdirs()
            outputFile
        } else {
            val outDir = File(context.filesDir, "exports").apply { mkdirs() }
            File(outDir, "liftlens_${analysis.detectedLift.name.lowercase()}_${System.currentTimeMillis()}.mp4")
        }

        onProgress(AnalysisProgress(localizedCtx.getString(R.string.stage_rendering_overlay), 0.62f))
        GlVideoTranscoder.renderAnnotatedVideo(
            context = context,
            inputUri = inputUri,
            metadata = metadata,
            result = analysis,
            config = config,
            outputFile = outFile,
            onProgress = { p ->
                onProgress(
                    AnalysisProgress(
                        localizedCtx.getString(R.string.stage_encoding_pct, (p * 100).toInt()),
                        0.62f + p * 0.38f
                    )
                )
            }
        )

        onProgress(AnalysisProgress(localizedCtx.getString(R.string.stage_done), 1f))
        PipelineOutput(
            analysis = analysis,
            outputVideoFile = outFile,
            rawFrames = rawFrames,
            metadata = metadata
        )
    }
}
