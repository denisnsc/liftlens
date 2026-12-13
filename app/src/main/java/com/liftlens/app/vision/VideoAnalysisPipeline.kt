package com.liftlens.app.vision

import android.content.Context
import android.net.Uri
import com.liftlens.app.domain.biomechanics.PowerliftingAnalyzer
import com.liftlens.app.domain.model.AnalysisConfig
import com.liftlens.app.domain.model.SetAnalysisResult
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import java.io.File

data class AnalysisProgress(
    val stageTitle: String,
    val fraction: Float
)

data class PipelineOutput(
    val analysis: SetAnalysisResult,
    val outputVideoFile: File
)

/**
 * End-to-end offline analysis pipeline:
 * 1) Hardware decode + ML Kit Pose Accurate (0% -> 55%)
 * 2) Multi-rep biomechanics & IPF rule evaluation (55% -> 62%)
 * 3) Hardware OpenGL overlay rendering + H.264 MP4 encoding + audio copy (62% -> 100%)
 */
object VideoAnalysisPipeline {

    suspend fun run(
        context: Context,
        inputUri: Uri,
        config: AnalysisConfig,
        onProgress: (AnalysisProgress) -> Unit
    ): PipelineOutput = withContext(Dispatchers.Default) {
        onProgress(AnalysisProgress("Читаем метаданные видео…", 0.02f))
        val metadata = PoseFrameExtractor.readMetadata(context, inputUri)

        onProgress(AnalysisProgress("Распознаём скелет и штангу (офлайн)…", 0.05f))
        val rawFrames = PoseFrameExtractor.extractPoses(
            context = context,
            uri = inputUri,
            metadata = metadata,
            selectedLift = config.selectedLift,
            onProgress = { p ->
                onProgress(AnalysisProgress("Анализ позы и траектории (${(p * 100).toInt()}%)…", 0.05f + p * 0.50f))
            }
        )

        onProgress(AnalysisProgress("Считаем повторы, углы и темп…", 0.58f))
        val analysis = PowerliftingAnalyzer.analyze(
            rawFrames = rawFrames,
            videoWidth = metadata.uprightWidth,
            videoHeight = metadata.uprightHeight,
            config = config
        )

        val outDir = File(context.cacheDir, "analyzed").apply { mkdirs() }
        // Keep cache tidy by removing older temporary renders
        outDir.listFiles()?.sortedByDescending { it.lastModified() }?.drop(4)?.forEach { it.delete() }
        val outFile = File(outDir, "liftlens_${analysis.detectedLift.name.lowercase()}_${System.currentTimeMillis()}.mp4")

        onProgress(AnalysisProgress("Рендерим видео с траекторией и HUD…", 0.62f))
        GlVideoTranscoder.renderAnnotatedVideo(
            context = context,
            inputUri = inputUri,
            metadata = metadata,
            result = analysis,
            config = config,
            outputFile = outFile,
            onProgress = { p ->
                onProgress(AnalysisProgress("Кодируем MP4 для Telegram (${(p * 100).toInt()}%)…", 0.62f + p * 0.38f))
            }
        )

        onProgress(AnalysisProgress("Готово!", 1f))
        PipelineOutput(analysis = analysis, outputVideoFile = outFile)
    }
}
