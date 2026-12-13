package com.liftlens.app.ui

import android.app.Application
import android.content.Context
import android.net.Uri
import androidx.lifecycle.AndroidViewModel
import androidx.lifecycle.viewModelScope
import com.liftlens.app.domain.biomechanics.PowerliftingAnalyzer
import com.liftlens.app.domain.model.AnalysisConfig
import com.liftlens.app.domain.model.AppLanguage
import com.liftlens.app.domain.model.AppStrings
import com.liftlens.app.domain.model.LiftType
import com.liftlens.app.domain.model.RawFrameData
import com.liftlens.app.domain.model.SetAnalysisResult
import com.liftlens.app.vision.AnalysisProgress
import com.liftlens.app.vision.VideoAnalysisPipeline
import com.liftlens.app.vision.VideoMetadata
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.io.File

data class MainUiState(
    val inputVideoUri: Uri? = null,
    val inputFromTelegram: Boolean = false,
    val config: AnalysisConfig = AnalysisConfig(),
    val isAnalyzing: Boolean = false,
    val progress: AnalysisProgress = AnalysisProgress("", 0f),
    val result: SetAnalysisResult? = null,
    val outputVideoFile: File? = null,
    val showOriginalVideo: Boolean = false,
    val seekRequestMs: Long? = null,
    val errorMessage: String? = null
)

class MainViewModel(application: Application) : AndroidViewModel(application) {

    private val prefs = application.getSharedPreferences("liftlens_prefs", Context.MODE_PRIVATE)

    private val _uiState = MutableStateFlow(
        MainUiState(
            config = AnalysisConfig(
                language = AppLanguage.fromCode(prefs.getString("app_language", AppLanguage.EN.code))
            )
        )
    )
    val uiState: StateFlow<MainUiState> = _uiState.asStateFlow()

    private var analysisJob: Job? = null
    private var cachedRawFrames: List<RawFrameData>? = null
    private var cachedMetadata: VideoMetadata? = null

    fun selectLanguage(language: AppLanguage) {
        prefs.edit().putString("app_language", language.code).apply()
        val newConfig = _uiState.value.config.copy(language = language)
        val rawFrames = cachedRawFrames
        val meta = cachedMetadata
        val updatedResult = if (_uiState.value.result != null && rawFrames != null && meta != null) {
            PowerliftingAnalyzer.analyze(
                rawFrames = rawFrames,
                videoWidth = meta.uprightWidth,
                videoHeight = meta.uprightHeight,
                config = newConfig
            )
        } else {
            _uiState.value.result
        }
        _uiState.update {
            it.copy(
                config = newConfig,
                result = updatedResult
            )
        }
    }

    fun onVideoSelected(uri: Uri, fromExternalShare: Boolean = false) {
        analysisJob?.cancel()
        cachedRawFrames = null
        cachedMetadata = null
        viewModelScope.launch {
            val stableUri = copyToLocalCacheIfNeeded(uri) ?: uri
            _uiState.update {
                it.copy(
                    inputVideoUri = stableUri,
                    inputFromTelegram = fromExternalShare,
                    isAnalyzing = false,
                    result = null,
                    outputVideoFile = null,
                    showOriginalVideo = false,
                    errorMessage = null
                )
            }
        }
    }

    fun selectLiftType(liftType: LiftType) {
        _uiState.update { it.copy(config = it.config.copy(selectedLift = liftType)) }
    }

    fun setLifterHeight(heightCm: Float) {
        _uiState.update { it.copy(config = it.config.copy(lifterHeightCm = heightCm)) }
    }

    fun setStrictIpf(strict: Boolean) {
        _uiState.update { it.copy(config = it.config.copy(strictIpfJudgeMode = strict)) }
    }

    fun toggleSkeleton(enabled: Boolean) {
        _uiState.update { it.copy(config = it.config.copy(drawSkeleton = enabled)) }
    }

    fun toggleBarPath(enabled: Boolean) {
        _uiState.update { it.copy(config = it.config.copy(drawBarPath = enabled)) }
    }

    fun toggleAngles(enabled: Boolean) {
        _uiState.update { it.copy(config = it.config.copy(drawAngles = enabled)) }
    }

    fun toggleShowOriginal(showOriginal: Boolean) {
        _uiState.update { it.copy(showOriginalVideo = showOriginal) }
    }

    fun seekToSecond(seconds: Float) {
        _uiState.update { it.copy(seekRequestMs = (seconds * 1000f).toLong().coerceAtLeast(0L)) }
    }

    fun clearSeekRequest() {
        _uiState.update { it.copy(seekRequestMs = null) }
    }

    fun startAnalysis() {
        val state = _uiState.value
        val uri = state.inputVideoUri ?: return
        val lang = state.config.language
        analysisJob?.cancel()

        _uiState.update {
            it.copy(
                isAnalyzing = true,
                progress = AnalysisProgress(AppStrings.stagePreparing(lang), 0.01f),
                errorMessage = null
            )
        }

        analysisJob = viewModelScope.launch {
            try {
                val output = VideoAnalysisPipeline.run(
                    context = getApplication(),
                    inputUri = uri,
                    config = state.config,
                    onProgress = { progress ->
                        _uiState.update { it.copy(progress = progress) }
                    }
                )
                cachedRawFrames = output.rawFrames
                cachedMetadata = output.metadata
                _uiState.update {
                    it.copy(
                        isAnalyzing = false,
                        result = output.analysis,
                        outputVideoFile = output.outputVideoFile,
                        showOriginalVideo = false,
                        errorMessage = null
                    )
                }
            } catch (_: CancellationException) {
                _uiState.update { it.copy(isAnalyzing = false) }
            } catch (e: Exception) {
                val currentLang = _uiState.value.config.language
                _uiState.update {
                    it.copy(
                        isAnalyzing = false,
                        errorMessage = AppStrings.analysisErrorPrefix(
                            e.localizedMessage ?: e.javaClass.simpleName,
                            currentLang
                        )
                    )
                }
            }
        }
    }

    fun cancelAnalysis() {
        analysisJob?.cancel()
        _uiState.update { it.copy(isAnalyzing = false) }
    }

    fun resetToPicker() {
        analysisJob?.cancel()
        cachedRawFrames = null
        cachedMetadata = null
        _uiState.update {
            MainUiState(config = it.config)
        }
    }

    private suspend fun copyToLocalCacheIfNeeded(uri: Uri): Uri? = withContext(Dispatchers.IO) {
        if (uri.scheme == "file") return@withContext uri
        try {
            val dir = File(getApplication<Application>().cacheDir, "inputs").apply { mkdirs() }
            dir.listFiles()?.sortedByDescending { it.lastModified() }?.drop(2)?.forEach { it.delete() }
            val dst = File(dir, "input_${System.currentTimeMillis()}.mp4")
            getApplication<Application>().contentResolver.openInputStream(uri)?.use { input ->
                dst.outputStream().use { output -> input.copyTo(output) }
            } ?: return@withContext null
            Uri.fromFile(dst)
        } catch (_: Exception) {
            null
        }
    }
}
