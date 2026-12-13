package com.liftlens.app.ui

import android.app.Application
import android.net.Uri
import androidx.lifecycle.AndroidViewModel
import androidx.lifecycle.viewModelScope
import com.liftlens.app.R
import com.liftlens.app.domain.biomechanics.PowerliftingAnalyzer
import com.liftlens.app.domain.model.AcceleratorPreference
import com.liftlens.app.domain.model.AnalysisConfig
import com.liftlens.app.domain.model.AppLanguage
import com.liftlens.app.domain.model.LiftType
import com.liftlens.app.domain.model.PoseModelTier
import com.liftlens.app.domain.model.RawFrameData
import com.liftlens.app.domain.model.SetAnalysisResult
import com.liftlens.app.localization.AndroidTextProvider
import com.liftlens.app.localization.LocaleManager
import com.liftlens.app.vision.AnalysisProgress
import com.liftlens.app.vision.ModelManager
import com.liftlens.app.vision.ModelPackState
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
    val modelState: ModelPackState = ModelPackState.Checking,
    val cachedTiers: Set<PoseModelTier> = emptySet(),
    val isAnalyzing: Boolean = false,
    val progress: AnalysisProgress = AnalysisProgress("", 0f),
    val result: SetAnalysisResult? = null,
    val outputVideoFile: File? = null,
    val showOriginalVideo: Boolean = false,
    val seekRequestMs: Long? = null,
    val errorMessage: String? = null
)

class MainViewModel(application: Application) : AndroidViewModel(application) {

    private val _uiState = MutableStateFlow(
        MainUiState(
            config = AnalysisConfig(
                language = LocaleManager.currentLanguage(AppLanguage.EN),
                poseModel = ModelManager.getSelectedTier(application),
                accelerator = ModelManager.getSelectedAccelerator(application)
            ),
            cachedTiers = computeCachedTiers(application)
        )
    )
    val uiState: StateFlow<MainUiState> = _uiState.asStateFlow()

    private var analysisJob: Job? = null
    private var modelDownloadJob: Job? = null
    private var cachedRawFrames: List<RawFrameData>? = null
    private var cachedMetadata: VideoMetadata? = null

    init {
        ensureModelsReadyOnStart()
    }

    private fun computeCachedTiers(app: Application = getApplication()): Set<PoseModelTier> =
        PoseModelTier.entries.filter { ModelManager.isPoseModelCached(app, it) }.toSet()

    /**
     * Checks locally cached FP16 ONNX models for the currently selected [PoseModelTier]
     * and automatically downloads missing models once for offline 3D analysis.
     */
    fun ensureModelsReadyOnStart(targetTier: PoseModelTier = _uiState.value.config.poseModel) {
        modelDownloadJob?.cancel()
        val app = getApplication<Application>()
        val cached = computeCachedTiers(app)
        if (ModelManager.isReady(app, targetTier)) {
            _uiState.update { it.copy(modelState = ModelPackState.Ready, cachedTiers = cached) }
            return
        }
        modelDownloadJob = viewModelScope.launch {
            ModelManager.ensureModelsDownloaded(app, targetTier) { state ->
                _uiState.update {
                    it.copy(
                        modelState = state,
                        cachedTiers = if (state is ModelPackState.Ready) computeCachedTiers(app) else it.cachedTiers
                    )
                }
            }
        }
    }

    fun selectPoseModel(tier: PoseModelTier) {
        if (_uiState.value.isAnalyzing) return
        val app = getApplication<Application>()
        ModelManager.setSelectedTier(app, tier)
        _uiState.update {
            it.copy(
                config = it.config.copy(poseModel = tier),
                cachedTiers = computeCachedTiers(app),
                errorMessage = null
            )
        }
        ensureModelsReadyOnStart(tier)
    }

    fun selectAccelerator(pref: AcceleratorPreference) {
        if (_uiState.value.isAnalyzing) return
        val app = getApplication<Application>()
        ModelManager.setSelectedAccelerator(app, pref)
        _uiState.update { it.copy(config = it.config.copy(accelerator = pref)) }
    }

    fun cancelModelDownload() {
        modelDownloadJob?.cancel()
        val localizedCtx = LocaleManager.localizedContext(getApplication(), _uiState.value.config.language)
        _uiState.update {
            it.copy(modelState = ModelPackState.Error(localizedCtx.getString(R.string.ui_model_download_cancelled)))
        }
    }

    fun selectLanguage(language: AppLanguage) {
        val newConfig = _uiState.value.config.copy(language = language)
        val rawFrames = cachedRawFrames
        val meta = cachedMetadata
        val updatedResult = if (_uiState.value.result != null && rawFrames != null && meta != null) {
            PowerliftingAnalyzer.analyze(
                rawFrames = rawFrames,
                videoWidth = meta.uprightWidth,
                videoHeight = meta.uprightHeight,
                config = newConfig,
                texts = AndroidTextProvider(getApplication(), language)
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
        // Apply per-app locale natively via AppCompatDelegate (persisted by AndroidX / Android 13+)
        LocaleManager.applyLanguage(language)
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
        val localizedCtx = LocaleManager.localizedContext(getApplication(), state.config.language)
        if (!ModelManager.isReady(getApplication(), state.config.poseModel)) {
            ensureModelsReadyOnStart(state.config.poseModel)
            _uiState.update {
                it.copy(errorMessage = localizedCtx.getString(R.string.error_models_not_ready))
            }
            return
        }
        analysisJob?.cancel()

        _uiState.update {
            it.copy(
                isAnalyzing = true,
                progress = AnalysisProgress(localizedCtx.getString(R.string.stage_preparing), 0.01f),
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
                val errCtx = LocaleManager.localizedContext(getApplication(), _uiState.value.config.language)
                _uiState.update {
                    it.copy(
                        isAnalyzing = false,
                        errorMessage = errCtx.getString(
                            R.string.error_analysis_prefix,
                            e.localizedMessage ?: e.javaClass.simpleName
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
            MainUiState(config = it.config, modelState = it.modelState, cachedTiers = it.cachedTiers)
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
