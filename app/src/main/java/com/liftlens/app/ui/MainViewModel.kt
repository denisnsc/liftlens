package com.liftlens.app.ui

import android.app.Application
import android.net.Uri
import androidx.lifecycle.AndroidViewModel
import androidx.lifecycle.viewModelScope
import com.liftlens.app.R
import com.liftlens.app.domain.model.AcceleratorPreference
import com.liftlens.app.domain.model.AnalysisConfig
import com.liftlens.app.domain.model.AppLanguage
import com.liftlens.app.domain.model.AppThemeMode
import com.liftlens.app.domain.model.LiftType
import com.liftlens.app.domain.model.PoseModelTier
import com.liftlens.app.localization.LocaleManager
import com.liftlens.app.tasks.AnalysisTaskCoordinator
import com.liftlens.app.tasks.AnalysisTaskRecord
import com.liftlens.app.tasks.AnalysisTaskStatus
import com.liftlens.app.ui.theme.ThemePreferences
import com.liftlens.app.vision.ModelManager
import com.liftlens.app.vision.ModelPackState
import kotlinx.coroutines.Job
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.launch
import java.io.File

data class DraftVideoSelection(
    val inputFile: File,
    val sourceLabel: String,
    val fromExternalShare: Boolean
)

data class MainUiState(
    val tasks: List<AnalysisTaskRecord> = emptyList(),
    val selectedTaskId: String? = null,
    val draftVideo: DraftVideoSelection? = null,
    val isPreparingVideo: Boolean = false,
    val config: AnalysisConfig = AnalysisConfig(),
    val themeMode: AppThemeMode = AppThemeMode.SYSTEM,
    val modelState: ModelPackState = ModelPackState.Checking,
    val cachedTiers: Set<PoseModelTier> = emptySet(),
    val showOriginalVideo: Boolean = false,
    val seekRequestMs: Long? = null,
    val errorMessage: String? = null
) {
    val selectedTask: AnalysisTaskRecord?
        get() = selectedTaskId?.let { id -> tasks.firstOrNull { it.id == id } }

    val activeRunningTask: AnalysisTaskRecord?
        get() = tasks.firstOrNull { it.status == AnalysisTaskStatus.RUNNING }

    val activeQueuedTasks: List<AnalysisTaskRecord>
        get() = tasks.filter { it.status == AnalysisTaskStatus.QUEUED }

    val activeTasksCount: Int
        get() = tasks.count { it.status.isActive }
}

class MainViewModel(application: Application) : AndroidViewModel(application) {

    private val _uiState = MutableStateFlow(createInitialState(application))
    val uiState: StateFlow<MainUiState> = _uiState.asStateFlow()

    private var modelDownloadJob: Job? = null
    private var stageVideoJob: Job? = null

    init {
        AnalysisTaskCoordinator.ensureInitialized(application)
        viewModelScope.launch {
            AnalysisTaskCoordinator.tasks.collect { taskList ->
                _uiState.update { cur ->
                    val validSelectedId = cur.selectedTaskId?.takeIf { id -> taskList.any { it.id == id } }
                    cur.copy(
                        tasks = taskList,
                        selectedTaskId = validSelectedId
                    )
                }
            }
        }
        ensureModelsReadyOnStart()
    }

    private fun createInitialState(app: Application): MainUiState {
        AnalysisTaskCoordinator.ensureInitialized(app)
        val initialTasks = AnalysisTaskCoordinator.tasks.value
        val restoredTaskId = AnalysisTaskCoordinator.lastViewedTaskId
            ?.takeIf { id -> initialTasks.any { it.id == id } }
            ?: initialTasks.firstOrNull { it.status == AnalysisTaskStatus.RUNNING }?.id

        return MainUiState(
            tasks = initialTasks,
            selectedTaskId = restoredTaskId,
            config = AnalysisConfig(
                language = LocaleManager.currentLanguage(AppLanguage.EN),
                poseModel = ModelManager.getSelectedTier(app),
                accelerator = ModelManager.getSelectedAccelerator(app)
            ),
            themeMode = ThemePreferences.getThemeMode(app),
            cachedTiers = computeCachedTiers(app)
        )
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
        val app = getApplication<Application>()
        ModelManager.setSelectedAccelerator(app, pref)
        _uiState.update { it.copy(config = it.config.copy(accelerator = pref)) }
    }

    fun selectThemeMode(mode: AppThemeMode) {
        val app = getApplication<Application>()
        ThemePreferences.setThemeMode(app, mode)
        _uiState.update { it.copy(themeMode = mode) }
    }

    fun cycleThemeMode() {
        selectThemeMode(_uiState.value.themeMode.next())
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
        val currentTaskId = _uiState.value.selectedTaskId
        if (currentTaskId != null) {
            AnalysisTaskCoordinator.updateLanguageForTask(getApplication(), currentTaskId, language)
        }
        _uiState.update { it.copy(config = newConfig) }
        // Apply per-app locale natively via AppCompatDelegate (persisted by AndroidX / Android 13+)
        LocaleManager.applyLanguage(language)
    }

    /**
     * Stages a newly picked or shared video into persistent storage without interrupting
     * any analysis already running in the background.
     */
    fun onVideoSelected(uri: Uri, fromExternalShare: Boolean = false) {
        stageVideoJob?.cancel()
        _uiState.update {
            it.copy(
                isPreparingVideo = true,
                errorMessage = null
            )
        }
        stageVideoJob = viewModelScope.launch {
            val staged = AnalysisTaskCoordinator.stageInputVideo(
                context = getApplication(),
                uri = uri,
                fromExternalShare = fromExternalShare
            )
            if (staged == null) {
                val localizedCtx = LocaleManager.localizedContext(getApplication(), _uiState.value.config.language)
                _uiState.update {
                    it.copy(
                        isPreparingVideo = false,
                        errorMessage = localizedCtx.getString(R.string.error_input_video_copy)
                    )
                }
                return@launch
            }
            AnalysisTaskCoordinator.lastViewedTaskId = null
            _uiState.update {
                it.copy(
                    isPreparingVideo = false,
                    selectedTaskId = null,
                    draftVideo = DraftVideoSelection(
                        inputFile = staged.file,
                        sourceLabel = staged.sourceLabel,
                        fromExternalShare = staged.fromExternalShare
                    ),
                    showOriginalVideo = false,
                    seekRequestMs = null,
                    errorMessage = null
                )
            }
        }
    }

    fun openTask(taskId: String) {
        val currentDraftPath = _uiState.value.draftVideo?.inputFile?.absolutePath
        if (currentDraftPath != null) {
            AnalysisTaskCoordinator.discardUnqueuedDraft(currentDraftPath)
        }
        val exists = _uiState.value.tasks.any { it.id == taskId }
            || AnalysisTaskCoordinator.tasks.value.any { it.id == taskId }
        if (!exists) return

        AnalysisTaskCoordinator.lastViewedTaskId = taskId
        _uiState.update {
            it.copy(
                selectedTaskId = taskId,
                draftVideo = null,
                showOriginalVideo = false,
                seekRequestMs = null,
                errorMessage = null
            )
        }
    }

    fun navigateToHome() {
        val currentDraftPath = _uiState.value.draftVideo?.inputFile?.absolutePath
        if (currentDraftPath != null) {
            AnalysisTaskCoordinator.discardUnqueuedDraft(currentDraftPath)
        }
        AnalysisTaskCoordinator.lastViewedTaskId = null
        _uiState.update {
            it.copy(
                selectedTaskId = null,
                draftVideo = null,
                showOriginalVideo = false,
                seekRequestMs = null,
                errorMessage = null
            )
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
        val draft = state.draftVideo ?: return
        val app = getApplication<Application>()
        val localizedCtx = LocaleManager.localizedContext(app, state.config.language)

        if (!ModelManager.isReady(app, state.config.poseModel)) {
            ensureModelsReadyOnStart(state.config.poseModel)
            _uiState.update {
                it.copy(errorMessage = localizedCtx.getString(R.string.error_models_not_ready))
            }
            return
        }

        val task = AnalysisTaskCoordinator.enqueueAnalysis(
            context = app,
            inputFile = draft.inputFile,
            sourceLabel = draft.sourceLabel,
            fromExternalShare = draft.fromExternalShare,
            config = state.config
        )
        _uiState.update {
            it.copy(
                draftVideo = null,
                selectedTaskId = task.id,
                showOriginalVideo = false,
                seekRequestMs = null,
                errorMessage = null
            )
        }
    }

    fun retryTask(taskId: String) {
        val app = getApplication<Application>()
        val existing = _uiState.value.tasks.firstOrNull { it.id == taskId } ?: return
        val localizedCtx = LocaleManager.localizedContext(app, _uiState.value.config.language)

        if (!ModelManager.isReady(app, existing.config.poseModel)) {
            selectPoseModel(existing.config.poseModel)
            _uiState.update {
                it.copy(errorMessage = localizedCtx.getString(R.string.error_models_not_ready))
            }
            return
        }

        val retried = AnalysisTaskCoordinator.retryTask(app, taskId)
        if (retried == null) {
            _uiState.update {
                it.copy(errorMessage = localizedCtx.getString(R.string.error_input_video_missing))
            }
            return
        }
        _uiState.update {
            it.copy(
                selectedTaskId = retried.id,
                draftVideo = null,
                showOriginalVideo = false,
                seekRequestMs = null,
                errorMessage = null
            )
        }
    }

    fun openTaskForReanalysis(taskId: String) {
        val app = getApplication<Application>()
        val existing = _uiState.value.tasks.firstOrNull { it.id == taskId } ?: return
        val inputFile = existing.inputFileOrNull()
        if (inputFile == null) {
            val localizedCtx = LocaleManager.localizedContext(app, _uiState.value.config.language)
            _uiState.update {
                it.copy(errorMessage = localizedCtx.getString(R.string.error_input_video_missing))
            }
            return
        }

        val curConfig = _uiState.value.config
        val mergedConfig = existing.config.copy(
            language = curConfig.language,
            poseModel = curConfig.poseModel,
            accelerator = curConfig.accelerator
        )
        AnalysisTaskCoordinator.lastViewedTaskId = null
        _uiState.update {
            it.copy(
                selectedTaskId = null,
                draftVideo = DraftVideoSelection(
                    inputFile = inputFile,
                    sourceLabel = existing.sourceLabel,
                    fromExternalShare = existing.fromExternalShare
                ),
                config = mergedConfig,
                showOriginalVideo = false,
                seekRequestMs = null,
                errorMessage = null
            )
        }
    }

    fun cancelTask(taskId: String) {
        AnalysisTaskCoordinator.cancelTask(taskId)
    }

    fun deleteTask(taskId: String) {
        AnalysisTaskCoordinator.deleteTask(taskId)
        _uiState.update { cur ->
            if (cur.selectedTaskId == taskId) {
                cur.copy(selectedTaskId = null, showOriginalVideo = false, seekRequestMs = null)
            } else cur
        }
    }

    fun clearHistory() {
        AnalysisTaskCoordinator.clearHistory()
    }
}
