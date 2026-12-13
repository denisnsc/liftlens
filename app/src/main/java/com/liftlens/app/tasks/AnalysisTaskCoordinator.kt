package com.liftlens.app.tasks

import android.content.Context
import android.net.Uri
import android.provider.OpenableColumns
import com.liftlens.app.R
import com.liftlens.app.domain.biomechanics.PowerliftingAnalyzer
import com.liftlens.app.domain.model.AnalysisConfig
import com.liftlens.app.domain.model.AppLanguage
import com.liftlens.app.domain.model.RawFrameData
import com.liftlens.app.localization.AndroidTextProvider
import com.liftlens.app.localization.LocaleManager
import com.liftlens.app.vision.ModelManager
import com.liftlens.app.vision.VideoAnalysisPipeline
import com.liftlens.app.vision.VideoMetadata
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.io.File
import java.util.UUID
import kotlin.math.abs

data class StagedInputVideo(
    val file: File,
    val sourceLabel: String,
    val fromExternalShare: Boolean
)

/**
 * Application-scoped singleton managing the persistent background analysis queue and task history.
 *
 * Unlike `ViewModel.viewModelScope`, this coordinator outlives Activity recreation, app switches,
 * and incoming Share intents, while persisting every task's status, progress, settings, and
 * full analysis results to disk via [AnalysisTaskStore].
 */
object AnalysisTaskCoordinator {

    private const val PROGRESS_FLUSH_MIN_DELTA = 0.05f
    private const val PROGRESS_FLUSH_MIN_INTERVAL_MS = 1_500L
    private const val MAX_RAW_FRAME_CACHE_ENTRIES = 3

    private data class CachedRawAnalysis(
        val rawFrames: List<RawFrameData>,
        val metadata: VideoMetadata
    )

    private val initLock = Any()
    private val queueLock = Any()
    private val rawCacheLock = Any()

    @Volatile
    private var initialized = false
    private lateinit var appContext: Context
    private lateinit var store: AnalysisTaskStore

    private val scope = CoroutineScope(SupervisorJob() + Dispatchers.Default)

    private val _tasks = MutableStateFlow<List<AnalysisTaskRecord>>(emptyList())
    val tasks: StateFlow<List<AnalysisTaskRecord>> = _tasks.asStateFlow()

    /**
     * Remembers the task currently viewed in the UI within this process lifetime so returning
     * from Telegram/Recents (even after Activity recreation) restores the exact task screen.
     */
    @Volatile
    var lastViewedTaskId: String? = null

    private var workerJob: Job? = null
    private var activeRunJob: Job? = null
    private var activeTaskId: String? = null
    private var currentUnqueuedDraftPath: String? = null

    private val rawCache = object : LinkedHashMap<String, CachedRawAnalysis>(4, 0.75f, true) {
        override fun removeEldestEntry(eldest: MutableMap.MutableEntry<String, CachedRawAnalysis>?): Boolean =
            size > MAX_RAW_FRAME_CACHE_ENTRIES
    }

    fun ensureInitialized(context: Context) {
        if (initialized) return
        synchronized(initLock) {
            if (initialized) return
            appContext = context.applicationContext
            store = AnalysisTaskStore(appContext.filesDir)
            val recovered = store.loadAndRecoverInterrupted()
            _tasks.value = recovered
            cleanupOrphanDrafts(recovered)
            initialized = true
        }
    }

    /**
     * Copies a picked or shared video into persistent private storage (`filesDir/task_inputs/`)
     * so it survives cache eviction, app switches, and restarts.
     */
    suspend fun stageInputVideo(
        context: Context,
        uri: Uri,
        fromExternalShare: Boolean
    ): StagedInputVideo? = withContext(Dispatchers.IO) {
        ensureInitialized(context)
        val localizedCtx = LocaleManager.localizedContext(appContext, LocaleManager.currentLanguage(AppLanguage.EN))
        val fallbackLabel = if (fromExternalShare) {
            localizedCtx.getString(R.string.task_source_shared_video)
        } else {
            localizedCtx.getString(R.string.task_source_local_video)
        }
        val label = resolveDisplayName(appContext, uri) ?: fallbackLabel

        // If the URI already points to a persistent managed file, reuse it without duplicating bytes
        if (uri.scheme == "file") {
            val existing = uri.path?.let(::File)
            if (existing != null && existing.exists() && existing.length() > 0L) {
                if (store.isManagedInputFile(existing)) {
                    return@withContext StagedInputVideo(existing, label, fromExternalShare)
                }
            }
        }

        val shortId = UUID.randomUUID().toString().take(8)
        val dst = File(store.inputsDir, "draft_${System.currentTimeMillis()}_$shortId.mp4")
        val copied = runCatching {
            store.inputsDir.mkdirs()
            appContext.contentResolver.openInputStream(uri)?.use { input ->
                dst.outputStream().use { output -> input.copyTo(output) }
            } ?: return@runCatching false
            dst.exists() && dst.length() > 0L
        }.getOrDefault(false)

        if (!copied) {
            runCatching { dst.delete() }
            return@withContext null
        }

        replaceUnqueuedDraft(dst.absolutePath)
        StagedInputVideo(dst, label, fromExternalShare)
    }

    fun discardUnqueuedDraft(filePath: String?) {
        if (filePath.isNullOrBlank()) return
        synchronized(queueLock) {
            if (currentUnqueuedDraftPath == filePath) {
                currentUnqueuedDraftPath = null
                if (!isInputReferencedByAnyTask(filePath)) {
                    runCatching { File(filePath).delete() }
                }
            }
        }
    }

    fun enqueueAnalysis(
        context: Context,
        inputFile: File,
        sourceLabel: String,
        fromExternalShare: Boolean,
        config: AnalysisConfig
    ): AnalysisTaskRecord {
        ensureInitialized(context)
        val now = System.currentTimeMillis()
        val taskId = "t_${now}_${UUID.randomUUID().toString().take(6)}"
        val persistentInput = ensurePersistentInputFile(inputFile, taskId)

        synchronized(queueLock) {
            if (currentUnqueuedDraftPath == persistentInput.absolutePath ||
                currentUnqueuedDraftPath == inputFile.absolutePath
            ) {
                currentUnqueuedDraftPath = null
            }
        }

        val localizedCtx = LocaleManager.localizedContext(appContext, config.language)
        val record = AnalysisTaskRecord(
            id = taskId,
            createdAtMs = now,
            updatedAtMs = now,
            status = AnalysisTaskStatus.QUEUED,
            sourceLabel = sourceLabel.ifBlank { localizedCtx.getString(R.string.task_source_local_video) },
            fromExternalShare = fromExternalShare,
            inputVideoPath = persistentInput.absolutePath,
            config = config,
            progressFraction = 0f,
            progressStage = localizedCtx.getString(R.string.task_status_queued)
        )

        _tasks.value = store.upsert(record, flushToDisk = true)
        lastViewedTaskId = taskId
        AnalysisForegroundService.start(appContext)
        ensureWorkerRunning()
        return record
    }

    fun retryTask(context: Context, taskId: String, updatedConfig: AnalysisConfig? = null): AnalysisTaskRecord? {
        ensureInitialized(context)
        val existing = store.getTask(taskId) ?: return null
        if (existing.status.isActive) return existing
        if (existing.inputFileOrNull() == null) return null

        val cfg = updatedConfig ?: existing.config
        val localizedCtx = LocaleManager.localizedContext(appContext, cfg.language)
        val now = System.currentTimeMillis()

        val updatedList = store.update(taskId, flushToDisk = true) { current ->
            current.copy(
                updatedAtMs = now,
                completedAtMs = null,
                status = AnalysisTaskStatus.QUEUED,
                config = cfg,
                progressFraction = 0f,
                progressStage = localizedCtx.getString(R.string.task_status_queued),
                errorMessage = null
            )
        } ?: return null

        _tasks.value = updatedList
        lastViewedTaskId = taskId
        AnalysisForegroundService.start(appContext)
        ensureWorkerRunning()
        return store.getTask(taskId)
    }

    fun cancelTask(taskId: String) {
        if (!initialized) return
        val now = System.currentTimeMillis()
        val localizedCtx = LocaleManager.localizedContext(appContext, LocaleManager.currentLanguage(AppLanguage.EN))
        var shouldCancelActiveJob = false

        synchronized(queueLock) {
            if (activeTaskId == taskId) {
                shouldCancelActiveJob = true
            }
        }

        val updated = store.update(taskId, flushToDisk = true) { current ->
            if (!current.status.isActive) current
            else current.copy(
                status = AnalysisTaskStatus.CANCELLED,
                updatedAtMs = now,
                progressStage = localizedCtx.getString(R.string.task_status_cancelled),
                errorMessage = null
            )
        }
        if (updated != null) {
            _tasks.value = updated
        }

        if (shouldCancelActiveJob) {
            synchronized(queueLock) {
                if (activeTaskId == taskId) {
                    activeRunJob?.cancel()
                }
            }
        }
    }

    fun cancelActiveTask() {
        if (!initialized) return
        val target = _tasks.value.firstOrNull { it.status == AnalysisTaskStatus.RUNNING }
            ?: _tasks.value.firstOrNull { it.status == AnalysisTaskStatus.QUEUED }
            ?: return
        cancelTask(target.id)
    }

    fun deleteTask(taskId: String) {
        if (!initialized) return
        val existing = store.getTask(taskId)
        if (existing?.status?.isActive == true) {
            cancelTask(taskId)
        }
        synchronized(rawCacheLock) {
            rawCache.remove(taskId)
        }
        if (lastViewedTaskId == taskId) {
            lastViewedTaskId = null
        }
        _tasks.value = store.deleteTask(taskId)
    }

    fun clearHistory() {
        if (!initialized) return
        val removedIds = _tasks.value.filter { it.status.isTerminal }.map { it.id }.toSet()
        synchronized(rawCacheLock) {
            removedIds.forEach { rawCache.remove(it) }
        }
        if (lastViewedTaskId in removedIds) {
            lastViewedTaskId = null
        }
        _tasks.value = store.clearTerminalTasks()
    }

    fun updateLanguageForTask(context: Context, taskId: String, newLanguage: AppLanguage) {
        ensureInitialized(context)
        val cached = synchronized(rawCacheLock) { rawCache[taskId] } ?: return
        val existing = store.getTask(taskId) ?: return
        if (existing.status != AnalysisTaskStatus.COMPLETED) return

        val newConfig = existing.config.copy(language = newLanguage)
        val updatedResult = PowerliftingAnalyzer.analyze(
            rawFrames = cached.rawFrames,
            videoWidth = cached.metadata.uprightWidth,
            videoHeight = cached.metadata.uprightHeight,
            config = newConfig,
            texts = AndroidTextProvider(appContext, newLanguage)
        )
        val updated = store.update(taskId, flushToDisk = true) { current ->
            current.copy(
                config = newConfig,
                summary = PersistedAnalysisSummary.from(updatedResult),
                updatedAtMs = System.currentTimeMillis()
            )
        }
        if (updated != null) {
            _tasks.value = updated
        }
    }

    private fun ensureWorkerRunning() {
        synchronized(queueLock) {
            if (workerJob?.isActive == true) return
            workerJob = scope.launch {
                runQueueLoop()
            }
        }
    }

    private suspend fun runQueueLoop() {
        while (true) {
            val nextTask = synchronized(queueLock) {
                store.listTasks()
                    .filter { it.status == AnalysisTaskStatus.QUEUED }
                    .minByOrNull { it.createdAtMs }
            } ?: break

            runSingleTask(nextTask)
        }
    }

    private suspend fun runSingleTask(initialTask: AnalysisTaskRecord) {
        val taskId = initialTask.id
        val localizedCtx = LocaleManager.localizedContext(appContext, initialTask.config.language)

        val inputFile = initialTask.inputFileOrNull()
        if (inputFile == null) {
            markFailed(taskId, localizedCtx.getString(R.string.error_input_video_missing))
            return
        }

        if (!ModelManager.isReady(appContext, initialTask.config.poseModel)) {
            markFailed(taskId, localizedCtx.getString(R.string.error_models_not_ready))
            return
        }

        // Promote to RUNNING
        val startNow = System.currentTimeMillis()
        val promoted = store.update(taskId, flushToDisk = true) { current ->
            if (current.status != AnalysisTaskStatus.QUEUED) current
            else current.copy(
                status = AnalysisTaskStatus.RUNNING,
                updatedAtMs = startNow,
                progressFraction = 0.01f,
                progressStage = localizedCtx.getString(R.string.stage_preparing),
                errorMessage = null
            )
        } ?: return
        _tasks.value = promoted

        val currentAfterPromote = store.getTask(taskId)
        if (currentAfterPromote?.status != AnalysisTaskStatus.RUNNING) {
            return
        }

        val outFile = File(store.exportsDir, "liftlens_${taskId}.mp4")
        var lastFlushedProgress = 0.01f
        var lastFlushedMs = startNow

        val job = scope.launch {
            try {
                val output = VideoAnalysisPipeline.run(
                    context = appContext,
                    inputUri = Uri.fromFile(inputFile),
                    config = initialTask.config,
                    outputFile = outFile,
                    onProgress = { progress ->
                        val now = System.currentTimeMillis()
                        val shouldFlush = abs(progress.fraction - lastFlushedProgress) >= PROGRESS_FLUSH_MIN_DELTA ||
                            (now - lastFlushedMs) >= PROGRESS_FLUSH_MIN_INTERVAL_MS
                        if (shouldFlush) {
                            lastFlushedProgress = progress.fraction
                            lastFlushedMs = now
                        }
                        val updatedList = store.update(taskId, flushToDisk = shouldFlush) { cur ->
                            if (cur.status != AnalysisTaskStatus.RUNNING) cur
                            else cur.copy(
                                updatedAtMs = now,
                                progressFraction = progress.fraction.coerceIn(0f, 1f),
                                progressStage = progress.stageTitle
                            )
                        }
                        if (updatedList != null) {
                            _tasks.value = updatedList
                        }
                    }
                )

                synchronized(rawCacheLock) {
                    rawCache[taskId] = CachedRawAnalysis(output.rawFrames, output.metadata)
                }

                val doneNow = System.currentTimeMillis()
                val completedList = store.update(taskId, flushToDisk = true) { cur ->
                    cur.copy(
                        status = AnalysisTaskStatus.COMPLETED,
                        updatedAtMs = doneNow,
                        completedAtMs = doneNow,
                        outputVideoPath = output.outputVideoFile.absolutePath,
                        progressFraction = 1f,
                        progressStage = localizedCtx.getString(R.string.stage_done),
                        errorMessage = null,
                        summary = PersistedAnalysisSummary.from(output.analysis)
                    )
                }
                if (completedList != null) {
                    _tasks.value = completedList
                }
            } catch (_: CancellationException) {
                runCatching { outFile.delete() }
                val cancelledNow = System.currentTimeMillis()
                val cancelledList = store.update(taskId, flushToDisk = true) { cur ->
                    if (cur.status == AnalysisTaskStatus.CANCELLED) cur
                    else cur.copy(
                        status = AnalysisTaskStatus.CANCELLED,
                        updatedAtMs = cancelledNow,
                        progressStage = localizedCtx.getString(R.string.task_status_cancelled),
                        errorMessage = null
                    )
                }
                if (cancelledList != null) {
                    _tasks.value = cancelledList
                }
            } catch (e: Exception) {
                runCatching { outFile.delete() }
                val errText = localizedCtx.getString(
                    R.string.error_analysis_prefix,
                    e.localizedMessage ?: e.javaClass.simpleName
                )
                markFailed(taskId, errText)
            }
        }

        synchronized(queueLock) {
            activeTaskId = taskId
            activeRunJob = job
        }

        try {
            job.join()
        } finally {
            synchronized(queueLock) {
                if (activeTaskId == taskId) {
                    activeTaskId = null
                    activeRunJob = null
                }
            }
        }
    }

    private fun markFailed(taskId: String, message: String) {
        val now = System.currentTimeMillis()
        val updated = store.update(taskId, flushToDisk = true) { cur ->
            cur.copy(
                status = AnalysisTaskStatus.FAILED,
                updatedAtMs = now,
                errorMessage = message
            )
        }
        if (updated != null) {
            _tasks.value = updated
        }
    }

    private fun ensurePersistentInputFile(source: File, taskId: String): File {
        if (store.isManagedInputFile(source) && source.exists() && source.length() > 0L) {
            // Rename unqueued draft file to stable task-owned input name if not referenced elsewhere
            if (source.name.startsWith("draft_") && !isInputReferencedByAnyTask(source.absolutePath)) {
                val target = File(store.inputsDir, "input_$taskId.mp4")
                if (source.renameTo(target)) {
                    return target
                }
            }
            return source
        }
        store.inputsDir.mkdirs()
        val target = File(store.inputsDir, "input_$taskId.mp4")
        source.copyTo(target, overwrite = true)
        return target
    }

    private fun replaceUnqueuedDraft(newDraftPath: String) {
        synchronized(queueLock) {
            val prev = currentUnqueuedDraftPath
            currentUnqueuedDraftPath = newDraftPath
            if (prev != null && prev != newDraftPath && !isInputReferencedByAnyTask(prev)) {
                runCatching { File(prev).delete() }
            }
        }
    }

    private fun isInputReferencedByAnyTask(path: String): Boolean =
        store.listTasks().any { it.inputVideoPath == path }

    private fun cleanupOrphanDrafts(tasks: List<AnalysisTaskRecord>) {
        val referenced = tasks.mapTo(HashSet()) { it.inputVideoPath }
        store.inputsDir.listFiles()?.forEach { f ->
            if (f.name.startsWith("draft_") && f.absolutePath !in referenced) {
                runCatching { f.delete() }
            }
        }
    }

    private fun resolveDisplayName(context: Context, uri: Uri): String? {
        if (uri.scheme == "file") {
            return uri.lastPathSegment?.takeIf { it.isNotBlank() && !it.startsWith("draft_") && !it.startsWith("input_") }
        }
        return runCatching {
            context.contentResolver.query(uri, arrayOf(OpenableColumns.DISPLAY_NAME), null, null, null)?.use { cursor ->
                val col = cursor.getColumnIndex(OpenableColumns.DISPLAY_NAME)
                if (col >= 0 && cursor.moveToFirst()) {
                    cursor.getString(col)?.takeIf { it.isNotBlank() }
                } else null
            }
        }.getOrNull()
    }
}
