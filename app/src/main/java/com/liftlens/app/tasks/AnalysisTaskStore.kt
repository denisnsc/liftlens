package com.liftlens.app.tasks

import java.io.File

/**
 * Thread-safe, crash-resilient persistent store for all LiftLens analysis tasks.
 *
 * - Stores metadata & summaries atomically in `<baseDir>/tasks/tasks.json` (write `.tmp` -> rename).
 * - Stores persistent source video copies in `<baseDir>/task_inputs/` so OS cache eviction never
 *   breaks queued, interrupted, or completed tasks.
 * - Stores annotated exports in `<baseDir>/exports/` (compatible with `FileProvider` `file_paths.xml`).
 * - Recovers any `RUNNING`/`QUEUED` tasks left behind after a hard OS kill by marking them
 *   `INTERRUPTED` (preserving their last recorded progress % so the user can see and retry them).
 */
class AnalysisTaskStore(
    baseDir: File,
    private val maxRetainedTerminalTasks: Int = DEFAULT_MAX_RETAINED_TERMINAL_TASKS
) {
    val tasksDir: File = File(baseDir, "tasks").apply { mkdirs() }
    val inputsDir: File = File(baseDir, "task_inputs").apply { mkdirs() }
    val exportsDir: File = File(baseDir, "exports").apply { mkdirs() }

    private val tasksFile: File = File(tasksDir, "tasks.json")
    private val lock = Any()
    private val records = LinkedHashMap<String, AnalysisTaskRecord>()

    /**
     * Loads persisted tasks from disk and marks any leftover in-flight tasks from a previous
     * process lifetime as [AnalysisTaskStatus.INTERRUPTED].
     */
    fun loadAndRecoverInterrupted(nowMs: Long = System.currentTimeMillis()): List<AnalysisTaskRecord> = synchronized(lock) {
        records.clear()
        val loaded = readFromDisk()
        var mutated = false
        val recovered = loaded.map { task ->
            if (task.status.isActive) {
                mutated = true
                task.copy(
                    status = AnalysisTaskStatus.INTERRUPTED,
                    updatedAtMs = nowMs
                )
            } else {
                task
            }
        }
        recovered.sortedByDescending { it.createdAtMs }.forEach { records[it.id] = it }
        if (mutated) {
            writeToDiskLocked()
        }
        snapshotLocked()
    }

    fun listTasks(): List<AnalysisTaskRecord> = synchronized(lock) {
        snapshotLocked()
    }

    fun getTask(taskId: String): AnalysisTaskRecord? = synchronized(lock) {
        records[taskId]
    }

    fun upsert(task: AnalysisTaskRecord, flushToDisk: Boolean = true): List<AnalysisTaskRecord> = synchronized(lock) {
        records[task.id] = task
        pruneTerminalTasksLocked()
        if (flushToDisk) {
            writeToDiskLocked()
        }
        snapshotLocked()
    }

    fun update(
        taskId: String,
        flushToDisk: Boolean = true,
        transform: (AnalysisTaskRecord) -> AnalysisTaskRecord
    ): List<AnalysisTaskRecord>? = synchronized(lock) {
        val current = records[taskId] ?: return null
        records[taskId] = transform(current)
        pruneTerminalTasksLocked()
        if (flushToDisk) {
            writeToDiskLocked()
        }
        snapshotLocked()
    }

    fun deleteTask(taskId: String): List<AnalysisTaskRecord> = synchronized(lock) {
        val removed = records.remove(taskId)
        if (removed != null) {
            cleanupUnreferencedFilesLocked(listOf(removed))
            writeToDiskLocked()
        }
        snapshotLocked()
    }

    fun clearTerminalTasks(): List<AnalysisTaskRecord> = synchronized(lock) {
        val toRemove = records.values.filter { it.status.isTerminal }
        if (toRemove.isNotEmpty()) {
            toRemove.forEach { records.remove(it.id) }
            cleanupUnreferencedFilesLocked(toRemove)
            writeToDiskLocked()
        }
        snapshotLocked()
    }

    fun isManagedInputFile(file: File): Boolean {
        val canonicalParent = runCatching { inputsDir.canonicalPath }.getOrDefault(inputsDir.absolutePath)
        val canonicalFile = runCatching { file.canonicalPath }.getOrDefault(file.absolutePath)
        return canonicalFile.startsWith(canonicalParent + File.separator)
    }

    private fun pruneTerminalTasksLocked() {
        val terminal = records.values
            .filter { it.status.isTerminal }
            .sortedByDescending { it.createdAtMs }
        if (terminal.size <= maxRetainedTerminalTasks) return
        val toEvict = terminal.drop(maxRetainedTerminalTasks)
        toEvict.forEach { records.remove(it.id) }
        cleanupUnreferencedFilesLocked(toEvict)
    }

    private fun cleanupUnreferencedFilesLocked(removedTasks: List<AnalysisTaskRecord>) {
        val referencedInputs = records.values.mapTo(HashSet()) { it.inputVideoPath }
        val referencedOutputs = records.values.mapNotNullTo(HashSet()) { it.outputVideoPath }

        for (task in removedTasks) {
            val outPath = task.outputVideoPath
            if (!outPath.isNullOrBlank() && outPath !in referencedOutputs) {
                runCatching { File(outPath).delete() }
            }
            val inPath = task.inputVideoPath
            if (inPath.isNotBlank() && inPath !in referencedInputs) {
                val f = File(inPath)
                if (isManagedInputFile(f)) {
                    runCatching { f.delete() }
                }
            }
        }
    }

    private fun snapshotLocked(): List<AnalysisTaskRecord> =
        records.values.sortedWith(
            compareByDescending<AnalysisTaskRecord> { it.status == AnalysisTaskStatus.RUNNING }
                .thenByDescending { it.status == AnalysisTaskStatus.QUEUED }
                .thenByDescending { it.createdAtMs }
        )

    private fun readFromDisk(): List<AnalysisTaskRecord> {
        if (!tasksFile.exists()) return emptyList()
        return runCatching {
            val raw = tasksFile.readText(Charsets.UTF_8)
            AnalysisTaskJsonCodec.decodeTaskList(raw)
        }.getOrElse { emptyList() }
    }

    private fun writeToDiskLocked() {
        tasksDir.mkdirs()
        val payload = AnalysisTaskJsonCodec.encodeTaskList(records.values.sortedByDescending { it.createdAtMs })
        val tmp = File(tasksDir, "tasks.json.tmp")
        tmp.writeText(payload, Charsets.UTF_8)
        if (!tmp.renameTo(tasksFile)) {
            // Fallback on platforms where renameTo does not replace an existing file (e.g., Windows JVM tests)
            tasksFile.writeText(payload, Charsets.UTF_8)
            tmp.delete()
        }
    }

    companion object {
        const val DEFAULT_MAX_RETAINED_TERMINAL_TASKS = 30
    }
}
