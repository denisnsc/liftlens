package com.liftlens.app.vision

import android.content.Context
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.withContext
import java.io.File
import java.io.FileOutputStream
import java.net.HttpURLConnection
import java.net.URL
import java.security.MessageDigest
import kotlin.coroutines.coroutineContext

data class ModelSpec(
    val id: String,
    val displayName: String,
    val filename: String,
    val expectedSizeBytes: Long,
    val sha256: String
)

sealed interface ModelPackState {
    data object Checking : ModelPackState
    data object Ready : ModelPackState
    data class Downloading(
        val currentModelName: String,
        val currentModelIndex: Int,
        val totalModels: Int,
        val downloadedBytes: Long,
        val totalBytes: Long
    ) : ModelPackState {
        val fraction: Float
            get() = if (totalBytes > 0L) (downloadedBytes.toFloat() / totalBytes.toFloat()).coerceIn(0f, 1f) else 0f
    }
    data class Error(val message: String) : ModelPackState
}

/**
 * Manages the downloadable FP16 ONNX model pack (NOT bundled in the APK).
 *
 * Models are downloaded once on first launch into private app storage (`filesDir/models/`)
 * with resumable HTTP Range support, redirect handling, and SHA-256 verification. Once cached,
 * LiftLens runs 100% offline with zero network calls.
 *
 * Developer convenience: if valid model files are pre-pushed to `getExternalFilesDir("models")`
 * via ADB, [ModelManager] automatically imports/uses them without requiring network access.
 */
object ModelManager {

    const val DEFAULT_BASE_URL =
        "https://github.com/denisnsc/liftlens/releases/download/models-v2.0.0-fp16/"

    private const val PREFS_NAME = "liftlens_model_prefs"
    private const val KEY_CUSTOM_BASE_URL = "custom_model_base_url"
    private const val CONNECT_TIMEOUT_MS = 20_000
    private const val READ_TIMEOUT_MS = 30_000
    private const val MAX_REDIRECTS = 6

    val NLF_L_POSE = ModelSpec(
        id = "nlf_l_21pt",
        displayName = "NLF-L 3D Pose (FP16)",
        filename = "nlf_l_21pt_fp16.onnx",
        expectedSizeBytes = 236_585_184L,
        sha256 = "240d2d2fb1d493a4857f1db1ce5f80358d8d27ff1114b658f8e952a8a010b03d"
    )

    val BARBELL_PLATE = ModelSpec(
        id = "plate_320",
        displayName = "Barbell Plate Detector (FP16)",
        filename = "plate_320_fp16.onnx",
        expectedSizeBytes = 60_479_826L,
        sha256 = "487158bdfc0a104fb73b3d4c100a57e5b91d735ebb5c0a21b89e74e50c029edc"
    )

    val PERSON_DETECTOR = ModelSpec(
        id = "yolox_tiny_person",
        displayName = "Lifter Detector (FP16)",
        filename = "yolox_tiny_person_fp16.onnx",
        expectedSizeBytes = 10_210_724L,
        sha256 = "dbb2b4ede5fbc151419b572e6d2ae697aeb99847f31daf90a4c3034bf3464454"
    )

    /** Order downloads smallest detectors first so progress feels immediately responsive. */
    val REQUIRED_MODELS: List<ModelSpec> = listOf(
        PERSON_DETECTOR,
        BARBELL_PLATE,
        NLF_L_POSE
    )

    val TOTAL_PACK_BYTES: Long = REQUIRED_MODELS.sumOf { it.expectedSizeBytes }

    fun modelsDir(context: Context): File = File(context.filesDir, "models").apply { mkdirs() }

    fun getBaseUrl(context: Context): String {
        val prefs = context.getSharedPreferences(PREFS_NAME, Context.MODE_PRIVATE)
        val raw = prefs.getString(KEY_CUSTOM_BASE_URL, null)?.trim().orEmpty()
        val chosen = if (raw.isNotEmpty()) raw else DEFAULT_BASE_URL
        return if (chosen.endsWith("/")) chosen else "$chosen/"
    }

    fun setCustomBaseUrl(context: Context, url: String?) {
        val prefs = context.getSharedPreferences(PREFS_NAME, Context.MODE_PRIVATE)
        if (url.isNullOrBlank()) {
            prefs.edit().remove(KEY_CUSTOM_BASE_URL).apply()
        } else {
            prefs.edit().putString(KEY_CUSTOM_BASE_URL, url.trim()).apply()
        }
    }

    /**
     * Resolves a locally cached model file (checking private `filesDir/models` first,
     * then optional sideloaded `getExternalFilesDir("models")`).
     */
    fun resolveModelFile(context: Context, spec: ModelSpec): File? {
        val internal = File(modelsDir(context), spec.filename)
        if (isValidCachedFile(internal, spec)) return internal

        val externalDir = context.getExternalFilesDir("models")
        if (externalDir != null) {
            val external = File(externalDir, spec.filename)
            if (isValidCachedFile(external, spec)) return external
        }
        return null
    }

    fun isReady(context: Context): Boolean = REQUIRED_MODELS.all { resolveModelFile(context, it) != null }

    fun isValidCachedFile(file: File, spec: ModelSpec): Boolean {
        if (!file.exists() || !file.isFile) return false
        return file.length() == spec.expectedSizeBytes
    }

    /**
     * Ensures all required FP16 ONNX models are downloaded and verified on disk.
     * Supports resumable downloads (`Range` header) and atomic rename on SHA-256 verification.
     */
    suspend fun ensureModelsDownloaded(
        context: Context,
        onState: (ModelPackState) -> Unit
    ): Boolean = withContext(Dispatchers.IO) {
        if (isReady(context)) {
            onState(ModelPackState.Ready)
            return@withContext true
        }

        val dir = modelsDir(context)
        val baseUrl = getBaseUrl(context)
        var completedPriorBytes = 0L

        // Pre-count already-present models so progress bar starts accurately
        val pending = mutableListOf<ModelSpec>()
        for (spec in REQUIRED_MODELS) {
            if (resolveModelFile(context, spec) != null) {
                completedPriorBytes += spec.expectedSizeBytes
            } else {
                pending += spec
            }
        }

        try {
            val totalModels = REQUIRED_MODELS.size
            var modelIdx = totalModels - pending.size

            for (spec in pending) {
                coroutineContext.ensureActive()
                modelIdx++
                val dstFile = File(dir, spec.filename)
                val partFile = File(dir, "${spec.filename}.part")

                val existingPartBytes = if (partFile.exists() && partFile.length() < spec.expectedSizeBytes) {
                    partFile.length()
                } else {
                    if (partFile.exists()) partFile.delete()
                    0L
                }

                onState(
                    ModelPackState.Downloading(
                        currentModelName = spec.displayName,
                        currentModelIndex = modelIdx,
                        totalModels = totalModels,
                        downloadedBytes = completedPriorBytes + existingPartBytes,
                        totalBytes = TOTAL_PACK_BYTES
                    )
                )

                val url = "$baseUrl${spec.filename}"
                downloadWithResume(
                    urlString = url,
                    partFile = partFile,
                    resumeFrom = existingPartBytes,
                    onBytesProgress = { fileBytes ->
                        onState(
                            ModelPackState.Downloading(
                                currentModelName = spec.displayName,
                                currentModelIndex = modelIdx,
                                totalModels = totalModels,
                                downloadedBytes = (completedPriorBytes + fileBytes).coerceAtMost(TOTAL_PACK_BYTES),
                                totalBytes = TOTAL_PACK_BYTES
                            )
                        )
                    }
                )

                // Verify exact byte size & SHA-256 checksum
                if (partFile.length() != spec.expectedSizeBytes) {
                    val got = partFile.length()
                    partFile.delete()
                    error("Size mismatch for ${spec.filename}: expected ${spec.expectedSizeBytes} B, got $got B")
                }
                val actualSha = computeSha256(partFile)
                if (!actualSha.equals(spec.sha256, ignoreCase = true)) {
                    partFile.delete()
                    error("SHA-256 verification failed for ${spec.filename}")
                }

                if (dstFile.exists()) dstFile.delete()
                if (!partFile.renameTo(dstFile)) {
                    partFile.copyTo(dstFile, overwrite = true)
                    partFile.delete()
                }
                completedPriorBytes += spec.expectedSizeBytes
            }

            onState(ModelPackState.Ready)
            true
        } catch (ce: kotlinx.coroutines.CancellationException) {
            throw ce
        } catch (e: Exception) {
            onState(ModelPackState.Error(e.localizedMessage ?: e.javaClass.simpleName))
            false
        }
    }

    private suspend fun downloadWithResume(
        urlString: String,
        partFile: File,
        resumeFrom: Long,
        onBytesProgress: (Long) -> Unit
    ) {
        var currentUrl = urlString
        var redirects = 0
        var conn: HttpURLConnection? = null

        try {
            while (true) {
                coroutineContext.ensureActive()
                val connection = (URL(currentUrl).openConnection() as HttpURLConnection).apply {
                    connectTimeout = CONNECT_TIMEOUT_MS
                    readTimeout = READ_TIMEOUT_MS
                    instanceFollowRedirects = false
                    setRequestProperty("User-Agent", "LiftLens-Android/2.0")
                    if (resumeFrom > 0L) {
                        setRequestProperty("Range", "bytes=$resumeFrom-")
                    }
                }
                conn = connection
                val code = connection.responseCode
                if (code in listOf(301, 302, 303, 307, 308)) {
                    val loc = connection.getHeaderField("Location")
                        ?: error("HTTP $code redirect without Location header")
                    connection.disconnect()
                    currentUrl = URL(URL(currentUrl), loc).toString()
                    redirects++
                    if (redirects > MAX_REDIRECTS) error("Too many HTTP redirects")
                    continue
                }

                val isPartial = (code == HttpURLConnection.HTTP_PARTIAL && resumeFrom > 0L)
                if (code != HttpURLConnection.HTTP_OK && !isPartial) {
                    error("HTTP $code downloading ${partFile.nameWithoutExtension}")
                }

                var written = if (isPartial) resumeFrom else 0L
                val buf = ByteArray(64 * 1024)
                var lastEmitBytes = written

                connection.inputStream.use { input ->
                    FileOutputStream(partFile, isPartial).use { output ->
                        while (true) {
                            coroutineContext.ensureActive()
                            val n = input.read(buf)
                            if (n < 0) break
                            output.write(buf, 0, n)
                            written += n
                            if (written - lastEmitBytes >= 256 * 1024L) {
                                lastEmitBytes = written
                                onBytesProgress(written)
                            }
                        }
                        output.flush()
                    }
                }
                onBytesProgress(written)
                break
            }
        } finally {
            conn?.disconnect()
        }
    }

    private fun computeSha256(file: File): String {
        val md = MessageDigest.getInstance("SHA-256")
        val buf = ByteArray(128 * 1024)
        file.inputStream().use { input ->
            while (true) {
                val n = input.read(buf)
                if (n < 0) break
                md.update(buf, 0, n)
            }
        }
        return md.digest().joinToString("") { "%02x".format(it) }
    }
}
