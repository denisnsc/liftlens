package com.liftlens.app.vision

import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import android.content.Context
import android.system.Os
import android.util.Log
import com.liftlens.app.domain.model.AcceleratorPreference
import java.io.File

enum class ActiveAccelerator(val shortLabel: String) {
    QNN_NPU("Hexagon NPU"),
    QNN_GPU("Adreno GPU"),
    CPU_XNNPACK("CPU XNNPACK")
}

data class ManagedOrtSession(
    val session: OrtSession,
    val accelerator: ActiveAccelerator
)

/**
 * Creates hardware-accelerated ONNX Runtime sessions targeting Qualcomm Snapdragon NPU / GPU
 * (via `onnxruntime-android-qnn`, including Snapdragon 8 Elite Hexagon v79 HTP & Adreno 830 GPU
 * on Galaxy S25 Ultra), with safe automatic fallback to multi-threaded XNNPACK CPU on any device.
 *
 * Also caches compiled QNN HTP context binaries (`*.qnn_ctx.onnx`) in `cacheDir/qnn_cache/`
 * so subsequent analyses skip graph compilation and launch near-instantly.
 */
object OrtSessionFactory {

    private const val TAG = "OrtSessionFactory"
    private const val CACHE_VERSION = "qnn_v1243_v1"

    @Volatile
    private var dspEnvInitialized = false

    private fun ensureDspLibraryPath(context: Context) {
        if (dspEnvInitialized) return
        synchronized(this) {
            if (dspEnvInitialized) return
            val nativeDir = context.applicationInfo.nativeLibraryDir
            val dspPaths = listOf(
                nativeDir,
                "/vendor/lib/rfsa/adsp",
                "/vendor/dsp/cdsp",
                "/system/lib/rfsa/adsp",
                "/system/vendor/lib/rfsa/adsp",
                "/dsp"
            ).distinct().joinToString(";")
            runCatching {
                Os.setenv("ADSP_LIBRARY_PATH", dspPaths, true)
                Os.setenv("LD_LIBRARY_PATH", "$nativeDir:/vendor/lib64:/system/lib64", false)
                Log.i(TAG, "Configured ADSP_LIBRARY_PATH=$dspPaths")
            }.onFailure { e ->
                Log.w(TAG, "Failed to set ADSP_LIBRARY_PATH: ${e.message}")
            }
            dspEnvInitialized = true
        }
    }

    fun hasQnnHtpLibrary(context: Context): Boolean {
        val dir = context.applicationInfo.nativeLibraryDir ?: return false
        return File(dir, "libQnnHtp.so").exists()
    }

    fun hasQnnGpuLibrary(context: Context): Boolean {
        val dir = context.applicationInfo.nativeLibraryDir ?: return false
        return File(dir, "libQnnGpu.so").exists()
    }

    /**
     * Opens an [OrtSession] for [modelFile] using the best available backend matching [preference].
     *
     * @param allowQnn Set false for dynamic-shape models (e.g. YOLOX NMS) that should stay on XNNPACK CPU.
     * @param cacheKey Stable identifier used for compiled QNN HTP context binary caching.
     */
    fun createSession(
        context: Context,
        env: OrtEnvironment,
        modelFile: File,
        preference: AcceleratorPreference,
        allowQnn: Boolean = true,
        cacheKey: String = modelFile.nameWithoutExtension
    ): ManagedOrtSession {
        val threads = Runtime.getRuntime().availableProcessors().coerceIn(2, 6)

        if (allowQnn && preference != AcceleratorPreference.CPU) {
            ensureDspLibraryPath(context)
            val nativeDir = context.applicationInfo.nativeLibraryDir

            val tryOrder = when (preference) {
                AcceleratorPreference.AUTO -> listOf(ActiveAccelerator.QNN_NPU, ActiveAccelerator.QNN_GPU)
                AcceleratorPreference.NPU -> listOf(ActiveAccelerator.QNN_NPU)
                AcceleratorPreference.GPU -> listOf(ActiveAccelerator.QNN_GPU)
                AcceleratorPreference.CPU -> emptyList()
            }

            for (candidate in tryOrder) {
                val created = when (candidate) {
                    ActiveAccelerator.QNN_NPU -> tryCreateQnnHtpSession(context, env, modelFile, nativeDir, threads, cacheKey)
                    ActiveAccelerator.QNN_GPU -> tryCreateQnnGpuSession(env, modelFile, nativeDir, threads)
                    ActiveAccelerator.CPU_XNNPACK -> null
                }
                if (created != null) {
                    Log.i(TAG, "Loaded ${modelFile.name} on ${candidate.shortLabel}")
                    return ManagedOrtSession(created, candidate)
                }
            }
        }

        // Universal fast CPU fallback (XNNPACK)
        val cpuSession = OrtSession.SessionOptions().apply {
            setIntraOpNumThreads(threads)
            setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
            runCatching { addXnnpack(emptyMap()) }
        }.use { opts ->
            env.createSession(modelFile.absolutePath, opts)
        }
        Log.i(TAG, "Loaded ${modelFile.name} on CPU XNNPACK")
        return ManagedOrtSession(cpuSession, ActiveAccelerator.CPU_XNNPACK)
    }

    private fun tryCreateQnnHtpSession(
        context: Context,
        env: OrtEnvironment,
        modelFile: File,
        nativeDir: String?,
        threads: Int,
        cacheKey: String
    ): OrtSession? {
        if (nativeDir == null) return null
        val htpLib = File(nativeDir, "libQnnHtp.so")
        if (!htpLib.exists()) return null

        val cacheDir = File(context.cacheDir, "qnn_cache/$CACHE_VERSION").apply { mkdirs() }
        val ctxFile = File(cacheDir, "${cacheKey}_${modelFile.length()}.ctx.onnx")

        val qnnOpts = mapOf(
            "backend_path" to htpLib.absolutePath,
            "htp_performance_mode" to "burst",
            "enable_htp_fp16_precision" to "1",
            "htp_graph_finalization_optimization_mode" to "2",
            "qnn_context_priority" to "high"
        )

        // 1. Try loading pre-compiled QNN context binary if cached from a previous run (~instant start)
        if (ctxFile.exists() && ctxFile.length() > 1024L) {
            val fromCache = runCatching {
                OrtSession.SessionOptions().apply {
                    setIntraOpNumThreads(threads)
                    setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
                    addQnn(qnnOpts)
                }.use { opts ->
                    env.createSession(ctxFile.absolutePath, opts)
                }
            }.onFailure { e ->
                Log.w(TAG, "QNN context cache invalid for $cacheKey, rebuilding: ${e.message}")
                ctxFile.delete()
            }.getOrNull()
            if (fromCache != null) return fromCache
        }

        // 2. Compile for Hexagon HTP FP16 and save compiled context binary for future runs
        val compiledWithCache = runCatching {
            val tmpCtx = File(cacheDir, "${cacheKey}_${modelFile.length()}.ctx.tmp.onnx")
            if (tmpCtx.exists()) tmpCtx.delete()
            val session = OrtSession.SessionOptions().apply {
                setIntraOpNumThreads(threads)
                setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
                addConfigEntry("ep.context_enable", "1")
                addConfigEntry("ep.context_file_path", tmpCtx.absolutePath)
                addConfigEntry("ep.context_embed_mode", "1")
                addQnn(qnnOpts)
            }.use { opts ->
                env.createSession(modelFile.absolutePath, opts)
            }
            if (tmpCtx.exists() && tmpCtx.length() > 1024L) {
                tmpCtx.renameTo(ctxFile)
            }
            session
        }.onFailure { e ->
            Log.w(TAG, "QNN HTP (with context cache) failed for ${modelFile.name}: ${e.message}")
        }.getOrNull()
        if (compiledWithCache != null) return compiledWithCache

        // 3. Direct QNN HTP without context caching (in case context dump is unsupported for a graph)
        return runCatching {
            OrtSession.SessionOptions().apply {
                setIntraOpNumThreads(threads)
                setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
                addQnn(qnnOpts)
            }.use { opts ->
                env.createSession(modelFile.absolutePath, opts)
            }
        }.onFailure { e ->
            Log.w(TAG, "QNN HTP direct init failed for ${modelFile.name}: ${e.message}")
        }.getOrNull()
    }

    private fun tryCreateQnnGpuSession(
        env: OrtEnvironment,
        modelFile: File,
        nativeDir: String?,
        threads: Int
    ): OrtSession? {
        if (nativeDir == null) return null
        val gpuLib = File(nativeDir, "libQnnGpu.so")
        if (!gpuLib.exists()) return null

        return runCatching {
            OrtSession.SessionOptions().apply {
                setIntraOpNumThreads(threads)
                setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
                addQnn(
                    mapOf(
                        "backend_path" to gpuLib.absolutePath
                    )
                )
            }.use { opts ->
                env.createSession(modelFile.absolutePath, opts)
            }
        }.onFailure { e ->
            Log.w(TAG, "QNN GPU init failed for ${modelFile.name}: ${e.message}")
        }.getOrNull()
    }
}
