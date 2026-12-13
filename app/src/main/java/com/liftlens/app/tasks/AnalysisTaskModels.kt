package com.liftlens.app.tasks

import com.liftlens.app.domain.model.AcceleratorPreference
import com.liftlens.app.domain.model.AnalysisConfig
import com.liftlens.app.domain.model.AppLanguage
import com.liftlens.app.domain.model.BodySide
import com.liftlens.app.domain.model.CameraView
import com.liftlens.app.domain.model.LiftType
import com.liftlens.app.domain.model.PoseModelTier
import com.liftlens.app.domain.model.RepMetrics
import com.liftlens.app.domain.model.SetAnalysisResult
import com.liftlens.app.domain.model.Verdict
import java.io.File

enum class AnalysisTaskStatus {
    QUEUED,
    RUNNING,
    COMPLETED,
    FAILED,
    CANCELLED,
    INTERRUPTED;

    val isActive: Boolean
        get() = this == QUEUED || this == RUNNING

    val isTerminal: Boolean
        get() = !isActive
}

/**
 * Lightweight, disk-persistable summary of a completed [SetAnalysisResult].
 * Stores everything needed to reopen the full Result Dashboard (player, per-rep seek cards,
 * verdict, issues/highlights, Telegram share report) across app restarts without serializing
 * tens of thousands of per-frame pose arrays.
 */
data class PersistedAnalysisSummary(
    val detectedLift: LiftType,
    val facingRight: Boolean,
    val activeSide: BodySide,
    val cameraView: CameraView,
    val videoWidth: Int,
    val videoHeight: Int,
    val durationSec: Float,
    val cmPerNormY: Float,
    val overallVerdict: Verdict,
    val reportText: String,
    val used3DMetrics: Boolean,
    val reps: List<RepMetrics>
) {
    fun toSetAnalysisResult(): SetAnalysisResult = SetAnalysisResult(
        detectedLift = detectedLift,
        facingRight = facingRight,
        activeSide = activeSide,
        cameraView = cameraView,
        videoWidth = videoWidth,
        videoHeight = videoHeight,
        durationSec = durationSec,
        cmPerNormY = cmPerNormY,
        frames = emptyList(),
        reps = reps,
        overallVerdict = overallVerdict,
        reportText = reportText,
        used3DMetrics = used3DMetrics
    )

    companion object {
        fun from(result: SetAnalysisResult): PersistedAnalysisSummary = PersistedAnalysisSummary(
            detectedLift = result.detectedLift,
            facingRight = result.facingRight,
            activeSide = result.activeSide,
            cameraView = result.cameraView,
            videoWidth = result.videoWidth,
            videoHeight = result.videoHeight,
            durationSec = result.durationSec,
            cmPerNormY = result.cmPerNormY,
            overallVerdict = result.overallVerdict,
            reportText = result.reportText,
            used3DMetrics = result.used3DMetrics,
            reps = result.reps
        )
    }
}

/**
 * Full persistent record of a single video analysis task (queued, active, completed, failed,
 * cancelled, or interrupted by an OS kill).
 */
data class AnalysisTaskRecord(
    val id: String,
    val createdAtMs: Long,
    val updatedAtMs: Long,
    val completedAtMs: Long? = null,
    val status: AnalysisTaskStatus,
    val sourceLabel: String,
    val fromExternalShare: Boolean = false,
    val inputVideoPath: String,
    val outputVideoPath: String? = null,
    val config: AnalysisConfig = AnalysisConfig(),
    val progressFraction: Float = 0f,
    val progressStage: String = "",
    val errorMessage: String? = null,
    val summary: PersistedAnalysisSummary? = null
) {
    fun inputFileOrNull(): File? =
        inputVideoPath.takeIf { it.isNotBlank() }?.let(::File)?.takeIf { it.exists() && it.length() > 0L }

    fun outputFileOrNull(): File? =
        outputVideoPath?.takeIf { it.isNotBlank() }?.let(::File)?.takeIf { it.exists() && it.length() > 0L }

    val effectiveLift: LiftType
        get() = summary?.detectedLift ?: config.selectedLift
}

internal object AnalysisTaskJsonCodec {

    private const val SCHEMA_VERSION = 1

    fun encodeTaskList(tasks: List<AnalysisTaskRecord>): String {
        val root = linkedMapOf<String, Any?>(
            "schemaVersion" to SCHEMA_VERSION,
            "tasks" to tasks.map { encodeTask(it) }
        )
        return SimpleJson.stringify(root)
    }

    fun decodeTaskList(json: String): List<AnalysisTaskRecord> {
        if (json.isBlank()) return emptyList()
        val parsed = SimpleJson.parse(json) as? Map<*, *> ?: return emptyList()
        val rawTasks = parsed["tasks"] as? List<*> ?: return emptyList()
        return rawTasks.mapNotNull { item ->
            val map = item as? Map<*, *> ?: return@mapNotNull null
            runCatching { decodeTask(map) }.getOrNull()
        }
    }

    private fun encodeTask(task: AnalysisTaskRecord): Map<String, Any?> = linkedMapOf(
        "id" to task.id,
        "createdAtMs" to task.createdAtMs,
        "updatedAtMs" to task.updatedAtMs,
        "completedAtMs" to task.completedAtMs,
        "status" to task.status.name,
        "sourceLabel" to task.sourceLabel,
        "fromExternalShare" to task.fromExternalShare,
        "inputVideoPath" to task.inputVideoPath,
        "outputVideoPath" to task.outputVideoPath,
        "config" to encodeConfig(task.config),
        "progressFraction" to task.progressFraction,
        "progressStage" to task.progressStage,
        "errorMessage" to task.errorMessage,
        "summary" to task.summary?.let { encodeSummary(it) }
    )

    private fun decodeTask(m: Map<*, *>): AnalysisTaskRecord {
        val id = m.str("id") ?: error("Missing task id")
        return AnalysisTaskRecord(
            id = id,
            createdAtMs = m.long("createdAtMs", 0L),
            updatedAtMs = m.long("updatedAtMs", m.long("createdAtMs", 0L)),
            completedAtMs = m.longOrNull("completedAtMs"),
            status = enumOrDefault(m.str("status"), AnalysisTaskStatus.FAILED),
            sourceLabel = m.str("sourceLabel") ?: "",
            fromExternalShare = m.bool("fromExternalShare", false),
            inputVideoPath = m.str("inputVideoPath") ?: "",
            outputVideoPath = m.str("outputVideoPath"),
            config = (m["config"] as? Map<*, *>)?.let { decodeConfig(it) } ?: AnalysisConfig(),
            progressFraction = m.float("progressFraction", 0f).coerceIn(0f, 1f),
            progressStage = m.str("progressStage") ?: "",
            errorMessage = m.str("errorMessage"),
            summary = (m["summary"] as? Map<*, *>)?.let { decodeSummary(it) }
        )
    }

    private fun encodeConfig(c: AnalysisConfig): Map<String, Any?> = linkedMapOf(
        "selectedLift" to c.selectedLift.name,
        "language" to c.language.name,
        "poseModel" to c.poseModel.name,
        "accelerator" to c.accelerator.name,
        "lifterHeightCm" to c.lifterHeightCm,
        "strictIpfJudgeMode" to c.strictIpfJudgeMode,
        "drawSkeleton" to c.drawSkeleton,
        "drawBarPath" to c.drawBarPath,
        "drawAngles" to c.drawAngles,
        "chatFriendlyStyle" to c.chatFriendlyStyle
    )

    private fun decodeConfig(m: Map<*, *>): AnalysisConfig = AnalysisConfig(
        selectedLift = enumOrDefault(m.str("selectedLift"), LiftType.AUTO),
        language = enumOrDefault(m.str("language"), AppLanguage.EN),
        poseModel = enumOrDefault(m.str("poseModel"), PoseModelTier.FAST_3D),
        accelerator = enumOrDefault(m.str("accelerator"), AcceleratorPreference.AUTO),
        lifterHeightCm = m.float("lifterHeightCm", 175f),
        strictIpfJudgeMode = m.bool("strictIpfJudgeMode", true),
        drawSkeleton = m.bool("drawSkeleton", true),
        drawBarPath = m.bool("drawBarPath", true),
        drawAngles = m.bool("drawAngles", true),
        chatFriendlyStyle = m.bool("chatFriendlyStyle", true)
    )

    private fun encodeSummary(s: PersistedAnalysisSummary): Map<String, Any?> = linkedMapOf(
        "detectedLift" to s.detectedLift.name,
        "facingRight" to s.facingRight,
        "activeSide" to s.activeSide.name,
        "cameraView" to s.cameraView.name,
        "videoWidth" to s.videoWidth,
        "videoHeight" to s.videoHeight,
        "durationSec" to s.durationSec,
        "cmPerNormY" to s.cmPerNormY,
        "overallVerdict" to s.overallVerdict.name,
        "reportText" to s.reportText,
        "used3DMetrics" to s.used3DMetrics,
        "reps" to s.reps.map { encodeRep(it) }
    )

    private fun decodeSummary(m: Map<*, *>): PersistedAnalysisSummary {
        val repsRaw = m["reps"] as? List<*> ?: emptyList<Any?>()
        val reps = repsRaw.mapNotNull { (it as? Map<*, *>)?.let(::decodeRep) }
        return PersistedAnalysisSummary(
            detectedLift = enumOrDefault(m.str("detectedLift"), LiftType.AUTO),
            facingRight = m.bool("facingRight", true),
            activeSide = enumOrDefault(m.str("activeSide"), BodySide.RIGHT),
            cameraView = enumOrDefault(m.str("cameraView"), CameraView.PROFILE),
            videoWidth = m.int("videoWidth", 720),
            videoHeight = m.int("videoHeight", 1280),
            durationSec = m.float("durationSec", 0f),
            cmPerNormY = m.float("cmPerNormY", 175f),
            overallVerdict = enumOrDefault(m.str("overallVerdict"), Verdict.INSUFFICIENT_DATA),
            reportText = m.str("reportText") ?: "",
            used3DMetrics = m.bool("used3DMetrics", false),
            reps = reps
        )
    }

    private fun encodeRep(r: RepMetrics): Map<String, Any?> = linkedMapOf(
        "repNumber" to r.repNumber,
        "startFrameIdx" to r.startFrameIdx,
        "turnaroundFrameIdx" to r.turnaroundFrameIdx,
        "endFrameIdx" to r.endFrameIdx,
        "startTimeSec" to r.startTimeSec,
        "endTimeSec" to r.endTimeSec,
        "eccentricDurationSec" to r.eccentricDurationSec,
        "pauseDurationSec" to r.pauseDurationSec,
        "concentricDurationSec" to r.concentricDurationSec,
        "peakConcentricVelocityMps" to r.peakConcentricVelocityMps,
        "meanConcentricVelocityMps" to r.meanConcentricVelocityMps,
        "romCm" to r.romCm,
        "maxForwardDriftCm" to r.maxForwardDriftCm,
        "maxBackwardDriftCm" to r.maxBackwardDriftCm,
        "totalHorizontalDriftCm" to r.totalHorizontalDriftCm,
        "squatDepthDeg" to r.squatDepthDeg,
        "squatIpfSurfaceDepthCm" to r.squatIpfSurfaceDepthCm,
        "maxTorsoLeanDeg" to r.maxTorsoLeanDeg,
        "minKneeAngleDeg" to r.minKneeAngleDeg,
        "hipRiseBeforeShoulders" to r.hipRiseBeforeShoulders,
        "squatHipShiftCm" to r.squatHipShiftCm,
        "benchPauseSec" to r.benchPauseSec,
        "minElbowAngleDeg" to r.minElbowAngleDeg,
        "forearmDeviationDeg" to r.forearmDeviationDeg,
        "lockoutElbowAngleDeg" to r.lockoutElbowAngleDeg,
        "jCurveTowardHeadCm" to r.jCurveTowardHeadCm,
        "startBackAngleDeg" to r.startBackAngleDeg,
        "lockoutHipAngleDeg" to r.lockoutHipAngleDeg,
        "lockoutKneeAngleDeg" to r.lockoutKneeAngleDeg,
        "hipsShotUpEarly" to r.hipsShotUpEarly,
        "hitchingDetected" to r.hitchingDetected,
        "verdict" to r.verdict.name,
        "issues" to r.issues,
        "highlights" to r.highlights,
        "used3DMetrics" to r.used3DMetrics,
        "occludedWarning" to r.occludedWarning
    )

    private fun decodeRep(m: Map<*, *>): RepMetrics = RepMetrics(
        repNumber = m.int("repNumber", 1),
        startFrameIdx = m.int("startFrameIdx", 0),
        turnaroundFrameIdx = m.int("turnaroundFrameIdx", 0),
        endFrameIdx = m.int("endFrameIdx", 0),
        startTimeSec = m.float("startTimeSec", 0f),
        endTimeSec = m.float("endTimeSec", 0f),
        eccentricDurationSec = m.float("eccentricDurationSec", 0f),
        pauseDurationSec = m.float("pauseDurationSec", 0f),
        concentricDurationSec = m.float("concentricDurationSec", 0f),
        peakConcentricVelocityMps = m.floatOrNull("peakConcentricVelocityMps"),
        meanConcentricVelocityMps = m.floatOrNull("meanConcentricVelocityMps"),
        romCm = m.float("romCm", 0f),
        maxForwardDriftCm = m.float("maxForwardDriftCm", 0f),
        maxBackwardDriftCm = m.float("maxBackwardDriftCm", 0f),
        totalHorizontalDriftCm = m.float("totalHorizontalDriftCm", 0f),
        squatDepthDeg = m.floatOrNull("squatDepthDeg"),
        squatIpfSurfaceDepthCm = m.floatOrNull("squatIpfSurfaceDepthCm"),
        maxTorsoLeanDeg = m.floatOrNull("maxTorsoLeanDeg"),
        minKneeAngleDeg = m.floatOrNull("minKneeAngleDeg"),
        hipRiseBeforeShoulders = m.bool("hipRiseBeforeShoulders", false),
        squatHipShiftCm = m.floatOrNull("squatHipShiftCm"),
        benchPauseSec = m.floatOrNull("benchPauseSec"),
        minElbowAngleDeg = m.floatOrNull("minElbowAngleDeg"),
        forearmDeviationDeg = m.floatOrNull("forearmDeviationDeg"),
        lockoutElbowAngleDeg = m.floatOrNull("lockoutElbowAngleDeg"),
        jCurveTowardHeadCm = m.floatOrNull("jCurveTowardHeadCm"),
        startBackAngleDeg = m.floatOrNull("startBackAngleDeg"),
        lockoutHipAngleDeg = m.floatOrNull("lockoutHipAngleDeg"),
        lockoutKneeAngleDeg = m.floatOrNull("lockoutKneeAngleDeg"),
        hipsShotUpEarly = m.bool("hipsShotUpEarly", false),
        hitchingDetected = m.bool("hitchingDetected", false),
        verdict = enumOrDefault(m.str("verdict"), Verdict.INSUFFICIENT_DATA),
        issues = m.strList("issues"),
        highlights = m.strList("highlights"),
        used3DMetrics = m.bool("used3DMetrics", false),
        occludedWarning = m.bool("occludedWarning", false)
    )

    private inline fun <reified T : Enum<T>> enumOrDefault(name: String?, default: T): T {
        if (name.isNullOrBlank()) return default
        return runCatching { enumValueOf<T>(name) }.getOrDefault(default)
    }

    private fun Map<*, *>.str(key: String): String? = this[key] as? String
    private fun Map<*, *>.bool(key: String, default: Boolean): Boolean = (this[key] as? Boolean) ?: default
    private fun Map<*, *>.int(key: String, default: Int): Int = (this[key] as? Number)?.toInt() ?: default
    private fun Map<*, *>.long(key: String, default: Long): Long = (this[key] as? Number)?.toLong() ?: default
    private fun Map<*, *>.longOrNull(key: String): Long? = (this[key] as? Number)?.toLong()
    private fun Map<*, *>.float(key: String, default: Float): Float = (this[key] as? Number)?.toFloat() ?: default
    private fun Map<*, *>.floatOrNull(key: String): Float? = (this[key] as? Number)?.toFloat()
    private fun Map<*, *>.strList(key: String): List<String> =
        (this[key] as? List<*>)?.mapNotNull { it as? String } ?: emptyList()
}
