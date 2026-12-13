package com.liftlens.app.domain.model

enum class LiftType(val titleRu: String, val shortRu: String) {
    AUTO("Автоопределение", "Авто"),
    SQUAT("Присед со штангой", "Присед"),
    BENCH("Жим лёжа", "Жим"),
    DEADLIFT("Становая тяга", "Тяга")
}

enum class BodySide {
    LEFT, RIGHT
}

enum class CameraView {
    PROFILE,
    OBLIQUE_3Q,
    FRONT
}

enum class MovementPhase(val labelRu: String) {
    IDLE("Подготовка"),
    ECCENTRIC("Опускание"),
    BOTTOM_PAUSE("Пауза"),
    CONCENTRIC("Подъём"),
    LOCKOUT("Фиксация")
}

enum class Verdict(val titleRu: String, val emoji: String) {
    GOOD_LIFT("Зачёт", "✅"),
    BORDERLINE("На грани / замечания", "⚠️"),
    NO_LIFT("Незачёт", "❌"),
    INSUFFICIENT_DATA("Недостаточно данных", "❓")
}

/**
 * Normalized 2D point in upright frame coordinates: x in [0, 1] left->right, y in [0, 1] top->bottom.
 */
data class Point2D(
    val x: Float,
    val y: Float,
    val confidence: Float = 1f
)

data class PoseLandmarks(
    val nose: Point2D? = null,
    val leftShoulder: Point2D? = null,
    val rightShoulder: Point2D? = null,
    val leftElbow: Point2D? = null,
    val rightElbow: Point2D? = null,
    val leftWrist: Point2D? = null,
    val rightWrist: Point2D? = null,
    val leftHip: Point2D? = null,
    val rightHip: Point2D? = null,
    val leftKnee: Point2D? = null,
    val rightKnee: Point2D? = null,
    val leftAnkle: Point2D? = null,
    val rightAnkle: Point2D? = null,
    val leftHeel: Point2D? = null,
    val rightHeel: Point2D? = null,
    val leftFootIndex: Point2D? = null,
    val rightFootIndex: Point2D? = null
) {
    fun shoulder(side: BodySide): Point2D? = if (side == BodySide.LEFT) leftShoulder else rightShoulder
    fun elbow(side: BodySide): Point2D? = if (side == BodySide.LEFT) leftElbow else rightElbow
    fun wrist(side: BodySide): Point2D? = if (side == BodySide.LEFT) leftWrist else rightWrist
    fun hip(side: BodySide): Point2D? = if (side == BodySide.LEFT) leftHip else rightHip
    fun knee(side: BodySide): Point2D? = if (side == BodySide.LEFT) leftKnee else rightKnee
    fun ankle(side: BodySide): Point2D? = if (side == BodySide.LEFT) leftAnkle else rightAnkle
    fun heel(side: BodySide): Point2D? = if (side == BodySide.LEFT) leftHeel else rightHeel
    fun footIndex(side: BodySide): Point2D? = if (side == BodySide.LEFT) leftFootIndex else rightFootIndex
}

data class RawFrameData(
    val timestampUs: Long,
    val pose: PoseLandmarks?,
    val refinedBarPoint: Point2D? = null
)

data class AnalyzedFrame(
    val timestampUs: Long,
    val pose: PoseLandmarks?,
    val barPoint: Point2D?,
    val phase: MovementPhase,
    val repNumber: Int?,
    val velocityMps: Float?,
    val primaryAngleDeg: Float?,
    val secondaryAngleDeg: Float?,
    val kneeAngleDeg: Float?,
    val barDriftCm: Float,
    val instantVerdict: Verdict?
)

data class RepMetrics(
    val repNumber: Int,
    val startFrameIdx: Int,
    val turnaroundFrameIdx: Int,
    val endFrameIdx: Int,
    val startTimeSec: Float,
    val endTimeSec: Float,
    val eccentricDurationSec: Float,
    val pauseDurationSec: Float,
    val concentricDurationSec: Float,
    val peakConcentricVelocityMps: Float?,
    val meanConcentricVelocityMps: Float?,
    val romCm: Float,
    val maxForwardDriftCm: Float,
    val maxBackwardDriftCm: Float,
    val totalHorizontalDriftCm: Float,
    // Squat metrics
    val squatDepthDeg: Float? = null, // negative = below parallel (e.g. -7°), positive = above parallel
    val maxTorsoLeanDeg: Float? = null,
    val minKneeAngleDeg: Float? = null,
    val hipRiseBeforeShoulders: Boolean = false,
    // Bench metrics
    val benchPauseSec: Float? = null,
    val minElbowAngleDeg: Float? = null,
    val forearmDeviationDeg: Float? = null,
    val lockoutElbowAngleDeg: Float? = null,
    val jCurveTowardHeadCm: Float? = null,
    // Deadlift metrics
    val startBackAngleDeg: Float? = null, // angle vs horizontal (higher = more upright)
    val lockoutHipAngleDeg: Float? = null,
    val lockoutKneeAngleDeg: Float? = null,
    val hipsShotUpEarly: Boolean = false,
    val hitchingDetected: Boolean = false,
    // Assessment
    val verdict: Verdict,
    val issues: List<String>,
    val highlights: List<String>
)

data class AnalysisConfig(
    val selectedLift: LiftType = LiftType.AUTO,
    val language: AppLanguage = AppLanguage.EN,
    val lifterHeightCm: Float = 175f,
    val strictIpfJudgeMode: Boolean = true,
    val drawSkeleton: Boolean = true,
    val drawBarPath: Boolean = true,
    val drawAngles: Boolean = true,
    val chatFriendlyStyle: Boolean = true
)

data class SetAnalysisResult(
    val detectedLift: LiftType,
    val facingRight: Boolean,
    val activeSide: BodySide,
    val cameraView: CameraView = CameraView.PROFILE,
    val videoWidth: Int,
    val videoHeight: Int,
    val durationSec: Float,
    val cmPerNormY: Float,
    val frames: List<AnalyzedFrame>,
    val reps: List<RepMetrics>,
    val overallVerdict: Verdict,
    val reportText: String
)
