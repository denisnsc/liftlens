package com.liftlens.app.domain.model

enum class LiftType {
    AUTO,
    SQUAT,
    BENCH,
    DEADLIFT
}

enum class BodySide {
    LEFT, RIGHT
}

enum class CameraView {
    PROFILE,
    OBLIQUE_3Q,
    FRONT
}

enum class MovementPhase {
    IDLE,
    ECCENTRIC,
    BOTTOM_PAUSE,
    CONCENTRIC,
    LOCKOUT
}

enum class Verdict(val emoji: String) {
    GOOD_LIFT("✅"),
    BORDERLINE("⚠️"),
    NO_LIFT("❌"),
    INSUFFICIENT_DATA("❓")
}

/**
 * Selectable on-device 3D pose model tier (both share the exact 21-point 3D + 4 SMPL IPF surface head).
 */
enum class PoseModelTier(val inputResolution: Int) {
    /** NLF-S v0.2.2 (256x256, ~42 MB FP16) — ~9x faster than NLF-L, great for everyday sets. */
    FAST_3D(256),
    /** NLF-L v0.3.2 (384x384, ~237 MB FP16) — maximum 3D precision for heavy singles / comp checks. */
    PRECISION_3D(384)
}

/**
 * Selectable on-device hardware accelerator for ONNX Runtime.
 */
enum class AcceleratorPreference {
    AUTO,
    NPU,
    GPU,
    CPU
}

/**
 * Normalized 2D point in upright frame coordinates: x in [0, 1] left->right, y in [0, 1] top->bottom.
 */
data class Point2D(
    val x: Float,
    val y: Float,
    val confidence: Float = 1f
)

/**
 * Metric 3D point in camera coordinates (millimeters):
 * +X right, +Y down (gravity direction), +Z forward away from camera.
 * [uncMm] is NLF-L's calibrated 3D uncertainty in millimeters (typically 50-110 mm when visible,
 * > 220 mm when occluded behind a 20 kg barbell plate).
 */
data class Point3D(
    val xMm: Float,
    val yMm: Float,
    val zMm: Float,
    val uncMm: Float = 0f
) {
    fun isReliable(maxUncMm: Float = DEFAULT_MAX_RELIABLE_UNC_MM): Boolean =
        xMm.isFinite() && yMm.isFinite() && zMm.isFinite() && uncMm.isFinite() && uncMm <= maxUncMm

    companion object {
        const val DEFAULT_MAX_RELIABLE_UNC_MM = 220f
    }
}

/**
 * 21-point 3D landmark set predicted by NLF-L (v0.3.2):
 * 17 standard LiftLens skeletal joints + 4 SMPL surface vertices for literal IPF squat depth
 * (anterior hip/thigh crease and superior patella top).
 */
data class PoseLandmarks3D(
    val nose: Point3D? = null,
    val leftShoulder: Point3D? = null,
    val rightShoulder: Point3D? = null,
    val leftElbow: Point3D? = null,
    val rightElbow: Point3D? = null,
    val leftWrist: Point3D? = null,
    val rightWrist: Point3D? = null,
    val leftHip: Point3D? = null,
    val rightHip: Point3D? = null,
    val leftKnee: Point3D? = null,
    val rightKnee: Point3D? = null,
    val leftAnkle: Point3D? = null,
    val rightAnkle: Point3D? = null,
    val leftHeel: Point3D? = null,
    val rightHeel: Point3D? = null,
    val leftFootIndex: Point3D? = null,
    val rightFootIndex: Point3D? = null,
    // IPF squat surface landmarks (SMPL vertices 204, 712, 242, 725)
    val leftThighCrease: Point3D? = null,
    val rightThighCrease: Point3D? = null,
    val leftPatellaTop: Point3D? = null,
    val rightPatellaTop: Point3D? = null
) {
    fun shoulder(side: BodySide): Point3D? = if (side == BodySide.LEFT) leftShoulder else rightShoulder
    fun elbow(side: BodySide): Point3D? = if (side == BodySide.LEFT) leftElbow else rightElbow
    fun wrist(side: BodySide): Point3D? = if (side == BodySide.LEFT) leftWrist else rightWrist
    fun hip(side: BodySide): Point3D? = if (side == BodySide.LEFT) leftHip else rightHip
    fun knee(side: BodySide): Point3D? = if (side == BodySide.LEFT) leftKnee else rightKnee
    fun ankle(side: BodySide): Point3D? = if (side == BodySide.LEFT) leftAnkle else rightAnkle
    fun heel(side: BodySide): Point3D? = if (side == BodySide.LEFT) leftHeel else rightHeel
    fun footIndex(side: BodySide): Point3D? = if (side == BodySide.LEFT) leftFootIndex else rightFootIndex
    fun thighCrease(side: BodySide): Point3D? = if (side == BodySide.LEFT) leftThighCrease else rightThighCrease
    fun patellaTop(side: BodySide): Point3D? = if (side == BodySide.LEFT) leftPatellaTop else rightPatellaTop
}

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
    val rightFootIndex: Point2D? = null,
    // Projected 2D positions of the 4 IPF surface vertices (optional, populated by NLF-L 3D extractor)
    val leftThighCrease: Point2D? = null,
    val rightThighCrease: Point2D? = null,
    val leftPatellaTop: Point2D? = null,
    val rightPatellaTop: Point2D? = null
) {
    fun shoulder(side: BodySide): Point2D? = if (side == BodySide.LEFT) leftShoulder else rightShoulder
    fun elbow(side: BodySide): Point2D? = if (side == BodySide.LEFT) leftElbow else rightElbow
    fun wrist(side: BodySide): Point2D? = if (side == BodySide.LEFT) leftWrist else rightWrist
    fun hip(side: BodySide): Point2D? = if (side == BodySide.LEFT) leftHip else rightHip
    fun knee(side: BodySide): Point2D? = if (side == BodySide.LEFT) leftKnee else rightKnee
    fun ankle(side: BodySide): Point2D? = if (side == BodySide.LEFT) leftAnkle else rightAnkle
    fun heel(side: BodySide): Point2D? = if (side == BodySide.LEFT) leftHeel else rightHeel
    fun footIndex(side: BodySide): Point2D? = if (side == BodySide.LEFT) leftFootIndex else rightFootIndex
    fun thighCrease(side: BodySide): Point2D? = if (side == BodySide.LEFT) leftThighCrease else rightThighCrease
    fun patellaTop(side: BodySide): Point2D? = if (side == BodySide.LEFT) leftPatellaTop else rightPatellaTop
}

data class RawFrameData(
    val timestampUs: Long,
    val pose: PoseLandmarks?,
    val refinedBarPoint: Point2D? = null,
    val pose3d: PoseLandmarks3D? = null,
    /** Dedicated barbell plate/sleeve detector confidence in [0, 1]; >= 0.45 overrides occluded wrists. */
    val barConfidence: Float = 0f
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
    val instantVerdict: Verdict?,
    val pose3d: PoseLandmarks3D? = null,
    val ipfSurfaceDepthCm: Float? = null,
    val is3D: Boolean = false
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
    val squatIpfSurfaceDepthCm: Float? = null, // negative = hip crease below top of patella (IPF legal)
    val maxTorsoLeanDeg: Float? = null,
    val minKneeAngleDeg: Float? = null,
    val hipRiseBeforeShoulders: Boolean = false,
    val squatHipShiftCm: Float? = null, // signed 3D pelvis lateral shift (cm): + = left leg, - = right leg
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
    val highlights: List<String>,
    val used3DMetrics: Boolean = false,
    val occludedWarning: Boolean = false
)

data class AnalysisConfig(
    val selectedLift: LiftType = LiftType.AUTO,
    val language: AppLanguage = AppLanguage.EN,
    val poseModel: PoseModelTier = PoseModelTier.FAST_3D,
    val accelerator: AcceleratorPreference = AcceleratorPreference.AUTO,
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
    val reportText: String,
    val used3DMetrics: Boolean = false
)
