package com.liftlens.app.vision.overlay

import android.graphics.Canvas
import android.graphics.Color
import com.liftlens.app.domain.model.AnalyzedFrame
import com.liftlens.app.domain.model.BodySide
import com.liftlens.app.domain.model.PoseLandmarks

/**
 * Deadlift-specific video overlay: full skeleton + orange back-line highlight,
 * back angle callout pill, and hip lockout arc.
 */
internal object DeadliftOverlay {

    fun drawSkeleton(
        canvas: Canvas,
        styles: OverlayStyles,
        pose: PoseLandmarks,
        frame: AnalyzedFrame,
        activeSide: BodySide
    ) {
        styles.drawFullBodySkeleton(canvas, pose, activeSide, frame.pose3d)

        val hip = pose.hip(activeSide) ?: pose.leftHip ?: pose.rightHip
        val shoulder = pose.shoulder(activeSide) ?: pose.leftShoulder ?: pose.rightShoulder
        if (hip != null && shoulder != null) {
            styles.highlightSegmentPaint.color = Color.rgb(249, 115, 22)
            canvas.drawLine(
                hip.x * styles.width, hip.y * styles.height,
                shoulder.x * styles.width, shoulder.y * styles.height,
                styles.boneCasingPaint
            )
            canvas.drawLine(
                hip.x * styles.width, hip.y * styles.height,
                shoulder.x * styles.width, shoulder.y * styles.height,
                styles.highlightSegmentPaint
            )
        }
    }

    fun drawAngles(
        canvas: Canvas,
        styles: OverlayStyles,
        pose: PoseLandmarks,
        frame: AnalyzedFrame,
        activeSide: BodySide
    ) {
        val hip = pose.hip(activeSide) ?: pose.leftHip ?: pose.rightHip
        val knee = pose.knee(activeSide) ?: pose.leftKnee ?: pose.rightKnee
        val shoulder = pose.shoulder(activeSide) ?: pose.leftShoulder ?: pose.rightShoulder

        val backDeg = frame.primaryAngleDeg
        if (backDeg != null && hip != null && shoulder != null) {
            val mx = ((hip.x + shoulder.x) * 0.5f) * styles.width
            val my = ((hip.y + shoulder.y) * 0.5f) * styles.height - 26f * styles.scale
            styles.drawPill(canvas, mx, my, "${backDeg.toInt()}°", Color.argb(225, 194, 65, 12), styles.calloutTextPaint)
        }
        val hipDeg = frame.secondaryAngleDeg
        if (hipDeg != null && shoulder != null && hip != null && knee != null) {
            styles.drawJointArc(canvas, shoulder, hip, knee, 34f * styles.scale)
        }
    }
}
