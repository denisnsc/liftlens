package com.liftlens.app.vision.overlay

import android.graphics.Canvas
import android.graphics.Color
import com.liftlens.app.domain.biomechanics.common.BiomechanicsCommon
import com.liftlens.app.domain.model.AnalyzedFrame
import com.liftlens.app.domain.model.BodySide
import com.liftlens.app.domain.model.PoseLandmarks

/**
 * Squat-specific video overlay: full skeleton + color-coded femur highlight,
 * horizontal knee-parallel reference line, and depth / knee / torso angle pills.
 */
internal object SquatOverlay {

    fun drawSkeleton(
        canvas: Canvas,
        styles: OverlayStyles,
        pose: PoseLandmarks,
        frame: AnalyzedFrame,
        activeSide: BodySide
    ) {
        styles.drawFullBodySkeleton(canvas, pose, activeSide, frame.pose3d)

        val hip = pose.hip(activeSide) ?: pose.leftHip ?: pose.rightHip
        val knee = pose.knee(activeSide) ?: pose.leftKnee ?: pose.rightKnee
        if (hip != null && knee != null) {
            val ky = knee.y * styles.height
            val kx = knee.x * styles.width
            val span = styles.width * 0.22f
            canvas.drawLine(kx - span, ky, kx + span, ky, styles.parallelLinePaint)

            val depth = frame.primaryAngleDeg
            styles.highlightSegmentPaint.color = when {
                depth != null && depth <= -2f -> Color.rgb(74, 222, 128)
                depth != null && depth <= 2.5f -> Color.rgb(250, 204, 21)
                else -> Color.rgb(56, 189, 248)
            }
            canvas.drawLine(hip.x * styles.width, hip.y * styles.height, kx, ky, styles.boneCasingPaint)
            canvas.drawLine(hip.x * styles.width, hip.y * styles.height, kx, ky, styles.highlightSegmentPaint)
        }

        // Draw SMPL IPF surface depth markers (anterior hip/thigh crease & top of patella) when present
        val crease = pose.thighCrease(activeSide) ?: pose.leftThighCrease ?: pose.rightThighCrease
        val patella = pose.patellaTop(activeSide) ?: pose.leftPatellaTop ?: pose.rightPatellaTop
        val creaseOk = frame.pose3d?.thighCrease(activeSide)?.isReliable() ?: (crease != null)
        val patellaOk = frame.pose3d?.patellaTop(activeSide)?.isReliable() ?: (patella != null)
        if (crease != null && creaseOk) {
            styles.drawJointDot(canvas, crease, 6.2f * styles.scale, styles.ipfCreaseFillPaint)
        }
        if (patella != null && patellaOk) {
            styles.drawJointDot(canvas, patella, 6.2f * styles.scale, styles.ipfPatellaFillPaint)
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
        val ankle = pose.ankle(activeSide) ?: pose.leftAnkle ?: pose.rightAnkle

        val depth = frame.primaryAngleDeg
        if (depth != null && hip != null && knee != null) {
            val midX = ((hip.x + knee.x) * 0.5f) * styles.width
            val midY = ((hip.y + knee.y) * 0.5f) * styles.height - 30f * styles.scale
            val bg = when {
                depth <= -2f -> Color.argb(230, 22, 163, 74)
                depth <= 2.5f -> Color.argb(230, 202, 138, 4)
                else -> Color.argb(220, 30, 41, 59)
            }
            val label = frame.ipfSurfaceDepthCm?.let { ipfCm ->
                "${BiomechanicsCommon.formatSignedDeg(depth)} (${BiomechanicsCommon.formatSignedCm(ipfCm)} cm)"
            } ?: BiomechanicsCommon.formatSignedDeg(depth)
            styles.drawPill(canvas, midX, midY, label, bg, styles.calloutTextPaint)
        }

        val kneeDeg = frame.kneeAngleDeg
        if (kneeDeg != null && hip != null && knee != null && ankle != null) {
            styles.drawJointArc(canvas, hip, knee, ankle, 34f * styles.scale)
            styles.drawPill(
                canvas,
                knee.x * styles.width + 44f * styles.scale,
                knee.y * styles.height + 22f * styles.scale,
                "${kneeDeg.toInt()}°",
                Color.argb(210, 14, 116, 144),
                styles.smallPillTextPaint
            )
        }

        val torsoDeg = frame.secondaryAngleDeg
        if (torsoDeg != null && hip != null && shoulder != null && torsoDeg > 10f) {
            styles.drawPill(
                canvas,
                ((hip.x + shoulder.x) * 0.5f) * styles.width - 38f * styles.scale,
                ((hip.y + shoulder.y) * 0.5f) * styles.height,
                "${torsoDeg.toInt()}°",
                Color.argb(210, 51, 65, 85),
                styles.smallPillTextPaint
            )
        }
    }
}
