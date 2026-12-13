package com.liftlens.app.vision.overlay

import android.graphics.Canvas
import android.graphics.Color
import com.liftlens.app.domain.biomechanics.GeometryUtils
import com.liftlens.app.domain.model.AnalyzedFrame
import com.liftlens.app.domain.model.BodySide
import com.liftlens.app.domain.model.CameraView
import com.liftlens.app.domain.model.Point2D
import com.liftlens.app.domain.model.PoseLandmarks
import kotlin.math.abs
import kotlin.math.hypot
import kotlin.math.min

/**
 * Bench Press video overlay:
 * - No distracting lower-body/torso spiderweb skeleton.
 * - Highlights forearms, amber elbow markers, cyan wrist markers, and level barbell span.
 * - Shows calm minimal IPF anchor ticks for hip contact on bench and foot placement on floor.
 */
internal object BenchOverlay {

    fun drawSkeleton(
        canvas: Canvas,
        styles: OverlayStyles,
        pose: PoseLandmarks,
        frame: AnalyzedFrame,
        activeSide: BodySide,
        cameraView: CameraView
    ) {
        val barY = frame.barPoint?.y
        fun isValidForearm(e: Point2D?, w: Point2D?): Boolean {
            if (e == null || w == null) return false
            if (w.y > e.y + 0.025f) return false
            if (barY != null && abs(w.y - barY) > 0.08f) return false
            return hypot(w.x - e.x, w.y - e.y) <= 0.32f
        }

        if (cameraView == CameraView.PROFILE) {
            val shoulder = pose.shoulder(activeSide) ?: pose.leftShoulder ?: pose.rightShoulder
            val elbow = pose.elbow(activeSide) ?: pose.leftElbow ?: pose.rightElbow
            val wrist = pose.wrist(activeSide) ?: pose.leftWrist ?: pose.rightWrist

            styles.drawBone(canvas, shoulder, elbow, styles.bonePaintActive, withCasing = true)
            if (isValidForearm(elbow, wrist)) {
                val ex = elbow!!.x * styles.width
                val ey = elbow.y * styles.height
                canvas.drawLine(ex, ey - styles.height * 0.18f, ex, ey + styles.height * 0.04f, styles.parallelLinePaint)
                styles.highlightSegmentPaint.color = Color.rgb(34, 211, 238)
                canvas.drawLine(ex, ey, wrist!!.x * styles.width, wrist.y * styles.height, styles.boneCasingPaint)
                canvas.drawLine(ex, ey, wrist.x * styles.width, wrist.y * styles.height, styles.highlightSegmentPaint)
            }
            if (shoulder != null) styles.drawJointDot(canvas, shoulder, 8.0f * styles.scale, styles.jointFillPaint)
            if (elbow != null) styles.drawJointDot(canvas, elbow, 10.0f * styles.scale, styles.elbowJointFillPaint)
            if (wrist != null) styles.drawJointDot(canvas, wrist, 8.5f * styles.scale, styles.jointFillPaint)

            val hip = pose.hip(activeSide) ?: pose.leftHip ?: pose.rightHip
            if (hip != null) styles.drawAnchorTick(canvas, hip, 26f * styles.scale, 6.0f * styles.scale)

            val ankle = pose.ankle(activeSide) ?: pose.leftAnkle ?: pose.rightAnkle
            if (ankle != null) styles.drawAnchorTick(canvas, ankle, 20f * styles.scale, 5.5f * styles.scale)
            return
        }

        // Front / 3/4 view
        val lw = pose.leftWrist
        val rw = pose.rightWrist
        val le = pose.leftElbow
        val re = pose.rightElbow
        val leftOk = isValidForearm(le, lw)
        val rightOk = isValidForearm(re, rw)

        if (leftOk && rightOk && abs(lw!!.y - rw!!.y) <= 0.045f && abs(lw.x - rw.x) >= 0.12f) {
            canvas.drawLine(lw.x * styles.width, lw.y * styles.height, rw.x * styles.width, rw.y * styles.height, styles.boneCasingPaint)
            canvas.drawLine(lw.x * styles.width, lw.y * styles.height, rw.x * styles.width, rw.y * styles.height, styles.barSpanPaint)
        }

        for ((el, wr) in listOf(le to lw, re to rw)) {
            if (!isValidForearm(el, wr)) continue
            styles.highlightSegmentPaint.color = Color.rgb(34, 211, 238)
            canvas.drawLine(el!!.x * styles.width, el.y * styles.height, wr!!.x * styles.width, wr.y * styles.height, styles.boneCasingPaint)
            canvas.drawLine(el.x * styles.width, el.y * styles.height, wr.x * styles.width, wr.y * styles.height, styles.highlightSegmentPaint)
            styles.drawJointDot(canvas, el, 10.0f * styles.scale, styles.elbowJointFillPaint)
            styles.drawJointDot(canvas, wr, 8.0f * styles.scale, styles.jointFillPaint)
        }

        val hipCenter = when {
            pose.leftHip != null && pose.rightHip != null -> Point2D(
                (pose.leftHip.x + pose.rightHip.x) * 0.5f,
                (pose.leftHip.y + pose.rightHip.y) * 0.5f,
                min(pose.leftHip.confidence, pose.rightHip.confidence)
            )
            else -> pose.leftHip ?: pose.rightHip
        }
        if (hipCenter != null) {
            styles.drawAnchorTick(canvas, hipCenter, 30f * styles.scale, 6.0f * styles.scale)
        }

        for (ankle in listOfNotNull(pose.leftAnkle, pose.rightAnkle)) {
            if (hipCenter != null && ankle.y < hipCenter.y + 0.03f) continue
            styles.drawAnchorTick(canvas, ankle, 20f * styles.scale, 5.5f * styles.scale)
        }
    }

    fun drawAngles(
        canvas: Canvas,
        styles: OverlayStyles,
        pose: PoseLandmarks,
        frame: AnalyzedFrame,
        activeSide: BodySide,
        cameraView: CameraView
    ) {
        if (cameraView == CameraView.PROFILE) {
            val shoulder = pose.shoulder(activeSide) ?: pose.leftShoulder ?: pose.rightShoulder
            val elbow = pose.elbow(activeSide) ?: pose.leftElbow ?: pose.rightElbow
            val wrist = pose.wrist(activeSide) ?: pose.leftWrist ?: pose.rightWrist
            val elbowDeg = frame.primaryAngleDeg
            if (elbowDeg != null && shoulder != null && elbow != null && wrist != null) {
                styles.drawJointArc(canvas, shoulder, elbow, wrist, 32f * styles.scale)
                styles.drawPill(
                    canvas,
                    elbow.x * styles.width,
                    elbow.y * styles.height + 36f * styles.scale,
                    "${elbowDeg.toInt()}°",
                    Color.argb(225, 14, 116, 144),
                    styles.calloutTextPaint
                )
            }
            return
        }

        val aspectRatio = styles.width.toFloat() / styles.height.toFloat().coerceAtLeast(1f)
        for ((el, wr) in listOf(pose.leftElbow to pose.leftWrist, pose.rightElbow to pose.rightWrist)) {
            if (el == null || wr == null || wr.y > el.y + 0.025f) continue
            val tilt = GeometryUtils.angleFromVerticalUpDeg(el, wr, aspectRatio)
            if (tilt <= 60f) {
                val offsetX = if (el.x < 0.5f) -36f * styles.scale else 36f * styles.scale
                styles.drawPill(
                    canvas,
                    el.x * styles.width + offsetX,
                    el.y * styles.height + 6f * styles.scale,
                    "${tilt.toInt()}°",
                    Color.argb(215, 14, 116, 144),
                    styles.smallPillTextPaint
                )
            }
        }
    }
}
