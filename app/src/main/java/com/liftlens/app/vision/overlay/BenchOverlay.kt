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

/**
 * Bench Press video overlay:
 * - In PROFILE and OBLIQUE_3Q (side-angle) views: draws the full active-side anatomical skeleton
 *   (arm, torso, hip, leg, foot) with highlighted forearm and vertical forearm guide.
 * - In FRONT (foot-end / head-end) view: draws clean anatomical joints & segments on both sides —
 *   highlighted forearms (elbow -> wrist) + level barbell span, and left/right leg joints
 *   (hip -> knee -> ankle) to inspect hip contact and foot stance without crossbars over the torso.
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
            if (barY != null && abs(w.y - barY) > 0.095f) return false
            return hypot(w.x - e.x, w.y - e.y) <= 0.32f
        }

        if (cameraView != CameraView.FRONT) {
            styles.drawFullBodySkeleton(canvas, pose, activeSide, frame.pose3d)

            val wristReliable = frame.pose3d?.wrist(activeSide)?.isReliable() ?: true
            val elbowReliable = frame.pose3d?.elbow(activeSide)?.isReliable() ?: true
            val elbow = pose.elbow(activeSide) ?: pose.leftElbow ?: pose.rightElbow
            val wrist = pose.wrist(activeSide) ?: pose.leftWrist ?: pose.rightWrist
            if (wristReliable && elbowReliable && isValidForearm(elbow, wrist)) {
                val ex = elbow!!.x * styles.width
                val ey = elbow.y * styles.height
                canvas.drawLine(ex, ey - styles.height * 0.18f, ex, ey + styles.height * 0.04f, styles.parallelLinePaint)
                styles.highlightSegmentPaint.color = Color.rgb(34, 211, 238)
                canvas.drawLine(ex, ey, wrist!!.x * styles.width, wrist.y * styles.height, styles.boneCasingPaint)
                canvas.drawLine(ex, ey, wrist.x * styles.width, wrist.y * styles.height, styles.highlightSegmentPaint)
                styles.drawJointDot(canvas, elbow, 9.5f * styles.scale, styles.elbowJointFillPaint)
                styles.drawJointDot(canvas, wrist, 8.0f * styles.scale, styles.jointFillPaint)
            }
            return
        }

        // Front / 3/4 view:
        // 1. Clean anatomical leg skeleton on real left/right joints (hip -> knee -> ankle)
        //    so hip position on bench and foot stance stay visible without any midpoint/crotch dot.
        fun isValidLegBone(upper: Point2D?, lower: Point2D?): Boolean {
            if (upper == null || lower == null) return false
            if (lower.y < upper.y - 0.03f) return false
            return hypot(lower.x - upper.x, lower.y - upper.y) <= 0.34f
        }

        for ((hip, knee, ankle) in listOf(
            Triple(pose.leftHip, pose.leftKnee, pose.leftAnkle),
            Triple(pose.rightHip, pose.rightKnee, pose.rightAnkle)
        )) {
            val thighOk = isValidLegBone(hip, knee)
            val shinOk = isValidLegBone(knee, ankle)
            if (thighOk) styles.drawBone(canvas, hip, knee, styles.bonePaintActive, withCasing = true)
            if (shinOk) styles.drawBone(canvas, knee, ankle, styles.bonePaintActive, withCasing = true)
            if (thighOk && hip != null) styles.drawJointDot(canvas, hip, 7.0f * styles.scale, styles.jointFillPaint)
            if ((thighOk || shinOk) && knee != null) styles.drawJointDot(canvas, knee, 7.0f * styles.scale, styles.jointFillPaint)
            if (shinOk && ankle != null) styles.drawJointDot(canvas, ankle, 7.0f * styles.scale, styles.jointFillPaint)
        }

        // 2. Highlighted forearms, elbows, grip points & level barbell shaft span
        val lw = pose.leftWrist
        val rw = pose.rightWrist
        val le = pose.leftElbow
        val re = pose.rightElbow
        val leftReliable = frame.pose3d == null ||
            (frame.pose3d.leftElbow?.isReliable() == true && frame.pose3d.leftWrist?.isReliable() == true)
        val rightReliable = frame.pose3d == null ||
            (frame.pose3d.rightElbow?.isReliable() == true && frame.pose3d.rightWrist?.isReliable() == true)
        val leftOk = leftReliable && isValidForearm(le, lw)
        val rightOk = rightReliable && isValidForearm(re, rw)

        // Shift anatomical radiocarpal wrists up onto the gripped steel barbell shaft so the horizontal
        // barbell span passes directly through the bar reticle & trajectory on the shaft itself.
        val aspectRatio = styles.width.toFloat() / styles.height.toFloat().coerceAtLeast(1f)
        val gripShiftY = when {
            leftOk && rightOk && barY != null -> {
                val wristMidY = (lw!!.y + rw!!.y) * 0.5f
                (wristMidY - barY).coerceIn(0f, 0.05f)
            }
            leftOk && barY != null -> (lw!!.y - barY).coerceIn(0f, 0.05f)
            rightOk && barY != null -> (rw!!.y - barY).coerceIn(0f, 0.05f)
            else -> {
                val lens = listOfNotNull(
                    if (leftOk) GeometryUtils.distanceNormY(le!!, lw!!, aspectRatio) else null,
                    if (rightOk) GeometryUtils.distanceNormY(re!!, rw!!, aspectRatio) else null
                )
                if (lens.isNotEmpty()) (lens.average().toFloat() * 0.285f).coerceIn(0f, 0.045f) else 0f
            }
        }

        fun gripPoint(el: Point2D?, wr: Point2D?): Point2D? {
            if (el == null || wr == null) return wr
            if (gripShiftY <= 0f) return wr
            val dy = el.y - wr.y
            val slopeX = if (dy > 0.02f) ((wr.x - el.x) / dy).coerceIn(-0.45f, 0.45f) else 0f
            return Point2D(
                x = (wr.x + slopeX * gripShiftY).coerceIn(0.01f, 0.99f),
                y = (wr.y - gripShiftY).coerceAtLeast(0.01f),
                confidence = wr.confidence
            )
        }

        val lg = if (leftOk) gripPoint(le, lw) else null
        val rg = if (rightOk) gripPoint(re, rw) else null

        if (lg != null && rg != null && abs(lw!!.y - rw!!.y) <= 0.045f && abs(lw.x - rw.x) >= 0.12f) {
            canvas.drawLine(lg.x * styles.width, lg.y * styles.height, rg.x * styles.width, rg.y * styles.height, styles.boneCasingPaint)
            canvas.drawLine(lg.x * styles.width, lg.y * styles.height, rg.x * styles.width, rg.y * styles.height, styles.barSpanPaint)
        }

        for ((el, gr) in listOf(le to lg, re to rg)) {
            if (el == null || gr == null) continue
            styles.highlightSegmentPaint.color = Color.rgb(34, 211, 238)
            canvas.drawLine(el.x * styles.width, el.y * styles.height, gr.x * styles.width, gr.y * styles.height, styles.boneCasingPaint)
            canvas.drawLine(el.x * styles.width, el.y * styles.height, gr.x * styles.width, gr.y * styles.height, styles.highlightSegmentPaint)
            styles.drawJointDot(canvas, el, 10.0f * styles.scale, styles.elbowJointFillPaint)
            styles.drawJointDot(canvas, gr, 8.0f * styles.scale, styles.jointFillPaint)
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
        if (cameraView != CameraView.FRONT) {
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
