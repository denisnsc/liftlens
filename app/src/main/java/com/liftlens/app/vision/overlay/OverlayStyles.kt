package com.liftlens.app.vision.overlay

import android.graphics.Canvas
import android.graphics.Color
import android.graphics.DashPathEffect
import android.graphics.Paint
import android.graphics.RectF
import android.graphics.Typeface
import com.liftlens.app.domain.model.BodySide
import com.liftlens.app.domain.model.MovementPhase
import com.liftlens.app.domain.model.Point2D
import com.liftlens.app.domain.model.Point3D
import com.liftlens.app.domain.model.PoseLandmarks
import com.liftlens.app.domain.model.PoseLandmarks3D
import kotlin.math.atan2
import kotlin.math.min

/**
 * Shared paint palette and geometric drawing primitives for Squat, Bench, and Deadlift overlays.
 */
internal class OverlayStyles(val width: Int, val height: Int) {

    val scale: Float = min(width, height) / 720f

    val boneCasingPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.argb(175, 10, 14, 20)
        strokeWidth = 9.5f * scale
        style = Paint.Style.STROKE
        strokeCap = Paint.Cap.ROUND
    }

    val bonePaintActive = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.argb(245, 248, 250, 252)
        strokeWidth = 5.2f * scale
        style = Paint.Style.STROKE
        strokeCap = Paint.Cap.ROUND
    }

    val bonePaintFar = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.argb(140, 148, 163, 184)
        strokeWidth = 3.6f * scale
        style = Paint.Style.STROKE
        strokeCap = Paint.Cap.ROUND
    }

    val bonePaintOccluded = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.argb(90, 148, 163, 184)
        strokeWidth = 3.0f * scale
        style = Paint.Style.STROKE
        strokeCap = Paint.Cap.ROUND
        pathEffect = DashPathEffect(floatArrayOf(8f * scale, 8f * scale), 0f)
    }

    val ipfCreaseFillPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.rgb(52, 211, 153)
        style = Paint.Style.FILL
    }

    val ipfPatellaFillPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.rgb(250, 204, 21)
        style = Paint.Style.FILL
    }

    val highlightSegmentPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        strokeWidth = 8.5f * scale
        style = Paint.Style.STROKE
        strokeCap = Paint.Cap.ROUND
    }

    val jointFillPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.rgb(34, 211, 238)
        style = Paint.Style.FILL
    }

    val elbowJointFillPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.rgb(250, 204, 21)
        style = Paint.Style.FILL
    }

    val barSpanPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.argb(195, 224, 242, 254)
        strokeWidth = 4.5f * scale
        style = Paint.Style.STROKE
        strokeCap = Paint.Cap.ROUND
    }

    val jointStrokePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.WHITE
        strokeWidth = 2.6f * scale
        style = Paint.Style.STROKE
    }

    val plumbLinePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.argb(175, 226, 232, 240)
        strokeWidth = 2.8f * scale
        style = Paint.Style.STROKE
        pathEffect = DashPathEffect(floatArrayOf(12f * scale, 10f * scale), 0f)
    }

    val parallelLinePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.argb(235, 250, 204, 21)
        strokeWidth = 3.6f * scale
        style = Paint.Style.STROKE
        pathEffect = DashPathEffect(floatArrayOf(10f * scale, 8f * scale), 0f)
    }

    val ghostPathPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.argb(95, 203, 213, 225)
        strokeWidth = 4.2f * scale
        style = Paint.Style.STROKE
        strokeCap = Paint.Cap.ROUND
        strokeJoin = Paint.Join.ROUND
    }

    val barGlowPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        strokeWidth = 14f * scale
        style = Paint.Style.STROKE
        strokeCap = Paint.Cap.ROUND
        strokeJoin = Paint.Join.ROUND
    }

    val barCorePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        strokeWidth = 6.2f * scale
        style = Paint.Style.STROKE
        strokeCap = Paint.Cap.ROUND
        strokeJoin = Paint.Join.ROUND
    }

    val hudCardPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.argb(198, 13, 17, 23)
        style = Paint.Style.FILL
    }

    val hudBorderPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.argb(125, 148, 163, 184)
        strokeWidth = 1.8f * scale
        style = Paint.Style.STROKE
    }

    val badgeFillPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.FILL
    }

    val titleTextPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.WHITE
        textSize = 26f * scale
        typeface = Typeface.create(Typeface.DEFAULT, Typeface.BOLD)
    }

    val subtitleTextPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.rgb(203, 213, 225)
        textSize = 20f * scale
        typeface = Typeface.create(Typeface.DEFAULT, Typeface.NORMAL)
    }

    val velocityValuePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.rgb(34, 211, 238)
        textSize = 28f * scale
        typeface = Typeface.create(Typeface.DEFAULT, Typeface.BOLD)
    }

    val calloutTextPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.WHITE
        textSize = 23f * scale
        typeface = Typeface.create(Typeface.DEFAULT, Typeface.BOLD)
        textAlign = Paint.Align.CENTER
    }

    val smallPillTextPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.WHITE
        textSize = 19f * scale
        typeface = Typeface.create(Typeface.DEFAULT, Typeface.BOLD)
        textAlign = Paint.Align.CENTER
    }

    val arcPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.argb(235, 34, 211, 238)
        strokeWidth = 4.2f * scale
        style = Paint.Style.STROKE
    }

    fun drawBone(canvas: Canvas, a: Point2D?, b: Point2D?, paint: Paint, withCasing: Boolean) {
        if (a == null || b == null) return
        val x1 = a.x * width
        val y1 = a.y * height
        val x2 = b.x * width
        val y2 = b.y * height
        if (withCasing) canvas.drawLine(x1, y1, x2, y2, boneCasingPaint)
        canvas.drawLine(x1, y1, x2, y2, paint)
    }

    fun drawFullBodySkeleton(
        canvas: Canvas,
        pose: PoseLandmarks,
        active: BodySide,
        pose3d: PoseLandmarks3D? = null
    ) {
        val far = if (active == BodySide.LEFT) BodySide.RIGHT else BodySide.LEFT
        drawBone(canvas, pose.leftShoulder, pose.rightShoulder, bonePaintFar, withCasing = false)
        drawBone(canvas, pose.leftHip, pose.rightHip, bonePaintFar, withCasing = false)
        drawSideBones(canvas, pose, far, bonePaintFar, drawJoints = false, pose3d = pose3d)
        drawSideBones(canvas, pose, active, bonePaintActive, drawJoints = true, pose3d = pose3d)
    }

    private fun isOccluded(pt3: Point3D?): Boolean = pt3 != null && !pt3.isReliable()

    private fun drawSideBones(
        canvas: Canvas,
        pose: PoseLandmarks,
        side: BodySide,
        paint: Paint,
        drawJoints: Boolean,
        pose3d: PoseLandmarks3D? = null
    ) {
        val shoulder = pose.shoulder(side)
        val elbow = pose.elbow(side)
        val wrist = pose.wrist(side)
        val hip = pose.hip(side)
        val knee = pose.knee(side)
        val ankle = pose.ankle(side)
        val heel = pose.heel(side)
        val toe = pose.footIndex(side)

        val shOcc = isOccluded(pose3d?.shoulder(side))
        val elOcc = isOccluded(pose3d?.elbow(side))
        val wrOcc = isOccluded(pose3d?.wrist(side))
        val hpOcc = isOccluded(pose3d?.hip(side))
        val knOcc = isOccluded(pose3d?.knee(side))
        val anOcc = isOccluded(pose3d?.ankle(side))

        fun drawCheckedBone(a: Point2D?, b: Point2D?, occA: Boolean, occB: Boolean) {
            if (occA || occB) {
                drawBone(canvas, a, b, bonePaintOccluded, withCasing = false)
            } else {
                drawBone(canvas, a, b, paint, withCasing = drawJoints)
            }
        }

        drawCheckedBone(shoulder, elbow, shOcc, elOcc)
        drawCheckedBone(elbow, wrist, elOcc, wrOcc)
        drawCheckedBone(shoulder, hip, shOcc, hpOcc)
        drawCheckedBone(hip, knee, hpOcc, knOcc)
        drawCheckedBone(knee, ankle, knOcc, anOcc)
        drawCheckedBone(ankle, heel, anOcc, false)
        drawCheckedBone(heel, toe, false, false)

        if (drawJoints) {
            val joints = listOf(
                shoulder to shOcc,
                elbow to elOcc,
                wrist to wrOcc,
                hip to hpOcc,
                knee to knOcc,
                ankle to anOcc
            )
            for ((j, occ) in joints) {
                if (j != null && !occ) {
                    drawJointDot(canvas, j, 8.0f * scale, jointFillPaint)
                }
            }
        }
    }

    fun drawJointDot(canvas: Canvas, pt: Point2D, radius: Float, fillPaint: Paint) {
        val jx = pt.x * width
        val jy = pt.y * height
        canvas.drawCircle(jx, jy, radius, fillPaint)
        canvas.drawCircle(jx, jy, radius, jointStrokePaint)
    }

    fun drawJointArc(canvas: Canvas, a: Point2D, b: Point2D, c: Point2D, radius: Float) {
        val bx = b.x * width
        val by = b.y * height
        val ang1 = Math.toDegrees(atan2((a.y * height - by).toDouble(), (a.x * width - bx).toDouble())).toFloat()
        val ang2 = Math.toDegrees(atan2((c.y * height - by).toDouble(), (c.x * width - bx).toDouble())).toFloat()
        var sweep = ang2 - ang1
        while (sweep > 180f) sweep -= 360f
        while (sweep < -180f) sweep += 360f
        val rect = RectF(bx - radius, by - radius, bx + radius, by + radius)
        canvas.drawArc(rect, ang1, sweep, false, arcPaint)
    }

    fun drawPill(canvas: Canvas, cx: Float, cy: Float, text: String, bgColor: Int, textPaint: Paint) {
        val tw = textPaint.measureText(text)
        val padX = 12f * scale
        val padY = 7f * scale
        val halfW = tw * 0.5f + padX
        val halfH = textPaint.textSize * 0.55f + padY
        val clampedX = cx.coerceIn(halfW + 10f, width - halfW - 10f)
        val clampedY = cy.coerceIn(halfH + 10f, height - halfH - 10f)
        val rect = RectF(clampedX - halfW, clampedY - halfH, clampedX + halfW, clampedY + halfH)
        badgeFillPaint.color = bgColor
        canvas.drawRoundRect(rect, 12f * scale, 12f * scale, badgeFillPaint)
        canvas.drawRoundRect(rect, 12f * scale, 12f * scale, hudBorderPaint)
        canvas.drawText(text, clampedX, clampedY + textPaint.textSize * 0.34f, textPaint)
    }

    fun phaseColor(phase: MovementPhase): Int = when (phase) {
        MovementPhase.ECCENTRIC -> Color.rgb(34, 211, 238)
        MovementPhase.BOTTOM_PAUSE -> Color.rgb(250, 204, 21)
        MovementPhase.CONCENTRIC -> Color.rgb(249, 115, 22)
        MovementPhase.LOCKOUT -> Color.rgb(74, 222, 128)
        MovementPhase.IDLE -> Color.rgb(148, 163, 184)
    }
}
