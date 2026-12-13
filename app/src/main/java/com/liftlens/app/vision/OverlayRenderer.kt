package com.liftlens.app.vision

import android.graphics.Canvas
import android.graphics.Color
import android.graphics.DashPathEffect
import android.graphics.Paint
import android.graphics.Path
import android.graphics.PorterDuff
import android.graphics.RectF
import android.graphics.Typeface
import com.liftlens.app.domain.biomechanics.PowerliftingAnalyzer
import com.liftlens.app.domain.model.AnalysisConfig
import com.liftlens.app.domain.model.AnalyzedFrame
import com.liftlens.app.domain.model.BodySide
import com.liftlens.app.domain.model.LiftType
import com.liftlens.app.domain.model.MovementPhase
import com.liftlens.app.domain.model.Point2D
import com.liftlens.app.domain.model.PoseLandmarks
import com.liftlens.app.domain.model.SetAnalysisResult
import com.liftlens.app.domain.model.Verdict
import java.util.Locale
import kotlin.math.abs
import kotlin.math.atan2
import kotlin.math.min

/**
 * Draws pro-grade powerlifting telemetry onto a transparent Android Canvas:
 * - Multi-rep color-coded glowing bar path + vertical plumb reference line
 * - Pose skeleton with active-side emphasis & squat parallel reference line
 * - Live joint angle callouts (e.g. "-7.2°" depth, torso lean, knee/elbow/hip angles)
 * - Clean top HUD (Exercise, Rep #, Phase, Velocity, Verdict) & bottom angle bar
 */
class OverlayRenderer(
    private val width: Int,
    private val height: Int,
    private val result: SetAnalysisResult,
    private val config: AnalysisConfig
) {
    private val scale = min(width, height) / 720f

    private val bonePaintActive = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.argb(225, 241, 245, 249)
        strokeWidth = 4.5f * scale
        style = Paint.Style.STROKE
        strokeCap = Paint.Cap.ROUND
    }

    private val bonePaintFar = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.argb(95, 148, 163, 184)
        strokeWidth = 3f * scale
        style = Paint.Style.STROKE
        strokeCap = Paint.Cap.ROUND
    }

    private val highlightSegmentPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        strokeWidth = 7.5f * scale
        style = Paint.Style.STROKE
        strokeCap = Paint.Cap.ROUND
    }

    private val jointFillPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.rgb(34, 211, 238)
        style = Paint.Style.FILL
    }

    private val jointStrokePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.WHITE
        strokeWidth = 2.2f * scale
        style = Paint.Style.STROKE
    }

    private val plumbLinePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.argb(145, 226, 232, 240)
        strokeWidth = 2.4f * scale
        style = Paint.Style.STROKE
        pathEffect = DashPathEffect(floatArrayOf(12f * scale, 10f * scale), 0f)
    }

    private val parallelLinePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.argb(210, 250, 204, 21)
        strokeWidth = 3f * scale
        style = Paint.Style.STROKE
        pathEffect = DashPathEffect(floatArrayOf(10f * scale, 8f * scale), 0f)
    }

    private val ghostPathPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.argb(85, 203, 213, 225)
        strokeWidth = 4f * scale
        style = Paint.Style.STROKE
        strokeCap = Paint.Cap.ROUND
        strokeJoin = Paint.Join.ROUND
    }

    private val barGlowPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        strokeWidth = 12f * scale
        style = Paint.Style.STROKE
        strokeCap = Paint.Cap.ROUND
        strokeJoin = Paint.Join.ROUND
    }

    private val barCorePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        strokeWidth = 5.5f * scale
        style = Paint.Style.STROKE
        strokeCap = Paint.Cap.ROUND
        strokeJoin = Paint.Join.ROUND
    }

    private val hudCardPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.argb(188, 13, 17, 23)
        style = Paint.Style.FILL
    }

    private val hudBorderPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.argb(110, 148, 163, 184)
        strokeWidth = 1.6f * scale
        style = Paint.Style.STROKE
    }

    private val badgeFillPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.FILL
    }

    private val titleTextPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.WHITE
        textSize = 26f * scale
        typeface = Typeface.create(Typeface.DEFAULT, Typeface.BOLD)
    }

    private val subtitleTextPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.rgb(203, 213, 225)
        textSize = 20f * scale
        typeface = Typeface.create(Typeface.DEFAULT, Typeface.NORMAL)
    }

    private val metricValuePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.WHITE
        textSize = 25f * scale
        typeface = Typeface.create(Typeface.DEFAULT, Typeface.BOLD)
    }

    private val calloutTextPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.WHITE
        textSize = 24f * scale
        typeface = Typeface.create(Typeface.DEFAULT, Typeface.BOLD)
        textAlign = Paint.Align.CENTER
    }

    private val arcPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.argb(220, 34, 211, 238)
        strokeWidth = 3.5f * scale
        style = Paint.Style.STROKE
    }

    fun renderFrame(canvas: Canvas, timestampUs: Long) {
        canvas.drawColor(Color.TRANSPARENT, PorterDuff.Mode.CLEAR)
        if (result.frames.isEmpty()) return

        val frameIdx = findClosestFrameIndex(timestampUs)
        val frame = result.frames[frameIdx]

        if (config.drawBarPath) {
            drawBarTrajectory(canvas, frameIdx, frame)
        }
        if (config.drawSkeleton && frame.pose != null) {
            drawSkeleton(canvas, frame.pose, frame)
        }
        if (config.drawAngles && frame.pose != null) {
            drawAngleCallouts(canvas, frame.pose, frame)
        }
        drawHud(canvas, frame)
    }

    private fun findClosestFrameIndex(timestampUs: Long): Int {
        val frames = result.frames
        var lo = 0
        var hi = frames.lastIndex
        while (lo < hi) {
            val mid = (lo + hi) ushr 1
            if (frames[mid].timestampUs < timestampUs) lo = mid + 1 else hi = mid
        }
        if (lo > 0 && abs(frames[lo - 1].timestampUs - timestampUs) < abs(frames[lo].timestampUs - timestampUs)) {
            return lo - 1
        }
        return lo
    }

    private fun drawBarTrajectory(canvas: Canvas, currentIdx: Int, currentFrame: AnalyzedFrame) {
        val frames = result.frames
        val activeRep = currentFrame.repNumber

        // 1. Draw subtle ghost trajectories for completed previous reps
        for (rep in result.reps) {
            if (rep.endFrameIdx < currentIdx) {
                val path = Path()
                var started = false
                for (i in rep.startFrameIdx..rep.endFrameIdx) {
                    val pt = frames[i].barPoint ?: continue
                    val px = pt.x * width
                    val py = pt.y * height
                    if (!started) {
                        path.moveTo(px, py)
                        started = true
                    } else {
                        path.lineTo(px, py)
                    }
                }
                if (started) canvas.drawPath(path, ghostPathPaint)
            }
        }

        // 2. Determine start of active trail (start of current rep, or last 60 frames if idle)
        val activeRepObj = result.reps.firstOrNull { it.repNumber == activeRep }
        val trailStart = activeRepObj?.startFrameIdx ?: (currentIdx - 45).coerceAtLeast(0)

        // Draw vertical plumb line from rep start bar X
        val startPt = activeRepObj?.let { frames.getOrNull(it.startFrameIdx)?.barPoint }
        if (startPt != null) {
            val rx = startPt.x * width
            val topY = (startPt.y * height - height * 0.12f).coerceAtLeast(height * 0.08f)
            val botY = (startPt.y * height + height * 0.45f).coerceAtMost(height * 0.90f)
            canvas.drawLine(rx, topY, rx, botY, plumbLinePaint)
        }

        // 3. Draw active phase-colored glowing bar trajectory up to currentIdx
        var prevPt: Point2D? = null
        for (i in trailStart..currentIdx) {
            val f = frames[i]
            val pt = f.barPoint ?: continue
            if (prevPt != null) {
                val color = phaseColor(f.phase)
                barGlowPaint.color = Color.argb(75, Color.red(color), Color.green(color), Color.blue(color))
                barCorePaint.color = color
                val x1 = prevPt.x * width
                val y1 = prevPt.y * height
                val x2 = pt.x * width
                val y2 = pt.y * height
                canvas.drawLine(x1, y1, x2, y2, barGlowPaint)
                canvas.drawLine(x1, y1, x2, y2, barCorePaint)
            }
            prevPt = pt
        }

        // 4. Current bar reticle
        val bar = currentFrame.barPoint
        if (bar != null) {
            val bx = bar.x * width
            val by = bar.y * height
            val col = phaseColor(currentFrame.phase)
            badgeFillPaint.color = Color.argb(90, Color.red(col), Color.green(col), Color.blue(col))
            canvas.drawCircle(bx, by, 18f * scale, badgeFillPaint)
            badgeFillPaint.color = col
            canvas.drawCircle(bx, by, 8.5f * scale, badgeFillPaint)
            canvas.drawCircle(bx, by, 8.5f * scale, jointStrokePaint)
        }
    }

    private fun drawSkeleton(canvas: Canvas, pose: PoseLandmarks, frame: AnalyzedFrame) {
        val active = result.activeSide
        val far = if (active == BodySide.LEFT) BodySide.RIGHT else BodySide.LEFT

        // Draw far side softly first
        drawSideBones(canvas, pose, far, bonePaintFar, drawJoints = false)
        // Draw active camera-facing side crisply
        drawSideBones(canvas, pose, active, bonePaintActive, drawJoints = true)

        // Lift-specific highlighted segments
        val hip = pose.hip(active)
        val knee = pose.knee(active)
        val shoulder = pose.shoulder(active)
        val elbow = pose.elbow(active)
        val wrist = pose.wrist(active)

        when (result.detectedLift) {
            LiftType.SQUAT, LiftType.AUTO -> {
                if (hip != null && knee != null) {
                    // Horizontal parallel reference line through knee
                    val ky = knee.y * height
                    val kx = knee.x * width
                    val span = width * 0.18f
                    canvas.drawLine(kx - span, ky, kx + span, ky, parallelLinePaint)

                    // Highlight thigh segment color-coded by parallel depth
                    val depth = frame.primaryAngleDeg
                    highlightSegmentPaint.color = when {
                        depth != null && depth <= -2f -> Color.rgb(74, 222, 128) // green = deep!
                        depth != null && depth <= 2.5f -> Color.rgb(250, 204, 21) // yellow = borderline
                        else -> Color.rgb(56, 189, 248) // cyan = standing/descending
                    }
                    canvas.drawLine(hip.x * width, hip.y * height, knee.x * width, knee.y * height, highlightSegmentPaint)
                }
            }
            LiftType.BENCH -> {
                if (elbow != null && wrist != null) {
                    // Vertical reference line through elbow to visualize forearm stack
                    val ex = elbow.x * width
                    val ey = elbow.y * height
                    canvas.drawLine(ex, ey - height * 0.16f, ex, ey + height * 0.04f, parallelLinePaint)
                    highlightSegmentPaint.color = Color.rgb(34, 211, 238)
                    canvas.drawLine(ex, ey, wrist.x * width, wrist.y * height, highlightSegmentPaint)
                }
            }
            LiftType.DEADLIFT -> {
                if (hip != null && shoulder != null) {
                    highlightSegmentPaint.color = Color.rgb(249, 115, 22)
                    canvas.drawLine(hip.x * width, hip.y * height, shoulder.x * width, shoulder.y * height, highlightSegmentPaint)
                }
            }
        }
    }

    private fun drawSideBones(
        canvas: Canvas,
        pose: PoseLandmarks,
        side: BodySide,
        paint: Paint,
        drawJoints: Boolean
    ) {
        val shoulder = pose.shoulder(side)
        val elbow = pose.elbow(side)
        val wrist = pose.wrist(side)
        val hip = pose.hip(side)
        val knee = pose.knee(side)
        val ankle = pose.ankle(side)
        val heel = pose.heel(side)
        val toe = pose.footIndex(side)

        fun bone(a: Point2D?, b: Point2D?) {
            if (a != null && b != null) {
                canvas.drawLine(a.x * width, a.y * height, b.x * width, b.y * height, paint)
            }
        }

        bone(shoulder, elbow)
        bone(elbow, wrist)
        bone(shoulder, hip)
        bone(hip, knee)
        bone(knee, ankle)
        bone(ankle, heel)
        bone(heel, toe)

        if (drawJoints) {
            val joints = listOfNotNull(shoulder, elbow, wrist, hip, knee, ankle)
            for (j in joints) {
                val jx = j.x * width
                val jy = j.y * height
                canvas.drawCircle(jx, jy, 6.5f * scale, jointFillPaint)
                canvas.drawCircle(jx, jy, 6.5f * scale, jointStrokePaint)
            }
        }
    }

    private fun drawAngleCallouts(canvas: Canvas, pose: PoseLandmarks, frame: AnalyzedFrame) {
        val side = result.activeSide
        val hip = pose.hip(side)
        val knee = pose.knee(side)
        val shoulder = pose.shoulder(side)
        val elbow = pose.elbow(side)
        val ankle = pose.ankle(side)

        when (result.detectedLift) {
            LiftType.SQUAT, LiftType.AUTO -> {
                val depth = frame.primaryAngleDeg
                if (depth != null && hip != null && knee != null) {
                    val midX = ((hip.x + knee.x) * 0.5f) * width
                    val midY = ((hip.y + knee.y) * 0.5f) * height - 28f * scale
                    val bg = when {
                        depth <= -2f -> Color.argb(220, 22, 163, 74)
                        depth <= 2.5f -> Color.argb(220, 202, 138, 4)
                        else -> Color.argb(210, 30, 41, 59)
                    }
                    drawAnglePill(canvas, midX, midY, PowerliftingAnalyzer.formatSignedDeg(depth), bg)
                }
                val kneeDeg = frame.kneeAngleDeg
                if (kneeDeg != null && hip != null && knee != null && ankle != null) {
                    drawJointArc(canvas, hip, knee, ankle, 30f * scale)
                }
            }
            LiftType.BENCH -> {
                val elbowDeg = frame.primaryAngleDeg
                if (elbowDeg != null && elbow != null) {
                    drawAnglePill(
                        canvas,
                        elbow.x * width,
                        elbow.y * height + 36f * scale,
                        "${elbowDeg.toInt()}°",
                        Color.argb(215, 14, 116, 144)
                    )
                }
            }
            LiftType.DEADLIFT -> {
                val backDeg = frame.primaryAngleDeg
                if (backDeg != null && hip != null && shoulder != null) {
                    val mx = ((hip.x + shoulder.x) * 0.5f) * width
                    val my = ((hip.y + shoulder.y) * 0.5f) * height - 24f * scale
                    drawAnglePill(
                        canvas,
                        mx,
                        my,
                        "${backDeg.toInt()}°",
                        Color.argb(215, 194, 65, 12)
                    )
                }
            }
        }
    }

    private fun drawJointArc(canvas: Canvas, a: Point2D, b: Point2D, c: Point2D, radius: Float) {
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

    private fun drawAnglePill(canvas: Canvas, cx: Float, cy: Float, text: String, bgColor: Int) {
        val tw = calloutTextPaint.measureText(text)
        val padX = 14f * scale
        val padY = 8f * scale
        val halfW = tw * 0.5f + padX
        val halfH = calloutTextPaint.textSize * 0.55f + padY
        val clampedX = cx.coerceIn(halfW + 8f, width - halfW - 8f)
        val clampedY = cy.coerceIn(halfH + 8f, height - halfH - 8f)
        val rect = RectF(clampedX - halfW, clampedY - halfH, clampedX + halfW, clampedY + halfH)
        badgeFillPaint.color = bgColor
        canvas.drawRoundRect(rect, 14f * scale, 14f * scale, badgeFillPaint)
        canvas.drawRoundRect(rect, 14f * scale, 14f * scale, hudBorderPaint)
        canvas.drawText(text, clampedX, clampedY + calloutTextPaint.textSize * 0.34f, calloutTextPaint)
    }

    private fun drawHud(canvas: Canvas, frame: AnalyzedFrame) {
        val margin = 18f * scale
        val topCardHeight = 104f * scale
        val topRect = RectF(margin, margin, width - margin, margin + topCardHeight)
        canvas.drawRoundRect(topRect, 20f * scale, 20f * scale, hudCardPaint)
        canvas.drawRoundRect(topRect, 20f * scale, 20f * scale, hudBorderPaint)

        // Left side: Exercise + Rep # + Phase
        val repText = if (frame.repNumber != null) {
            "Повтор ${frame.repNumber}/${result.reps.size} • ${frame.phase.labelRu}"
        } else {
            "Повторов: ${result.reps.size} • ${frame.phase.labelRu}"
        }
        canvas.drawText(
            result.detectedLift.shortRu.uppercase(Locale.getDefault()),
            topRect.left + 20f * scale,
            topRect.top + 38f * scale,
            titleTextPaint
        )
        canvas.drawText(
            repText,
            topRect.left + 20f * scale,
            topRect.top + 74f * scale,
            subtitleTextPaint
        )

        // Right side: Live verdict pill or velocity readout
        val verdict = frame.instantVerdict
        if (verdict != null) {
            val label = when (verdict) {
                Verdict.GOOD_LIFT -> "ЗАЧЁТ"
                Verdict.BORDERLINE -> "НА ГРАНИ"
                Verdict.NO_LIFT -> "НЕЗАЧЁТ"
            }
            val bg = when (verdict) {
                Verdict.GOOD_LIFT -> Color.rgb(22, 163, 74)
                Verdict.BORDERLINE -> Color.rgb(202, 138, 4)
                Verdict.NO_LIFT -> Color.rgb(220, 38, 38)
            }
            val bw = 152f * scale
            val bh = 44f * scale
            val bx = topRect.right - bw - 18f * scale
            val by = topRect.top + (topCardHeight - bh) * 0.5f
            val bRect = RectF(bx, by, bx + bw, by + bh)
            badgeFillPaint.color = bg
            canvas.drawRoundRect(bRect, 14f * scale, 14f * scale, badgeFillPaint)
            canvas.drawText(label, bRect.centerX(), bRect.centerY() + calloutTextPaint.textSize * 0.34f, calloutTextPaint)
        } else {
            val velStr = String.format(Locale.US, "%.2f м/с", abs(frame.velocityMps))
            val velW = metricValuePaint.measureText(velStr)
            canvas.drawText(
                velStr,
                topRect.right - velW - 20f * scale,
                topRect.top + 48f * scale,
                metricValuePaint
            )
            val driftStr = String.format(Locale.US, "Смещение: %+.1f см", frame.barDriftCm)
            val driftW = subtitleTextPaint.measureText(driftStr)
            canvas.drawText(
                driftStr,
                topRect.right - driftW - 20f * scale,
                topRect.top + 80f * scale,
                subtitleTextPaint
            )
        }

        // Bottom Telemetry Bar
        val botHeight = 76f * scale
        val botRect = RectF(margin, height - margin - botHeight, width - margin, height - margin)
        canvas.drawRoundRect(botRect, 18f * scale, 18f * scale, hudCardPaint)
        canvas.drawRoundRect(botRect, 18f * scale, 18f * scale, hudBorderPaint)

        val metricsLine = when (result.detectedLift) {
            LiftType.SQUAT, LiftType.AUTO -> {
                val d = frame.primaryAngleDeg?.let { PowerliftingAnalyzer.formatSignedDeg(it) } ?: "—"
                val t = frame.secondaryAngleDeg?.let { "${it.toInt()}°" } ?: "—"
                val k = frame.kneeAngleDeg?.let { "${it.toInt()}°" } ?: "—"
                "Параллель: $d   |   Корпус: $t   |   Колено: $k"
            }
            LiftType.BENCH -> {
                val e = frame.primaryAngleDeg?.let { "${it.toInt()}°" } ?: "—"
                val f = frame.secondaryAngleDeg?.let { "${it.toInt()}°" } ?: "—"
                val v = String.format(Locale.US, "%.2f м/с", abs(frame.velocityMps))
                "Локоть: $e   |   Предплечье: $f   |   V: $v"
            }
            LiftType.DEADLIFT -> {
                val b = frame.primaryAngleDeg?.let { "${it.toInt()}°" } ?: "—"
                val h = frame.secondaryAngleDeg?.let { "${it.toInt()}°" } ?: "—"
                val k = frame.kneeAngleDeg?.let { "${it.toInt()}°" } ?: "—"
                "Спина: $b   |   Таз: $h   |   Колено: $k"
            }
        }

        val textW = subtitleTextPaint.measureText(metricsLine)
        val cx = botRect.centerX() - textW * 0.5f
        canvas.drawText(metricsLine, cx.coerceAtLeast(botRect.left + 14f * scale), botRect.centerY() + 7f * scale, subtitleTextPaint)
    }

    private fun phaseColor(phase: MovementPhase): Int = when (phase) {
        MovementPhase.ECCENTRIC -> Color.rgb(34, 211, 238) // Cyan
        MovementPhase.BOTTOM_PAUSE -> Color.rgb(250, 204, 21) // Yellow
        MovementPhase.CONCENTRIC -> Color.rgb(249, 115, 22) // Orange
        MovementPhase.LOCKOUT -> Color.rgb(74, 222, 128) // Green
        MovementPhase.IDLE -> Color.rgb(148, 163, 184) // Slate
    }
}
