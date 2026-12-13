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
import com.liftlens.app.domain.model.AppStrings
import com.liftlens.app.domain.model.BodySide
import com.liftlens.app.domain.model.CameraView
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
 * Draws high-contrast powerlifting telemetry onto a transparent Android Canvas:
 * - Multi-rep color-coded glowing bar path + vertical plumb line + live bar speed tag
 * - Dark-outlined pose skeleton (both sides + torso crossbars) + squat parallel line
 * - Crisp joint angle arcs & callout pills (depth, torso, knee, elbow, back)
 * - Always-visible live bar velocity (m/s), drift (cm), rep/phase HUD, and floating verdict pill
 */
class OverlayRenderer(
    private val width: Int,
    private val height: Int,
    private val result: SetAnalysisResult,
    private val config: AnalysisConfig
) {
    private val scale = min(width, height) / 720f

    private val boneCasingPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.argb(175, 10, 14, 20)
        strokeWidth = 9.5f * scale
        style = Paint.Style.STROKE
        strokeCap = Paint.Cap.ROUND
    }

    private val bonePaintActive = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.argb(245, 248, 250, 252)
        strokeWidth = 5.2f * scale
        style = Paint.Style.STROKE
        strokeCap = Paint.Cap.ROUND
    }

    private val bonePaintFar = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.argb(140, 148, 163, 184)
        strokeWidth = 3.6f * scale
        style = Paint.Style.STROKE
        strokeCap = Paint.Cap.ROUND
    }

    private val highlightSegmentPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        strokeWidth = 8.5f * scale
        style = Paint.Style.STROKE
        strokeCap = Paint.Cap.ROUND
    }

    private val jointFillPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.rgb(34, 211, 238)
        style = Paint.Style.FILL
    }

    private val elbowJointFillPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.rgb(250, 204, 21)
        style = Paint.Style.FILL
    }

    private val anchorGreenPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.rgb(74, 222, 128)
        strokeWidth = 5.0f * scale
        style = Paint.Style.STROKE
        strokeCap = Paint.Cap.ROUND
    }

    private val anchorGreenFillPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.rgb(74, 222, 128)
        style = Paint.Style.FILL
    }

    private val barSpanPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.argb(195, 224, 242, 254)
        strokeWidth = 4.5f * scale
        style = Paint.Style.STROKE
        strokeCap = Paint.Cap.ROUND
    }

    private val jointStrokePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.WHITE
        strokeWidth = 2.6f * scale
        style = Paint.Style.STROKE
    }

    private val plumbLinePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.argb(175, 226, 232, 240)
        strokeWidth = 2.8f * scale
        style = Paint.Style.STROKE
        pathEffect = DashPathEffect(floatArrayOf(12f * scale, 10f * scale), 0f)
    }

    private val parallelLinePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.argb(235, 250, 204, 21)
        strokeWidth = 3.6f * scale
        style = Paint.Style.STROKE
        pathEffect = DashPathEffect(floatArrayOf(10f * scale, 8f * scale), 0f)
    }

    private val ghostPathPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.argb(95, 203, 213, 225)
        strokeWidth = 4.2f * scale
        style = Paint.Style.STROKE
        strokeCap = Paint.Cap.ROUND
        strokeJoin = Paint.Join.ROUND
    }

    private val barGlowPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        strokeWidth = 14f * scale
        style = Paint.Style.STROKE
        strokeCap = Paint.Cap.ROUND
        strokeJoin = Paint.Join.ROUND
    }

    private val barCorePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        strokeWidth = 6.2f * scale
        style = Paint.Style.STROKE
        strokeCap = Paint.Cap.ROUND
        strokeJoin = Paint.Join.ROUND
    }

    private val hudCardPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.argb(198, 13, 17, 23)
        style = Paint.Style.FILL
    }

    private val hudBorderPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.argb(125, 148, 163, 184)
        strokeWidth = 1.8f * scale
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

    private val velocityValuePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.rgb(34, 211, 238)
        textSize = 28f * scale
        typeface = Typeface.create(Typeface.DEFAULT, Typeface.BOLD)
    }

    private val calloutTextPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.WHITE
        textSize = 23f * scale
        typeface = Typeface.create(Typeface.DEFAULT, Typeface.BOLD)
        textAlign = Paint.Align.CENTER
    }

    private val smallPillTextPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.WHITE
        textSize = 19f * scale
        typeface = Typeface.create(Typeface.DEFAULT, Typeface.BOLD)
        textAlign = Paint.Align.CENTER
    }

    private val arcPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.argb(235, 34, 211, 238)
        strokeWidth = 4.2f * scale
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

        // 1. Subtle ghost trajectories for completed previous reps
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

        // 2. Only draw active bar trajectory inside an actual rep (no wild IDLE grey lines!)
        val activeRepObj = result.reps.firstOrNull { it.repNumber == activeRep }
        if (activeRepObj != null) {
            val trailStart = activeRepObj.startFrameIdx

            // Vertical plumb line from rep start bar X
            val startPt = frames.getOrNull(trailStart)?.barPoint
            if (startPt != null) {
                val rx = startPt.x * width
                val topY = (startPt.y * height - height * 0.12f).coerceAtLeast(height * 0.12f)
                val botY = (startPt.y * height + height * 0.45f).coerceAtMost(height * 0.88f)
                canvas.drawLine(rx, topY, rx, botY, plumbLinePaint)
            }

            // 3. Phase-colored glowing bar trajectory up to currentIdx (break across jumps or dropouts)
            var prevPt: Point2D? = null
            var prevTs = -1L
            for (i in trailStart..currentIdx) {
                val f = frames[i]
                val pt = f.barPoint
                if (pt == null) {
                    prevPt = null
                    continue
                }
                if (prevPt != null && prevTs >= 0L) {
                    val jump = kotlin.math.hypot(pt.x - prevPt.x, pt.y - prevPt.y)
                    val dtUs = f.timestampUs - prevTs
                    if (jump <= 0.09f && dtUs in 0L..250_000L) {
                        val color = phaseColor(f.phase)
                        barGlowPaint.color = Color.argb(95, Color.red(color), Color.green(color), Color.blue(color))
                        barCorePaint.color = color
                        canvas.drawLine(prevPt.x * width, prevPt.y * height, pt.x * width, pt.y * height, barGlowPaint)
                        canvas.drawLine(prevPt.x * width, prevPt.y * height, pt.x * width, pt.y * height, barCorePaint)
                    }
                }
                prevPt = pt
                prevTs = f.timestampUs
            }
        }

        // 4. Current bar reticle + live speed tag next to bar
        val bar = currentFrame.barPoint
        if (bar != null) {
            val bx = bar.x * width
            val by = bar.y * height
            val col = phaseColor(currentFrame.phase)
            badgeFillPaint.color = Color.argb(105, Color.red(col), Color.green(col), Color.blue(col))
            canvas.drawCircle(bx, by, 20f * scale, badgeFillPaint)
            badgeFillPaint.color = col
            canvas.drawCircle(bx, by, 9.5f * scale, badgeFillPaint)
            canvas.drawCircle(bx, by, 9.5f * scale, jointStrokePaint)

            val vel = currentFrame.velocityMps
            if (vel != null && abs(vel) >= 0.06f) {
                val speedTag = String.format(Locale.US, "%.2f %s", abs(vel), AppStrings.unitMps(config.language))
                drawPill(
                    canvas = canvas,
                    cx = bx + 68f * scale,
                    cy = by - 26f * scale,
                    text = speedTag,
                    bgColor = Color.argb(215, 15, 23, 42),
                    textPaint = smallPillTextPaint
                )
            }
        }
    }

    private fun drawSkeleton(canvas: Canvas, pose: PoseLandmarks, frame: AnalyzedFrame) {
        // Bench Press: do NOT draw lower-body/torso skeleton (distracting & noisy on supine bench).
        // Highlight only clean arms, elbows, wrists, and barbell line.
        if (result.detectedLift == LiftType.BENCH) {
            drawBenchArms(canvas, pose, frame)
            return
        }

        val active = result.activeSide
        val far = if (active == BodySide.LEFT) BodySide.RIGHT else BodySide.LEFT

        // Torso cross-bars (visible in 3/4 and front views)
        drawBone(canvas, pose.leftShoulder, pose.rightShoulder, bonePaintFar, withCasing = false)
        drawBone(canvas, pose.leftHip, pose.rightHip, bonePaintFar, withCasing = false)

        // Far side softly
        drawSideBones(canvas, pose, far, bonePaintFar, drawJoints = false)
        // Active side crisply with dark casing
        drawSideBones(canvas, pose, active, bonePaintActive, drawJoints = true)

        // Lift-specific highlighted segments (with opposite-side fallback if occluded)
        val hip = pose.hip(active) ?: pose.leftHip ?: pose.rightHip
        val knee = pose.knee(active) ?: pose.leftKnee ?: pose.rightKnee
        val shoulder = pose.shoulder(active) ?: pose.leftShoulder ?: pose.rightShoulder

        when (result.detectedLift) {
            LiftType.SQUAT, LiftType.AUTO -> {
                if (hip != null && knee != null) {
                    // Horizontal parallel reference line through knee
                    val ky = knee.y * height
                    val kx = knee.x * width
                    val span = width * 0.22f
                    canvas.drawLine(kx - span, ky, kx + span, ky, parallelLinePaint)

                    val depth = frame.primaryAngleDeg
                    highlightSegmentPaint.color = when {
                        depth != null && depth <= -2f -> Color.rgb(74, 222, 128)
                        depth != null && depth <= 2.5f -> Color.rgb(250, 204, 21)
                        else -> Color.rgb(56, 189, 248)
                    }
                    canvas.drawLine(hip.x * width, hip.y * height, knee.x * width, knee.y * height, boneCasingPaint)
                    canvas.drawLine(hip.x * width, hip.y * height, knee.x * width, knee.y * height, highlightSegmentPaint)
                }
            }
            LiftType.DEADLIFT -> {
                if (hip != null && shoulder != null) {
                    highlightSegmentPaint.color = Color.rgb(249, 115, 22)
                    canvas.drawLine(hip.x * width, hip.y * height, shoulder.x * width, shoulder.y * height, boneCasingPaint)
                    canvas.drawLine(hip.x * width, hip.y * height, shoulder.x * width, shoulder.y * height, highlightSegmentPaint)
                }
            }
            LiftType.BENCH -> Unit
        }
    }

    private fun drawBenchArms(canvas: Canvas, pose: PoseLandmarks, frame: AnalyzedFrame) {
        val barY = frame.barPoint?.y
        fun isValidForearm(e: Point2D?, w: Point2D?): Boolean {
            if (e == null || w == null) return false
            if (w.y > e.y + 0.025f) return false
            if (barY != null && abs(w.y - barY) > 0.08f) return false
            return kotlin.math.hypot(w.x - e.x, w.y - e.y) <= 0.32f
        }

        if (result.cameraView == CameraView.PROFILE) {
            val active = result.activeSide
            val shoulder = pose.shoulder(active) ?: pose.leftShoulder ?: pose.rightShoulder
            val elbow = pose.elbow(active) ?: pose.leftElbow ?: pose.rightElbow
            val wrist = pose.wrist(active) ?: pose.leftWrist ?: pose.rightWrist

            drawBone(canvas, shoulder, elbow, bonePaintActive, withCasing = true)
            if (isValidForearm(elbow, wrist)) {
                val ex = elbow!!.x * width
                val ey = elbow.y * height
                canvas.drawLine(ex, ey - height * 0.18f, ex, ey + height * 0.04f, parallelLinePaint)
                highlightSegmentPaint.color = Color.rgb(34, 211, 238)
                canvas.drawLine(ex, ey, wrist!!.x * width, wrist.y * height, boneCasingPaint)
                canvas.drawLine(ex, ey, wrist.x * width, wrist.y * height, highlightSegmentPaint)
            }
            if (shoulder != null) drawJointDot(canvas, shoulder, 8.0f * scale, jointFillPaint)
            if (elbow != null) drawJointDot(canvas, elbow, 10.0f * scale, elbowJointFillPaint)
            if (wrist != null) drawJointDot(canvas, wrist, 8.5f * scale, jointFillPaint)
            val hip = pose.hip(active) ?: pose.leftHip ?: pose.rightHip
            if (hip != null) {
                val hx = hip.x * width; val hy = hip.y * height; val hw = 26f * scale
                canvas.drawLine(hx - hw, hy, hx + hw, hy, boneCasingPaint)
                canvas.drawLine(hx - hw, hy, hx + hw, hy, anchorGreenPaint)
                drawJointDot(canvas, hip, 6.0f * scale, anchorGreenFillPaint)
            }
            val ankle = pose.ankle(active) ?: pose.leftAnkle ?: pose.rightAnkle
            if (ankle != null) {
                val ax = ankle.x * width; val ay = ankle.y * height; val fw = 20f * scale
                canvas.drawLine(ax - fw, ay, ax + fw, ay, boneCasingPaint)
                canvas.drawLine(ax - fw, ay, ax + fw, ay, anchorGreenPaint)
                drawJointDot(canvas, ankle, 5.5f * scale, anchorGreenFillPaint)
            }
            return
        }

        // Front / 3/4 view: highlight ONLY clean forearms, elbows, wrists, barbell span,
        // plus calm minimal hip-seat and foot-placement anchors (no noisy leg/torso skeleton).
        val lw = pose.leftWrist
        val rw = pose.rightWrist
        val le = pose.leftElbow
        val re = pose.rightElbow

        val leftOk = isValidForearm(le, lw)
        val rightOk = isValidForearm(re, rw)

        // Crisp level barbell span connecting both wrists (reject crooked/diagonal lines)
        if (leftOk && rightOk && abs(lw!!.y - rw!!.y) <= 0.045f && abs(lw.x - rw.x) >= 0.12f) {
            canvas.drawLine(lw.x * width, lw.y * height, rw.x * width, rw.y * height, boneCasingPaint)
            canvas.drawLine(lw.x * width, lw.y * height, rw.x * width, rw.y * height, barSpanPaint)
        }

        for ((el, wr) in listOf(le to lw, re to rw)) {
            if (!isValidForearm(el, wr)) continue
            highlightSegmentPaint.color = Color.rgb(34, 211, 238)
            canvas.drawLine(el!!.x * width, el.y * height, wr!!.x * width, wr.y * height, boneCasingPaint)
            canvas.drawLine(el.x * width, el.y * height, wr.x * width, wr.y * height, highlightSegmentPaint)
            drawJointDot(canvas, el, 10.0f * scale, elbowJointFillPaint)
            drawJointDot(canvas, wr, 8.0f * scale, jointFillPaint)
        }

        // Calm bench-contact hip seat marker (horizontal tick under hip midpoint)
        val hipCenter = when {
            pose.leftHip != null && pose.rightHip != null -> Point2D(
                (pose.leftHip.x + pose.rightHip.x) * 0.5f,
                (pose.leftHip.y + pose.rightHip.y) * 0.5f,
                min(pose.leftHip.confidence, pose.rightHip.confidence)
            )
            else -> pose.leftHip ?: pose.rightHip
        }
        if (hipCenter != null) {
            val hx = hipCenter.x * width
            val hy = hipCenter.y * height
            val halfW = 30f * scale
            canvas.drawLine(hx - halfW, hy, hx + halfW, hy, boneCasingPaint)
            canvas.drawLine(hx - halfW, hy, hx + halfW, hy, anchorGreenPaint)
            drawJointDot(canvas, hipCenter, 6.0f * scale, anchorGreenFillPaint)
        }

        // Calm foot-placement ground pads (ankle stability markers without drawing tangled leg bones)
        for (ankle in listOfNotNull(pose.leftAnkle, pose.rightAnkle)) {
            if (hipCenter != null && ankle.y < hipCenter.y + 0.03f) continue
            val ax = ankle.x * width
            val ay = ankle.y * height
            val halfW = 20f * scale
            canvas.drawLine(ax - halfW, ay, ax + halfW, ay, boneCasingPaint)
            canvas.drawLine(ax - halfW, ay, ax + halfW, ay, anchorGreenPaint)
            drawJointDot(canvas, ankle, 5.5f * scale, anchorGreenFillPaint)
        }
    }

    private fun drawJointDot(canvas: Canvas, pt: Point2D, radius: Float, fillPaint: Paint) {
        val jx = pt.x * width
        val jy = pt.y * height
        canvas.drawCircle(jx, jy, radius, fillPaint)
        canvas.drawCircle(jx, jy, radius, jointStrokePaint)
    }

    private fun drawBone(canvas: Canvas, a: Point2D?, b: Point2D?, paint: Paint, withCasing: Boolean) {
        if (a == null || b == null) return
        val x1 = a.x * width
        val y1 = a.y * height
        val x2 = b.x * width
        val y2 = b.y * height
        if (withCasing) canvas.drawLine(x1, y1, x2, y2, boneCasingPaint)
        canvas.drawLine(x1, y1, x2, y2, paint)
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

        drawBone(canvas, shoulder, elbow, paint, drawJoints)
        drawBone(canvas, elbow, wrist, paint, drawJoints)
        drawBone(canvas, shoulder, hip, paint, drawJoints)
        drawBone(canvas, hip, knee, paint, drawJoints)
        drawBone(canvas, knee, ankle, paint, drawJoints)
        drawBone(canvas, ankle, heel, paint, drawJoints)
        drawBone(canvas, heel, toe, paint, drawJoints)

        if (drawJoints) {
            val joints = listOfNotNull(shoulder, elbow, wrist, hip, knee, ankle)
            for (j in joints) {
                val jx = j.x * width
                val jy = j.y * height
                canvas.drawCircle(jx, jy, 8.0f * scale, jointFillPaint)
                canvas.drawCircle(jx, jy, 8.0f * scale, jointStrokePaint)
            }
        }
    }

    private fun drawAngleCallouts(canvas: Canvas, pose: PoseLandmarks, frame: AnalyzedFrame) {
        val side = result.activeSide
        val hip = pose.hip(side) ?: pose.leftHip ?: pose.rightHip
        val knee = pose.knee(side) ?: pose.leftKnee ?: pose.rightKnee
        val shoulder = pose.shoulder(side) ?: pose.leftShoulder ?: pose.rightShoulder
        val elbow = pose.elbow(side) ?: pose.leftElbow ?: pose.rightElbow
        val wrist = pose.wrist(side) ?: pose.leftWrist ?: pose.rightWrist
        val ankle = pose.ankle(side) ?: pose.leftAnkle ?: pose.rightAnkle

        when (result.detectedLift) {
            LiftType.SQUAT, LiftType.AUTO -> {
                val depth = frame.primaryAngleDeg
                if (depth != null && hip != null && knee != null) {
                    val midX = ((hip.x + knee.x) * 0.5f) * width
                    val midY = ((hip.y + knee.y) * 0.5f) * height - 30f * scale
                    val bg = when {
                        depth <= -2f -> Color.argb(230, 22, 163, 74)
                        depth <= 2.5f -> Color.argb(230, 202, 138, 4)
                        else -> Color.argb(220, 30, 41, 59)
                    }
                    drawPill(canvas, midX, midY, PowerliftingAnalyzer.formatSignedDeg(depth), bg, calloutTextPaint)
                }
                val kneeDeg = frame.kneeAngleDeg
                if (kneeDeg != null && hip != null && knee != null && ankle != null) {
                    drawJointArc(canvas, hip, knee, ankle, 34f * scale)
                    drawPill(
                        canvas,
                        knee.x * width + 44f * scale,
                        knee.y * height + 22f * scale,
                        "${kneeDeg.toInt()}°",
                        Color.argb(210, 14, 116, 144),
                        smallPillTextPaint
                    )
                }
                val torsoDeg = frame.secondaryAngleDeg
                if (torsoDeg != null && hip != null && shoulder != null && torsoDeg > 10f) {
                    drawPill(
                        canvas,
                        ((hip.x + shoulder.x) * 0.5f) * width - 38f * scale,
                        ((hip.y + shoulder.y) * 0.5f) * height,
                        "${torsoDeg.toInt()}°",
                        Color.argb(210, 51, 65, 85),
                        smallPillTextPaint
                    )
                }
            }
            LiftType.BENCH -> {
                if (result.cameraView == CameraView.PROFILE) {
                    val elbowDeg = frame.primaryAngleDeg
                    if (elbowDeg != null && shoulder != null && elbow != null && wrist != null) {
                        drawJointArc(canvas, shoulder, elbow, wrist, 32f * scale)
                        drawPill(
                            canvas,
                            elbow.x * width,
                            elbow.y * height + 36f * scale,
                            "${elbowDeg.toInt()}°",
                            Color.argb(225, 14, 116, 144),
                            calloutTextPaint
                        )
                    }
                } else {
                    // Front / 3/4 bench: show clean forearm tilt angle next to each visible elbow
                    val aspectRatio = width.toFloat() / height.toFloat().coerceAtLeast(1f)
                    val pairs = listOf(pose.leftElbow to pose.leftWrist, pose.rightElbow to pose.rightWrist)
                    for ((el, wr) in pairs) {
                        if (el == null || wr == null || wr.y > el.y + 0.06f) continue
                        val tilt = com.liftlens.app.domain.biomechanics.GeometryUtils.angleFromVerticalUpDeg(el, wr, aspectRatio)
                        if (tilt <= 60f) {
                            val offsetX = if (el.x < 0.5f) -36f * scale else 36f * scale
                            drawPill(
                                canvas,
                                el.x * width + offsetX,
                                el.y * height + 6f * scale,
                                "${tilt.toInt()}°",
                                Color.argb(215, 14, 116, 144),
                                smallPillTextPaint
                            )
                        }
                    }
                }
            }
            LiftType.DEADLIFT -> {
                val backDeg = frame.primaryAngleDeg
                if (backDeg != null && hip != null && shoulder != null) {
                    val mx = ((hip.x + shoulder.x) * 0.5f) * width
                    val my = ((hip.y + shoulder.y) * 0.5f) * height - 26f * scale
                    drawPill(canvas, mx, my, "${backDeg.toInt()}°", Color.argb(225, 194, 65, 12), calloutTextPaint)
                }
                val hipDeg = frame.secondaryAngleDeg
                if (hipDeg != null && shoulder != null && hip != null && knee != null) {
                    drawJointArc(canvas, shoulder, hip, knee, 34f * scale)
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

    private fun drawPill(canvas: Canvas, cx: Float, cy: Float, text: String, bgColor: Int, textPaint: Paint) {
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

    private fun drawHud(canvas: Canvas, frame: AnalyzedFrame) {
        val lang = config.language
        val margin = 18f * scale
        val topCardHeight = 104f * scale
        val topRect = RectF(margin, margin, width - margin, margin + topCardHeight)
        canvas.drawRoundRect(topRect, 20f * scale, 20f * scale, hudCardPaint)
        canvas.drawRoundRect(topRect, 20f * scale, 20f * scale, hudBorderPaint)

        // Left side: Exercise + Rep # + Phase
        val repText = AppStrings.hudRepLine(frame.repNumber, result.reps.size, frame.phase, lang)
        canvas.drawText(
            AppStrings.liftShort(result.detectedLift, lang).uppercase(Locale.getDefault()),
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

        // Right side: ALWAYS display live bar velocity & drift (never hidden by verdict badge!)
        val velStr = frame.velocityMps?.let {
            String.format(Locale.US, "%.2f %s", abs(it), AppStrings.unitMps(lang))
        } ?: "—"
        val velW = velocityValuePaint.measureText(velStr)
        canvas.drawText(
            velStr,
            topRect.right - velW - 20f * scale,
            topRect.top + 44f * scale,
            velocityValuePaint
        )
        val driftStr = AppStrings.hudDriftLine(frame.barDriftCm, lang)
        val driftW = subtitleTextPaint.measureText(driftStr)
        canvas.drawText(
            driftStr,
            topRect.right - driftW - 20f * scale,
            topRect.top + 78f * scale,
            subtitleTextPaint
        )

        // Floating Verdict Pill cleanly positioned below top HUD card (does not cover velocity!)
        val verdict = frame.instantVerdict
        if (verdict != null) {
            val label = AppStrings.verdictHudBadge(verdict, lang)
            val bg = when (verdict) {
                Verdict.GOOD_LIFT -> Color.argb(235, 22, 163, 74)
                Verdict.BORDERLINE -> Color.argb(235, 202, 138, 4)
                Verdict.NO_LIFT -> Color.argb(235, 220, 38, 38)
                Verdict.INSUFFICIENT_DATA -> Color.argb(235, 100, 116, 139)
            }
            val bw = 178f * scale
            val bh = 42f * scale
            val bx = topRect.right - bw
            val by = topRect.bottom + 10f * scale
            val bRect = RectF(bx, by, bx + bw, by + bh)
            badgeFillPaint.color = bg
            canvas.drawRoundRect(bRect, 14f * scale, 14f * scale, badgeFillPaint)
            canvas.drawText(label, bRect.centerX(), bRect.centerY() + calloutTextPaint.textSize * 0.34f, calloutTextPaint)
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
                AppStrings.hudBottomSquat(d, t, k, lang)
            }
            LiftType.BENCH -> {
                val e = frame.primaryAngleDeg?.let { "${it.toInt()}°" } ?: "—"
                val f = frame.secondaryAngleDeg?.let { "${it.toInt()}°" } ?: "—"
                val v = frame.velocityMps?.let {
                    String.format(Locale.US, "%.2f %s", abs(it), AppStrings.unitMps(lang))
                } ?: "—"
                AppStrings.hudBottomBench(e, f, v, lang)
            }
            LiftType.DEADLIFT -> {
                val b = frame.primaryAngleDeg?.let { "${it.toInt()}°" } ?: "—"
                val h = frame.secondaryAngleDeg?.let { "${it.toInt()}°" } ?: "—"
                val k = frame.kneeAngleDeg?.let { "${it.toInt()}°" } ?: "—"
                AppStrings.hudBottomDeadlift(b, h, k, lang)
            }
        }

        val textW = subtitleTextPaint.measureText(metricsLine)
        val cx = botRect.centerX() - textW * 0.5f
        canvas.drawText(metricsLine, cx.coerceAtLeast(botRect.left + 14f * scale), botRect.centerY() + 7f * scale, subtitleTextPaint)
    }

    private fun phaseColor(phase: MovementPhase): Int = when (phase) {
        MovementPhase.ECCENTRIC -> Color.rgb(34, 211, 238)
        MovementPhase.BOTTOM_PAUSE -> Color.rgb(250, 204, 21)
        MovementPhase.CONCENTRIC -> Color.rgb(249, 115, 22)
        MovementPhase.LOCKOUT -> Color.rgb(74, 222, 128)
        MovementPhase.IDLE -> Color.rgb(148, 163, 184)
    }
}
