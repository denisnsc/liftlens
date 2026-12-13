package com.liftlens.app.vision

import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Path
import android.graphics.PorterDuff
import android.graphics.RectF
import com.liftlens.app.domain.biomechanics.common.BiomechanicsCommon
import com.liftlens.app.domain.localization.JvmXmlTextProvider
import com.liftlens.app.domain.localization.TextProvider
import com.liftlens.app.domain.model.AnalysisConfig
import com.liftlens.app.domain.model.AnalyzedFrame
import com.liftlens.app.domain.model.LiftType
import com.liftlens.app.domain.model.Point2D
import com.liftlens.app.domain.model.SetAnalysisResult
import com.liftlens.app.domain.model.Verdict
import com.liftlens.app.vision.overlay.BenchOverlay
import com.liftlens.app.vision.overlay.DeadliftOverlay
import com.liftlens.app.vision.overlay.OverlayStyles
import com.liftlens.app.vision.overlay.SquatOverlay
import java.util.Locale
import kotlin.math.abs
import kotlin.math.hypot

/**
 * Common video telemetry overlay coordinator:
 * - Multi-rep color-coded glowing bar path + vertical plumb line + live bar speed tag
 * - Delegates lift-specific anatomy & angle rendering to [SquatOverlay], [BenchOverlay], [DeadliftOverlay]
 * - Draws top HUD (always-visible velocity & drift), floating verdict pill, and bottom telemetry bar
 */
class OverlayRenderer(
    private val width: Int,
    private val height: Int,
    private val result: SetAnalysisResult,
    private val config: AnalysisConfig,
    private val texts: TextProvider = JvmXmlTextProvider.forLanguage(config.language)
) {
    private val styles = OverlayStyles(width, height)

    fun renderFrame(canvas: Canvas, timestampUs: Long) {
        canvas.drawColor(Color.TRANSPARENT, PorterDuff.Mode.CLEAR)
        if (result.frames.isEmpty()) return

        val frameIdx = findClosestFrameIndex(timestampUs)
        val frame = result.frames[frameIdx]

        if (config.drawBarPath) {
            drawBarTrajectory(canvas, frameIdx, frame)
        }
        if (config.drawSkeleton && frame.pose != null) {
            when (result.detectedLift) {
                LiftType.SQUAT, LiftType.AUTO -> SquatOverlay.drawSkeleton(canvas, styles, frame.pose, frame, result.activeSide)
                LiftType.BENCH -> BenchOverlay.drawSkeleton(canvas, styles, frame.pose, frame, result.activeSide, result.cameraView)
                LiftType.DEADLIFT -> DeadliftOverlay.drawSkeleton(canvas, styles, frame.pose, frame, result.activeSide)
            }
        }
        if (config.drawAngles && frame.pose != null) {
            when (result.detectedLift) {
                LiftType.SQUAT, LiftType.AUTO -> SquatOverlay.drawAngles(canvas, styles, frame.pose, frame, result.activeSide)
                LiftType.BENCH -> BenchOverlay.drawAngles(canvas, styles, frame.pose, frame, result.activeSide, result.cameraView)
                LiftType.DEADLIFT -> DeadliftOverlay.drawAngles(canvas, styles, frame.pose, frame, result.activeSide)
            }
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
                if (started) canvas.drawPath(path, styles.ghostPathPaint)
            }
        }

        // 2. Active rep bar path + vertical plumb line
        val activeRepObj = result.reps.firstOrNull { it.repNumber == activeRep }
        if (activeRepObj != null) {
            val trailStart = activeRepObj.startFrameIdx
            val startPt = frames.getOrNull(trailStart)?.barPoint
            if (startPt != null) {
                val rx = startPt.x * width
                val topY = (startPt.y * height - height * 0.12f).coerceAtLeast(height * 0.12f)
                val botY = (startPt.y * height + height * 0.45f).coerceAtMost(height * 0.88f)
                canvas.drawLine(rx, topY, rx, botY, styles.plumbLinePaint)
            }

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
                    val jump = hypot(pt.x - prevPt.x, pt.y - prevPt.y)
                    val dtUs = f.timestampUs - prevTs
                    if (jump <= 0.09f && dtUs in 0L..250_000L) {
                        val color = styles.phaseColor(f.phase)
                        styles.barGlowPaint.color = Color.argb(95, Color.red(color), Color.green(color), Color.blue(color))
                        styles.barCorePaint.color = color
                        canvas.drawLine(prevPt.x * width, prevPt.y * height, pt.x * width, pt.y * height, styles.barGlowPaint)
                        canvas.drawLine(prevPt.x * width, prevPt.y * height, pt.x * width, pt.y * height, styles.barCorePaint)
                    }
                }
                prevPt = pt
                prevTs = f.timestampUs
            }
        }

        // 3. Current bar reticle + live speed tag
        val bar = currentFrame.barPoint
        if (bar != null) {
            val bx = bar.x * width
            val by = bar.y * height
            val col = styles.phaseColor(currentFrame.phase)
            styles.badgeFillPaint.color = Color.argb(105, Color.red(col), Color.green(col), Color.blue(col))
            canvas.drawCircle(bx, by, 20f * styles.scale, styles.badgeFillPaint)
            styles.badgeFillPaint.color = col
            canvas.drawCircle(bx, by, 9.5f * styles.scale, styles.badgeFillPaint)
            canvas.drawCircle(bx, by, 9.5f * styles.scale, styles.jointStrokePaint)

            val vel = currentFrame.velocityMps
            if (vel != null && abs(vel) >= 0.06f) {
                val speedTag = String.format(Locale.US, "%.2f %s", abs(vel), texts.unitMps())
                styles.drawPill(
                    canvas = canvas,
                    cx = bx + 68f * styles.scale,
                    cy = by - 26f * styles.scale,
                    text = speedTag,
                    bgColor = Color.argb(215, 15, 23, 42),
                    textPaint = styles.smallPillTextPaint
                )
            }
        }
    }

    private fun drawHud(canvas: Canvas, frame: AnalyzedFrame) {
        val sc = styles.scale
        val margin = 18f * sc
        val topCardHeight = 104f * sc
        val topRect = RectF(margin, margin, width - margin, margin + topCardHeight)
        canvas.drawRoundRect(topRect, 20f * sc, 20f * sc, styles.hudCardPaint)
        canvas.drawRoundRect(topRect, 20f * sc, 20f * sc, styles.hudBorderPaint)

        // Left: Exercise + Rep/Phase
        val phaseText = texts.phaseLabel(frame.phase)
        val repText = if (frame.repNumber != null) {
            texts.get("hud_rep_active", frame.repNumber, result.reps.size, phaseText)
        } else {
            texts.get("hud_rep_idle", result.reps.size, phaseText)
        }
        canvas.drawText(
            texts.liftShort(result.detectedLift).uppercase(Locale.getDefault()),
            topRect.left + 20f * sc,
            topRect.top + 38f * sc,
            styles.titleTextPaint
        )
        canvas.drawText(repText, topRect.left + 20f * sc, topRect.top + 74f * sc, styles.subtitleTextPaint)

        // Right: Always-visible live bar velocity & drift
        val velStr = frame.velocityMps?.let {
            String.format(Locale.US, "%.2f %s", abs(it), texts.unitMps())
        } ?: "—"
        val velW = styles.velocityValuePaint.measureText(velStr)
        canvas.drawText(velStr, topRect.right - velW - 20f * sc, topRect.top + 44f * sc, styles.velocityValuePaint)

        val driftFormatted = String.format(Locale.US, "%+.1f", frame.barDriftCm)
        val driftStr = texts.get("hud_drift_line", driftFormatted)
        val driftW = styles.subtitleTextPaint.measureText(driftStr)
        canvas.drawText(driftStr, topRect.right - driftW - 20f * sc, topRect.top + 78f * sc, styles.subtitleTextPaint)

        // Floating Verdict Pill cleanly below top card
        val verdict = frame.instantVerdict
        if (verdict != null) {
            val label = texts.verdictHudBadge(verdict)
            val bg = when (verdict) {
                Verdict.GOOD_LIFT -> Color.argb(235, 22, 163, 74)
                Verdict.BORDERLINE -> Color.argb(235, 202, 138, 4)
                Verdict.NO_LIFT -> Color.argb(235, 220, 38, 38)
                Verdict.INSUFFICIENT_DATA -> Color.argb(235, 100, 116, 139)
            }
            val bw = 178f * sc
            val bh = 42f * sc
            val bx = topRect.right - bw
            val by = topRect.bottom + 10f * sc
            val bRect = RectF(bx, by, bx + bw, by + bh)
            styles.badgeFillPaint.color = bg
            canvas.drawRoundRect(bRect, 14f * sc, 14f * sc, styles.badgeFillPaint)
            canvas.drawText(label, bRect.centerX(), bRect.centerY() + styles.calloutTextPaint.textSize * 0.34f, styles.calloutTextPaint)
        }

        // Bottom Telemetry Bar
        val botHeight = 76f * sc
        val botRect = RectF(margin, height - margin - botHeight, width - margin, height - margin)
        canvas.drawRoundRect(botRect, 18f * sc, 18f * sc, styles.hudCardPaint)
        canvas.drawRoundRect(botRect, 18f * sc, 18f * sc, styles.hudBorderPaint)

        val metricsLine = when (result.detectedLift) {
            LiftType.SQUAT, LiftType.AUTO -> {
                val d = frame.primaryAngleDeg?.let { BiomechanicsCommon.formatSignedDeg(it) } ?: "—"
                val t = frame.secondaryAngleDeg?.let { "${it.toInt()}°" } ?: "—"
                val k = frame.kneeAngleDeg?.let { "${it.toInt()}°" } ?: "—"
                texts.get("hud_bottom_squat", d, t, k)
            }
            LiftType.BENCH -> {
                val e = frame.primaryAngleDeg?.let { "${it.toInt()}°" } ?: "—"
                val f = frame.secondaryAngleDeg?.let { "${it.toInt()}°" } ?: "—"
                val v = frame.velocityMps?.let {
                    String.format(Locale.US, "%.2f %s", abs(it), texts.unitMps())
                } ?: "—"
                texts.get("hud_bottom_bench", e, f, v)
            }
            LiftType.DEADLIFT -> {
                val b = frame.primaryAngleDeg?.let { "${it.toInt()}°" } ?: "—"
                val h = frame.secondaryAngleDeg?.let { "${it.toInt()}°" } ?: "—"
                val k = frame.kneeAngleDeg?.let { "${it.toInt()}°" } ?: "—"
                texts.get("hud_bottom_deadlift", b, h, k)
            }
        }

        val textW = styles.subtitleTextPaint.measureText(metricsLine)
        val cx = botRect.centerX() - textW * 0.5f
        canvas.drawText(metricsLine, cx.coerceAtLeast(botRect.left + 14f * sc), botRect.centerY() + 7f * sc, styles.subtitleTextPaint)
    }
}
