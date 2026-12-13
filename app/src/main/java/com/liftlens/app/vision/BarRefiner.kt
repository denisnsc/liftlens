package com.liftlens.app.vision

import android.graphics.Bitmap
import com.liftlens.app.domain.model.Point2D
import kotlin.math.abs
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.min

/**
 * Lightweight local contrast refiner for the barbell end-cap / sleeve region around the pose anchor.
 * Looks for a localized dark-or-bright circular sleeve centroid near the pose-estimated bar anchor
 * with strict distance gating so it smoothly locks onto the barbell end without ever jumping away.
 */
object BarRefiner {

    fun refineBarPoint(
        bitmap: Bitmap,
        poseAnchor: Point2D?,
        previousBar: Point2D?
    ): Point2D? {
        if (poseAnchor == null) return previousBar

        val w = bitmap.width
        val h = bitmap.height
        if (w < 32 || h < 32) return poseAnchor

        val cx = (poseAnchor.x * w).toInt().coerceIn(0, w - 1)
        val cy = (poseAnchor.y * h).toInt().coerceIn(0, h - 1)
        val searchRadius = (min(w, h) * 0.055f).toInt().coerceIn(8, 28)

        val x0 = max(2, cx - searchRadius)
        val y0 = max(2, cy - searchRadius)
        val x1 = min(w - 3, cx + searchRadius)
        val y1 = min(h - 3, cy + searchRadius)
        val rw = x1 - x0 + 1
        val rh = y1 - y0 + 1
        if (rw < 8 || rh < 8) return poseAnchor

        val pixels = IntArray(rw * rh)
        bitmap.getPixels(pixels, 0, rw, x0, y0, rw, rh)

        val luma = FloatArray(rw * rh)
        var meanLuma = 0f
        for (i in pixels.indices) {
            val c = pixels[i]
            val r = (c shr 16) and 0xFF
            val g = (c shr 8) and 0xFF
            val b = c and 0xFF
            val yVal = 0.299f * r + 0.587f * g + 0.114f * b
            luma[i] = yVal
            meanLuma += yVal
        }
        meanLuma /= pixels.size.coerceAtLeast(1)

        // Score candidate centers by radial symmetry contrast (barbell sleeve/collar center)
        val ringR = (searchRadius * 0.42f).toInt().coerceIn(3, 10)
        var bestScore = 0f
        var bestX = cx
        var bestY = cy

        val step = 2
        for (ly in ringR until (rh - ringR) step step) {
            for (lx in ringR until (rw - ringR) step step) {
                val centerVal = luma[ly * rw + lx]
                val nVal = luma[(ly - ringR) * rw + lx]
                val sVal = luma[(ly + ringR) * rw + lx]
                val wVal = luma[ly * rw + (lx - ringR)]
                val eVal = luma[ly * rw + (lx + ringR)]

                val ringAvg = (nVal + sVal + wVal + eVal) * 0.25f
                val ringSpread = abs(nVal - ringAvg) + abs(sVal - ringAvg) + abs(wVal - ringAvg) + abs(eVal - ringAvg)
                val radialContrast = abs(centerVal - ringAvg)
                // Prefer strong radial contrast with symmetric ring and closeness to poseAnchor
                val distFromAnchor = hypot((x0 + lx - cx).toFloat(), (y0 + ly - cy).toFloat()) / searchRadius.toFloat()
                val score = (radialContrast - ringSpread * 0.25f) * (1f - 0.35f * distFromAnchor)
                if (score > bestScore) {
                    bestScore = score
                    bestX = x0 + lx
                    bestY = y0 + ly
                }
            }
        }

        // Only blend toward refined center if radial contrast is genuinely strong
        if (bestScore < 26f) {
            return poseAnchor
        }

        val refinedX = bestX.toFloat() / w.toFloat()
        val refinedY = bestY.toFloat() / h.toFloat()

        // Blend gently with pose anchor (and gate jump vs previousBar) for rock-solid stability
        var outX = poseAnchor.x * 0.65f + refinedX * 0.35f
        var outY = poseAnchor.y * 0.65f + refinedY * 0.35f

        if (previousBar != null) {
            val jump = hypot(outX - previousBar.x, outY - previousBar.y)
            if (jump > 0.14f) {
                outX = poseAnchor.x
                outY = poseAnchor.y
            }
        }

        return Point2D(outX, outY, poseAnchor.confidence)
    }
}
