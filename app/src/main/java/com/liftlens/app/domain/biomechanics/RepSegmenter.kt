package com.liftlens.app.domain.biomechanics

import com.liftlens.app.domain.model.LiftType
import kotlin.math.abs
import kotlin.math.max
import kotlin.math.min

/**
 * Multi-rep segmentation engine for Squat, Bench Press, and Deadlift.
 * Handles 1 to N reps in a single video while accurately trimming walkout, unrack, bracing,
 * setup, and walking off the platform.
 */
object RepSegmenter {

    data class RawRepSegment(
        val repNumber: Int,
        val startIdx: Int,
        val turnaroundIdx: Int, // Bottom for Squat/Bench; Top Lockout for Deadlift
        val endIdx: Int,
        val pauseStartIdx: Int,
        val pauseEndIdx: Int
    )

    fun segmentReps(
        liftType: LiftType,
        barY: FloatArray,
        barX: FloatArray,
        timestampsUs: LongArray,
        validMask: BooleanArray,
        minRomNormY: Float,
        maxHorizSpanNormY: Float,
        aspectRatio: Float
    ): List<RawRepSegment> {
        val n = barY.size
        if (n < 6) return emptyList()

        // For Squat & Bench: rep goes high -> low -> high => turnaround is local MAXIMUM of screen Y.
        // For Deadlift: rep goes low -> high -> low => turnaround is local MINIMUM of screen Y.
        // Unify both into `signal` where turnaround is ALWAYS a local MAXIMUM.
        val isEccentricFirst = liftType != LiftType.DEADLIFT
        val signal = FloatArray(n) { i -> if (isEccentricFirst) barY[i] else -barY[i] }

        val validValues = ArrayList<Float>(n)
        for (i in 0 until n) {
            if (validMask[i]) validValues += signal[i]
        }
        if (validValues.size < 6) return emptyList()
        validValues.sort()

        val lowBaseline = validValues[(validValues.size * 0.12f).toInt().coerceIn(0, validValues.lastIndex)]
        val highPeak = validValues[(validValues.size * 0.96f).toInt().coerceIn(0, validValues.lastIndex)]
        val globalRange = highPeak - lowBaseline
        val effectiveMinRom = max(minRomNormY, globalRange * 0.34f)
        if (globalRange < minRomNormY) return emptyList()

        val minSeparationUs = 850_000L // at least 0.85s between distinct rep turnarounds

        // Step 1: Collect candidate local maxima of `signal`
        val candidates = mutableListOf<Int>()
        for (i in 1 until n - 1) {
            if (!validMask[i]) continue
            if (signal[i] >= signal[i - 1] && signal[i] >= signal[i + 1]) {
                val lo = max(0, i - 3)
                val hi = min(n - 1, i + 3)
                var isLocalMax = true
                for (j in lo..hi) {
                    if (validMask[j] && signal[j] > signal[i] + 1e-5f) {
                        isLocalMax = false
                        break
                    }
                }
                if (isLocalMax && (signal[i] - lowBaseline) >= effectiveMinRom * 0.72f) {
                    candidates += i
                }
            }
        }
        if (candidates.isEmpty()) return emptyList()

        // Step 2: Merge nearby candidates OR two ripples on the same lockout/pause plateau
        // (no true valley between them) so a long >0.85s deadlift hold never self-cancels in Step 3.
        val mergedPeaks = mutableListOf<Int>()
        for (idx in candidates) {
            if (mergedPeaks.isEmpty()) {
                mergedPeaks += idx
            } else {
                val last = mergedPeaks.last()
                val closeInTime = (timestampsUs[idx] - timestampsUs[last]) < minSeparationUs
                var minBetween = min(signal[last], signal[idx])
                for (j in last..idx) {
                    if (validMask[j] && signal[j] < minBetween) minBetween = signal[j]
                }
                val samePlateau = (min(signal[last], signal[idx]) - minBetween) < effectiveMinRom * 0.40f
                if (closeInTime || samePlateau) {
                    if (signal[idx] > signal[last]) {
                        mergedPeaks[mergedPeaks.lastIndex] = idx
                    }
                } else {
                    mergedPeaks += idx
                }
            }
        }

        // Step 3: Filter peaks by true prominence against surrounding valleys
        val confirmedPeaks = mutableListOf<Int>()
        for (pIdx in mergedPeaks.indices) {
            val peak = mergedPeaks[pIdx]
            val prevBound = if (pIdx > 0) mergedPeaks[pIdx - 1] else 0
            val nextBound = if (pIdx < mergedPeaks.lastIndex) mergedPeaks[pIdx + 1] else n - 1

            var leftValleyVal = signal[peak]
            for (j in prevBound..peak) {
                if (validMask[j] && signal[j] < leftValleyVal) leftValleyVal = signal[j]
            }
            var rightValleyVal = signal[peak]
            for (j in peak..nextBound) {
                if (validMask[j] && signal[j] < rightValleyVal) rightValleyVal = signal[j]
            }

            val leftProm = signal[peak] - leftValleyVal
            val rightProm = signal[peak] - rightValleyVal

            val isLast = pIdx == mergedPeaks.lastIndex
            val passesProminence = if (isLast && liftType == LiftType.DEADLIFT) {
                leftProm >= effectiveMinRom
            } else {
                leftProm >= effectiveMinRom * 0.72f && rightProm >= effectiveMinRom * 0.55f &&
                    max(leftProm, rightProm) >= effectiveMinRom
            }

            if (passesProminence) {
                confirmedPeaks += peak
            }
        }

        if (confirmedPeaks.isEmpty()) return emptyList()

        // Step 4: Determine exact start, pause window, and end by walking OUTWARD from each turnaround peak!
        // Walking backward from `peak` avoids lumping rack walkout / standing bracing into Rep 1.
        val segments = mutableListOf<RawRepSegment>()
        val maxHalfRepUs = 5_500_000L // max 5.5s for eccentric or concentric half-rep

        for (k in confirmedPeaks.indices) {
            val peak = confirmedPeaks[k]
            val prevLimit = if (k > 0) confirmedPeaks[k - 1] else 0
            val nextLimit = if (k < confirmedPeaks.lastIndex) confirmedPeaks[k + 1] else n - 1

            // Local minimum within [prevLimit..peak] (bounded to maxHalfRepUs before peak when possible)
            var valleyBefore = peak
            for (j in peak downTo prevLimit) {
                if (timestampsUs[peak] - timestampsUs[j] > maxHalfRepUs && valleyBefore != peak &&
                    (signal[peak] - signal[valleyBefore]) >= effectiveMinRom * 0.7f
                ) {
                    break
                }
                if (validMask[j] && signal[j] < signal[valleyBefore]) {
                    valleyBefore = j
                }
            }

            val repAmpBefore = (signal[peak] - signal[valleyBefore]).coerceAtLeast(1e-4f)

            // Local minimum within [peak..nextLimit]: once signal returns back to the pre-rep
            // start baseline (lockout / floor) and stabilizes, stop before post-set rerack/sit-up!
            val returnBaseline = signal[valleyBefore] + repAmpBefore * 0.12f
            var valleyAfter = peak
            var returnedAtTs = -1L
            for (j in peak..nextLimit) {
                if (timestampsUs[j] - timestampsUs[peak] > maxHalfRepUs && valleyAfter != peak &&
                    (signal[peak] - signal[valleyAfter]) >= effectiveMinRom * 0.55f
                ) {
                    break
                }
                if (validMask[j] && signal[j] < signal[valleyAfter]) {
                    valleyAfter = j
                }
                if (validMask[j] && signal[j] <= returnBaseline) {
                    if (returnedAtTs < 0L) returnedAtTs = timestampsUs[j]
                    else if (timestampsUs[j] - returnedAtTs >= 450_000L) break
                }
            }

            val repAmpAfter = (signal[peak] - signal[valleyAfter]).coerceAtLeast(1e-4f)

            // Walk BACKWARD from peak until signal first settles within 8% of the pre-rep baseline!
            val startThresh = signal[valleyBefore] + repAmpBefore * 0.08f
            var startIdx = valleyBefore
            for (j in peak downTo valleyBefore) {
                if (validMask[j] && signal[j] <= startThresh) {
                    startIdx = j
                    break
                }
            }
            // Refine startIdx backward a couple frames to capture initial break-off if still moving monotonically
            while (startIdx > valleyBefore &&
                validMask[startIdx - 1] &&
                timestampsUs[peak] - timestampsUs[startIdx - 1] <= maxHalfRepUs &&
                signal[startIdx - 1] < signal[startIdx] - repAmpBefore * 0.012f
            ) {
                startIdx--
            }

            // Walk FORWARD from peak until signal first settles within 8% of the post-rep baseline!
            val endThresh = signal[valleyAfter] + repAmpAfter * 0.08f
            var endIdx = valleyAfter
            for (j in peak..valleyAfter) {
                if (validMask[j] && signal[j] <= endThresh) {
                    endIdx = j
                    break
                }
            }
            while (endIdx < valleyAfter &&
                validMask[endIdx + 1] &&
                timestampsUs[endIdx + 1] - timestampsUs[peak] <= maxHalfRepUs &&
                signal[endIdx + 1] < signal[endIdx] - repAmpAfter * 0.012f
            ) {
                endIdx++
            }

            if (segments.isNotEmpty() && startIdx < segments.last().endIdx) {
                startIdx = segments.last().endIdx
            }

            // Compute turnaround pause window (frames within 4.5% of turnaround peak amplitude)
            val pauseThreshold = signal[peak] - max(repAmpBefore, repAmpAfter) * 0.045f
            var pauseStart = peak
            while (pauseStart > startIdx && signal[pauseStart - 1] >= pauseThreshold) {
                pauseStart--
            }
            var pauseEnd = peak
            while (pauseEnd < endIdx && signal[pauseEnd + 1] >= pauseThreshold) {
                pauseEnd++
            }

            val durationUs = timestampsUs[endIdx] - timestampsUs[startIdx]
            val pauseUs = timestampsUs[pauseEnd] - timestampsUs[pauseStart]
            val vertRom = abs(signal[peak] - signal[startIdx])

            // Filter out walking across frame / setup artifacts:
            // During an actual powerlifting rep, horizontal bar travel is bounded relative to vertical ROM.
            var minX = Float.POSITIVE_INFINITY
            var maxX = Float.NEGATIVE_INFINITY
            for (j in startIdx..endIdx) {
                if (validMask[j]) {
                    if (barX[j] < minX) minX = barX[j]
                    if (barX[j] > maxX) maxX = barX[j]
                }
            }
            val horizSpanNormY = if (minX.isFinite() && maxX.isFinite()) {
                (maxX - minX) * aspectRatio
            } else 0f

            val isReasonableDuration = durationUs in 550_000L..11_000_000L && pauseUs <= 5_000_000L
            val isNotWalking = if (liftType == LiftType.BENCH) {
                horizSpanNormY <= max(maxHorizSpanNormY, 0.22f)
            } else {
                horizSpanNormY <= maxHorizSpanNormY && horizSpanNormY <= max(vertRom * 1.15f, maxHorizSpanNormY * 0.5f)
            }
            // Require sustained turnaround support (not a 1-2 frame landmark glitch):
            // at least 140ms of frames above 55% of rep amplitude around the peak
            val supportThresh = signal[valleyBefore] + repAmpBefore * 0.55f
            var supLo = peak
            while (supLo > startIdx && (!validMask[supLo - 1] || signal[supLo - 1] >= supportThresh)) supLo--
            var supHi = peak
            while (supHi < endIdx && (!validMask[supHi + 1] || signal[supHi + 1] >= supportThresh)) supHi++
            val sustainedPeakUs = timestampsUs[supHi] - timestampsUs[supLo]
            val isNotSingleFrameGlitch = sustainedPeakUs >= 140_000L

            if (isReasonableDuration && isNotWalking && isNotSingleFrameGlitch && peak > startIdx && vertRom >= effectiveMinRom * 0.65f) {
                segments += RawRepSegment(
                    repNumber = segments.size + 1,
                    startIdx = startIdx,
                    turnaroundIdx = peak,
                    endIdx = endIdx,
                    pauseStartIdx = pauseStart,
                    pauseEndIdx = pauseEnd
                )
            }
        }

        return segments.mapIndexed { idx, seg -> seg.copy(repNumber = idx + 1) }
    }
}
