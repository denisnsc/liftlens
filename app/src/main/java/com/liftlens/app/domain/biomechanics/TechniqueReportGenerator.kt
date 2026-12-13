package com.liftlens.app.domain.biomechanics

import com.liftlens.app.domain.biomechanics.common.BiomechanicsCommon
import com.liftlens.app.domain.localization.JvmXmlTextProvider
import com.liftlens.app.domain.localization.TextProvider
import com.liftlens.app.domain.model.AnalysisConfig
import com.liftlens.app.domain.model.LiftType
import com.liftlens.app.domain.model.RepMetrics
import com.liftlens.app.domain.model.Verdict
import kotlin.math.abs

/**
 * Generates crisp, Telegram-ready technique breakdown text from Android `strings.xml` resources.
 */
object TechniqueReportGenerator {

    fun generate(
        liftType: LiftType,
        reps: List<RepMetrics>,
        overallVerdict: Verdict,
        config: AnalysisConfig,
        texts: TextProvider = JvmXmlTextProvider.forLanguage(config.language)
    ): String {
        val sb = StringBuilder()

        val liftEmoji = when (liftType) {
            LiftType.SQUAT, LiftType.AUTO -> "🏋️"
            LiftType.BENCH -> "💪"
            LiftType.DEADLIFT -> "🔥"
        }

        sb.appendLine(texts.get("report_header", liftEmoji, texts.liftTitle(liftType)))

        if (reps.isEmpty()) {
            sb.appendLine(texts.get("report_no_reps_title"))
            sb.appendLine(texts.get("report_no_reps_tip"))
            return sb.toString().trim()
        }

        val goodCount = reps.count { it.verdict == Verdict.GOOD_LIFT }
        sb.appendLine(
            texts.get("report_verdict_line", overallVerdict.emoji, texts.verdictTitle(overallVerdict), goodCount, reps.size)
        )
        sb.appendLine()

        val secU = texts.unitSec()
        val cmU = texts.unitCm()
        val mpsU = texts.unitMps()

        for (rep in reps) {
            sb.appendLine(
                texts.get(
                    "report_rep_header",
                    rep.verdict.emoji,
                    rep.repNumber,
                    BiomechanicsCommon.fmt1(rep.startTimeSec),
                    BiomechanicsCommon.fmt1(rep.endTimeSec),
                    secU
                )
            )

            when (liftType) {
                LiftType.SQUAT, LiftType.AUTO -> {
                    rep.squatDepthDeg?.let { depth ->
                        val depthDescKey = when {
                            depth <= -2f -> "report_squat_depth_below"
                            depth <= 2.5f -> "report_squat_depth_borderline"
                            else -> "report_squat_depth_above"
                        }
                        val ipfSuffix = rep.squatIpfSurfaceDepthCm?.let { ipfCm ->
                            texts.get(
                                "report_squat_ipf_surface_suffix",
                                BiomechanicsCommon.formatSignedCm(ipfCm),
                                cmU
                            )
                        } ?: ""
                        sb.appendLine(
                            texts.get(
                                "report_squat_depth_line",
                                BiomechanicsCommon.formatSignedDeg(depth),
                                texts.get(depthDescKey)
                            ) + ipfSuffix
                        )
                    }
                    rep.maxTorsoLeanDeg?.let {
                        sb.appendLine(
                            texts.get(
                                "report_squat_torso_line",
                                it.toInt(),
                                rep.minKneeAngleDeg?.toInt()?.toString() ?: "-"
                            )
                        )
                    }
                    rep.squatHipShiftCm?.let { shiftCm ->
                        val absShift = abs(shiftCm)
                        val dirKey = when {
                            absShift < 1.5f -> "report_hip_shift_balanced"
                            shiftCm > 0f -> "report_hip_shift_left"
                            else -> "report_hip_shift_right"
                        }
                        sb.appendLine(
                            texts.get(
                                "report_squat_hip_shift_line",
                                BiomechanicsCommon.fmt1(absShift),
                                cmU,
                                texts.get(dirKey)
                            )
                        )
                    }
                }
                LiftType.BENCH -> {
                    rep.benchPauseSec?.let {
                        sb.appendLine(
                            texts.get(
                                "report_bench_pause_line",
                                BiomechanicsCommon.fmt2(it),
                                secU,
                                rep.lockoutElbowAngleDeg?.toInt()?.toString() ?: "-"
                            )
                        )
                    }
                    rep.forearmDeviationDeg?.let {
                        val jSuffix = rep.jCurveTowardHeadCm?.let { v ->
                            texts.get("report_bench_jcurve_suffix", BiomechanicsCommon.fmt1(v), cmU)
                        } ?: ""
                        sb.appendLine(texts.get("report_bench_forearm_line", it.toInt(), jSuffix))
                    }
                }
                LiftType.DEADLIFT -> {
                    rep.startBackAngleDeg?.let {
                        sb.appendLine(texts.get("report_deadlift_back_line", it.toInt()))
                    }
                    if (rep.lockoutHipAngleDeg != null || rep.lockoutKneeAngleDeg != null) {
                        sb.appendLine(
                            texts.get(
                                "report_deadlift_lockout_line",
                                rep.lockoutHipAngleDeg?.toInt()?.toString() ?: "-",
                                rep.lockoutKneeAngleDeg?.toInt()?.toString() ?: "-"
                            )
                        )
                    }
                }
            }

            val speedPart = if (rep.meanConcentricVelocityMps != null && rep.peakConcentricVelocityMps != null) {
                texts.get(
                    "report_speed_value",
                    BiomechanicsCommon.fmt2(rep.meanConcentricVelocityMps),
                    mpsU,
                    BiomechanicsCommon.fmt2(rep.peakConcentricVelocityMps)
                )
            } else {
                texts.get("report_speed_na")
            }

            sb.appendLine(
                texts.get("report_bar_path_line", BiomechanicsCommon.fmt1(rep.totalHorizontalDriftCm), cmU, speedPart)
            )

            val tempoLine = if (liftType == LiftType.DEADLIFT) {
                texts.get(
                    "report_tempo_deadlift",
                    BiomechanicsCommon.fmt1(rep.concentricDurationSec),
                    BiomechanicsCommon.fmt1(rep.pauseDurationSec),
                    BiomechanicsCommon.fmt1(rep.eccentricDurationSec),
                    secU
                )
            } else {
                texts.get(
                    "report_tempo_standard",
                    BiomechanicsCommon.fmt1(rep.eccentricDurationSec),
                    BiomechanicsCommon.fmt2(rep.pauseDurationSec),
                    BiomechanicsCommon.fmt1(rep.concentricDurationSec),
                    secU
                )
            }
            sb.appendLine(tempoLine)

            for (issue in rep.issues) {
                sb.appendLine("  ↳ ⚠️ $issue")
            }
        }

        val uniqueIssues = reps.flatMap { it.issues }.distinct().take(3)
        val uniqueHighlights = reps.flatMap { it.highlights }.distinct().take(2)

        sb.appendLine()
        if (uniqueHighlights.isNotEmpty()) {
            sb.appendLine(texts.get("report_strengths_header"))
            uniqueHighlights.forEach { sb.appendLine("• $it") }
        }
        if (uniqueIssues.isNotEmpty()) {
            sb.appendLine(texts.get("report_focus_header"))
            uniqueIssues.forEach { sb.appendLine("• $it") }
        } else if (config.chatFriendlyStyle) {
            val bestDepth = reps.mapNotNull { it.squatDepthDeg }.minOrNull()
            if (liftType == LiftType.SQUAT && bestDepth != null && bestDepth <= -4f) {
                sb.appendLine(texts.get("report_chat_squat_clean", BiomechanicsCommon.formatSignedDeg(bestDepth)))
            } else {
                sb.appendLine(texts.get("report_chat_generic_clean"))
            }
        }

        sb.appendLine()
        sb.append(texts.get("report_footer"))
        return sb.toString().trim()
    }
}
