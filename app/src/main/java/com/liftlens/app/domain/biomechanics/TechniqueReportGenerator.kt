package com.liftlens.app.domain.biomechanics

import com.liftlens.app.domain.model.AnalysisConfig
import com.liftlens.app.domain.model.AppLanguage
import com.liftlens.app.domain.model.AppStrings
import com.liftlens.app.domain.model.LiftType
import com.liftlens.app.domain.model.RepMetrics
import com.liftlens.app.domain.model.Verdict
import java.util.Locale

/**
 * Generates crisp, Telegram-ready technique breakdown text completely offline in EN / DE / RU.
 */
object TechniqueReportGenerator {

    fun generate(
        liftType: LiftType,
        reps: List<RepMetrics>,
        overallVerdict: Verdict,
        config: AnalysisConfig
    ): String {
        val lang = config.language
        val sb = StringBuilder()

        val liftEmoji = when (liftType) {
            LiftType.SQUAT, LiftType.AUTO -> "🏋️"
            LiftType.BENCH -> "💪"
            LiftType.DEADLIFT -> "🔥"
        }

        val header = when (lang) {
            AppLanguage.EN -> "$liftEmoji ${AppStrings.liftTitle(liftType, lang)} — Set Analysis"
            AppLanguage.DE -> "$liftEmoji ${AppStrings.liftTitle(liftType, lang)} — Satzanalyse"
            AppLanguage.RU -> "$liftEmoji ${AppStrings.liftTitle(liftType, lang)} — разбор подхода"
        }
        sb.appendLine(header)

        if (reps.isEmpty()) {
            when (lang) {
                AppLanguage.EN -> {
                    sb.appendLine("⚠️ No complete reps detected.")
                    sb.appendLine("Tip: film from a side or 3/4 angle so both body and barbell stay fully in frame.")
                }
                AppLanguage.DE -> {
                    sb.appendLine("⚠️ Keine vollständigen Wiederholungen erkannt.")
                    sb.appendLine("Tipp: Filme von der Seite oder im 3/4-Winkel, sodass Körper und Hantel komplett im Bild sind.")
                }
                AppLanguage.RU -> {
                    sb.appendLine("⚠️ Полноценных повторов не обнаружено.")
                    sb.appendLine("Совет: снимай видео сбоку или под углом 3/4 так, чтобы тело и штанга полностью попадали в кадр.")
                }
            }
            return sb.toString().trim()
        }

        val goodCount = reps.count { it.verdict == Verdict.GOOD_LIFT }
        val verdictStr = AppStrings.verdictTitle(overallVerdict, lang)
        sb.appendLine(
            when (lang) {
                AppLanguage.EN -> "${overallVerdict.emoji} Verdict: $verdictStr ($goodCount/${reps.size} clean reps)"
                AppLanguage.DE -> "${overallVerdict.emoji} Urteil: $verdictStr ($goodCount von ${reps.size} Wdh. sauber)"
                AppLanguage.RU -> "${overallVerdict.emoji} Вердикт: $verdictStr ($goodCount из ${reps.size} повторов чисто)"
            }
        )
        sb.appendLine()

        val secU = AppStrings.unitSec(lang)
        val cmU = AppStrings.unitCm(lang)
        val mpsU = AppStrings.unitMps(lang)

        for (rep in reps) {
            val repHeader = when (lang) {
                AppLanguage.EN -> "${rep.verdict.emoji} Rep ${rep.repNumber} (${fmt1(rep.startTimeSec)}–${fmt1(rep.endTimeSec)}$secU):"
                AppLanguage.DE -> "${rep.verdict.emoji} Wdh. ${rep.repNumber} (${fmt1(rep.startTimeSec)}–${fmt1(rep.endTimeSec)}$secU):"
                AppLanguage.RU -> "${rep.verdict.emoji} Повтор ${rep.repNumber} (${fmt1(rep.startTimeSec)}–${fmt1(rep.endTimeSec)}$secU):"
            }
            sb.appendLine(repHeader)

            when (liftType) {
                LiftType.SQUAT, LiftType.AUTO -> {
                    rep.squatDepthDeg?.let { depth ->
                        val depthDesc = when (lang) {
                            AppLanguage.EN -> when {
                                depth <= -2f -> "below parallel"
                                depth <= 2.5f -> "borderline parallel"
                                else -> "above parallel"
                            }
                            AppLanguage.DE -> when {
                                depth <= -2f -> "unter Parallel"
                                depth <= 2.5f -> "an der Parallelen"
                                else -> "über Parallel"
                            }
                            AppLanguage.RU -> when {
                                depth <= -2f -> "ниже параллели"
                                depth <= 2.5f -> "на грани параллели"
                                else -> "выше параллели"
                            }
                        }
                        val lbl = when (lang) {
                            AppLanguage.EN -> "Depth"
                            AppLanguage.DE -> "Tiefe"
                            AppLanguage.RU -> "Глубина"
                        }
                        sb.appendLine("  • $lbl: ${PowerliftingAnalyzer.formatSignedDeg(depth)} ($depthDesc)")
                    }
                    rep.maxTorsoLeanDeg?.let {
                        val line = when (lang) {
                            AppLanguage.EN -> "  • Max torso lean: ${it.toInt()}° | Knee: ${rep.minKneeAngleDeg?.toInt() ?: "-"}°"
                            AppLanguage.DE -> "  • Max. Oberkörperneigung: ${it.toInt()}° | Knie: ${rep.minKneeAngleDeg?.toInt() ?: "-"}°"
                            AppLanguage.RU -> "  • Макс. наклон корпуса: ${it.toInt()}° | Колено: ${rep.minKneeAngleDeg?.toInt() ?: "-"}°"
                        }
                        sb.appendLine(line)
                    }
                }
                LiftType.BENCH -> {
                    rep.benchPauseSec?.let {
                        val line = when (lang) {
                            AppLanguage.EN -> "  • Chest pause: ${fmt2(it)}$secU | Elbow lockout: ${rep.lockoutElbowAngleDeg?.toInt() ?: "-"}°"
                            AppLanguage.DE -> "  • Brustpause: ${fmt2(it)}$secU | Ellbogen-Lockout: ${rep.lockoutElbowAngleDeg?.toInt() ?: "-"}°"
                            AppLanguage.RU -> "  • Пауза на груди: ${fmt2(it)}$secU | Локаут локтей: ${rep.lockoutElbowAngleDeg?.toInt() ?: "-"}°"
                        }
                        sb.appendLine(line)
                    }
                    rep.forearmDeviationDeg?.let {
                        val line = when (lang) {
                            AppLanguage.EN -> {
                                val j = rep.jCurveTowardHeadCm?.let { v -> " | J-curve: ${fmt1(v)} $cmU" } ?: ""
                                "  • Forearm angle off vertical: ${it.toInt()}°$j"
                            }
                            AppLanguage.DE -> {
                                val j = rep.jCurveTowardHeadCm?.let { v -> " | J-Kurve: ${fmt1(v)} $cmU" } ?: ""
                                "  • Unterarm-Abweichung: ${it.toInt()}°$j"
                            }
                            AppLanguage.RU -> {
                                val j = rep.jCurveTowardHeadCm?.let { v -> " | J-траектория: ${fmt1(v)} $cmU" } ?: ""
                                "  • Отклонение предплечья: ${it.toInt()}°$j"
                            }
                        }
                        sb.appendLine(line)
                    }
                }
                LiftType.DEADLIFT -> {
                    rep.startBackAngleDeg?.let {
                        val line = when (lang) {
                            AppLanguage.EN -> "  • Start back angle: ${it.toInt()}° to floor"
                            AppLanguage.DE -> "  • Rückenwinkel beim Start: ${it.toInt()}° zum Boden"
                            AppLanguage.RU -> "  • Угол спины на старте: ${it.toInt()}° к полу"
                        }
                        sb.appendLine(line)
                    }
                    if (rep.lockoutHipAngleDeg != null || rep.lockoutKneeAngleDeg != null) {
                        val line = when (lang) {
                            AppLanguage.EN -> "  • Lockout: hips ${rep.lockoutHipAngleDeg?.toInt() ?: "-"}° / knees ${rep.lockoutKneeAngleDeg?.toInt() ?: "-"}°"
                            AppLanguage.DE -> "  • Lockout: Hüfte ${rep.lockoutHipAngleDeg?.toInt() ?: "-"}° / Knie ${rep.lockoutKneeAngleDeg?.toInt() ?: "-"}°"
                            AppLanguage.RU -> "  • Локаут: таз ${rep.lockoutHipAngleDeg?.toInt() ?: "-"}° / колени ${rep.lockoutKneeAngleDeg?.toInt() ?: "-"}°"
                        }
                        sb.appendLine(line)
                    }
                }
            }

            val speedPart = if (rep.meanConcentricVelocityMps != null && rep.peakConcentricVelocityMps != null) {
                when (lang) {
                    AppLanguage.EN -> "Speed: ~${fmt2(rep.meanConcentricVelocityMps)} $mpsU (peak ${fmt2(rep.peakConcentricVelocityMps)})"
                    AppLanguage.DE -> "Tempo: ~${fmt2(rep.meanConcentricVelocityMps)} $mpsU (Peak ${fmt2(rep.peakConcentricVelocityMps)})"
                    AppLanguage.RU -> "Скорость: ~${fmt2(rep.meanConcentricVelocityMps)} $mpsU (пик ${fmt2(rep.peakConcentricVelocityMps)})"
                }
            } else {
                when (lang) {
                    AppLanguage.EN -> "Speed: n/a"
                    AppLanguage.DE -> "Tempo: k. A."
                    AppLanguage.RU -> "Скорость: н/д"
                }
            }
            val barPathLine = when (lang) {
                AppLanguage.EN -> "  • Bar path: ${fmt1(rep.totalHorizontalDriftCm)} $cmU drift | $speedPart"
                AppLanguage.DE -> "  • Hantelpfad: ${fmt1(rep.totalHorizontalDriftCm)} $cmU Abweichung | $speedPart"
                AppLanguage.RU -> "  • Траектория: разброс ${fmt1(rep.totalHorizontalDriftCm)} $cmU | $speedPart"
            }
            sb.appendLine(barPathLine)

            val tempoLine = if (liftType == LiftType.DEADLIFT) {
                when (lang) {
                    AppLanguage.EN -> "  • Tempo: pull ${fmt1(rep.concentricDurationSec)}$secU / hold ${fmt1(rep.pauseDurationSec)}$secU / down ${fmt1(rep.eccentricDurationSec)}$secU"
                    AppLanguage.DE -> "  • Tempo: Zug ${fmt1(rep.concentricDurationSec)}$secU / Hold ${fmt1(rep.pauseDurationSec)}$secU / ab ${fmt1(rep.eccentricDurationSec)}$secU"
                    AppLanguage.RU -> "  • Темп: тяга ${fmt1(rep.concentricDurationSec)}$secU / фиксация ${fmt1(rep.pauseDurationSec)}$secU / спуск ${fmt1(rep.eccentricDurationSec)}$secU"
                }
            } else {
                when (lang) {
                    AppLanguage.EN -> "  • Tempo: down ${fmt1(rep.eccentricDurationSec)}$secU / pause ${fmt2(rep.pauseDurationSec)}$secU / up ${fmt1(rep.concentricDurationSec)}$secU"
                    AppLanguage.DE -> "  • Tempo: ab ${fmt1(rep.eccentricDurationSec)}$secU / Pause ${fmt2(rep.pauseDurationSec)}$secU / auf ${fmt1(rep.concentricDurationSec)}$secU"
                    AppLanguage.RU -> "  • Темп: вниз ${fmt1(rep.eccentricDurationSec)}$secU / пауза ${fmt2(rep.pauseDurationSec)}$secU / вверх ${fmt1(rep.concentricDurationSec)}$secU"
                }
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
            sb.appendLine(
                when (lang) {
                    AppLanguage.EN -> "👍 Strengths:"
                    AppLanguage.DE -> "👍 Stärken:"
                    AppLanguage.RU -> "👍 Плюсы:"
                }
            )
            uniqueHighlights.forEach { sb.appendLine("• $it") }
        }
        if (uniqueIssues.isNotEmpty()) {
            sb.appendLine(
                when (lang) {
                    AppLanguage.EN -> "🎯 Focus areas:"
                    AppLanguage.DE -> "🎯 Verbesserungspotenzial:"
                    AppLanguage.RU -> "🎯 Над чем поработать:"
                }
            )
            uniqueIssues.forEach { sb.appendLine("• $it") }
        } else if (config.chatFriendlyStyle) {
            val bestDepth = reps.mapNotNull { it.squatDepthDeg }.minOrNull()
            if (liftType == LiftType.SQUAT && bestDepth != null && bestDepth <= -4f) {
                val dStr = PowerliftingAnalyzer.formatSignedDeg(bestDepth)
                sb.appendLine(
                    when (lang) {
                        AppLanguage.EN -> "🏆 Three white lights! Parallel clearly broken ($dStr)."
                        AppLanguage.DE -> "🏆 Drei weiße Lampen! Parallel klar gebrochen ($dStr)."
                        AppLanguage.RU -> "🏆 Три белых огня! Параллель пробита уверенно ($dStr), вопросы в чате сняты."
                    }
                )
            } else {
                sb.appendLine(
                    when (lang) {
                        AppLanguage.EN -> "🏆 Clean technique — three white lights!"
                        AppLanguage.DE -> "🏆 Saubere Technik — drei weiße Lampen!"
                        AppLanguage.RU -> "🏆 Чистая техника — три белых огня!"
                    }
                )
            }
        }

        sb.appendLine()
        sb.append(
            when (lang) {
                AppLanguage.EN -> "⚡ Analyzed offline with LiftLens"
                AppLanguage.DE -> "⚡ Offline analysiert mit LiftLens"
                AppLanguage.RU -> "⚡ Разобрано локально в LiftLens"
            }
        )
        return sb.toString().trim()
    }

    private fun fmt1(v: Float): String = String.format(Locale.US, "%.1f", v)
    private fun fmt2(v: Float): String = String.format(Locale.US, "%.2f", v)
}
