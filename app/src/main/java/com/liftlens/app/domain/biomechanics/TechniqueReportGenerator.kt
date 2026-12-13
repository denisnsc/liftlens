package com.liftlens.app.domain.biomechanics

import com.liftlens.app.domain.model.AnalysisConfig
import com.liftlens.app.domain.model.LiftType
import com.liftlens.app.domain.model.RepMetrics
import com.liftlens.app.domain.model.Verdict
import java.util.Locale

/**
 * Generates crisp, Telegram-ready Russian technique breakdown text completely offline.
 */
object TechniqueReportGenerator {

    fun generate(
        liftType: LiftType,
        reps: List<RepMetrics>,
        overallVerdict: Verdict,
        config: AnalysisConfig
    ): String {
        val sb = StringBuilder()

        val liftEmoji = when (liftType) {
            LiftType.SQUAT, LiftType.AUTO -> "🏋️"
            LiftType.BENCH -> "💪"
            LiftType.DEADLIFT -> "🔥"
        }

        sb.appendLine("$liftEmoji ${liftType.titleRu} — разбор подхода")
        if (reps.isEmpty()) {
            sb.appendLine("⚠️ Полноценных повторов не обнаружено.")
            sb.appendLine("Совет: снимай видео сбоку или под углом 3/4 так, чтобы тело и штанга полностью попадали в кадр.")
            return sb.toString().trim()
        }

        val goodCount = reps.count { it.verdict == Verdict.GOOD_LIFT }
        sb.appendLine("${overallVerdict.emoji} Вердикт: ${overallVerdict.titleRu} ($goodCount из ${reps.size} повторов чисто)")
        sb.appendLine()

        for (rep in reps) {
            sb.appendLine("${rep.verdict.emoji} Повтор ${rep.repNumber} (${fmt1(rep.startTimeSec)}–${fmt1(rep.endTimeSec)}с):")
            when (liftType) {
                LiftType.SQUAT, LiftType.AUTO -> {
                    rep.squatDepthDeg?.let { depth ->
                        val depthDesc = when {
                            depth <= -2f -> "ниже параллели"
                            depth <= 2.5f -> "на грани параллели"
                            else -> "выше параллели"
                        }
                        sb.appendLine("  • Глубина: ${PowerliftingAnalyzer.formatSignedDeg(depth)} ($depthDesc)")
                    }
                    rep.maxTorsoLeanDeg?.let {
                        sb.appendLine("  • Макс. наклон корпуса: ${it.toInt()}° | Колено: ${rep.minKneeAngleDeg?.toInt() ?: "-"}°")
                    }
                }
                LiftType.BENCH -> {
                    rep.benchPauseSec?.let {
                        sb.appendLine("  • Пауза на груди: ${fmt2(it)}с | Локаут локтей: ${rep.lockoutElbowAngleDeg?.toInt() ?: "-"}°")
                    }
                    rep.forearmDeviationDeg?.let {
                        val jStr = rep.jCurveTowardHeadCm?.let { j -> " | J-траектория: ${fmt1(j)} см" } ?: ""
                        sb.appendLine("  • Отклонение предплечья: ${it.toInt()}°$jStr")
                    }
                }
                LiftType.DEADLIFT -> {
                    rep.startBackAngleDeg?.let {
                        sb.appendLine("  • Угол спины на старте: ${it.toInt()}° к полу")
                    }
                    if (rep.lockoutHipAngleDeg != null || rep.lockoutKneeAngleDeg != null) {
                        sb.appendLine("  • Локаут: таз ${rep.lockoutHipAngleDeg?.toInt() ?: "-"}° / колени ${rep.lockoutKneeAngleDeg?.toInt() ?: "-"}°")
                    }
                }
            }

            sb.appendLine(
                "  • Траектория: разброс ${fmt1(rep.totalHorizontalDriftCm)} см | Скорость: ~${fmt2(rep.meanConcentricVelocityMps)} м/с (пик ${fmt2(rep.peakConcentricVelocityMps)})"
            )
            val tempoStr = if (liftType == LiftType.DEADLIFT) {
                "тяга ${fmt1(rep.concentricDurationSec)}с / фиксация ${fmt1(rep.pauseDurationSec)}с / спуск ${fmt1(rep.eccentricDurationSec)}с"
            } else {
                "вниз ${fmt1(rep.eccentricDurationSec)}с / пауза ${fmt2(rep.pauseDurationSec)}с / вверх ${fmt1(rep.concentricDurationSec)}с"
            }
            sb.appendLine("  • Темп: $tempoStr")

            for (issue in rep.issues) {
                sb.appendLine("  ↳ ⚠️ $issue")
            }
        }

        // Aggregate coaching summary across all reps
        val uniqueIssues = reps.flatMap { it.issues }.distinct().take(3)
        val uniqueHighlights = reps.flatMap { it.highlights }.distinct().take(2)

        sb.appendLine()
        if (uniqueHighlights.isNotEmpty()) {
            sb.appendLine("👍 Плюсы:")
            uniqueHighlights.forEach { sb.appendLine("• $it") }
        }
        if (uniqueIssues.isNotEmpty()) {
            sb.appendLine("🎯 Над чем поработать:")
            uniqueIssues.forEach { sb.appendLine("• $it") }
        } else if (config.chatFriendlyStyle) {
            val bestDepth = reps.mapNotNull { it.squatDepthDeg }.minOrNull()
            if (liftType == LiftType.SQUAT && bestDepth != null && bestDepth <= -4f) {
                sb.appendLine("🏆 Три белых огня! Параллель пробита уверенно (${PowerliftingAnalyzer.formatSignedDeg(bestDepth)}), вопросы в чате сняты.")
            } else {
                sb.appendLine("🏆 Чистая техника — три белых огня!")
            }
        }

        sb.appendLine()
        sb.append("⚡ Разобрано локально в LiftLens")
        return sb.toString().trim()
    }

    private fun fmt1(v: Float): String = String.format(Locale.US, "%.1f", v)
    private fun fmt2(v: Float): String = String.format(Locale.US, "%.2f", v)
}
