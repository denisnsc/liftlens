package com.liftlens.app.domain.localization

import com.liftlens.app.domain.model.AppLanguage
import com.liftlens.app.domain.model.LiftType
import com.liftlens.app.domain.model.MovementPhase
import com.liftlens.app.domain.model.Verdict
import java.io.File
import java.util.Locale
import java.util.concurrent.ConcurrentHashMap
import javax.xml.parsers.DocumentBuilderFactory

/**
 * Platform-independent string resolver backed by Android `res/values[-de|-ru]/strings.xml`.
 * - On Android: `AndroidTextProvider` reads directly from Android Resources (`R.string.*`).
 * - On pure JVM (unit tests & local preview CLI): `JvmXmlTextProvider` parses the exact same
 *   `res/values[-de|-ru]/strings.xml` files so there is a single source of truth with zero duplicated strings.
 */
interface TextProvider {
    fun get(key: String, vararg args: Any): String

    fun liftTitle(lift: LiftType): String = get(
        when (lift) {
            LiftType.AUTO -> "lift_title_auto"
            LiftType.SQUAT -> "lift_title_squat"
            LiftType.BENCH -> "lift_title_bench"
            LiftType.DEADLIFT -> "lift_title_deadlift"
        }
    )

    fun liftShort(lift: LiftType): String = get(
        when (lift) {
            LiftType.AUTO -> "lift_short_auto"
            LiftType.SQUAT -> "lift_short_squat"
            LiftType.BENCH -> "lift_short_bench"
            LiftType.DEADLIFT -> "lift_short_deadlift"
        }
    )

    fun phaseLabel(phase: MovementPhase): String = get(
        when (phase) {
            MovementPhase.IDLE -> "phase_idle"
            MovementPhase.ECCENTRIC -> "phase_eccentric"
            MovementPhase.BOTTOM_PAUSE -> "phase_bottom_pause"
            MovementPhase.CONCENTRIC -> "phase_concentric"
            MovementPhase.LOCKOUT -> "phase_lockout"
        }
    )

    fun verdictTitle(verdict: Verdict): String = get(
        when (verdict) {
            Verdict.GOOD_LIFT -> "verdict_good_lift"
            Verdict.BORDERLINE -> "verdict_borderline"
            Verdict.NO_LIFT -> "verdict_no_lift"
            Verdict.INSUFFICIENT_DATA -> "verdict_insufficient_data"
        }
    )

    fun verdictHudBadge(verdict: Verdict): String = get(
        when (verdict) {
            Verdict.GOOD_LIFT -> "verdict_hud_good_lift"
            Verdict.BORDERLINE -> "verdict_hud_borderline"
            Verdict.NO_LIFT -> "verdict_hud_no_lift"
            Verdict.INSUFFICIENT_DATA -> "verdict_hud_insufficient_data"
        }
    )

    fun unitSec(): String = get("unit_sec")
    fun unitCm(): String = get("unit_cm")
    fun unitMps(): String = get("unit_mps")
}

/**
 * Pure-JVM TextProvider used by unit tests and `LocalAnalysisCli`.
 * Reads the exact same Android `res/values[-de|-ru]/strings.xml` files as the app.
 */
class JvmXmlTextProvider(private val language: AppLanguage = AppLanguage.EN) : TextProvider {

    private val defaultStrings: Map<String, String> by lazy { loadLocaleMap(AppLanguage.EN) }
    private val localeStrings: Map<String, String> by lazy {
        if (language == AppLanguage.EN) defaultStrings else loadLocaleMap(language)
    }

    override fun get(key: String, vararg args: Any): String {
        val raw = localeStrings[key] ?: defaultStrings[key] ?: key
        return if (args.isEmpty()) {
            raw.replace("%%", "%")
        } else {
            String.format(Locale.US, raw, *args)
        }
    }

    companion object {
        private val cache = ConcurrentHashMap<AppLanguage, Map<String, String>>()

        fun forLanguage(language: AppLanguage): TextProvider = JvmXmlTextProvider(language)

        private fun loadLocaleMap(language: AppLanguage): Map<String, String> =
            cache.computeIfAbsent(language) { lang ->
                val folder = when (lang) {
                    AppLanguage.EN -> "values"
                    AppLanguage.DE -> "values-de"
                    AppLanguage.RU -> "values-ru"
                }
                val candidates = listOf(
                    File("app/src/main/res/$folder/strings.xml"),
                    File("src/main/res/$folder/strings.xml")
                )
                val xmlFile = candidates.firstOrNull { it.exists() } ?: return@computeIfAbsent emptyMap()
                parseAndroidStringsXml(xmlFile)
            }

        private fun parseAndroidStringsXml(file: File): Map<String, String> {
            val map = LinkedHashMap<String, String>()
            val factory = DocumentBuilderFactory.newInstance()
            val doc = factory.newDocumentBuilder().parse(file)
            val nodes = doc.getElementsByTagName("string")
            for (i in 0 until nodes.length) {
                val node = nodes.item(i)
                val name = node.attributes?.getNamedItem("name")?.nodeValue ?: continue
                val value = unescapeAndroidXml(node.textContent ?: "")
                map[name] = value
            }
            return map
        }

        private fun unescapeAndroidXml(raw: String): String =
            raw.replace("\\n", "\n")
                .replace("\\'", "'")
                .replace("\\\"", "\"")
    }
}
