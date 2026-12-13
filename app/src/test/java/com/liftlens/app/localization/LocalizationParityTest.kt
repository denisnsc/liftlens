package com.liftlens.app.localization

import com.liftlens.app.domain.localization.JvmXmlTextProvider
import com.liftlens.app.domain.model.AppLanguage
import com.liftlens.app.domain.model.LiftType
import com.liftlens.app.domain.model.Verdict
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.File
import javax.xml.parsers.DocumentBuilderFactory

class LocalizationParityTest {

    private fun readKeys(folder: String): Map<String, Pair<String, Boolean>> {
        val file = listOf(
            File("app/src/main/res/$folder/strings.xml"),
            File("src/main/res/$folder/strings.xml")
        ).first { it.exists() }
        val doc = DocumentBuilderFactory.newInstance().newDocumentBuilder().parse(file)
        val nodes = doc.getElementsByTagName("string")
        val out = LinkedHashMap<String, Pair<String, Boolean>>()
        for (i in 0 until nodes.length) {
            val node = nodes.item(i)
            val name = node.attributes.getNamedItem("name").nodeValue
            val translatable = node.attributes.getNamedItem("translatable")?.nodeValue != "false"
            out[name] = (node.textContent ?: "") to translatable
        }
        return out
    }

    @Test
    fun allTranslatableStringsExistInEnDeRuWithMatchingPlaceholders() {
        val en = readKeys("values")
        val de = readKeys("values-de")
        val ru = readKeys("values-ru")

        val translatableKeys = en.filterValues { it.second }.keys
        assertTrue("Expected > 80 translatable string keys", translatableKeys.size > 80)

        val missingDe = translatableKeys - de.keys
        val missingRu = translatableKeys - ru.keys
        assertEquals("Missing German translations: $missingDe", emptySet<String>(), missingDe)
        assertEquals("Missing Russian translations: $missingRu", emptySet<String>(), missingRu)

        val placeholderRegex = Regex("""%\d+\$[sdf]""")
        for (key in translatableKeys) {
            val enPlaceholders = placeholderRegex.findAll(en[key]!!.first).map { it.value }.toSet()
            val dePlaceholders = placeholderRegex.findAll(de[key]!!.first).map { it.value }.toSet()
            val ruPlaceholders = placeholderRegex.findAll(ru[key]!!.first).map { it.value }.toSet()
            assertEquals("DE placeholder mismatch for '$key'", enPlaceholders, dePlaceholders)
            assertEquals("RU placeholder mismatch for '$key'", enPlaceholders, ruPlaceholders)
        }
    }

    @Test
    fun jvmXmlTextProviderResolvesEnDeRuFromStringsXml() {
        val en = JvmXmlTextProvider.forLanguage(AppLanguage.EN)
        val de = JvmXmlTextProvider.forLanguage(AppLanguage.DE)
        val ru = JvmXmlTextProvider.forLanguage(AppLanguage.RU)

        assertEquals("Bench Press", en.liftTitle(LiftType.BENCH))
        assertEquals("Bankdrücken", de.liftTitle(LiftType.BENCH))
        assertEquals("Жим лёжа", ru.liftTitle(LiftType.BENCH))

        assertEquals("Good Lift", en.verdictTitle(Verdict.GOOD_LIFT))
        assertEquals("Gültig", de.verdictTitle(Verdict.GOOD_LIFT))
        assertEquals("Зачёт", ru.verdictTitle(Verdict.GOOD_LIFT))

        val formattedRu = ru.get("fb_squat_high", "+8.5°")
        assertFalse("Formatted text should not return raw key", formattedRu == "fb_squat_high")
        assertTrue("Formatted RU string should contain +8.5°: $formattedRu", formattedRu.contains("+8.5°"))
    }
}
