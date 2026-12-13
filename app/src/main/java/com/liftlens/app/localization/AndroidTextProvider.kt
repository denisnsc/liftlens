package com.liftlens.app.localization

import android.content.Context
import android.content.res.Configuration
import androidx.appcompat.app.AppCompatDelegate
import androidx.core.os.LocaleListCompat
import com.liftlens.app.domain.localization.TextProvider
import com.liftlens.app.domain.model.AppLanguage
import java.util.Locale

/**
 * Android Resource-backed [TextProvider] that reads directly from `res/values[-de|-ru]/strings.xml`.
 */
class AndroidTextProvider(
    context: Context,
    language: AppLanguage? = null
) : TextProvider {

    private val localizedContext: Context = if (language != null) {
        LocaleManager.localizedContext(context, language)
    } else {
        context
    }

    override fun get(key: String, vararg args: Any): String {
        val resId = localizedContext.resources.getIdentifier(key, "string", localizedContext.packageName)
        if (resId == 0) return key
        return if (args.isEmpty()) {
            localizedContext.getString(resId)
        } else {
            localizedContext.getString(resId, *args)
        }
    }
}

/**
 * Idiomatic AndroidX per-app locale management via [AppCompatDelegate.setApplicationLocales],
 * synced with `res/xml/locales_config.xml` (works on Android 8–12 and Android 13+ system settings).
 */
object LocaleManager {

    fun currentLanguage(fallback: AppLanguage = AppLanguage.EN): AppLanguage {
        val locales = AppCompatDelegate.getApplicationLocales()
        if (!locales.isEmpty) {
            val tag = locales[0]?.language
            return AppLanguage.fromCode(tag)
        }
        return fallback
    }

    fun applyLanguage(language: AppLanguage) {
        val target = LocaleListCompat.forLanguageTags(language.tag)
        if (AppCompatDelegate.getApplicationLocales().toLanguageTags() != target.toLanguageTags()) {
            AppCompatDelegate.setApplicationLocales(target)
        }
    }

    fun localizedContext(context: Context, language: AppLanguage): Context {
        val locale = Locale.forLanguageTag(language.tag)
        val config = Configuration(context.resources.configuration)
        config.setLocale(locale)
        return context.createConfigurationContext(config)
    }
}
