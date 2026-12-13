package com.liftlens.app.ui.theme

import android.content.Context
import androidx.appcompat.app.AppCompatDelegate
import com.liftlens.app.domain.model.AppThemeMode

/**
 * Persists the user's preferred [AppThemeMode] (`SYSTEM` by default) and syncs
 * AppCompat's DayNight mode so splash/window backgrounds match on cold launch.
 */
object ThemePreferences {

    private const val PREFS_NAME = "liftlens_ui_prefs"
    private const val KEY_THEME_MODE = "app_theme_mode"

    fun getThemeMode(context: Context): AppThemeMode {
        val prefs = context.getSharedPreferences(PREFS_NAME, Context.MODE_PRIVATE)
        val saved = prefs.getString(KEY_THEME_MODE, null)
        return saved?.let { runCatching { AppThemeMode.valueOf(it) }.getOrNull() } ?: AppThemeMode.SYSTEM
    }

    fun setThemeMode(context: Context, mode: AppThemeMode) {
        context.getSharedPreferences(PREFS_NAME, Context.MODE_PRIVATE)
            .edit()
            .putString(KEY_THEME_MODE, mode.name)
            .apply()
        applyNightMode(mode)
    }

    fun applyNightMode(mode: AppThemeMode) {
        val delegateMode = when (mode) {
            AppThemeMode.SYSTEM -> AppCompatDelegate.MODE_NIGHT_FOLLOW_SYSTEM
            AppThemeMode.LIGHT -> AppCompatDelegate.MODE_NIGHT_NO
            AppThemeMode.DARK -> AppCompatDelegate.MODE_NIGHT_YES
        }
        if (AppCompatDelegate.getDefaultNightMode() != delegateMode) {
            AppCompatDelegate.setDefaultNightMode(delegateMode)
        }
    }
}
