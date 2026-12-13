package com.liftlens.app.domain.model

/**
 * Controls the app's visual theme:
 * - [SYSTEM]: follows the Android device's light/dark setting automatically.
 * - [LIGHT]: forces high-contrast light mode.
 * - [DARK]: forces dark mode.
 */
enum class AppThemeMode {
    SYSTEM,
    LIGHT,
    DARK;

    fun next(): AppThemeMode = when (this) {
        SYSTEM -> LIGHT
        LIGHT -> DARK
        DARK -> SYSTEM
    }
}
