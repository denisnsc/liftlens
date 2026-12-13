package com.liftlens.app.ui.theme

import android.app.Activity
import androidx.compose.foundation.isSystemInDarkTheme
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.darkColorScheme
import androidx.compose.material3.lightColorScheme
import androidx.compose.runtime.Composable
import androidx.compose.runtime.CompositionLocalProvider
import androidx.compose.runtime.Immutable
import androidx.compose.runtime.SideEffect
import androidx.compose.runtime.staticCompositionLocalOf
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.platform.LocalView
import androidx.core.view.WindowCompat
import com.liftlens.app.domain.model.AppThemeMode

@Immutable
data class LiftLensColors(
    val isDark: Boolean,
    val bg: Color,
    val surface: Color,
    val surfaceElevated: Color,
    val border: Color,
    val accent: Color,
    val onAccent: Color,
    val accentOrange: Color,
    val telegramBlue: Color,
    val verdictGreen: Color,
    val verdictYellow: Color,
    val verdictRed: Color,
    val textPrimary: Color,
    val textSecondary: Color
)

private val DarkPalette = LiftLensColors(
    isDark = true,
    bg = Color(0xFF0D1117),
    surface = Color(0xFF161B22),
    surfaceElevated = Color(0xFF1F2733),
    border = Color(0xFF2B3442),
    accent = Color(0xFF22D3EE),
    onAccent = Color(0xFF06202A),
    accentOrange = Color(0xFFF97316),
    telegramBlue = Color(0xFF2AABEE),
    verdictGreen = Color(0xFF22C55E),
    verdictYellow = Color(0xFFEAB308),
    verdictRed = Color(0xFFEF4444),
    textPrimary = Color(0xFFF8FAFC),
    textSecondary = Color(0xFF94A3B8)
)

private val LightPalette = LiftLensColors(
    isDark = false,
    bg = Color(0xFFF1F5F9),
    surface = Color(0xFFFFFFFF),
    surfaceElevated = Color(0xFFE2E8F0),
    border = Color(0xFFCBD5E1),
    accent = Color(0xFF0284C7),
    onAccent = Color(0xFFFFFFFF),
    accentOrange = Color(0xFFEA580C),
    telegramBlue = Color(0xFF0088CC),
    verdictGreen = Color(0xFF16A34A),
    verdictYellow = Color(0xFFB45309),
    verdictRed = Color(0xFFDC2626),
    textPrimary = Color(0xFF0F172A),
    textSecondary = Color(0xFF475569)
)

private val LiftLensDarkScheme = darkColorScheme(
    primary = DarkPalette.accent,
    onPrimary = DarkPalette.onAccent,
    secondary = DarkPalette.accentOrange,
    onSecondary = Color.White,
    background = DarkPalette.bg,
    onBackground = DarkPalette.textPrimary,
    surface = DarkPalette.surface,
    onSurface = DarkPalette.textPrimary,
    surfaceVariant = DarkPalette.surfaceElevated,
    onSurfaceVariant = DarkPalette.textSecondary,
    outline = DarkPalette.border,
    error = DarkPalette.verdictRed
)

private val LiftLensLightScheme = lightColorScheme(
    primary = LightPalette.accent,
    onPrimary = LightPalette.onAccent,
    secondary = LightPalette.accentOrange,
    onSecondary = Color.White,
    background = LightPalette.bg,
    onBackground = LightPalette.textPrimary,
    surface = LightPalette.surface,
    onSurface = LightPalette.textPrimary,
    surfaceVariant = LightPalette.surfaceElevated,
    onSurfaceVariant = LightPalette.textSecondary,
    outline = LightPalette.border,
    error = LightPalette.verdictRed
)

private val LocalLiftLensColors = staticCompositionLocalOf { DarkPalette }

object LiftLensTheme {
    val colors: LiftLensColors
        @Composable
        get() = LocalLiftLensColors.current
}

@Composable
fun LiftLensTheme(
    themeMode: AppThemeMode = AppThemeMode.SYSTEM,
    content: @Composable () -> Unit
) {
    val useDark = when (themeMode) {
        AppThemeMode.SYSTEM -> isSystemInDarkTheme()
        AppThemeMode.LIGHT -> false
        AppThemeMode.DARK -> true
    }

    val palette = if (useDark) DarkPalette else LightPalette
    val colorScheme = if (useDark) LiftLensDarkScheme else LiftLensLightScheme

    val view = LocalView.current
    if (!view.isInEditMode) {
        SideEffect {
            val window = (view.context as? Activity)?.window ?: return@SideEffect
            val controller = WindowCompat.getInsetsController(window, view)
            controller.isAppearanceLightStatusBars = !useDark
            controller.isAppearanceLightNavigationBars = !useDark
        }
    }

    CompositionLocalProvider(LocalLiftLensColors provides palette) {
        MaterialTheme(
            colorScheme = colorScheme,
            content = content
        )
    }
}
