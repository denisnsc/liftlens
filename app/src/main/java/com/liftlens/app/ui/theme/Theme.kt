package com.liftlens.app.ui.theme

import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.darkColorScheme
import androidx.compose.runtime.Composable
import androidx.compose.ui.graphics.Color

val BgDark = Color(0xFF0D1117)
val SurfaceDark = Color(0xFF161B22)
val SurfaceElevated = Color(0xFF1F2733)
val AccentCyan = Color(0xFF22D3EE)
val AccentOrange = Color(0xFFF97316)
val TelegramBlue = Color(0xFF2AABEE)
val VerdictGreen = Color(0xFF22C55E)
val VerdictYellow = Color(0xFFEAB308)
val VerdictRed = Color(0xFFEF4444)
val TextPrimary = Color(0xFFF8FAFC)
val TextSecondary = Color(0xFF94A3B8)

private val LiftLensDarkColors = darkColorScheme(
    primary = AccentCyan,
    onPrimary = Color(0xFF042F2E),
    secondary = AccentOrange,
    onSecondary = Color.White,
    background = BgDark,
    onBackground = TextPrimary,
    surface = SurfaceDark,
    onSurface = TextPrimary,
    surfaceVariant = SurfaceElevated,
    onSurfaceVariant = TextSecondary,
    error = VerdictRed
)

@Composable
fun LiftLensTheme(content: @Composable () -> Unit) {
    MaterialTheme(
        colorScheme = LiftLensDarkColors,
        content = content
    )
}
