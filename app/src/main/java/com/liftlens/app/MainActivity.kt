package com.liftlens.app

import android.content.Intent
import android.net.Uri
import android.os.Build
import android.os.Bundle
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import androidx.activity.viewModels
import androidx.appcompat.app.AppCompatActivity
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import com.liftlens.app.tasks.AnalysisForegroundService
import com.liftlens.app.ui.LiftLensScreen
import com.liftlens.app.ui.MainViewModel
import com.liftlens.app.ui.theme.LiftLensTheme
import com.liftlens.app.ui.theme.ThemePreferences

class MainActivity : AppCompatActivity() {

    private val viewModel: MainViewModel by viewModels()

    override fun onCreate(savedInstanceState: Bundle?) {
        ThemePreferences.applyNightMode(ThemePreferences.getThemeMode(this))
        super.onCreate(savedInstanceState)
        enableEdgeToEdge()
        // Only consume the launch intent on initial creation, never on configuration/recreation
        // or when Android relaunches the task from Recents history.
        if (savedInstanceState == null) {
            handleIncomingIntent(intent)
        }

        setContent {
            val state by viewModel.uiState.collectAsState()
            LiftLensTheme(themeMode = state.themeMode) {
                LiftLensScreen(viewModel = viewModel)
            }
        }
    }

    override fun onNewIntent(intent: Intent) {
        super.onNewIntent(intent)
        setIntent(intent)
        handleIncomingIntent(intent)
    }

    private fun handleIncomingIntent(intent: Intent?) {
        if (intent == null) return
        if ((intent.flags and Intent.FLAG_ACTIVITY_LAUNCHED_FROM_HISTORY) != 0) {
            return
        }

        val taskIdFromNotif = intent.getStringExtra(AnalysisForegroundService.EXTRA_TASK_ID)
        if (!taskIdFromNotif.isNullOrBlank()) {
            viewModel.openTask(taskIdFromNotif)
            setIntent(Intent(Intent.ACTION_MAIN))
            return
        }

        val incomingUri: Uri? = when (intent.action) {
            Intent.ACTION_SEND -> {
                if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) {
                    intent.getParcelableExtra(Intent.EXTRA_STREAM, Uri::class.java)
                } else {
                    @Suppress("DEPRECATION")
                    intent.getParcelableExtra(Intent.EXTRA_STREAM)
                }
            }
            Intent.ACTION_VIEW -> intent.data
            else -> null
        }

        if (incomingUri != null) {
            viewModel.onVideoSelected(incomingUri, fromExternalShare = true)
            // Clear consumed share intent so future lifecycle events cannot re-trigger it
            setIntent(Intent(Intent.ACTION_MAIN))
        }
    }
}
