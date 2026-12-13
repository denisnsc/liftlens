package com.liftlens.app.ui

import android.Manifest
import android.net.Uri
import android.os.Build
import androidx.activity.compose.BackHandler
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.PickVisualMediaRequest
import androidx.activity.result.contract.ActivityResultContracts
import androidx.annotation.StringRes
import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.ExperimentalLayoutApi
import androidx.compose.foundation.layout.FlowRow
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.automirrored.filled.ArrowBack
import androidx.compose.material.icons.automirrored.filled.Send
import androidx.compose.material.icons.filled.BrightnessAuto
import androidx.compose.material.icons.filled.Check
import androidx.compose.material.icons.filled.CheckCircle
import androidx.compose.material.icons.filled.Close
import androidx.compose.material.icons.filled.ContentCopy
import androidx.compose.material.icons.filled.DarkMode
import androidx.compose.material.icons.filled.DeleteOutline
import androidx.compose.material.icons.filled.Download
import androidx.compose.material.icons.filled.FitnessCenter
import androidx.compose.material.icons.filled.History
import androidx.compose.material.icons.filled.LightMode
import androidx.compose.material.icons.filled.PlayArrow
import androidx.compose.material.icons.filled.Refresh
import androidx.compose.material.icons.filled.Schedule
import androidx.compose.material.icons.filled.Share
import androidx.compose.material.icons.filled.Tune
import androidx.compose.material.icons.filled.VideoLibrary
import androidx.compose.material.icons.filled.Warning
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.Card
import androidx.compose.material3.CardDefaults
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.FilterChip
import androidx.compose.material3.FilterChipDefaults
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Scaffold
import androidx.compose.material3.Slider
import androidx.compose.material3.SliderDefaults
import androidx.compose.material3.Surface
import androidx.compose.material3.Switch
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.material3.TopAppBar
import androidx.compose.material3.TopAppBarDefaults
import androidx.compose.runtime.Composable
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Brush
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.liftlens.app.R
import com.liftlens.app.domain.biomechanics.PowerliftingAnalyzer
import com.liftlens.app.domain.model.AcceleratorPreference
import com.liftlens.app.domain.model.AnalysisConfig
import com.liftlens.app.domain.model.AppLanguage
import com.liftlens.app.domain.model.AppThemeMode
import com.liftlens.app.domain.model.LiftType
import com.liftlens.app.domain.model.PoseModelTier
import com.liftlens.app.domain.model.RepMetrics
import com.liftlens.app.domain.model.SetAnalysisResult
import com.liftlens.app.domain.model.Verdict
import com.liftlens.app.share.TelegramShareHelper
import com.liftlens.app.tasks.AnalysisForegroundService
import com.liftlens.app.tasks.AnalysisTaskRecord
import com.liftlens.app.tasks.AnalysisTaskStatus
import com.liftlens.app.ui.theme.LiftLensColors
import com.liftlens.app.ui.theme.LiftLensTheme
import com.liftlens.app.vision.ModelPackState
import java.io.File
import java.text.SimpleDateFormat
import java.util.Calendar
import java.util.Date
import java.util.Locale

@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun LiftLensScreen(viewModel: MainViewModel) {
    val state by viewModel.uiState.collectAsState()
    val context = LocalContext.current
    val colors = LiftLensTheme.colors

    var askedNotificationPermission by rememberSaveable { mutableStateOf(false) }
    var showClearHistoryDialog by rememberSaveable { mutableStateOf(false) }

    val videoPicker = rememberLauncherForActivityResult(
        contract = ActivityResultContracts.PickVisualMedia()
    ) { uri ->
        if (uri != null) {
            viewModel.onVideoSelected(uri, fromExternalShare = false)
        }
    }

    val notificationPermissionLauncher = rememberLauncherForActivityResult(
        contract = ActivityResultContracts.RequestPermission()
    ) { /* Service runs regardless; permission simply enables visible progress shade notifications */ }

    fun maybeAskNotificationPermission() {
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU &&
            !askedNotificationPermission &&
            !AnalysisForegroundService.canPostNotifications(context)
        ) {
            askedNotificationPermission = true
            notificationPermissionLauncher.launch(Manifest.permission.POST_NOTIFICATIONS)
        }
    }

    fun launchPicker() {
        videoPicker.launch(PickVisualMediaRequest(ActivityResultContracts.PickVisualMedia.VideoOnly))
    }

    val selectedTask = state.selectedTask
    val isInDetailOrSetup = selectedTask != null || state.draftVideo != null

    BackHandler(enabled = isInDetailOrSetup) {
        viewModel.navigateToHome()
    }

    if (showClearHistoryDialog) {
        AlertDialog(
            onDismissRequest = { showClearHistoryDialog = false },
            containerColor = colors.surface,
            title = { Text(stringResource(R.string.ui_clear_history_dialog_title), color = colors.textPrimary) },
            text = { Text(stringResource(R.string.ui_clear_history_dialog_body), color = colors.textSecondary) },
            confirmButton = {
                TextButton(
                    onClick = {
                        showClearHistoryDialog = false
                        viewModel.clearHistory()
                    }
                ) {
                    Text(stringResource(R.string.ui_clear_history_confirm), color = colors.verdictRed, fontWeight = FontWeight.Bold)
                }
            },
            dismissButton = {
                TextButton(onClick = { showClearHistoryDialog = false }) {
                    Text(stringResource(R.string.ui_cancel_button), color = colors.textSecondary)
                }
            }
        )
    }

    Scaffold(
        containerColor = colors.bg,
        topBar = {
            TopAppBar(
                navigationIcon = {
                    if (isInDetailOrSetup) {
                        IconButton(onClick = { viewModel.navigateToHome() }) {
                            Icon(
                                imageVector = Icons.AutoMirrored.Filled.ArrowBack,
                                contentDescription = stringResource(R.string.ui_back_to_tasks),
                                tint = colors.textPrimary
                            )
                        }
                    }
                },
                title = {
                    Row(verticalAlignment = Alignment.CenterVertically) {
                        if (!isInDetailOrSetup) {
                            Icon(
                                imageVector = Icons.Default.FitnessCenter,
                                contentDescription = null,
                                tint = colors.accent,
                                modifier = Modifier.size(22.dp)
                            )
                            Spacer(Modifier.width(8.dp))
                        }
                        Column {
                            Text(
                                text = stringResource(R.string.app_name),
                                fontWeight = FontWeight.Bold,
                                fontSize = 18.sp,
                                color = colors.textPrimary
                            )
                            Text(
                                text = stringResource(R.string.ui_app_subtitle),
                                fontSize = 10.sp,
                                color = colors.textSecondary,
                                maxLines = 1,
                                overflow = TextOverflow.Ellipsis
                            )
                        }
                    }
                },
                actions = {
                    ThemeQuickToggle(
                        themeMode = state.themeMode,
                        onCycle = { viewModel.cycleThemeMode() }
                    )
                    LanguageSwitcher(
                        selected = state.config.language,
                        onSelect = { viewModel.selectLanguage(it) }
                    )
                    if (isInDetailOrSetup) {
                        IconButton(onClick = { launchPicker() }) {
                            Icon(
                                imageVector = Icons.Default.VideoLibrary,
                                contentDescription = stringResource(R.string.ui_pick_another_video_cd),
                                tint = colors.textPrimary
                            )
                        }
                    }
                },
                colors = TopAppBarDefaults.topAppBarColors(containerColor = colors.bg)
            )
        }
    ) { innerPadding ->
        Column(
            modifier = Modifier
                .fillMaxSize()
                .padding(innerPadding)
                .verticalScroll(rememberScrollState())
                .padding(horizontal = 16.dp, vertical = 10.dp),
            verticalArrangement = Arrangement.spacedBy(14.dp)
        ) {
            if (state.modelState !is ModelPackState.Ready) {
                ModelPackDownloadCard(
                    modelState = state.modelState,
                    onRetry = { viewModel.ensureModelsReadyOnStart() },
                    onCancel = { viewModel.cancelModelDownload() }
                )
            }

            if (state.isPreparingVideo) {
                Card(
                    colors = CardDefaults.cardColors(containerColor = colors.surface),
                    border = BorderStroke(1.dp, colors.accent.copy(alpha = 0.45f)),
                    shape = RoundedCornerShape(14.dp),
                    modifier = Modifier.fillMaxWidth()
                ) {
                    Column(
                        modifier = Modifier.padding(14.dp),
                        verticalArrangement = Arrangement.spacedBy(8.dp)
                    ) {
                        Text(
                            text = stringResource(R.string.ui_preparing_video),
                            color = colors.textPrimary,
                            fontSize = 13.sp,
                            fontWeight = FontWeight.Medium
                        )
                        LinearProgressIndicator(
                            color = colors.accent,
                            trackColor = colors.surfaceElevated,
                            modifier = Modifier
                                .fillMaxWidth()
                                .height(6.dp)
                                .clip(RoundedCornerShape(6.dp))
                        )
                    }
                }
            }

            // Show floating background-progress banner whenever another task is running while on Setup or another task
            val bgTask = state.activeRunningTask ?: state.activeQueuedTasks.firstOrNull()
            if (bgTask != null && isInDetailOrSetup && selectedTask?.id != bgTask.id) {
                ActiveBackgroundBanner(
                    task = bgTask,
                    extraQueuedCount = (state.activeTasksCount - 1).coerceAtLeast(0),
                    onOpen = { viewModel.openTask(bgTask.id) }
                )
            }

            when {
                state.draftVideo != null -> {
                    SetupAndLaunchSection(
                        state = state,
                        draft = state.draftVideo!!,
                        onSelectLift = { viewModel.selectLiftType(it) },
                        onSelectPoseModel = { viewModel.selectPoseModel(it) },
                        onSelectAccelerator = { viewModel.selectAccelerator(it) },
                        onHeightChange = { viewModel.setLifterHeight(it) },
                        onStrictChange = { viewModel.setStrictIpf(it) },
                        onToggleSkeleton = { viewModel.toggleSkeleton(it) },
                        onToggleBarPath = { viewModel.toggleBarPath(it) },
                        onToggleAngles = { viewModel.toggleAngles(it) },
                        onStartAnalysis = {
                            maybeAskNotificationPermission()
                            viewModel.startAnalysis()
                        },
                        onChangeVideo = { launchPicker() }
                    )
                }

                selectedTask != null -> {
                    TaskDetailSection(
                        state = state,
                        task = selectedTask,
                        onBackToTasks = { viewModel.navigateToHome() },
                        onCancelTask = { viewModel.cancelTask(selectedTask.id) },
                        onRetryTask = {
                            maybeAskNotificationPermission()
                            viewModel.retryTask(selectedTask.id)
                        },
                        onReanalyzeInSetup = { viewModel.openTaskForReanalysis(selectedTask.id) },
                        onDeleteTask = { viewModel.deleteTask(selectedTask.id) },
                        onToggleOriginal = { viewModel.toggleShowOriginal(it) },
                        onSeekRep = { sec -> viewModel.seekToSecond(sec) },
                        onSeekHandled = { viewModel.clearSeekRequest() },
                        onPickAnother = { launchPicker() }
                    )
                }

                else -> {
                    if (state.tasks.isEmpty()) {
                        EmptyPickerHero(onPickVideo = { launchPicker() })
                    } else {
                        CompactPickerHeader(onPickVideo = { launchPicker() })
                        TasksHistorySection(
                            tasks = state.tasks,
                            onOpenTask = { viewModel.openTask(it.id) },
                            onCancelTask = { viewModel.cancelTask(it.id) },
                            onRetryTask = {
                                maybeAskNotificationPermission()
                                viewModel.retryTask(it.id)
                            },
                            onDeleteTask = { viewModel.deleteTask(it.id) },
                            onRequestClearHistory = { showClearHistoryDialog = true }
                        )
                    }
                    ModelAndHardwareCard(
                        selectedTier = state.config.poseModel,
                        cachedTiers = state.cachedTiers,
                        selectedAccel = state.config.accelerator,
                        selectedTheme = state.themeMode,
                        onSelectTier = { viewModel.selectPoseModel(it) },
                        onSelectAccel = { viewModel.selectAccelerator(it) },
                        onSelectTheme = { viewModel.selectThemeMode(it) }
                    )
                }
            }

            state.errorMessage?.let { err ->
                Card(
                    colors = CardDefaults.cardColors(containerColor = colors.verdictRed.copy(alpha = 0.14f)),
                    border = BorderStroke(1.dp, colors.verdictRed.copy(alpha = 0.5f)),
                    shape = RoundedCornerShape(14.dp),
                    modifier = Modifier.fillMaxWidth()
                ) {
                    Row(
                        modifier = Modifier.padding(14.dp),
                        verticalAlignment = Alignment.CenterVertically
                    ) {
                        Icon(Icons.Default.Warning, contentDescription = null, tint = colors.verdictRed)
                        Spacer(Modifier.width(10.dp))
                        Text(err, color = colors.textPrimary, fontSize = 13.sp)
                    }
                }
            }

            Spacer(Modifier.height(24.dp))
        }
    }
}

@Composable
private fun ThemeQuickToggle(
    themeMode: AppThemeMode,
    onCycle: () -> Unit
) {
    val colors = LiftLensTheme.colors
    val icon = when (themeMode) {
        AppThemeMode.SYSTEM -> Icons.Default.BrightnessAuto
        AppThemeMode.LIGHT -> Icons.Default.LightMode
        AppThemeMode.DARK -> Icons.Default.DarkMode
    }
    val cdRes = when (themeMode) {
        AppThemeMode.SYSTEM -> R.string.ui_theme_system
        AppThemeMode.LIGHT -> R.string.ui_theme_light
        AppThemeMode.DARK -> R.string.ui_theme_dark
    }
    IconButton(
        onClick = onCycle,
        modifier = Modifier.size(36.dp)
    ) {
        Icon(
            imageVector = icon,
            contentDescription = stringResource(cdRes),
            tint = colors.textPrimary,
            modifier = Modifier.size(20.dp)
        )
    }
}

@Composable
private fun ActiveBackgroundBanner(
    task: AnalysisTaskRecord,
    extraQueuedCount: Int,
    onOpen: () -> Unit
) {
    val colors = LiftLensTheme.colors
    val pct = (task.progressFraction * 100f).toInt().coerceIn(0, 100)
    val label = if (task.status == AnalysisTaskStatus.RUNNING) {
        if (extraQueuedCount > 0) {
            stringResource(R.string.ui_bg_banner_running_queue, pct, extraQueuedCount)
        } else {
            stringResource(R.string.ui_bg_banner_running, pct)
        }
    } else {
        stringResource(R.string.ui_bg_banner_queued)
    }

    Card(
        colors = CardDefaults.cardColors(containerColor = colors.accent.copy(alpha = 0.14f)),
        border = BorderStroke(1.dp, colors.accent.copy(alpha = 0.45f)),
        shape = RoundedCornerShape(14.dp),
        modifier = Modifier
            .fillMaxWidth()
            .clickable { onOpen() }
    ) {
        Column(
            modifier = Modifier.padding(horizontal = 14.dp, vertical = 10.dp),
            verticalArrangement = Arrangement.spacedBy(6.dp)
        ) {
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.SpaceBetween,
                verticalAlignment = Alignment.CenterVertically
            ) {
                Text(
                    text = label,
                    color = colors.accent,
                    fontWeight = FontWeight.SemiBold,
                    fontSize = 13.sp,
                    modifier = Modifier.weight(1f)
                )
                Text(
                    text = stringResource(R.string.ui_bg_banner_view),
                    color = colors.textPrimary,
                    fontWeight = FontWeight.Bold,
                    fontSize = 12.sp
                )
            }
            if (task.progressStage.isNotBlank()) {
                Text(
                    text = task.progressStage,
                    color = colors.textSecondary,
                    fontSize = 11.5.sp,
                    maxLines = 1,
                    overflow = TextOverflow.Ellipsis
                )
            }
            LinearProgressIndicator(
                progress = { task.progressFraction.coerceIn(0f, 1f) },
                color = colors.accent,
                trackColor = colors.surfaceElevated,
                modifier = Modifier
                    .fillMaxWidth()
                    .height(5.dp)
                    .clip(RoundedCornerShape(4.dp))
            )
        }
    }
}

@Composable
private fun CompactPickerHeader(onPickVideo: () -> Unit) {
    val colors = LiftLensTheme.colors
    Card(
        colors = CardDefaults.cardColors(containerColor = colors.surface),
        shape = RoundedCornerShape(18.dp),
        border = BorderStroke(1.dp, colors.border),
        modifier = Modifier.fillMaxWidth()
    ) {
        Column(
            modifier = Modifier.padding(16.dp),
            verticalArrangement = Arrangement.spacedBy(10.dp)
        ) {
            Button(
                onClick = onPickVideo,
                colors = ButtonDefaults.buttonColors(containerColor = colors.accent, contentColor = colors.onAccent),
                shape = RoundedCornerShape(14.dp),
                contentPadding = PaddingValues(horizontal = 20.dp, vertical = 14.dp),
                modifier = Modifier.fillMaxWidth()
            ) {
                Icon(Icons.Default.VideoLibrary, contentDescription = null)
                Spacer(Modifier.width(8.dp))
                Text(stringResource(R.string.ui_pick_video_button), fontWeight = FontWeight.Bold, fontSize = 15.sp)
            }
            Text(
                text = stringResource(R.string.ui_telegram_tip_compact),
                color = colors.textSecondary,
                fontSize = 12.sp
            )
        }
    }
}

@Composable
private fun TasksHistorySection(
    tasks: List<AnalysisTaskRecord>,
    onOpenTask: (AnalysisTaskRecord) -> Unit,
    onCancelTask: (AnalysisTaskRecord) -> Unit,
    onRetryTask: (AnalysisTaskRecord) -> Unit,
    onDeleteTask: (AnalysisTaskRecord) -> Unit,
    onRequestClearHistory: () -> Unit
) {
    val colors = LiftLensTheme.colors
    val hasTerminalTasks = tasks.any { it.status.isTerminal }

    Column(verticalArrangement = Arrangement.spacedBy(10.dp)) {
        Row(
            modifier = Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.SpaceBetween,
            verticalAlignment = Alignment.CenterVertically
        ) {
            Row(
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.spacedBy(6.dp)
            ) {
                Icon(
                    imageVector = Icons.Default.History,
                    contentDescription = null,
                    tint = colors.accent,
                    modifier = Modifier.size(18.dp)
                )
                Text(
                    text = stringResource(R.string.ui_tasks_section_title, tasks.size),
                    color = colors.textPrimary,
                    fontWeight = FontWeight.Bold,
                    fontSize = 15.sp
                )
            }
            if (hasTerminalTasks) {
                Text(
                    text = stringResource(R.string.ui_clear_history_action),
                    color = colors.textSecondary,
                    fontSize = 12.5.sp,
                    modifier = Modifier
                        .clip(RoundedCornerShape(8.dp))
                        .clickable { onRequestClearHistory() }
                        .padding(horizontal = 8.dp, vertical = 4.dp)
                )
            }
        }

        tasks.forEach { task ->
            TaskHistoryCard(
                task = task,
                onClick = { onOpenTask(task) },
                onCancel = { onCancelTask(task) },
                onRetry = { onRetryTask(task) },
                onDelete = { onDeleteTask(task) }
            )
        }
    }
}

@Composable
private fun TaskHistoryCard(
    task: AnalysisTaskRecord,
    onClick: () -> Unit,
    onCancel: () -> Unit,
    onRetry: () -> Unit,
    onDelete: () -> Unit
) {
    val colors = LiftLensTheme.colors
    val accentColor = when (task.status) {
        AnalysisTaskStatus.RUNNING -> colors.accent
        AnalysisTaskStatus.QUEUED -> colors.accent.copy(alpha = 0.8f)
        AnalysisTaskStatus.COMPLETED -> task.summary?.overallVerdict?.let { verdictColor(it, colors) } ?: colors.verdictGreen
        AnalysisTaskStatus.INTERRUPTED -> colors.verdictYellow
        AnalysisTaskStatus.FAILED -> colors.verdictRed
        AnalysisTaskStatus.CANCELLED -> colors.textSecondary
    }

    val badgeText = when (task.status) {
        AnalysisTaskStatus.RUNNING -> "${(task.progressFraction * 100f).toInt().coerceIn(0, 100)}%"
        AnalysisTaskStatus.QUEUED -> stringResource(R.string.task_status_queued)
        AnalysisTaskStatus.COMPLETED -> task.summary?.overallVerdict?.let { stringResource(verdictTitleRes(it)) }
            ?: stringResource(R.string.task_status_completed)
        AnalysisTaskStatus.INTERRUPTED -> stringResource(R.string.task_status_interrupted)
        AnalysisTaskStatus.FAILED -> stringResource(R.string.task_status_failed)
        AnalysisTaskStatus.CANCELLED -> stringResource(R.string.task_status_cancelled)
    }

    val titleText = if (task.status == AnalysisTaskStatus.COMPLETED && task.summary != null) {
        val liftName = stringResource(liftTitleRes(task.summary.detectedLift))
        val repsCount = task.summary.reps.size
        val repsText = if (repsCount == 1) {
            stringResource(R.string.ui_reps_short_one)
        } else {
            stringResource(R.string.ui_reps_short_many, repsCount)
        }
        "$liftName • $repsText"
    } else if (task.config.selectedLift != LiftType.AUTO) {
        "${stringResource(liftTitleRes(task.config.selectedLift))} • ${task.sourceLabel}"
    } else {
        task.sourceLabel.ifBlank { stringResource(R.string.task_source_local_video) }
    }

    val modelTag = if (task.config.poseModel == PoseModelTier.FAST_3D) "NLF-S" else "NLF-L"
    val timestampText = formatTaskTime(task.createdAtMs)

    Card(
        colors = CardDefaults.cardColors(containerColor = colors.surface),
        border = BorderStroke(
            width = if (task.status == AnalysisTaskStatus.RUNNING) 1.5.dp else 1.dp,
            color = accentColor.copy(alpha = if (task.status == AnalysisTaskStatus.RUNNING) 0.65f else 0.35f)
        ),
        shape = RoundedCornerShape(16.dp),
        modifier = Modifier
            .fillMaxWidth()
            .clickable { onClick() }
    ) {
        Column(
            modifier = Modifier.padding(14.dp),
            verticalArrangement = Arrangement.spacedBy(8.dp)
        ) {
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.SpaceBetween,
                verticalAlignment = Alignment.CenterVertically
            ) {
                Row(
                    modifier = Modifier.weight(1f),
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.spacedBy(8.dp)
                ) {
                    Surface(
                        color = accentColor.copy(alpha = 0.16f),
                        shape = RoundedCornerShape(8.dp)
                    ) {
                        Text(
                            text = badgeText,
                            color = accentColor,
                            fontWeight = FontWeight.Bold,
                            fontSize = 11.sp,
                            modifier = Modifier.padding(horizontal = 8.dp, vertical = 3.dp)
                        )
                    }
                    Text(
                        text = titleText,
                        color = colors.textPrimary,
                        fontWeight = FontWeight.SemiBold,
                        fontSize = 14.sp,
                        maxLines = 1,
                        overflow = TextOverflow.Ellipsis
                    )
                }

                if (task.status.isActive) {
                    IconButton(
                        onClick = onCancel,
                        modifier = Modifier.size(32.dp)
                    ) {
                        Icon(
                            imageVector = Icons.Default.Close,
                            contentDescription = stringResource(R.string.ui_cancel_button),
                            tint = colors.textSecondary,
                            modifier = Modifier.size(18.dp)
                        )
                    }
                } else {
                    IconButton(
                        onClick = onDelete,
                        modifier = Modifier.size(32.dp)
                    ) {
                        Icon(
                            imageVector = Icons.Default.DeleteOutline,
                            contentDescription = stringResource(R.string.ui_delete_task_cd),
                            tint = colors.textSecondary,
                            modifier = Modifier.size(18.dp)
                        )
                    }
                }
            }

            when (task.status) {
                AnalysisTaskStatus.RUNNING -> {
                    Text(
                        text = task.progressStage.ifBlank { stringResource(R.string.ui_processing_on_device) },
                        color = colors.textSecondary,
                        fontSize = 12.sp,
                        maxLines = 1,
                        overflow = TextOverflow.Ellipsis
                    )
                    LinearProgressIndicator(
                        progress = { task.progressFraction.coerceIn(0f, 1f) },
                        color = colors.accent,
                        trackColor = colors.surfaceElevated,
                        modifier = Modifier
                            .fillMaxWidth()
                            .height(6.dp)
                            .clip(RoundedCornerShape(6.dp))
                    )
                }

                AnalysisTaskStatus.QUEUED -> {
                    Text(
                        text = stringResource(R.string.ui_task_waiting_in_queue),
                        color = colors.textSecondary,
                        fontSize = 12.sp
                    )
                    LinearProgressIndicator(
                        color = colors.accent.copy(alpha = 0.7f),
                        trackColor = colors.surfaceElevated,
                        modifier = Modifier
                            .fillMaxWidth()
                            .height(4.dp)
                            .clip(RoundedCornerShape(4.dp))
                    )
                }

                AnalysisTaskStatus.COMPLETED -> {
                    Text(
                        text = "${task.sourceLabel} • $modelTag • $timestampText",
                        color = colors.textSecondary,
                        fontSize = 11.5.sp,
                        maxLines = 1,
                        overflow = TextOverflow.Ellipsis
                    )
                }

                AnalysisTaskStatus.INTERRUPTED,
                AnalysisTaskStatus.FAILED,
                AnalysisTaskStatus.CANCELLED -> {
                    val detailLine = when (task.status) {
                        AnalysisTaskStatus.INTERRUPTED -> {
                            val pct = (task.progressFraction * 100f).toInt().coerceIn(0, 100)
                            stringResource(R.string.ui_task_interrupted_detail, pct)
                        }
                        AnalysisTaskStatus.FAILED -> task.errorMessage?.take(120)
                            ?: stringResource(R.string.task_status_failed)
                        else -> "$modelTag • $timestampText"
                    }
                    Row(
                        modifier = Modifier.fillMaxWidth(),
                        horizontalArrangement = Arrangement.SpaceBetween,
                        verticalAlignment = Alignment.CenterVertically
                    ) {
                        Text(
                            text = detailLine,
                            color = if (task.status == AnalysisTaskStatus.FAILED) colors.verdictRed else colors.textSecondary,
                            fontSize = 12.sp,
                            maxLines = 2,
                            overflow = TextOverflow.Ellipsis,
                            modifier = Modifier.weight(1f)
                        )
                        if (task.inputFileOrNull() != null) {
                            Spacer(Modifier.width(8.dp))
                            OutlinedButton(
                                onClick = onRetry,
                                contentPadding = PaddingValues(horizontal = 12.dp, vertical = 4.dp),
                                shape = RoundedCornerShape(10.dp)
                            ) {
                                Icon(Icons.Default.Refresh, contentDescription = null, modifier = Modifier.size(14.dp), tint = colors.accent)
                                Spacer(Modifier.width(4.dp))
                                Text(stringResource(R.string.ui_retry_button), fontSize = 12.sp, color = colors.accent)
                            }
                        }
                    }
                }
            }
        }
    }
}

@Composable
private fun TaskDetailSection(
    state: MainUiState,
    task: AnalysisTaskRecord,
    onBackToTasks: () -> Unit,
    onCancelTask: () -> Unit,
    onRetryTask: () -> Unit,
    onReanalyzeInSetup: () -> Unit,
    onDeleteTask: () -> Unit,
    onToggleOriginal: (Boolean) -> Unit,
    onSeekRep: (Float) -> Unit,
    onSeekHandled: () -> Unit,
    onPickAnother: () -> Unit
) {
    val context = LocalContext.current

    when (task.status) {
        AnalysisTaskStatus.RUNNING -> {
            AnalysisProgressCard(
                sourceLabel = task.sourceLabel,
                stage = task.progressStage,
                fraction = task.progressFraction,
                onBackToTasks = onBackToTasks,
                onCancel = onCancelTask
            )
        }

        AnalysisTaskStatus.QUEUED -> {
            QueuedTaskCard(
                sourceLabel = task.sourceLabel,
                onBackToTasks = onBackToTasks,
                onCancel = onCancelTask
            )
        }

        AnalysisTaskStatus.COMPLETED -> {
            val summary = task.summary
            val outputFile = task.outputFileOrNull()
            if (summary != null && outputFile != null) {
                val result = summary.toSetAnalysisResult()
                val inputUri = task.inputFileOrNull()?.let { Uri.fromFile(it) }
                ResultDashboard(
                    inputVideoUri = inputUri,
                    showOriginalVideo = state.showOriginalVideo,
                    seekRequestMs = state.seekRequestMs,
                    result = result,
                    outputFile = outputFile,
                    onToggleOriginal = onToggleOriginal,
                    onSeekRep = onSeekRep,
                    onSeekHandled = onSeekHandled,
                    onShareTelegram = {
                        TelegramShareHelper.shareToTelegram(context, outputFile, result.reportText)
                    },
                    onShareOther = {
                        TelegramShareHelper.shareGeneric(context, outputFile, result.reportText)
                    },
                    onCopyText = {
                        TelegramShareHelper.copyReportToClipboard(context, result.reportText)
                    },
                    onSaveGallery = {
                        TelegramShareHelper.saveVideoToGallery(context, outputFile)
                    },
                    onReanalyze = onReanalyzeInSetup,
                    onPickAnother = onPickAnother
                )
            } else {
                TaskTerminalStatusCard(
                    task = task,
                    onRetry = onRetryTask,
                    onEditSettings = onReanalyzeInSetup,
                    onDelete = onDeleteTask
                )
            }
        }

        AnalysisTaskStatus.INTERRUPTED,
        AnalysisTaskStatus.FAILED,
        AnalysisTaskStatus.CANCELLED -> {
            TaskTerminalStatusCard(
                task = task,
                onRetry = onRetryTask,
                onEditSettings = onReanalyzeInSetup,
                onDelete = onDeleteTask
            )
        }
    }
}

@Composable
private fun QueuedTaskCard(
    sourceLabel: String,
    onBackToTasks: () -> Unit,
    onCancel: () -> Unit
) {
    val colors = LiftLensTheme.colors
    Card(
        colors = CardDefaults.cardColors(containerColor = colors.surface),
        shape = RoundedCornerShape(20.dp),
        border = BorderStroke(1.dp, colors.accent.copy(alpha = 0.4f)),
        modifier = Modifier.fillMaxWidth()
    ) {
        Column(
            modifier = Modifier.padding(24.dp),
            verticalArrangement = Arrangement.spacedBy(14.dp),
            horizontalAlignment = Alignment.CenterHorizontally
        ) {
            Icon(
                imageVector = Icons.Default.Schedule,
                contentDescription = null,
                tint = colors.accent,
                modifier = Modifier.size(40.dp)
            )
            Text(
                text = stringResource(R.string.task_status_queued),
                fontSize = 20.sp,
                fontWeight = FontWeight.Bold,
                color = colors.textPrimary
            )
            if (sourceLabel.isNotBlank()) {
                Text(
                    text = sourceLabel,
                    color = colors.textSecondary,
                    fontSize = 13.sp,
                    textAlign = TextAlign.Center
                )
            }
            LinearProgressIndicator(
                color = colors.accent,
                trackColor = colors.surfaceElevated,
                modifier = Modifier
                    .fillMaxWidth()
                    .height(6.dp)
                    .clip(RoundedCornerShape(6.dp))
            )
            Text(
                text = stringResource(R.string.ui_task_waiting_in_queue),
                color = colors.textSecondary,
                fontSize = 12.5.sp,
                textAlign = TextAlign.Center
            )
            Row(horizontalArrangement = Arrangement.spacedBy(10.dp)) {
                OutlinedButton(onClick = onBackToTasks, shape = RoundedCornerShape(12.dp)) {
                    Text(stringResource(R.string.ui_back_to_tasks), color = colors.accent)
                }
                OutlinedButton(onClick = onCancel, shape = RoundedCornerShape(12.dp)) {
                    Text(stringResource(R.string.ui_cancel_button), color = colors.textSecondary)
                }
            }
        }
    }
}

@Composable
private fun TaskTerminalStatusCard(
    task: AnalysisTaskRecord,
    onRetry: () -> Unit,
    onEditSettings: () -> Unit,
    onDelete: () -> Unit
) {
    val colors = LiftLensTheme.colors
    val accent = when (task.status) {
        AnalysisTaskStatus.INTERRUPTED -> colors.verdictYellow
        AnalysisTaskStatus.FAILED -> colors.verdictRed
        else -> colors.textSecondary
    }
    val heading = when (task.status) {
        AnalysisTaskStatus.INTERRUPTED -> stringResource(R.string.task_status_interrupted)
        AnalysisTaskStatus.FAILED -> stringResource(R.string.task_status_failed)
        AnalysisTaskStatus.CANCELLED -> stringResource(R.string.task_status_cancelled)
        else -> stringResource(R.string.ui_video_file_unavailable)
    }
    val body = when (task.status) {
        AnalysisTaskStatus.INTERRUPTED -> stringResource(
            R.string.ui_task_interrupted_detail,
            (task.progressFraction * 100f).toInt().coerceIn(0, 100)
        )
        AnalysisTaskStatus.FAILED -> task.errorMessage ?: stringResource(R.string.task_status_failed)
        AnalysisTaskStatus.CANCELLED -> stringResource(R.string.ui_task_cancelled_detail)
        else -> stringResource(R.string.ui_video_file_unavailable)
    }

    val hasInput = task.inputFileOrNull() != null

    Card(
        colors = CardDefaults.cardColors(containerColor = colors.surface),
        border = BorderStroke(1.dp, accent.copy(alpha = 0.5f)),
        shape = RoundedCornerShape(18.dp),
        modifier = Modifier.fillMaxWidth()
    ) {
        Column(
            modifier = Modifier.padding(20.dp),
            verticalArrangement = Arrangement.spacedBy(12.dp),
            horizontalAlignment = Alignment.CenterHorizontally
        ) {
            Icon(
                imageVector = Icons.Default.Warning,
                contentDescription = null,
                tint = accent,
                modifier = Modifier.size(36.dp)
            )
            Text(
                text = heading,
                color = colors.textPrimary,
                fontSize = 18.sp,
                fontWeight = FontWeight.Bold
            )
            if (task.sourceLabel.isNotBlank()) {
                Text(
                    text = task.sourceLabel,
                    color = colors.textSecondary,
                    fontSize = 13.sp
                )
            }
            Text(
                text = body,
                color = colors.textSecondary,
                fontSize = 13.sp,
                textAlign = TextAlign.Center
            )

            if (hasInput) {
                Button(
                    onClick = onRetry,
                    colors = ButtonDefaults.buttonColors(containerColor = colors.accent, contentColor = colors.onAccent),
                    shape = RoundedCornerShape(14.dp),
                    modifier = Modifier.fillMaxWidth()
                ) {
                    Icon(Icons.Default.Refresh, contentDescription = null, modifier = Modifier.size(18.dp))
                    Spacer(Modifier.width(8.dp))
                    Text(stringResource(R.string.ui_retry_button), fontWeight = FontWeight.Bold)
                }

                OutlinedButton(
                    onClick = onEditSettings,
                    shape = RoundedCornerShape(12.dp),
                    modifier = Modifier.fillMaxWidth()
                ) {
                    Icon(Icons.Default.Tune, contentDescription = null, modifier = Modifier.size(16.dp))
                    Spacer(Modifier.width(6.dp))
                    Text(stringResource(R.string.ui_edit_settings_button), color = colors.textPrimary)
                }
            }

            OutlinedButton(
                onClick = onDelete,
                shape = RoundedCornerShape(12.dp),
                modifier = Modifier.fillMaxWidth()
            ) {
                Icon(Icons.Default.DeleteOutline, contentDescription = null, modifier = Modifier.size(16.dp), tint = colors.verdictRed)
                Spacer(Modifier.width(6.dp))
                Text(stringResource(R.string.ui_delete_task_button), color = colors.verdictRed)
            }
        }
    }
}

@Composable
private fun LanguageSwitcher(
    selected: AppLanguage,
    onSelect: (AppLanguage) -> Unit
) {
    val colors = LiftLensTheme.colors
    Surface(
        color = colors.surfaceElevated,
        shape = RoundedCornerShape(10.dp),
        modifier = Modifier.padding(end = 6.dp)
    ) {
        Row(
            modifier = Modifier.padding(2.dp),
            horizontalArrangement = Arrangement.spacedBy(2.dp),
            verticalAlignment = Alignment.CenterVertically
        ) {
            AppLanguage.entries.forEach { lang ->
                val isSelected = lang == selected
                Box(
                    modifier = Modifier
                        .clip(RoundedCornerShape(8.dp))
                        .background(if (isSelected) colors.accent else Color.Transparent)
                        .clickable { onSelect(lang) }
                        .padding(horizontal = 7.dp, vertical = 4.dp),
                    contentAlignment = Alignment.Center
                ) {
                    Text(
                        text = lang.code,
                        fontSize = 11.sp,
                        fontWeight = if (isSelected) FontWeight.Bold else FontWeight.Medium,
                        color = if (isSelected) colors.onAccent else colors.textSecondary
                    )
                }
            }
        }
    }
}

@Composable
private fun ModelPackDownloadCard(
    modelState: ModelPackState,
    onRetry: () -> Unit,
    onCancel: () -> Unit
) {
    val colors = LiftLensTheme.colors
    val isError = modelState is ModelPackState.Error
    val borderColor = if (isError) colors.verdictRed.copy(alpha = 0.55f) else colors.accent.copy(alpha = 0.45f)
    Card(
        colors = CardDefaults.cardColors(containerColor = colors.surface),
        border = BorderStroke(1.dp, borderColor),
        shape = RoundedCornerShape(16.dp),
        modifier = Modifier.fillMaxWidth()
    ) {
        Column(
            modifier = Modifier.padding(16.dp),
            verticalArrangement = Arrangement.spacedBy(10.dp)
        ) {
            Row(
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.spacedBy(8.dp)
            ) {
                Icon(
                    imageVector = if (isError) Icons.Default.Warning else Icons.Default.Download,
                    contentDescription = null,
                    tint = if (isError) colors.verdictRed else colors.accent,
                    modifier = Modifier.size(20.dp)
                )
                Text(
                    text = stringResource(R.string.ui_model_pack_title),
                    color = colors.textPrimary,
                    fontWeight = FontWeight.Bold,
                    fontSize = 14.sp
                )
            }

            when (modelState) {
                is ModelPackState.Checking -> {
                    Text(
                        text = stringResource(R.string.ui_model_pack_checking),
                        color = colors.textSecondary,
                        fontSize = 12.5.sp
                    )
                    LinearProgressIndicator(
                        color = colors.accent,
                        trackColor = colors.surfaceElevated,
                        modifier = Modifier
                            .fillMaxWidth()
                            .height(6.dp)
                            .clip(RoundedCornerShape(6.dp))
                    )
                }

                is ModelPackState.Downloading -> {
                    val dlMb = modelState.downloadedBytes / (1024f * 1024f)
                    val totMb = modelState.totalBytes / (1024f * 1024f)
                    Text(
                        text = stringResource(
                            R.string.ui_model_pack_downloading,
                            modelState.currentModelName,
                            modelState.currentModelIndex,
                            modelState.totalModels,
                            String.format(Locale.US, "%.0f", dlMb),
                            String.format(Locale.US, "%.0f", totMb)
                        ),
                        color = colors.textSecondary,
                        fontSize = 12.5.sp
                    )
                    LinearProgressIndicator(
                        progress = { modelState.fraction },
                        color = colors.accent,
                        trackColor = colors.surfaceElevated,
                        modifier = Modifier
                            .fillMaxWidth()
                            .height(8.dp)
                            .clip(RoundedCornerShape(6.dp))
                    )
                    Row(
                        modifier = Modifier.fillMaxWidth(),
                        horizontalArrangement = Arrangement.SpaceBetween,
                        verticalAlignment = Alignment.CenterVertically
                    ) {
                        Text(
                            text = stringResource(R.string.ui_model_pack_offline_note),
                            color = colors.textSecondary,
                            fontSize = 11.5.sp,
                            modifier = Modifier.weight(1f)
                        )
                        OutlinedButton(
                            onClick = onCancel,
                            contentPadding = PaddingValues(horizontal = 12.dp, vertical = 4.dp),
                            shape = RoundedCornerShape(10.dp)
                        ) {
                            Text(stringResource(R.string.ui_cancel_button), fontSize = 12.sp, color = colors.textSecondary)
                        }
                    }
                }

                is ModelPackState.Error -> {
                    Text(
                        text = stringResource(R.string.ui_model_pack_error, modelState.message),
                        color = colors.verdictRed,
                        fontSize = 12.5.sp
                    )
                    Button(
                        onClick = onRetry,
                        colors = ButtonDefaults.buttonColors(containerColor = colors.accent, contentColor = colors.onAccent),
                        shape = RoundedCornerShape(12.dp)
                    ) {
                        Icon(Icons.Default.Refresh, contentDescription = null, modifier = Modifier.size(16.dp))
                        Spacer(Modifier.width(6.dp))
                        Text(stringResource(R.string.ui_model_pack_retry), fontWeight = FontWeight.Bold, fontSize = 13.sp)
                    }
                }

                is ModelPackState.Ready -> Unit
            }
        }
    }
}

@Composable
private fun EmptyPickerHero(onPickVideo: () -> Unit) {
    val colors = LiftLensTheme.colors
    Card(
        colors = CardDefaults.cardColors(containerColor = colors.surface),
        shape = RoundedCornerShape(22.dp),
        border = BorderStroke(1.dp, colors.border),
        modifier = Modifier.fillMaxWidth()
    ) {
        Column(
            modifier = Modifier
                .fillMaxWidth()
                .padding(24.dp),
            horizontalAlignment = Alignment.CenterHorizontally,
            verticalArrangement = Arrangement.spacedBy(14.dp)
        ) {
            Box(
                modifier = Modifier
                    .size(72.dp)
                    .clip(CircleShape)
                    .background(
                        Brush.linearGradient(
                            listOf(colors.accent.copy(alpha = 0.22f), colors.accentOrange.copy(alpha = 0.22f))
                        )
                    ),
                contentAlignment = Alignment.Center
            ) {
                Icon(
                    imageVector = Icons.Default.FitnessCenter,
                    contentDescription = null,
                    tint = colors.accent,
                    modifier = Modifier.size(36.dp)
                )
            }

            Text(
                text = stringResource(R.string.ui_hero_title),
                fontSize = 20.sp,
                fontWeight = FontWeight.Bold,
                color = colors.textPrimary,
                textAlign = TextAlign.Center
            )

            Text(
                text = stringResource(R.string.ui_hero_description),
                fontSize = 14.sp,
                color = colors.textSecondary,
                textAlign = TextAlign.Center,
                lineHeight = 20.sp
            )

            Button(
                onClick = onPickVideo,
                colors = ButtonDefaults.buttonColors(containerColor = colors.accent, contentColor = colors.onAccent),
                shape = RoundedCornerShape(14.dp),
                contentPadding = PaddingValues(horizontal = 24.dp, vertical = 14.dp),
                modifier = Modifier.fillMaxWidth()
            ) {
                Icon(Icons.Default.VideoLibrary, contentDescription = null)
                Spacer(Modifier.width(8.dp))
                Text(stringResource(R.string.ui_pick_video_button), fontWeight = FontWeight.Bold, fontSize = 15.sp)
            }
        }
    }

    Card(
        colors = CardDefaults.cardColors(containerColor = colors.telegramBlue.copy(alpha = 0.11f)),
        border = BorderStroke(1.dp, colors.telegramBlue.copy(alpha = 0.35f)),
        shape = RoundedCornerShape(16.dp),
        modifier = Modifier.fillMaxWidth()
    ) {
        Column(modifier = Modifier.padding(16.dp), verticalArrangement = Arrangement.spacedBy(6.dp)) {
            Text(
                text = stringResource(R.string.ui_telegram_tip_title),
                fontWeight = FontWeight.SemiBold,
                color = colors.telegramBlue,
                fontSize = 14.sp
            )
            Text(
                text = stringResource(R.string.ui_telegram_tip_body),
                color = colors.textPrimary,
                fontSize = 13.sp,
                lineHeight = 19.sp
            )
        }
    }
}

@OptIn(ExperimentalLayoutApi::class)
@Composable
private fun ModelAndHardwareCard(
    selectedTier: PoseModelTier,
    cachedTiers: Set<PoseModelTier>,
    selectedAccel: AcceleratorPreference,
    selectedTheme: AppThemeMode? = null,
    onSelectTier: (PoseModelTier) -> Unit,
    onSelectAccel: (AcceleratorPreference) -> Unit,
    onSelectTheme: ((AppThemeMode) -> Unit)? = null
) {
    val colors = LiftLensTheme.colors
    val chipColors = FilterChipDefaults.filterChipColors(
        selectedContainerColor = colors.accent.copy(alpha = 0.18f),
        selectedLabelColor = colors.accent,
        selectedLeadingIconColor = colors.accent
    )
    Card(
        colors = CardDefaults.cardColors(containerColor = colors.surface),
        shape = RoundedCornerShape(18.dp),
        border = BorderStroke(1.dp, colors.border),
        modifier = Modifier.fillMaxWidth()
    ) {
        Column(
            modifier = Modifier.padding(16.dp),
            verticalArrangement = Arrangement.spacedBy(10.dp)
        ) {
            Text(
                text = stringResource(R.string.ui_pose_model_section_title),
                fontWeight = FontWeight.SemiBold,
                color = colors.textPrimary,
                fontSize = 14.sp
            )
            FlowRow(
                horizontalArrangement = Arrangement.spacedBy(8.dp),
                verticalArrangement = Arrangement.spacedBy(6.dp)
            ) {
                PoseModelTier.entries.forEach { tier ->
                    val selected = tier == selectedTier
                    val isCached = tier in cachedTiers
                    val labelRes = if (tier == PoseModelTier.FAST_3D) {
                        R.string.ui_model_tier_fast
                    } else {
                        R.string.ui_model_tier_precision
                    }
                    FilterChip(
                        selected = selected,
                        onClick = { onSelectTier(tier) },
                        leadingIcon = {
                            Icon(
                                imageVector = if (isCached) Icons.Default.Check else Icons.Default.Download,
                                contentDescription = null,
                                modifier = Modifier.size(16.dp)
                            )
                        },
                        colors = chipColors,
                        label = {
                            Text(
                                text = stringResource(labelRes),
                                fontWeight = if (selected) FontWeight.Bold else FontWeight.Normal,
                                fontSize = 12.5.sp
                            )
                        }
                    )
                }
            }
            Text(
                text = stringResource(R.string.ui_accelerator_section_title),
                color = colors.textSecondary,
                fontSize = 12.sp
            )
            FlowRow(
                horizontalArrangement = Arrangement.spacedBy(8.dp),
                verticalArrangement = Arrangement.spacedBy(6.dp)
            ) {
                AcceleratorPreference.entries.forEach { accel ->
                    val selected = accel == selectedAccel
                    val labelRes = when (accel) {
                        AcceleratorPreference.AUTO -> R.string.ui_accel_auto
                        AcceleratorPreference.NPU -> R.string.ui_accel_npu
                        AcceleratorPreference.GPU -> R.string.ui_accel_gpu
                        AcceleratorPreference.CPU -> R.string.ui_accel_cpu
                    }
                    FilterChip(
                        selected = selected,
                        onClick = { onSelectAccel(accel) },
                        colors = chipColors,
                        label = {
                            Text(
                                text = stringResource(labelRes),
                                fontWeight = if (selected) FontWeight.Bold else FontWeight.Normal,
                                fontSize = 12.sp
                            )
                        }
                    )
                }
            }

            if (selectedTheme != null && onSelectTheme != null) {
                Text(
                    text = stringResource(R.string.ui_theme_section_title),
                    color = colors.textSecondary,
                    fontSize = 12.sp
                )
                FlowRow(
                    horizontalArrangement = Arrangement.spacedBy(8.dp),
                    verticalArrangement = Arrangement.spacedBy(6.dp)
                ) {
                    AppThemeMode.entries.forEach { mode ->
                        val selected = mode == selectedTheme
                        val labelRes = when (mode) {
                            AppThemeMode.SYSTEM -> R.string.ui_theme_system
                            AppThemeMode.LIGHT -> R.string.ui_theme_light
                            AppThemeMode.DARK -> R.string.ui_theme_dark
                        }
                        val icon = when (mode) {
                            AppThemeMode.SYSTEM -> Icons.Default.BrightnessAuto
                            AppThemeMode.LIGHT -> Icons.Default.LightMode
                            AppThemeMode.DARK -> Icons.Default.DarkMode
                        }
                        FilterChip(
                            selected = selected,
                            onClick = { onSelectTheme(mode) },
                            leadingIcon = {
                                Icon(
                                    imageVector = icon,
                                    contentDescription = null,
                                    modifier = Modifier.size(15.dp)
                                )
                            },
                            colors = chipColors,
                            label = {
                                Text(
                                    text = stringResource(labelRes),
                                    fontWeight = if (selected) FontWeight.Bold else FontWeight.Normal,
                                    fontSize = 12.sp
                                )
                            }
                        )
                    }
                }
            }
        }
    }
}

@OptIn(ExperimentalLayoutApi::class)
@Composable
private fun SetupAndLaunchSection(
    state: MainUiState,
    draft: DraftVideoSelection,
    onSelectLift: (LiftType) -> Unit,
    onSelectPoseModel: (PoseModelTier) -> Unit,
    onSelectAccelerator: (AcceleratorPreference) -> Unit,
    onHeightChange: (Float) -> Unit,
    onStrictChange: (Boolean) -> Unit,
    onToggleSkeleton: (Boolean) -> Unit,
    onToggleBarPath: (Boolean) -> Unit,
    onToggleAngles: (Boolean) -> Unit,
    onStartAnalysis: () -> Unit,
    onChangeVideo: () -> Unit
) {
    val colors = LiftLensTheme.colors
    if (draft.fromExternalShare) {
        Surface(
            color = colors.telegramBlue.copy(alpha = 0.14f),
            shape = RoundedCornerShape(12.dp),
            modifier = Modifier.fillMaxWidth()
        ) {
            Text(
                text = stringResource(R.string.ui_received_from_share_banner),
                color = colors.telegramBlue,
                fontSize = 13.sp,
                modifier = Modifier.padding(horizontal = 14.dp, vertical = 10.dp)
            )
        }
    }

    VideoPlayerCard(
        videoUri = Uri.fromFile(draft.inputFile),
        aspectRatio = 0.75f,
        seekRequestMs = null,
        onSeekHandled = {}
    )

    Card(
        colors = CardDefaults.cardColors(containerColor = colors.surface),
        shape = RoundedCornerShape(18.dp),
        border = BorderStroke(1.dp, colors.border),
        modifier = Modifier.fillMaxWidth()
    ) {
        Column(
            modifier = Modifier.padding(16.dp),
            verticalArrangement = Arrangement.spacedBy(12.dp)
        ) {
            Text(
                stringResource(R.string.ui_exercise_section_title),
                fontWeight = FontWeight.SemiBold,
                color = colors.textPrimary,
                fontSize = 15.sp
            )

            FlowRow(
                horizontalArrangement = Arrangement.spacedBy(8.dp),
                verticalArrangement = Arrangement.spacedBy(6.dp)
            ) {
                LiftType.entries.forEach { lift ->
                    val selected = state.config.selectedLift == lift
                    FilterChip(
                        selected = selected,
                        onClick = { onSelectLift(lift) },
                        label = {
                            Text(
                                stringResource(liftShortRes(lift)),
                                fontWeight = if (selected) FontWeight.Bold else FontWeight.Normal
                            )
                        },
                        colors = FilterChipDefaults.filterChipColors(
                            selectedContainerColor = colors.accent.copy(alpha = 0.18f),
                            selectedLabelColor = colors.accent
                        )
                    )
                }
            }

            ConfigToggles(
                config = state.config,
                onHeightChange = onHeightChange,
                onStrictChange = onStrictChange,
                onToggleSkeleton = onToggleSkeleton,
                onToggleBarPath = onToggleBarPath,
                onToggleAngles = onToggleAngles
            )
        }
    }

    ModelAndHardwareCard(
        selectedTier = state.config.poseModel,
        cachedTiers = state.cachedTiers,
        selectedAccel = state.config.accelerator,
        onSelectTier = onSelectPoseModel,
        onSelectAccel = onSelectAccelerator
    )

    val modelsReady = state.modelState is ModelPackState.Ready
    val analyzeLabelRes = when {
        !modelsReady -> R.string.ui_waiting_for_models_button
        state.activeTasksCount > 0 -> R.string.ui_queue_analysis_button
        else -> R.string.ui_analyze_button
    }
    Button(
        onClick = onStartAnalysis,
        enabled = modelsReady,
        colors = ButtonDefaults.buttonColors(containerColor = colors.accent, contentColor = colors.onAccent),
        shape = RoundedCornerShape(16.dp),
        contentPadding = PaddingValues(vertical = 16.dp),
        modifier = Modifier.fillMaxWidth()
    ) {
        Icon(Icons.Default.PlayArrow, contentDescription = null)
        Spacer(Modifier.width(8.dp))
        Text(
            stringResource(analyzeLabelRes),
            fontWeight = FontWeight.Bold,
            fontSize = 16.sp
        )
    }

    OutlinedButton(
        onClick = onChangeVideo,
        shape = RoundedCornerShape(14.dp),
        modifier = Modifier.fillMaxWidth()
    ) {
        Text(stringResource(R.string.ui_choose_different_video), color = colors.textSecondary)
    }
}

@OptIn(ExperimentalLayoutApi::class)
@Composable
private fun ConfigToggles(
    config: AnalysisConfig,
    onHeightChange: (Float) -> Unit,
    onStrictChange: (Boolean) -> Unit,
    onToggleSkeleton: (Boolean) -> Unit,
    onToggleBarPath: (Boolean) -> Unit,
    onToggleAngles: (Boolean) -> Unit
) {
    val colors = LiftLensTheme.colors
    Column(verticalArrangement = Arrangement.spacedBy(8.dp)) {
        Row(
            modifier = Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.SpaceBetween,
            verticalAlignment = Alignment.CenterVertically
        ) {
            Column(modifier = Modifier.weight(1f)) {
                Text(stringResource(R.string.ui_strict_ipf_title), color = colors.textPrimary, fontSize = 14.sp, fontWeight = FontWeight.Medium)
                Text(stringResource(R.string.ui_strict_ipf_subtitle), color = colors.textSecondary, fontSize = 12.sp)
            }
            Switch(checked = config.strictIpfJudgeMode, onCheckedChange = onStrictChange)
        }

        Column {
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.SpaceBetween
            ) {
                Text(stringResource(R.string.ui_lifter_height_label), color = colors.textSecondary, fontSize = 12.sp)
                Text(
                    "${config.lifterHeightCm.toInt()} ${stringResource(R.string.unit_cm)}",
                    color = colors.accent,
                    fontWeight = FontWeight.Bold,
                    fontSize = 13.sp
                )
            }
            Slider(
                value = config.lifterHeightCm,
                onValueChange = onHeightChange,
                valueRange = 150f..205f,
                colors = SliderDefaults.colors(thumbColor = colors.accent, activeTrackColor = colors.accent)
            )
        }

        Text(stringResource(R.string.ui_overlay_options_label), color = colors.textSecondary, fontSize = 12.sp)
        val overlayChipColors = FilterChipDefaults.filterChipColors(
            selectedContainerColor = colors.accent.copy(alpha = 0.2f),
            selectedLabelColor = colors.accent,
            selectedLeadingIconColor = colors.accent
        )
        FlowRow(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
            FilterChip(
                selected = config.drawBarPath,
                onClick = { onToggleBarPath(!config.drawBarPath) },
                leadingIcon = if (config.drawBarPath) {
                    { Icon(Icons.Default.Check, contentDescription = null, modifier = Modifier.size(16.dp)) }
                } else null,
                colors = overlayChipColors,
                label = { Text(stringResource(R.string.ui_chip_bar_path)) }
            )
            FilterChip(
                selected = config.drawSkeleton,
                onClick = { onToggleSkeleton(!config.drawSkeleton) },
                leadingIcon = if (config.drawSkeleton) {
                    { Icon(Icons.Default.Check, contentDescription = null, modifier = Modifier.size(16.dp)) }
                } else null,
                colors = overlayChipColors,
                label = { Text(stringResource(R.string.ui_chip_skeleton)) }
            )
            FilterChip(
                selected = config.drawAngles,
                onClick = { onToggleAngles(!config.drawAngles) },
                leadingIcon = if (config.drawAngles) {
                    { Icon(Icons.Default.Check, contentDescription = null, modifier = Modifier.size(16.dp)) }
                } else null,
                colors = overlayChipColors,
                label = { Text(stringResource(R.string.ui_chip_angles)) }
            )
        }
    }
}

@Composable
private fun AnalysisProgressCard(
    sourceLabel: String,
    stage: String,
    fraction: Float,
    onBackToTasks: () -> Unit,
    onCancel: () -> Unit
) {
    val colors = LiftLensTheme.colors
    Card(
        colors = CardDefaults.cardColors(containerColor = colors.surface),
        shape = RoundedCornerShape(20.dp),
        border = BorderStroke(1.dp, colors.accent.copy(alpha = 0.45f)),
        modifier = Modifier.fillMaxWidth()
    ) {
        Column(
            modifier = Modifier.padding(24.dp),
            verticalArrangement = Arrangement.spacedBy(14.dp),
            horizontalAlignment = Alignment.CenterHorizontally
        ) {
            if (sourceLabel.isNotBlank()) {
                Text(
                    text = sourceLabel,
                    color = colors.textSecondary,
                    fontSize = 12.5.sp,
                    maxLines = 1,
                    overflow = TextOverflow.Ellipsis
                )
            }
            Text(
                text = "${(fraction * 100).toInt().coerceIn(0, 100)}%",
                fontSize = 36.sp,
                fontWeight = FontWeight.ExtraBold,
                color = colors.accent
            )
            Text(
                text = stage.ifBlank { stringResource(R.string.ui_processing_on_device) },
                color = colors.textPrimary,
                fontSize = 15.sp,
                textAlign = TextAlign.Center
            )
            LinearProgressIndicator(
                progress = { fraction.coerceIn(0f, 1f) },
                color = colors.accent,
                trackColor = colors.surfaceElevated,
                modifier = Modifier
                    .fillMaxWidth()
                    .height(10.dp)
                    .clip(RoundedCornerShape(8.dp))
            )
            Text(
                text = stringResource(R.string.ui_processing_hint),
                color = colors.textSecondary,
                fontSize = 12.sp,
                textAlign = TextAlign.Center
            )
            Row(horizontalArrangement = Arrangement.spacedBy(10.dp)) {
                OutlinedButton(onClick = onBackToTasks, shape = RoundedCornerShape(12.dp)) {
                    Text(stringResource(R.string.ui_back_to_tasks), color = colors.accent)
                }
                OutlinedButton(onClick = onCancel, shape = RoundedCornerShape(12.dp)) {
                    Text(stringResource(R.string.ui_cancel_button), color = colors.textSecondary)
                }
            }
        }
    }
}

@Composable
private fun ResultDashboard(
    inputVideoUri: Uri?,
    showOriginalVideo: Boolean,
    seekRequestMs: Long?,
    result: SetAnalysisResult,
    outputFile: File,
    onToggleOriginal: (Boolean) -> Unit,
    onSeekRep: (Float) -> Unit,
    onSeekHandled: () -> Unit,
    onShareTelegram: () -> Unit,
    onShareOther: () -> Unit,
    onCopyText: () -> Unit,
    onSaveGallery: () -> Unit,
    onReanalyze: () -> Unit,
    onPickAnother: () -> Unit
) {
    val colors = LiftLensTheme.colors
    val activeUri = if (showOriginalVideo && inputVideoUri != null) {
        inputVideoUri
    } else {
        Uri.fromFile(outputFile)
    }

    val videoAspect = result.videoWidth.toFloat() / result.videoHeight.coerceAtLeast(1).toFloat()
    val repsCountText = if (result.reps.size == 1) {
        stringResource(R.string.ui_reps_short_one)
    } else {
        stringResource(R.string.ui_reps_short_many, result.reps.size)
    }

    Row(
        modifier = Modifier.fillMaxWidth(),
        horizontalArrangement = Arrangement.SpaceBetween,
        verticalAlignment = Alignment.CenterVertically
    ) {
        Text(
            text = "${stringResource(liftTitleRes(result.detectedLift))} • $repsCountText",
            fontWeight = FontWeight.Bold,
            color = colors.textPrimary,
            fontSize = 15.sp,
            modifier = Modifier.weight(1f)
        )
        Row(horizontalArrangement = Arrangement.spacedBy(6.dp)) {
            FilterChip(
                selected = !showOriginalVideo,
                onClick = { onToggleOriginal(false) },
                label = { Text(stringResource(R.string.ui_tab_analyzed), fontSize = 12.sp) }
            )
            if (inputVideoUri != null) {
                FilterChip(
                    selected = showOriginalVideo,
                    onClick = { onToggleOriginal(true) },
                    label = { Text(stringResource(R.string.ui_tab_original), fontSize = 12.sp) }
                )
            }
        }
    }

    VideoPlayerCard(
        videoUri = activeUri,
        aspectRatio = videoAspect,
        seekRequestMs = seekRequestMs,
        onSeekHandled = onSeekHandled
    )

    Button(
        onClick = onShareTelegram,
        colors = ButtonDefaults.buttonColors(containerColor = colors.telegramBlue, contentColor = Color.White),
        shape = RoundedCornerShape(16.dp),
        contentPadding = PaddingValues(vertical = 15.dp),
        modifier = Modifier.fillMaxWidth()
    ) {
        Icon(Icons.AutoMirrored.Filled.Send, contentDescription = null)
        Spacer(Modifier.width(8.dp))
        Text(stringResource(R.string.ui_send_to_telegram), fontWeight = FontWeight.Bold, fontSize = 15.sp)
    }

    Row(
        modifier = Modifier.fillMaxWidth(),
        horizontalArrangement = Arrangement.spacedBy(8.dp)
    ) {
        OutlinedButton(
            onClick = onCopyText,
            shape = RoundedCornerShape(12.dp),
            contentPadding = PaddingValues(horizontal = 10.dp, vertical = 10.dp),
            modifier = Modifier.weight(1f)
        ) {
            Icon(Icons.Default.ContentCopy, contentDescription = null, modifier = Modifier.size(16.dp))
            Spacer(Modifier.width(5.dp))
            Text(stringResource(R.string.ui_btn_text), fontSize = 12.sp)
        }
        OutlinedButton(
            onClick = onSaveGallery,
            shape = RoundedCornerShape(12.dp),
            contentPadding = PaddingValues(horizontal = 10.dp, vertical = 10.dp),
            modifier = Modifier.weight(1f)
        ) {
            Icon(Icons.Default.Download, contentDescription = null, modifier = Modifier.size(16.dp))
            Spacer(Modifier.width(5.dp))
            Text(stringResource(R.string.ui_btn_gallery), fontSize = 12.sp)
        }
        OutlinedButton(
            onClick = onShareOther,
            shape = RoundedCornerShape(12.dp),
            contentPadding = PaddingValues(horizontal = 10.dp, vertical = 10.dp),
            modifier = Modifier.weight(1f)
        ) {
            Icon(Icons.Default.Share, contentDescription = null, modifier = Modifier.size(16.dp))
            Spacer(Modifier.width(5.dp))
            Text(stringResource(R.string.ui_btn_more), fontSize = 12.sp)
        }
    }

    val vColor = verdictColor(result.overallVerdict, colors)
    Card(
        colors = CardDefaults.cardColors(containerColor = vColor.copy(alpha = 0.13f)),
        border = BorderStroke(1.dp, vColor.copy(alpha = 0.5f)),
        shape = RoundedCornerShape(16.dp),
        modifier = Modifier.fillMaxWidth()
    ) {
        Row(
            modifier = Modifier.padding(16.dp),
            verticalAlignment = Alignment.CenterVertically
        ) {
            Icon(
                imageVector = if (result.overallVerdict == Verdict.GOOD_LIFT) Icons.Default.CheckCircle else Icons.Default.Warning,
                contentDescription = null,
                tint = vColor,
                modifier = Modifier.size(30.dp)
            )
            Spacer(Modifier.width(12.dp))
            Column {
                Text(
                    text = stringResource(R.string.ui_overall_verdict_line, stringResource(verdictTitleRes(result.overallVerdict))),
                    color = colors.textPrimary,
                    fontWeight = FontWeight.Bold,
                    fontSize = 16.sp
                )
                val goodReps = result.reps.count { it.verdict == Verdict.GOOD_LIFT }
                Text(
                    text = stringResource(R.string.ui_reps_summary_hint, result.reps.size, goodReps),
                    color = colors.textSecondary,
                    fontSize = 12.sp
                )
            }
        }
    }

    result.reps.forEach { rep ->
        RepBreakdownCard(
            liftType = result.detectedLift,
            rep = rep,
            onClick = { onSeekRep(rep.startTimeSec) }
        )
    }

    Card(
        colors = CardDefaults.cardColors(containerColor = colors.surface),
        border = BorderStroke(1.dp, colors.border),
        shape = RoundedCornerShape(16.dp),
        modifier = Modifier.fillMaxWidth()
    ) {
        Column(modifier = Modifier.padding(16.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.SpaceBetween,
                verticalAlignment = Alignment.CenterVertically
            ) {
                Text(stringResource(R.string.ui_report_preview_title), fontWeight = FontWeight.Bold, color = colors.textPrimary, fontSize = 14.sp)
                Text(
                    text = stringResource(R.string.ui_copy_label),
                    color = colors.accent,
                    fontSize = 13.sp,
                    fontWeight = FontWeight.SemiBold,
                    modifier = Modifier.clickable { onCopyText() }
                )
            }
            Text(
                text = result.reportText,
                color = colors.textSecondary,
                fontSize = 13.sp,
                lineHeight = 19.sp
            )
        }
    }

    Row(
        modifier = Modifier.fillMaxWidth(),
        horizontalArrangement = Arrangement.spacedBy(10.dp)
    ) {
        if (inputVideoUri != null) {
            OutlinedButton(
                onClick = onReanalyze,
                shape = RoundedCornerShape(12.dp),
                modifier = Modifier.weight(1f)
            ) {
                Icon(Icons.Default.Refresh, contentDescription = null, modifier = Modifier.size(16.dp))
                Spacer(Modifier.width(6.dp))
                Text(stringResource(R.string.ui_reanalyze_button))
            }
        }
        OutlinedButton(
            onClick = onPickAnother,
            shape = RoundedCornerShape(12.dp),
            modifier = Modifier.weight(1f)
        ) {
            Icon(Icons.Default.VideoLibrary, contentDescription = null, modifier = Modifier.size(16.dp))
            Spacer(Modifier.width(6.dp))
            Text(stringResource(R.string.ui_new_video_button))
        }
    }
}

@Composable
private fun RepBreakdownCard(
    liftType: LiftType,
    rep: RepMetrics,
    onClick: () -> Unit
) {
    val colors = LiftLensTheme.colors
    val vColor = verdictColor(rep.verdict, colors)
    val secU = stringResource(R.string.unit_sec)
    val cmU = stringResource(R.string.unit_cm)
    val mpsU = stringResource(R.string.unit_mps)

    Card(
        colors = CardDefaults.cardColors(containerColor = colors.surface),
        border = BorderStroke(1.dp, vColor.copy(alpha = 0.45f)),
        shape = RoundedCornerShape(16.dp),
        modifier = Modifier
            .fillMaxWidth()
            .clickable { onClick() }
    ) {
        Column(modifier = Modifier.padding(14.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.SpaceBetween,
                verticalAlignment = Alignment.CenterVertically
            ) {
                Text(
                    text = stringResource(
                        R.string.ui_rep_card_header,
                        rep.repNumber,
                        fmt1(rep.startTimeSec),
                        fmt1(rep.endTimeSec),
                        secU
                    ),
                    fontWeight = FontWeight.Bold,
                    color = colors.textPrimary,
                    fontSize = 15.sp
                )
                Surface(
                    color = vColor.copy(alpha = 0.16f),
                    shape = RoundedCornerShape(8.dp)
                ) {
                    Text(
                        text = stringResource(verdictTitleRes(rep.verdict)),
                        color = vColor,
                        fontWeight = FontWeight.Bold,
                        fontSize = 12.sp,
                        modifier = Modifier.padding(horizontal = 10.dp, vertical = 4.dp)
                    )
                }
            }

            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.spacedBy(8.dp)
            ) {
                when (liftType) {
                    LiftType.SQUAT, LiftType.AUTO -> {
                        val depthDisplay = rep.squatDepthDeg?.let { d ->
                            val degStr = PowerliftingAnalyzer.formatSignedDeg(d)
                            rep.squatIpfSurfaceDepthCm?.let { cm ->
                                "$degStr (${com.liftlens.app.domain.biomechanics.common.BiomechanicsCommon.formatSignedCm(cm)} $cmU)"
                            } ?: degStr
                        } ?: "—"
                        MetricTile(
                            label = stringResource(R.string.ui_tile_parallel),
                            value = depthDisplay,
                            accent = vColor,
                            modifier = Modifier.weight(1.15f)
                        )
                        MetricTile(
                            label = stringResource(R.string.ui_tile_torso),
                            value = rep.maxTorsoLeanDeg?.let { "${it.toInt()}°" } ?: "—",
                            accent = colors.accent,
                            modifier = Modifier.weight(0.95f)
                        )
                    }
                    LiftType.BENCH -> {
                        MetricTile(
                            label = stringResource(R.string.ui_tile_pause),
                            value = rep.benchPauseSec?.let { "${fmt2(it)}$secU" } ?: "—",
                            accent = vColor,
                            modifier = Modifier.weight(1f)
                        )
                        MetricTile(
                            label = stringResource(R.string.ui_tile_lockout),
                            value = rep.lockoutElbowAngleDeg?.let { "${it.toInt()}°" } ?: "—",
                            accent = colors.accent,
                            modifier = Modifier.weight(1f)
                        )
                    }
                    LiftType.DEADLIFT -> {
                        MetricTile(
                            label = stringResource(R.string.ui_tile_back_start),
                            value = rep.startBackAngleDeg?.let { "${it.toInt()}°" } ?: "—",
                            accent = colors.accentOrange,
                            modifier = Modifier.weight(1f)
                        )
                        MetricTile(
                            label = stringResource(R.string.ui_tile_hip_lockout),
                            value = rep.lockoutHipAngleDeg?.let { "${it.toInt()}°" } ?: "—",
                            accent = vColor,
                            modifier = Modifier.weight(1f)
                        )
                    }
                }
                MetricTile(
                    label = stringResource(R.string.ui_tile_drift),
                    value = "${fmt1(rep.totalHorizontalDriftCm)} $cmU",
                    accent = colors.accent,
                    modifier = Modifier.weight(1f)
                )
                MetricTile(
                    label = stringResource(R.string.ui_tile_speed),
                    value = rep.meanConcentricVelocityMps?.let { "${fmt2(it)} $mpsU" } ?: "—",
                    accent = colors.accentOrange,
                    modifier = Modifier.weight(1f)
                )
            }

            if (rep.issues.isNotEmpty()) {
                rep.issues.forEach { issue ->
                    Text("• ⚠️ $issue", color = colors.verdictYellow, fontSize = 12.5.sp, lineHeight = 17.sp)
                }
            } else if (rep.highlights.isNotEmpty()) {
                Text("• ✅ ${rep.highlights.first()}", color = colors.verdictGreen, fontSize = 12.5.sp)
            }
        }
    }
}

@Composable
private fun MetricTile(
    label: String,
    value: String,
    accent: Color,
    modifier: Modifier = Modifier
) {
    val colors = LiftLensTheme.colors
    Column(
        modifier = modifier
            .clip(RoundedCornerShape(10.dp))
            .background(colors.surfaceElevated)
            .padding(horizontal = 8.dp, vertical = 8.dp),
        horizontalAlignment = Alignment.CenterHorizontally
    ) {
        Text(label, color = colors.textSecondary, fontSize = 10.sp, maxLines = 1)
        Spacer(Modifier.height(2.dp))
        Text(value, color = accent, fontWeight = FontWeight.Bold, fontSize = 13.sp, maxLines = 1)
    }
}

private fun formatTaskTime(epochMs: Long): String {
    if (epochMs <= 0L) return ""
    val nowCal = Calendar.getInstance()
    val taskCal = Calendar.getInstance().apply { timeInMillis = epochMs }
    val sameDay = nowCal.get(Calendar.YEAR) == taskCal.get(Calendar.YEAR) &&
        nowCal.get(Calendar.DAY_OF_YEAR) == taskCal.get(Calendar.DAY_OF_YEAR)
    val pattern = if (sameDay) "HH:mm" else "MMM d, HH:mm"
    return SimpleDateFormat(pattern, Locale.getDefault()).format(Date(epochMs))
}

@StringRes
private fun liftTitleRes(lift: LiftType): Int = when (lift) {
    LiftType.AUTO -> R.string.lift_title_auto
    LiftType.SQUAT -> R.string.lift_title_squat
    LiftType.BENCH -> R.string.lift_title_bench
    LiftType.DEADLIFT -> R.string.lift_title_deadlift
}

@StringRes
private fun liftShortRes(lift: LiftType): Int = when (lift) {
    LiftType.AUTO -> R.string.lift_short_auto
    LiftType.SQUAT -> R.string.lift_short_squat
    LiftType.BENCH -> R.string.lift_short_bench
    LiftType.DEADLIFT -> R.string.lift_short_deadlift
}

@StringRes
private fun verdictTitleRes(verdict: Verdict): Int = when (verdict) {
    Verdict.GOOD_LIFT -> R.string.verdict_good_lift
    Verdict.BORDERLINE -> R.string.verdict_borderline
    Verdict.NO_LIFT -> R.string.verdict_no_lift
    Verdict.INSUFFICIENT_DATA -> R.string.verdict_insufficient_data
}

private fun verdictColor(verdict: Verdict, colors: LiftLensColors): Color = when (verdict) {
    Verdict.GOOD_LIFT -> colors.verdictGreen
    Verdict.BORDERLINE -> colors.verdictYellow
    Verdict.NO_LIFT -> colors.verdictRed
    Verdict.INSUFFICIENT_DATA -> colors.textSecondary
}

private fun fmt1(v: Float): String = String.format(Locale.US, "%.1f", v)
private fun fmt2(v: Float): String = String.format(Locale.US, "%.2f", v)
