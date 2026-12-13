package com.liftlens.app.ui

import android.net.Uri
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
import androidx.compose.material.icons.automirrored.filled.Send
import androidx.compose.material.icons.filled.Check
import androidx.compose.material.icons.filled.CheckCircle
import androidx.compose.material.icons.filled.ContentCopy
import androidx.compose.material.icons.filled.Download
import androidx.compose.material.icons.filled.FitnessCenter
import androidx.compose.material.icons.filled.PlayArrow
import androidx.compose.material.icons.filled.Refresh
import androidx.compose.material.icons.filled.Share
import androidx.compose.material.icons.filled.VideoLibrary
import androidx.compose.material.icons.filled.Warning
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
import androidx.compose.material3.TopAppBar
import androidx.compose.material3.TopAppBarDefaults
import androidx.compose.runtime.Composable
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Brush
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.liftlens.app.R
import com.liftlens.app.domain.biomechanics.PowerliftingAnalyzer
import com.liftlens.app.domain.model.AcceleratorPreference
import com.liftlens.app.domain.model.AnalysisConfig
import com.liftlens.app.domain.model.AppLanguage
import com.liftlens.app.domain.model.LiftType
import com.liftlens.app.domain.model.PoseModelTier
import com.liftlens.app.domain.model.RepMetrics
import com.liftlens.app.domain.model.SetAnalysisResult
import com.liftlens.app.domain.model.Verdict
import com.liftlens.app.share.TelegramShareHelper
import com.liftlens.app.vision.ModelPackState
import com.liftlens.app.ui.theme.AccentCyan
import com.liftlens.app.ui.theme.AccentOrange
import com.liftlens.app.ui.theme.BgDark
import com.liftlens.app.ui.theme.SurfaceDark
import com.liftlens.app.ui.theme.SurfaceElevated
import com.liftlens.app.ui.theme.TelegramBlue
import com.liftlens.app.ui.theme.TextPrimary
import com.liftlens.app.ui.theme.TextSecondary
import com.liftlens.app.ui.theme.VerdictGreen
import com.liftlens.app.ui.theme.VerdictRed
import com.liftlens.app.ui.theme.VerdictYellow
import java.io.File
import java.util.Locale

@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun LiftLensScreen(viewModel: MainViewModel) {
    val state by viewModel.uiState.collectAsState()
    val context = LocalContext.current

    val videoPicker = rememberLauncherForActivityResult(
        contract = ActivityResultContracts.PickVisualMedia()
    ) { uri ->
        if (uri != null) {
            viewModel.onVideoSelected(uri, fromExternalShare = false)
        }
    }

    fun launchPicker() {
        videoPicker.launch(PickVisualMediaRequest(ActivityResultContracts.PickVisualMedia.VideoOnly))
    }

    Scaffold(
        containerColor = BgDark,
        topBar = {
            TopAppBar(
                title = {
                    Row(verticalAlignment = Alignment.CenterVertically) {
                        Icon(
                            imageVector = Icons.Default.FitnessCenter,
                            contentDescription = null,
                            tint = AccentCyan,
                            modifier = Modifier.size(22.dp)
                        )
                        Spacer(Modifier.width(8.dp))
                        Column {
                            Text(
                                text = stringResource(R.string.app_name),
                                fontWeight = FontWeight.Bold,
                                fontSize = 18.sp,
                                color = TextPrimary
                            )
                            Text(
                                text = stringResource(R.string.ui_app_subtitle),
                                fontSize = 10.sp,
                                color = TextSecondary,
                                maxLines = 1
                            )
                        }
                    }
                },
                actions = {
                    LanguageSwitcher(
                        selected = state.config.language,
                        onSelect = { viewModel.selectLanguage(it) }
                    )
                    if (state.inputVideoUri != null && !state.isAnalyzing) {
                        IconButton(onClick = { launchPicker() }) {
                            Icon(
                                imageVector = Icons.Default.VideoLibrary,
                                contentDescription = stringResource(R.string.ui_pick_another_video_cd),
                                tint = TextPrimary
                            )
                        }
                    }
                },
                colors = TopAppBarDefaults.topAppBarColors(containerColor = BgDark)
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

            when {
                state.inputVideoUri == null -> {
                    EmptyPickerHero(onPickVideo = { launchPicker() })
                    ModelAndHardwareCard(
                        selectedTier = state.config.poseModel,
                        cachedTiers = state.cachedTiers,
                        selectedAccel = state.config.accelerator,
                        onSelectTier = { viewModel.selectPoseModel(it) },
                        onSelectAccel = { viewModel.selectAccelerator(it) }
                    )
                }

                state.isAnalyzing -> {
                    AnalysisProgressCard(
                        stage = state.progress.stageTitle,
                        fraction = state.progress.fraction,
                        onCancel = { viewModel.cancelAnalysis() }
                    )
                }

                state.result != null && state.outputVideoFile != null -> {
                    ResultDashboard(
                        state = state,
                        result = state.result!!,
                        outputFile = state.outputVideoFile!!,
                        onToggleOriginal = { viewModel.toggleShowOriginal(it) },
                        onSeekRep = { sec -> viewModel.seekToSecond(sec) },
                        onSeekHandled = { viewModel.clearSeekRequest() },
                        onShareTelegram = {
                            TelegramShareHelper.shareToTelegram(
                                context,
                                state.outputVideoFile!!,
                                state.result!!.reportText
                            )
                        },
                        onShareOther = {
                            TelegramShareHelper.shareGeneric(
                                context,
                                state.outputVideoFile!!,
                                state.result!!.reportText
                            )
                        },
                        onCopyText = {
                            TelegramShareHelper.copyReportToClipboard(context, state.result!!.reportText)
                        },
                        onSaveGallery = {
                            TelegramShareHelper.saveVideoToGallery(context, state.outputVideoFile!!)
                        },
                        onReanalyze = { viewModel.startAnalysis() },
                        onPickAnother = { launchPicker() }
                    )
                }

                else -> {
                    SetupAndLaunchSection(
                        state = state,
                        onSelectLift = { viewModel.selectLiftType(it) },
                        onSelectPoseModel = { viewModel.selectPoseModel(it) },
                        onSelectAccelerator = { viewModel.selectAccelerator(it) },
                        onHeightChange = { viewModel.setLifterHeight(it) },
                        onStrictChange = { viewModel.setStrictIpf(it) },
                        onToggleSkeleton = { viewModel.toggleSkeleton(it) },
                        onToggleBarPath = { viewModel.toggleBarPath(it) },
                        onToggleAngles = { viewModel.toggleAngles(it) },
                        onStartAnalysis = { viewModel.startAnalysis() },
                        onChangeVideo = { launchPicker() }
                    )
                }
            }

            state.errorMessage?.let { err ->
                Card(
                    colors = CardDefaults.cardColors(containerColor = VerdictRed.copy(alpha = 0.16f)),
                    border = BorderStroke(1.dp, VerdictRed.copy(alpha = 0.5f)),
                    shape = RoundedCornerShape(14.dp),
                    modifier = Modifier.fillMaxWidth()
                ) {
                    Row(
                        modifier = Modifier.padding(14.dp),
                        verticalAlignment = Alignment.CenterVertically
                    ) {
                        Icon(Icons.Default.Warning, contentDescription = null, tint = VerdictRed)
                        Spacer(Modifier.width(10.dp))
                        Text(err, color = TextPrimary, fontSize = 13.sp)
                    }
                }
            }

            Spacer(Modifier.height(24.dp))
        }
    }
}

@Composable
private fun LanguageSwitcher(
    selected: AppLanguage,
    onSelect: (AppLanguage) -> Unit
) {
    Surface(
        color = SurfaceElevated,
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
                        .background(if (isSelected) AccentCyan else Color.Transparent)
                        .clickable { onSelect(lang) }
                        .padding(horizontal = 7.dp, vertical = 4.dp),
                    contentAlignment = Alignment.Center
                ) {
                    Text(
                        text = lang.code,
                        fontSize = 11.sp,
                        fontWeight = if (isSelected) FontWeight.Bold else FontWeight.Medium,
                        color = if (isSelected) Color(0xFF06202A) else TextSecondary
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
    val isError = modelState is ModelPackState.Error
    val borderColor = if (isError) VerdictRed.copy(alpha = 0.55f) else AccentCyan.copy(alpha = 0.45f)
    Card(
        colors = CardDefaults.cardColors(containerColor = SurfaceDark),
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
                    tint = if (isError) VerdictRed else AccentCyan,
                    modifier = Modifier.size(20.dp)
                )
                Text(
                    text = stringResource(R.string.ui_model_pack_title),
                    color = TextPrimary,
                    fontWeight = FontWeight.Bold,
                    fontSize = 14.sp
                )
            }

            when (modelState) {
                is ModelPackState.Checking -> {
                    Text(
                        text = stringResource(R.string.ui_model_pack_checking),
                        color = TextSecondary,
                        fontSize = 12.5.sp
                    )
                    LinearProgressIndicator(
                        color = AccentCyan,
                        trackColor = SurfaceElevated,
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
                        color = TextSecondary,
                        fontSize = 12.5.sp
                    )
                    LinearProgressIndicator(
                        progress = { modelState.fraction },
                        color = AccentCyan,
                        trackColor = SurfaceElevated,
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
                            color = TextSecondary,
                            fontSize = 11.5.sp,
                            modifier = Modifier.weight(1f)
                        )
                        OutlinedButton(
                            onClick = onCancel,
                            contentPadding = PaddingValues(horizontal = 12.dp, vertical = 4.dp),
                            shape = RoundedCornerShape(10.dp)
                        ) {
                            Text(stringResource(R.string.ui_cancel_button), fontSize = 12.sp, color = TextSecondary)
                        }
                    }
                }

                is ModelPackState.Error -> {
                    Text(
                        text = stringResource(R.string.ui_model_pack_error, modelState.message),
                        color = VerdictRed,
                        fontSize = 12.5.sp
                    )
                    Button(
                        onClick = onRetry,
                        colors = ButtonDefaults.buttonColors(containerColor = AccentCyan, contentColor = Color(0xFF06202A)),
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
    Card(
        colors = CardDefaults.cardColors(containerColor = SurfaceDark),
        shape = RoundedCornerShape(22.dp),
        border = BorderStroke(1.dp, SurfaceElevated),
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
                        Brush.linearGradient(listOf(AccentCyan.copy(alpha = 0.25f), AccentOrange.copy(alpha = 0.25f)))
                    ),
                contentAlignment = Alignment.Center
            ) {
                Icon(
                    imageVector = Icons.Default.FitnessCenter,
                    contentDescription = null,
                    tint = AccentCyan,
                    modifier = Modifier.size(36.dp)
                )
            }

            Text(
                text = stringResource(R.string.ui_hero_title),
                fontSize = 20.sp,
                fontWeight = FontWeight.Bold,
                color = TextPrimary,
                textAlign = TextAlign.Center
            )

            Text(
                text = stringResource(R.string.ui_hero_description),
                fontSize = 14.sp,
                color = TextSecondary,
                textAlign = TextAlign.Center,
                lineHeight = 20.sp
            )

            Button(
                onClick = onPickVideo,
                colors = ButtonDefaults.buttonColors(containerColor = AccentCyan, contentColor = Color(0xFF06202A)),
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
        colors = CardDefaults.cardColors(containerColor = TelegramBlue.copy(alpha = 0.12f)),
        border = BorderStroke(1.dp, TelegramBlue.copy(alpha = 0.35f)),
        shape = RoundedCornerShape(16.dp),
        modifier = Modifier.fillMaxWidth()
    ) {
        Column(modifier = Modifier.padding(16.dp), verticalArrangement = Arrangement.spacedBy(6.dp)) {
            Text(
                text = stringResource(R.string.ui_telegram_tip_title),
                fontWeight = FontWeight.SemiBold,
                color = TelegramBlue,
                fontSize = 14.sp
            )
            Text(
                text = stringResource(R.string.ui_telegram_tip_body),
                color = TextPrimary,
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
    onSelectTier: (PoseModelTier) -> Unit,
    onSelectAccel: (AcceleratorPreference) -> Unit
) {
    val chipColors = FilterChipDefaults.filterChipColors(
        selectedContainerColor = AccentCyan.copy(alpha = 0.22f),
        selectedLabelColor = AccentCyan,
        selectedLeadingIconColor = AccentCyan
    )
    Card(
        colors = CardDefaults.cardColors(containerColor = SurfaceDark),
        shape = RoundedCornerShape(18.dp),
        border = BorderStroke(1.dp, SurfaceElevated),
        modifier = Modifier.fillMaxWidth()
    ) {
        Column(
            modifier = Modifier.padding(16.dp),
            verticalArrangement = Arrangement.spacedBy(10.dp)
        ) {
            Text(
                text = stringResource(R.string.ui_pose_model_section_title),
                fontWeight = FontWeight.SemiBold,
                color = TextPrimary,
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
                color = TextSecondary,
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
        }
    }
}

@OptIn(ExperimentalLayoutApi::class)
@Composable
private fun SetupAndLaunchSection(
    state: MainUiState,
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
    if (state.inputFromTelegram) {
        Surface(
            color = TelegramBlue.copy(alpha = 0.16f),
            shape = RoundedCornerShape(12.dp),
            modifier = Modifier.fillMaxWidth()
        ) {
            Text(
                text = stringResource(R.string.ui_received_from_share_banner),
                color = TelegramBlue,
                fontSize = 13.sp,
                modifier = Modifier.padding(horizontal = 14.dp, vertical = 10.dp)
            )
        }
    }

    state.inputVideoUri?.let { uri ->
        VideoPlayerCard(
            videoUri = uri,
            aspectRatio = 0.75f,
            seekRequestMs = null,
            onSeekHandled = {}
        )
    }

    Card(
        colors = CardDefaults.cardColors(containerColor = SurfaceDark),
        shape = RoundedCornerShape(18.dp),
        border = BorderStroke(1.dp, SurfaceElevated),
        modifier = Modifier.fillMaxWidth()
    ) {
        Column(
            modifier = Modifier.padding(16.dp),
            verticalArrangement = Arrangement.spacedBy(12.dp)
        ) {
            Text(
                stringResource(R.string.ui_exercise_section_title),
                fontWeight = FontWeight.SemiBold,
                color = TextPrimary,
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
                            selectedContainerColor = AccentCyan.copy(alpha = 0.22f),
                            selectedLabelColor = AccentCyan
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
    Button(
        onClick = onStartAnalysis,
        enabled = modelsReady,
        colors = ButtonDefaults.buttonColors(containerColor = AccentCyan, contentColor = Color(0xFF06202A)),
        shape = RoundedCornerShape(16.dp),
        contentPadding = PaddingValues(vertical = 16.dp),
        modifier = Modifier.fillMaxWidth()
    ) {
        Icon(Icons.Default.PlayArrow, contentDescription = null)
        Spacer(Modifier.width(8.dp))
        Text(
            stringResource(if (modelsReady) R.string.ui_analyze_button else R.string.ui_waiting_for_models_button),
            fontWeight = FontWeight.Bold,
            fontSize = 16.sp
        )
    }

    OutlinedButton(
        onClick = onChangeVideo,
        shape = RoundedCornerShape(14.dp),
        modifier = Modifier.fillMaxWidth()
    ) {
        Text(stringResource(R.string.ui_choose_different_video), color = TextSecondary)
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
    Column(verticalArrangement = Arrangement.spacedBy(8.dp)) {
        Row(
            modifier = Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.SpaceBetween,
            verticalAlignment = Alignment.CenterVertically
        ) {
            Column(modifier = Modifier.weight(1f)) {
                Text(stringResource(R.string.ui_strict_ipf_title), color = TextPrimary, fontSize = 14.sp, fontWeight = FontWeight.Medium)
                Text(stringResource(R.string.ui_strict_ipf_subtitle), color = TextSecondary, fontSize = 12.sp)
            }
            Switch(checked = config.strictIpfJudgeMode, onCheckedChange = onStrictChange)
        }

        Column {
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.SpaceBetween
            ) {
                Text(stringResource(R.string.ui_lifter_height_label), color = TextSecondary, fontSize = 12.sp)
                Text(
                    "${config.lifterHeightCm.toInt()} ${stringResource(R.string.unit_cm)}",
                    color = AccentCyan,
                    fontWeight = FontWeight.Bold,
                    fontSize = 13.sp
                )
            }
            Slider(
                value = config.lifterHeightCm,
                onValueChange = onHeightChange,
                valueRange = 150f..205f,
                colors = SliderDefaults.colors(thumbColor = AccentCyan, activeTrackColor = AccentCyan)
            )
        }

        Text(stringResource(R.string.ui_overlay_options_label), color = TextSecondary, fontSize = 12.sp)
        val overlayChipColors = FilterChipDefaults.filterChipColors(
            selectedContainerColor = AccentCyan.copy(alpha = 0.24f),
            selectedLabelColor = AccentCyan,
            selectedLeadingIconColor = AccentCyan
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
    stage: String,
    fraction: Float,
    onCancel: () -> Unit
) {
    Card(
        colors = CardDefaults.cardColors(containerColor = SurfaceDark),
        shape = RoundedCornerShape(20.dp),
        border = BorderStroke(1.dp, AccentCyan.copy(alpha = 0.4f)),
        modifier = Modifier.fillMaxWidth()
    ) {
        Column(
            modifier = Modifier.padding(24.dp),
            verticalArrangement = Arrangement.spacedBy(14.dp),
            horizontalAlignment = Alignment.CenterHorizontally
        ) {
            Text(
                text = "${(fraction * 100).toInt().coerceIn(0, 100)}%",
                fontSize = 36.sp,
                fontWeight = FontWeight.ExtraBold,
                color = AccentCyan
            )
            Text(
                text = stage.ifBlank { stringResource(R.string.ui_processing_on_device) },
                color = TextPrimary,
                fontSize = 15.sp,
                textAlign = TextAlign.Center
            )
            LinearProgressIndicator(
                progress = { fraction.coerceIn(0f, 1f) },
                color = AccentCyan,
                trackColor = SurfaceElevated,
                modifier = Modifier
                    .fillMaxWidth()
                    .height(10.dp)
                    .clip(RoundedCornerShape(8.dp))
            )
            Text(
                text = stringResource(R.string.ui_processing_hint),
                color = TextSecondary,
                fontSize = 12.sp
            )
            OutlinedButton(onClick = onCancel, shape = RoundedCornerShape(12.dp)) {
                Text(stringResource(R.string.ui_cancel_button), color = TextSecondary)
            }
        }
    }
}

@Composable
private fun ResultDashboard(
    state: MainUiState,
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
    val activeUri = if (state.showOriginalVideo && state.inputVideoUri != null) {
        state.inputVideoUri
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
            color = TextPrimary,
            fontSize = 15.sp,
            modifier = Modifier.weight(1f)
        )
        Row(horizontalArrangement = Arrangement.spacedBy(6.dp)) {
            FilterChip(
                selected = !state.showOriginalVideo,
                onClick = { onToggleOriginal(false) },
                label = { Text(stringResource(R.string.ui_tab_analyzed), fontSize = 12.sp) }
            )
            FilterChip(
                selected = state.showOriginalVideo,
                onClick = { onToggleOriginal(true) },
                label = { Text(stringResource(R.string.ui_tab_original), fontSize = 12.sp) }
            )
        }
    }

    VideoPlayerCard(
        videoUri = activeUri,
        aspectRatio = videoAspect,
        seekRequestMs = state.seekRequestMs,
        onSeekHandled = onSeekHandled
    )

    Button(
        onClick = onShareTelegram,
        colors = ButtonDefaults.buttonColors(containerColor = TelegramBlue, contentColor = Color.White),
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

    val verdictColor = verdictColor(result.overallVerdict)
    Card(
        colors = CardDefaults.cardColors(containerColor = verdictColor.copy(alpha = 0.14f)),
        border = BorderStroke(1.dp, verdictColor.copy(alpha = 0.55f)),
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
                tint = verdictColor,
                modifier = Modifier.size(30.dp)
            )
            Spacer(Modifier.width(12.dp))
            Column {
                Text(
                    text = stringResource(R.string.ui_overall_verdict_line, stringResource(verdictTitleRes(result.overallVerdict))),
                    color = TextPrimary,
                    fontWeight = FontWeight.Bold,
                    fontSize = 16.sp
                )
                val goodReps = result.reps.count { it.verdict == Verdict.GOOD_LIFT }
                Text(
                    text = stringResource(R.string.ui_reps_summary_hint, result.reps.size, goodReps),
                    color = TextSecondary,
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
        colors = CardDefaults.cardColors(containerColor = SurfaceDark),
        border = BorderStroke(1.dp, SurfaceElevated),
        shape = RoundedCornerShape(16.dp),
        modifier = Modifier.fillMaxWidth()
    ) {
        Column(modifier = Modifier.padding(16.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.SpaceBetween,
                verticalAlignment = Alignment.CenterVertically
            ) {
                Text(stringResource(R.string.ui_report_preview_title), fontWeight = FontWeight.Bold, color = TextPrimary, fontSize = 14.sp)
                Text(
                    text = stringResource(R.string.ui_copy_label),
                    color = AccentCyan,
                    fontSize = 13.sp,
                    fontWeight = FontWeight.SemiBold,
                    modifier = Modifier.clickable { onCopyText() }
                )
            }
            Text(
                text = result.reportText,
                color = TextSecondary,
                fontSize = 13.sp,
                lineHeight = 19.sp
            )
        }
    }

    Row(
        modifier = Modifier.fillMaxWidth(),
        horizontalArrangement = Arrangement.spacedBy(10.dp)
    ) {
        OutlinedButton(
            onClick = onReanalyze,
            shape = RoundedCornerShape(12.dp),
            modifier = Modifier.weight(1f)
        ) {
            Icon(Icons.Default.Refresh, contentDescription = null, modifier = Modifier.size(16.dp))
            Spacer(Modifier.width(6.dp))
            Text(stringResource(R.string.ui_reanalyze_button))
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
    val vColor = verdictColor(rep.verdict)
    val secU = stringResource(R.string.unit_sec)
    val cmU = stringResource(R.string.unit_cm)
    val mpsU = stringResource(R.string.unit_mps)

    Card(
        colors = CardDefaults.cardColors(containerColor = SurfaceDark),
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
                    color = TextPrimary,
                    fontSize = 15.sp
                )
                Surface(
                    color = vColor.copy(alpha = 0.2f),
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
                            accent = AccentCyan,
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
                            accent = AccentCyan,
                            modifier = Modifier.weight(1f)
                        )
                    }
                    LiftType.DEADLIFT -> {
                        MetricTile(
                            label = stringResource(R.string.ui_tile_back_start),
                            value = rep.startBackAngleDeg?.let { "${it.toInt()}°" } ?: "—",
                            accent = AccentOrange,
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
                    accent = AccentCyan,
                    modifier = Modifier.weight(1f)
                )
                MetricTile(
                    label = stringResource(R.string.ui_tile_speed),
                    value = rep.meanConcentricVelocityMps?.let { "${fmt2(it)} $mpsU" } ?: "—",
                    accent = AccentOrange,
                    modifier = Modifier.weight(1f)
                )
            }

            if (rep.issues.isNotEmpty()) {
                rep.issues.forEach { issue ->
                    Text("• ⚠️ $issue", color = VerdictYellow, fontSize = 12.5.sp, lineHeight = 17.sp)
                }
            } else if (rep.highlights.isNotEmpty()) {
                Text("• ✅ ${rep.highlights.first()}", color = VerdictGreen, fontSize = 12.5.sp)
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
    Column(
        modifier = modifier
            .clip(RoundedCornerShape(10.dp))
            .background(SurfaceElevated)
            .padding(horizontal = 8.dp, vertical = 8.dp),
        horizontalAlignment = Alignment.CenterHorizontally
    ) {
        Text(label, color = TextSecondary, fontSize = 10.sp, maxLines = 1)
        Spacer(Modifier.height(2.dp))
        Text(value, color = accent, fontWeight = FontWeight.Bold, fontSize = 13.sp, maxLines = 1)
    }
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

private fun verdictColor(verdict: Verdict): Color = when (verdict) {
    Verdict.GOOD_LIFT -> VerdictGreen
    Verdict.BORDERLINE -> VerdictYellow
    Verdict.NO_LIFT -> VerdictRed
    Verdict.INSUFFICIENT_DATA -> TextSecondary
}

private fun fmt1(v: Float): String = String.format(Locale.US, "%.1f", v)
private fun fmt2(v: Float): String = String.format(Locale.US, "%.2f", v)
