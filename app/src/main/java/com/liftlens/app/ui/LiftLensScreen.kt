package com.liftlens.app.ui

import android.net.Uri
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.PickVisualMediaRequest
import androidx.activity.result.contract.ActivityResultContracts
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
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.liftlens.app.domain.biomechanics.PowerliftingAnalyzer
import com.liftlens.app.domain.model.AnalysisConfig
import com.liftlens.app.domain.model.AppLanguage
import com.liftlens.app.domain.model.AppStrings
import com.liftlens.app.domain.model.LiftType
import com.liftlens.app.domain.model.RepMetrics
import com.liftlens.app.domain.model.SetAnalysisResult
import com.liftlens.app.domain.model.Verdict
import com.liftlens.app.share.TelegramShareHelper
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
    val lang = state.config.language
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
                                text = "LiftLens",
                                fontWeight = FontWeight.Bold,
                                fontSize = 18.sp,
                                color = TextPrimary
                            )
                            Text(
                                text = AppStrings.appSubtitle(lang),
                                fontSize = 10.sp,
                                color = TextSecondary,
                                maxLines = 1
                            )
                        }
                    }
                },
                actions = {
                    LanguageSwitcher(
                        selected = lang,
                        onSelect = { viewModel.selectLanguage(it) }
                    )
                    if (state.inputVideoUri != null && !state.isAnalyzing) {
                        IconButton(onClick = { launchPicker() }) {
                            Icon(
                                imageVector = Icons.Default.VideoLibrary,
                                contentDescription = AppStrings.pickAnotherVideoCd(lang),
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
            when {
                state.inputVideoUri == null -> {
                    EmptyPickerHero(lang = lang, onPickVideo = { launchPicker() })
                }

                state.isAnalyzing -> {
                    AnalysisProgressCard(
                        lang = lang,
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
                        lang = lang,
                        onToggleOriginal = { viewModel.toggleShowOriginal(it) },
                        onSeekRep = { sec -> viewModel.seekToSecond(sec) },
                        onSeekHandled = { viewModel.clearSeekRequest() },
                        onShareTelegram = {
                            TelegramShareHelper.shareToTelegram(
                                context,
                                state.outputVideoFile!!,
                                state.result!!.reportText,
                                lang
                            )
                        },
                        onShareOther = {
                            TelegramShareHelper.shareGeneric(
                                context,
                                state.outputVideoFile!!,
                                state.result!!.reportText,
                                lang
                            )
                        },
                        onCopyText = {
                            TelegramShareHelper.copyReportToClipboard(context, state.result!!.reportText, lang)
                        },
                        onSaveGallery = {
                            TelegramShareHelper.saveVideoToGallery(context, state.outputVideoFile!!, lang)
                        },
                        onReanalyze = { viewModel.startAnalysis() },
                        onPickAnother = { launchPicker() }
                    )
                }

                else -> {
                    SetupAndLaunchSection(
                        state = state,
                        lang = lang,
                        onSelectLift = { viewModel.selectLiftType(it) },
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
private fun EmptyPickerHero(lang: AppLanguage, onPickVideo: () -> Unit) {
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
                text = AppStrings.heroTitle(lang),
                fontSize = 20.sp,
                fontWeight = FontWeight.Bold,
                color = TextPrimary,
                textAlign = TextAlign.Center
            )

            Text(
                text = AppStrings.heroDescription(lang),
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
                Text(AppStrings.pickVideoButton(lang), fontWeight = FontWeight.Bold, fontSize = 15.sp)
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
                text = AppStrings.telegramTipTitle(lang),
                fontWeight = FontWeight.SemiBold,
                color = TelegramBlue,
                fontSize = 14.sp
            )
            Text(
                text = AppStrings.telegramTipBody(lang),
                color = TextPrimary,
                fontSize = 13.sp,
                lineHeight = 19.sp
            )
        }
    }
}

@OptIn(ExperimentalLayoutApi::class)
@Composable
private fun SetupAndLaunchSection(
    state: MainUiState,
    lang: AppLanguage,
    onSelectLift: (LiftType) -> Unit,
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
                text = AppStrings.receivedFromShareBanner(lang),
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
            Text(AppStrings.exerciseSectionTitle(lang), fontWeight = FontWeight.SemiBold, color = TextPrimary, fontSize = 15.sp)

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
                                AppStrings.liftShort(lift, lang),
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
                lang = lang,
                onHeightChange = onHeightChange,
                onStrictChange = onStrictChange,
                onToggleSkeleton = onToggleSkeleton,
                onToggleBarPath = onToggleBarPath,
                onToggleAngles = onToggleAngles
            )
        }
    }

    Button(
        onClick = onStartAnalysis,
        colors = ButtonDefaults.buttonColors(containerColor = AccentCyan, contentColor = Color(0xFF06202A)),
        shape = RoundedCornerShape(16.dp),
        contentPadding = PaddingValues(vertical = 16.dp),
        modifier = Modifier.fillMaxWidth()
    ) {
        Icon(Icons.Default.PlayArrow, contentDescription = null)
        Spacer(Modifier.width(8.dp))
        Text(AppStrings.analyzeButton(lang), fontWeight = FontWeight.Bold, fontSize = 16.sp)
    }

    OutlinedButton(
        onClick = onChangeVideo,
        shape = RoundedCornerShape(14.dp),
        modifier = Modifier.fillMaxWidth()
    ) {
        Text(AppStrings.chooseDifferentVideo(lang), color = TextSecondary)
    }
}

@OptIn(ExperimentalLayoutApi::class)
@Composable
private fun ConfigToggles(
    config: AnalysisConfig,
    lang: AppLanguage,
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
                Text(AppStrings.strictIpfTitle(lang), color = TextPrimary, fontSize = 14.sp, fontWeight = FontWeight.Medium)
                Text(AppStrings.strictIpfSubtitle(lang), color = TextSecondary, fontSize = 12.sp)
            }
            Switch(checked = config.strictIpfJudgeMode, onCheckedChange = onStrictChange)
        }

        Column {
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.SpaceBetween
            ) {
                Text(AppStrings.lifterHeightLabel(lang), color = TextSecondary, fontSize = 12.sp)
                Text(
                    "${config.lifterHeightCm.toInt()} ${AppStrings.unitCm(lang)}",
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

        Text(AppStrings.overlayOptionsLabel(lang), color = TextSecondary, fontSize = 12.sp)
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
                label = { Text(AppStrings.chipBarPath(lang)) }
            )
            FilterChip(
                selected = config.drawSkeleton,
                onClick = { onToggleSkeleton(!config.drawSkeleton) },
                leadingIcon = if (config.drawSkeleton) {
                    { Icon(Icons.Default.Check, contentDescription = null, modifier = Modifier.size(16.dp)) }
                } else null,
                colors = overlayChipColors,
                label = { Text(AppStrings.chipSkeleton(lang)) }
            )
            FilterChip(
                selected = config.drawAngles,
                onClick = { onToggleAngles(!config.drawAngles) },
                leadingIcon = if (config.drawAngles) {
                    { Icon(Icons.Default.Check, contentDescription = null, modifier = Modifier.size(16.dp)) }
                } else null,
                colors = overlayChipColors,
                label = { Text(AppStrings.chipAngles(lang)) }
            )
        }
    }
}

@Composable
private fun AnalysisProgressCard(
    lang: AppLanguage,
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
                text = stage.ifBlank { AppStrings.processingOnDevice(lang) },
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
                text = AppStrings.processingHint(lang),
                color = TextSecondary,
                fontSize = 12.sp
            )
            OutlinedButton(onClick = onCancel, shape = RoundedCornerShape(12.dp)) {
                Text(AppStrings.cancelButton(lang), color = TextSecondary)
            }
        }
    }
}

@Composable
private fun ResultDashboard(
    state: MainUiState,
    result: SetAnalysisResult,
    outputFile: File,
    lang: AppLanguage,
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

    Row(
        modifier = Modifier.fillMaxWidth(),
        horizontalArrangement = Arrangement.SpaceBetween,
        verticalAlignment = Alignment.CenterVertically
    ) {
        Text(
            text = "${AppStrings.liftTitle(result.detectedLift, lang)} • ${AppStrings.repsShortCount(result.reps.size, lang)}",
            fontWeight = FontWeight.Bold,
            color = TextPrimary,
            fontSize = 15.sp,
            modifier = Modifier.weight(1f)
        )
        Row(horizontalArrangement = Arrangement.spacedBy(6.dp)) {
            FilterChip(
                selected = !state.showOriginalVideo,
                onClick = { onToggleOriginal(false) },
                label = { Text(AppStrings.tabAnalyzed(lang), fontSize = 12.sp) }
            )
            FilterChip(
                selected = state.showOriginalVideo,
                onClick = { onToggleOriginal(true) },
                label = { Text(AppStrings.tabOriginal(lang), fontSize = 12.sp) }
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
        Text(AppStrings.sendToTelegramButton(lang), fontWeight = FontWeight.Bold, fontSize = 15.sp)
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
            Text(AppStrings.btnText(lang), fontSize = 12.sp)
        }
        OutlinedButton(
            onClick = onSaveGallery,
            shape = RoundedCornerShape(12.dp),
            contentPadding = PaddingValues(horizontal = 10.dp, vertical = 10.dp),
            modifier = Modifier.weight(1f)
        ) {
            Icon(Icons.Default.Download, contentDescription = null, modifier = Modifier.size(16.dp))
            Spacer(Modifier.width(5.dp))
            Text(AppStrings.btnGallery(lang), fontSize = 12.sp)
        }
        OutlinedButton(
            onClick = onShareOther,
            shape = RoundedCornerShape(12.dp),
            contentPadding = PaddingValues(horizontal = 10.dp, vertical = 10.dp),
            modifier = Modifier.weight(1f)
        ) {
            Icon(Icons.Default.Share, contentDescription = null, modifier = Modifier.size(16.dp))
            Spacer(Modifier.width(5.dp))
            Text(AppStrings.btnMore(lang), fontSize = 12.sp)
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
                    text = AppStrings.overallVerdictLine(result.overallVerdict, lang),
                    color = TextPrimary,
                    fontWeight = FontWeight.Bold,
                    fontSize = 16.sp
                )
                val goodReps = result.reps.count { it.verdict == Verdict.GOOD_LIFT }
                Text(
                    text = AppStrings.repsSummaryHint(result.reps.size, goodReps, lang),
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
            lang = lang,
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
                Text(AppStrings.reportPreviewTitle(lang), fontWeight = FontWeight.Bold, color = TextPrimary, fontSize = 14.sp)
                Text(
                    text = AppStrings.copyLabel(lang),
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
            Text(AppStrings.reanalyzeButton(lang))
        }
        OutlinedButton(
            onClick = onPickAnother,
            shape = RoundedCornerShape(12.dp),
            modifier = Modifier.weight(1f)
        ) {
            Icon(Icons.Default.VideoLibrary, contentDescription = null, modifier = Modifier.size(16.dp))
            Spacer(Modifier.width(6.dp))
            Text(AppStrings.newVideoButton(lang))
        }
    }
}

@Composable
private fun RepBreakdownCard(
    liftType: LiftType,
    rep: RepMetrics,
    lang: AppLanguage,
    onClick: () -> Unit
) {
    val vColor = verdictColor(rep.verdict)
    val secU = AppStrings.unitSec(lang)
    val cmU = AppStrings.unitCm(lang)
    val mpsU = AppStrings.unitMps(lang)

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
                    text = AppStrings.repCardHeader(rep.repNumber, rep.startTimeSec, rep.endTimeSec, lang),
                    fontWeight = FontWeight.Bold,
                    color = TextPrimary,
                    fontSize = 15.sp
                )
                Surface(
                    color = vColor.copy(alpha = 0.2f),
                    shape = RoundedCornerShape(8.dp)
                ) {
                    Text(
                        text = AppStrings.verdictTitle(rep.verdict, lang),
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
                        MetricTile(
                            label = AppStrings.tileParallel(lang),
                            value = rep.squatDepthDeg?.let { PowerliftingAnalyzer.formatSignedDeg(it) } ?: "—",
                            accent = vColor,
                            modifier = Modifier.weight(1f)
                        )
                        MetricTile(
                            label = AppStrings.tileTorso(lang),
                            value = rep.maxTorsoLeanDeg?.let { "${it.toInt()}°" } ?: "—",
                            accent = AccentCyan,
                            modifier = Modifier.weight(1f)
                        )
                    }
                    LiftType.BENCH -> {
                        MetricTile(
                            label = AppStrings.tilePause(lang),
                            value = rep.benchPauseSec?.let { "${fmt2(it)}$secU" } ?: "—",
                            accent = vColor,
                            modifier = Modifier.weight(1f)
                        )
                        MetricTile(
                            label = AppStrings.tileLockout(lang),
                            value = rep.lockoutElbowAngleDeg?.let { "${it.toInt()}°" } ?: "—",
                            accent = AccentCyan,
                            modifier = Modifier.weight(1f)
                        )
                    }
                    LiftType.DEADLIFT -> {
                        MetricTile(
                            label = AppStrings.tileBackStart(lang),
                            value = rep.startBackAngleDeg?.let { "${it.toInt()}°" } ?: "—",
                            accent = AccentOrange,
                            modifier = Modifier.weight(1f)
                        )
                        MetricTile(
                            label = AppStrings.tileHipLockout(lang),
                            value = rep.lockoutHipAngleDeg?.let { "${it.toInt()}°" } ?: "—",
                            accent = vColor,
                            modifier = Modifier.weight(1f)
                        )
                    }
                }
                MetricTile(
                    label = AppStrings.tileDrift(lang),
                    value = "${fmt1(rep.totalHorizontalDriftCm)} $cmU",
                    accent = AccentCyan,
                    modifier = Modifier.weight(1f)
                )
                MetricTile(
                    label = AppStrings.tileSpeed(lang),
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

private fun verdictColor(verdict: Verdict): Color = when (verdict) {
    Verdict.GOOD_LIFT -> VerdictGreen
    Verdict.BORDERLINE -> VerdictYellow
    Verdict.NO_LIFT -> VerdictRed
    Verdict.INSUFFICIENT_DATA -> TextSecondary
}

private fun fmt1(v: Float): String = String.format(Locale.US, "%.1f", v)
private fun fmt2(v: Float): String = String.format(Locale.US, "%.2f", v)
