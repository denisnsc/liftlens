package com.liftlens.app.share

import android.content.ClipData
import android.content.ClipboardManager
import android.content.ContentValues
import android.content.Context
import android.content.Intent
import android.content.pm.PackageManager
import android.net.Uri
import android.os.Build
import android.os.Environment
import android.provider.MediaStore
import android.widget.Toast
import androidx.core.content.FileProvider
import com.liftlens.app.domain.model.AppLanguage
import com.liftlens.app.domain.model.AppStrings
import java.io.File

/**
 * Handles Telegram-first sharing (annotated MP4 + Telegram-safe <= 920-char caption),
 * generic Android sharing, clipboard copy, and saving to Gallery (Movies/LiftLens).
 */
object TelegramShareHelper {

    // Telegram hard-caps media captions at 1024 UTF-8 chars (exceeding it fails with MEDIA_CAPTION_TOO_LONG!).
    private const val MAX_TELEGRAM_CAPTION_CHARS = 920

    private val TELEGRAM_PACKAGES = listOf(
        "org.telegram.messenger",
        "org.telegram.messenger.web",
        "org.thunderdog.challegram",
        "nekox.messenger",
        "tw.nekomimi.nekogram",
        "org.telegram.plus"
    )

    fun copyReportToClipboard(
        context: Context,
        reportText: String,
        lang: AppLanguage = AppLanguage.EN,
        showToast: Boolean = true
    ) {
        val clipboard = context.getSystemService(Context.CLIPBOARD_SERVICE) as ClipboardManager
        clipboard.setPrimaryClip(ClipData.newPlainText("LiftLens report", reportText))
        if (showToast) {
            Toast.makeText(context, AppStrings.toastCopied(lang), Toast.LENGTH_SHORT).show()
        }
    }

    /**
     * Ensures the caption attached to a shared video never exceeds Telegram's 1024-char limit,
     * while preserving header, verdict, and key per-rep / summary lines.
     */
    fun buildTelegramCaption(fullReport: String, maxChars: Int = MAX_TELEGRAM_CAPTION_CHARS): String {
        val trimmed = fullReport.trim()
        if (trimmed.length <= maxChars) return trimmed
        val cut = trimmed.take(maxChars - 3).substringBeforeLast('\n', trimmed.take(maxChars - 3))
        return "$cut\n…"
    }

    fun shareToTelegram(
        context: Context,
        videoFile: File,
        reportText: String,
        lang: AppLanguage = AppLanguage.EN
    ) {
        // Always copy the full unabridged report to clipboard
        copyReportToClipboard(context, reportText, lang, showToast = false)

        val uri = fileUri(context, videoFile)
        val installedTelegram = findInstalledTelegramPackage(context)
        val safeCaption = buildTelegramCaption(reportText)

        if (installedTelegram != null) {
            runCatching {
                context.grantUriPermission(installedTelegram, uri, Intent.FLAG_GRANT_READ_URI_PERMISSION)
            }
        }

        val sendIntent = Intent(Intent.ACTION_SEND).apply {
            type = "video/mp4"
            putExtra(Intent.EXTRA_STREAM, uri)
            putExtra(Intent.EXTRA_TEXT, safeCaption)
            addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
            clipData = ClipData.newUri(context.contentResolver, "LiftLens video", uri)
            if (installedTelegram != null) {
                setPackage(installedTelegram)
            }
        }

        try {
            if (installedTelegram != null) {
                Toast.makeText(context, AppStrings.toastOpeningTelegram(lang), Toast.LENGTH_SHORT).show()
                context.startActivity(sendIntent)
            } else {
                val chooser = Intent.createChooser(sendIntent, AppStrings.shareChooserTitle(lang))
                context.startActivity(chooser)
            }
        } catch (_: Exception) {
            shareGeneric(context, videoFile, reportText, lang)
        }
    }

    fun shareGeneric(
        context: Context,
        videoFile: File,
        reportText: String,
        lang: AppLanguage = AppLanguage.EN
    ) {
        copyReportToClipboard(context, reportText, lang, showToast = false)
        val uri = fileUri(context, videoFile)
        val safeCaption = buildTelegramCaption(reportText)
        val sendIntent = Intent(Intent.ACTION_SEND).apply {
            type = "video/mp4"
            putExtra(Intent.EXTRA_STREAM, uri)
            putExtra(Intent.EXTRA_TEXT, safeCaption)
            addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
            clipData = ClipData.newUri(context.contentResolver, "LiftLens video", uri)
        }
        context.startActivity(Intent.createChooser(sendIntent, AppStrings.shareChooserTitle(lang)))
    }

    fun saveVideoToGallery(
        context: Context,
        videoFile: File,
        lang: AppLanguage = AppLanguage.EN
    ): Boolean {
        return try {
            val fileName = "LiftLens_${System.currentTimeMillis()}.mp4"
            val values = ContentValues().apply {
                put(MediaStore.Video.Media.DISPLAY_NAME, fileName)
                put(MediaStore.Video.Media.MIME_TYPE, "video/mp4")
                if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
                    put(MediaStore.Video.Media.RELATIVE_PATH, "${Environment.DIRECTORY_MOVIES}/LiftLens")
                    put(MediaStore.Video.Media.IS_PENDING, 1)
                }
            }
            val resolver = context.contentResolver
            val uri = resolver.insert(MediaStore.Video.Media.EXTERNAL_CONTENT_URI, values) ?: return false
            resolver.openOutputStream(uri)?.use { out ->
                videoFile.inputStream().use { input -> input.copyTo(out) }
            }
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
                values.clear()
                values.put(MediaStore.Video.Media.IS_PENDING, 0)
                resolver.update(uri, values, null, null)
            }
            Toast.makeText(context, AppStrings.toastSavedGallery(lang), Toast.LENGTH_SHORT).show()
            true
        } catch (e: Exception) {
            Toast.makeText(context, AppStrings.toastSaveFailed(e.message, lang), Toast.LENGTH_LONG).show()
            false
        }
    }

    private fun fileUri(context: Context, file: File): Uri {
        return FileProvider.getUriForFile(context, "${context.packageName}.fileprovider", file)
    }

    private fun findInstalledTelegramPackage(context: Context): String? {
        val pm = context.packageManager
        for (pkg in TELEGRAM_PACKAGES) {
            val installed = runCatching {
                if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) {
                    pm.getPackageInfo(pkg, PackageManager.PackageInfoFlags.of(0))
                } else {
                    @Suppress("DEPRECATION")
                    pm.getPackageInfo(pkg, 0)
                }
                true
            }.getOrDefault(false)
            if (installed) return pkg
        }
        return null
    }
}
