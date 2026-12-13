package com.liftlens.app.tasks

import android.Manifest
import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.PendingIntent
import android.app.Service
import android.content.Context
import android.content.Intent
import android.content.pm.PackageManager
import android.content.pm.ServiceInfo
import android.os.Build
import android.os.IBinder
import android.os.PowerManager
import androidx.core.app.NotificationCompat
import androidx.core.app.ServiceCompat
import androidx.core.content.ContextCompat
import com.liftlens.app.MainActivity
import com.liftlens.app.R
import com.liftlens.app.domain.model.AppLanguage
import com.liftlens.app.domain.model.LiftType
import com.liftlens.app.localization.LocaleManager
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import kotlinx.coroutines.launch

/**
 * Android Foreground Service (`dataSync`) that keeps on-device 3D video analysis running
 * reliably when the user switches to another app (e.g. Telegram) or turns off the screen.
 *
 * Displays live progress + Cancel action in the notification shade and posts a tappable
 * completion/error notification when a task finishes.
 */
class AnalysisForegroundService : Service() {

    private val serviceScope = CoroutineScope(SupervisorJob() + Dispatchers.Main.immediate)
    private var observerJob: Job? = null
    private var wakeLock: PowerManager.WakeLock? = null

    private val trackedActiveIds = HashSet<String>()
    private var lastNotifyMs = 0L
    private var lastNotifiedKey = ""

    override fun onCreate() {
        super.onCreate()
        ensureNotificationChannels(this)
    }

    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        AnalysisTaskCoordinator.ensureInitialized(applicationContext)

        if (intent?.action == ACTION_CANCEL_ACTIVE) {
            AnalysisTaskCoordinator.cancelActiveTask()
            return START_NOT_STICKY
        }

        val currentTasks = AnalysisTaskCoordinator.tasks.value
        val activeTask = currentTasks.firstOrNull { it.status == AnalysisTaskStatus.RUNNING }
            ?: currentTasks.firstOrNull { it.status == AnalysisTaskStatus.QUEUED }

        // Android requires startForeground() shortly after startForegroundService()
        promoteToForeground(buildProgressNotification(activeTask, currentTasks.count { it.status == AnalysisTaskStatus.QUEUED }))

        if (activeTask == null) {
            stopServiceCleanly()
            return START_NOT_STICKY
        }

        acquireWakeLock()
        startObservingTasks()
        return START_NOT_STICKY
    }

    override fun onBind(intent: Intent?): IBinder? = null

    override fun onTimeout(startId: Int, fgsType: Int) {
        // Android 15+ dataSync FGS timeout safety handler
        stopServiceCleanly()
    }

    override fun onDestroy() {
        observerJob?.cancel()
        releaseWakeLock()
        serviceScope.cancel()
        super.onDestroy()
    }

    private fun startObservingTasks() {
        if (observerJob?.isActive == true) return
        observerJob = serviceScope.launch {
            AnalysisTaskCoordinator.tasks.collect { tasks ->
                val activeNow = tasks.filter { it.status.isActive }
                val activeIdsNow = activeNow.mapTo(HashSet()) { it.id }

                // Detect tasks that just completed or failed while observed by this service
                val finishedIds = trackedActiveIds.filter { it !in activeIdsNow }
                for (finishedId in finishedIds) {
                    val finishedTask = tasks.firstOrNull { it.id == finishedId }
                    if (finishedTask != null &&
                        (finishedTask.status == AnalysisTaskStatus.COMPLETED || finishedTask.status == AnalysisTaskStatus.FAILED)
                    ) {
                        postCompletionNotification(finishedTask)
                    }
                }
                trackedActiveIds.clear()
                trackedActiveIds.addAll(activeIdsNow)

                if (activeNow.isEmpty()) {
                    stopServiceCleanly()
                    return@collect
                }

                val running = activeNow.firstOrNull { it.status == AnalysisTaskStatus.RUNNING }
                    ?: activeNow.first()
                val queuedCount = activeNow.count { it.status == AnalysisTaskStatus.QUEUED && it.id != running.id }
                val pct = (running.progressFraction * 100f).toInt().coerceIn(0, 100)
                val key = "${running.id}|${running.status}|$pct|${running.progressStage}|$queuedCount"
                val now = System.currentTimeMillis()
                if (key != lastNotifiedKey && (now - lastNotifyMs >= NOTIFY_THROTTLE_MS || pct == 0 || pct >= 99)) {
                    lastNotifyMs = now
                    lastNotifiedKey = key
                    val notification = buildProgressNotification(running, queuedCount)
                    runCatching {
                        val nm = getSystemService(Context.NOTIFICATION_SERVICE) as NotificationManager
                        nm.notify(NOTIFICATION_ID_PROGRESS, notification)
                    }
                }
            }
        }
    }

    private fun promoteToForeground(notification: Notification) {
        runCatching {
            val fgsType = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
                ServiceInfo.FOREGROUND_SERVICE_TYPE_DATA_SYNC
            } else {
                0
            }
            ServiceCompat.startForeground(this, NOTIFICATION_ID_PROGRESS, notification, fgsType)
        }
    }

    private fun buildProgressNotification(task: AnalysisTaskRecord?, queuedExtras: Int): Notification {
        val lang = task?.config?.language ?: LocaleManager.currentLanguage(AppLanguage.EN)
        val localizedCtx = LocaleManager.localizedContext(this, lang)

        val pct = ((task?.progressFraction ?: 0f) * 100f).toInt().coerceIn(0, 100)
        val title = when {
            task == null -> localizedCtx.getString(R.string.notif_analyzing_generic)
            queuedExtras > 0 -> localizedCtx.getString(R.string.notif_analyzing_with_queue, pct, queuedExtras)
            else -> localizedCtx.getString(R.string.notif_analyzing_pct, pct)
        }
        val body = task?.progressStage?.takeIf { it.isNotBlank() }
            ?: localizedCtx.getString(R.string.ui_processing_on_device)

        val openIntent = Intent(this, MainActivity::class.java).apply {
            flags = Intent.FLAG_ACTIVITY_SINGLE_TOP or Intent.FLAG_ACTIVITY_CLEAR_TOP
            if (task != null) {
                putExtra(EXTRA_TASK_ID, task.id)
            }
        }
        val openPi = PendingIntent.getActivity(
            this,
            100,
            openIntent,
            PendingIntent.FLAG_UPDATE_CURRENT or PendingIntent.FLAG_IMMUTABLE
        )

        val cancelIntent = Intent(this, AnalysisForegroundService::class.java).apply {
            action = ACTION_CANCEL_ACTIVE
        }
        val cancelPi = PendingIntent.getService(
            this,
            101,
            cancelIntent,
            PendingIntent.FLAG_UPDATE_CURRENT or PendingIntent.FLAG_IMMUTABLE
        )

        return NotificationCompat.Builder(this, CHANNEL_ID_PROGRESS)
            .setSmallIcon(R.drawable.ic_stat_liftlens)
            .setContentTitle(title)
            .setContentText(body)
            .setProgress(100, pct, task == null || task.status == AnalysisTaskStatus.QUEUED)
            .setOngoing(true)
            .setOnlyAlertOnce(true)
            .setSilent(true)
            .setCategory(NotificationCompat.CATEGORY_PROGRESS)
            .setContentIntent(openPi)
            .addAction(0, localizedCtx.getString(R.string.ui_cancel_button), cancelPi)
            .build()
    }

    private fun postCompletionNotification(task: AnalysisTaskRecord) {
        if (!canPostNotifications(this)) return
        val localizedCtx = LocaleManager.localizedContext(this, task.config.language)

        val title: String
        val body: String
        if (task.status == AnalysisTaskStatus.COMPLETED && task.summary != null) {
            val liftName = localizedCtx.getString(liftTitleRes(task.summary.detectedLift))
            val repsCount = task.summary.reps.size
            title = localizedCtx.getString(R.string.notif_done_title, liftName)
            body = localizedCtx.getString(
                R.string.notif_done_body,
                repsCount,
                task.summary.overallVerdict.emoji
            )
        } else {
            title = localizedCtx.getString(R.string.notif_failed_title)
            body = task.errorMessage?.take(140) ?: localizedCtx.getString(R.string.task_status_failed)
        }

        val openIntent = Intent(this, MainActivity::class.java).apply {
            flags = Intent.FLAG_ACTIVITY_SINGLE_TOP or Intent.FLAG_ACTIVITY_CLEAR_TOP
            putExtra(EXTRA_TASK_ID, task.id)
        }
        val requestCode = 200 + (task.id.hashCode() and 0x7FFF)
        val openPi = PendingIntent.getActivity(
            this,
            requestCode,
            openIntent,
            PendingIntent.FLAG_UPDATE_CURRENT or PendingIntent.FLAG_IMMUTABLE
        )

        val notification = NotificationCompat.Builder(this, CHANNEL_ID_RESULTS)
            .setSmallIcon(R.drawable.ic_stat_liftlens)
            .setContentTitle(title)
            .setContentText(body)
            .setAutoCancel(true)
            .setContentIntent(openPi)
            .build()

        runCatching {
            val nm = getSystemService(Context.NOTIFICATION_SERVICE) as NotificationManager
            nm.notify(requestCode, notification)
        }
    }

    private fun acquireWakeLock() {
        if (wakeLock?.isHeld == true) return
        runCatching {
            val pm = getSystemService(Context.POWER_SERVICE) as PowerManager
            wakeLock = pm.newWakeLock(PowerManager.PARTIAL_WAKE_LOCK, "LiftLens:AnalysisWakeLock").apply {
                setReferenceCounted(false)
                acquire(MAX_WAKELOCK_MS)
            }
        }
    }

    private fun releaseWakeLock() {
        runCatching {
            if (wakeLock?.isHeld == true) {
                wakeLock?.release()
            }
            wakeLock = null
        }
    }

    private fun stopServiceCleanly() {
        releaseWakeLock()
        ServiceCompat.stopForeground(this, ServiceCompat.STOP_FOREGROUND_REMOVE)
        stopSelf()
    }

    private fun liftTitleRes(lift: LiftType): Int = when (lift) {
        LiftType.AUTO -> R.string.lift_title_auto
        LiftType.SQUAT -> R.string.lift_title_squat
        LiftType.BENCH -> R.string.lift_title_bench
        LiftType.DEADLIFT -> R.string.lift_title_deadlift
    }

    companion object {
        const val CHANNEL_ID_PROGRESS = "liftlens_analysis_progress"
        const val CHANNEL_ID_RESULTS = "liftlens_analysis_results"
        const val EXTRA_TASK_ID = "com.liftlens.app.extra.TASK_ID"

        private const val ACTION_CANCEL_ACTIVE = "com.liftlens.app.action.CANCEL_ACTIVE_ANALYSIS"
        private const val NOTIFICATION_ID_PROGRESS = 4201
        private const val NOTIFY_THROTTLE_MS = 450L
        private const val MAX_WAKELOCK_MS = 30L * 60L * 1000L // 30-minute safety cap

        fun start(context: Context) {
            val appCtx = context.applicationContext
            ensureNotificationChannels(appCtx)
            val intent = Intent(appCtx, AnalysisForegroundService::class.java)
            runCatching {
                ContextCompat.startForegroundService(appCtx, intent)
            }
        }

        fun canPostNotifications(context: Context): Boolean {
            if (Build.VERSION.SDK_INT < Build.VERSION_CODES.TIRAMISU) return true
            return ContextCompat.checkSelfPermission(
                context,
                Manifest.permission.POST_NOTIFICATIONS
            ) == PackageManager.PERMISSION_GRANTED
        }

        private fun ensureNotificationChannels(context: Context) {
            if (Build.VERSION.SDK_INT < Build.VERSION_CODES.O) return
            val nm = context.getSystemService(Context.NOTIFICATION_SERVICE) as NotificationManager
            val localizedCtx = LocaleManager.localizedContext(context, LocaleManager.currentLanguage(AppLanguage.EN))

            if (nm.getNotificationChannel(CHANNEL_ID_PROGRESS) == null) {
                val progressChannel = NotificationChannel(
                    CHANNEL_ID_PROGRESS,
                    localizedCtx.getString(R.string.notif_channel_progress_name),
                    NotificationManager.IMPORTANCE_LOW
                ).apply {
                    description = localizedCtx.getString(R.string.notif_channel_progress_desc)
                    setShowBadge(false)
                }
                nm.createNotificationChannel(progressChannel)
            }

            if (nm.getNotificationChannel(CHANNEL_ID_RESULTS) == null) {
                val resultsChannel = NotificationChannel(
                    CHANNEL_ID_RESULTS,
                    localizedCtx.getString(R.string.notif_channel_results_name),
                    NotificationManager.IMPORTANCE_DEFAULT
                ).apply {
                    description = localizedCtx.getString(R.string.notif_channel_results_desc)
                }
                nm.createNotificationChannel(resultsChannel)
            }
        }
    }
}
