package com.liftlens.app.tasks

import com.liftlens.app.domain.model.AcceleratorPreference
import com.liftlens.app.domain.model.AnalysisConfig
import com.liftlens.app.domain.model.AppLanguage
import com.liftlens.app.domain.model.AppThemeMode
import com.liftlens.app.domain.model.BodySide
import com.liftlens.app.domain.model.CameraView
import com.liftlens.app.domain.model.LiftType
import com.liftlens.app.domain.model.PoseModelTier
import com.liftlens.app.domain.model.RepMetrics
import com.liftlens.app.domain.model.Verdict
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder
import java.io.File

class AnalysisTaskStoreTest {

    @get:Rule
    val tempFolder = TemporaryFolder()

    @Test
    fun jsonCodecRoundTripsFullCompletedTaskWith3DMetricsUnicodeAndEmoji() {
        val rep = RepMetrics(
            repNumber = 1,
            startFrameIdx = 12,
            turnaroundFrameIdx = 48,
            endFrameIdx = 89,
            startTimeSec = 1.25f,
            endTimeSec = 4.65f,
            eccentricDurationSec = 1.6f,
            pauseDurationSec = 0.25f,
            concentricDurationSec = 1.55f,
            peakConcentricVelocityMps = 0.72f,
            meanConcentricVelocityMps = 0.48f,
            romCm = 62.4f,
            maxForwardDriftCm = 2.1f,
            maxBackwardDriftCm = 1.4f,
            totalHorizontalDriftCm = 3.5f,
            squatDepthDeg = -8.4f,
            squatIpfSurfaceDepthCm = -3.2f,
            maxTorsoLeanDeg = 37.5f,
            minKneeAngleDeg = 72.0f,
            hipRiseBeforeShoulders = false,
            squatHipShiftCm = -4.2f,
            benchPauseSec = null,
            minElbowAngleDeg = null,
            forearmDeviationDeg = null,
            lockoutElbowAngleDeg = null,
            jCurveTowardHeadCm = null,
            startBackAngleDeg = null,
            lockoutHipAngleDeg = null,
            lockoutKneeAngleDeg = null,
            hipsShotUpEarly = false,
            hitchingDetected = false,
            verdict = Verdict.GOOD_LIFT,
            issues = listOf("Quote \"test\" & backslash \\ check"),
            highlights = listOf("Уверенный досед (-8.4° к параллели) 🏆"),
            used3DMetrics = true,
            occludedWarning = false
        )

        val original = AnalysisTaskRecord(
            id = "t_1001_abc",
            createdAtMs = 1_700_000_000_000L,
            updatedAtMs = 1_700_000_045_000L,
            completedAtMs = 1_700_000_045_000L,
            status = AnalysisTaskStatus.COMPLETED,
            sourceLabel = "squat_180kg.mp4",
            fromExternalShare = true,
            inputVideoPath = "/data/files/task_inputs/input_t_1001.mp4",
            outputVideoPath = "/data/files/exports/liftlens_t_1001.mp4",
            config = AnalysisConfig(
                selectedLift = LiftType.SQUAT,
                language = AppLanguage.RU,
                poseModel = PoseModelTier.PRECISION_3D,
                accelerator = AcceleratorPreference.NPU,
                lifterHeightCm = 182f,
                strictIpfJudgeMode = true,
                drawSkeleton = true,
                drawBarPath = true,
                drawAngles = false
            ),
            progressFraction = 1f,
            progressStage = "Готово!",
            errorMessage = null,
            summary = PersistedAnalysisSummary(
                detectedLift = LiftType.SQUAT,
                facingRight = false,
                activeSide = BodySide.LEFT,
                cameraView = CameraView.OBLIQUE_3Q,
                videoWidth = 1080,
                videoHeight = 1920,
                durationSec = 8.5f,
                cmPerNormY = 182f,
                overallVerdict = Verdict.GOOD_LIFT,
                reportText = "🏋️ Присед — разбор подхода\n✅ Вердикт: Зачёт\n⚡ LiftLens",
                used3DMetrics = true,
                reps = listOf(rep)
            )
        )

        val encoded = AnalysisTaskJsonCodec.encodeTaskList(listOf(original))
        val decoded = AnalysisTaskJsonCodec.decodeTaskList(encoded)

        assertEquals(1, decoded.size)
        val restored = decoded.single()
        assertEquals(original.id, restored.id)
        assertEquals(original.status, restored.status)
        assertEquals(original.sourceLabel, restored.sourceLabel)
        assertEquals(original.fromExternalShare, restored.fromExternalShare)
        assertEquals(original.config, restored.config)
        assertEquals(original.outputVideoPath, restored.outputVideoPath)
        assertNotNull(restored.summary)

        val s = restored.summary!!
        assertEquals(LiftType.SQUAT, s.detectedLift)
        assertEquals(BodySide.LEFT, s.activeSide)
        assertEquals(CameraView.OBLIQUE_3Q, s.cameraView)
        assertEquals(Verdict.GOOD_LIFT, s.overallVerdict)
        assertEquals(original.summary!!.reportText, s.reportText)
        assertTrue(s.used3DMetrics)
        assertEquals(1, s.reps.size)
        assertEquals(-3.2f, s.reps[0].squatIpfSurfaceDepthCm!!, 0.001f)
        assertEquals(-8.4f, s.reps[0].squatDepthDeg!!, 0.001f)
        assertEquals(rep.issues, s.reps[0].issues)
        assertEquals(rep.highlights, s.reps[0].highlights)
        assertNull(s.reps[0].benchPauseSec)
    }

    @Test
    fun loadAndRecoverMarksRunningAndQueuedTasksAsInterruptedPreservingProgress() {
        val baseDir = tempFolder.newFolder("app_files")
        val store1 = AnalysisTaskStore(baseDir)
        store1.loadAndRecoverInterrupted()

        val running = AnalysisTaskRecord(
            id = "t_run",
            createdAtMs = 200L,
            updatedAtMs = 250L,
            status = AnalysisTaskStatus.RUNNING,
            sourceLabel = "bench.mp4",
            inputVideoPath = File(store1.inputsDir, "input_t_run.mp4").absolutePath,
            progressFraction = 0.63f,
            progressStage = "Encoding MP4 (63%)…"
        )
        val queued = AnalysisTaskRecord(
            id = "t_queue",
            createdAtMs = 300L,
            updatedAtMs = 300L,
            status = AnalysisTaskStatus.QUEUED,
            sourceLabel = "deadlift.mp4",
            inputVideoPath = File(store1.inputsDir, "input_t_queue.mp4").absolutePath,
            progressFraction = 0f,
            progressStage = "Queued"
        )
        val done = AnalysisTaskRecord(
            id = "t_done",
            createdAtMs = 100L,
            updatedAtMs = 150L,
            completedAtMs = 150L,
            status = AnalysisTaskStatus.COMPLETED,
            sourceLabel = "squat.mp4",
            inputVideoPath = File(store1.inputsDir, "input_t_done.mp4").absolutePath,
            progressFraction = 1f,
            progressStage = "Done!"
        )
        store1.upsert(done)
        store1.upsert(running)
        store1.upsert(queued)

        // Simulate cold restart with a fresh store instance
        val store2 = AnalysisTaskStore(baseDir)
        val recovered = store2.loadAndRecoverInterrupted(nowMs = 999L)

        assertEquals(3, recovered.size)
        val recRun = recovered.first { it.id == "t_run" }
        val recQueue = recovered.first { it.id == "t_queue" }
        val recDone = recovered.first { it.id == "t_done" }

        assertEquals(AnalysisTaskStatus.INTERRUPTED, recRun.status)
        assertEquals(0.63f, recRun.progressFraction, 0.001f)
        assertEquals(999L, recRun.updatedAtMs)
        assertEquals(AnalysisTaskStatus.INTERRUPTED, recQueue.status)
        assertEquals(AnalysisTaskStatus.COMPLETED, recDone.status)
    }

    @Test
    fun deleteAndClearHistoryRespectSharedInputReferencesAndPreserveActiveTasks() {
        val baseDir = tempFolder.newFolder("refcount_files")
        val store = AnalysisTaskStore(baseDir)
        store.loadAndRecoverInterrupted()

        val sharedInput = File(store.inputsDir, "input_shared.mp4").apply { writeText("video") }
        val out1 = File(store.exportsDir, "liftlens_1.mp4").apply { writeText("out1") }
        val out2 = File(store.exportsDir, "liftlens_2.mp4").apply { writeText("out2") }
        val activeInput = File(store.inputsDir, "input_active.mp4").apply { writeText("active") }

        store.upsert(
            AnalysisTaskRecord(
                id = "t1",
                createdAtMs = 100L,
                updatedAtMs = 100L,
                status = AnalysisTaskStatus.COMPLETED,
                sourceLabel = "clip1.mp4",
                inputVideoPath = sharedInput.absolutePath,
                outputVideoPath = out1.absolutePath
            )
        )
        store.upsert(
            AnalysisTaskRecord(
                id = "t2",
                createdAtMs = 200L,
                updatedAtMs = 200L,
                status = AnalysisTaskStatus.COMPLETED,
                sourceLabel = "clip1.mp4",
                inputVideoPath = sharedInput.absolutePath,
                outputVideoPath = out2.absolutePath
            )
        )
        store.upsert(
            AnalysisTaskRecord(
                id = "t3_active",
                createdAtMs = 300L,
                updatedAtMs = 300L,
                status = AnalysisTaskStatus.RUNNING,
                sourceLabel = "clip_active.mp4",
                inputVideoPath = activeInput.absolutePath
            )
        )

        // Deleting t1 removes out1, but keeps sharedInput because t2 still references it
        store.deleteTask("t1")
        assertFalse(out1.exists())
        assertTrue(sharedInput.exists())
        assertTrue(out2.exists())

        // Clearing terminal tasks removes t2 (and now sharedInput + out2), while preserving t3_active
        val remaining = store.clearTerminalTasks()
        assertEquals(1, remaining.size)
        assertEquals("t3_active", remaining.single().id)
        assertFalse(out2.exists())
        assertFalse(sharedInput.exists())
        assertTrue(activeInput.exists())
    }

    @Test
    fun retentionLimitPrunesOldestTerminalTasksWithoutTouchingActiveTasks() {
        val baseDir = tempFolder.newFolder("retention_files")
        val store = AnalysisTaskStore(baseDir, maxRetainedTerminalTasks = 2)
        store.loadAndRecoverInterrupted()

        for (i in 1..4) {
            val inp = File(store.inputsDir, "input_$i.mp4").apply { writeText("in$i") }
            val out = File(store.exportsDir, "out_$i.mp4").apply { writeText("out$i") }
            store.upsert(
                AnalysisTaskRecord(
                    id = "done_$i",
                    createdAtMs = i * 100L,
                    updatedAtMs = i * 100L,
                    status = AnalysisTaskStatus.COMPLETED,
                    sourceLabel = "v$i.mp4",
                    inputVideoPath = inp.absolutePath,
                    outputVideoPath = out.absolutePath
                )
            )
        }

        val list = store.listTasks()
        assertEquals(2, list.size)
        assertEquals(listOf("done_4", "done_3"), list.map { it.id })
        assertFalse(File(store.exportsDir, "out_1.mp4").exists())
        assertFalse(File(store.exportsDir, "out_2.mp4").exists())
        assertTrue(File(store.exportsDir, "out_3.mp4").exists())
        assertTrue(File(store.exportsDir, "out_4.mp4").exists())
    }

    @Test
    fun appThemeModeCyclesSystemLightDark() {
        assertEquals(AppThemeMode.LIGHT, AppThemeMode.SYSTEM.next())
        assertEquals(AppThemeMode.DARK, AppThemeMode.LIGHT.next())
        assertEquals(AppThemeMode.SYSTEM, AppThemeMode.DARK.next())
    }
}
