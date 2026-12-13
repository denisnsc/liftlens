package com.liftlens.app.domain.biomechanics

import com.liftlens.app.domain.model.AnalysisConfig
import com.liftlens.app.domain.model.LiftType
import com.liftlens.app.domain.model.Point2D
import com.liftlens.app.domain.model.PoseLandmarks
import com.liftlens.app.domain.model.RawFrameData
import com.liftlens.app.domain.model.SetAnalysisResult
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

/**
 * Validates our exact production Kotlin biomechanics engine against real BlazePose traces
 * extracted from actual powerlifting videos (Squat side/front, Bench side/front, Deadlift side).
 */
class RealVideoValidationTest {

    private data class TraceFile(
        val width: Int,
        val height: Int,
        val frames: List<RawFrameData>
    )

    @Test
    fun validateRealVideos() {
        val cases = listOf(
            Triple("squat_side.json", LiftType.SQUAT, "Squat Side"),
            Triple("squat_front.json", LiftType.SQUAT, "Squat Front"),
            Triple("bad01_squat_3q.json", LiftType.SQUAT, "Bad01 Ivan 3/4 Squat"),
            Triple("bench_front.json", LiftType.BENCH, "Bench Front"),
            Triple("bench_side.json", LiftType.BENCH, "Bench Side"),
            Triple("bad01_bench_spotter.json", LiftType.BENCH, "Bad01 Bench With Spotter"),
            Triple("deadlift_side.json", LiftType.DEADLIFT, "Deadlift Side")
        )

        val failures = mutableListOf<String>()
        for ((fileName, expectedLift, label) in cases) {
            val trace = loadTrace(fileName)
            val autoRes = PowerliftingAnalyzer.analyze(
                rawFrames = trace.frames,
                videoWidth = trace.width,
                videoHeight = trace.height,
                config = AnalysisConfig(selectedLift = LiftType.AUTO, strictIpfJudgeMode = true)
            )
            val forcedRes = PowerliftingAnalyzer.analyze(
                rawFrames = trace.frames,
                videoWidth = trace.width,
                videoHeight = trace.height,
                config = AnalysisConfig(selectedLift = expectedLift, strictIpfJudgeMode = true)
            )

            println("==========================================")
            println("CASE: $label ($fileName) | ${trace.width}x${trace.height} | frames=${trace.frames.size}")
            println("AUTO-DETECTED: ${autoRes.detectedLift} (expected $expectedLift) | view=${autoRes.cameraView} activeSide=${autoRes.activeSide} facingRight=${autoRes.facingRight}")
            println("AUTO REPS: ${autoRes.reps.size} | FORCED REPS: ${forcedRes.reps.size}")
            println("--- FORCED REPORT ---")
            println(forcedRes.reportText)
            println("==========================================")

            if (autoRes.detectedLift != expectedLift) {
                failures += "Auto-classification failed for $label: expected $expectedLift got ${autoRes.detectedLift}"
            }
            if (forcedRes.reps.isEmpty() && fileName != "bench_side.json") {
                failures += "Expected at least 1 rep for $label, got 0"
            }
            if (fileName == "bad01_bench_spotter.json" && forcedRes.reps.size != 1) {
                failures += "Expected exactly 1 rep for $label, got ${forcedRes.reps.size}"
            }
        }
        assertTrue(failures.joinToString("\n"), failures.isEmpty())
    }

    private fun loadTrace(fileName: String): TraceFile {
        val stream = requireNotNull(javaClass.classLoader?.getResourceAsStream("real_traces/$fileName")) {
            "Missing test resource real_traces/$fileName"
        }
        val text = stream.bufferedReader().use { it.readText() }

        val width = Regex(""""width"\s*:\s*(\d+)""").find(text)!!.groupValues[1].toInt()
        val height = Regex(""""height"\s*:\s*(\d+)""").find(text)!!.groupValues[1].toInt()

        val framesStart = text.indexOf("\"frames\"")
        val arrStart = text.indexOf('[', framesStart)
        val body = text.substring(arrStart + 1, text.lastIndexOf(']'))

        val frames = mutableListOf<RawFrameData>()
        var i = 0
        while (i < body.length) {
            val objStart = body.indexOf('{', i)
            if (objStart < 0) break
            // Find matching closing brace for frame object
            var depth = 0
            var objEnd = objStart
            while (objEnd < body.length) {
                val ch = body[objEnd]
                if (ch == '{') depth++
                else if (ch == '}') {
                    depth--
                    if (depth == 0) break
                }
                objEnd++
            }
            val chunk = body.substring(objStart, objEnd + 1)
            val ts = Regex(""""t"\s*:\s*(\d+)""").find(chunk)!!.groupValues[1].toLong()
            val pose = parsePose(chunk)
            frames += RawFrameData(timestampUs = ts, pose = pose)
            i = objEnd + 1
        }
        return TraceFile(width, height, frames)
    }

    private fun parsePose(chunk: String): PoseLandmarks? {
        if (chunk.contains("\"p\": null") || chunk.contains("\"p\":null")) return null
        fun pt(name: String): Point2D? {
            val m = Regex(""""$name"\s*:\s*\[\s*(-?[\d.]+)\s*,\s*(-?[\d.]+)\s*,\s*(-?[\d.]+)\s*\]""").find(chunk)
                ?: return null
            return Point2D(
                x = m.groupValues[1].toFloat(),
                y = m.groupValues[2].toFloat(),
                confidence = m.groupValues[3].toFloat()
            )
        }
        return PoseLandmarks(
            nose = pt("nose"),
            leftShoulder = pt("leftShoulder"),
            rightShoulder = pt("rightShoulder"),
            leftElbow = pt("leftElbow"),
            rightElbow = pt("rightElbow"),
            leftWrist = pt("leftWrist"),
            rightWrist = pt("rightWrist"),
            leftHip = pt("leftHip"),
            rightHip = pt("rightHip"),
            leftKnee = pt("leftKnee"),
            rightKnee = pt("rightKnee"),
            leftAnkle = pt("leftAnkle"),
            rightAnkle = pt("rightAnkle"),
            leftHeel = pt("leftHeel"),
            rightHeel = pt("rightHeel"),
            leftFootIndex = pt("leftFootIndex"),
            rightFootIndex = pt("rightFootIndex")
        )
    }
}
