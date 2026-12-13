package com.liftlens.app.tools

import com.liftlens.app.domain.biomechanics.PowerliftingAnalyzer
import com.liftlens.app.domain.model.AnalysisConfig
import com.liftlens.app.domain.model.AppLanguage
import com.liftlens.app.domain.model.LiftType
import com.liftlens.app.domain.model.Point2D
import com.liftlens.app.domain.model.PoseLandmarks
import com.liftlens.app.domain.model.RawFrameData
import java.io.File
import java.util.Locale

/**
 * JVM CLI entrypoint used by `tools/preview_video.py` to run the exact production
 * Kotlin PowerliftingAnalyzer locally on Windows/macOS/Linux without an Android device.
 *
 * Args: <inputTraceJson> <outputResultJson> [AUTO|SQUAT|BENCH|DEADLIFT] [EN|DE|RU]
 */
object LocalAnalysisCli {

    @JvmStatic
    fun main(args: Array<String>) {
        require(args.size >= 2) { "Usage: LocalAnalysisCli <trace.json> <out.json> [lift] [lang]" }
        val inputFile = File(args[0])
        val outputFile = File(args[1])
        val lift = args.getOrNull(2)?.let { runCatching { LiftType.valueOf(it.uppercase()) }.getOrNull() } ?: LiftType.AUTO
        val lang = AppLanguage.fromCode(args.getOrNull(3))

        val text = inputFile.readText(Charsets.UTF_8)
        val width = Regex(""""width"\s*:\s*(\d+)""").find(text)!!.groupValues[1].toInt()
        val height = Regex(""""height"\s*:\s*(\d+)""").find(text)!!.groupValues[1].toInt()
        val rawFrames = parseFrames(text)

        val result = PowerliftingAnalyzer.analyze(
            rawFrames = rawFrames,
            videoWidth = width,
            videoHeight = height,
            config = AnalysisConfig(selectedLift = lift, language = lang, strictIpfJudgeMode = true)
        )

        val sb = StringBuilder(rawFrames.size * 260)
        sb.append("{\n")
        sb.append("  \"detectedLift\": \"${result.detectedLift.name}\",\n")
        sb.append("  \"activeSide\": \"${result.activeSide.name}\",\n")
        sb.append("  \"cameraView\": \"${result.cameraView.name}\",\n")
        sb.append("  \"overallVerdict\": \"${result.overallVerdict.name}\",\n")
        sb.append("  \"videoWidth\": ${result.videoWidth},\n")
        sb.append("  \"videoHeight\": ${result.videoHeight},\n")
        sb.append("  \"reportText\": ${jsonStr(result.reportText)},\n")

        sb.append("  \"reps\": [\n")
        result.reps.forEachIndexed { idx, r ->
            sb.append("    {\"repNumber\":${r.repNumber},\"startFrameIdx\":${r.startFrameIdx},\"turnaroundFrameIdx\":${r.turnaroundFrameIdx},\"endFrameIdx\":${r.endFrameIdx},\"verdict\":\"${r.verdict.name}\"}")
            sb.append(if (idx < result.reps.lastIndex) ",\n" else "\n")
        }
        sb.append("  ],\n")

        sb.append("  \"frames\": [\n")
        result.frames.forEachIndexed { idx, f ->
            sb.append("    {")
            sb.append("\"t\":${f.timestampUs},")
            sb.append("\"phase\":\"${f.phase.name}\",")
            sb.append("\"rep\":${f.repNumber ?: "null"},")
            sb.append("\"vel\":${f.velocityMps?.let { fmt(it) } ?: "null"},")
            sb.append("\"pAng\":${f.primaryAngleDeg?.let { fmt(it) } ?: "null"},")
            sb.append("\"sAng\":${f.secondaryAngleDeg?.let { fmt(it) } ?: "null"},")
            sb.append("\"kAng\":${f.kneeAngleDeg?.let { fmt(it) } ?: "null"},")
            sb.append("\"drift\":${fmt(f.barDriftCm)},")
            sb.append("\"verdict\":${f.instantVerdict?.let { "\"${it.name}\"" } ?: "null"},")
            sb.append("\"bar\":${pointJson(f.barPoint)},")
            sb.append("\"pose\":${poseJson(f.pose)}")
            sb.append("}")
            sb.append(if (idx < result.frames.lastIndex) ",\n" else "\n")
        }
        sb.append("  ]\n}\n")

        outputFile.parentFile?.mkdirs()
        outputFile.writeText(sb.toString(), Charsets.UTF_8)
        println(result.reportText)
    }

    private fun parseFrames(text: String): List<RawFrameData> {
        val framesStart = text.indexOf("\"frames\"")
        val arrStart = text.indexOf('[', framesStart)
        val body = text.substring(arrStart + 1, text.lastIndexOf(']'))
        val frames = mutableListOf<RawFrameData>()
        var i = 0
        while (i < body.length) {
            val objStart = body.indexOf('{', i)
            if (objStart < 0) break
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
            frames += RawFrameData(timestampUs = ts, pose = parsePose(chunk))
            i = objEnd + 1
        }
        return frames
    }

    private fun parsePose(chunk: String): PoseLandmarks? {
        if (chunk.contains("\"p\": null") || chunk.contains("\"p\":null")) return null
        fun pt(name: String): Point2D? {
            val m = Regex(""""$name"\s*:\s*\[\s*(-?[\d.]+)\s*,\s*(-?[\d.]+)\s*,\s*(-?[\d.]+)\s*\]""").find(chunk)
                ?: return null
            return Point2D(m.groupValues[1].toFloat(), m.groupValues[2].toFloat(), m.groupValues[3].toFloat())
        }
        return PoseLandmarks(
            nose = pt("nose"),
            leftShoulder = pt("leftShoulder"), rightShoulder = pt("rightShoulder"),
            leftElbow = pt("leftElbow"), rightElbow = pt("rightElbow"),
            leftWrist = pt("leftWrist"), rightWrist = pt("rightWrist"),
            leftHip = pt("leftHip"), rightHip = pt("rightHip"),
            leftKnee = pt("leftKnee"), rightKnee = pt("rightKnee"),
            leftAnkle = pt("leftAnkle"), rightAnkle = pt("rightAnkle"),
            leftHeel = pt("leftHeel"), rightHeel = pt("rightHeel"),
            leftFootIndex = pt("leftFootIndex"), rightFootIndex = pt("rightFootIndex")
        )
    }

    private fun pointJson(p: Point2D?): String =
        if (p == null) "null" else "[${fmt(p.x)},${fmt(p.y)}]"

    private fun poseJson(p: PoseLandmarks?): String {
        if (p == null) return "null"
        val entries = listOf(
            "leftShoulder" to p.leftShoulder, "rightShoulder" to p.rightShoulder,
            "leftElbow" to p.leftElbow, "rightElbow" to p.rightElbow,
            "leftWrist" to p.leftWrist, "rightWrist" to p.rightWrist,
            "leftHip" to p.leftHip, "rightHip" to p.rightHip,
            "leftKnee" to p.leftKnee, "rightKnee" to p.rightKnee,
            "leftAnkle" to p.leftAnkle, "rightAnkle" to p.rightAnkle
        ).filter { it.second != null }
        return entries.joinToString(",", "{", "}") { (k, v) -> "\"$k\":${pointJson(v)}" }
    }

    private fun fmt(v: Float): String = String.format(Locale.US, "%.4f", v)

    private fun jsonStr(s: String): String =
        "\"" + s.replace("\\", "\\\\").replace("\"", "\\\"").replace("\n", "\\n").replace("\r", "") + "\""
}
