package com.liftlens.app.tools

import com.liftlens.app.domain.biomechanics.PowerliftingAnalyzer
import com.liftlens.app.domain.biomechanics.common.BiomechanicsCommon
import com.liftlens.app.domain.localization.JvmXmlTextProvider
import com.liftlens.app.domain.model.AnalysisConfig
import com.liftlens.app.domain.model.AppLanguage
import com.liftlens.app.domain.model.LiftType
import com.liftlens.app.domain.model.Point2D
import com.liftlens.app.domain.model.Point3D
import com.liftlens.app.domain.model.PoseLandmarks
import com.liftlens.app.domain.model.PoseLandmarks3D
import com.liftlens.app.domain.model.RawFrameData
import java.io.File
import java.util.Locale
import kotlin.math.abs

/**
 * JVM CLI entrypoint used by `tools/preview_video.py` to run the exact production
 * Kotlin PowerliftingAnalyzer locally on Windows/macOS/Linux without an Android device.
 * Exports full localized HUD strings from `res/values[-de|-ru]/strings.xml` so desktop
 * previews match the Android OverlayRenderer 1-to-1.
 *
 * Args: <inputTraceJson> <outputResultJson> [AUTO|SQUAT|BENCH|DEADLIFT] [EN|DE|RU]
 */
object LocalAnalysisCli {

    @JvmStatic
    fun main(args: Array<String>) {
        if (args.isNotEmpty() && args[0] == "--batch") {
            require(args.size >= 3) { "Usage: LocalAnalysisCli --batch <traceDir> <summaryOut.json> [lift] [lang]" }
            runBatch(
                traceDir = File(args[1]),
                summaryOut = File(args[2]),
                lift = args.getOrNull(3)?.let { runCatching { LiftType.valueOf(it.uppercase()) }.getOrNull() } ?: LiftType.AUTO,
                lang = AppLanguage.fromCode(args.getOrNull(4))
            )
            return
        }
        require(args.size >= 2) { "Usage: LocalAnalysisCli <trace.json> <out.json> [lift] [lang]" }
        val inputFile = File(args[0])
        val outputFile = File(args[1])
        val lift = args.getOrNull(2)?.let { runCatching { LiftType.valueOf(it.uppercase()) }.getOrNull() } ?: LiftType.AUTO
        val lang = AppLanguage.fromCode(args.getOrNull(3))
        val texts = JvmXmlTextProvider.forLanguage(lang)

        val text = inputFile.readText(Charsets.UTF_8)
        val width = Regex(""""width"\s*:\s*(\d+)""").find(text)!!.groupValues[1].toInt()
        val height = Regex(""""height"\s*:\s*(\d+)""").find(text)!!.groupValues[1].toInt()
        val rawFrames = parseFrames(text)

        val result = PowerliftingAnalyzer.analyze(
            rawFrames = rawFrames,
            videoWidth = width,
            videoHeight = height,
            config = AnalysisConfig(selectedLift = lift, language = lang, strictIpfJudgeMode = true),
            texts = texts
        )

        val liftShortUpper = texts.liftShort(result.detectedLift).uppercase(Locale.getDefault())
        val unitMps = texts.unitMps()

        val sb = StringBuilder(rawFrames.size * 380)
        sb.append("{\n")
        sb.append("  \"detectedLift\": \"${result.detectedLift.name}\",\n")
        sb.append("  \"liftLabel\": ${jsonStr(liftShortUpper)},\n")
        sb.append("  \"unitMps\": ${jsonStr(unitMps)},\n")
        sb.append("  \"activeSide\": \"${result.activeSide.name}\",\n")
        sb.append("  \"cameraView\": \"${result.cameraView.name}\",\n")
        sb.append("  \"overallVerdict\": \"${result.overallVerdict.name}\",\n")
        sb.append("  \"used3DMetrics\": ${result.used3DMetrics},\n")
        sb.append("  \"videoWidth\": ${result.videoWidth},\n")
        sb.append("  \"videoHeight\": ${result.videoHeight},\n")
        sb.append("  \"reportText\": ${jsonStr(result.reportText)},\n")

        sb.append("  \"reps\": [\n")
        result.reps.forEachIndexed { idx, r ->
            val ipf = r.squatIpfSurfaceDepthCm?.let { fmt(it) } ?: "null"
            val hs = r.squatHipShiftCm?.let { fmt(it) } ?: "null"
            sb.append("    {\"repNumber\":${r.repNumber},\"startFrameIdx\":${r.startFrameIdx},\"turnaroundFrameIdx\":${r.turnaroundFrameIdx},\"endFrameIdx\":${r.endFrameIdx},\"verdict\":\"${r.verdict.name}\",\"squatIpfSurfaceDepthCm\":$ipf,\"squatHipShiftCm\":$hs,\"used3D\":${r.used3DMetrics}}")
            sb.append(if (idx < result.reps.lastIndex) ",\n" else "\n")
        }
        sb.append("  ],\n")

        sb.append("  \"frames\": [\n")
        result.frames.forEachIndexed { idx, f ->
            val phaseText = texts.phaseLabel(f.phase)
            val hudRepLine = if (f.repNumber != null) {
                texts.get("hud_rep_active", f.repNumber, result.reps.size, phaseText)
            } else {
                texts.get("hud_rep_idle", result.reps.size, phaseText)
            }
            val driftFormatted = String.format(Locale.US, "%+.1f", f.barDriftCm)
            val hudDriftLine = texts.get("hud_drift_line", driftFormatted)
            val hudBottomLine = when (result.detectedLift) {
                LiftType.SQUAT, LiftType.AUTO -> {
                    val d = f.primaryAngleDeg?.let { BiomechanicsCommon.formatSignedDeg(it) } ?: "—"
                    val t = f.secondaryAngleDeg?.let { "${it.toInt()}°" } ?: "—"
                    val k = f.kneeAngleDeg?.let { "${it.toInt()}°" } ?: "—"
                    texts.get("hud_bottom_squat", d, t, k)
                }
                LiftType.BENCH -> {
                    val e = f.primaryAngleDeg?.let { "${it.toInt()}°" } ?: "—"
                    val fa = f.secondaryAngleDeg?.let { "${it.toInt()}°" } ?: "—"
                    val v = f.velocityMps?.let { String.format(Locale.US, "%.2f %s", abs(it), unitMps) } ?: "—"
                    texts.get("hud_bottom_bench", e, fa, v)
                }
                LiftType.DEADLIFT -> {
                    val b = f.primaryAngleDeg?.let { "${it.toInt()}°" } ?: "—"
                    val h = f.secondaryAngleDeg?.let { "${it.toInt()}°" } ?: "—"
                    val k = f.kneeAngleDeg?.let { "${it.toInt()}°" } ?: "—"
                    texts.get("hud_bottom_deadlift", b, h, k)
                }
            }
            val verdictBadge = f.instantVerdict?.let { texts.verdictHudBadge(it) }

            sb.append("    {")
            sb.append("\"t\":${f.timestampUs},")
            sb.append("\"phase\":\"${f.phase.name}\",")
            sb.append("\"rep\":${f.repNumber ?: "null"},")
            sb.append("\"vel\":${f.velocityMps?.let { fmt(it) } ?: "null"},")
            sb.append("\"pAng\":${f.primaryAngleDeg?.let { fmt(it) } ?: "null"},")
            sb.append("\"sAng\":${f.secondaryAngleDeg?.let { fmt(it) } ?: "null"},")
            sb.append("\"kAng\":${f.kneeAngleDeg?.let { fmt(it) } ?: "null"},")
            sb.append("\"ipfCm\":${f.ipfSurfaceDepthCm?.let { fmt(it) } ?: "null"},")
            sb.append("\"drift\":${fmt(f.barDriftCm)},")
            sb.append("\"verdict\":${f.instantVerdict?.let { "\"${it.name}\"" } ?: "null"},")
            sb.append("\"verdictBadge\":${verdictBadge?.let { jsonStr(it) } ?: "null"},")
            sb.append("\"hudRep\":${jsonStr(hudRepLine)},")
            sb.append("\"hudDrift\":${jsonStr(hudDriftLine)},")
            sb.append("\"hudBottom\":${jsonStr(hudBottomLine)},")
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

    private fun runBatch(
        traceDir: File,
        summaryOut: File,
        lift: LiftType,
        lang: AppLanguage
    ) {
        val texts = JvmXmlTextProvider.forLanguage(lang)
        val files = traceDir.listFiles { f -> f.isFile && f.name.endsWith(".json") }
            ?.sortedBy { it.name }
            ?: emptyList()
        val sb = StringBuilder(files.size * 1024)
        sb.append("[\n")
        files.forEachIndexed { fIdx, file ->
            val text = file.readText(Charsets.UTF_8)
            val width = Regex(""""width"\s*:\s*(\d+)""").find(text)!!.groupValues[1].toInt()
            val height = Regex(""""height"\s*:\s*(\d+)""").find(text)!!.groupValues[1].toInt()
            val rawFrames = parseFrames(text)
            val rawPlateCount = rawFrames.count { it.refinedBarPoint != null && it.barConfidence >= 0.45f }

            val result = PowerliftingAnalyzer.analyze(
                rawFrames = rawFrames,
                videoWidth = width,
                videoHeight = height,
                config = AnalysisConfig(selectedLift = lift, language = lang, strictIpfJudgeMode = true),
                texts = texts
            )

            var barValid = 0
            var minBx = Float.POSITIVE_INFINITY
            var maxBx = Float.NEGATIVE_INFINITY
            var maxStepX = 0f
            var prevBx: Float? = null
            for (fr in result.frames) {
                val bp = fr.barPoint
                if (bp != null) {
                    barValid++
                    if (bp.x < minBx) minBx = bp.x
                    if (bp.x > maxBx) maxBx = bp.x
                    if (prevBx != null) {
                        val dx = abs(bp.x - prevBx)
                        if (dx > maxStepX) maxStepX = dx
                    }
                    prevBx = bp.x
                }
            }
            val barSpanX = if (minBx.isFinite() && maxBx.isFinite()) maxBx - minBx else 0f

            fun optFmt(v: Float?): String = v?.let { fmt(it) } ?: "null"
            sb.append("  {\n")
            sb.append("    \"file\": ${jsonStr(file.name)},\n")
            sb.append("    \"width\": $width, \"height\": $height, \"frames\": ${rawFrames.size}, \"durationSec\": ${fmt(result.durationSec)},\n")
            sb.append("    \"detectedLift\": \"${result.detectedLift.name}\", \"cameraView\": \"${result.cameraView.name}\", \"activeSide\": \"${result.activeSide.name}\", \"facingRight\": ${result.facingRight},\n")
            sb.append("    \"cmPerNormY\": ${fmt(result.cmPerNormY)}, \"overallVerdict\": \"${result.overallVerdict.name}\", \"repCount\": ${result.reps.size},\n")
            sb.append("    \"rawPlateCount\": $rawPlateCount, \"barValidCount\": $barValid, \"barSpanX\": ${fmt(barSpanX)}, \"maxBarStepX\": ${fmt(maxStepX)},\n")
            sb.append("    \"reps\": [")
            result.reps.forEachIndexed { rIdx, r ->
                val issuesJson = r.issues.joinToString(",") { jsonStr(it) }
                sb.append("{")
                sb.append("\"n\":${r.repNumber},\"t0\":${fmt(r.startTimeSec)},\"t1\":${fmt(r.endTimeSec)},")
                sb.append("\"romCm\":${fmt(r.romCm)},\"pause\":${fmt(r.pauseDurationSec)},\"vel\":${optFmt(r.meanConcentricVelocityMps)},")
                sb.append("\"driftCm\":${fmt(r.totalHorizontalDriftCm)},\"verdict\":\"${r.verdict.name}\",")
                sb.append("\"sqDepth\":${optFmt(r.squatDepthDeg)},\"sqIpfCm\":${optFmt(r.squatIpfSurfaceDepthCm)},\"sqHipShift\":${optFmt(r.squatHipShiftCm)},")
                sb.append("\"bnLock\":${optFmt(r.lockoutElbowAngleDeg)},\"bnFaDev\":${optFmt(r.forearmDeviationDeg)},")
                sb.append("\"dlHip\":${optFmt(r.lockoutHipAngleDeg)},\"dlKnee\":${optFmt(r.lockoutKneeAngleDeg)},")
                sb.append("\"issues\":[$issuesJson]")
                sb.append("}")
                if (rIdx < result.reps.lastIndex) sb.append(",")
            }
            sb.append("]\n  }")
            sb.append(if (fIdx < files.lastIndex) ",\n" else "\n")

            val firstIssues = result.reps.flatMap { it.issues }.distinct().take(2).joinToString(" | ")
            println(
                String.format(
                    Locale.US,
                    "%-34s | %-8s %-10s | reps=%2d | %-17s | cmY=%5.1f | bar=%3d/%3d dX=%.2f jmp=%.2f | %s",
                    file.name.take(34),
                    result.detectedLift.name,
                    result.cameraView.name,
                    result.reps.size,
                    result.overallVerdict.name,
                    result.cmPerNormY,
                    barValid,
                    rawFrames.size,
                    barSpanX,
                    maxStepX,
                    firstIssues
                )
            )
        }
        sb.append("]\n")
        summaryOut.parentFile?.mkdirs()
        summaryOut.writeText(sb.toString(), Charsets.UTF_8)
        println("Batch analyzed ${files.size} traces -> ${summaryOut.absolutePath}")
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
            val barMatch = Regex(""""bar"\s*:\s*\[\s*(-?[\d.]+)\s*,\s*(-?[\d.]+)\s*,\s*(-?[\d.]+)\s*\]""").find(chunk)
            val barPt = barMatch?.let {
                Point2D(it.groupValues[1].toFloat(), it.groupValues[2].toFloat(), it.groupValues[3].toFloat())
            }
            val barConf = barPt?.confidence ?: 0f
            frames += RawFrameData(
                timestampUs = ts,
                pose = parsePose(extractObject(chunk, "p")),
                refinedBarPoint = barPt,
                pose3d = parsePose3D(extractObject(chunk, "p3d")),
                barConfidence = barConf
            )
            i = objEnd + 1
        }
        return frames
    }

    private fun extractObject(chunk: String, key: String): String? {
        val m = Regex(""""$key"\s*:\s*""").find(chunk) ?: return null
        val start = m.range.last + 1
        if (start >= chunk.length || chunk[start] != '{') return null
        var depth = 0
        var end = start
        while (end < chunk.length) {
            val ch = chunk[end]
            if (ch == '{') depth++
            else if (ch == '}') {
                depth--
                if (depth == 0) return chunk.substring(start, end + 1)
            }
            end++
        }
        return null
    }

    private fun parsePose(obj: String?): PoseLandmarks? {
        if (obj == null) return null
        fun pt(name: String): Point2D? {
            val m = Regex(""""$name"\s*:\s*\[\s*(-?[\d.]+)\s*,\s*(-?[\d.]+)\s*,\s*(-?[\d.]+)\s*\]""").find(obj)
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
            leftFootIndex = pt("leftFootIndex"), rightFootIndex = pt("rightFootIndex"),
            leftThighCrease = pt("leftThighCrease"), rightThighCrease = pt("rightThighCrease"),
            leftPatellaTop = pt("leftPatellaTop"), rightPatellaTop = pt("rightPatellaTop")
        )
    }

    private fun parsePose3D(obj: String?): PoseLandmarks3D? {
        if (obj == null) return null
        fun pt3(name: String): Point3D? {
            val m = Regex(""""$name"\s*:\s*\[\s*(-?[\d.]+)\s*,\s*(-?[\d.]+)\s*,\s*(-?[\d.]+)\s*,\s*(-?[\d.]+)\s*\]""").find(obj)
                ?: return null
            return Point3D(
                xMm = m.groupValues[1].toFloat(),
                yMm = m.groupValues[2].toFloat(),
                zMm = m.groupValues[3].toFloat(),
                uncMm = m.groupValues[4].toFloat()
            )
        }
        return PoseLandmarks3D(
            nose = pt3("nose"),
            leftShoulder = pt3("leftShoulder"), rightShoulder = pt3("rightShoulder"),
            leftElbow = pt3("leftElbow"), rightElbow = pt3("rightElbow"),
            leftWrist = pt3("leftWrist"), rightWrist = pt3("rightWrist"),
            leftHip = pt3("leftHip"), rightHip = pt3("rightHip"),
            leftKnee = pt3("leftKnee"), rightKnee = pt3("rightKnee"),
            leftAnkle = pt3("leftAnkle"), rightAnkle = pt3("rightAnkle"),
            leftHeel = pt3("leftHeel"), rightHeel = pt3("rightHeel"),
            leftFootIndex = pt3("leftFootIndex"), rightFootIndex = pt3("rightFootIndex"),
            leftThighCrease = pt3("leftThighCrease"), rightThighCrease = pt3("rightThighCrease"),
            leftPatellaTop = pt3("leftPatellaTop"), rightPatellaTop = pt3("rightPatellaTop")
        )
    }

    private fun pointJson(p: Point2D?): String =
        if (p == null) "null" else "[${fmt(p.x)},${fmt(p.y)}]"

    private fun poseJson(p: PoseLandmarks?): String {
        if (p == null) return "null"
        val entries = listOfNotNull(
            p.leftShoulder?.let { "\"leftShoulder\":${pointJson(it)}" },
            p.rightShoulder?.let { "\"rightShoulder\":${pointJson(it)}" },
            p.leftElbow?.let { "\"leftElbow\":${pointJson(it)}" },
            p.rightElbow?.let { "\"rightElbow\":${pointJson(it)}" },
            p.leftWrist?.let { "\"leftWrist\":${pointJson(it)}" },
            p.rightWrist?.let { "\"rightWrist\":${pointJson(it)}" },
            p.leftHip?.let { "\"leftHip\":${pointJson(it)}" },
            p.rightHip?.let { "\"rightHip\":${pointJson(it)}" },
            p.leftKnee?.let { "\"leftKnee\":${pointJson(it)}" },
            p.rightKnee?.let { "\"rightKnee\":${pointJson(it)}" },
            p.leftAnkle?.let { "\"leftAnkle\":${pointJson(it)}" },
            p.rightAnkle?.let { "\"rightAnkle\":${pointJson(it)}" },
            p.leftHeel?.let { "\"leftHeel\":${pointJson(it)}" },
            p.rightHeel?.let { "\"rightHeel\":${pointJson(it)}" },
            p.leftFootIndex?.let { "\"leftFootIndex\":${pointJson(it)}" },
            p.rightFootIndex?.let { "\"rightFootIndex\":${pointJson(it)}" },
            p.leftThighCrease?.let { "\"leftThighCrease\":${pointJson(it)}" },
            p.rightThighCrease?.let { "\"rightThighCrease\":${pointJson(it)}" },
            p.leftPatellaTop?.let { "\"leftPatellaTop\":${pointJson(it)}" },
            p.rightPatellaTop?.let { "\"rightPatellaTop\":${pointJson(it)}" }
        )
        return "{${entries.joinToString(",")}}"
    }

    private fun fmt(v: Float): String = String.format(Locale.US, "%.4f", v)

    private fun jsonStr(s: String): String =
        "\"" + s.replace("\\", "\\\\").replace("\"", "\\\"").replace("\n", "\\n").replace("\r", "") + "\""
}
