package com.liftlens.app.domain.biomechanics

import com.liftlens.app.domain.model.BodySide
import com.liftlens.app.domain.model.LiftType
import com.liftlens.app.domain.model.PoseLandmarks
import kotlin.math.abs

/**
 * Classifies Squat vs Bench Press vs Deadlift and determines camera side & facing direction
 * purely from 2D pose landmarks (100% offline).
 */
object LiftClassifier {

    data class OrientationInfo(
        val activeSide: BodySide,
        val facingRight: Boolean,
        val isFrontView: Boolean
    )

    fun detectOrientation(poses: List<PoseLandmarks?>, aspectRatio: Float = 0.5625f): OrientationInfo {
        var leftConfSum = 0f
        var rightConfSum = 0f
        var facingRightVotes = 0f
        val shoulderWidthRatios = mutableListOf<Float>()

        for (pose in poses) {
            if (pose == null) continue
            val lScore = (pose.leftShoulder?.confidence ?: 0f) +
                (pose.leftHip?.confidence ?: 0f) +
                (pose.leftKnee?.confidence ?: 0f) +
                (pose.leftAnkle?.confidence ?: 0f)
            val rScore = (pose.rightShoulder?.confidence ?: 0f) +
                (pose.rightHip?.confidence ?: 0f) +
                (pose.rightKnee?.confidence ?: 0f) +
                (pose.rightAnkle?.confidence ?: 0f)

            leftConfSum += lScore
            rightConfSum += rScore

            val ls = pose.leftShoulder
            val rs = pose.rightShoulder
            val lh = pose.leftHip
            val rh = pose.rightHip
            if (ls != null && rs != null && (lh != null || rh != null)) {
                val midSh = com.liftlens.app.domain.model.Point2D((ls.x + rs.x) * 0.5f, (ls.y + rs.y) * 0.5f)
                val midHip = if (lh != null && rh != null) {
                    com.liftlens.app.domain.model.Point2D((lh.x + rh.x) * 0.5f, (lh.y + rh.y) * 0.5f)
                } else {
                    lh ?: rh!!
                }
                val torsoLen = GeometryUtils.distanceNormY(midSh, midHip, aspectRatio)
                val shWidth = abs(ls.x - rs.x) * aspectRatio
                if (torsoLen > 0.04f) {
                    shoulderWidthRatios += shWidth / torsoLen
                }
            }

            val side = if (lScore >= rScore) BodySide.LEFT else BodySide.RIGHT
            val heel = pose.heel(side) ?: pose.ankle(side)
            val toe = pose.footIndex(side)
            if (heel != null && toe != null) {
                val dx = toe.x - heel.x
                if (abs(dx) > 0.01f) {
                    facingRightVotes += if (dx > 0f) 2f else -2f
                }
            }
            val nose = pose.nose
            val shoulder = pose.shoulder(side)
            if (nose != null && shoulder != null) {
                val dx = nose.x - shoulder.x
                if (abs(dx) > 0.015f) {
                    facingRightVotes += if (dx > 0f) 1f else -1f
                }
            }
        }

        val activeSide = if (leftConfSum >= rightConfSum) BodySide.LEFT else BodySide.RIGHT
        val facingRight = facingRightVotes >= 0f
        val medianShRatio = if (shoulderWidthRatios.isNotEmpty()) {
            shoulderWidthRatios.sorted()[shoulderWidthRatios.size / 2]
        } else 0f
        val isFrontView = medianShRatio > 0.34f
        return OrientationInfo(activeSide = activeSide, facingRight = facingRight, isFrontView = isFrontView)
    }

    /**
     * Heuristic offline exercise classifier:
     * 1. Bench Press: torso (shoulder-to-hip) is mostly horizontal throughout the set (> 62° from vertical).
     * 2. Squat vs Deadlift:
     *    - Squat: wrists stay near or above shoulder level (holding bar on back), hips travel deeply vertically.
     *    - Deadlift: wrists hang well BELOW shoulders (near hips/knees/shins), and start below knees/hips.
     */
    fun classifyLift(
        poses: List<PoseLandmarks?>,
        activeSide: BodySide,
        aspectRatio: Float
    ): LiftType {
        val torsoAngles = mutableListOf<Float>()
        val wristBelowShoulderNorm = mutableListOf<Float>()
        val hipYs = mutableListOf<Float>()

        for (pose in poses) {
            if (pose == null) continue
            val shoulder = pose.shoulder(activeSide) ?: pose.leftShoulder ?: pose.rightShoulder
            val hip = pose.hip(activeSide) ?: pose.leftHip ?: pose.rightHip
            val wrist = pose.wrist(activeSide) ?: pose.leftWrist ?: pose.rightWrist

            if (shoulder != null && hip != null) {
                val torsoFromVert = GeometryUtils.angleFromVerticalUpDeg(hip, shoulder, aspectRatio)
                torsoAngles += torsoFromVert
                hipYs += hip.y

                if (wrist != null) {
                    val torsoLen = GeometryUtils.distanceNormY(shoulder, hip, aspectRatio).coerceAtLeast(0.05f)
                    // Positive => wrist is LOWER on screen than shoulder (deadlift)
                    // Near 0 or negative => wrist is near/above shoulder (squat or bench)
                    wristBelowShoulderNorm += (wrist.y - shoulder.y) / torsoLen
                }
            }
        }

        if (torsoAngles.isEmpty()) return LiftType.SQUAT

        val medianTorsoFromVert = torsoAngles.sorted()[torsoAngles.size / 2]
        // Lying on a bench: shoulder-hip segment is nearly horizontal (~75-95 deg from vertical)
        if (medianTorsoFromVert >= 64f) {
            return LiftType.BENCH
        }

        val medianWristBelowShoulder = if (wristBelowShoulderNorm.isNotEmpty()) {
            wristBelowShoulderNorm.sorted()[wristBelowShoulderNorm.size / 2]
        } else {
            0f
        }

        // In deadlift, arms hang straight down: wrist is ~0.85 to 1.6 torso lengths below shoulder
        // In squat, hands hold the bar on the back: wrist is near shoulder height (-0.2 to +0.35 torso lengths)
        return if (medianWristBelowShoulder > 0.52f) {
            LiftType.DEADLIFT
        } else {
            LiftType.SQUAT
        }
    }
}
