package com.liftlens.app.domain.biomechanics

import com.liftlens.app.domain.model.BodySide
import com.liftlens.app.domain.model.CameraView
import com.liftlens.app.domain.model.LiftType
import com.liftlens.app.domain.model.Point2D
import com.liftlens.app.domain.model.PoseLandmarks
import kotlin.math.abs

/**
 * Classifies Squat vs Bench Press vs Deadlift, determines camera side, facing direction,
 * and distinguishes PROFILE vs OBLIQUE_3Q vs FRONT views purely from 2D pose landmarks.
 */
object LiftClassifier {

    data class OrientationInfo(
        val activeSide: BodySide,
        val facingRight: Boolean,
        val cameraView: CameraView
    ) {
        val isFrontView: Boolean get() = cameraView == CameraView.FRONT
    }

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
                val midSh = Point2D((ls.x + rs.x) * 0.5f, (ls.y + rs.y) * 0.5f)
                val midHip = if (lh != null && rh != null) {
                    Point2D((lh.x + rh.x) * 0.5f, (lh.y + rh.y) * 0.5f)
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

        val cameraView = when {
            medianShRatio >= 0.60f -> CameraView.FRONT
            medianShRatio >= 0.30f -> CameraView.OBLIQUE_3Q
            else -> CameraView.PROFILE
        }
        return OrientationInfo(activeSide = activeSide, facingRight = facingRight, cameraView = cameraView)
    }

    fun classifyLift(
        poses: List<PoseLandmarks?>,
        activeSide: BodySide,
        aspectRatio: Float
    ): LiftType {
        val torsoAngles = mutableListOf<Float>()
        val wristBelowShoulderNorm = mutableListOf<Float>()

        for (pose in poses) {
            if (pose == null) continue
            val shoulder = pose.shoulder(activeSide) ?: pose.leftShoulder ?: pose.rightShoulder
            val hip = pose.hip(activeSide) ?: pose.leftHip ?: pose.rightHip
            val wrist = pose.wrist(activeSide) ?: pose.leftWrist ?: pose.rightWrist

            if (shoulder != null && hip != null) {
                val torsoFromVert = GeometryUtils.angleFromVerticalUpDeg(hip, shoulder, aspectRatio)
                torsoAngles += torsoFromVert

                if (wrist != null) {
                    val torsoLen = GeometryUtils.distanceNormY(shoulder, hip, aspectRatio).coerceAtLeast(0.05f)
                    wristBelowShoulderNorm += (wrist.y - shoulder.y) / torsoLen
                }
            }
        }

        if (torsoAngles.isEmpty()) return LiftType.SQUAT

        val medianTorsoFromVert = torsoAngles.sorted()[torsoAngles.size / 2]
        if (medianTorsoFromVert >= 64f) {
            return LiftType.BENCH
        }

        val medianWristBelowShoulder = if (wristBelowShoulderNorm.isNotEmpty()) {
            wristBelowShoulderNorm.sorted()[wristBelowShoulderNorm.size / 2]
        } else {
            0f
        }

        return if (medianWristBelowShoulder > 0.52f) {
            LiftType.DEADLIFT
        } else {
            LiftType.SQUAT
        }
    }
}
