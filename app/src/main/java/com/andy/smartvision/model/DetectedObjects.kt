package com.andy.smartvision.model

import android.graphics.RectF

data class FaceTrackItem(
    val trackingId: Int,
    val box: RectF,
    val ageGroup: String? = null, // "Người lớn" | "Trẻ em"
    val gender: String? = null    // "Nam" | "Nữ"
)

data class VehiclePetItem(
    val trackingId: Int,
    val label: String,            // "Ô tô", "Xe máy", "Xe đạp", "Chó", "Mèo"
    val confidence: Float,
    val box: RectF,
    val colorName: String? = null,
    val brandName: String? = null
)

data class PlateBestShot(
    val trackingId: Int,
    val box: RectF,
    val sharpnessScore: Double,
    val ocrText: String,
    val brandName: String,
    val colorName: String,
    val savedPath: String
)

data class FrameStats(
    val personCount: Int = 0,
    val adultCount: Int = 0,
    val childCount: Int = 0,
    val maleCount: Int = 0,
    val femaleCount: Int = 0,
    val vehicleCount: Int = 0,
    val carCount: Int = 0,
    val motorbikeCount: Int = 0,
    val bicycleCount: Int = 0,
    val petCount: Int = 0,
    val plateCount: Int = 0,
    val lineInCount: Int = 0,
    val lineOutCount: Int = 0
)
