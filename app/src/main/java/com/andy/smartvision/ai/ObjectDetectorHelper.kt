package com.andy.smartvision.ai

import android.content.Context
import android.graphics.Bitmap
import android.graphics.Rect
import com.andy.smartvision.model.VehiclePetItem
import com.google.mediapipe.framework.image.BitmapImageBuilder
import com.google.mediapipe.tasks.core.BaseOptions
import com.google.mediapipe.tasks.vision.core.RunningMode
import com.google.mediapipe.tasks.vision.objectdetector.ObjectDetector

class ObjectDetectorHelper(context: Context) {
    private var detector: ObjectDetector? = null

    init {
        try {
            val baseOptions = BaseOptions.builder()
                .setModelAssetPath("models/efficientdet_lite0.tflite")
                .build()

            val options = ObjectDetector.ObjectDetectorOptions.builder()
                .setBaseOptions(baseOptions)
                .setScoreThreshold(0.35f)
                .setMaxResults(25)
                .setRunningMode(RunningMode.IMAGE)
                .build()

            detector = ObjectDetector.createFromOptions(context, options)
        } catch (_: Exception) {
            detector = null
        }
    }

    fun detect(bitmap: Bitmap, detectColor: Boolean): List<VehiclePetItem> {
        val det = detector ?: return emptyList()
        val mpImage = BitmapImageBuilder(bitmap).build()
        val result = det.detect(mpImage) ?: return emptyList()

        val items = mutableListOf<VehiclePetItem>()
        result.detections().forEachIndexed { idx, detection ->
            val category = detection.categories().firstOrNull() ?: return@forEachIndexed
            val rawLabel = category.categoryName().lowercase()
            val mappedLabel = when (rawLabel) {
                "car", "bus", "truck" -> "Ô tô"
                "motorcycle" -> "Xe máy"
                "bicycle" -> "Xe đạp"
                "dog" -> "Chó"
                "cat" -> "Mèo"
                "person" -> "Người"
                else -> return@forEachIndexed
            }

            val box = detection.boundingBox()
            val colorName = if (detectColor && mappedLabel in listOf("Ô tô", "Xe máy", "Xe đạp")) {
                ColorDetector.detectVehicleColor(
                    bitmap,
                    Rect(box.left.toInt(), box.top.toInt(), box.right.toInt(), box.bottom.toInt())
                )
            } else null

            items.add(
                VehiclePetItem(
                    trackingId = idx + 1,
                    label = mappedLabel,
                    confidence = category.score(),
                    box = box,
                    colorName = colorName
                )
            )
        }
        return items
    }

    fun close() {
        detector?.close()
    }
}
