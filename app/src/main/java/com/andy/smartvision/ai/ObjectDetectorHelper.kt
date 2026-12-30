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
    private val carBrandClassifier = CarBrandClassifier(context)

    init {
        try {
            val baseOptions = BaseOptions.builder()
                .setModelAssetPath("models/efficientdet_lite0.tflite")
                .build()

            // Đặt ngưỡng toàn cục thấp nhất (0.30f) rồi lọc ngưỡng riêng cho từng lớp bên dưới
            val options = ObjectDetector.ObjectDetectorOptions.builder()
                .setBaseOptions(baseOptions)
                .setScoreThreshold(0.30f)
                .setMaxResults(40)
                .setRunningMode(RunningMode.IMAGE)
                .build()

            detector = ObjectDetector.createFromOptions(context, options)
        } catch (_: Exception) {
            detector = null
        }
    }

    fun detect(
        bitmap: Bitmap,
        detectColor: Boolean,
        includePersons: Boolean = true,
        includeVehicles: Boolean = true
    ): List<VehiclePetItem> {
        val det = detector ?: return emptyList()
        if (!includePersons && !includeVehicles) return emptyList()

        val mpImage = BitmapImageBuilder(bitmap).build()
        val result = det.detect(mpImage) ?: return emptyList()

        val items = mutableListOf<VehiclePetItem>()
        var nextPersonId = 1
        var nextVehicleId = 1

        result.detections().forEach { detection ->
            val category = detection.categories().firstOrNull() ?: return@forEach
            val rawLabel = category.categoryName().lowercase()
            val score = category.score()
            val box = detection.boundingBox()

            val mappedLabel = when (rawLabel) {
                "person" -> if (includePersons && score >= 0.30f) "Người" else return@forEach
                "car", "bus", "truck" -> if (includeVehicles && score >= 0.35f) "Ô tô" else return@forEach
                "motorcycle" -> if (includeVehicles && score >= 0.32f) "Xe máy" else return@forEach
                "bicycle" -> if (includeVehicles && score >= 0.35f) "Xe đạp" else return@forEach
                else -> return@forEach
            }

            if (mappedLabel == "Người") {
                // Không chạy ColorDetector / CarBrandClassifier cho "Người"
                items.add(
                    VehiclePetItem(
                        trackingId = nextPersonId++,
                        label = mappedLabel,
                        confidence = score,
                        box = box,
                        colorName = null,
                        brandName = null
                    )
                )
            } else {
                val rect = Rect(box.left.toInt(), box.top.toInt(), box.right.toInt(), box.bottom.toInt())
                val colorName = if (mappedLabel == "Ô tô" && detectColor) {
                    ColorDetector.detectVehicleColor(bitmap, rect)
                } else null
                val brandName = if (mappedLabel == "Ô tô") {
                    carBrandClassifier.classify(bitmap, rect)
                } else null

                items.add(
                    VehiclePetItem(
                        trackingId = nextVehicleId++,
                        label = mappedLabel,
                        confidence = score,
                        box = box,
                        colorName = colorName,
                        brandName = brandName
                    )
                )
            }
        }
        return items
    }

    fun close() {
        detector?.close()
        detector = null
        carBrandClassifier.close()
    }
}
