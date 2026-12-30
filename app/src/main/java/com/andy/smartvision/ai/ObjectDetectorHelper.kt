package com.andy.smartvision.ai

import android.content.Context
import android.graphics.Bitmap
import android.graphics.Rect
import android.graphics.RectF
import com.andy.smartvision.model.VehiclePetItem
import com.google.mediapipe.framework.image.BitmapImageBuilder
import com.google.mediapipe.tasks.core.BaseOptions
import com.google.mediapipe.tasks.vision.core.RunningMode
import com.google.mediapipe.tasks.vision.objectdetector.ObjectDetector

class ObjectDetectorHelper(context: Context) {
    private var detector: ObjectDetector? = null
    private val carBrandClassifier = CarBrandClassifier(context)

    private data class RawDetection(
        val label: String,
        val score: Float,
        val box: RectF
    )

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

        val minPersonTwoWheelerH = maxOf(bitmap.height * 0.05f, 40f)
        val minCarH = maxOf(bitmap.height * 0.045f, 45f)

        val candidates = mutableListOf<RawDetection>()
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

            // Lọc bỏ vật thể quá xa theo tỷ lệ chiều cao ảnh
            val minH = if (mappedLabel == "Ô tô") minCarH else minPersonTwoWheelerH
            if (box.height() < minH) return@forEach

            candidates.add(RawDetection(mappedLabel, score, RectF(box)))
        }

        // Lọc trùng khung (NMS) riêng từng lớp với IoU > 0.50f
        val filtered = applyPerClassNms(candidates, iouThreshold = 0.50f)

        val items = mutableListOf<VehiclePetItem>()
        var nextPersonId = 1
        var nextVehicleId = 1

        filtered.forEach { d ->
            if (d.label == "Người") {
                items.add(
                    VehiclePetItem(
                        trackingId = nextPersonId++,
                        label = d.label,
                        confidence = d.score,
                        box = d.box,
                        colorName = null,
                        brandName = null
                    )
                )
            } else {
                val rect = Rect(
                    d.box.left.toInt().coerceIn(0, bitmap.width - 1),
                    d.box.top.toInt().coerceIn(0, bitmap.height - 1),
                    d.box.right.toInt().coerceIn(1, bitmap.width),
                    d.box.bottom.toInt().coerceIn(1, bitmap.height)
                )
                val colorName = if (d.label == "Ô tô" && detectColor) {
                    ColorDetector.detectVehicleColor(bitmap, rect)
                } else null
                val brandName = if (d.label == "Ô tô") {
                    carBrandClassifier.classify(bitmap, rect)
                } else null

                items.add(
                    VehiclePetItem(
                        trackingId = nextVehicleId++,
                        label = d.label,
                        confidence = d.score,
                        box = d.box,
                        colorName = colorName,
                        brandName = brandName
                    )
                )
            }
        }
        return items
    }

    private fun applyPerClassNms(
        detections: List<RawDetection>,
        iouThreshold: Float
    ): List<RawDetection> {
        val output = mutableListOf<RawDetection>()
        detections.groupBy { it.label }.values.forEach { group ->
            val sorted = group.sortedByDescending { it.score }
            val kept = mutableListOf<RawDetection>()
            for (cand in sorted) {
                val overlaps = kept.any { computeIoU(it.box, cand.box) > iouThreshold }
                if (!overlaps) kept.add(cand)
            }
            output.addAll(kept)
        }
        return output
    }

    private fun computeIoU(a: RectF, b: RectF): Float {
        val left = maxOf(a.left, b.left)
        val top = maxOf(a.top, b.top)
        val right = minOf(a.right, b.right)
        val bottom = minOf(a.bottom, b.bottom)
        val interW = (right - left).coerceAtLeast(0f)
        val interH = (bottom - top).coerceAtLeast(0f)
        val inter = interW * interH
        val union = (a.width() * a.height()) + (b.width() * b.height()) - inter
        return if (union > 0f) inter / union else 0f
    }

    fun close() {
        detector?.close()
        detector = null
        carBrandClassifier.close()
    }
}
