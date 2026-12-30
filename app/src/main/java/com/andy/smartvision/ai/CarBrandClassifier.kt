package com.andy.smartvision.ai

import android.content.Context
import android.graphics.Bitmap
import android.graphics.Rect
import com.google.mediapipe.framework.image.BitmapImageBuilder
import com.google.mediapipe.tasks.core.BaseOptions
import com.google.mediapipe.tasks.vision.core.RunningMode
import com.google.mediapipe.tasks.vision.imageclassifier.ImageClassifier

class CarBrandClassifier(context: Context) {
    private var classifier: ImageClassifier? = null
    private val labels: List<String>

    init {
        labels = loadLabels(context)
        classifier = try {
            // Kiểm tra model tồn tại trong assets/models trước khi nạp
            val exists = context.assets.list("models")?.contains(MODEL_FILE_NAME) == true
            if (!exists) {
                null
            } else {
                val baseOptions = BaseOptions.builder()
                    .setModelAssetPath("models/$MODEL_FILE_NAME")
                    .build()

                val options = ImageClassifier.ImageClassifierOptions.builder()
                    .setBaseOptions(baseOptions)
                    .setRunningMode(RunningMode.IMAGE)
                    .setMaxResults(1)
                    .setScoreThreshold(MIN_CONFIDENCE)
                    .build()

                ImageClassifier.createFromOptions(context, options)
            }
        } catch (_: Exception) {
            null
        }
    }

    fun classify(frame: Bitmap, box: Rect): String? {
        val clf = classifier ?: return null
        val crop = cropSafe(frame, box) ?: return null
        return try {
            val mpImage = BitmapImageBuilder(crop).build()
            val result = clf.classify(mpImage) ?: return null
            val topCategory = result.classificationResult()
                .classifications()
                .firstOrNull()
                ?.categories()
                ?.firstOrNull() ?: return null

            if (topCategory.score() < MIN_CONFIDENCE) return null

            val fromMetadata = topCategory.categoryName().orEmpty().trim()
            if (fromMetadata.isNotEmpty()) {
                fromMetadata
            } else {
                val idx = topCategory.index()
                labels.getOrNull(idx)?.takeIf { it.isNotBlank() }
            }
        } catch (_: Exception) {
            null
        } finally {
            if (crop !== frame && !crop.isRecycled) {
                crop.recycle()
            }
        }
    }

    private fun cropSafe(src: Bitmap, box: Rect): Bitmap? {
        val left = box.left.coerceIn(0, src.width - 1)
        val top = box.top.coerceIn(0, src.height - 1)
        val right = box.right.coerceIn(left + 1, src.width)
        val bottom = box.bottom.coerceIn(top + 1, src.height)
        val w = right - left
        val h = bottom - top
        if (w < 24 || h < 24) return null
        return try {
            Bitmap.createBitmap(src, left, top, w, h)
        } catch (_: Exception) {
            null
        }
    }

    private fun loadLabels(context: Context): List<String> = try {
        context.assets.open("models/$LABELS_FILE_NAME").bufferedReader().useLines { seq ->
            seq.map { it.trim() }.filter { it.isNotEmpty() }.toList()
        }
    } catch (_: Exception) {
        emptyList()
    }

    fun close() {
        classifier?.close()
        classifier = null
    }

    companion object {
        private const val MODEL_FILE_NAME = "car_brand.tflite"
        private const val LABELS_FILE_NAME = "car_brand_labels.txt"
        private const val MIN_CONFIDENCE = 0.60f
    }
}
