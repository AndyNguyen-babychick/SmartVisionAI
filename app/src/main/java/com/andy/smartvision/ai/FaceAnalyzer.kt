package com.andy.smartvision.ai

import android.graphics.Bitmap
import android.graphics.RectF
import com.andy.smartvision.model.FaceTrackItem
import com.google.mlkit.vision.common.InputImage
import com.google.mlkit.vision.face.FaceDetection
import com.google.mlkit.vision.face.FaceDetectorOptions
import kotlinx.coroutines.suspendCancellableCoroutine
import kotlin.coroutines.resume

class FaceAnalyzer {
    private val options = FaceDetectorOptions.Builder()
        .setPerformanceMode(FaceDetectorOptions.PERFORMANCE_MODE_FAST)
        .enableTracking()
        .build()

    private val detector = FaceDetection.getClient(options)

    // Lưu cố định nhãn Tuổi/Giới tính theo Tracking ID để đỡ phân tích lại và không nhảy nhãn
    private val cachedLabels = mutableMapOf<Int, Pair<String, String>>()

    suspend fun detectFaces(
        bitmap: Bitmap,
        classifyAgeGender: Boolean,
        ageGenderClassifier: ((Bitmap) -> Pair<String, String>)? = null
    ): List<FaceTrackItem> = suspendCancellableCoroutine { cont ->
        val image = InputImage.fromBitmap(bitmap, 0)
        detector.process(image)
            .addOnSuccessListener { faces ->
                val results = faces.mapIndexed { idx, face ->
                    val id = face.trackingId ?: (1000 + idx)
                    val box = RectF(face.boundingBox)
                    var label = cachedLabels[id]

                    if (classifyAgeGender && label == null && ageGenderClassifier != null) {
                        val crop = cropSafe(bitmap, box)
                        if (crop != null) {
                            label = ageGenderClassifier(crop)
                            cachedLabels[id] = label
                        }
                    }

                    FaceTrackItem(
                        trackingId = id,
                        box = box,
                        ageGroup = label?.first,
                        gender = label?.second
                    )
                }
                cont.resume(results)
            }
            .addOnFailureListener {
                cont.resume(emptyList())
            }
    }

    private fun cropSafe(src: Bitmap, rect: RectF): Bitmap? {
        val x = rect.left.toInt().coerceIn(0, src.width - 1)
        val y = rect.top.toInt().coerceIn(0, src.height - 1)
        val w = rect.width().toInt().coerceIn(1, src.width - x)
        val h = rect.height().toInt().coerceIn(1, src.height - y)
        return if (w > 16 && h > 16) Bitmap.createBitmap(src, x, y, w, h) else null
    }

    fun resetCache() = cachedLabels.clear()
    fun close() = detector.close()
}
