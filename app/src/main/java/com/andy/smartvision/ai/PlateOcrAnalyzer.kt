package com.andy.smartvision.ai

import android.graphics.Bitmap
import android.graphics.Rect
import android.graphics.RectF
import com.google.mlkit.vision.common.InputImage
import com.google.mlkit.vision.text.TextRecognition
import com.google.mlkit.vision.text.latin.TextRecognizerOptions
import kotlinx.coroutines.suspendCancellableCoroutine
import kotlin.coroutines.resume

data class DetectedPlate(
    val box: RectF,
    val text: String,
    val zoomedCrop: Bitmap,
    val sharpness: Double
)

class PlateOcrAnalyzer {
    private val recognizer = TextRecognition.getClient(TextRecognizerOptions.DEFAULT_OPTIONS)

    suspend fun detectPlates(bitmap: Bitmap): List<DetectedPlate> = suspendCancellableCoroutine { cont ->
        val image = InputImage.fromBitmap(bitmap, 0)
        recognizer.process(image)
            .addOnSuccessListener { visionText ->
                val results = mutableListOf<DetectedPlate>()

                for (block in visionText.textBlocks) {
                    val raw = block.text
                        .replace("\n", "")
                        .replace(" ", "")
                        .uppercase()
                        .replace(Regex("[^A-Z0-9.-]"), "")

                    if (!looksLikePlate(raw)) continue

                    val rect = block.boundingBox ?: continue
                    val crop = cropAndZoom(bitmap, rect, targetMinWidth = 360) ?: continue
                    val score = BestShotScorer.scoreSharpness(crop)

                    results.add(
                        DetectedPlate(
                            box = RectF(rect),
                            text = raw,
                            zoomedCrop = crop,
                            sharpness = score
                        )
                    )
                }
                cont.resume(results)
            }
            .addOnFailureListener {
                cont.resume(emptyList())
            }
    }

    suspend fun readPlateText(plateBitmap: Bitmap): String =
        detectPlates(plateBitmap).maxByOrNull { it.sharpness }?.text ?: "UNKNOWN"

    private fun looksLikePlate(text: String): Boolean {
        if (text.length < 5 || text.length > 12) return false
        val digits = text.count { it.isDigit() }
        val letters = text.count { it.isLetter() }
        return digits >= 4 && letters >= 1
    }

    private fun cropAndZoom(src: Bitmap, rect: Rect, targetMinWidth: Int): Bitmap? {
        // Mở rộng viền trên nhiều hơn (65%) để giữ trọn dòng mã tỉnh ở biển số 2 dòng
        val padX = (rect.width() * 0.25f).toInt()
        val padTop = (rect.height() * 0.65f).toInt()
        val padBottom = (rect.height() * 0.30f).toInt()
        val left = (rect.left - padX).coerceIn(0, src.width - 1)
        val top = (rect.top - padTop).coerceIn(0, src.height - 1)
        val right = (rect.right + padX).coerceIn(left + 1, src.width)
        val bottom = (rect.bottom + padBottom).coerceIn(top + 1, src.height)

        val w = right - left
        val h = bottom - top
        if (w < 12 || h < 6) return null

        val crop = Bitmap.createBitmap(src, left, top, w, h)
        if (w >= targetMinWidth) return crop

        val scale = targetMinWidth.toFloat() / w.toFloat()
        val zoomed = Bitmap.createScaledBitmap(
            crop,
            (w * scale).toInt().coerceAtLeast(1),
            (h * scale).toInt().coerceAtLeast(1),
            true
        )
        if (zoomed != crop) crop.recycle()
        return zoomed
    }

    fun close() = recognizer.close()
}
