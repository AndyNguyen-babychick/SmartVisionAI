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

    private data class TextCandidate(val text: String, val box: Rect)

    suspend fun detectPlates(bitmap: Bitmap): List<DetectedPlate> = suspendCancellableCoroutine { cont ->
        val image = InputImage.fromBitmap(bitmap, 0)
        recognizer.process(image)
            .addOnSuccessListener { visionText ->
                val rawItems = mutableListOf<TextCandidate>()
                for (block in visionText.textBlocks) {
                    val lines = block.lines
                    if (lines.isNotEmpty()) {
                        for (line in lines) {
                            val rect = line.boundingBox ?: continue
                            val clean = normalizeText(line.text)
                            if (clean.isNotEmpty()) rawItems.add(TextCandidate(clean, Rect(rect)))
                        }
                    } else {
                        val rect = block.boundingBox ?: continue
                        val clean = normalizeText(block.text)
                        if (clean.isNotEmpty()) rawItems.add(TextCandidate(clean, Rect(rect)))
                    }
                }

                // Gom nhóm các dòng / block gần nhau theo trục dọc và chồng lấn trục X (biển số 2 dòng)
                val grouped = mergeVerticalCandidates(rawItems)
                val results = mutableListOf<DetectedPlate>()

                for (candidate in grouped) {
                    if (!looksLikePlate(candidate.text)) continue

                    val crop = cropAndZoom(bitmap, candidate.box, targetMinWidth = 360) ?: continue
                    val score = BestShotScorer.scoreSharpness(crop)

                    results.add(
                        DetectedPlate(
                            box = RectF(candidate.box),
                            text = candidate.text,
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

    private fun normalizeText(input: String): String =
        input
            .replace("\n", "")
            .replace(" ", "")
            .uppercase()
            .replace(Regex("[^A-Z0-9.-]"), "")

    private fun mergeVerticalCandidates(items: List<TextCandidate>): List<TextCandidate> {
        if (items.isEmpty()) return emptyList()
        val sorted = items.sortedBy { it.box.top }
        val used = BooleanArray(sorted.size)
        val merged = mutableListOf<TextCandidate>()

        for (i in sorted.indices) {
            if (used[i]) continue
            used[i] = true
            var combinedText = sorted[i].text
            val combinedBox = Rect(sorted[i].box)
            var currentLineCount = 1

            for (j in i + 1 until sorted.size) {
                if (used[j] || currentLineCount >= 2) continue
                val other = sorted[j]
                val verticalGap = other.box.top - combinedBox.bottom
                val maxAllowedGap = (maxOf(combinedBox.height(), other.box.height()) * 1.15f).toInt()
                val overlapX = minOf(combinedBox.right, other.box.right) - maxOf(combinedBox.left, other.box.left)
                val minWidth = minOf(combinedBox.width(), other.box.width()).coerceAtLeast(1)

                val isVerticallyClose = verticalGap in -maxOf(combinedBox.height(), other.box.height()) / 2..maxAllowedGap
                val isHorizontallyAligned = overlapX >= (minWidth * 0.35f)
                val combinedLen = combinedText.length + other.text.length

                if (isVerticallyClose && isHorizontallyAligned && combinedLen <= 12) {
                    used[j] = true
                    combinedText += other.text
                    combinedBox.union(other.box)
                    currentLineCount++
                }
            }
            merged.add(TextCandidate(combinedText, combinedBox))
        }
        return merged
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
