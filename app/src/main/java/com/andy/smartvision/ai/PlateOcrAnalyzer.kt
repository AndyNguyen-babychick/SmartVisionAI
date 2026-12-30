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

data class PlateOcrResult(
    val plates: List<DetectedPlate>,
    val gpsFromText: String? = null
)

class PlateOcrAnalyzer {
    private val recognizer = TextRecognition.getClient(TextRecognizerOptions.DEFAULT_OPTIONS)

    private data class TextCandidate(val rawText: String, val text: String, val box: Rect)

    suspend fun detectPlates(bitmap: Bitmap): List<DetectedPlate> =
        analyzePlates(bitmap).plates

    suspend fun analyzePlates(bitmap: Bitmap): PlateOcrResult = suspendCancellableCoroutine { cont ->
        val image = InputImage.fromBitmap(bitmap, 0)
        recognizer.process(image)
            .addOnSuccessListener { visionText ->
                // 1. Trích xuất GPS watermark từ text gốc TRƯỚC khi normalize (giữ nguyên °, ', ")
                val gpsFromText = extractGpsFromRawText(visionText.text)

                val rawItems = mutableListOf<TextCandidate>()
                for (block in visionText.textBlocks) {
                    val lines = block.lines
                    if (lines.isNotEmpty()) {
                        for (line in lines) {
                            val rect = line.boundingBox ?: continue
                            val raw = line.text.trim()
                            // Lọc GPS & số điện thoại trên text gốc TRƯỚC normalize
                            if (isGpsOrPhoneRaw(raw)) continue
                            val clean = normalizeText(raw)
                            if (clean.isNotEmpty()) rawItems.add(TextCandidate(raw, clean, Rect(rect)))
                        }
                    } else {
                        val rect = block.boundingBox ?: continue
                        val raw = block.text.trim()
                        if (isGpsOrPhoneRaw(raw)) continue
                        val clean = normalizeText(raw)
                        if (clean.isNotEmpty()) rawItems.add(TextCandidate(raw, clean, Rect(rect)))
                    }
                }

                // 2. Gom nhóm các dòng / block gần nhau theo trục dọc và chồng lấn trục X (biển số 2 dòng)
                val grouped = mergeVerticalCandidates(rawItems)
                val results = mutableListOf<DetectedPlate>()

                for (candidate in grouped) {
                    if (isGpsOrPhoneRaw(candidate.rawText)) continue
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
                cont.resume(PlateOcrResult(results, gpsFromText))
            }
            .addOnFailureListener {
                cont.resume(PlateOcrResult(emptyList(), null))
            }
    }

    private fun extractGpsFromRawText(fullText: String): String? {
        if (fullText.isBlank()) return null
        val match = GPS_DMS_PAIR_REGEX.find(fullText) ?: GPS_DEGREE_PAIR_REGEX.find(fullText)
        return match?.value?.replace(Regex("\\s+"), " ")?.trim()
    }

    private fun isGpsOrPhoneRaw(raw: String): Boolean {
        if (raw.isBlank()) return false
        val upper = raw.uppercase()
        // Chứa ký hiệu độ-phút-giây hoặc mẫu tọa độ N/S/E/W
        if (upper.contains('°') || upper.contains('\'') || upper.contains('"') || upper.contains('″')) {
            return true
        }
        if (GPS_INLINE_REGEX.containsMatchIn(upper)) return true
        // Loại bỏ chuỗi giống số điện thoại Việt Nam (03/05/07/08/09/02...) dài >= 9 số
        val digitsOnly = upper.replace(Regex("[^0-9]"), "")
        if (digitsOnly.length >= 9 && (digitsOnly.startsWith("0") || digitsOnly.startsWith("84"))) {
            return true
        }
        return false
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
            var combinedRaw = sorted[i].rawText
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
                    combinedRaw += " ${other.rawText}"
                    combinedText += other.text
                    combinedBox.union(other.box)
                    currentLineCount++
                }
            }
            merged.add(TextCandidate(combinedRaw, combinedText, combinedBox))
        }
        return merged
    }

    suspend fun readPlateText(plateBitmap: Bitmap): String =
        detectPlates(plateBitmap).maxByOrNull { it.sharpness }?.text ?: "UNKNOWN"

    private fun looksLikePlate(text: String): Boolean {
        val clean = text.replace("-", "").replace(".", "")
        if (clean.length < 6 || clean.length > 10) return false
        val digits = clean.count { it.isDigit() }
        val letters = clean.count { it.isLetter() }
        if (digits < 4 || letters !in 1..3) return false
        // Chặn mẫu giống tọa độ kết thúc bằng N/S/E/W khi thiếu dấu độ
        if (Regex("^\\d{4,8}[NSEW]$").matches(clean)) return false
        // Khớp định dạng biển số Việt Nam phổ biến (vd: 51F12345, 59A112345, 30K55566)
        return Regex("^\\d{2}[A-Z][A-Z0-9]?\\d{4,5}$").matches(clean) ||
            Regex("^[A-Z]{2}\\d{4,5}$").matches(clean)
    }

    companion object {
        // Ví dụ: 10°46'9"N 106°41'47"E
        private val GPS_DMS_PAIR_REGEX = Regex(
            """\d{1,3}\s*°\s*\d{1,2}\s*['’]\s*\d{0,2}(?:\.\d+)?\s*["”″]?\s*[NS]\s*[,;]?\s*\d{1,3}\s*°\s*\d{1,2}\s*['’]\s*\d{0,2}(?:\.\d+)?\s*["”″]?\s*[EW]""",
            RegexOption.IGNORE_CASE
        )
        // Fallback nếu OCR mất dấu phút/giây nhưng vẫn giữ ký hiệu ° và cặp N/S + E/W
        private val GPS_DEGREE_PAIR_REGEX = Regex(
            """\d{1,3}°[^\n]{0,20}[NS]\s*[,;]?\s*\d{1,3}°[^\n]{0,20}[EW]""",
            RegexOption.IGNORE_CASE
        )
        private val GPS_INLINE_REGEX = Regex("""\b\d{4,8}[NSEW]\b""")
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
