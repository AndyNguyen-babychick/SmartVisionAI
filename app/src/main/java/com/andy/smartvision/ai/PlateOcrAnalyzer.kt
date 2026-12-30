package com.andy.smartvision.ai

import android.content.Context
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.ColorMatrix
import android.graphics.ColorMatrixColorFilter
import android.graphics.Matrix
import android.graphics.Paint
import android.graphics.Rect
import android.graphics.RectF
import com.google.mlkit.vision.common.InputImage
import com.google.mlkit.vision.text.Text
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

class PlateOcrAnalyzer(context: Context? = null) {
    private val recognizer = TextRecognition.getClient(TextRecognizerOptions.DEFAULT_OPTIONS)
    private val plateDetector: PlateDetector? = context?.let { PlateDetector(it) }

    private data class TextCandidate(val rawText: String, val text: String, val box: RectF)

    suspend fun detectPlates(bitmap: Bitmap): List<DetectedPlate> =
        analyzePlates(bitmap).plates

    suspend fun analyzePlates(
        bitmap: Bitmap,
        carBoxes: List<RectF> = emptyList(),
        enableRotationFallback: Boolean = false,
        preferDualVariant: Boolean = enableRotationFallback
    ): PlateOcrResult {
        // Lượt 1: quét toàn ảnh để lấy gpsFromText (và bắt biển số ngay cả khi chưa có model YOLO)
        val fullText = recognizeText(bitmap)
        val gpsFromText = fullText?.let { extractGpsFromRawText(it.text) }
        val results = mutableListOf<DetectedPlate>()

        // Nếu có model YOLO biển số chuyên dụng (vn_plate_yolo.tflite), ưu tiên tầng 1 PlateDetector
        val detector = plateDetector
        if (detector?.isReady == true) {
            val detectedBoxes = detector.detect(bitmap, useTiling = preferDualVariant).map { it.box }
            if (detectedBoxes.isNotEmpty()) {
                results.addAll(
                    analyzePlateBoxes(
                        bitmap = bitmap,
                        plateBoxes = detectedBoxes,
                        preferDualVariant = preferDualVariant
                    )
                )
            }
            if (fullText != null) {
                results.addAll(extractPlatesFromVisionText(bitmap, fullText, null))
            }
            return PlateOcrResult(
                plates = deduplicatePlates(results),
                gpsFromText = gpsFromText
            )
        }

        if (fullText != null) {
            results.addAll(extractPlatesFromVisionText(bitmap, fullText, null))
        }

        // Lượt 2: OCR 2 lớp CHỈ cho ô tô đủ lớn (>= 60x45px) chưa có biển số rõ
        val carsMissingPlate = carBoxes.filter { carBox ->
            carBox.width() >= 60f &&
                carBox.height() >= 45f &&
                results.none { plate -> carBox.contains(plate.box.centerX(), plate.box.centerY()) }
        }

        for (carBox in carsMissingPlate) {
            val found = detectPlateInCarBox(
                source = bitmap,
                carBox = carBox,
                enableRotationFallback = enableRotationFallback,
                preferDualVariant = preferDualVariant
            )
            results.addAll(found)
        }

        return PlateOcrResult(
            plates = deduplicatePlates(results),
            gpsFromText = gpsFromText
        )
    }

    /**
     * Tầng 2 OCR trực tiếp trên danh sách vùng biển số từ PlateDetector:
     * nới biên 8%, upscale 480px–640px, chạy 2 biến thể (ảnh gốc upscale & grayscale contrast cao).
     */
    suspend fun analyzePlateBoxes(
        bitmap: Bitmap,
        plateBoxes: List<RectF>,
        preferDualVariant: Boolean = true
    ): List<DetectedPlate> {
        val results = mutableListOf<DetectedPlate>()
        for (rawBox in plateBoxes) {
            val padX = rawBox.width() * 0.08f
            val padY = rawBox.height() * 0.08f
            val left = (rawBox.left - padX).toInt().coerceIn(0, bitmap.width - 1)
            val top = (rawBox.top - padY).toInt().coerceIn(0, bitmap.height - 1)
            val right = (rawBox.right + padX).toInt().coerceIn(left + 1, bitmap.width)
            val bottom = (rawBox.bottom + padY).toInt().coerceIn(top + 1, bitmap.height)
            val cropW = right - left
            val cropH = bottom - top
            if (cropW < 16 || cropH < 10) continue

            val rawCrop = try {
                Bitmap.createBitmap(bitmap, left, top, cropW, cropH)
            } catch (_: Exception) {
                continue
            }

            val targetW = when {
                cropW < 480 -> 480
                cropW > 640 -> 640
                else -> cropW
            }
            val scale = targetW.toFloat() / cropW.toFloat()
            val scaledH = (cropH * scale).toInt().coerceAtLeast(1)
            val upscaled = if (kotlin.math.abs(scale - 1f) > 0.01f) {
                Bitmap.createScaledBitmap(rawCrop, targetW, scaledH, true)
            } else {
                rawCrop
            }
            val enhanced = toGrayscaleHighContrast(upscaled)

            try {
                val toSource = Matrix().apply {
                    postScale(1f / scale, 1f / scale)
                    postTranslate(left.toFloat(), top.toFloat())
                }

                val variantResults = mutableListOf<DetectedPlate>()
                val rawText = recognizeText(upscaled)
                if (rawText != null) {
                    variantResults.addAll(extractPlatesFromVisionText(bitmap, rawText, toSource))
                }

                val shouldRunVariant2 = preferDualVariant || variantResults.isEmpty()
                if (shouldRunVariant2) {
                    val enhText = recognizeText(enhanced)
                    if (enhText != null) {
                        variantResults.addAll(extractPlatesFromVisionText(bitmap, enhText, toSource))
                    }
                }

                val best = deduplicatePlates(variantResults).firstOrNull()
                if (best != null) {
                    results.add(best)
                }
            } finally {
                if (enhanced !== upscaled && !enhanced.isRecycled) enhanced.recycle()
                if (upscaled !== rawCrop && !upscaled.isRecycled) upscaled.recycle()
                if (!rawCrop.isRecycled) rawCrop.recycle()
            }
        }
        return deduplicatePlates(results)
    }

    private suspend fun detectPlateInCarBox(
        source: Bitmap,
        carBox: RectF,
        enableRotationFallback: Boolean,
        preferDualVariant: Boolean
    ): List<DetectedPlate> {
        val left = (carBox.left + carBox.width() * 0.05f).toInt().coerceIn(0, source.width - 1)
        val top = (carBox.top + carBox.height() * 0.45f).toInt().coerceIn(0, source.height - 1)
        val right = (carBox.right - carBox.width() * 0.05f).toInt().coerceIn(left + 1, source.width)
        val bottom = carBox.bottom.toInt().coerceIn(top + 1, source.height)
        val cropW = right - left
        val cropH = bottom - top
        if (cropW < 20 || cropH < 16) return emptyList()

        val rawCrop = try {
            Bitmap.createBitmap(source, left, top, cropW, cropH)
        } catch (_: Exception) {
            return emptyList()
        }

        val targetW = when {
            cropW < 480 -> 480
            cropW > 640 -> cropW
            else -> cropW
        }
        val scale = targetW.toFloat() / cropW.toFloat()
        val scaledH = (cropH * scale).toInt().coerceAtLeast(1)
        val upscaled = if (scale > 1.01f) {
            Bitmap.createScaledBitmap(rawCrop, targetW, scaledH, true)
        } else {
            rawCrop
        }
        val enhanced = toGrayscaleHighContrast(upscaled)

        try {
            // Map từ tọa độ ảnh enhanced/upscaled -> tọa độ ảnh gốc
            val enhancedToSource = Matrix().apply {
                postScale(1f / scale, 1f / scale)
                postTranslate(left.toFloat(), top.toFloat())
            }

            // Quét thẳng 0° với 2 biến thể:
            // - Ảnh tĩnh (preferDualVariant = true): chạy cả 2 biến thể rồi chọn kết quả tốt nhất
            // - Video (preferDualVariant = false): chạy biến thể 1 trước, chỉ chạy biến thể 2 nếu chưa thấy biển số
            val straightCandidates = mutableListOf<DetectedPlate>()
            val rawStraightText = recognizeText(upscaled)
            if (rawStraightText != null) {
                straightCandidates.addAll(extractPlatesFromVisionText(source, rawStraightText, enhancedToSource))
            }
            if (preferDualVariant || straightCandidates.isEmpty()) {
                val enhStraightText = recognizeText(enhanced)
                if (enhStraightText != null) {
                    straightCandidates.addAll(extractPlatesFromVisionText(source, enhStraightText, enhancedToSource))
                }
            }
            val straightDeduped = deduplicatePlates(straightCandidates)
            if (straightDeduped.isNotEmpty()) return straightDeduped

            // Quét bù 2 nấc xoay ±180° (ưu tiên ±25°, ±45° trước; chỉ khi chưa thấy mới quét ±90°, ±135°, 180°)
            if (enableRotationFallback) {
                val tier1Angles = floatArrayOf(-25f, 25f, -45f, 45f)
                val tier2Angles = floatArrayOf(-90f, 90f, -135f, 135f, 180f)
                for (angles in listOf(tier1Angles, tier2Angles)) {
                    for (angle in angles) {
                        val rotMatrix = Matrix().apply { postRotate(angle) }
                        val rotated = try {
                            Bitmap.createBitmap(enhanced, 0, 0, enhanced.width, enhanced.height, rotMatrix, true)
                        } catch (_: Exception) {
                            continue
                        }

                        // Tính inverseMatrix chính xác từ enhanced -> rotated để map ngược về enhanced rồi về source
                        val offsetMatrix = Matrix().apply {
                            postRotate(angle)
                            val mappedBounds = RectF(0f, 0f, enhanced.width.toFloat(), enhanced.height.toFloat())
                            mapRect(mappedBounds)
                            postTranslate(-mappedBounds.left, -mappedBounds.top)
                        }
                        val rotatedToEnhanced = Matrix()
                        val hasInverse = offsetMatrix.invert(rotatedToEnhanced)

                        try {
                            if (!hasInverse) continue
                            val rotText = recognizeText(rotated) ?: continue
                            val fullBackMatrix = Matrix(rotatedToEnhanced).apply {
                                postConcat(enhancedToSource)
                            }
                            val rotPlates = extractPlatesFromVisionText(source, rotText, fullBackMatrix)
                            if (rotPlates.isNotEmpty()) return rotPlates
                        } finally {
                            if (rotated !== enhanced && !rotated.isRecycled) rotated.recycle()
                        }
                    }
                }
            }
            return emptyList()
        } finally {
            if (enhanced !== upscaled && !enhanced.isRecycled) enhanced.recycle()
            if (upscaled !== rawCrop && !upscaled.isRecycled) upscaled.recycle()
            if (!rawCrop.isRecycled) rawCrop.recycle()
        }
    }

    private fun toGrayscaleHighContrast(src: Bitmap): Bitmap {
        val out = Bitmap.createBitmap(src.width, src.height, Bitmap.Config.ARGB_8888)
        val canvas = Canvas(out)
        val saturation = ColorMatrix().apply { setSaturation(0f) }
        val contrastVal = 1.35f
        val translate = (-0.5f * contrastVal + 0.5f) * 255f
        val contrast = ColorMatrix(
            floatArrayOf(
                contrastVal, 0f, 0f, 0f, translate,
                0f, contrastVal, 0f, 0f, translate,
                0f, 0f, contrastVal, 0f, translate,
                0f, 0f, 0f, 1f, 0f
            )
        )
        saturation.postConcat(contrast)
        val paint = Paint().apply {
            colorFilter = ColorMatrixColorFilter(saturation)
        }
        canvas.drawBitmap(src, 0f, 0f, paint)
        return out
    }

    private suspend fun recognizeText(bitmap: Bitmap): Text? = suspendCancellableCoroutine { cont ->
        val image = InputImage.fromBitmap(bitmap, 0)
        recognizer.process(image)
            .addOnSuccessListener { cont.resume(it) }
            .addOnFailureListener { cont.resume(null) }
    }

    private fun extractPlatesFromVisionText(
        source: Bitmap,
        visionText: Text,
        toSourceMatrix: Matrix?
    ): List<DetectedPlate> {
        val rawItems = mutableListOf<TextCandidate>()
        for (block in visionText.textBlocks) {
            val lines = block.lines
            if (lines.isNotEmpty()) {
                for (line in lines) {
                    val rect = line.boundingBox ?: continue
                    val raw = line.text.trim()
                    if (isGpsOrPhoneRaw(raw)) continue
                    val clean = normalizeText(raw)
                    if (clean.isEmpty()) continue
                    val mappedBox = mapAndClamp(RectF(rect), toSourceMatrix, source.width, source.height)
                    rawItems.add(TextCandidate(raw, clean, mappedBox))
                }
            } else {
                val rect = block.boundingBox ?: continue
                val raw = block.text.trim()
                if (isGpsOrPhoneRaw(raw)) continue
                val clean = normalizeText(raw)
                if (clean.isEmpty()) continue
                val mappedBox = mapAndClamp(RectF(rect), toSourceMatrix, source.width, source.height)
                rawItems.add(TextCandidate(raw, clean, mappedBox))
            }
        }

        val grouped = mergeVerticalCandidates(rawItems)
        val results = mutableListOf<DetectedPlate>()

        for (candidate in grouped) {
            if (isGpsOrPhoneRaw(candidate.rawText)) continue
            val corrected = normalizeVietnamesePlate(candidate.text) ?: continue
            if (!looksLikePlate(corrected)) continue

            val clampedRect = Rect(
                candidate.box.left.toInt().coerceIn(0, source.width - 1),
                candidate.box.top.toInt().coerceIn(0, source.height - 1),
                candidate.box.right.toInt().coerceIn(1, source.width),
                candidate.box.bottom.toInt().coerceIn(1, source.height)
            )
            if (clampedRect.width() < 10 || clampedRect.height() < 6) continue

            val crop = cropAndZoom(source, clampedRect, targetMinWidth = 360) ?: continue
            val score = BestShotScorer.scoreSharpness(crop)

            results.add(
                DetectedPlate(
                    box = RectF(clampedRect),
                    text = corrected,
                    zoomedCrop = crop,
                    sharpness = score
                )
            )
        }
        return results
    }

    private fun mapAndClamp(box: RectF, matrix: Matrix?, maxW: Int, maxH: Int): RectF {
        val out = RectF(box)
        matrix?.mapRect(out)
        out.left = out.left.coerceIn(0f, (maxW - 1).toFloat())
        out.top = out.top.coerceIn(0f, (maxH - 1).toFloat())
        out.right = out.right.coerceIn(out.left + 1f, maxW.toFloat())
        out.bottom = out.bottom.coerceIn(out.top + 1f, maxH.toFloat())
        return out
    }

    /**
     * Sửa lỗi nhầm ký tự theo vị trí biển số Việt Nam:
     * CHỈ áp dụng khi chuỗi đã qua bộ lọc GPS/SĐT và có độ dài 7..9 ký tự (sau khi bỏ - và .).
     */
    private fun normalizeVietnamesePlate(rawNormalized: String): String? {
        val clean = rawNormalized.replace("-", "").replace(".", "")
        if (clean.length !in 7..9) return null
        if (Regex("^\\d{4,8}[NSEW]$").matches(clean)) return null

        val chars = clean.toCharArray()
        // 2 ký tự đầu: mã tỉnh (số)
        for (i in 0..1) {
            chars[i] = toDigitChar(chars[i]) ?: return null
        }
        // Ký tự thứ 3: sê-ri (chữ)
        chars[2] = toLetterChar(chars[2]) ?: return null

        // Các ký tự còn lại: số (riêng biển xe máy 8..9 ký tự cho phép vị trí thứ 4 là chữ hoặc số)
        val digitStartIdx = if (chars.size >= 8 && chars[3].isLetter()) 4 else 3
        for (i in digitStartIdx until chars.size) {
            chars[i] = toDigitChar(chars[i]) ?: return null
        }

        val fixed = String(chars)
        return if (Regex("^\\d{2}[A-Z][A-Z0-9]?\\d{4,5}$").matches(fixed)) fixed else null
    }

    private fun toDigitChar(c: Char): Char? = when (c) {
        in '0'..'9' -> c
        'O', 'Q', 'D' -> '0'
        'I', 'L' -> '1'
        'S' -> '5'
        'B' -> '8'
        'Z' -> '2'
        else -> null
    }

    private fun toLetterChar(c: Char): Char? = when (c) {
        in 'A'..'Z' -> c
        '0' -> 'O'
        '1' -> 'I'
        '5' -> 'S'
        '8' -> 'B'
        else -> null
    }

    private fun deduplicatePlates(plates: List<DetectedPlate>): List<DetectedPlate> {
        val sorted = plates.sortedByDescending { it.sharpness }
        val kept = mutableListOf<DetectedPlate>()
        for (cand in sorted) {
            val dup = kept.any { it.text == cand.text || computeIoU(it.box, cand.box) > 0.40f }
            if (!dup) {
                kept.add(cand)
            } else if (!cand.zoomedCrop.isRecycled) {
                cand.zoomedCrop.recycle()
            }
        }
        return kept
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

    private fun extractGpsFromRawText(fullText: String): String? {
        if (fullText.isBlank()) return null
        val match = GPS_DMS_PAIR_REGEX.find(fullText) ?: GPS_DEGREE_PAIR_REGEX.find(fullText)
        return match?.value?.replace(Regex("\\s+"), " ")?.trim()
    }

    private fun isGpsOrPhoneRaw(raw: String): Boolean {
        if (raw.isBlank()) return false
        val upper = raw.uppercase()
        if (upper.contains('°') || upper.contains('\'') || upper.contains('"') || upper.contains('″')) {
            return true
        }
        if (GPS_INLINE_REGEX.containsMatchIn(upper)) return true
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
            val combinedBox = RectF(sorted[i].box)
            var currentLineCount = 1

            for (j in i + 1 until sorted.size) {
                if (used[j] || currentLineCount >= 2) continue
                val other = sorted[j]
                val verticalGap = other.box.top - combinedBox.bottom
                val maxAllowedGap = maxOf(combinedBox.height(), other.box.height()) * 1.15f
                val overlapX = minOf(combinedBox.right, other.box.right) - maxOf(combinedBox.left, other.box.left)
                val minWidth = minOf(combinedBox.width(), other.box.width()).coerceAtLeast(1f)

                val isVerticallyClose = verticalGap in (-maxOf(combinedBox.height(), other.box.height()) / 2f)..maxAllowedGap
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
        if (clean.length !in 7..9) return false
        val digits = clean.count { it.isDigit() }
        val letters = clean.count { it.isLetter() }
        if (digits < 4 || letters !in 1..2) return false
        if (Regex("^\\d{4,8}[NSEW]$").matches(clean)) return false
        return Regex("^\\d{2}[A-Z][A-Z0-9]?\\d{4,5}$").matches(clean)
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

    fun close() {
        plateDetector?.close()
        recognizer.close()
    }

    companion object {
        private val GPS_DMS_PAIR_REGEX = Regex(
            """\d{1,3}\s*°\s*\d{1,2}\s*['’]\s*\d{0,2}(?:\.\d+)?\s*["”″]?\s*[NS]\s*[,;]?\s*\d{1,3}\s*°\s*\d{1,2}\s*['’]\s*\d{0,2}(?:\.\d+)?\s*["”″]?\s*[EW]""",
            RegexOption.IGNORE_CASE
        )
        private val GPS_DEGREE_PAIR_REGEX = Regex(
            """\d{1,3}°[^\n]{0,20}[NS]\s*[,;]?\s*\d{1,3}°[^\n]{0,20}[EW]""",
            RegexOption.IGNORE_CASE
        )
        private val GPS_INLINE_REGEX = Regex("""\b\d{4,8}[NSEW]\b""")
    }
}
