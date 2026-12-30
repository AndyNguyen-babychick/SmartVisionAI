package com.andy.smartvision.ai

import android.content.Context
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.RectF
import org.tensorflow.lite.Interpreter
import org.tensorflow.lite.gpu.GpuDelegate
import java.io.FileInputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.MappedByteBuffer
import java.nio.channels.FileChannel
import kotlin.math.roundToInt

class PlateDetector(context: Context) {
    data class PlateBox(
        val box: RectF,
        val score: Float
    )

    private var interpreter: Interpreter? = null
    private var gpuDelegate: GpuDelegate? = null
    private val inferLock = Any()

    private var inputWidth = INPUT_SIZE
    private var inputHeight = INPUT_SIZE
    private var inputBuffer: ByteBuffer? = null

    val isReady: Boolean
        get() = interpreter != null

    init {
        val modelBuffer = loadModelBuffer(context)
        if (modelBuffer != null) {
            interpreter = createInterpreterWithFallback(modelBuffer)
            interpreter?.let { interp ->
                val inShape = interp.getInputTensor(0).shape()
                if (inShape.size >= 4) {
                    inputHeight = inShape[1].coerceAtLeast(1)
                    inputWidth = inShape[2].coerceAtLeast(1)
                }
                inputBuffer = ByteBuffer.allocateDirect(4 * inputWidth * inputHeight * 3)
                    .order(ByteOrder.nativeOrder())
            }
        }
    }

    private fun loadModelBuffer(context: Context): ByteBuffer? {
        val available = try {
            context.assets.list("models")?.toSet().orEmpty()
        } catch (_: Exception) {
            emptySet()
        }
        if (MODEL_FILE_NAME !in available) return null
        val assetPath = "models/$MODEL_FILE_NAME"

        return try {
            context.assets.openFd(assetPath).use { afd ->
                FileInputStream(afd.fileDescriptor).use { fis ->
                    val channel = fis.channel
                    channel.map(FileChannel.MapMode.READ_ONLY, afd.startOffset, afd.declaredLength)
                        as MappedByteBuffer
                }
            }
        } catch (_: Exception) {
            try {
                val bytes = context.assets.open(assetPath).use { it.readBytes() }
                ByteBuffer.allocateDirect(bytes.size).order(ByteOrder.nativeOrder()).apply {
                    put(bytes)
                    rewind()
                }
            } catch (_: Exception) {
                null
            }
        }
    }

    private fun createInterpreterWithFallback(modelBuffer: ByteBuffer): Interpreter? {
        try {
            val delegate = GpuDelegate()
            val options = Interpreter.Options().apply {
                addDelegate(delegate)
                setNumThreads(4)
            }
            val interp = Interpreter(modelBuffer, options)
            gpuDelegate = delegate
            return interp
        } catch (_: Throwable) {
            try {
                gpuDelegate?.close()
            } catch (_: Exception) {
            }
            gpuDelegate = null
        }

        return try {
            modelBuffer.rewind()
            val cpuOptions = Interpreter.Options().apply {
                setUseXNNPACK(true)
                setNumThreads(4)
            }
            Interpreter(modelBuffer, cpuOptions)
        } catch (_: Throwable) {
            null
        }
    }

    /**
     * Phát hiện vùng biển số bằng YOLO 1 lớp (license_plate).
     * Với ảnh tĩnh độ phân giải cao, bật [useTiling] để chạy thêm lưới tile 2x2 chồng biên 15%,
     * sau đó gộp kết quả và chạy NMS khử box trùng.
     */
    fun detect(
        bitmap: Bitmap,
        useTiling: Boolean = false,
        scoreThreshold: Float = DEFAULT_SCORE_THRESHOLD
    ): List<PlateBox> {
        if (!isReady) return emptyList()
        val combined = mutableListOf<PlateBox>()

        // Pass 1: toàn ảnh
        combined.addAll(detectSingle(bitmap, scoreThreshold))

        // Pass 2: lưới tile 2x2 chồng biên 15% cho ảnh tĩnh độ phân giải cao
        if (useTiling && maxOf(bitmap.width, bitmap.height) >= TILE_MIN_IMAGE_SIDE) {
            val tileW = (bitmap.width * (0.5f + TILE_OVERLAP_RATIO / 2f)).roundToInt()
                .coerceIn(1, bitmap.width)
            val tileH = (bitmap.height * (0.5f + TILE_OVERLAP_RATIO / 2f)).roundToInt()
                .coerceIn(1, bitmap.height)

            val xStarts = listOf(0, (bitmap.width - tileW).coerceAtLeast(0))
            val yStarts = listOf(0, (bitmap.height - tileH).coerceAtLeast(0))

            for (y0 in yStarts) {
                for (x0 in xStarts) {
                    val tile = try {
                        Bitmap.createBitmap(bitmap, x0, y0, tileW, tileH)
                    } catch (_: Exception) {
                        continue
                    }
                    try {
                        val tileBoxes = detectSingle(tile, scoreThreshold)
                        for (pb in tileBoxes) {
                            val mapped = RectF(
                                (pb.box.left + x0).coerceIn(0f, bitmap.width.toFloat()),
                                (pb.box.top + y0).coerceIn(0f, bitmap.height.toFloat()),
                                (pb.box.right + x0).coerceIn(0f, bitmap.width.toFloat()),
                                (pb.box.bottom + y0).coerceIn(0f, bitmap.height.toFloat())
                            )
                            if (mapped.width() > 2f && mapped.height() > 2f) {
                                combined.add(PlateBox(mapped, pb.score))
                            }
                        }
                    } finally {
                        if (tile !== bitmap && !tile.isRecycled) tile.recycle()
                    }
                }
            }
        }

        // Chạy NMS sau khi gộp toàn ảnh + 4 tile để khử box trùng ở vùng chồng lấp
        return applyNms(combined, NMS_IOU_THRESHOLD)
    }

    private fun detectSingle(bitmap: Bitmap, scoreThreshold: Float): List<PlateBox> {
        val interp = interpreter ?: return emptyList()
        val inBuf = inputBuffer ?: return emptyList()

        val letterbox = createLetterbox(bitmap, inputWidth, inputHeight)
        try {
            fillInputBuffer(letterbox.bitmap, inBuf)
            val outShape = interp.getOutputTensor(0).shape()
            if (outShape.size != 3) return emptyList()

            val dim1 = outShape[1]
            val dim2 = outShape[2]
            val outputArray = Array(1) { Array(dim1) { FloatArray(dim2) } }

            synchronized(inferLock) {
                inBuf.rewind()
                interp.run(inBuf, outputArray)
            }

            return decodeOutput(
                output = outputArray[0],
                dim1 = dim1,
                dim2 = dim2,
                srcWidth = bitmap.width,
                srcHeight = bitmap.height,
                letterbox = letterbox,
                scoreThreshold = scoreThreshold
            )
        } catch (_: Exception) {
            return emptyList()
        } finally {
            if (letterbox.bitmap !== bitmap && !letterbox.bitmap.isRecycled) {
                letterbox.bitmap.recycle()
            }
        }
    }

    private fun decodeOutput(
        output: Array<FloatArray>,
        dim1: Int,
        dim2: Int,
        srcWidth: Int,
        srcHeight: Int,
        letterbox: LetterboxResult,
        scoreThreshold: Float
    ): List<PlateBox> {
        val isChannelsFirst = dim1 < dim2
        val numChannels = if (isChannelsFirst) dim1 else dim2
        val numAnchors = if (isChannelsFirst) dim2 else dim1
        val numClasses = numChannels - 4
        if (numClasses <= 0 || numAnchors <= 0) return emptyList()

        fun valueAt(channel: Int, anchor: Int): Float =
            if (isChannelsFirst) output[channel][anchor] else output[anchor][channel]

        var maxCoord = 0f
        val sampleStep = (numAnchors / 200).coerceAtLeast(1)
        var idx = 0
        while (idx < numAnchors) {
            val m = maxOf(valueAt(0, idx), valueAt(1, idx), valueAt(2, idx), valueAt(3, idx))
            if (m > maxCoord) maxCoord = m
            idx += sampleStep
        }
        val coordScaleX = if (maxCoord <= 2.0f) inputWidth.toFloat() else 1f
        val coordScaleY = if (maxCoord <= 2.0f) inputHeight.toFloat() else 1f

        val results = mutableListOf<PlateBox>()
        for (a in 0 until numAnchors) {
            var bestScore = 0f
            for (cls in 0 until numClasses) {
                val s = valueAt(4 + cls, a)
                if (s > bestScore) bestScore = s
            }
            if (bestScore < scoreThreshold) continue

            val cx = valueAt(0, a) * coordScaleX
            val cy = valueAt(1, a) * coordScaleY
            val w = valueAt(2, a) * coordScaleX
            val h = valueAt(3, a) * coordScaleY
            if (w <= 0f || h <= 0f) continue

            val left = (((cx - w / 2f) - letterbox.padX) / letterbox.scale).coerceIn(0f, srcWidth.toFloat())
            val top = (((cy - h / 2f) - letterbox.padY) / letterbox.scale).coerceIn(0f, srcHeight.toFloat())
            val right = (((cx + w / 2f) - letterbox.padX) / letterbox.scale).coerceIn(left + 1f, srcWidth.toFloat())
            val bottom = (((cy + h / 2f) - letterbox.padY) / letterbox.scale).coerceIn(top + 1f, srcHeight.toFloat())

            if (right <= left || bottom <= top) continue
            results.add(PlateBox(RectF(left, top, right, bottom), bestScore))
        }
        return results
    }

    private data class LetterboxResult(
        val bitmap: Bitmap,
        val scale: Float,
        val padX: Float,
        val padY: Float
    )

    private fun createLetterbox(src: Bitmap, targetW: Int, targetH: Int): LetterboxResult {
        val scale = minOf(targetW.toFloat() / src.width, targetH.toFloat() / src.height)
        val scaledW = (src.width * scale).roundToInt().coerceAtLeast(1)
        val scaledH = (src.height * scale).roundToInt().coerceAtLeast(1)
        val padX = (targetW - scaledW) / 2f
        val padY = (targetH - scaledH) / 2f

        val out = Bitmap.createBitmap(targetW, targetH, Bitmap.Config.ARGB_8888)
        val canvas = Canvas(out)
        canvas.drawColor(Color.rgb(114, 114, 114))
        val scaled = Bitmap.createScaledBitmap(src, scaledW, scaledH, true)
        canvas.drawBitmap(scaled, padX, padY, null)
        if (scaled !== src && !scaled.isRecycled) scaled.recycle()
        return LetterboxResult(out, scale, padX, padY)
    }

    private fun fillInputBuffer(bitmap: Bitmap, buffer: ByteBuffer) {
        val w = bitmap.width
        val h = bitmap.height
        val pixels = IntArray(w * h)
        bitmap.getPixels(pixels, 0, w, 0, 0, w, h)
        buffer.rewind()
        for (pixel in pixels) {
            buffer.putFloat(((pixel shr 16) and 0xFF) / 255f)
            buffer.putFloat(((pixel shr 8) and 0xFF) / 255f)
            buffer.putFloat((pixel and 0xFF) / 255f)
        }
    }

    private fun applyNms(boxes: List<PlateBox>, iouThreshold: Float): List<PlateBox> {
        val sorted = boxes.sortedByDescending { it.score }
        val kept = mutableListOf<PlateBox>()
        for (cand in sorted) {
            val overlaps = kept.any { computeIoU(it.box, cand.box) > iouThreshold }
            if (!overlaps) kept.add(cand)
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

    fun close() {
        try {
            interpreter?.close()
        } catch (_: Exception) {
        }
        interpreter = null
        try {
            gpuDelegate?.close()
        } catch (_: Exception) {
        }
        gpuDelegate = null
        inputBuffer = null
    }

    companion object {
        private const val MODEL_FILE_NAME = "vn_plate_yolo.tflite"
        private const val INPUT_SIZE = 640
        private const val DEFAULT_SCORE_THRESHOLD = 0.25f
        private const val NMS_IOU_THRESHOLD = 0.45f
        private const val TILE_OVERLAP_RATIO = 0.15f
        private const val TILE_MIN_IMAGE_SIDE = 960
    }
}
