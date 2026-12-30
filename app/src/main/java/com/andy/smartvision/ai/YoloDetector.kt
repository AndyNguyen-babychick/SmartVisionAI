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

class YoloDetector(context: Context) {
    data class Detection(
        val label: String,
        val score: Float,
        val box: RectF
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
        val modelName = MODEL_CANDIDATES.firstOrNull { it in available } ?: return null
        val assetPath = "models/$modelName"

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
        // Thử GPU Delegate trước, nếu thiết bị không tương thích thì fallback mượt về CPU XNNPACK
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

    fun detect(
        bitmap: Bitmap,
        includePersons: Boolean = true,
        includeVehicles: Boolean = true,
        maxResults: Int = DEFAULT_MAX_RESULTS
    ): List<Detection> {
        val interp = interpreter ?: return emptyList()
        val inBuf = inputBuffer ?: return emptyList()
        if (!includePersons && !includeVehicles) return emptyList()

        val letterbox = createLetterbox(bitmap, inputWidth, inputHeight)
        try {
            fillInputBuffer(letterbox.bitmap, inBuf)
            val outTensor = interp.getOutputTensor(0)
            val outShape = outTensor.shape()
            if (outShape.size != 3) return emptyList()

            val dim1 = outShape[1]
            val dim2 = outShape[2]
            val outputArray = Array(1) { Array(dim1) { FloatArray(dim2) } }

            synchronized(inferLock) {
                inBuf.rewind()
                interp.run(inBuf, outputArray)
            }

            val raw = decodeOutput(
                output = outputArray[0],
                dim1 = dim1,
                dim2 = dim2,
                srcWidth = bitmap.width,
                srcHeight = bitmap.height,
                letterbox = letterbox,
                includePersons = includePersons,
                includeVehicles = includeVehicles
            )

            return applyPerClassNms(raw, NMS_IOU_THRESHOLD)
                .sortedByDescending { it.score }
                .take(maxResults)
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
        includePersons: Boolean,
        includeVehicles: Boolean
    ): List<Detection> {
        // Chuẩn Ultralytics: [1, 4 + numClasses, numAnchors]
        val isChannelsFirst = dim1 < dim2
        val numChannels = if (isChannelsFirst) dim1 else dim2
        val numAnchors = if (isChannelsFirst) dim2 else dim1
        val numClasses = numChannels - 4
        if (numClasses <= 0 || numAnchors <= 0) return emptyList()

        fun valueAt(channel: Int, anchor: Int): Float =
            if (isChannelsFirst) output[channel][anchor] else output[anchor][channel]

        // Tự phát hiện tọa độ (cx, cy, w, h) đang chuẩn hóa [0..1] hay pixel [0..640]
        var maxCoord = 0f
        val sampleStep = (numAnchors / 200).coerceAtLeast(1)
        var idx = 0
        while (idx < numAnchors) {
            val cx = valueAt(0, idx)
            val cy = valueAt(1, idx)
            val w = valueAt(2, idx)
            val h = valueAt(3, idx)
            val m = maxOf(cx, cy, w, h)
            if (m > maxCoord) maxCoord = m
            idx += sampleStep
        }
        val coordScaleX = if (maxCoord <= 2.0f) inputWidth.toFloat() else 1f
        val coordScaleY = if (maxCoord <= 2.0f) inputHeight.toFloat() else 1f

        val targetClasses = buildList {
            if (includePersons && CLASS_PERSON < numClasses) add(CLASS_PERSON)
            if (includeVehicles) {
                if (CLASS_BICYCLE < numClasses) add(CLASS_BICYCLE)
                if (CLASS_CAR < numClasses) add(CLASS_CAR)
                if (CLASS_MOTORCYCLE < numClasses) add(CLASS_MOTORCYCLE)
                if (CLASS_BUS < numClasses) add(CLASS_BUS)
                if (CLASS_TRUCK < numClasses) add(CLASS_TRUCK)
            }
        }
        if (targetClasses.isEmpty()) return emptyList()

        val candidates = mutableListOf<Detection>()
        for (a in 0 until numAnchors) {
            var bestClass = -1
            var bestScore = 0f
            for (cls in targetClasses) {
                val score = valueAt(4 + cls, a)
                if (score > bestScore) {
                    bestScore = score
                    bestClass = cls
                }
            }
            if (bestClass < 0) continue

            val (mappedLabel, threshold) = mapClass(bestClass) ?: continue
            if (bestScore < threshold) continue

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
            candidates.add(Detection(mappedLabel, bestScore, RectF(left, top, right, bottom)))
        }
        return candidates
    }

    private fun mapClass(classId: Int): Pair<String, Float>? = when (classId) {
        CLASS_PERSON -> "Người" to THRESH_PERSON
        CLASS_MOTORCYCLE -> "Xe máy" to THRESH_MOTORCYCLE
        CLASS_BICYCLE -> "Xe đạp" to THRESH_BICYCLE
        CLASS_CAR, CLASS_BUS, CLASS_TRUCK -> "Ô tô" to THRESH_CAR
        else -> null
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

    private fun applyPerClassNms(detections: List<Detection>, iouThreshold: Float): List<Detection> {
        val output = mutableListOf<Detection>()
        detections.groupBy { it.label }.values.forEach { group ->
            val sorted = group.sortedByDescending { it.score }
            val kept = mutableListOf<Detection>()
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
        private val MODEL_CANDIDATES = listOf(
            "yolo11s_detect.tflite",
            "yolov8s_detect.tflite"
        )
        private const val INPUT_SIZE = 640
        private const val DEFAULT_MAX_RESULTS = 50
        private const val NMS_IOU_THRESHOLD = 0.50f

        private const val CLASS_PERSON = 0
        private const val CLASS_BICYCLE = 1
        private const val CLASS_CAR = 2
        private const val CLASS_MOTORCYCLE = 3
        private const val CLASS_BUS = 5
        private const val CLASS_TRUCK = 7

        private const val THRESH_PERSON = 0.30f
        private const val THRESH_MOTORCYCLE = 0.32f
        private const val THRESH_BICYCLE = 0.35f
        private const val THRESH_CAR = 0.35f
    }
}
