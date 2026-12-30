package com.andy.smartvision.engine

import android.content.Context
import android.graphics.Bitmap
import android.graphics.RectF
import android.media.MediaCodec
import android.media.MediaCodecInfo
import android.media.MediaFormat
import android.media.MediaMetadataRetriever
import android.media.MediaMuxer
import android.net.Uri
import com.andy.smartvision.ai.DetectedPlate
import com.andy.smartvision.ai.FaceAnalyzer
import com.andy.smartvision.ai.ObjectDetectorHelper
import com.andy.smartvision.ai.PlateOcrAnalyzer
import com.andy.smartvision.model.FrameStats
import com.andy.smartvision.model.ScanConfig
import com.andy.smartvision.model.VehiclePetItem
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import java.io.File
import java.nio.ByteBuffer
import kotlin.math.hypot

class VideoFrameProcessor(
    private val context: Context,
    private val faceAnalyzer: FaceAnalyzer,
    private val objectDetector: ObjectDetectorHelper,
    private val plateOcrAnalyzer: PlateOcrAnalyzer
) {
    suspend fun processVideoToMp4(
        uri: Uri,
        outputFile: File,
        config: ScanConfig,
        targetFps: Int = 10,
        onProgress: (percent: Int) -> Unit
    ): Pair<Boolean, List<DetectedPlate>> = withContext(Dispatchers.Default) {
        val retriever = MediaMetadataRetriever()
        var encoder: MediaCodec? = null
        var muxer: MediaMuxer? = null
        val bestPlates = mutableMapOf<String, DetectedPlate>()

        try {
            retriever.setDataSource(context, uri)
            val durationMs = retriever.extractMetadata(MediaMetadataRetriever.METADATA_KEY_DURATION)
                ?.toLongOrNull() ?: return@withContext Pair(false, emptyList())
            val gpsFromMetadata = retriever.extractMetadata(MediaMetadataRetriever.METADATA_KEY_LOCATION)
                ?.trim()
                ?.takeIf { it.isNotEmpty() }
            var lastGpsFromText: String? = null

            val safeDurationMs = durationMs.coerceAtMost(90_000L)
            val sampleFrame = retriever.getFrameAtTime(0, MediaMetadataRetriever.OPTION_CLOSEST_SYNC)
                ?: return@withContext Pair(false, emptyList())

            val scale = (960f / maxOf(sampleFrame.width, sampleFrame.height)).coerceAtMost(1f)
            val width = ((sampleFrame.width * scale).toInt() / 2) * 2
            val height = ((sampleFrame.height * scale).toInt() / 2) * 2

            encoder = MediaCodec.createEncoderByType(MediaFormat.MIMETYPE_VIDEO_AVC)
            val colorFormats = try {
                encoder.codecInfo
                    .getCapabilitiesForType(MediaFormat.MIMETYPE_VIDEO_AVC)
                    .colorFormats
            } catch (_: Exception) {
                IntArray(0)
            }
            val selectedColorFormat = when {
                colorFormats.contains(MediaCodecInfo.CodecCapabilities.COLOR_FormatYUV420SemiPlanar) ->
                    MediaCodecInfo.CodecCapabilities.COLOR_FormatYUV420SemiPlanar
                colorFormats.contains(MediaCodecInfo.CodecCapabilities.COLOR_FormatYUV420Planar) ->
                    MediaCodecInfo.CodecCapabilities.COLOR_FormatYUV420Planar
                else -> MediaCodecInfo.CodecCapabilities.COLOR_FormatYUV420Flexible
            }
            val usePlanarI420 = selectedColorFormat == MediaCodecInfo.CodecCapabilities.COLOR_FormatYUV420Planar

            val format = MediaFormat.createVideoFormat(MediaFormat.MIMETYPE_VIDEO_AVC, width, height).apply {
                setInteger(MediaFormat.KEY_COLOR_FORMAT, selectedColorFormat)
                setInteger(MediaFormat.KEY_BIT_RATE, width * height * 4)
                setInteger(MediaFormat.KEY_FRAME_RATE, targetFps)
                setInteger(MediaFormat.KEY_I_FRAME_INTERVAL, 2)
            }

            encoder.configure(format, null, null, MediaCodec.CONFIGURE_FLAG_ENCODE)
            encoder.start()

            muxer = MediaMuxer(outputFile.absolutePath, MediaMuxer.OutputFormat.MUXER_OUTPUT_MPEG_4)
            var trackIndex = -1
            var muxerStarted = false
            val bufferInfo = MediaCodec.BufferInfo()

            val stepMs = (1000L / targetFps).coerceAtLeast(33L)
            val totalFrames = (safeDurationMs / stepMs).toInt().coerceAtLeast(1)

            var nextTrackId = 1
            var prevTrackedObjects = emptyList<VehiclePetItem>()
            var cachedPlates = emptyList<DetectedPlate>()

            for (i in 0 until totalFrames) {
                val timeUs = (i * stepMs) * 1000L
                val rawFrame = retriever.getFrameAtTime(timeUs, MediaMetadataRetriever.OPTION_CLOSEST) ?: continue
                val resized = Bitmap.createScaledBitmap(rawFrame, width, height, true)

                val faces = if (config.detectFaces) faceAnalyzer.detectFaces(resized, false) else emptyList()
                val rawObjects = if (config.detectFaces || config.detectVehiclesAndPets) {
                    objectDetector.detect(
                        bitmap = resized,
                        detectColor = config.detectBrandAndColor,
                        includePersons = config.detectFaces,
                        includeVehicles = config.detectVehiclesAndPets
                    )
                } else emptyList()

                // Tracker đơn giản theo IoU / khoảng cách tâm để giữ ổn định ID & màu giữa các frame
                val (trackedObjects, updatedNextId) = stabilizeTracks(prevTrackedObjects, rawObjects, nextTrackId)
                prevTrackedObjects = trackedObjects
                nextTrackId = updatedNextId

                val carsList = trackedObjects.filter { it.label == "Ô tô" }
                val carBoxes = carsList.map { it.box }

                // Chạy OCR theo chu kỳ mỗi 3 frame (tắt xoay ±20° để giữ tốc độ video)
                val shouldRunOcr = config.detectPlatesAndOcr && (i % 3 == 0 || cachedPlates.isEmpty())
                val plates: List<DetectedPlate> = if (!config.detectPlatesAndOcr) {
                    emptyList()
                } else if (shouldRunOcr) {
                    val ocrResult = plateOcrAnalyzer.analyzePlates(
                        bitmap = resized,
                        carBoxes = carBoxes,
                        enableRotationFallback = false
                    )
                    if (!ocrResult.gpsFromText.isNullOrBlank()) {
                        lastGpsFromText = ocrResult.gpsFromText
                    }
                    val newPlates = ocrResult.plates
                    newPlates.forEach { p ->
                        val existing = bestPlates[p.text]
                        if (existing == null || p.sharpness > existing.sharpness) {
                            if (existing != null && existing.zoomedCrop !== p.zoomedCrop && !existing.zoomedCrop.isRecycled) {
                                existing.zoomedCrop.recycle()
                            }
                            bestPlates[p.text] = p
                        }
                    }

                    // Recycle các crop cũ của cachedPlates nếu không còn trong newPlates hoặc bestPlates
                    val oldCache = cachedPlates
                    cachedPlates = newPlates
                    oldCache.forEach { old ->
                        val keptInNew = newPlates.any { it.zoomedCrop === old.zoomedCrop }
                        val keptInBest = bestPlates.values.any { it.zoomedCrop === old.zoomedCrop }
                        if (!keptInNew && !keptInBest && !old.zoomedCrop.isRecycled) {
                            old.zoomedCrop.recycle()
                        }
                    }
                    cachedPlates
                } else {
                    // Chống trôi nhãn biển số: bỏ vẽ biển cũ nếu khung Ô tô tương ứng đã biến mất
                    if (config.detectVehiclesAndPets) {
                        cachedPlates.filter { plate ->
                            carBoxes.any { carBox ->
                                val padX = carBox.width() * 0.12f
                                val padY = carBox.height() * 0.12f
                                val expanded = RectF(carBox.left - padX, carBox.top - padY, carBox.right + padX, carBox.bottom + padY)
                                expanded.contains(plate.box.centerX(), plate.box.centerY())
                            }
                        }
                    } else {
                        cachedPlates
                    }
                }

                val persons = trackedObjects.filter { it.label == "Người" }
                val unmatchedFaces = faces.count { f ->
                    persons.none { p -> p.box.contains(f.box.centerX(), f.box.centerY()) }
                }
                val cars = trackedObjects.count { it.label == "Ô tô" }
                val motorbikes = trackedObjects.count { it.label == "Xe máy" }
                val bicycles = trackedObjects.count { it.label == "Xe đạp" }

                val stats = FrameStats(
                    personCount = persons.size + unmatchedFaces,
                    vehicleCount = cars + motorbikes + bicycles,
                    carCount = cars,
                    motorbikeCount = motorbikes,
                    bicycleCount = bicycles,
                    plateCount = plates.size
                )

                val drawn = OverlayDrawer.drawOverlays(
                    source = resized,
                    faces = faces,
                    vehicles = trackedObjects,
                    plates = plates,
                    stats = stats,
                    config = config,
                    gpsText = gpsFromMetadata ?: lastGpsFromText
                )

                val yuv = if (usePlanarI420) bitmapToI420(drawn, width, height) else bitmapToNv12(drawn, width, height)
                val inIndex = encoder.dequeueInputBuffer(10_000)
                if (inIndex >= 0) {
                    val inBuf: ByteBuffer? = encoder.getInputBuffer(inIndex)
                    inBuf?.clear()
                    inBuf?.put(yuv)
                    encoder.queueInputBuffer(inIndex, 0, yuv.size, timeUs, 0)
                }

                drainEncoder(
                    encoder = encoder,
                    muxer = muxer,
                    bufferInfo = bufferInfo,
                    endOfStream = false,
                    trackIndex = trackIndex,
                    muxerStarted = muxerStarted
                ) { idx ->
                    trackIndex = idx
                    muxerStarted = true
                }

                if (rawFrame !== resized && !rawFrame.isRecycled) rawFrame.recycle()
                if (resized !== drawn && !resized.isRecycled) resized.recycle()
                if (!drawn.isRecycled) drawn.recycle()

                val percent = (((i + 1).toFloat() / totalFrames) * 100).toInt().coerceIn(0, 100)
                withContext(Dispatchers.Main) { onProgress(percent) }
            }

            val inIndex = encoder.dequeueInputBuffer(10_000)
            if (inIndex >= 0) {
                encoder.queueInputBuffer(inIndex, 0, 0, safeDurationMs * 1000L, MediaCodec.BUFFER_FLAG_END_OF_STREAM)
            }
            drainEncoder(
                encoder = encoder,
                muxer = muxer,
                bufferInfo = bufferInfo,
                endOfStream = true,
                trackIndex = trackIndex,
                muxerStarted = muxerStarted
            ) { idx ->
                trackIndex = idx
                muxerStarted = true
            }

            // Sau khi kết thúc toàn bộ video, dọn các crop còn sót trong cachedPlates không thuộc bestPlates
            cachedPlates.forEach { p ->
                val keptInBest = bestPlates.values.any { it.zoomedCrop === p.zoomedCrop }
                if (!keptInBest && !p.zoomedCrop.isRecycled) {
                    p.zoomedCrop.recycle()
                }
            }

            Pair(muxerStarted && trackIndex >= 0, bestPlates.values.toList())
        } catch (_: Exception) {
            Pair(false, emptyList())
        } finally {
            try { retriever.release() } catch (_: Exception) {}
            try { encoder?.stop(); encoder?.release() } catch (_: Exception) {}
            try { muxer?.stop(); muxer?.release() } catch (_: Exception) {}
        }
    }

    private fun stabilizeTracks(
        previous: List<VehiclePetItem>,
        current: List<VehiclePetItem>,
        startNextId: Int
    ): Pair<List<VehiclePetItem>, Int> {
        var nextId = startNextId
        val usedPrev = BooleanArray(previous.size)
        val tracked = current.map { cur ->
            var bestIdx = -1
            var bestScore = 0f
            for (j in previous.indices) {
                if (usedPrev[j] || previous[j].label != cur.label) continue
                val iou = computeIoU(previous[j].box, cur.box)
                val dist = hypot(
                    cur.box.centerX() - previous[j].box.centerX(),
                    cur.box.centerY() - previous[j].box.centerY()
                )
                val maxDist = maxOf(cur.box.width(), cur.box.height()) * 0.65f
                val score = if (iou > 0.25f) iou else if (dist < maxDist) (1f - dist / maxDist) * 0.25f else 0f
                if (score > bestScore) {
                    bestScore = score
                    bestIdx = j
                }
            }
            if (bestIdx >= 0) {
                usedPrev[bestIdx] = true
                val prev = previous[bestIdx]
                // Giữ ổn định trackingId và giữ màu/hãng cũ nếu frame hiện tại không rõ
                cur.copy(
                    trackingId = prev.trackingId,
                    colorName = if (cur.colorName.isNullOrBlank() || cur.colorName == "KhongRo") prev.colorName else cur.colorName,
                    brandName = cur.brandName ?: prev.brandName
                )
            } else {
                cur.copy(trackingId = nextId++)
            }
        }
        return Pair(tracked, nextId)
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

    private fun drainEncoder(
        encoder: MediaCodec,
        muxer: MediaMuxer,
        bufferInfo: MediaCodec.BufferInfo,
        endOfStream: Boolean,
        trackIndex: Int,
        muxerStarted: Boolean,
        onTrackAdded: (Int) -> Unit
    ) {
        var currentTrackIndex = trackIndex
        var isStarted = muxerStarted
        while (true) {
            val outIndex = encoder.dequeueOutputBuffer(bufferInfo, 10_000)
            when {
                outIndex == MediaCodec.INFO_TRY_AGAIN_LATER -> if (!endOfStream) break
                outIndex == MediaCodec.INFO_OUTPUT_FORMAT_CHANGED -> {
                    if (!isStarted) {
                        val newTrack = muxer.addTrack(encoder.outputFormat)
                        muxer.start()
                        currentTrackIndex = newTrack
                        isStarted = true
                        onTrackAdded(newTrack)
                    }
                }
                outIndex >= 0 -> {
                    val outBuf = encoder.getOutputBuffer(outIndex) ?: continue
                    if (bufferInfo.flags and MediaCodec.BUFFER_FLAG_CODEC_CONFIG != 0) bufferInfo.size = 0
                    if (bufferInfo.size != 0 && isStarted && currentTrackIndex >= 0) {
                        outBuf.position(bufferInfo.offset)
                        outBuf.limit(bufferInfo.offset + bufferInfo.size)
                        muxer.writeSampleData(currentTrackIndex, outBuf, bufferInfo)
                    }
                    encoder.releaseOutputBuffer(outIndex, false)
                    if (bufferInfo.flags and MediaCodec.BUFFER_FLAG_END_OF_STREAM != 0) break
                }
            }
        }
    }

    private fun bitmapToNv12(bitmap: Bitmap, w: Int, h: Int): ByteArray {
        val argb = IntArray(w * h)
        bitmap.getPixels(argb, 0, w, 0, 0, w, h)
        val yuv = ByteArray(w * h * 3 / 2)
        var yIndex = 0
        var uvIndex = w * h

        for (j in 0 until h) {
            for (i in 0 until w) {
                val c = argb[j * w + i]
                val r = (c shr 16) and 0xFF
                val g = (c shr 8) and 0xFF
                val b = c and 0xFF

                val y = ((66 * r + 129 * g + 25 * b + 128) shr 8) + 16
                yuv[yIndex++] = y.coerceIn(0, 255).toByte()

                if (j % 2 == 0 && i % 2 == 0) {
                    val u = ((-38 * r - 74 * g + 112 * b + 128) shr 8) + 128
                    val v = ((112 * r - 94 * g - 18 * b + 128) shr 8) + 128
                    yuv[uvIndex++] = u.coerceIn(0, 255).toByte()
                    yuv[uvIndex++] = v.coerceIn(0, 255).toByte()
                }
            }
        }
        return yuv
    }

    private fun bitmapToI420(bitmap: Bitmap, w: Int, h: Int): ByteArray {
        val argb = IntArray(w * h)
        bitmap.getPixels(argb, 0, w, 0, 0, w, h)
        val frameSize = w * h
        val qFrameSize = frameSize / 4
        val yuv = ByteArray(frameSize * 3 / 2)
        var yIndex = 0
        var uIndex = frameSize
        var vIndex = frameSize + qFrameSize

        for (j in 0 until h) {
            for (i in 0 until w) {
                val c = argb[j * w + i]
                val r = (c shr 16) and 0xFF
                val g = (c shr 8) and 0xFF
                val b = c and 0xFF

                val y = ((66 * r + 129 * g + 25 * b + 128) shr 8) + 16
                yuv[yIndex++] = y.coerceIn(0, 255).toByte()

                if (j % 2 == 0 && i % 2 == 0) {
                    val u = ((-38 * r - 74 * g + 112 * b + 128) shr 8) + 128
                    val v = ((112 * r - 94 * g - 18 * b + 128) shr 8) + 128
                    yuv[uIndex++] = u.coerceIn(0, 255).toByte()
                    yuv[vIndex++] = v.coerceIn(0, 255).toByte()
                }
            }
        }
        return yuv
    }
}
