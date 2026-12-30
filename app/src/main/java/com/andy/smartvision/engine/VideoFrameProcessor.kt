package com.andy.smartvision.engine

import android.content.Context
import android.graphics.Bitmap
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
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import java.io.File
import java.nio.ByteBuffer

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

            for (i in 0 until totalFrames) {
                val timeUs = (i * stepMs) * 1000L
                val rawFrame = retriever.getFrameAtTime(timeUs, MediaMetadataRetriever.OPTION_CLOSEST) ?: continue
                val resized = Bitmap.createScaledBitmap(rawFrame, width, height, true)

                val faces = if (config.detectFaces) faceAnalyzer.detectFaces(resized, false) else emptyList()
                val objects = if (config.detectFaces || config.detectVehiclesAndPets) {
                    objectDetector.detect(
                        bitmap = resized,
                        detectColor = config.detectBrandAndColor,
                        includePersons = config.detectFaces,
                        includeVehicles = config.detectVehiclesAndPets
                    )
                } else emptyList()
                val ocrResult = if (config.detectPlatesAndOcr) plateOcrAnalyzer.analyzePlates(resized) else null
                val plates = ocrResult?.plates ?: emptyList()
                if (!ocrResult?.gpsFromText.isNullOrBlank()) {
                    lastGpsFromText = ocrResult?.gpsFromText
                }

                plates.forEach { p ->
                    val existing = bestPlates[p.text]
                    if (existing == null || p.sharpness > existing.sharpness) {
                        if (existing != null && existing.zoomedCrop !== p.zoomedCrop && !existing.zoomedCrop.isRecycled) {
                            existing.zoomedCrop.recycle()
                        }
                        bestPlates[p.text] = p
                    }
                }

                val persons = objects.filter { it.label == "Người" }
                val unmatchedFaces = faces.count { f ->
                    persons.none { p -> p.box.contains(f.box.centerX(), f.box.centerY()) }
                }
                val cars = objects.count { it.label == "Ô tô" }
                val motorbikes = objects.count { it.label == "Xe máy" }
                val bicycles = objects.count { it.label == "Xe đạp" }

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
                    vehicles = objects,
                    plates = plates,
                    stats = stats,
                    config = config,
                    gpsText = gpsFromMetadata ?: lastGpsFromText
                )

                // Chỉ recycle các crop không được giữ trong bestPlates SAU KHI đã vẽ xong overlay
                plates.forEach { p ->
                    val isKept = bestPlates.values.any { it.zoomedCrop === p.zoomedCrop }
                    if (!isKept && !p.zoomedCrop.isRecycled) {
                        p.zoomedCrop.recycle()
                    }
                }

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

            Pair(muxerStarted && trackIndex >= 0, bestPlates.values.toList())
        } catch (_: Exception) {
            Pair(false, emptyList())
        } finally {
            try { retriever.release() } catch (_: Exception) {}
            try { encoder?.stop(); encoder?.release() } catch (_: Exception) {}
            try { muxer?.stop(); muxer?.release() } catch (_: Exception) {}
        }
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
