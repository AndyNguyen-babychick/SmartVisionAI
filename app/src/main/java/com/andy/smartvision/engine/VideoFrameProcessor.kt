package com.andy.smartvision.engine

import android.content.Context
import android.graphics.Bitmap
import android.graphics.PointF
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

            val safeDurationMs = durationMs.coerceAtMost(90_000L)
            val sampleFrame = retriever.getFrameAtTime(0, MediaMetadataRetriever.OPTION_CLOSEST_SYNC)
                ?: return@withContext Pair(false, emptyList())

            val scale = (960f / maxOf(sampleFrame.width, sampleFrame.height)).coerceAtMost(1f)
            val width = ((sampleFrame.width * scale).toInt() / 2) * 2
            val height = ((sampleFrame.height * scale).toInt() / 2) * 2

            val format = MediaFormat.createVideoFormat(MediaFormat.MIMETYPE_VIDEO_AVC, width, height).apply {
                setInteger(MediaFormat.KEY_COLOR_FORMAT, MediaCodecInfo.CodecCapabilities.COLOR_FormatYUV420Flexible)
                setInteger(MediaFormat.KEY_BIT_RATE, width * height * 4)
                setInteger(MediaFormat.KEY_FRAME_RATE, targetFps)
                setInteger(MediaFormat.KEY_I_FRAME_INTERVAL, 2)
            }

            encoder = MediaCodec.createEncoderByType(MediaFormat.MIMETYPE_VIDEO_AVC).apply {
                configure(format, null, null, MediaCodec.CONFIGURE_FLAG_ENCODE)
                start()
            }

            muxer = MediaMuxer(outputFile.absolutePath, MediaMuxer.OutputFormat.MUXER_OUTPUT_MPEG_4)
            var trackIndex = -1
            var muxerStarted = false
            val bufferInfo = MediaCodec.BufferInfo()

            val stepMs = (1000L / targetFps).coerceAtLeast(33L)
            val totalFrames = (safeDurationMs / stepMs).toInt().coerceAtLeast(1)
            val virtualLine = if (config.useVirtualLine) {
                Pair(PointF(0f, height * 0.65f), PointF(width.toFloat(), height * 0.65f))
            } else null

            for (i in 0 until totalFrames) {
                val timeUs = (i * stepMs) * 1000L
                val rawFrame = retriever.getFrameAtTime(timeUs, MediaMetadataRetriever.OPTION_CLOSEST) ?: continue
                val resized = Bitmap.createScaledBitmap(rawFrame, width, height, true)

                val faces = if (config.detectFaces) {
                    faceAnalyzer.detectFaces(resized, config.classifyAgeGender)
                } else emptyList()

                val objects = if (config.detectVehiclesAndPets) {
                    objectDetector.detect(resized, config.detectBrandAndColor)
                } else emptyList()

                val plates = if (config.detectPlatesAndOcr) {
                    plateOcrAnalyzer.detectPlates(resized)
                } else emptyList()

                plates.forEach { p ->
                    val existing = bestPlates[p.text]
                    if (existing == null || p.sharpness > existing.sharpness) {
                        bestPlates[p.text] = p
                    }
                }

                val cars = objects.count { it.label == "Ô tô" }
                val motorbikes = objects.count { it.label == "Xe máy" }
                val bicycles = objects.count { it.label == "Xe đạp" }
                val pets = objects.count { it.label == "Chó" || it.label == "Mèo" }
                val personsFromObj = objects.count { it.label == "Người" }

                val stats = FrameStats(
                    personCount = maxOf(faces.size, personsFromObj),
                    vehicleCount = cars + motorbikes + bicycles,
                    carCount = cars,
                    motorbikeCount = motorbikes,
                    bicycleCount = bicycles,
                    petCount = pets,
                    plateCount = plates.size
                )

                val drawn = OverlayDrawer.drawOverlays(
                    source = resized,
                    faces = faces,
                    vehicles = objects,
                    plateBoxes = plates.map { Pair(it.box, it.text) },
                    stats = stats,
                    config = config,
                    virtualLine = virtualLine
                )

                val yuv = bitmapToNv12(drawn, width, height)
                val inIndex = encoder.dequeueInputBuffer(10_000)
                if (inIndex >= 0) {
                    val inBuf: ByteBuffer? = encoder.getInputBuffer(inIndex)
                    inBuf?.clear()
                    inBuf?.put(yuv)
                    encoder.queueInputBuffer(inIndex, 0, yuv.size, timeUs, 0)
                }

                drainEncoder(encoder, muxer, bufferInfo, false) { idx ->
                    trackIndex = idx
                    muxerStarted = true
                }

                rawFrame.recycle()
                resized.recycle()
                drawn.recycle()

                val percent = (((i + 1).toFloat() / totalFrames) * 100).toInt().coerceIn(0, 100)
                withContext(Dispatchers.Main) { onProgress(percent) }
            }

            val inIndex = encoder.dequeueInputBuffer(10_000)
            if (inIndex >= 0) {
                encoder.queueInputBuffer(inIndex, 0, 0, safeDurationMs * 1000L, MediaCodec.BUFFER_FLAG_END_OF_STREAM)
            }
            drainEncoder(encoder, muxer, bufferInfo, true) { idx ->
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
        onTrackAdded: (Int) -> Unit
    ) {
        var added = false
        while (true) {
            val outIndex = encoder.dequeueOutputBuffer(bufferInfo, 10_000)
            when {
                outIndex == MediaCodec.INFO_TRY_AGAIN_LATER -> {
                    if (!endOfStream) break
                }
                outIndex == MediaCodec.INFO_OUTPUT_FORMAT_CHANGED -> {
                    if (!added) {
                        val newTrack = muxer.addTrack(encoder.outputFormat)
                        muxer.start()
                        onTrackAdded(newTrack)
                        added = true
                    }
                }
                outIndex >= 0 -> {
                    val outBuf = encoder.getOutputBuffer(outIndex) ?: continue
                    if (bufferInfo.flags and MediaCodec.BUFFER_FLAG_CODEC_CONFIG != 0) {
                        bufferInfo.size = 0
                    }
                    if (bufferInfo.size != 0) {
                        outBuf.position(bufferInfo.offset)
                        outBuf.limit(bufferInfo.offset + bufferInfo.size)
                        muxer.writeSampleData(0, outBuf, bufferInfo)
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
}
