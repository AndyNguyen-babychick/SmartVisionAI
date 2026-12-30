package com.andy.smartvision.ui

import android.Manifest
import android.content.ContentValues
import android.content.Intent
import android.content.pm.PackageManager
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.media.ExifInterface
import android.media.MediaMetadataRetriever
import android.net.Uri
import android.os.Build
import android.os.Bundle
import android.provider.MediaStore
import android.view.View
import android.widget.Toast
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AppCompatActivity
import androidx.core.content.ContextCompat
import androidx.lifecycle.lifecycleScope
import com.andy.smartvision.ai.DetectedPlate
import com.andy.smartvision.ai.FaceAnalyzer
import com.andy.smartvision.ai.ObjectDetectorHelper
import com.andy.smartvision.ai.PlateOcrAnalyzer
import com.andy.smartvision.databinding.ActivityMainBinding
import com.andy.smartvision.engine.OverlayDrawer
import com.andy.smartvision.engine.VideoFrameProcessor
import com.andy.smartvision.model.FrameStats
import com.andy.smartvision.model.ScanConfig
import com.andy.smartvision.model.ScanPreset
import com.andy.smartvision.util.SessionStorage
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.io.File

class MainActivity : AppCompatActivity() {

    private lateinit var binding: ActivityMainBinding
    private lateinit var faceAnalyzer: FaceAnalyzer
    private lateinit var plateOcrAnalyzer: PlateOcrAnalyzer
    private lateinit var objectDetector: ObjectDetectorHelper
    private lateinit var videoProcessor: VideoFrameProcessor
    private lateinit var storage: SessionStorage

    private var selectedUri: Uri? = null
    private var isVideoSelected: Boolean = false
    private var lastResultBitmap: Bitmap? = null
    private var lastResultVideoFile: File? = null
    private var lastDetectedPlates: List<DetectedPlate> = emptyList()
    private var lastSessionDir: File? = null

    private val cameraPermissionLauncher = registerForActivityResult(ActivityResultContracts.RequestPermission()) { granted ->
        if (granted) {
            startActivity(Intent(this, CameraActivity::class.java))
        } else {
            Toast.makeText(this, "Cần cấp quyền Camera để dùng chế độ Quay.", Toast.LENGTH_SHORT).show()
        }
    }

    private val pickImageLauncher = registerForActivityResult(ActivityResultContracts.GetContent()) { uri ->
        if (uri != null) {
            selectedUri = uri
            isVideoSelected = false
            lastResultVideoFile = null
            binding.btnSaveResult.visibility = View.GONE
            binding.ivPreview.setImageURI(uri)
            binding.tvStatus.text = "Đã chọn ẢNH. Sẵn sàng phân tích!"
        }
    }

    private val pickVideoLauncher = registerForActivityResult(ActivityResultContracts.GetContent()) { uri ->
        if (uri != null) {
            val durationMs = getVideoDurationMs(uri)
            if (durationMs > 90_000L) {
                selectedUri = null
                binding.tvStatus.text = "Lỗi: Video dài ${durationMs / 1000}s (vượt quá 90 giây). Vui lòng chọn video ≤ 90s."
            } else {
                selectedUri = uri
                isVideoSelected = true
                lastResultBitmap = null
                binding.btnSaveResult.visibility = View.GONE
                binding.tvStatus.text = "Đã chọn VIDEO (${durationMs / 1000}s). Sẵn sàng phân tích!"
            }
        }
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        binding = ActivityMainBinding.inflate(layoutInflater)
        setContentView(binding.root)

        faceAnalyzer = FaceAnalyzer()
        plateOcrAnalyzer = PlateOcrAnalyzer(this)
        objectDetector = ObjectDetectorHelper(this)
        videoProcessor = VideoFrameProcessor(this, faceAnalyzer, objectDetector, plateOcrAnalyzer)
        storage = SessionStorage(this)

        setupButtons()
    }

    private fun setupButtons() {
        binding.btnPickImage.setOnClickListener { pickImageLauncher.launch("image/*") }
        binding.btnPickVideo.setOnClickListener { pickVideoLauncher.launch("video/*") }
        binding.btnOpenCamera.setOnClickListener { openCameraMode() }

        binding.btnPresetTraffic.setOnClickListener { applyPreset(ScanPreset.TRAFFIC) }
        binding.btnPresetSecurity.setOnClickListener { applyPreset(ScanPreset.SECURITY) }
        binding.btnPresetFull.setOnClickListener { applyPreset(ScanPreset.FULL_AI) }

        binding.btnProcess.setOnClickListener {
            val uri = selectedUri
            if (uri == null) {
                binding.tvStatus.text = "Vui lòng chọn ẢNH hoặc VIDEO (≤ 90s) trước!"
                return@setOnClickListener
            }
            if (isVideoSelected) processFullVideo(uri) else processImage(uri)
        }

        binding.btnSaveResult.setOnClickListener {
            val dir = lastSessionDir ?: return@setOnClickListener
            if (isVideoSelected) {
                lastResultVideoFile?.takeIf { it.exists() }?.let { saveVideoToGallery(it, dir) }
            } else {
                lastResultBitmap?.let { saveConfirmedResult(it, dir) }
            }
        }
    }

    private fun openCameraMode() {
        val granted = ContextCompat.checkSelfPermission(this, Manifest.permission.CAMERA) ==
            PackageManager.PERMISSION_GRANTED
        if (granted) {
            startActivity(Intent(this, CameraActivity::class.java))
        } else {
            cameraPermissionLauncher.launch(Manifest.permission.CAMERA)
        }
    }

    private fun applyPreset(preset: ScanPreset) {
        val cfg = ScanConfig.fromPreset(preset)
        binding.swFaces.isChecked = cfg.detectFaces
        binding.swVehicles.isChecked = cfg.detectVehiclesAndPets
        binding.swPlates.isChecked = cfg.detectPlatesAndOcr
        binding.swBrandColor.isChecked = cfg.detectBrandAndColor
        binding.swWatermark.isChecked = cfg.showWatermark
        binding.tvStatus.text = "Đã áp dụng Preset: ${preset.name}"
    }

    private fun currentConfig(): ScanConfig = ScanConfig(
        detectFaces = binding.swFaces.isChecked,
        classifyAgeGender = false,
        detectVehiclesAndPets = binding.swVehicles.isChecked,
        detectPlatesAndOcr = binding.swPlates.isChecked,
        detectBrandAndColor = binding.swBrandColor.isChecked,
        useVirtualLine = false,
        showWatermark = binding.swWatermark.isChecked
    )

    private fun processImage(uri: Uri) {
        val config = currentConfig()
        binding.tvStatus.text = "Đang phân tích ảnh..."
        binding.btnProcess.isEnabled = false
        binding.btnSaveResult.visibility = View.GONE

        lifecycleScope.launch {
            val result = withContext(Dispatchers.Default) {
                val bitmap = decodeScaledBitmap(uri, maxSide = 2048)
                    ?: return@withContext null

                val faces = if (config.detectFaces) faceAnalyzer.detectFaces(bitmap, false) else emptyList()
                val objects = if (config.detectFaces || config.detectVehiclesAndPets) {
                    objectDetector.detect(
                        bitmap = bitmap,
                        detectColor = config.detectBrandAndColor,
                        includePersons = config.detectFaces,
                        includeVehicles = config.detectVehiclesAndPets
                    )
                } else emptyList()
                val carBoxes = objects.filter { it.label == "Ô tô" }.map { it.box }
                val ocrResult = if (config.detectPlatesAndOcr) {
                    plateOcrAnalyzer.analyzePlates(
                        bitmap = bitmap,
                        carBoxes = carBoxes,
                        enableRotationFallback = true
                    )
                } else null
                val plates = ocrResult?.plates ?: emptyList()
                val gpsText = readExifGps(uri) ?: ocrResult?.gpsFromText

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

                val aiBitmap = OverlayDrawer.drawOverlays(
                    source = bitmap,
                    faces = faces,
                    vehicles = objects,
                    plates = plates,
                    stats = stats,
                    config = config,
                    gpsText = gpsText
                )
                Pair(aiBitmap, plates)
            }

            binding.btnProcess.isEnabled = true
            if (result != null) {
                lastResultBitmap = result.first
                lastDetectedPlates = result.second
                lastSessionDir = storage.createSessionDir("IMG")
                binding.ivPreview.setImageBitmap(result.first)
                binding.btnSaveResult.text = "LƯU ẢNH (SAVE)"
                binding.btnSaveResult.visibility = View.VISIBLE
                binding.tvStatus.text = "✅ Phân tích xong! Kiểm tra kết quả rồi bấm LƯU ẢNH."
            } else {
                binding.tvStatus.text = "Không thể đọc file ảnh đã chọn."
            }
        }
    }

    private fun processFullVideo(uri: Uri) {
        val config = currentConfig()
        binding.tvStatus.text = "Đang phân tích video: 0%..."
        binding.btnProcess.isEnabled = false
        binding.btnSaveResult.visibility = View.GONE

        lifecycleScope.launch {
            val sessionDir = storage.createSessionDir("VID")
            val outputFile = File(sessionDir, "${sessionDir.name}_AI.mp4")

            val (ok, plates) = videoProcessor.processVideoToMp4(
                uri = uri,
                outputFile = outputFile,
                config = config,
                targetFps = 10
            ) { percent ->
                binding.tvStatus.text = "Đang tracking video: $percent%"
            }

            binding.btnProcess.isEnabled = true
            if (ok && outputFile.exists()) {
                lastSessionDir = sessionDir
                lastResultVideoFile = outputFile
                lastDetectedPlates = plates
                binding.btnSaveResult.text = "LƯU VIDEO (.MP4)"
                binding.btnSaveResult.visibility = View.VISIBLE
                binding.tvStatus.text = "✅ Ghép xong video (.mp4)! Bắt được ${plates.size} số xe."
            } else {
                binding.tvStatus.text = "❌ Không thể xuất video .mp4. Hãy thử video ngắn hơn."
            }
        }
    }

    private fun saveConfirmedResult(bitmap: Bitmap, sessionDir: File) {
        lifecycleScope.launch(Dispatchers.IO) {
            selectedUri?.let { storage.copyRawFromUri(sessionDir, it, false) }
            storage.saveAiBitmap(sessionDir, bitmap)
            saveBitmapToGallery(bitmap, "${sessionDir.name}_AI.jpg", "Pictures/SmartVisionAI")
            lastDetectedPlates.forEach { p ->
                if (!p.zoomedCrop.isRecycled) {
                    storage.savePlateBestShot(sessionDir, p.zoomedCrop, p.text, "", "")
                    saveBitmapToGallery(p.zoomedCrop, "${p.text}_ZOOM.jpg", "Pictures/SmartVisionAI/Plates")
                }
            }

            withContext(Dispatchers.Main) {
                binding.tvStatus.text = "💾 Đã lưu ảnh & ${lastDetectedPlates.size} biển số vào Pictures/SmartVisionAI"
                Toast.makeText(this@MainActivity, "Đã lưu ảnh thành công!", Toast.LENGTH_SHORT).show()
            }
        }
    }

    private fun saveVideoToGallery(videoFile: File, sessionDir: File) {
        lifecycleScope.launch(Dispatchers.IO) {
            selectedUri?.let { storage.copyRawFromUri(sessionDir, it, true) }
            val filename = "${sessionDir.name}_AI.mp4"
            val values = ContentValues().apply {
                put(MediaStore.Video.Media.DISPLAY_NAME, filename)
                put(MediaStore.Video.Media.MIME_TYPE, "video/mp4")
                if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
                    put(MediaStore.Video.Media.RELATIVE_PATH, "Movies/SmartVisionAI")
                }
            }
            val uri = contentResolver.insert(MediaStore.Video.Media.EXTERNAL_CONTENT_URI, values)
            uri?.let { dest ->
                contentResolver.openOutputStream(dest)?.use { out ->
                    videoFile.inputStream().use { input -> input.copyTo(out) }
                }
            }

            lastDetectedPlates.forEach { p ->
                if (!p.zoomedCrop.isRecycled) {
                    storage.savePlateBestShot(sessionDir, p.zoomedCrop, p.text, "", "")
                    saveBitmapToGallery(p.zoomedCrop, "${p.text}_ZOOM.jpg", "Pictures/SmartVisionAI/Plates")
                }
            }

            withContext(Dispatchers.Main) {
                binding.tvStatus.text = "💾 Đã lưu video & ${lastDetectedPlates.size} biển số vào Movies/SmartVisionAI/$filename"
                Toast.makeText(this@MainActivity, "Đã lưu video thành công!", Toast.LENGTH_SHORT).show()
            }
        }
    }

    private fun readExifGps(uri: Uri): String? = try {
        contentResolver.openInputStream(uri)?.use { stream ->
            val exif = ExifInterface(stream)
            val latLong = FloatArray(2)
            @Suppress("DEPRECATION")
            val hasGps = exif.getLatLong(latLong)
            if (hasGps) {
                String.format(java.util.Locale.US, "%.6f, %.6f", latLong[0], latLong[1])
            } else {
                null
            }
        }
    } catch (_: Exception) {
        null
    }

    private fun decodeScaledBitmap(uri: Uri, maxSide: Int): Bitmap? {
        val boundsOpts = BitmapFactory.Options().apply { inJustDecodeBounds = true }
        contentResolver.openInputStream(uri)?.use { stream ->
            BitmapFactory.decodeStream(stream, null, boundsOpts)
        }
        if (boundsOpts.outWidth <= 0 || boundsOpts.outHeight <= 0) return null

        var sampleSize = 1
        while (maxOf(boundsOpts.outWidth / sampleSize, boundsOpts.outHeight / sampleSize) > maxSide) {
            sampleSize *= 2
        }

        val decodeOpts = BitmapFactory.Options().apply { inSampleSize = sampleSize }
        // Mở lại InputStream lần thứ 2 để decode bitmap thật
        val decoded = contentResolver.openInputStream(uri)?.use { stream ->
            BitmapFactory.decodeStream(stream, null, decodeOpts)
        } ?: return null

        val longest = maxOf(decoded.width, decoded.height)
        if (longest <= maxSide) return decoded

        val ratio = maxSide.toFloat() / longest.toFloat()
        val targetW = (decoded.width * ratio).toInt().coerceAtLeast(1)
        val targetH = (decoded.height * ratio).toInt().coerceAtLeast(1)
        val scaled = Bitmap.createScaledBitmap(decoded, targetW, targetH, true)
        if (scaled !== decoded && !decoded.isRecycled) decoded.recycle()
        return scaled
    }

    private fun saveBitmapToGallery(bitmap: Bitmap, filename: String, relativePath: String) {
        val values = ContentValues().apply {
            put(MediaStore.Images.Media.DISPLAY_NAME, filename)
            put(MediaStore.Images.Media.MIME_TYPE, "image/jpeg")
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
                put(MediaStore.Images.Media.RELATIVE_PATH, relativePath)
            }
        }
        val uri = contentResolver.insert(MediaStore.Images.Media.EXTERNAL_CONTENT_URI, values)
        uri?.let {
            contentResolver.openOutputStream(it)?.use { out ->
                bitmap.compress(Bitmap.CompressFormat.JPEG, 95, out)
            }
        }
    }

    private fun getVideoDurationMs(uri: Uri): Long {
        val retriever = MediaMetadataRetriever()
        return try {
            retriever.setDataSource(this, uri)
            retriever.extractMetadata(MediaMetadataRetriever.METADATA_KEY_DURATION)?.toLongOrNull() ?: 0L
        } catch (_: Exception) {
            0L
        } finally {
            retriever.release()
        }
    }

    override fun onDestroy() {
        faceAnalyzer.close()
        plateOcrAnalyzer.close()
        objectDetector.close()
        super.onDestroy()
    }
}
