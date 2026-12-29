package com.andy.smartvision.ui

import android.content.ContentValues
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.PointF
import android.graphics.RectF
import android.media.MediaMetadataRetriever
import android.net.Uri
import android.os.Build
import android.os.Bundle
import android.provider.MediaStore
import android.view.View
import android.widget.Toast
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AppCompatActivity
import androidx.lifecycle.lifecycleScope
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
    private var lastSessionDir: File? = null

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
                binding.tvStatus.text = "Đã chọn VIDEO (${durationMs / 1000}s). Sẵn sàng tracking từng khung hình!"
            }
        }
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        binding = ActivityMainBinding.inflate(layoutInflater)
        setContentView(binding.root)

        faceAnalyzer = FaceAnalyzer()
        plateOcrAnalyzer = PlateOcrAnalyzer()
        objectDetector = ObjectDetectorHelper(this)
        videoProcessor = VideoFrameProcessor(this, faceAnalyzer, objectDetector)
        storage = SessionStorage(this)

        setupButtons()
    }

    private fun setupButtons() {
        binding.btnPickImage.setOnClickListener { pickImageLauncher.launch("image/*") }
        binding.btnPickVideo.setOnClickListener { pickVideoLauncher.launch("video/*") }

        binding.btnPresetTraffic.setOnClickListener { applyPreset(ScanPreset.TRAFFIC) }
        binding.btnPresetSecurity.setOnClickListener { applyPreset(ScanPreset.SECURITY) }
        binding.btnPresetFull.setOnClickListener { applyPreset(ScanPreset.FULL_AI) }

        binding.btnProcess.setOnClickListener {
            val uri = selectedUri
            if (uri == null) {
                binding.tvStatus.text = "Vui lòng chọn ẢNH hoặc VIDEO (≤ 90s) trước!"
                return@setOnClickListener
            }
            if (isVideoSelected) {
                processFullVideo(uri)
            } else {
                processImage(uri)
            }
        }

        binding.btnSaveResult.setOnClickListener {
            val dir = lastSessionDir
            if (dir == null) {
                Toast.makeText(this, "Chưa có kết quả để lưu!", Toast.LENGTH_SHORT).show()
                return@setOnClickListener
            }
            if (isVideoSelected) {
                val vidFile = lastResultVideoFile
                if (vidFile != null && vidFile.exists()) {
                    saveVideoToGallery(vidFile, dir)
                }
            } else {
                val bmp = lastResultBitmap
                if (bmp != null) saveConfirmedResult(bmp, dir)
            }
        }
    }

    private fun applyPreset(preset: ScanPreset) {
        val cfg = ScanConfig.fromPreset(preset)
        binding.swFaces.isChecked = cfg.detectFaces
        binding.swAgeGender.isChecked = cfg.classifyAgeGender
        binding.swVehicles.isChecked = cfg.detectVehiclesAndPets
        binding.swPlates.isChecked = cfg.detectPlatesAndOcr
        binding.swBrandColor.isChecked = cfg.detectBrandAndColor
        binding.swVirtualLine.isChecked = cfg.useVirtualLine
        binding.swWatermark.isChecked = cfg.showWatermark
        binding.tvStatus.text = "Đã áp dụng Preset: ${preset.name}"
    }

    private fun currentConfig(): ScanConfig = ScanConfig(
        detectFaces = binding.swFaces.isChecked,
        classifyAgeGender = binding.swAgeGender.isChecked,
        detectVehiclesAndPets = binding.swVehicles.isChecked,
        detectPlatesAndOcr = binding.swPlates.isChecked,
        detectBrandAndColor = binding.swBrandColor.isChecked,
        useVirtualLine = binding.swVirtualLine.isChecked,
        showWatermark = binding.swWatermark.isChecked
    )

    private suspend fun analyzeBitmap(bitmap: Bitmap, config: ScanConfig): Bitmap {
        val faces = if (config.detectFaces) {
            faceAnalyzer.detectFaces(bitmap, config.classifyAgeGender)
        } else emptyList()

        val objects = if (config.detectVehiclesAndPets) {
            objectDetector.detect(bitmap, config.detectBrandAndColor)
        } else emptyList()

        val cars = objects.count { it.label == "Ô tô" }
        val motorbikes = objects.count { it.label == "Xe máy" }
        val bicycles = objects.count { it.label == "Xe đạp" }
        val pets = objects.count { it.label == "Chó" || it.label == "Mèo" }
        val personsFromObj = objects.count { it.label == "Người" }

        val plateBoxes = mutableListOf<Pair<RectF, String>>()
        if (config.detectPlatesAndOcr) {
            val text = plateOcrAnalyzer.readPlateText(bitmap)
            if (text != "UNKNOWN") {
                plateBoxes.add(Pair(RectF(20f, 20f, 260f, 80f), text))
            }
        }

        val stats = FrameStats(
            personCount = maxOf(faces.size, personsFromObj),
            vehicleCount = cars + motorbikes + bicycles,
            carCount = cars,
            motorbikeCount = motorbikes,
            bicycleCount = bicycles,
            petCount = pets,
            plateCount = plateBoxes.size
        )

        val line = if (config.useVirtualLine) {
            Pair(PointF(0f, bitmap.height * 0.65f), PointF(bitmap.width.toFloat(), bitmap.height * 0.65f))
        } else null

        return OverlayDrawer.drawOverlays(
            source = bitmap,
            faces = faces,
            vehicles = objects,
            plateBoxes = plateBoxes,
            stats = stats,
            config = config,
            virtualLine = line
        )
    }

    private fun processImage(uri: Uri) {
        val config = currentConfig()
        binding.tvStatus.text = "Đang phân tích ảnh offline (Mặt + Xe + Thú + Màu)..."
        binding.btnProcess.isEnabled = false
        binding.btnSaveResult.visibility = View.GONE

        lifecycleScope.launch {
            val result = withContext(Dispatchers.Default) {
                val bitmap = contentResolver.openInputStream(uri)?.use { BitmapFactory.decodeStream(it) }
                    ?: return@withContext null
                analyzeBitmap(bitmap, config)
            }

            binding.btnProcess.isEnabled = true
            if (result != null) {
                lastResultBitmap = result
                lastSessionDir = storage.createSessionDir("IMG")
                binding.ivPreview.setImageBitmap(result)
                binding.btnSaveResult.text = "LƯU ẢNH VÀO THƯ VIỆN (SAVE)"
                binding.btnSaveResult.visibility = View.VISIBLE
                binding.tvStatus.text = "✅ Phân tích xong! Kiểm tra kết quả rồi bấm LƯU ẢNH."
            } else {
                binding.tvStatus.text = "Không thể đọc file ảnh đã chọn."
            }
        }
    }

    private fun processFullVideo(uri: Uri) {
        val config = currentConfig()
        binding.tvStatus.text = "Đang tracking từng khung hình video: 0%..."
        binding.btnProcess.isEnabled = false
        binding.btnSaveResult.visibility = View.GONE

        lifecycleScope.launch {
            val sessionDir = storage.createSessionDir("VID")
            val outputFile = File(sessionDir, "${sessionDir.name}_AI.mp4")

            val ok = videoProcessor.processVideoToMp4(
                uri = uri,
                outputFile = outputFile,
                config = config,
                targetFps = 10
            ) { percent ->
                binding.tvStatus.text = "Đang tracking từng khung hình & ghép video: $percent%"
            }

            binding.btnProcess.isEnabled = true
            if (ok && outputFile.exists()) {
                lastSessionDir = sessionDir
                lastResultVideoFile = outputFile
                binding.btnSaveResult.text = "LƯU VIDEO (.MP4) VÀO THƯ VIỆN"
                binding.btnSaveResult.visibility = View.VISIBLE
                binding.tvStatus.text = "✅ Đã ghép xong video tracking (.mp4)! Bấm LƯU VIDEO để xem trong Thư viện."
            } else {
                binding.tvStatus.text = "❌ Không thể xuất video .mp4. Hãy thử video ngắn hơn."
            }
        }
    }

    private fun saveConfirmedResult(bitmap: Bitmap, sessionDir: File) {
        lifecycleScope.launch(Dispatchers.IO) {
            selectedUri?.let { storage.copyRawFromUri(sessionDir, it, false) }
            storage.saveAiBitmap(sessionDir, bitmap)

            val filename = "${sessionDir.name}_AI.jpg"
            val values = ContentValues().apply {
                put(MediaStore.Images.Media.DISPLAY_NAME, filename)
                put(MediaStore.Images.Media.MIME_TYPE, "image/jpeg")
                if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
                    put(MediaStore.Images.Media.RELATIVE_PATH, "Pictures/SmartVisionAI")
                }
            }
            val uri = contentResolver.insert(MediaStore.Images.Media.EXTERNAL_CONTENT_URI, values)
            uri?.let {
                contentResolver.openOutputStream(it)?.use { out ->
                    bitmap.compress(Bitmap.CompressFormat.JPEG, 95, out)
                }
            }

            withContext(Dispatchers.Main) {
                binding.tvStatus.text = "💾 Đã lưu ảnh vào Pictures/SmartVisionAI & Phiên ${sessionDir.name}"
                Toast.makeText(this@MainActivity, "Đã lưu ảnh vào Thư viện!", Toast.LENGTH_SHORT).show()
            }
        }
    }

    private fun saveVideoToGallery(videoFile: File, sessionDir: File) {
        lifecycleScope.launch(Dispatchers.IO) {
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

            withContext(Dispatchers.Main) {
                binding.tvStatus.text = "💾 Đã lưu video vào Movies/SmartVisionAI/$filename"
                Toast.makeText(this@MainActivity, "Đã lưu video (.mp4) vào Thư viện!", Toast.LENGTH_SHORT).show()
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
