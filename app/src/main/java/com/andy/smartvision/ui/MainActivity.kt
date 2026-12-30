package com.andy.smartvision.ui

import android.content.ContentValues
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.media.MediaMetadataRetriever
import android.net.Uri
import android.os.Build
import android.os.Bundle
import android.provider.MediaStore
import android.text.InputType
import android.view.View
import android.widget.ArrayAdapter
import android.widget.EditText
import android.widget.LinearLayout
import android.widget.Spinner
import android.widget.TextView
import android.widget.Toast
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AlertDialog
import androidx.appcompat.app.AppCompatActivity
import androidx.lifecycle.lifecycleScope
import com.andy.smartvision.ai.AiMode
import com.andy.smartvision.ai.AiProvider
import com.andy.smartvision.ai.AiVerifierConfig
import com.andy.smartvision.ai.AiVerifyResult
import com.andy.smartvision.ai.CloudAiVerifier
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
    private lateinit var cloudAiVerifier: CloudAiVerifier

    private var selectedUri: Uri? = null
    private var isVideoSelected: Boolean = false
    private var lastResultBitmap: Bitmap? = null
    private var lastResultVideoFile: File? = null
    private var lastDetectedPlates: List<DetectedPlate> = emptyList()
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
                binding.tvStatus.text = "Đã chọn VIDEO (${durationMs / 1000}s). Sẵn sàng phân tích!"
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
        videoProcessor = VideoFrameProcessor(this, faceAnalyzer, objectDetector, plateOcrAnalyzer)
        storage = SessionStorage(this)
        cloudAiVerifier = CloudAiVerifier(this)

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

        binding.btnAiVerify.setOnClickListener { runAiVerify() }
        binding.btnAiSettings.setOnClickListener { showAiSettingsDialog() }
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
                val objects = if (config.detectVehiclesAndPets) objectDetector.detect(bitmap, config.detectBrandAndColor) else emptyList()
                val plates = if (config.detectPlatesAndOcr) plateOcrAnalyzer.detectPlates(bitmap) else emptyList()

                val cars = objects.count { it.label == "Ô tô" }
                val motorbikes = objects.count { it.label == "Xe máy" }
                val bicycles = objects.count { it.label == "Xe đạp" }

                val stats = FrameStats(
                    personCount = faces.size,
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
                    config = config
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

    private fun runAiVerify() {
        val uri = selectedUri
        if (uri == null && lastResultBitmap == null) {
            binding.tvStatus.text = "Vui lòng chọn ẢNH hoặc VIDEO trước khi kiểm chứng AI."
            return
        }

        binding.btnAiVerify.isEnabled = false
        binding.tvStatus.text = "🤖 Đang gửi ảnh lên AI kiểm chứng..."

        lifecycleScope.launch {
            val bitmapToVerify = withContext(Dispatchers.Default) {
                when {
                    !isVideoSelected && lastResultBitmap != null -> lastResultBitmap
                    isVideoSelected && uri != null -> extractRepresentativeVideoFrame(uri)
                    uri != null -> decodeScaledBitmap(uri, maxSide = 1024)
                    else -> null
                }
            }

            if (bitmapToVerify == null) {
                binding.btnAiVerify.isEnabled = true
                binding.tvStatus.text = "Không lấy được ảnh/frame đại diện để gửi AI."
                return@launch
            }

            val result = cloudAiVerifier.verifyImage(bitmapToVerify)
            if (isFinishing || isDestroyed) return@launch

            binding.btnAiVerify.isEnabled = true
            when (result) {
                is AiVerifyResult.Success -> {
                    binding.tvStatus.text = "✅ AI đã kiểm chứng xong."
                    AlertDialog.Builder(this@MainActivity)
                        .setTitle("Kết quả kiểm chứng AI")
                        .setMessage(result.message)
                        .setPositiveButton("Đóng", null)
                        .show()
                }
                is AiVerifyResult.NeedsApiKey -> {
                    binding.tvStatus.text = "⚠️ Chưa cấu hình API Key cho AI."
                    AlertDialog.Builder(this@MainActivity)
                        .setTitle("Cần cấu hình AI API")
                        .setMessage(result.message)
                        .setPositiveButton("Mở cài đặt") { _, _ -> showAiSettingsDialog() }
                        .setNegativeButton("Để sau", null)
                        .show()
                }
                is AiVerifyResult.Error -> {
                    binding.tvStatus.text = "❌ ${result.message}"
                    AlertDialog.Builder(this@MainActivity)
                        .setTitle("Lỗi AI Verify")
                        .setMessage(result.message)
                        .setPositiveButton("Đóng", null)
                        .show()
                }
            }
        }
    }

    private fun showAiSettingsDialog() {
        val current = cloudAiVerifier.loadConfig()
        val container = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(48, 24, 48, 8)
        }

        val modeLabel = TextView(this).apply { text = "Chế độ AI:" }
        val modeSpinner = Spinner(this).apply {
            adapter = ArrayAdapter(
                this@MainActivity,
                android.R.layout.simple_spinner_dropdown_item,
                listOf("AI Free mặc định (Gemini)", "API bên ngoài (Tùy chỉnh)")
            )
            setSelection(if (current.aiMode == AiMode.FREE_DEFAULT) 0 else 1)
        }

        val providerLabel = TextView(this).apply {
            text = "Nhà cung cấp (khi chọn API tùy chỉnh):"
            setPadding(0, 16, 0, 0)
        }
        val providerSpinner = Spinner(this).apply {
            adapter = ArrayAdapter(
                this@MainActivity,
                android.R.layout.simple_spinner_dropdown_item,
                listOf("GEMINI", "OPENAI_COMPAT")
            )
            setSelection(if (current.provider == AiProvider.GEMINI) 0 else 1)
        }

        val baseUrlInput = EditText(this).apply {
            hint = "Base URL (ví dụ: https://api.openai.com/v1)"
            setText(current.baseUrl)
            isSingleLine = true
        }
        val modelInput = EditText(this).apply {
            hint = "Model (mặc định: gemini-2.0-flash / gpt-4o-mini)"
            setText(current.modelName)
            isSingleLine = true
        }
        val apiKeyInput = EditText(this).apply {
            hint = "API Key (chỉ lưu nội bộ trên máy)"
            inputType = InputType.TYPE_CLASS_TEXT or InputType.TYPE_TEXT_VARIATION_PASSWORD
            setText(current.apiKey)
            isSingleLine = true
        }

        container.addView(modeLabel)
        container.addView(modeSpinner)
        container.addView(providerLabel)
        container.addView(providerSpinner)
        container.addView(baseUrlInput)
        container.addView(modelInput)
        container.addView(apiKeyInput)

        AlertDialog.Builder(this)
            .setTitle("Cài đặt AI Verify")
            .setView(container)
            .setPositiveButton("Lưu") { _, _ ->
                val mode = if (modeSpinner.selectedItemPosition == 0) AiMode.FREE_DEFAULT else AiMode.CUSTOM_API
                val provider = if (providerSpinner.selectedItemPosition == 0) AiProvider.GEMINI else AiProvider.OPENAI_COMPAT
                val model = modelInput.text.toString().trim().ifBlank {
                    if (mode == AiMode.FREE_DEFAULT || provider == AiProvider.GEMINI) {
                        AiVerifierConfig.DEFAULT_GEMINI_MODEL
                    } else {
                        AiVerifierConfig.DEFAULT_OPENAI_MODEL
                    }
                }
                cloudAiVerifier.saveConfig(
                    AiVerifierConfig(
                        aiMode = mode,
                        provider = provider,
                        baseUrl = baseUrlInput.text.toString().trim(),
                        apiKey = apiKeyInput.text.toString().trim(),
                        modelName = model
                    )
                )
                Toast.makeText(this, "Đã lưu cấu hình AI.", Toast.LENGTH_SHORT).show()
            }
            .setNegativeButton("Hủy", null)
            .show()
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

    private fun extractRepresentativeVideoFrame(uri: Uri): Bitmap? {
        val retriever = MediaMetadataRetriever()
        return try {
            retriever.setDataSource(this, uri)
            val durationMs = retriever.extractMetadata(MediaMetadataRetriever.METADATA_KEY_DURATION)
                ?.toLongOrNull() ?: 0L
            val targetTimeUs = (durationMs / 2L).coerceAtLeast(0L) * 1000L
            retriever.getFrameAtTime(targetTimeUs, MediaMetadataRetriever.OPTION_CLOSEST_SYNC)
                ?: retriever.getFrameAtTime(0L, MediaMetadataRetriever.OPTION_CLOSEST_SYNC)
        } catch (_: Exception) {
            null
        } finally {
            try { retriever.release() } catch (_: Exception) {}
        }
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
