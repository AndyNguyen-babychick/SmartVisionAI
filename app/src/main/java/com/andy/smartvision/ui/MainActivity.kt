package com.andy.smartvision.ui

import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.PointF
import android.media.MediaMetadataRetriever
import android.net.Uri
import android.os.Bundle
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AppCompatActivity
import androidx.lifecycle.lifecycleScope
import com.andy.smartvision.ai.FaceAnalyzer
import com.andy.smartvision.ai.PlateOcrAnalyzer
import com.andy.smartvision.databinding.ActivityMainBinding
import com.andy.smartvision.engine.OverlayDrawer
import com.andy.smartvision.model.FrameStats
import com.andy.smartvision.model.ScanConfig
import com.andy.smartvision.model.ScanPreset
import com.andy.smartvision.util.SessionStorage
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext

class MainActivity : AppCompatActivity() {

    private lateinit var binding: ActivityMainBinding
    private lateinit var faceAnalyzer: FaceAnalyzer
    private lateinit var plateOcrAnalyzer: PlateOcrAnalyzer
    private lateinit var storage: SessionStorage

    private var selectedUri: Uri? = null
    private var isVideoSelected: Boolean = false

    private val pickImageLauncher = registerForActivityResult(ActivityResultContracts.GetContent()) { uri ->
        if (uri != null) {
            selectedUri = uri
            isVideoSelected = false
            binding.ivPreview.setImageURI(uri)
            binding.tvStatus.text = "Đã chọn ẢNH. Sẵn sàng phân tích!"
        }
    }

    private val pickVideoLauncher = registerForActivityResult(ActivityResultContracts.GetContent()) { uri ->
        if (uri != null) {
            val durationMs = getVideoDurationMs(uri)
            if (durationMs > 90_000L) {
                selectedUri = null
                binding.tvStatus.text = "Lỗi: Video dài ${durationMs / 1000}s (vượt quá giới hạn 90 giây). Vui lòng chọn video ≤ 90s."
            } else {
                selectedUri = uri
                isVideoSelected = true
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
                processVideoPreview(uri)
            } else {
                processImage(uri)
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

    private fun processImage(uri: Uri) {
        val config = currentConfig()
        binding.tvStatus.text = "Đang phân tích ảnh offline..."
        binding.btnProcess.isEnabled = false

        lifecycleScope.launch {
            val result = withContext(Dispatchers.Default) {
                val sessionDir = storage.createSessionDir("IMG")
                storage.copyRawFromUri(sessionDir, uri, isVideo = false)

                val bitmap = contentResolver.openInputStream(uri)?.use { BitmapFactory.decodeStream(it) }
                    ?: return@withContext null

                val faces = if (config.detectFaces) {
                    faceAnalyzer.detectFaces(bitmap, config.classifyAgeGender)
                } else emptyList()

                val stats = FrameStats(personCount = faces.size)
                val line = if (config.useVirtualLine) {
                    Pair(PointF(0f, bitmap.height * 0.65f), PointF(bitmap.width.toFloat(), bitmap.height * 0.65f))
                } else null

                val aiBitmap = OverlayDrawer.drawOverlays(
                    source = bitmap,
                    faces = faces,
                    vehicles = emptyList(),
                    plateBoxes = emptyList(),
                    stats = stats,
                    config = config,
                    virtualLine = line
                )
                storage.saveAiBitmap(sessionDir, aiBitmap)
                Pair(aiBitmap, sessionDir.name)
            }

            binding.btnProcess.isEnabled = true
            if (result != null) {
                binding.ivPreview.setImageBitmap(result.first)
                binding.tvStatus.text = "✅ Hoàn tất! Đã lưu RAW + AI vào thư mục:\n${result.second}"
            } else {
                binding.tvStatus.text = "Không thể đọc file ảnh đã chọn."
            }
        }
    }

    private fun processVideoPreview(uri: Uri) {
        val config = currentConfig()
        binding.tvStatus.text = "Đang trích khung hình & tạo phiên Video (≤90s)..."
        binding.btnProcess.isEnabled = false

        lifecycleScope.launch {
            val result = withContext(Dispatchers.Default) {
                val sessionDir = storage.createSessionDir("VID")
                storage.copyRawFromUri(sessionDir, uri, isVideo = true)

                val retriever = MediaMetadataRetriever()
                val firstFrame: Bitmap? = try {
                    retriever.setDataSource(this@MainActivity, uri)
                    retriever.getFrameAtTime(0, MediaMetadataRetriever.OPTION_CLOSEST_SYNC)
                } finally {
                    retriever.release()
                }

                if (firstFrame != null) {
                    val faces = if (config.detectFaces) {
                        faceAnalyzer.detectFaces(firstFrame, config.classifyAgeGender)
                    } else emptyList()

                    val stats = FrameStats(personCount = faces.size)
                    val line = if (config.useVirtualLine) {
                        Pair(PointF(0f, firstFrame.height * 0.65f), PointF(firstFrame.width.toFloat(), firstFrame.height * 0.65f))
                    } else null

                    val aiBitmap = OverlayDrawer.drawOverlays(
                        source = firstFrame,
                        faces = faces,
                        vehicles = emptyList(),
                        plateBoxes = emptyList(),
                        stats = stats,
                        config = config,
                        virtualLine = line
                    )
                    storage.saveAiBitmap(sessionDir, aiBitmap)
                    Pair(aiBitmap, sessionDir.name)
                } else null
            }

            binding.btnProcess.isEnabled = true
            if (result != null) {
                binding.ivPreview.setImageBitmap(result.first)
                binding.tvStatus.text = "✅ Đã lưu Video RAW + Ảnh AI xem trước vào:\n${result.second}"
            } else {
                binding.tvStatus.text = "Không thể đọc khung hình từ video."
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
        super.onDestroy()
    }
}
