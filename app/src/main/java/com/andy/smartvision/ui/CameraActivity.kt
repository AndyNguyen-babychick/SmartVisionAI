package com.andy.smartvision.ui

import android.content.ContentValues
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Matrix
import android.os.Build
import android.os.Bundle
import android.provider.MediaStore
import android.widget.Toast
import androidx.appcompat.app.AppCompatActivity
import androidx.camera.core.CameraSelector
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.ImageCapture
import androidx.camera.core.ImageCaptureException
import androidx.camera.core.ImageProxy
import androidx.camera.core.Preview
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.core.content.ContextCompat
import androidx.lifecycle.lifecycleScope
import com.andy.smartvision.ai.DetectedPlate
import com.andy.smartvision.ai.FaceAnalyzer
import com.andy.smartvision.ai.ObjectDetectorHelper
import com.andy.smartvision.ai.PlateOcrAnalyzer
import com.andy.smartvision.databinding.ActivityCameraBinding
import com.andy.smartvision.engine.OverlayDrawer
import com.andy.smartvision.model.FaceTrackItem
import com.andy.smartvision.model.FrameStats
import com.andy.smartvision.model.ScanConfig
import com.andy.smartvision.model.VehiclePetItem
import com.andy.smartvision.util.SessionStorage
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.io.File
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicBoolean

class CameraActivity : AppCompatActivity() {

    private lateinit var binding: ActivityCameraBinding
    private lateinit var cameraExecutor: ExecutorService
    private lateinit var faceAnalyzer: FaceAnalyzer
    private lateinit var objectDetector: ObjectDetectorHelper
    private lateinit var plateOcrAnalyzer: PlateOcrAnalyzer
    private lateinit var storage: SessionStorage

    private var imageCapture: ImageCapture? = null
    private val isAnalyzing = AtomicBoolean(false)
    private var lastAnalysisTimeMs = 0L
    private var analysisTurn = 0

    // Giữ lại kết quả overlay giữa các nhịp 3–4s để không bị nhấp nháy
    private var cachedFaces: List<FaceTrackItem> = emptyList()
    private var cachedPersons: List<VehiclePetItem> = emptyList()
    private var cachedVehicles: List<VehiclePetItem> = emptyList()
    private var cachedPlates: List<DetectedPlate> = emptyList()

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        binding = ActivityCameraBinding.inflate(layoutInflater)
        setContentView(binding.root)

        cameraExecutor = Executors.newSingleThreadExecutor()
        faceAnalyzer = FaceAnalyzer()
        objectDetector = ObjectDetectorHelper(this)
        plateOcrAnalyzer = PlateOcrAnalyzer(this)
        storage = SessionStorage(this)

        binding.btnCloseCamera.setOnClickListener { finish() }
        binding.btnCapture.setOnClickListener { captureAndAnalyzeDeep() }
        binding.swOcrLive.setOnCheckedChangeListener { _, checked ->
            if (!checked) cachedPlates = emptyList()
            binding.tvCameraStatus.text = if (checked) {
                "OCR Live: BẬT (quét nhẹ xen kẽ)"
            } else {
                "OCR Live: TẮT (preview mượt)"
            }
        }

        startCamera()
    }

    private fun startCamera() {
        val providerFuture = ProcessCameraProvider.getInstance(this)
        providerFuture.addListener({
            val cameraProvider = providerFuture.get()
            val preview = Preview.Builder().build().also {
                it.setSurfaceProvider(binding.previewView.surfaceProvider)
            }

            imageCapture = ImageCapture.Builder()
                .setCaptureMode(ImageCapture.CAPTURE_MODE_MINIMIZE_LATENCY)
                .build()

            val imageAnalysis = ImageAnalysis.Builder()
                .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
                .build()
                .also { analysis ->
                    analysis.setAnalyzer(cameraExecutor) { imageProxy ->
                        analyzeLiveFrame(imageProxy)
                    }
                }

            try {
                cameraProvider.unbindAll()
                cameraProvider.bindToLifecycle(
                    this,
                    CameraSelector.DEFAULT_BACK_CAMERA,
                    preview,
                    imageCapture,
                    imageAnalysis
                )
            } catch (_: Exception) {
                Toast.makeText(this, "Không mở được camera.", Toast.LENGTH_SHORT).show()
                finish()
            }
        }, ContextCompat.getMainExecutor(this))
    }

    private fun analyzeLiveFrame(imageProxy: ImageProxy) {
        val now = System.currentTimeMillis()
        // Quét nhẹ mỗi ~3.5 giây và bỏ qua nếu đang bận
        if (now - lastAnalysisTimeMs < 3_500L || !isAnalyzing.compareAndSet(false, true)) {
            imageProxy.close()
            return
        }
        lastAnalysisTimeMs = now

        val rotatedBitmap: Bitmap? = try {
            val raw = imageProxy.toBitmap()
            rotateBitmapIfNeeded(raw, imageProxy.imageInfo.rotationDegrees)
        } catch (_: Exception) {
            null
        } finally {
            imageProxy.close()
        }

        if (rotatedBitmap == null) {
            isAnalyzing.set(false)
            return
        }

        val ocrLiveEnabled = binding.swOcrLive.isChecked
        val isPersonTurn = (analysisTurn % 2 == 0)
        analysisTurn++

        lifecycleScope.launch(Dispatchers.Default) {
            try {
                if (isPersonTurn) {
                    // Lượt chẵn: quét Người (FaceAnalyzer + lớp person)
                    cachedFaces = faceAnalyzer.detectFaces(rotatedBitmap, false)
                    val persons = objectDetector.detect(
                        bitmap = rotatedBitmap,
                        detectColor = false,
                        includePersons = true,
                        includeVehicles = false
                    )
                    cachedPersons = persons
                } else {
                    // Lượt lẻ: quét Phương tiện (+ OCR Live không xoay nếu công tắc đang bật)
                    val vehicles = objectDetector.detect(
                        bitmap = rotatedBitmap,
                        detectColor = true,
                        includePersons = false,
                        includeVehicles = true
                    )
                    cachedVehicles = vehicles
                    cachedPlates = if (ocrLiveEnabled) {
                        val carBoxes = vehicles.filter { it.label == "Ô tô" }.map { it.box }
                        plateOcrAnalyzer.analyzePlates(
                            bitmap = rotatedBitmap,
                            carBoxes = carBoxes,
                            enableRotationFallback = false
                        ).plates
                    } else {
                        emptyList()
                    }
                }

                val combinedObjects = cachedPersons + cachedVehicles
                val unmatchedFaces = cachedFaces.count { f ->
                    cachedPersons.none { p -> p.box.contains(f.box.centerX(), f.box.centerY()) }
                }
                val personCount = cachedPersons.size + unmatchedFaces
                val carCount = cachedVehicles.count { it.label == "Ô tô" }
                val motoCount = cachedVehicles.count { it.label == "Xe máy" }
                val bikeCount = cachedVehicles.count { it.label == "Xe đạp" }

                withContext(Dispatchers.Main) {
                    binding.overlayView.updateResults(
                        sourceWidth = rotatedBitmap.width,
                        sourceHeight = rotatedBitmap.height,
                        faces = cachedFaces,
                        objects = combinedObjects,
                        plates = cachedPlates
                    )
                    binding.tvCameraStatus.text =
                        "Người:$personCount • Ô tô:$carCount • Máy:$motoCount • Đạp:$bikeCount"
                }
            } finally {
                if (!rotatedBitmap.isRecycled) rotatedBitmap.recycle()
                isAnalyzing.set(false)
            }
        }
    }

    private fun captureAndAnalyzeDeep() {
        val capture = imageCapture ?: return
        binding.btnCapture.isEnabled = false
        binding.tvCameraStatus.text = "Đang chụp & phân tích sâu (±180°)..."

        val sessionDir = storage.createSessionDir("CAM")
        val rawFile = File(sessionDir, "${sessionDir.name}_RAW.jpg")
        val outputOptions = ImageCapture.OutputFileOptions.Builder(rawFile).build()

        capture.takePicture(
            outputOptions,
            ContextCompat.getMainExecutor(this),
            object : ImageCapture.OnImageSavedCallback {
                override fun onImageSaved(outputFileResults: ImageCapture.OutputFileResults) {
                    lifecycleScope.launch {
                        val saved = withContext(Dispatchers.Default) {
                            processCapturedFile(rawFile, sessionDir)
                        }
                        binding.btnCapture.isEnabled = true
                        if (saved) {
                            binding.tvCameraStatus.text = "💾 Đã lưu vào Pictures/SmartVisionAI"
                            Toast.makeText(this@CameraActivity, "Đã chụp & lưu ảnh AI!", Toast.LENGTH_SHORT).show()
                        } else {
                            binding.tvCameraStatus.text = "❌ Lỗi phân tích ảnh chụp."
                        }
                    }
                }

                override fun onError(exception: ImageCaptureException) {
                    binding.btnCapture.isEnabled = true
                    binding.tvCameraStatus.text = "❌ Chụp ảnh thất bại."
                }
            }
        )
    }

    private suspend fun processCapturedFile(rawFile: File, sessionDir: File): Boolean {
        val decoded = decodeScaledFile(rawFile, maxSide = 2048) ?: return false
        val config = ScanConfig(
            detectFaces = true,
            classifyAgeGender = false,
            detectVehiclesAndPets = true,
            detectPlatesAndOcr = true,
            detectBrandAndColor = true,
            useVirtualLine = false,
            showWatermark = true
        )

        val faces = faceAnalyzer.detectFaces(decoded, false)
        val objects = objectDetector.detect(
            bitmap = decoded,
            detectColor = true,
            includePersons = true,
            includeVehicles = true
        )
        val carBoxes = objects.filter { it.label == "Ô tô" }.map { it.box }
        val ocrResult = plateOcrAnalyzer.analyzePlates(
            bitmap = decoded,
            carBoxes = carBoxes,
            enableRotationFallback = true
        )
        val plates = ocrResult.plates
        val gpsText = ocrResult.gpsFromText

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
            source = decoded,
            faces = faces,
            vehicles = objects,
            plates = plates,
            stats = stats,
            config = config,
            gpsText = gpsText
        )

        storage.saveAiBitmap(sessionDir, aiBitmap)
        saveBitmapToGallery(aiBitmap, "${sessionDir.name}_AI.jpg", "Pictures/SmartVisionAI")
        plates.forEach { p ->
            if (!p.zoomedCrop.isRecycled) {
                storage.savePlateBestShot(sessionDir, p.zoomedCrop, p.text, "", "")
                saveBitmapToGallery(p.zoomedCrop, "${p.text}_ZOOM.jpg", "Pictures/SmartVisionAI/Plates")
            }
        }

        if (decoded !== aiBitmap && !decoded.isRecycled) decoded.recycle()
        if (!aiBitmap.isRecycled) aiBitmap.recycle()
        return true
    }

    private fun decodeScaledFile(file: File, maxSide: Int): Bitmap? {
        val bounds = BitmapFactory.Options().apply { inJustDecodeBounds = true }
        BitmapFactory.decodeFile(file.absolutePath, bounds)
        if (bounds.outWidth <= 0 || bounds.outHeight <= 0) return null

        var sampleSize = 1
        while (maxOf(bounds.outWidth / sampleSize, bounds.outHeight / sampleSize) > maxSide) {
            sampleSize *= 2
        }
        val opts = BitmapFactory.Options().apply { inSampleSize = sampleSize }
        val bmp = BitmapFactory.decodeFile(file.absolutePath, opts) ?: return null
        val longest = maxOf(bmp.width, bmp.height)
        if (longest <= maxSide) return bmp
        val ratio = maxSide.toFloat() / longest.toFloat()
        val scaled = Bitmap.createScaledBitmap(
            bmp,
            (bmp.width * ratio).toInt().coerceAtLeast(1),
            (bmp.height * ratio).toInt().coerceAtLeast(1),
            true
        )
        if (scaled !== bmp && !bmp.isRecycled) bmp.recycle()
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

    private fun rotateBitmapIfNeeded(source: Bitmap, rotationDegrees: Int): Bitmap {
        if (rotationDegrees == 0) return source
        val matrix = Matrix().apply { postRotate(rotationDegrees.toFloat()) }
        val rotated = Bitmap.createBitmap(source, 0, 0, source.width, source.height, matrix, true)
        if (rotated !== source && !source.isRecycled) source.recycle()
        return rotated
    }

    override fun onDestroy() {
        cameraExecutor.shutdown()
        faceAnalyzer.close()
        objectDetector.close()
        plateOcrAnalyzer.close()
        super.onDestroy()
    }
}
