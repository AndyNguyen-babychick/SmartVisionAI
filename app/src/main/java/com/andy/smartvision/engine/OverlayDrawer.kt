package com.andy.smartvision.engine

import android.graphics.*
import com.andy.smartvision.ai.DetectedPlate
import com.andy.smartvision.model.FaceTrackItem
import com.andy.smartvision.model.FrameStats
import com.andy.smartvision.model.ScanConfig
import com.andy.smartvision.model.VehiclePetItem
import java.text.SimpleDateFormat
import java.util.*

object OverlayDrawer {
    private val facePaint = Paint().apply {
        color = Color.parseColor("#00E676")
        style = Paint.Style.STROKE
        isAntiAlias = true
    }

    private val vehiclePaint = Paint().apply {
        color = Color.parseColor("#29B6F6")
        style = Paint.Style.STROKE
        isAntiAlias = true
    }

    private val borderPaint = Paint().apply {
        color = Color.parseColor("#FFEA00")
        style = Paint.Style.STROKE
        isAntiAlias = true
    }

    private val textBgPaint = Paint().apply {
        color = Color.argb(185, 0, 0, 0)
        style = Paint.Style.FILL
    }

    private val textPaint = Paint().apply {
        color = Color.WHITE
        typeface = Typeface.create(Typeface.DEFAULT, Typeface.BOLD)
        isAntiAlias = true
    }

    fun drawOverlays(
        source: Bitmap,
        faces: List<FaceTrackItem>,
        vehicles: List<VehiclePetItem>,
        plates: List<DetectedPlate>,
        stats: FrameStats,
        config: ScanConfig
    ): Bitmap {
        val output = source.copy(Bitmap.Config.ARGB_8888, true)
        val canvas = Canvas(output)
        // Scale linh hoạt theo chiều rộng thực tế để ảnh nhỏ không bị chữ khổng lồ che kín xe
        val scale = (source.width / 1080f).coerceIn(0.32f, 1.5f)

        facePaint.strokeWidth = (3.5f * scale).coerceAtLeast(1.5f)
        vehiclePaint.strokeWidth = (3.5f * scale).coerceAtLeast(1.5f)
        borderPaint.strokeWidth = (3f * scale).coerceAtLeast(1.5f)
        textPaint.textSize = (24f * scale).coerceAtLeast(11f)

        // 1. Người: chỉ đóng khung khuôn mặt / phần đầu gọn gàng
        if (config.detectFaces) {
            faces.forEachIndexed { idx, face ->
                canvas.drawRect(face.box, facePaint)
                drawLabel(canvas, "#${idx + 1}", face.box.left, face.box.top - 4f * scale, Color.parseColor("#00E676"), Color.BLACK)
            }
        }

        // 2. Phương tiện: nhãn gọn hơn, chỉ hiện loại xe + màu xe (nếu bật)
        if (config.detectVehiclesAndPets) {
            vehicles.forEach { item ->
                canvas.drawRect(item.box, vehiclePaint)
                val info = buildString {
                    append("${item.label} #${item.trackingId}")
                    if (config.detectBrandAndColor && !item.colorName.isNullOrEmpty()) {
                        append(" • ${item.colorName}")
                    }
                }
                drawLabel(canvas, info, item.box.left, item.box.top - 4f * scale, Color.parseColor("#29B6F6"), Color.BLACK)
            }
        }

        // 3. Nhận diện số xe: KHÔNG đóng khung đè lên biển số, vẽ ảnh zoom to ngay gần phương tiện
        if (config.detectPlatesAndOcr) {
            val targetW = (source.width * 0.22f).toInt().coerceIn(90, 260)
            plates.forEach { plate ->
                val aspect = plate.zoomedCrop.height.toFloat() / plate.zoomedCrop.width.coerceAtLeast(1)
                val targetH = (targetW * aspect).toInt().coerceIn(36, 130)

                val cx = plate.box.centerX()
                val drawLeft = (cx - targetW / 2f).coerceIn(4f, (source.width - targetW - 4f).coerceAtLeast(4f))
                val drawTop = (plate.box.top - targetH - textPaint.textSize - 14f * scale)
                    .coerceIn(4f, (source.height - targetH - 4f).coerceAtLeast(4f))

                val destRect = RectF(drawLeft, drawTop, drawLeft + targetW, drawTop + targetH)
                canvas.drawBitmap(plate.zoomedCrop, null, destRect, null)
                canvas.drawRect(destRect, borderPaint)
                drawLabel(canvas, plate.text, drawLeft, drawTop - 2f * scale, Color.parseColor("#FFEA00"), Color.BLACK)
            }
        }

        // 4. Bảng thông số góc trên (đã bỏ NL/TE/Nam/Nữ và bỏ vạch đếm ảo)
        if (config.showWatermark) {
            val lines = mutableListOf<String>()
            if (config.detectFaces) lines.add("Người: ${stats.personCount}")
            if (config.detectVehiclesAndPets) {
                lines.add("Phương tiện: ${stats.vehicleCount} (Ô tô:${stats.carCount} Máy:${stats.motorbikeCount} Đạp:${stats.bicycleCount})")
            }
            if (config.detectPlatesAndOcr) lines.add("Số xe: ${stats.plateCount}")
            lines.add(SimpleDateFormat("dd/MM/yyyy HH:mm:ss", Locale.getDefault()).format(Date()))

            val pad = (12f * scale).coerceAtLeast(6f)
            val lineH = textPaint.textSize * 1.3f
            val maxW = lines.maxOfOrNull { textPaint.measureText(it) } ?: 120f
            val boxRect = RectF(pad, pad, pad * 2.5f + maxW, pad * 2f + lineH * lines.size)

            canvas.drawRoundRect(boxRect, 8f * scale, 8f * scale, textBgPaint)
            textPaint.color = Color.WHITE
            lines.forEachIndexed { i, text ->
                canvas.drawText(text, pad * 1.75f, pad * 1.25f + lineH * (i + 0.85f), textPaint)
            }
        }

        return output
    }

    private fun drawLabel(
        canvas: Canvas,
        text: String,
        x: Float,
        y: Float,
        bgColor: Int,
        fgColor: Int = Color.BLACK
    ) {
        val tw = textPaint.measureText(text)
        val th = textPaint.textSize
        val safeY = y.coerceAtLeast(th + 4f)
        val rect = RectF(x, safeY - th - 4f, x + tw + 10f, safeY + 4f)
        val oldBg = textBgPaint.color
        val oldFg = textPaint.color
        textBgPaint.color = bgColor
        textPaint.color = fgColor
        canvas.drawRoundRect(rect, 4f, 4f, textBgPaint)
        canvas.drawText(text, x + 5f, safeY - 1f, textPaint)
        textBgPaint.color = oldBg
        textPaint.color = oldFg
    }
}
