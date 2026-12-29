package com.andy.smartvision.engine

import android.graphics.*
import com.andy.smartvision.model.FaceTrackItem
import com.andy.smartvision.model.FrameStats
import com.andy.smartvision.model.ScanConfig
import com.andy.smartvision.model.VehiclePetItem
import java.text.SimpleDateFormat
import java.util.*

object OverlayDrawer {
    private val facePaint = Paint().apply {
        color = Color.parseColor("#00E676") // Xanh lá cho khuôn mặt
        style = Paint.Style.STROKE
        strokeWidth = 5f
        isAntiAlias = true
    }

    private val vehiclePaint = Paint().apply {
        color = Color.parseColor("#29B6F6") // Xanh dương cho phương tiện/động vật
        style = Paint.Style.STROKE
        strokeWidth = 5f
        isAntiAlias = true
    }

    private val platePaint = Paint().apply {
        color = Color.parseColor("#FFEA00") // Vàng cho biển số
        style = Paint.Style.STROKE
        strokeWidth = 5f
        isAntiAlias = true
    }

    private val linePaint = Paint().apply {
        color = Color.parseColor("#FF5252") // Đỏ cho vạch đếm ảo
        style = Paint.Style.STROKE
        strokeWidth = 6f
        pathEffect = DashPathEffect(floatArrayOf(20f, 12f), 0f)
        isAntiAlias = true
    }

    private val textBgPaint = Paint().apply {
        color = Color.argb(180, 0, 0, 0)
        style = Paint.Style.FILL
    }

    private val textPaint = Paint().apply {
        color = Color.WHITE
        textSize = 32f
        typeface = Typeface.create(Typeface.DEFAULT, Typeface.BOLD)
        isAntiAlias = true
    }

    fun drawOverlays(
        source: Bitmap,
        faces: List<FaceTrackItem>,
        vehicles: List<VehiclePetItem>,
        plateBoxes: List<Pair<RectF, String>>,
        stats: FrameStats,
        config: ScanConfig,
        virtualLine: Pair<PointF, PointF>? = null,
        gpsText: String? = null
    ): Bitmap {
        val output = source.copy(Bitmap.Config.ARGB_8888, true)
        val canvas = Canvas(output)
        val scale = (source.width / 1080f).coerceAtLeast(0.7f)

        facePaint.strokeWidth = 5f * scale
        vehiclePaint.strokeWidth = 5f * scale
        platePaint.strokeWidth = 5f * scale
        textPaint.textSize = 28f * scale

        // 1. Vẽ vạch đếm ảo (nếu bật)
        if (config.useVirtualLine && virtualLine != null) {
            linePaint.strokeWidth = 6f * scale
            canvas.drawLine(
                virtualLine.first.x, virtualLine.first.y,
                virtualLine.second.x, virtualLine.second.y,
                linePaint
            )
        }

        // 2. Vẽ khuôn mặt + Tuổi/Giới tính
        if (config.detectFaces) {
            faces.forEach { face ->
                canvas.drawRect(face.box, facePaint)
                val info = buildString {
                    append("#${face.trackingId}")
                    if (!face.ageGroup.isNullOrEmpty()) append(" ${face.ageGroup}")
                    if (!face.gender.isNullOrEmpty()) append(" ${face.gender}")
                }
                drawLabel(canvas, info, face.box.left, face.box.top - 8f * scale, Color.parseColor("#00E676"))
            }
        }

        // 3. Vẽ phương tiện & động vật + Màu/Hãng xe
        if (config.detectVehiclesAndPets) {
            vehicles.forEach { item ->
                canvas.drawRect(item.box, vehiclePaint)
                val info = buildString {
                    append("${item.label} #${item.trackingId}")
                    if (!item.brandName.isNullOrEmpty()) append(" | ${item.brandName}")
                    if (!item.colorName.isNullOrEmpty()) append(" | ${item.colorName}")
                }
                drawLabel(canvas, info, item.box.left, item.box.top - 8f * scale, Color.parseColor("#29B6F6"))
            }
        }

        // 4. Vẽ khung biển số + OCR
        if (config.detectPlatesAndOcr) {
            plateBoxes.forEach { (box, ocrText) ->
                canvas.drawRect(box, platePaint)
                drawLabel(canvas, ocrText, box.left, box.top - 8f * scale, Color.parseColor("#FFEA00"), Color.BLACK)
            }
        }

        // 5. Bảng thông số góc trên bên trái
        if (config.showWatermark) {
            val lines = mutableListOf<String>()
            lines.add("Người: ${stats.personCount} (NL:${stats.adultCount} TE:${stats.childCount} | Nam:${stats.maleCount} Nữ:${stats.femaleCount})")
            lines.add("Xe: ${stats.vehicleCount} (Ô tô:${stats.carCount} Máy:${stats.motorbikeCount} Đạp:${stats.bicycleCount}) | Thú: ${stats.petCount}")
            if (config.detectPlatesAndOcr) lines.add("Biển số: ${stats.plateCount}")
            if (config.useVirtualLine) lines.add("Qua vạch -> Vào: ${stats.lineInCount} | Ra: ${stats.lineOutCount}")

            val timeStr = SimpleDateFormat("dd/MM/yyyy HH:mm:ss", Locale.getDefault()).format(Date())
            val footer = if (config.showGps && !gpsText.isNullOrEmpty()) "$timeStr | GPS: $gpsText" else timeStr
            lines.add(footer)

            val pad = 16f * scale
            val lineH = textPaint.textSize * 1.35f
            val maxW = lines.maxOfOrNull { textPaint.measureText(it) } ?: 300f
            val boxRect = RectF(pad, pad, pad * 3 + maxW, pad * 2 + lineH * lines.size)

            canvas.drawRoundRect(boxRect, 14f * scale, 14f * scale, textBgPaint)
            textPaint.color = Color.WHITE
            lines.forEachIndexed { i, text ->
                canvas.drawText(text, pad * 2, pad * 1.5f + lineH * (i + 0.85f), textPaint)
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
        val safeY = y.coerceAtLeast(th + 8f)
        val rect = RectF(x, safeY - th - 6f, x + tw + 16f, safeY + 6f)
        val oldBg = textBgPaint.color
        val oldFg = textPaint.color
        textBgPaint.color = bgColor
        textPaint.color = fgColor
        canvas.drawRoundRect(rect, 6f, 6f, textBgPaint)
        canvas.drawText(text, x + 8f, safeY - 2f, textPaint)
        textBgPaint.color = oldBg
        textPaint.color = oldFg
    }
}
