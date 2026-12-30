package com.andy.smartvision.engine

import android.graphics.*
import com.andy.smartvision.ai.DetectedPlate
import com.andy.smartvision.model.FaceTrackItem
import com.andy.smartvision.model.FrameStats
import com.andy.smartvision.model.ScanConfig
import com.andy.smartvision.model.VehiclePetItem
import java.text.SimpleDateFormat
import java.util.*
import kotlin.math.hypot

object OverlayDrawer {
    private val platePalette = intArrayOf(
        Color.parseColor("#FFEA00"),
        Color.parseColor("#FF5252"),
        Color.parseColor("#00E676"),
        Color.parseColor("#E040FB"),
        Color.parseColor("#FF9100"),
        Color.parseColor("#18FFFF")
    )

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

    private val platePaint = Paint().apply {
        style = Paint.Style.STROKE
        isAntiAlias = true
    }

    private val dotFillPaint = Paint().apply {
        style = Paint.Style.FILL
        isAntiAlias = true
    }

    private val dotStrokePaint = Paint().apply {
        color = Color.BLACK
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

    private data class PlateMatch(
        val plate: DetectedPlate,
        val color: Int,
        val vehicleIndex: Int?
    )

    fun drawOverlays(
        source: Bitmap,
        faces: List<FaceTrackItem>,
        vehicles: List<VehiclePetItem>,
        plates: List<DetectedPlate>,
        stats: FrameStats,
        config: ScanConfig,
        gpsText: String? = null
    ): Bitmap {
        val output = source.copy(Bitmap.Config.ARGB_8888, true)
        val canvas = Canvas(output)
        val scale = (source.width / 1080f).coerceIn(0.32f, 1.5f)

        facePaint.strokeWidth = (2.0f * scale).coerceAtLeast(1.2f)
        vehiclePaint.strokeWidth = (3.0f * scale).coerceAtLeast(1.5f)
        platePaint.strokeWidth = (3.0f * scale).coerceAtLeast(1.5f)
        dotStrokePaint.strokeWidth = (1.8f * scale).coerceAtLeast(1.0f)
        textPaint.textSize = (22f * scale).coerceAtLeast(10f)

        val persons = vehicles.filter { it.label == "Người" }
        val cars = vehicles.filter { it.label == "Ô tô" }
        val motorbikes = vehicles.filter { it.label == "Xe máy" }
        val twoWheelers = vehicles.filter { it.label == "Xe máy" || it.label == "Xe đạp" }

        // Gán màu riêng cho từng biển số & CHỈ ghép với "Ô tô"
        // (chặn gắn nhầm biển số nằm trong khung Xe máy và gần tâm Xe máy hơn Ô tô)
        val plateMatches = if (config.detectPlatesAndOcr) {
            plates.mapIndexed { idx, plate ->
                val color = platePalette[idx % platePalette.size]
                val matchedCarIdx = if (config.detectVehiclesAndPets) {
                    val belongsToMotorbike = shouldExcludeMotorbikePlate(plate.box, motorbikes, cars)
                    if (belongsToMotorbike) null else findBestVehicleIndex(plate.box, cars)
                } else {
                    null
                }
                PlateMatch(plate, color, matchedCarIdx)
            }
        } else {
            emptyList()
        }
        val matchesByCar = plateMatches.filter { it.vehicleIndex != null }
            .groupBy { it.vehicleIndex!! }

        val dotRadius = (8f * scale).coerceAtLeast(4.5f)
        val personDotRadius = (7f * scale).coerceAtLeast(4f)

        // 1. Người: chấm vàng (#FFEA00) ở trung tâm thân người + khung xanh lá (#00E676) cho khuôn mặt rõ
        if (config.detectFaces) {
            persons.forEach { person ->
                val cx = person.box.centerX().coerceIn(personDotRadius + 2f, source.width - personDotRadius - 2f)
                val cy = person.box.centerY().coerceIn(personDotRadius + 2f, source.height - personDotRadius - 2f)
                dotFillPaint.color = Color.parseColor("#FFEA00")
                canvas.drawCircle(cx, cy, personDotRadius, dotFillPaint)
                canvas.drawCircle(cx, cy, personDotRadius, dotStrokePaint)
            }

            val oldSize = textPaint.textSize
            textPaint.textSize = (17f * scale).coerceAtLeast(9f)
            faces.forEachIndexed { idx, face ->
                val insetX = face.box.width() * 0.06f
                val insetY = face.box.height() * 0.06f
                val compactBox = RectF(
                    face.box.left + insetX,
                    face.box.top + insetY,
                    face.box.right - insetX,
                    face.box.bottom - insetY
                )
                if (compactBox.width() > 2f && compactBox.height() > 2f) {
                    canvas.drawRect(compactBox, facePaint)
                    drawLabel(canvas, "#${idx + 1}", compactBox.left, compactBox.top - 3f * scale, Color.parseColor("#00E676"), Color.BLACK)
                }
            }
            textPaint.textSize = oldSize
        }

        // 2. Phương tiện tối giản (không vẽ khung chữ nhật chồng chéo):
        // - Ô tô: chấm tròn trung tâm + nhãn <Màu> • <Hãng (nếu có)> • <Biển số>
        // - Xe máy / Xe đạp: chỉ chấm 1 chấm tròn (không nhãn chữ, không ghép biển số)
        if (config.detectVehiclesAndPets) {
            twoWheelers.forEach { item ->
                val cx = item.box.centerX().coerceIn(dotRadius + 2f, source.width - dotRadius - 2f)
                val cy = item.box.centerY().coerceIn(dotRadius + 2f, source.height - dotRadius - 2f)
                dotFillPaint.color = Color.parseColor("#29B6F6")
                canvas.drawCircle(cx, cy, dotRadius * 0.85f, dotFillPaint)
                canvas.drawCircle(cx, cy, dotRadius * 0.85f, dotStrokePaint)
            }

            cars.forEachIndexed { idx, item ->
                val linkedMatches = matchesByCar[idx].orEmpty()
                val primaryMatch = linkedMatches.firstOrNull()
                val accentColor = primaryMatch?.color ?: Color.parseColor("#29B6F6")

                // Chấm tròn màu ở trung tâm ô tô (trùng màu khung biển số nếu có ghép)
                val cx = item.box.centerX().coerceIn(dotRadius + 2f, source.width - dotRadius - 2f)
                val cy = item.box.centerY().coerceIn(dotRadius + 2f, source.height - dotRadius - 2f)
                dotFillPaint.color = accentColor
                canvas.drawCircle(cx, cy, dotRadius, dotFillPaint)
                canvas.drawCircle(cx, cy, dotRadius, dotStrokePaint)

                // Nhãn gọn đặt phía trên chấm trung tâm xe
                val parts = buildList {
                    if (config.detectBrandAndColor && !item.colorName.isNullOrBlank()) {
                        add(item.colorName)
                    }
                    if (!item.brandName.isNullOrBlank()) {
                        add(item.brandName)
                    }
                    if (primaryMatch != null) {
                        add(primaryMatch.plate.text)
                    }
                }
                if (parts.isNotEmpty()) {
                    val label = parts.joinToString(" • ")
                    val tw = textPaint.measureText(label) + 10f
                    val labelX = (cx - tw / 2f).coerceIn(4f, (source.width - tw - 4f).coerceAtLeast(4f))
                    val labelY = (cy - dotRadius - 6f * scale).coerceAtLeast(textPaint.textSize + 4f)
                    drawLabel(canvas, label, labelX, labelY, accentColor, Color.BLACK)
                }
            }
        }

        // 3. Nhận diện số xe: đóng khung trực tiếp trên biển số bằng màu riêng
        if (config.detectPlatesAndOcr) {
            plateMatches.forEach { match ->
                platePaint.color = match.color
                canvas.drawRect(match.plate.box, platePaint)
                drawLabel(
                    canvas,
                    match.plate.text,
                    match.plate.box.left,
                    match.plate.box.top - 3f * scale,
                    match.color,
                    Color.BLACK
                )
            }
        }

        // 4. Bảng thông số góc trên trái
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

        // 5. Tọa độ GPS góc dưới bên phải (nếu không có thì hiện "null")
        val displayGps = gpsText?.takeIf { it.isNotBlank() } ?: "null"
        val gpsLabel = "GPS: $displayGps"
        val oldSize = textPaint.textSize
        textPaint.textSize = (18f * scale).coerceAtLeast(10f)
        val pad = (10f * scale).coerceAtLeast(5f)
        val tw = textPaint.measureText(gpsLabel)
        val th = textPaint.textSize
        val boxLeft = (source.width - tw - pad * 3f).coerceAtLeast(4f)
        val boxTop = (source.height - th - pad * 2.4f).coerceAtLeast(4f)
        val gpsRect = RectF(boxLeft, boxTop, source.width - pad, source.height - pad)
        val oldBg = textBgPaint.color
        textBgPaint.color = Color.argb(185, 0, 0, 0)
        canvas.drawRoundRect(gpsRect, 6f * scale, 6f * scale, textBgPaint)
        textPaint.color = Color.WHITE
        canvas.drawText(gpsLabel, boxLeft + pad, gpsRect.bottom - pad * 0.65f, textPaint)
        textBgPaint.color = oldBg
        textPaint.textSize = oldSize

        return output
    }

    /**
     * Chặn gắn nhầm biển số xe máy lên ô tô bên cạnh:
     * trả về true nếu tồn tại khung Xe máy thỏa:
     * (IoA >= 0.40f) || (moto.box.contains(pcx, pcy) && motoDist < carDist)
     */
    internal fun shouldExcludeMotorbikePlate(
        plateBox: RectF,
        motorbikes: List<VehiclePetItem>,
        cars: List<VehiclePetItem>
    ): Boolean {
        if (motorbikes.isEmpty()) return false
        val plateArea = (plateBox.width() * plateBox.height()).coerceAtLeast(0f)
        val pcx = plateBox.centerX()
        val pcy = plateBox.centerY()
        val minCarDist = cars.minOfOrNull { hypot(pcx - it.box.centerX(), pcy - it.box.centerY()) }

        return motorbikes.any { moto ->
            val ioa = if (plateArea > 0f) {
                val interW = (minOf(plateBox.right, moto.box.right) - maxOf(plateBox.left, moto.box.left)).coerceAtLeast(0f)
                val interH = (minOf(plateBox.bottom, moto.box.bottom) - maxOf(plateBox.top, moto.box.top)).coerceAtLeast(0f)
                (interW * interH) / plateArea
            } else {
                0f
            }
            if (ioa >= 0.40f) return@any true

            if (moto.box.contains(pcx, pcy)) {
                val motoDist = hypot(pcx - moto.box.centerX(), pcy - moto.box.centerY())
                return@any minCarDist == null || motoDist < minCarDist
            }
            false
        }
    }

    /**
     * Ghép biển số vào xe: ưu tiên xe chứa trọn plate.box có diện tích nhỏ nhất;
     * nếu hòa hoặc không chứa trọn thì chọn xe có tâm gần plate.box nhất (trong vùng mở rộng).
     */
    internal fun findBestVehicleIndex(plateBox: RectF, vehicles: List<VehiclePetItem>): Int? {
        if (vehicles.isEmpty()) return null
        val pcx = plateBox.centerX()
        val pcy = plateBox.centerY()

        val containing = vehicles.mapIndexedNotNull { idx, v ->
            if (v.box.contains(plateBox)) {
                val area = v.box.width() * v.box.height()
                val dist = hypot(pcx - v.box.centerX(), pcy - v.box.centerY())
                Triple(idx, area, dist)
            } else {
                null
            }
        }
        if (containing.isNotEmpty()) {
            return containing.minWith(compareBy({ it.second }, { it.third })).first
        }

        val centerInside = vehicles.mapIndexedNotNull { idx, v ->
            val marginX = v.box.width() * 0.10f
            val marginY = v.box.height() * 0.10f
            val expanded = RectF(v.box.left - marginX, v.box.top - marginY, v.box.right + marginX, v.box.bottom + marginY)
            if (expanded.contains(pcx, pcy)) {
                val area = v.box.width() * v.box.height()
                val dist = hypot(pcx - v.box.centerX(), pcy - v.box.centerY())
                Triple(idx, area, dist)
            } else {
                null
            }
        }
        return centerInside.minWithOrNull(compareBy({ it.second }, { it.third }))?.first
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
