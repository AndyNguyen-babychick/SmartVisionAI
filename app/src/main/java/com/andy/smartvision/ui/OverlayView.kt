package com.andy.smartvision.ui

import android.content.Context
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.RectF
import android.graphics.Typeface
import android.util.AttributeSet
import android.view.View
import com.andy.smartvision.ai.DetectedPlate
import com.andy.smartvision.model.FaceTrackItem
import com.andy.smartvision.model.VehiclePetItem
import kotlin.math.hypot

class OverlayView @JvmOverloads constructor(
    context: Context,
    attrs: AttributeSet? = null,
    defStyleAttr: Int = 0
) : View(context, attrs, defStyleAttr) {

    private val platePalette = intArrayOf(
        Color.parseColor("#FFEA00"),
        Color.parseColor("#FF5252"),
        Color.parseColor("#00E676"),
        Color.parseColor("#E040FB"),
        Color.parseColor("#FF9100"),
        Color.parseColor("#18FFFF")
    )

    private val facePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.parseColor("#00E676")
        style = Paint.Style.STROKE
        strokeWidth = 3f
    }

    private val platePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE
        strokeWidth = 4f
    }

    private val dotFillPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.FILL
    }

    private val dotStrokePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.BLACK
        style = Paint.Style.STROKE
        strokeWidth = 2.5f
    }

    private val bgPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.FILL
    }

    private val textPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        typeface = Typeface.create(Typeface.DEFAULT, Typeface.BOLD)
        textSize = 26f
    }

    private var srcWidth: Int = 1
    private var srcHeight: Int = 1
    private var faces: List<FaceTrackItem> = emptyList()
    private var objects: List<VehiclePetItem> = emptyList()
    private var plates: List<DetectedPlate> = emptyList()

    fun updateResults(
        sourceWidth: Int,
        sourceHeight: Int,
        faces: List<FaceTrackItem>,
        objects: List<VehiclePetItem>,
        plates: List<DetectedPlate>
    ) {
        this.srcWidth = sourceWidth.coerceAtLeast(1)
        this.srcHeight = sourceHeight.coerceAtLeast(1)
        this.faces = faces
        this.objects = objects
        this.plates = plates
        postInvalidate()
    }

    override fun onDraw(canvas: Canvas) {
        super.onDraw(canvas)
        if (width <= 0 || height <= 0) return

        // Ánh xạ FIT_CENTER khớp chính xác với PreviewView(scaleType = fitCenter)
        val scale = minOf(width.toFloat() / srcWidth.toFloat(), height.toFloat() / srcHeight.toFloat())
        val offsetX = (width - srcWidth * scale) / 2f
        val offsetY = (height - srcHeight * scale) / 2f

        fun mapBox(box: RectF): RectF = RectF(
            box.left * scale + offsetX,
            box.top * scale + offsetY,
            box.right * scale + offsetX,
            box.bottom * scale + offsetY
        )

        val persons = objects.filter { it.label == "Người" }
        val cars = objects.filter { it.label == "Ô tô" }
        val motorbikes = objects.filter { it.label == "Xe máy" }
        val twoWheelers = objects.filter { it.label == "Xe máy" || it.label == "Xe đạp" }

        // 1. Người: chấm vàng (#FFEA00) + khung xanh lá (#00E676)
        persons.forEach { p ->
            val r = mapBox(p.box)
            dotFillPaint.color = Color.parseColor("#FFEA00")
            canvas.drawCircle(r.centerX(), r.centerY(), 11f, dotFillPaint)
            canvas.drawCircle(r.centerX(), r.centerY(), 11f, dotStrokePaint)
        }
        faces.forEachIndexed { idx, f ->
            val r = mapBox(f.box)
            val ix = r.width() * 0.06f
            val iy = r.height() * 0.06f
            val compact = RectF(r.left + ix, r.top + iy, r.right - ix, r.bottom - iy)
            if (compact.width() > 4f && compact.height() > 4f) {
                canvas.drawRect(compact, facePaint)
                drawLabel(canvas, "#${idx + 1}", compact.left, compact.top - 4f, Color.parseColor("#00E676"))
            }
        }

        // 2. Ghép biển số CHỈ với Ô tô (chặn nhầm biển số xe máy)
        val carColorMap = mutableMapOf<Int, Int>()
        val carPlateMap = mutableMapOf<Int, String>()
        plates.forEachIndexed { idx, plate ->
            val color = platePalette[idx % platePalette.size]
            val pr = mapBox(plate.box)
            platePaint.color = color
            canvas.drawRect(pr, platePaint)
            drawLabel(canvas, plate.text, pr.left, pr.top - 4f, color)

            val pcx = plate.box.centerX()
            val pcy = plate.box.centerY()
            val motoDist = motorbikes
                .filter { it.box.contains(pcx, pcy) }
                .minOfOrNull { hypot(pcx - it.box.centerX(), pcy - it.box.centerY()) }
            val carDist = cars.minOfOrNull { hypot(pcx - it.box.centerX(), pcy - it.box.centerY()) }
            val belongsToMoto = motoDist != null && (carDist == null || motoDist < carDist)

            if (!belongsToMoto) {
                val matchedIdx = cars.indices
                    .filter { cars[it].box.contains(plate.box) }
                    .minByOrNull { cars[it].box.width() * cars[it].box.height() }
                    ?: cars.indices
                        .filter { cars[it].box.contains(pcx, pcy) }
                        .minByOrNull { cars[it].box.width() * cars[it].box.height() }
                if (matchedIdx != null && !carColorMap.containsKey(matchedIdx)) {
                    carColorMap[matchedIdx] = color
                    carPlateMap[matchedIdx] = plate.text
                }
            }
        }

        // 3. Xe máy / Xe đạp: chỉ chấm tròn
        twoWheelers.forEach { item ->
            val r = mapBox(item.box)
            dotFillPaint.color = Color.parseColor("#29B6F6")
            canvas.drawCircle(r.centerX(), r.centerY(), 9f, dotFillPaint)
            canvas.drawCircle(r.centerX(), r.centerY(), 9f, dotStrokePaint)
        }

        // 4. Ô tô: chấm tròn + nhãn gọn
        cars.forEachIndexed { idx, car ->
            val r = mapBox(car.box)
            val color = carColorMap[idx] ?: Color.parseColor("#29B6F6")
            dotFillPaint.color = color
            canvas.drawCircle(r.centerX(), r.centerY(), 12f, dotFillPaint)
            canvas.drawCircle(r.centerX(), r.centerY(), 12f, dotStrokePaint)

            val parts = buildList {
                if (!car.colorName.isNullOrBlank()) add(car.colorName)
                if (!car.brandName.isNullOrBlank()) add(car.brandName)
                carPlateMap[idx]?.let { add(it) }
            }
            if (parts.isNotEmpty()) {
                val label = parts.joinToString(" • ")
                val tw = textPaint.measureText(label) + 14f
                drawLabel(canvas, label, r.centerX() - tw / 2f, r.centerY() - 18f, color)
            }
        }
    }

    private fun drawLabel(canvas: Canvas, text: String, x: Float, y: Float, bgColor: Int) {
        val tw = textPaint.measureText(text)
        val th = textPaint.textSize
        val safeX = x.coerceIn(4f, (width - tw - 14f).coerceAtLeast(4f))
        val safeY = y.coerceAtLeast(th + 8f)
        val rect = RectF(safeX, safeY - th - 4f, safeX + tw + 10f, safeY + 4f)
        bgPaint.color = bgColor
        textPaint.color = Color.BLACK
        canvas.drawRoundRect(rect, 4f, 4f, bgPaint)
        canvas.drawText(text, safeX + 5f, safeY - 2f, textPaint)
    }
}
