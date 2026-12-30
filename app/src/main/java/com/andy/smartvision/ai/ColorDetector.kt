package com.andy.smartvision.ai

import android.graphics.Bitmap
import android.graphics.Color
import android.graphics.Rect

object ColorDetector {
    fun detectVehicleColor(frame: Bitmap, box: Rect): String {
        val left = box.left.coerceIn(0, frame.width - 1)
        val top = box.top.coerceIn(0, frame.height - 1)
        val right = box.right.coerceIn(left + 1, frame.width)
        val bottom = box.bottom.coerceIn(top + 1, frame.height)

        // Lấy vùng thân xe / nắp capo thấp hơn (x: 25%..75%, y: 45%..80%), né kính chắn gió, bánh xe và nền đường
        val cx1 = left + ((right - left) * 0.25f).toInt()
        val cx2 = left + ((right - left) * 0.75f).toInt()
        val cy1 = top + ((bottom - top) * 0.45f).toInt()
        val cy2 = top + ((bottom - top) * 0.80f).toInt()

        val counts = mutableMapOf<String, Int>()
        val hsv = FloatArray(3)
        val stepX = ((cx2 - cx1) / 10).coerceAtLeast(1)
        val stepY = ((cy2 - cy1) / 10).coerceAtLeast(1)

        var y = cy1
        while (y < cy2) {
            var x = cx1
            while (x < cx2) {
                val pixel = frame.getPixel(x, y)
                Color.colorToHSV(pixel, hsv)
                // Bỏ qua pixel chói lóa / phản chiếu kính
                if (hsv[2] > 0.96f && hsv[1] < 0.08f) {
                    x += stepX
                    continue
                }
                val name = classifyHsv(hsv[0], hsv[1], hsv[2])
                counts[name] = (counts[name] ?: 0) + 1
                x += stepX
            }
            y += stepY
        }
        return counts.maxByOrNull { it.value }?.key ?: "KhongRo"
    }

    private fun classifyNeutral(v: Float): String = when {
        v >= 0.62f -> "Trang"
        v >= 0.28f -> "XamBac"
        else -> "Den"
    }

    private fun classifyHsv(h: Float, s: Float, v: Float): String {
        if (s < 0.25f) return classifyNeutral(v)
        return when {
            h < 15f || h >= 340f -> "Do"
            h < 40f -> "Cam"
            h < 68f -> "Vang"
            h < 165f -> "XanhLa"
            h < 255f -> if (s >= 0.28f) "XanhDuong" else classifyNeutral(v)
            h < 295f -> "Tim"
            else -> "Hong"
        }
    }
}
