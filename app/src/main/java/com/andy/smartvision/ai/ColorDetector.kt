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

        val boxH = bottom - top
        val isFarVehicle = boxH < 120
        // Xe ở xa: thu hẹp vùng mẫu vào giữa thân xe hơn; xe gần: x 25%..75%, y 42%..78%
        val xStartRatio = if (isFarVehicle) 0.32f else 0.25f
        val xEndRatio = if (isFarVehicle) 0.68f else 0.75f
        val yStartRatio = if (isFarVehicle) 0.48f else 0.42f
        val yEndRatio = if (isFarVehicle) 0.76f else 0.78f

        val cx1 = left + ((right - left) * xStartRatio).toInt()
        val cx2 = left + ((right - left) * xEndRatio).toInt()
        val cy1 = top + (boxH * yStartRatio).toInt()
        val cy2 = top + (boxH * yEndRatio).toInt()

        val samples = mutableListOf<Triple<Float, Float, Float>>()
        val hsv = FloatArray(3)
        val stepX = ((cx2 - cx1) / 10).coerceAtLeast(1)
        val stepY = ((cy2 - cy1) / 10).coerceAtLeast(1)

        var brightCount = 0
        var y = cy1
        while (y < cy2) {
            var x = cx1
            while (x < cx2) {
                val pixel = frame.getPixel(x, y)
                Color.colorToHSV(pixel, hsv)
                // Bỏ qua pixel chói lóa / phản chiếu kính
                if (!(hsv[2] > 0.96f && hsv[1] < 0.08f)) {
                    samples.add(Triple(hsv[0], hsv[1], hsv[2]))
                    if (hsv[2] >= 0.25f) brightCount++
                }
                x += stepX
            }
            y += stepY
        }

        if (samples.isEmpty()) return "KhongRo"

        // Chỉ bỏ qua pixel bóng tối sâu (v < 0.15f) khi vùng mẫu có >= 30% pixel sáng (tránh sai màu xe đen)
        val ignoreDeepShadow = brightCount >= (samples.size * 0.30f)
        val counts = mutableMapOf<String, Int>()
        for ((h, s, v) in samples) {
            if (ignoreDeepShadow && v < 0.15f) continue
            val name = classifyHsv(h, s, v)
            counts[name] = (counts[name] ?: 0) + 1
        }
        return counts.maxByOrNull { it.value }?.key ?: "KhongRo"
    }

    private fun classifyNeutral(v: Float): String = when {
        v >= 0.58f -> "Trang"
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
