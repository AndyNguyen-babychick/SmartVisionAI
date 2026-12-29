package com.andy.smartvision.ai

import android.graphics.Bitmap
import android.graphics.Color
import kotlin.math.abs

object BestShotScorer {
    fun scoreSharpness(crop: Bitmap): Double {
        val w = crop.width
        val h = crop.height
        if (w < 6 || h < 6) return 0.0

        val gray = IntArray(w * h)
        for (y in 0 until h) {
            for (x in 0 until w) {
                val p = crop.getPixel(x, y)
                gray[y * w + x] = (Color.red(p) * 299 + Color.green(p) * 587 + Color.blue(p) * 114) / 1000
            }
        }

        var sum = 0.0
        var sumSq = 0.0
        var count = 0
        for (y in 1 until h - 1) {
            for (x in 1 until w - 1) {
                val lap = 4 * gray[y * w + x] -
                    gray[(y - 1) * w + x] -
                    gray[(y + 1) * w + x] -
                    gray[y * w + (x - 1)] -
                    gray[y * w + (x + 1)]
                val v = abs(lap).toDouble()
                sum += v
                sumSq += v * v
                count++
            }
        }
        if (count == 0) return 0.0
        val mean = sum / count
        return (sumSq / count) - (mean * mean)
    }

    fun sanitizeForFilename(raw: String): String =
        raw.uppercase().replace(Regex("[^A-Z0-9]"), "").ifEmpty { "UNKNOWN" }
}
