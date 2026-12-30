package com.andy.smartvision.util

import android.content.Context
import android.graphics.Bitmap
import android.net.Uri
import com.andy.smartvision.ai.BestShotScorer
import java.io.File
import java.io.FileOutputStream
import java.text.SimpleDateFormat
import java.util.*

class SessionStorage(private val context: Context) {
    private val baseDir: File
        get() = File(context.getExternalFilesDir(null), "SmartVisionSessions").apply { mkdirs() }

    fun createSessionDir(prefix: String = "SESSION"): File {
        val stamp = SimpleDateFormat("yyyyMMdd_HHmmss", Locale.getDefault()).format(Date())
        return File(baseDir, "${prefix}_$stamp").apply {
            mkdirs()
            File(this, "plates").mkdirs()
        }
    }

    fun copyRawFromUri(sessionDir: File, uri: Uri, isVideo: Boolean): File {
        val ext = if (isVideo) "mp4" else "jpg"
        val dest = File(sessionDir, "${sessionDir.name}_RAW.$ext")
        context.contentResolver.openInputStream(uri)?.use { input ->
            FileOutputStream(dest).use { output ->
                input.copyTo(output)
            }
        }
        return dest
    }

    fun saveAiBitmap(sessionDir: File, bitmap: Bitmap): File {
        val file = File(sessionDir, "${sessionDir.name}_AI.jpg")
        FileOutputStream(file).use { out ->
            bitmap.compress(Bitmap.CompressFormat.JPEG, 92, out)
        }
        return file
    }

    fun savePlateBestShot(
        sessionDir: File,
        crop: Bitmap,
        plateOcr: String,
        brandName: String,
        colorName: String
    ): File {
        val platesDir = File(sessionDir, "plates").apply { mkdirs() }
        val p = BestShotScorer.sanitizeForFilename(plateOcr)
        val c = BestShotScorer.sanitizeForFilename(colorName)
        val t = SimpleDateFormat("HHmmss", Locale.getDefault()).format(Date())
        val nameParts = buildList {
            add(p)
            if (brandName.isNotBlank()) add(BestShotScorer.sanitizeForFilename(brandName))
            add(c)
            add(t)
        }
        val file = File(platesDir, "${nameParts.joinToString("_")}.jpg")
        FileOutputStream(file).use { out ->
            crop.compress(Bitmap.CompressFormat.JPEG, 95, out)
        }
        return file
    }

    fun listSessions(): List<File> =
        baseDir.listFiles()?.filter { it.isDirectory }?.sortedByDescending { it.lastModified() } ?: emptyList()
}
