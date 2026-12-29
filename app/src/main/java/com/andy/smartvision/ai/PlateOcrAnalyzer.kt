package com.andy.smartvision.ai

import android.graphics.Bitmap
import com.google.mlkit.vision.common.InputImage
import com.google.mlkit.vision.text.TextRecognition
import com.google.mlkit.vision.text.latin.TextRecognizerOptions
import kotlinx.coroutines.suspendCancellableCoroutine
import kotlin.coroutines.resume

class PlateOcrAnalyzer {
    private val recognizer = TextRecognition.getClient(TextRecognizerOptions.DEFAULT_OPTIONS)

    suspend fun readPlateText(plateBitmap: Bitmap): String = suspendCancellableCoroutine { cont ->
        val image = InputImage.fromBitmap(plateBitmap, 0)
        recognizer.process(image)
            .addOnSuccessListener { visionText ->
                val cleaned = visionText.text
                    .replace("\n", "")
                    .replace(" ", "")
                    .uppercase()
                    .replace(Regex("[^A-Z0-9.-]"), "")
                cont.resume(if (cleaned.length >= 4) cleaned else "UNKNOWN")
            }
            .addOnFailureListener {
                cont.resume("UNKNOWN")
            }
    }

    fun close() = recognizer.close()
}
