package com.andy.smartvision.ai

import android.content.Context
import org.tensorflow.lite.Interpreter
import org.tensorflow.lite.gpu.CompatibilityList
import org.tensorflow.lite.gpu.GpuDelegate
import java.io.FileInputStream
import java.nio.MappedByteBuffer
import java.nio.channels.FileChannel

class TfliteGpuRunner(private val context: Context) {
    private var gpuDelegate: GpuDelegate? = null
    private val interpreters = mutableMapOf<String, Interpreter>()

    fun loadModel(assetPath: String): Interpreter? {
        interpreters[assetPath]?.let { return it }
        return try {
            val buffer = loadModelFile(assetPath)
            val options = Interpreter.Options().apply {
                val compatList = CompatibilityList()
                if (compatList.isDelegateSupportedOnThisDevice) {
                    val delegate = GpuDelegate(compatList.bestOptionsForThisDevice)
                    gpuDelegate = delegate
                    addDelegate(delegate)
                } else {
                    setNumThreads(4)
                }
            }
            val interpreter = Interpreter(buffer, options)
            interpreters[assetPath] = interpreter
            interpreter
        } catch (_: Exception) {
            null // Chưa chép file .tflite vào assets/models thì bỏ qua an toàn
        }
    }

    private fun loadModelFile(assetPath: String): MappedByteBuffer {
        val afd = context.assets.openFd(assetPath)
        val inputStream = FileInputStream(afd.fileDescriptor)
        val fileChannel = inputStream.channel
        return fileChannel.map(FileChannel.MapMode.READ_ONLY, afd.startOffset, afd.declaredLength)
    }

    fun closeAll() {
        interpreters.values.forEach { it.close() }
        interpreters.clear()
        gpuDelegate?.close()
        gpuDelegate = null
    }
}
