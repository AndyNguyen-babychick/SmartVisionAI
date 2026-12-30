package com.andy.smartvision.ai

import android.content.Context
import android.graphics.Bitmap
import android.util.Base64
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import org.json.JSONArray
import org.json.JSONObject
import java.io.ByteArrayOutputStream
import java.net.HttpURLConnection
import java.net.URL

enum class AiMode { FREE_DEFAULT, CUSTOM_API }
enum class AiProvider { GEMINI, OPENAI_COMPAT }

data class AiVerifierConfig(
    val aiMode: AiMode = AiMode.FREE_DEFAULT,
    val provider: AiProvider = AiProvider.GEMINI,
    val baseUrl: String = "",
    val apiKey: String = "",
    val modelName: String = DEFAULT_GEMINI_MODEL
) {
    companion object {
        const val DEFAULT_GEMINI_MODEL = "gemini-2.0-flash"
        const val DEFAULT_OPENAI_BASE_URL = "https://api.openai.com/v1"
        const val DEFAULT_OPENAI_MODEL = "gpt-4o-mini"
    }
}

sealed class AiVerifyResult {
    data class Success(val message: String) : AiVerifyResult()
    data class NeedsApiKey(val message: String) : AiVerifyResult()
    data class Error(val message: String) : AiVerifyResult()
}

class CloudAiVerifier(context: Context) {

    private val prefs = context.getSharedPreferences(PREFS_NAME, Context.MODE_PRIVATE)

    fun loadConfig(): AiVerifierConfig {
        val mode = runCatching {
            AiMode.valueOf(prefs.getString(KEY_MODE, AiMode.FREE_DEFAULT.name) ?: AiMode.FREE_DEFAULT.name)
        }.getOrDefault(AiMode.FREE_DEFAULT)

        val provider = runCatching {
            AiProvider.valueOf(prefs.getString(KEY_PROVIDER, AiProvider.GEMINI.name) ?: AiProvider.GEMINI.name)
        }.getOrDefault(AiProvider.GEMINI)

        val baseUrl = prefs.getString(KEY_BASE_URL, "") ?: ""
        val apiKey = prefs.getString(KEY_API_KEY, "") ?: ""
        val defaultModel = if (provider == AiProvider.GEMINI) {
            AiVerifierConfig.DEFAULT_GEMINI_MODEL
        } else {
            AiVerifierConfig.DEFAULT_OPENAI_MODEL
        }
        val modelName = prefs.getString(KEY_MODEL_NAME, defaultModel).orEmpty().ifBlank { defaultModel }

        return AiVerifierConfig(
            aiMode = mode,
            provider = provider,
            baseUrl = baseUrl,
            apiKey = apiKey,
            modelName = modelName
        )
    }

    fun saveConfig(config: AiVerifierConfig) {
        prefs.edit()
            .putString(KEY_MODE, config.aiMode.name)
            .putString(KEY_PROVIDER, config.provider.name)
            .putString(KEY_BASE_URL, config.baseUrl.trim())
            .putString(KEY_API_KEY, config.apiKey.trim())
            .putString(KEY_MODEL_NAME, config.modelName.trim())
            .apply()
    }

    suspend fun verifyImage(source: Bitmap): AiVerifyResult = withContext(Dispatchers.IO) {
        val config = loadConfig()
        val apiKey = config.apiKey.trim()
        if (apiKey.isEmpty()) {
            return@withContext AiVerifyResult.NeedsApiKey(
                if (config.aiMode == AiMode.FREE_DEFAULT) {
                    "Chưa có Gemini Free API Key. Vui lòng nhập API Key (hoặc cấu hình API bên ngoài) để kiểm chứng bằng AI."
                } else {
                    "Chưa nhập API Key trong cấu hình AI."
                }
            )
        }

        val jpegBytes = compressForUpload(source, maxSide = 1024, quality = 75)
        val base64Image = Base64.encodeToString(jpegBytes, Base64.NO_WRAP)

        val effectiveProvider = if (config.aiMode == AiMode.FREE_DEFAULT) AiProvider.GEMINI else config.provider
        return@withContext try {
            when (effectiveProvider) {
                AiProvider.GEMINI -> callGemini(
                    model = config.modelName.ifBlank { AiVerifierConfig.DEFAULT_GEMINI_MODEL },
                    apiKey = apiKey,
                    base64Image = base64Image
                )
                AiProvider.OPENAI_COMPAT -> callOpenAiCompatible(
                    baseUrl = config.baseUrl.ifBlank { AiVerifierConfig.DEFAULT_OPENAI_BASE_URL },
                    model = config.modelName.ifBlank { AiVerifierConfig.DEFAULT_OPENAI_MODEL },
                    apiKey = apiKey,
                    base64Image = base64Image
                )
            }
        } catch (e: Exception) {
            AiVerifyResult.Error("Lỗi kết nối AI: ${e.message ?: "Không xác định"}")
        }
    }

    private fun callGemini(model: String, apiKey: String, base64Image: String): AiVerifyResult {
        val endpoint = "https://generativelanguage.googleapis.com/v1beta/models/$model:generateContent?key=$apiKey"
        val body = JSONObject().apply {
            put(
                "contents",
                JSONArray().put(
                    JSONObject().apply {
                        put(
                            "parts",
                            JSONArray()
                                .put(JSONObject().put("text", VERIFY_PROMPT))
                                .put(
                                    JSONObject().put(
                                        "inline_data",
                                        JSONObject()
                                            .put("mime_type", "image/jpeg")
                                            .put("data", base64Image)
                                    )
                                )
                        )
                    }
                )
            )
        }

        val (code, responseText) = postJson(endpoint, body.toString(), null)
        if (code !in 200..299) {
            return AiVerifyResult.Error("Gemini API lỗi ($code): ${extractErrorMessage(responseText)}")
        }

        val json = JSONObject(responseText)
        val text = json.optJSONArray("candidates")
            ?.optJSONObject(0)
            ?.optJSONObject("content")
            ?.optJSONArray("parts")
            ?.optJSONObject(0)
            ?.optString("text")
            ?.trim()
            .orEmpty()

        return if (text.isNotEmpty()) {
            AiVerifyResult.Success(text)
        } else {
            AiVerifyResult.Error("Gemini không trả về nội dung phân tích.")
        }
    }

    private fun callOpenAiCompatible(
        baseUrl: String,
        model: String,
        apiKey: String,
        base64Image: String
    ): AiVerifyResult {
        val endpoint = baseUrl.trimEnd('/') + "/chat/completions"
        val body = JSONObject().apply {
            put("model", model)
            put(
                "messages",
                JSONArray().put(
                    JSONObject().apply {
                        put("role", "user")
                        put(
                            "content",
                            JSONArray()
                                .put(
                                    JSONObject()
                                        .put("type", "text")
                                        .put("text", VERIFY_PROMPT)
                                )
                                .put(
                                    JSONObject()
                                        .put("type", "image_url")
                                        .put(
                                            "image_url",
                                            JSONObject().put("url", "data:image/jpeg;base64,$base64Image")
                                        )
                                )
                        )
                    }
                )
            )
            put("max_tokens", 500)
        }

        val headers = mapOf("Authorization" to "Bearer $apiKey")
        val (code, responseText) = postJson(endpoint, body.toString(), headers)
        if (code !in 200..299) {
            return AiVerifyResult.Error("API lỗi ($code): ${extractErrorMessage(responseText)}")
        }

        val json = JSONObject(responseText)
        val text = json.optJSONArray("choices")
            ?.optJSONObject(0)
            ?.optJSONObject("message")
            ?.optString("content")
            ?.trim()
            .orEmpty()

        return if (text.isNotEmpty()) {
            AiVerifyResult.Success(text)
        } else {
            AiVerifyResult.Error("API không trả về nội dung phân tích.")
        }
    }

    private fun postJson(
        endpoint: String,
        jsonBody: String,
        extraHeaders: Map<String, String>?
    ): Pair<Int, String> {
        val conn = (URL(endpoint).openConnection() as HttpURLConnection)
        return try {
            conn.requestMethod = "POST"
            conn.connectTimeout = 20_000
            conn.readTimeout = 30_000
            conn.doOutput = true
            conn.setRequestProperty("Content-Type", "application/json; charset=UTF-8")
            extraHeaders?.forEach { (k, v) -> conn.setRequestProperty(k, v) }

            conn.outputStream.use { out ->
                out.write(jsonBody.toByteArray(Charsets.UTF_8))
                out.flush()
            }

            val code = conn.responseCode
            val stream = if (code in 200..299) conn.inputStream else conn.errorStream
            val text = stream?.bufferedReader(Charsets.UTF_8)?.use { it.readText() } ?: ""
            Pair(code, text)
        } finally {
            conn.disconnect()
        }
    }

    private fun extractErrorMessage(raw: String): String = try {
        val obj = JSONObject(raw)
        obj.optJSONObject("error")?.optString("message")?.takeIf { it.isNotBlank() }
            ?: raw.take(200)
    } catch (_: Exception) {
        raw.take(200)
    }

    private fun compressForUpload(source: Bitmap, maxSide: Int, quality: Int): ByteArray {
        val longest = maxOf(source.width, source.height).coerceAtLeast(1)
        val scaled = if (longest > maxSide) {
            val ratio = maxSide.toFloat() / longest.toFloat()
            val w = (source.width * ratio).toInt().coerceAtLeast(1)
            val h = (source.height * ratio).toInt().coerceAtLeast(1)
            Bitmap.createScaledBitmap(source, w, h, true)
        } else {
            source
        }

        val out = ByteArrayOutputStream()
        scaled.compress(Bitmap.CompressFormat.JPEG, quality, out)
        if (scaled !== source && !scaled.isRecycled) {
            scaled.recycle()
        }
        return out.toByteArray()
    }

    companion object {
        private const val PREFS_NAME = "smartvision_ai_prefs"
        private const val KEY_MODE = "ai_mode"
        private const val KEY_PROVIDER = "provider"
        private const val KEY_BASE_URL = "base_url"
        private const val KEY_API_KEY = "api_key"
        private const val KEY_MODEL_NAME = "model_name"

        private const val VERIFY_PROMPT =
            "Hãy kiểm chứng nhanh ảnh giao thông/an ninh này bằng tiếng Việt ngắn gọn theo 4 ý:\n" +
                "1. Số lượng người nhìn thấy\n" +
                "2. Loại & màu sắc phương tiện\n" +
                "3. Biển số xe nhìn rõ nhất (nếu có)\n" +
                "4. Lưu ý nếu ảnh mờ, ngược sáng hoặc khó nhận diện."
    }
}
