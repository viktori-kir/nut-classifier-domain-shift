package kz.kbtu.nutclassifier

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import android.content.Context
import android.graphics.Bitmap
import org.json.JSONObject
import java.nio.FloatBuffer
import kotlin.math.exp

/** Результат: вероятности 8 классов (после softmax). */
class Prediction(val probs: FloatArray, private val classes: List<String>) {
    /** Три самых вероятных класса: (имя, вероятность). */
    val top3: List<Pair<String, Float>>
        get() = probs.indices.sortedByDescending { probs[it] }.take(3).map { classes[it] to probs[it] }
    val confidence: Float get() = probs.max()
}

/**
 * Модель ONNX + та же предобработка, что build_transforms(train=False) в nutdata.py:
 * короткая сторона -> 224, центральный кроп 224x224, /255, нормализация ImageNet, порядок CHW.
 */
class Classifier(context: Context) : AutoCloseable {
    private val env = OrtEnvironment.getEnvironment()
    private val session: OrtSession
    val classes: List<String>
    val threshold: Float          // порог по умолчанию: 95% покрытия на val (дополнение к H4)
    val runName: String
    private val mean: FloatArray
    private val std: FloatArray
    private val size: Int

    init {
        val meta = JSONObject(context.assets.open("model_meta.json").bufferedReader().readText())
        val cls = meta.getJSONArray("classes")
        classes = List(cls.length()) { cls.getString(it) }
        mean = FloatArray(3) { meta.getJSONArray("mean").getDouble(it).toFloat() }
        std = FloatArray(3) { meta.getJSONArray("std").getDouble(it).toFloat() }
        size = meta.getInt("size")
        threshold = meta.getDouble("threshold").toFloat()
        runName = meta.getString("run")
        session = env.createSession(context.assets.open("nut_model.onnx").readBytes())
    }

    /** Resize(224) + CenterCrop(224), как в torchvision. */
    fun preprocess(src: Bitmap): Bitmap {
        // целевой размер считаем от исходного фото, как torchvision: короткая сторона = 224,
        // длинная = int(224 * длинная / короткая)
        val (w, h) = if (src.width <= src.height)
            size to (size.toLong() * src.height / src.width).toInt()
        else
            (size.toLong() * src.width / src.height).toInt() to size
        // большое фото (12 Мп) уменьшаем вдвое, пока можно: билинейное сжатие за один шаг
        // с 4000 до 224 px даёт «лесенку» (нет сглаживания, которое делает PIL)
        var bmp = src
        while (bmp.width / 2 >= 2 * w && bmp.height / 2 >= 2 * h) {
            bmp = Bitmap.createScaledBitmap(bmp, bmp.width / 2, bmp.height / 2, true)
        }
        val resized = Bitmap.createScaledBitmap(bmp, w, h, true)
        // центральный кроп; Math.rint округляет .5 к чётному, как round() в Python
        val left = Math.rint((w - size) / 2.0).toInt()
        val top = Math.rint((h - size) / 2.0).toInt()
        return Bitmap.createBitmap(resized, left, top, size, size)
    }

    fun predict(src: Bitmap): Prediction {
        val img = preprocess(src)
        val px = IntArray(size * size)
        img.getPixels(px, 0, size, 0, 0, size, size)          // каждый пиксель - ARGB в одном Int
        val buf = FloatBuffer.allocate(3 * size * size)
        for (c in 0 until 3) {                                  // CHW: сначала весь R, потом G, потом B
            val shift = 16 - 8 * c                              // R: 16, G: 8, B: 0
            for (p in px) {
                val v = (p shr shift) and 0xFF
                buf.put((v / 255f - mean[c]) / std[c])
            }
        }
        buf.rewind()
        val shape = longArrayOf(1, 3, size.toLong(), size.toLong())
        OnnxTensor.createTensor(env, buf, shape).use { input ->
            session.run(mapOf("input" to input)).use { result ->
                @Suppress("UNCHECKED_CAST")
                val logits = (result.get(0).value as Array<FloatArray>)[0]
                val m = logits.max()                            // softmax, устойчивый к переполнению
                val e = logits.map { exp(it - m) }
                val s = e.sum()
                return Prediction(FloatArray(logits.size) { e[it] / s }, classes)
            }
        }
    }

    override fun close() = session.close()
}
