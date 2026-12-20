package kz.kbtu.nutclassifier

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import android.content.Context
import android.graphics.Bitmap
import org.json.JSONObject
import java.nio.FloatBuffer
import kotlin.math.exp
import java.nio.ByteBuffer
import kotlin.math.abs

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



    /**
     * Веса фильтра BILINEAR из Pillow (Image.resize): треугольное ядро, растянутое в scale раз
     * при уменьшении (сглаживание). Для каждого выходного пикселя: первый входной индекс и веса.
     */
    private fun pilWeights(inSize: Int, outSize: Int): Pair<IntArray, Array<FloatArray>> {
        val scale = inSize.toDouble() / outSize
        val fs = maxOf(scale, 1.0)                 // ширина ядра: при уменьшении растёт
        val starts = IntArray(outSize)
        val weights = Array(outSize) { xx ->
            val center = (xx + 0.5) * scale
            val xmin = maxOf((center - fs + 0.5).toInt(), 0)
            val xmax = minOf((center + fs + 0.5).toInt(), inSize)
            starts[xx] = xmin
            val w = DoubleArray(xmax - xmin) { x -> maxOf(0.0, 1.0 - abs((x + xmin - center + 0.5) / fs)) }
            val s = w.sum()
            FloatArray(w.size) { (w[it] / s).toFloat() }
        }
        return starts to weights
    }

    /**
     * Resize(224) + CenterCrop(224) + нормализация, как в torchvision/Pillow.
     * Возвращает тензор 3x224x224 (CHW).
     */
    fun preprocess(src: Bitmap): FloatArray {
        val srcW = src.width
        val srcH = src.height
        val (w, h) = if (srcW <= srcH)
            size to (size.toLong() * srcH / srcW).toInt()
        else
            (size.toLong() * srcW / srcH).toInt() to size

        // Сырые байты пикселей (R,G,B,A) БЕЗ перевода цвета в sRGB.
        // getPixels() переводит Display P3 -> sRGB, а Pillow берёт числа из JPEG как есть.
        val stride = src.rowBytes
        val raw = ByteBuffer.allocate(stride * srcH)
        src.copyPixelsToBuffer(raw)
        val px = raw.array()

        // Проход 1: по горизонтали, srcH x w x 3; округляем до 8 бит, как Pillow между проходами
        val (xs, xw) = pilWeights(srcW, w)
        val tmp = FloatArray(srcH * w * 3)
        for (y in 0 until srcH) {
            for (xx in 0 until w) {
                var r = 0f; var g = 0f; var b = 0f
                val ws = xw[xx]
                var o = y * stride + xs[xx] * 4
                for (i in ws.indices) {
                    r += ws[i] * (px[o].toInt() and 0xFF)
                    g += ws[i] * (px[o + 1].toInt() and 0xFF)
                    b += ws[i] * (px[o + 2].toInt() and 0xFF)
                    o += 4
                }
                val t = (y * w + xx) * 3
                tmp[t] = (r + 0.5f).toInt().coerceIn(0, 255).toFloat()
                tmp[t + 1] = (g + 0.5f).toInt().coerceIn(0, 255).toFloat()
                tmp[t + 2] = (b + 0.5f).toInt().coerceIn(0, 255).toFloat()
            }
        }

        // Центральный кроп; Math.rint = round() в Python
        val left = Math.rint((w - size) / 2.0).toInt()
        val top = Math.rint((h - size) / 2.0).toInt()

        // Проход 2: по вертикали, только строки и столбцы кропа; сразу /255 и нормализация, CHW
        val (ys, yw) = pilWeights(srcH, h)
        val out = FloatArray(3 * size * size)
        val plane = size * size
        for (yy in 0 until size) {
            val ws = yw[top + yy]
            val y0 = ys[top + yy]
            for (xx in 0 until size) {
                var r = 0f; var g = 0f; var b = 0f
                for (i in ws.indices) {
                    val t = ((y0 + i) * w + (left + xx)) * 3
                    r += ws[i] * tmp[t]; g += ws[i] * tmp[t + 1]; b += ws[i] * tmp[t + 2]
                }
                val p = yy * size + xx
                out[p]             = ((r + 0.5f).toInt().coerceIn(0, 255) / 255f - mean[0]) / std[0]
                out[plane + p]     = ((g + 0.5f).toInt().coerceIn(0, 255) / 255f - mean[1]) / std[1]
                out[2 * plane + p] = ((b + 0.5f).toInt().coerceIn(0, 255) / 255f - mean[2]) / std[2]
            }
        }
        return out
    }

    fun predict(src: Bitmap): Prediction {
        val buf = FloatBuffer.wrap(preprocess(src))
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
