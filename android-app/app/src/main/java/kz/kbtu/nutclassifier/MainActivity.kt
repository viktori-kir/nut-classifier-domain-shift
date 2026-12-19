package kz.kbtu.nutclassifier

import android.content.Context
import android.graphics.Bitmap
import android.graphics.ImageDecoder
import android.net.Uri
import android.os.Bundle
import android.provider.OpenableColumns
import androidx.activity.ComponentActivity
import androidx.activity.compose.BackHandler
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import androidx.activity.result.PickVisualMediaRequest
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.Image
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.aspectRatio
import androidx.compose.foundation.layout.fillMaxHeight
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.offset
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Scaffold
import androidx.compose.material3.Slider
import androidx.compose.material3.SliderDefaults
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableFloatStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.draw.rotate
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.res.painterResource
import androidx.compose.ui.text.SpanStyle
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.buildAnnotatedString
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextDecoration
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.text.withStyle
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.core.content.FileProvider
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import kz.kbtu.nutclassifier.ui.theme.Bagel
import kz.kbtu.nutclassifier.ui.theme.DmSans
import kz.kbtu.nutclassifier.ui.theme.Nut
import kz.kbtu.nutclassifier.ui.theme.NutClassifierTheme
import org.json.JSONArray
import java.io.File

class MainActivity : ComponentActivity() {
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        enableEdgeToEdge()
        setContent {
            NutClassifierTheme {
                Scaffold(modifier = Modifier.fillMaxSize(), containerColor = Nut.Ground) { inner ->
                    NutApp(Modifier.padding(inner))
                }
            }
        }
    }
}

enum class Screen { Home, Result, About }

/** Фото по Uri; ImageDecoder сам поворачивает по EXIF. Программный ARGB_8888, чтобы читать пиксели. */
fun loadBitmap(context: Context, uri: Uri): Bitmap =
    ImageDecoder.decodeBitmap(ImageDecoder.createSource(context.contentResolver, uri)) { decoder, _, _ ->
        decoder.allocator = ImageDecoder.ALLOCATOR_SOFTWARE
    }.copy(Bitmap.Config.ARGB_8888, false)

fun displayName(context: Context, uri: Uri): String? =
    context.contentResolver.query(uri, arrayOf(OpenableColumns.DISPLAY_NAME), null, null, null)?.use {
        if (it.moveToFirst()) it.getString(0) else null
    }

/** reference.json: файл -> (класс, уверенность) по PyTorch, для проверки совпадения. */
fun loadReference(context: Context): Map<String, Pair<String, Float>> {
    val arr = JSONArray(context.assets.open("reference.json").bufferedReader().readText())
    return (0 until arr.length()).associate {
        val o = arr.getJSONObject(it)
        o.getString("file") to (o.getString("pred") to o.getDouble("conf").toFloat())
    }
}

/** Порог как в макете: 0.9995 с четырьмя знаками, 0.90 с двумя. */
fun fmtThreshold(t: Float) = if (t >= 0.99f) "%.4f".format(t) else "%.2f".format(t)

private val body = TextStyle(fontFamily = DmSans, color = Nut.Cream)

@Composable
fun NutApp(modifier: Modifier = Modifier) {
    val context = LocalContext.current
    val classifier = remember { Classifier(context) }
    DisposableEffect(Unit) { onDispose { classifier.close() } }
    val reference = remember { loadReference(context) }
    val scope = rememberCoroutineScope()

    var screen by remember { mutableStateOf(Screen.Home) }
    var bitmap by remember { mutableStateOf<Bitmap?>(null) }
    var prediction by remember { mutableStateOf<Prediction?>(null) }
    var fileName by remember { mutableStateOf<String?>(null) }
    var threshold by remember { mutableFloatStateOf(classifier.threshold) }
    var busy by remember { mutableStateOf(false) }
    var cameraUri by remember { mutableStateOf<Uri?>(null) }

    fun analyze(uri: Uri) {
        busy = true
        scope.launch {
            val (b, p) = withContext(Dispatchers.Default) {     // модель - не в главном потоке
                val b = loadBitmap(context, uri)
                b to classifier.predict(b)
            }
            bitmap = b
            prediction = p
            fileName = displayName(context, uri)
            busy = false
            screen = Screen.Result
        }
    }

    val pickImage = rememberLauncherForActivityResult(ActivityResultContracts.PickVisualMedia()) { uri ->
        if (uri != null) analyze(uri)
    }
    val takePicture = rememberLauncherForActivityResult(ActivityResultContracts.TakePicture()) { ok ->
        val uri = cameraUri
        if (ok && uri != null) analyze(uri)
    }

    BackHandler(enabled = screen != Screen.Home) { screen = Screen.Home }   // системная «назад»

    when (screen) {
        Screen.Home -> HomeScreen(
            modifier, busy,
            onCamera = {
                val file = File(context.cacheDir, "photo.jpg")
                val uri = FileProvider.getUriForFile(context, "${context.packageName}.fileprovider", file)
                cameraUri = uri
                takePicture.launch(uri)
            },
            onGallery = { pickImage.launch(PickVisualMediaRequest(ActivityResultContracts.PickVisualMedia.ImageOnly)) },
            onAbout = { screen = Screen.About },
        )
        Screen.Result -> prediction?.let { p ->
            ResultScreen(modifier, bitmap, p, fileName, reference[fileName], threshold, classifier.threshold,
                onThreshold = { threshold = it }, onBack = { screen = Screen.Home })
        }
        Screen.About -> AboutScreen(modifier, classifier.runName, classifier.threshold, onBack = { screen = Screen.Home })
    }
}

@Composable
fun HomeScreen(modifier: Modifier, busy: Boolean, onCamera: () -> Unit, onGallery: () -> Unit, onAbout: () -> Unit) {
    Box(modifier.fillMaxSize()) {
        Image(painterResource(R.drawable.peanut), contentDescription = null,
            modifier = Modifier.align(Alignment.TopEnd).offset(x = 20.dp, y = 200.dp).size(90.dp, 56.dp).rotate(-24f))
        Column(Modifier.fillMaxSize().padding(horizontal = 24.dp, vertical = 16.dp),
            verticalArrangement = Arrangement.spacedBy(22.dp)) {
            Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.SpaceBetween, verticalAlignment = Alignment.CenterVertically) {
                Text("Nut ID", style = body, color = Nut.Ground, fontWeight = FontWeight.Bold, fontSize = 14.sp,
                    modifier = Modifier.background(Nut.Butter, CircleShape).padding(horizontal = 14.dp, vertical = 8.dp))
                Text("works offline", style = body, color = Nut.Muted, fontSize = 13.sp)
            }
            Text(buildAnnotatedString {
                withStyle(SpanStyle(color = Nut.Cream)) { append("Which\n") }
                withStyle(SpanStyle(color = Nut.Butter)) { append("nut?") }
            }, fontFamily = Bagel, fontSize = 84.sp, lineHeight = 80.sp)
            Text("Take a photo of nuts or dried fruit. The model runs on your phone and says when it is not sure.",
                style = body, color = Nut.Muted, fontSize = 17.sp, lineHeight = 24.sp)
            ClassChips()
            Spacer(Modifier.weight(1f))
            if (busy) LinearProgressIndicator(Modifier.fillMaxWidth(), color = Nut.Butter, trackColor = Nut.Track)
            Button(onClick = onCamera, enabled = !busy, modifier = Modifier.fillMaxWidth().height(60.dp),
                shape = RoundedCornerShape(20.dp),
                colors = ButtonDefaults.buttonColors(containerColor = Nut.Butter, contentColor = Nut.Ground)) {
                Text("Take a photo", style = body, color = Nut.Ground, fontWeight = FontWeight.Bold, fontSize = 18.sp)
            }
            OutlinedButton(onClick = onGallery, enabled = !busy, modifier = Modifier.fillMaxWidth().height(56.dp),
                shape = RoundedCornerShape(20.dp), border = BorderStroke(2.dp, Nut.Butter)) {
                Text("Choose from gallery", style = body, color = Nut.Butter, fontWeight = FontWeight.Bold, fontSize = 17.sp)
            }
            Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.SpaceBetween, verticalAlignment = Alignment.CenterVertically) {
                Text("ResNet-18 · on-device", style = body, color = Nut.Faint, fontSize = 12.sp)
                TextButton(onClick = onAbout) {
                    Text("About the model", style = body, color = Nut.Butter, fontWeight = FontWeight.Bold,
                        fontSize = 12.sp, textDecoration = TextDecoration.Underline)
                }
            }
        }
    }
}

@Composable
fun ClassChips() {
    val names = listOf("almond", "cashew", "fig", "hazelnut", "peanut", "pistachio", "raisin", "walnut")
    Column(verticalArrangement = Arrangement.spacedBy(8.dp)) {
        names.chunked(4).forEach { row ->                          // 2 ряда по 4, как в макете
            Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                row.forEach { n ->
                    Text(n, style = body, fontSize = 13.sp, maxLines = 1,
                        textAlign = androidx.compose.ui.text.style.TextAlign.Center,
                        modifier = Modifier.weight(1f).border(1.5.dp, Nut.Line, RoundedCornerShape(12.dp))
                            .padding(vertical = 8.dp))
                }
            }
        }
    }
}

@Composable
fun BackLink(label: String, onBack: () -> Unit) {
    TextButton(onClick = onBack) {
        Text("‹  $label", style = body, color = Nut.Butter, fontWeight = FontWeight.Bold, fontSize = 15.sp)
    }
}

@Composable
fun ProbBar(name: String, prob: Float, bold: Boolean, color: Color) {
    Column(verticalArrangement = Arrangement.spacedBy(6.dp)) {
        Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.SpaceBetween) {
            Text(name, style = body, fontSize = 15.sp, fontWeight = if (bold) FontWeight.Bold else FontWeight.Normal)
            Text("%.3f".format(prob), style = body, fontSize = 15.sp)
        }
        Box(Modifier.fillMaxWidth().height(10.dp).background(Nut.Track, CircleShape)) {
            Box(Modifier.fillMaxWidth(prob.coerceIn(0.02f, 1f)).fillMaxHeight().background(color, CircleShape))
        }
    }
}

@Composable
fun ResultScreen(
    modifier: Modifier, bitmap: Bitmap?, p: Prediction, fileName: String?, ref: Pair<String, Float>?,
    threshold: Float, defaultThreshold: Float, onThreshold: (Float) -> Unit, onBack: () -> Unit,
) {
    val answered = p.confidence >= threshold
    val accent = if (answered) Nut.Butter else Nut.Coral
    val (best, bestProb) = p.top3[0]
    Column(modifier.fillMaxSize().verticalScroll(rememberScrollState()).padding(horizontal = 24.dp, vertical = 8.dp),
        verticalArrangement = Arrangement.spacedBy(18.dp)) {
        Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.SpaceBetween, verticalAlignment = Alignment.CenterVertically) {
            BackLink("New photo", onBack)
            Text(fileName ?: "", style = body, color = Nut.Muted, fontSize = 13.sp, maxLines = 1, overflow = TextOverflow.Ellipsis)
        }
        bitmap?.let {
            Image(it.asImageBitmap(), contentDescription = "Your photo", contentScale = ContentScale.Crop,
                modifier = Modifier.fillMaxWidth().aspectRatio(4f / 3f).clip(RoundedCornerShape(24.dp)).background(Nut.Card))
        }
        Column(Modifier.fillMaxWidth().background(accent, RoundedCornerShape(24.dp)).padding(horizontal = 20.dp, vertical = 18.dp),
            verticalArrangement = Arrangement.spacedBy(4.dp)) {
            Text(if (answered) "ANSWER" else "ABSTAIN", style = body, color = Nut.Ground, fontSize = 13.sp,
                fontWeight = FontWeight.Bold, letterSpacing = 0.4.sp)
            Text(if (answered) best.replaceFirstChar { it.uppercase() } else "Not sure",
                fontFamily = Bagel, color = Nut.Ground, fontSize = 44.sp, lineHeight = 46.sp)
            Text(if (answered) "confidence %.3f · threshold %s".format(bestProb, fmtThreshold(threshold))
            else "best guess %s %.3f · threshold %s".format(best, bestProb, fmtThreshold(threshold)),
                style = body, color = Nut.Ground, fontSize = 14.sp)
        }
        p.top3.forEachIndexed { i, (name, prob) -> ProbBar(name, prob, bold = i == 0, color = accent) }
        ref?.let { (cls, conf) ->
            Text("PyTorch reference: $cls %.3f".format(conf), style = body, color = Nut.Faint, fontSize = 12.sp)
        }
        Column(Modifier.fillMaxWidth().border(1.5.dp, Nut.Line, RoundedCornerShape(20.dp)).padding(16.dp),
            verticalArrangement = Arrangement.spacedBy(8.dp)) {
            Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.SpaceBetween) {
                Text("Answer threshold", style = body, fontSize = 14.sp, fontWeight = FontWeight.Bold)
                Text(fmtThreshold(threshold), style = body, fontSize = 14.sp)
            }
            Slider(value = threshold, onValueChange = onThreshold, valueRange = 0f..1f,
                colors = SliderDefaults.colors(thumbColor = Nut.Butter, activeTrackColor = Nut.Butter, inactiveTrackColor = Nut.Track))
            Text("Default ${fmtThreshold(defaultThreshold)} = 95% coverage on validation. Below the threshold the app abstains.",
                style = body, color = Nut.Faint, fontSize = 12.sp, lineHeight = 17.sp)
        }
        if (!answered) {
            Column(Modifier.fillMaxWidth().border(1.5.dp, Nut.Line, RoundedCornerShape(20.dp)).padding(16.dp),
                verticalArrangement = Arrangement.spacedBy(10.dp)) {
                Text("Try another shot", style = body, fontSize = 15.sp, fontWeight = FontWeight.Bold)
                Text("Come closer: close-ups were recognised best on the test photos.", style = body, color = Nut.Muted, fontSize = 14.sp)
                Text("Avoid blue-tinted light and wooden tables: the hardest conditions.", style = body, color = Nut.Muted, fontSize = 14.sp)
            }
        }
    }
}

@Composable
fun AboutScreen(modifier: Modifier, runName: String, defaultThreshold: Float, onBack: () -> Unit) {
    Column(modifier.fillMaxSize().verticalScroll(rememberScrollState()).padding(horizontal = 24.dp, vertical = 8.dp),
        verticalArrangement = Arrangement.spacedBy(16.dp)) {
        BackLink("Back", onBack)
        Text("About the model", fontFamily = Bagel, color = Nut.Butter, fontSize = 46.sp, lineHeight = 46.sp)
        Text("ResNet-18 pretrained on ImageNet, fine-tuned on 5 public datasets with random backgrounds. " +
                "It runs on the phone with ONNX Runtime: photos never leave the device.",
            style = body, color = Nut.Muted, fontSize = 15.sp, lineHeight = 21.sp)
        Row(horizontalArrangement = Arrangement.spacedBy(10.dp)) {
            StatCard(Modifier.weight(1f), "0.999", "macro-F1 on validation (web images)", Nut.Butter)
            StatCard(Modifier.weight(1f), "0.39", "macro-F1 on 401 of my phone photos", Nut.Coral)
        }
        Column(Modifier.fillMaxWidth().border(1.5.dp, Nut.Line, RoundedCornerShape(20.dp)).padding(horizontal = 16.dp, vertical = 14.dp),
            verticalArrangement = Arrangement.spacedBy(10.dp)) {
            StatRow("Without random backgrounds", "0.18")
            StatRow("With random backgrounds", "0.39 ± 0.01")
            StatRow("Training images", "23,444")
            StatRow("Default threshold", fmtThreshold(defaultThreshold))
            StatRow("Model", runName)
        }
        Text("Phone macro-F1 is the mean over 3 seeds. The threshold answers 95% of validation images; " +
                "on phone photos the model is far less certain, so it abstains often.",
            style = body, color = Nut.Faint, fontSize = 13.sp, lineHeight = 19.sp)
    }
}

@Composable
fun StatCard(modifier: Modifier, value: String, label: String, bg: Color) {
    Column(modifier.background(bg, RoundedCornerShape(20.dp)).padding(14.dp), verticalArrangement = Arrangement.spacedBy(2.dp)) {
        Text(value, fontFamily = Bagel, color = Nut.Ground, fontSize = 32.sp)
        Text(label, style = body, color = Nut.Ground, fontSize = 13.sp, lineHeight = 17.sp)
    }
}

@Composable
fun StatRow(label: String, value: String) {
    Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.SpaceBetween) {
        Text(label, style = body, color = Nut.Muted, fontSize = 14.sp)
        Text(value, style = body, fontSize = 14.sp, fontWeight = FontWeight.Bold)
    }
}
