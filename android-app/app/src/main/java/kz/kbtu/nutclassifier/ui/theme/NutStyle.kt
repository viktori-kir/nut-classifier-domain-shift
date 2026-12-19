package kz.kbtu.nutclassifier.ui.theme

import androidx.compose.ui.graphics.Color
import androidx.compose.ui.text.font.Font
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import kz.kbtu.nutclassifier.R

/** Цвета из макета (Design canvas "Nut classifier app design"). */
object Nut {
    val Ground = Color(0xFF3A2314)   // фон: тёмный шоколад
    val Card = Color(0xFF4D3020)     // место под фото
    val Track = Color(0xFF5A3A26)    // фон полосок вероятностей
    val Line = Color(0xFF8C6440)     // обводка карточек и чипов
    val Butter = Color(0xFFF7C77E)   // главный акцент: «ответ»
    val Coral = Color(0xFFFFB59C)    // «не уверена»
    val Cream = Color(0xFFFFF4E2)    // основной текст
    val Muted = Color(0xFFE8D2B4)    // второстепенный текст
    val Faint = Color(0xFFD9BFA0)    // мелкие подписи
}

/** Шрифты лежат в res/font (скачаны с Google Fonts): приложение работает без интернета. */
val Bagel = FontFamily(Font(R.font.bagel_fat_one))
val DmSans = FontFamily(
    Font(R.font.dm_sans_regular, FontWeight.Normal),
    Font(R.font.dm_sans_bold, FontWeight.Bold),
)
