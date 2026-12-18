"""PART 1 — AI & Backend  (owner: Member 1)
CONTRACT (names/args/returns are frozen):
  ask_assistant(question: str) -> str            simple URDU SCRIPT answer, always
  get_feed_advice(animal: str, milk_yield: float, feeds: dict) -> str   URDU SCRIPT; `feeds` = logic.calc_feed_plan(...)
  transcribe_audio(audio_bytes: bytes) -> str    Urdu text of the farmer's voice
  text_to_speech(text: str) -> bytes             MP3 bytes of Urdu speech (b"" if unavailable)
RULES: (1) NEVER raise — on any error/timeout return the built-in backup answer (PRD: demo must not crash).
       (2) Answer in simple Urdu script even if the question is Roman Urdu/English.
       (3) Do the maths in logic.py, not here — the AI only EXPLAINS numbers it is given.
       (4) Keys come from environment variables (see .env.example). Never commit keys.
Implementations below are a first untested draft (no network in the skeleton build) — verify & improve."""
import io
import os
import re

try:
    from dotenv import load_dotenv
    load_dotenv()
except Exception:
    pass

try:
    from groq import Groq
except Exception:
    Groq = None

try:
    from gtts import gTTS
except Exception:
    gTTS = None

# Model names kept in one place
MODEL_NAME = "openai/gpt-oss-120b"
TRANSCRIPTION_MODEL = "whisper-large-v3"

# Backward-compatible aliases (in case other files import the old names)
LLM_MODEL = MODEL_NAME
STT_MODEL = TRANSCRIPTION_MODEL

# Initialize Groq client only once (never allow import-time failure)
try:
    _api_key = os.getenv("GROQ_API_KEY")
    client = Groq(api_key=_api_key) if (_api_key and Groq) else None
except Exception as _init_error:
    print("GROQ INIT ERROR:", type(_init_error).__name__)
    client = None

ERROR_NO_KEY = "معذرت، سسٹم میں API کی کنفیگریشن موجود نہیں ہے۔ براہ کرم ایڈمن سے رابطہ کریں۔"
ERROR_GENERIC = "معذرت، اس وقت جواب حاصل نہیں ہو سکا۔ براہ کرم تھوڑی دیر بعد دوبارہ کوشش کریں۔"
ERROR_NOT_URDU = "معذرت، اس وقت اردو میں جواب تیار نہیں ہو سکا۔ براہ کرم اپنا سوال دوبارہ لکھیں یا بولیں۔"
ERROR_EMPTY_QUESTION = "براہ کرم اپنا سوال لکھیں یا بولیں۔"

# Backward-compatible backup answer (old skeleton name)
BACKUP_ANSWER_UR = (
    "1) جانور کو ٹھنڈا اور صاف پانی دیں اور سایہ فراہم کریں۔\n"
    "2) تھن اور دودھ کا معائنہ کریں، سوجن یا گانٹھ ہو تو دھیان دیں۔\n"
    "3) بخار یا مسئلہ جاری رہے تو فوراً ویٹرنری ڈاکٹر کو دکھائیں۔"
)

ASSISTANT_SYSTEM_PROMPT = """آپ پاکستان کے چھوٹے ڈیری فارمرز کے لیے ایک مددگار AI اسسٹنٹ ہیں۔
قواعد:
1. صارف انگریزی، رومن اردو یا اردو میں سوال کر سکتا ہے، لیکن آپ کا جواب ہمیشہ آسان اردو رسم الخط میں ہونا چاہیے۔
2. آپ کا دائرہ کار گائے، بھینس، دودھ کی پیداوار، خوراک، جانوروں کی دیکھ بھال اور ڈیری فارمنگ ہے۔
3. عملی اور آسانی سے سمجھ آنے والے جوابات دیں۔
4. اگر ضروری معلومات کم ہوں تو مختصر سوالات پوچھیں۔
5. سائنسی حقائق، دودھ کی قیمتیں یا اعداد و شمار خود سے گھڑ کر نہ بتائیں۔
6. بیماری کی تشخیص نہ کریں اور دوا تجویز نہ کریں۔
7. کسی بھی سنگین صحت کے مسئلے میں ماہر ویٹرنری ڈاکٹر سے رابطہ کرنے کا مشورہ دیں۔
8. اگر سوال ڈیری فارمنگ سے متعلق نہ ہو تو نرمی سے بتائیں کہ آپ صرف ڈیری فارمنگ میں مدد کر سکتے ہیں۔"""

SYSTEM_PROMPT_UR = ASSISTANT_SYSTEM_PROMPT  # backward-compatible alias

FEED_SYSTEM_PROMPT = """آپ پاکستان کے چھوٹے ڈیری فارمرز کے لیے خوراک کے مشیر AI اسسٹنٹ ہیں۔
قواعد:
1. جواب ہمیشہ آسان اردو رسم الخط میں دیں۔
2. فراہم کردہ جانور، دودھ کی پیداوار اور موجودہ خوراک کا جائزہ لیں۔
3. ممکنہ غذائی کمی یا کمزوریوں کی وضاحت کریں۔
4. خوراک کے انتظام کے لیے عملی بہتری کی تجاویز دیں۔
5. جو معلومات موجود نہیں ہیں (مثلاً جانور کا وزن، دودھ کا مرحلہ، خوراک کی مقدار) وہ فارمر سے پوچھیں۔
6. خوراک کا قطعی تناسب، قیمتیں یا دودھ میں یقینی اضافے کے دعوے خود سے نہ گھڑیں۔
7. آخر میں واضح کریں کہ حتمی راشن پلان کے لیے مستند اینیمل نیوٹریشنسٹ سے مشورہ ضروری ہے۔
8. بیماری کی تشخیص یا دوا تجویز نہ کریں۔"""

# Extra instruction used only for the single conversion request
URDU_CONVERSION_PROMPT = """آپ ایک ماہر اردو مترجم ہیں۔ آپ کو جو متن دیا جائے وہ انگریزی یا رومن اردو میں ہو سکتا ہے۔ اسے آسان، سادہ اور قدرتی اردو رسم الخط (اردو حروف) میں دوبارہ لکھیں تاکہ ایک عام دیہاتی فارمر بھی اسے آسانی سے سمجھ سکے۔
قواعد:
1. اصل مفہوم اور تمام اہم معلومات، ہدایات اور احتیاطیں پوری طرح برقرار رکھیں۔ کوئی بات حذف نہ کریں۔
2. جملے اور بنیادی الفاظ اردو رسم الخط میں لکھیں۔ رومن اردو یا پورا انگریزی جملہ بالکل نہ لکھیں۔
3. ضروری انگریزی تکنیکی اصطلاحات، مخففات اور اکائیاں جیسے kg، protein، fat، litre، feed، API، pH اور temperature جہاں ضروری ہوں انگریزی میں ہی رہنے دیں، یا عام فہم اردو لفظ استعمال کریں۔ ان کا غلط یا اندازے سے ترجمہ نہ کریں۔
4. تمام اعداد، فیصد، مقداریں اور پیمائشیں (مثلاً 5 kg، 20%، 10 لیٹر) بالکل ویسی ہی رکھیں۔
5. اپنی طرف سے کوئی نئی معلومات، حساب کتاب، قیمتیں، تجاویز یا مشورے شامل نہ کریں۔
6. صرف تبدیل شدہ اردو جواب لکھیں۔ کوئی تمہید، وضاحت یا نوٹ شامل نہ کریں۔"""

# Validation settings (lightweight, no external dependencies)
# Urdu letters must make up at least this share of Urdu + non-whitelisted Latin letters
_URDU_RATIO_THRESHOLD = 0.7
# Urdu letters must also make up at least this share of ALL letters (including
# whitelisted English terms), so a reply cannot pass by being almost all English terms
_URDU_MIN_OVERALL_SHARE = 0.4

_ARABIC_SCRIPT_RE = re.compile(
    r"[\u0600-\u06FF\u0750-\u077F\u08A0-\u08FF\uFB50-\uFDFF\uFE70-\uFEFF]"
)
_LATIN_WORD_RE = re.compile(r"[A-Za-z]+")

# Common English technical terms, abbreviations and units allowed inside Urdu replies
_ALLOWED_ENGLISH_TERMS = frozenset({
    # units and measurements
    "kg", "g", "gm", "gram", "mg", "ml", "l", "lit", "ltr", "litre", "liter",
    "cm", "mm", "m", "c", "f", "celsius", "fahrenheit", "percent", "pct",
    "mcal", "mj", "iu", "ppm",
    # dairy / nutrition terms
    "protein", "fat", "feed", "fiber", "fibre", "energy", "mineral", "vitamin",
    "calcium", "phosphorus", "salt", "urea", "silage", "hay", "tmr", "ration",
    "dry", "matter", "dm", "snf", "tds", "nutrition", "nutritionist",
    "concentrate", "supplement", "carbohydrate", "starch", "lactation",
    "total", "mixed", "wanda", "vanda",
    # general technical terms
    "api", "ai", "ph", "temperature", "humidity", "app", "pdf", "sms",
    "ok", "vs", "e", "mix",
})


def _is_allowed_term(word):
    """Return True if a Latin word is a whitelisted technical term or unit."""
    w = word.lower()
    if w in _ALLOWED_ENGLISH_TERMS:
        return True
    # Simple plural handling (e.g. litres, proteins, vitamins)
    return len(w) > 2 and w.endswith("s") and w[:-1] in _ALLOWED_ENGLISH_TERMS


def _is_urdu_script(text):
    """Lightweight check: is the text predominantly Urdu (Arabic-script) letters?

    Numbers, punctuation, percentages and whitelisted English technical terms
    or units are tolerated. Predominantly English or Roman Urdu text is rejected.
    """
    try:
        if not text or not isinstance(text, str):
            return False

        urdu_count = len(_ARABIC_SCRIPT_RE.findall(text))
        if urdu_count == 0:
            return False

        allowed_latin = 0
        other_latin = 0
        for word in _LATIN_WORD_RE.findall(text):
            if _is_allowed_term(word):
                allowed_latin += len(word)
            else:
                other_latin += len(word)

        total_all = urdu_count + allowed_latin + other_latin
        if (urdu_count / total_all) < _URDU_MIN_OVERALL_SHARE:
            return False

        return (urdu_count / (urdu_count + other_latin)) >= _URDU_RATIO_THRESHOLD
    except Exception:
        return False


def _chat_raw(system_prompt, user_message, temperature=0.3):
    """Send one chat request to Groq. Returns reply text, or None on any failure."""
    if client is None:
        return None
    try:
        response = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_message},
            ],
            temperature=temperature,
            max_tokens=2048,
            timeout=15,
        )
        answer = response.choices[0].message.content
        if not answer or not isinstance(answer, str):
            return None
        answer = answer.strip()
        return answer if answer else None
    except Exception as e:
        # Log only the exception type/message; never log keys or request headers
        print("GROQ CHAT ERROR:", type(e).__name__, repr(e)[:300])
        return None


def _chat(system_prompt, user_message, temperature=0.3):
    """Send a chat request to Groq and return a validated Urdu-script reply.

    Never raises. Makes at most ONE additional conversion request if the first
    reply is not in Urdu script (no retry loops).
    """
    try:
        if client is None:
            return ERROR_NO_KEY

        answer = _chat_raw(system_prompt, user_message, temperature)
        if answer is None:
            return ERROR_GENERIC

        if _is_urdu_script(answer):
            return answer

        # Reply not in Urdu script: one single conversion attempt
        converted = _chat_raw(
            URDU_CONVERSION_PROMPT,
            answer,
            temperature=0.0,
        )
        if converted is not None and _is_urdu_script(converted):
            return converted

        return ERROR_NOT_URDU
    except Exception as e:
        print("CHAT PIPELINE ERROR:", type(e).__name__, repr(e)[:300])
        return ERROR_GENERIC


def ask_assistant(question):
    """Answer a general dairy farming question in simple Urdu."""
    try:
        if question is None:
            return ERROR_EMPTY_QUESTION
        question_text = str(question).strip()
        if not question_text:
            return ERROR_EMPTY_QUESTION
        return _chat(ASSISTANT_SYSTEM_PROMPT, question_text)
    except Exception as e:
        print("ASK ASSISTANT ERROR:", type(e).__name__, repr(e)[:300])
        return ERROR_GENERIC


def _format_feeds(feeds):
    """Format the logic.calc_feed_plan() dict into readable Urdu lines for the AI."""
    try:
        lines = [
            f"{v['name_ur']}: صبح {v['morning_kg']} کلو، شام {v['evening_kg']} کلو"
            for v in feeds["items"].values()
        ]
        return "\n".join(lines) + f"\nکل خرچ: {feeds['total_cost_rs']} روپے"
    except Exception:
        return feeds


def get_feed_advice(animal, milk_yield, feeds):
    """Give feeding guidance in Urdu based on animal, milk yield and current feeds."""
    try:
        user_message = (
            f"جانور: {animal}\n"
            f"روزانہ دودھ کی پیداوار (لیٹر): {milk_yield}\n"
            f"موجودہ خوراک کی تفصیل: {_format_feeds(feeds)}\n\n"
            "براہ کرم اس معلومات کی بنیاد پر خوراک کے بارے میں رہنمائی دیں۔"
        )
        return _chat(FEED_SYSTEM_PROMPT, user_message)
    except Exception as e:
        print("FEED ADVICE ERROR:", type(e).__name__, repr(e)[:300])
        return ERROR_GENERIC


# Extensions accepted by the Groq speech-to-text endpoint
_SUPPORTED_AUDIO_EXTENSIONS = frozenset(
    {"wav", "ogg", "flac", "webm", "m4a", "mp3", "mp4", "mpeg", "mpga"}
)

# Extra filename extensions mapped to a supported one
_EXTENSION_ALIASES = {
    "oga": "ogg",
    "opus": "ogg",
    "weba": "webm",
    "wave": "wav",
    "mp4a": "m4a",
}

# MIME types (as reported by Streamlit / browsers) mapped to extensions
_MIME_TO_EXTENSION = {
    "audio/wav": "wav",
    "audio/x-wav": "wav",
    "audio/wave": "wav",
    "audio/vnd.wave": "wav",
    "audio/ogg": "ogg",
    "audio/opus": "ogg",
    "audio/flac": "flac",
    "audio/x-flac": "flac",
    "audio/webm": "webm",
    "video/webm": "webm",
    "audio/mp4": "m4a",
    "audio/x-m4a": "m4a",
    "audio/m4a": "m4a",
    "audio/aac": "m4a",
    "video/mp4": "mp4",
    "audio/mpeg": "mp3",
    "audio/mp3": "mp3",
    "audio/mpga": "mp3",
}


def _extension_from_hint(source):
    """Best-effort extension from a file-like object's name or MIME type, else None."""
    try:
        if source is None:
            return None

        name = getattr(source, "name", None)
        if isinstance(name, str) and "." in name:
            ext = name.rsplit(".", 1)[-1].strip().lower()
            ext = _EXTENSION_ALIASES.get(ext, ext)
            if ext in _SUPPORTED_AUDIO_EXTENSIONS:
                return ext

        mime = getattr(source, "type", None)
        if isinstance(mime, str):
            mime = mime.split(";")[0].strip().lower()
            ext = _MIME_TO_EXTENSION.get(mime)
            if ext:
                return ext
    except Exception:
        pass
    return None


def _detect_audio_extension(audio_bytes, source=None):
    """Detect audio container type from magic bytes, then file name / MIME hints.

    Returns a supported extension string, or None if the format cannot be identified.
    Never assumes WAV for unknown data.
    """
    try:
        header = bytes(audio_bytes[:16])

        if header[:4] == b"RIFF" and header[8:12] == b"WAVE":
            return "wav"
        if header[:4] == b"OggS":
            return "ogg"
        if header[:4] == b"fLaC":
            return "flac"
        if header[:4] == b"\x1a\x45\xdf\xa3":
            return "webm"
        if header[4:8] == b"ftyp":
            brand = header[8:12]
            if brand in (b"M4A ", b"M4B ", b"M4P ", b"mp4a"):
                return "m4a"
            return "mp4"
        if header[:3] == b"ID3":
            return "mp3"
        # MPEG audio frame sync: 11 sync bits, valid version, non-zero layer
        # (layer bits 00 would indicate AAC/ADTS, not MP3)
        if (
            len(header) >= 2
            and header[0] == 0xFF
            and (header[1] & 0xE0) == 0xE0
            and ((header[1] >> 3) & 0x03) != 0x01
            and (header[1] & 0x06) != 0x00
        ):
            return "mp3"
    except Exception:
        pass

    # Magic bytes were inconclusive: use file name / MIME type if available
    return _extension_from_hint(source)


def transcribe_audio(audio_bytes):
    """Convert recorded farmer audio (bytes) into text using Groq speech-to-text."""
    try:
        if client is None:
            return ""
        if audio_bytes is None:
            return ""

        # Keep the original object so its name / MIME type can help detect the format
        source = audio_bytes

        # Support Streamlit UploadedFile / file-like objects as well as raw bytes
        if hasattr(audio_bytes, "getvalue"):
            audio_bytes = audio_bytes.getvalue()
        elif hasattr(audio_bytes, "read"):
            audio_bytes = audio_bytes.read()
        audio_bytes = bytes(audio_bytes)

        if not audio_bytes:
            return ""

        extension = _detect_audio_extension(audio_bytes, source)
        if not extension:
            print("TRANSCRIBE ERROR: unsupported or unidentified audio format")
            return ""

        transcription = client.audio.transcriptions.create(
            file=(f"audio.{extension}", audio_bytes),  # in-memory, no file saved
            model=TRANSCRIPTION_MODEL,
            language="ur",
            response_format="text",
            temperature=0.0,
            timeout=15,
        )
        if isinstance(transcription, str):
            return transcription.strip()
        return (getattr(transcription, "text", "") or "").strip()
    except Exception as e:
        print("TRANSCRIBE ERROR:", type(e).__name__, repr(e)[:300])
        return ""


def text_to_speech(text):
    """Convert Urdu text into MP3 audio bytes using gTTS (in-memory)."""
    try:
        if text is None:
            return b""
        text_value = str(text).strip()
        if not text_value:
            return b""
        if gTTS is None:
            return b""
        audio_buffer = io.BytesIO()
        tts = gTTS(text=text_value, lang="ur")
        tts.write_to_fp(audio_buffer)
        audio_buffer.seek(0)
        return audio_buffer.read()
    except Exception as e:
        print("TTS ERROR:", type(e).__name__, repr(e)[:300])
        return b""
