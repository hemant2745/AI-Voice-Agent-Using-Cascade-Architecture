"""Sarvam AI Text-to-Speech (Bulbul v4 Flash) async service."""

from __future__ import annotations

import asyncio
import base64
import binascii
import io
import logging
import re
import time
import unicodedata
import wave
from collections import OrderedDict
from collections.abc import AsyncIterator, Callable, Sequence
from dataclasses import dataclass, replace
from typing import Any

import httpx
import numpy as np
from sarvamai import AsyncSarvamAI
from sarvamai.core.api_error import ApiError
from sarvamai.errors import (
    BadRequestError,
    ForbiddenError,
    GatewayTimeoutError,
    RequestTimeoutError,
    TooManyRequestsError,
    UnauthorizedError,
)

from config.settings import Settings
from services.provider_errors import (
    TTSAudioError,
    TTSAuthenticationError,
    TTSConfigurationError,
    TTSError,
    TTSNetworkError,
    TTSRateLimitError,
    TTSTimeoutError,
)

logger = logging.getLogger("college_vidya_agent.sarvam_tts")

MAX_TTS_CHARS_PER_REQUEST = 2400


class SarvamTTSError(TTSError):
    """Base error for Sarvam Text-to-Speech operations."""


class SarvamTTSAuthenticationError(SarvamTTSError, TTSAuthenticationError):
    """Raised when Sarvam API key is missing or rejected."""


class SarvamTTSConfigurationError(SarvamTTSError, TTSConfigurationError):
    """Raised when Sarvam rejects TTS parameters (speaker, codec, language, etc.)."""


class SarvamTTSRateLimitError(SarvamTTSError, TTSRateLimitError):
    """Raised when Sarvam TTS rate limit or quota is exceeded."""


class SarvamTTSTimeoutError(SarvamTTSError, TTSTimeoutError):
    """Raised when a Sarvam TTS request times out."""


class SarvamTTSNetworkError(SarvamTTSError, TTSNetworkError):
    """Raised on network/transport errors while contacting Sarvam TTS."""


class SarvamTTSAudioError(SarvamTTSError, TTSAudioError):
    """Raised when Sarvam returns empty, malformed, or undecodable audio."""


@dataclass(frozen=True)
class TTSResult:
    """Decoded playback-ready TTS audio buffer and metadata."""

    samples: np.ndarray
    sample_rate: int
    channels: int
    language_code: str
    duration_seconds: float
    request_id: str | None = None
    chars_synthesized: int = 0
    cache_hit: bool = False


_INDIC_SCRIPT_BLOCKS: tuple[tuple[str, int, int], ...] = (
    ("bn-IN", 0x0980, 0x09FF),
    ("pa-IN", 0x0A00, 0x0A7F),
    ("gu-IN", 0x0A80, 0x0AFF),
    ("od-IN", 0x0B00, 0x0B7F),
    ("ta-IN", 0x0B80, 0x0BFF),
    ("te-IN", 0x0C00, 0x0C7F),
    ("kn-IN", 0x0C80, 0x0CFF),
    ("ml-IN", 0x0D00, 0x0D7F),
)
_NON_HINDI_INDIC_LANGUAGES: frozenset[str] = frozenset(
    lang for lang, _start, _end in _INDIC_SCRIPT_BLOCKS
)
_SPECIAL_INDIC_TO_DEVANAGARI_MAP: dict[int, str] = {
    0x09CE: "त्",  # Bengali Khanda Ta
    0x09F0: "र",   # Bengali/Assamese Ra with middle diagonal
    0x09F1: "व",   # Bengali/Assamese Ra with lower diagonal
    0x0A70: "ं",   # Gurmukhi Tippi
    0x0A71: "",    # Gurmukhi Addak
    0x0A72: "इ",   # Gurmukhi Iri
    0x0A73: "उ",   # Gurmukhi Ura
    0x0AD0: "ॐ",   # Gujarati Om
    0x0AF1: "₹",   # Gujarati Rupee sign
}

# Unambiguous romanized Hindi words that do not collide with ordinary English words.
_UNAMBIGUOUS_ROMANIZED_HINDI_MAP: dict[str, str] = {
    "aaj": "आज",
    "aakhiri": "आख़िरी",
    "aaoge": "आओगे",
    "aaogi": "आओगी",
    "aap": "आप",
    "aapka": "आपका",
    "aapke": "आपके",
    "aapki": "आपकी",
    "aapko": "आपको",
    "aapne": "आपने",
    "aapse": "आपसे",
    "aasan": "आसान",
    "aasaan": "आसान",
    "aaya": "आया",
    "aaye": "आये",
    "aayega": "आएगा",
    "aayegi": "आएगी",
    "aayenge": "आएंगे",
    "aayi": "आयी",
    "aage": "आगे",
    "abhi": "अभी",
    "accha": "अच्छा",
    "acche": "अच्छे",
    "acchi": "अच्छी",
    "acha": "अच्छा",
    "achchha": "अच्छा",
    "achchhi": "अच्छी",
    "achha": "अच्छा",
    "achhe": "अच्छे",
    "achchi": "अच्छी",
    "agar": "अगर",
    "aise": "ऐसे",
    "aisi": "ऐसी",
    "alawa": "अलावा",
    "apna": "अपना",
    "apne": "अपने",
    "apni": "अपनी",
    "apno": "अपनों",
    "apnon": "अपनों",
    "aur": "और",
    "baad": "बाद",
    "baare": "बारे",
    "baat": "बात",
    "baatein": "बातें",
    "badhe": "बढ़े",
    "badhega": "बढ़ेगा",
    "badhegi": "बढ़ेगी",
    "badhiya": "बढ़िया",
    "badiya": "बढ़िया",
    "badlaav": "बदलाव",
    "badlav": "बदलाव",
    "bahut": "बहुत",
    "banta": "बनता",
    "bante": "बनते",
    "banti": "बनती",
    "bata": "बता",
    "bataiye": "बताइए",
    "batana": "बताना",
    "batao": "बताओ",
    "bataya": "बताया",
    "bataye": "बताएँ",
    "batayega": "बताएगा",
    "batayegi": "बताएगी",
    "batayein": "बताएँ",
    "batayenge": "बताएंगे",
    "beech": "बीच",
    "behtar": "बेहतर",
    "behtareen": "बेहतरीन",
    "bharosa": "भरोसा",
    "bhavishya": "भविष्य",
    "bhej": "भेज",
    "bheja": "भेजा",
    "bheje": "भेजे",
    "bhejenge": "भेजेंगे",
    "bheji": "भेजी",
    "bhi": "भी",
    "bilkul": "बिल्कुल",
    "bina": "बिना",
    "bol": "बोल",
    "boliye": "बोलिए",
    "bolo": "बोलो",
    "chahenge": "चाहेंगे",
    "chahie": "चाहिए",
    "chahiye": "चाहिए",
    "chahta": "चाहता",
    "chahte": "चाहते",
    "chahti": "चाहती",
    "chaliye": "चलिए",
    "chalta": "चलता",
    "chalte": "चलते",
    "chalti": "चलती",
    "chhota": "छोटा",
    "chhote": "छोटे",
    "chinta": "चिंता",
    "chota": "छोटा",
    "chote": "छोटे",
    "dekhiye": "देखिए",
    "dekho": "देखो",
    "dena": "देना",
    "denge": "देंगे",
    "dhanyavaad": "धन्यवाद",
    "dhanyawad": "धन्यवाद",
    "dhyan": "ध्यान",
    "dhyaan": "ध्यान",
    "disha": "दिशा",
    "dijiye": "दीजिए",
    "diya": "दिया",
    "diye": "दिए",
    "doonga": "दूँगा",
    "doongi": "दूँगी",
    "doosra": "दूसरा",
    "dunga": "दूँगा",
    "dungi": "दूँगी",
    "dusra": "दूसरा",
    "dwara": "द्वारा",
    "ekdam": "एकदम",
    "ekdum": "एकदम",
    "faayda": "फ़ायदा",
    "faayde": "फ़ायदे",
    "fayda": "फ़ायदा",
    "fayde": "फ़ायदे",
    "galat": "ग़लत",
    "gaya": "गया",
    "gaye": "गये",
    "gayi": "गयी",
    "haan": "हाँ",
    "haanji": "हाँ जी",
    "hai": "है",
    "hain": "हैं",
    "hamesha": "हमेशा",
    "hamara": "हमारा",
    "hamare": "हमारे",
    "hamari": "हमारी",
    "han": "हाँ",
    "hanji": "हाँ जी",
    "hisab": "हिसाब",
    "hisaab": "हिसाब",
    "hoga": "होगा",
    "hogi": "होगी",
    "honge": "होंगे",
    "hoon": "हूँ",
    "hoonga": "हूँगा",
    "hota": "होता",
    "hote": "होते",
    "hoti": "होती",
    "hua": "हुआ",
    "hue": "हुए",
    "hui": "हुई",
    "hum": "हम",
    "humara": "हमारा",
    "humare": "हमारे",
    "humari": "हमारी",
    "hume": "हमें",
    "humein": "हमें",
    "humko": "हमको",
    "humse": "हमसे",
    "hun": "हूँ",
    "hunga": "हूँगा",
    "hungi": "हूँगी",
    "ilaawa": "इलावा",
    "inse": "इनसे",
    "isiliye": "इसीलिए",
    "iska": "इसका",
    "iske": "इसके",
    "iski": "इसकी",
    "isko": "इसको",
    "isliye": "इसलिए",
    "isme": "इसमें",
    "ismein": "इसमें",
    "isse": "इससे",
    "itna": "इतना",
    "itne": "इतने",
    "itni": "इतनी",
    "jaankari": "जानकारी",
    "jaayega": "जाएगा",
    "jab": "जब",
    "jahaan": "जहाँ",
    "jahan": "जहाँ",
    "jaisa": "जैसा",
    "jaise": "जैसे",
    "jaisi": "जैसी",
    "jaldi": "जल्दी",
    "jankari": "जानकारी",
    "jaoge": "जाओगे",
    "jaogi": "जाओगी",
    "jawaab": "जवाब",
    "jawab": "जवाब",
    "jayega": "जाएगा",
    "jayegi": "जाएगी",
    "jayenge": "जाएंगे",
    "ji": "जी",
    "jinhone": "जिन्होंने",
    "jinka": "जिनका",
    "jinke": "जिनके",
    "jinki": "जिनकी",
    "jinko": "जिनको",
    "jinse": "जिनसे",
    "jiska": "जिसका",
    "jiske": "जिसके",
    "jiski": "जिसकी",
    "jisme": "जिसमें",
    "jisse": "जिससे",
    "jyada": "ज़्यादा",
    "jyadatar": "ज़्यादातर",
    "kaafi": "काफ़ी",
    "kab": "कब",
    "kabhi": "कभी",
    "kafi": "काफ़ी",
    "kahaan": "कहाँ",
    "kahan": "कहाँ",
    "kaisa": "कैसा",
    "kaise": "कैसे",
    "kaisi": "कैसी",
    "kal": "कल",
    "kam": "कम",
    "karega": "करेगा",
    "karegi": "करेगी",
    "karen": "करें",
    "karein": "करें",
    "karenge": "करेंगे",
    "karke": "करके",
    "karna": "करना",
    "karne": "करने",
    "karni": "करनी",
    "karo": "करो",
    "karoge": "करोगे",
    "karogi": "करोगी",
    "karta": "करता",
    "karte": "करते",
    "karti": "करती",
    "karunga": "करूँगा",
    "karungi": "करूँगी",
    "karva": "करवा",
    "karwa": "करवा",
    "kaun": "कौन",
    "kijiye": "कीजिए",
    "kisi": "किसी",
    "kiska": "किसका",
    "kiske": "किसके",
    "kiski": "किसकी",
    "kisne": "किसने",
    "kitna": "कितना",
    "kitne": "कितने",
    "kitni": "कितनी",
    "koi": "कोई",
    "kripya": "कृपया",
    "krpya": "कृपया",
    "kshama": "क्षमा",
    "kuch": "कुछ",
    "kuchh": "कुछ",
    "kya": "क्या",
    "kyon": "क्यों",
    "kyonki": "क्योंकि",
    "kyun": "क्यों",
    "kyunki": "क्योंकि",
    "lagta": "लगता",
    "lagte": "लगते",
    "lagti": "लगती",
    "lekin": "लेकिन",
    "lena": "लेना",
    "lenge": "लेंगे",
    "lijiye": "लीजिए",
    "liya": "लिया",
    "liye": "लिए",
    "logon": "लोगों",
    "loonga": "लूँगा",
    "loongi": "लूँगी",
    "lunga": "लूँगा",
    "lungi": "लूँगी",
    "maaf": "माफ़",
    "madad": "मदद",
    "magar": "मगर",
    "mahina": "महीना",
    "mahine": "महीने",
    "mauka": "मौक़ा",
    "mein": "में",
    "mera": "मेरा",
    "mere": "मेरे",
    "meri": "मेरी",
    "mila": "मिला",
    "milega": "मिलेगा",
    "milegi": "मिलेगी",
    "milenge": "मिलेंगे",
    "mili": "मिली",
    "milta": "मिलता",
    "milte": "मिलते",
    "milti": "मिलती",
    "mujhe": "मुझे",
    "mujhko": "मुझको",
    "mujhse": "मुझसे",
    "mushkil": "मुश्किल",
    "naam": "नाम",
    "naheen": "नहीं",
    "nahi": "नहीं",
    "nahin": "नहीं",
    "namaskar": "नमस्कार",
    "namaste": "नमस्ते",
    "naukri": "नौकरी",
    "paas": "पास",
    "padhai": "पढ़ाई",
    "pahle": "पहले",
    "paoge": "पाओगे",
    "paogi": "पाओगी",
    "pareshan": "परेशान",
    "pareshani": "परेशानी",
    "parso": "परसों",
    "pata": "पता",
    "payega": "पाएगा",
    "payegi": "पाएगी",
    "payenge": "पाएंगे",
    "peeche": "पीछे",
    "pehla": "पहला",
    "pehle": "पहले",
    "phir": "फिर",
    "phirse": "फिर से",
    "phla": "पहला",
    "pooch": "पूछ",
    "poochh": "पूछ",
    "poochha": "पूछा",
    "poochhiye": "पूछिए",
    "poochhna": "पूछना",
    "poochiye": "पूछिए",
    "poochna": "पूछना",
    "poocho": "पूछो",
    "poora": "पूरा",
    "poore": "पूरे",
    "poori": "पूरी",
    "puch": "पूछ",
    "puchhiye": "पूछिए",
    "puchhungi": "पूछूँगी",
    "puchiye": "पूछिए",
    "puchungi": "पूछूँगी",
    "pura": "पूरा",
    "puri": "पूरी",
    "raasta": "रास्ता",
    "raha": "रहा",
    "rahe": "रहे",
    "rahega": "रहेगा",
    "rahegi": "रहेगी",
    "rahenge": "रहेंगे",
    "rahi": "रही",
    "raho": "रहो",
    "rahoge": "रहोगे",
    "rahogi": "रहोगी",
    "rahunga": "रहूँगा",
    "rahungi": "रहूँगी",
    "rakha": "रखा",
    "rakhna": "रखना",
    "saal": "साल",
    "saamne": "सामने",
    "saath": "साथ",
    "sab": "सब",
    "sabhi": "सभी",
    "sabka": "सबका",
    "sabke": "सबके",
    "sabki": "सबकी",
    "sabko": "सबको",
    "sabse": "सबसे",
    "safalta": "सफलता",
    "sahi": "सही",
    "sakega": "सकेगा",
    "sakegi": "सकेगी",
    "sakenge": "सकेंगे",
    "sakoge": "सकोगे",
    "sakogi": "सकोगी",
    "sakta": "सकता",
    "sakte": "सकते",
    "sakti": "सकती",
    "salah": "सलाह",
    "samajh": "समझ",
    "samay": "समय",
    "samjha": "समझा",
    "samjhao": "समझाओ",
    "samjhaye": "समझाएँ",
    "samjhayenge": "समझाएंगे",
    "samjhe": "समझे",
    "samjhi": "समझी",
    "samjhiye": "समझिए",
    "samjho": "समझो",
    "samne": "सामने",
    "sath": "साथ",
    "sawaal": "सवाल",
    "sawal": "सवाल",
    "shaandaar": "शानदार",
    "shandar": "शानदार",
    "shayad": "शायद",
    "shubh": "शुभ",
    "shukriya": "शुक्रिया",
    "shuru": "शुरू",
    "shuruat": "शुरुआत",
    "sirf": "सिर्फ",
    "soch": "सोच",
    "socha": "सोचा",
    "sochte": "सोचते",
    "sujhaav": "सुझाव",
    "sujhav": "सुझाव",
    "suniye": "सुनिए",
    "suno": "सुनो",
    "suvidha": "सुविधा",
    "taaki": "ताकि",
    "tab": "तब",
    "taki": "ताकि",
    "teesra": "तीसरा",
    "tha": "था",
    "thee": "थी",
    "theek": "ठीक",
    "thi": "थी",
    "thik": "ठीक",
    "thoda": "थोड़ा",
    "thode": "थोड़े",
    "thodi": "थोड़ी",
    "tisra": "तीसरा",
    "toh": "तो",
    "tujhe": "तुझे",
    "tum": "तुम",
    "tumhara": "तुम्हारा",
    "tumhare": "तुम्हारे",
    "tumhari": "तुम्हारी",
    "tumhe": "तुम्हें",
    "tumhein": "तुम्हें",
    "tumko": "तुमको",
    "tumse": "तुमसे",
    "turant": "तुरंत",
    "umeed": "उम्मीद",
    "ummeed": "उम्मीद",
    "unhe": "उन्हें",
    "unhein": "उन्हें",
    "unka": "उनका",
    "unke": "उनके",
    "unki": "उनकी",
    "unko": "उनको",
    "unse": "उनसे",
    "uska": "उसका",
    "uske": "उसके",
    "uski": "उसकी",
    "usko": "उसको",
    "usme": "उसमें",
    "usmein": "उसमें",
    "utna": "उतना",
    "utne": "उतने",
    "utni": "उतनी",
    "wah": "वह",
    "wahaan": "वहाँ",
    "wahan": "वहाँ",
    "waisa": "वैसा",
    "waise": "वैसे",
    "waisi": "वैसी",
    "wala": "वाला",
    "wale": "वाले",
    "wali": "वाली",
    "waqt": "वक़्त",
    "woh": "वह",
    "yah": "यह",
    "yahaan": "यहाँ",
    "yahan": "यहाँ",
    "yeh": "यह",
    "zaroor": "ज़रूर",
    "zaroorat": "ज़रूरत",
    "zaroori": "ज़रूरी",
    "zarur": "ज़रूर",
    "zarurat": "ज़रूरत",
    "zaruri": "ज़रूरी",
    "zindagi": "ज़िंदगी",
    "zyada": "ज़्यादा",
    "zyadatar": "ज़्यादातर",
}

# Contextual particles converted only when Hindi context is already confirmed in the text.
_CONTEXTUAL_ROMANIZED_HINDI_MAP: dict[str, str] = {
    "ho": "हो",
    "jo": "जो",
    "jude": "जुड़े",
    "ka": "का",
    "kai": "कई",
    "kar": "कर",
    "ke": "के",
    "ki": "की",
    "ko": "को",
    "na": "ना",
    "ne": "ने",
    "par": "पर",
    "pe": "पे",
    "sake": "सके",
    "se": "से",
    "ya": "या",
    "ye": "ये",
}

_LATIN_TOKEN_RE = re.compile(r"\b[A-Za-z]+\b")
_CONTEXTUAL_MAIN_PRONOUN_RE = re.compile(
    r"\b([Mm]ain)(?=\s+(?:toh|bhi|abhi|baat|samajh|check|bata|kar|bol|hoon|hun|aapko|aapka|aapki|aapke|aapse|तो|भी|अभी|बात|समझ|बता|कर|बोल|हूँ|आपको|आपका|आपकी|आपके|आपसे)\b)"
)
_DEVANAGARI_GLUED_SUFFIX_RE = re.compile(
    r"(?<=[\u0900-\u097f])(iye|ye)(?=\b)", flags=re.IGNORECASE
)


def _has_devanagari(text: str) -> bool:
    return any("\u0900" <= ch <= "\u097f" for ch in text)


def _detect_non_devanagari_indic_language(text: str) -> str | None:
    """Return the first non-Devanagari Indic script BCP-47 tag present in `text`, if any."""
    for ch in text:
        cp = ord(ch)
        for lang, start, end in _INDIC_SCRIPT_BLOCKS:
            if start <= cp <= end:
                return lang
    return None


def _transliterate_non_devanagari_indic_to_devanagari(text: str) -> str:
    """Transliterate unexpected Indic script codepoints into Devanagari equivalents."""
    out: list[str] = []
    for ch in text:
        cp = ord(ch)
        if cp in _SPECIAL_INDIC_TO_DEVANAGARI_MAP:
            out.append(_SPECIAL_INDIC_TO_DEVANAGARI_MAP[cp])
            continue
        mapped_char = ch
        for _lang, start, end in _INDIC_SCRIPT_BLOCKS:
            if start <= cp <= end:
                offset = cp - start
                if offset <= 0x6F:
                    candidate = chr(0x0900 + offset)
                    if unicodedata.category(candidate) != "Cn":
                        mapped_char = candidate
                break
        out.append(mapped_char)
    normalized = "".join(out)
    return _DEVANAGARI_GLUED_SUFFIX_RE.sub(
        lambda m: "इए" if m.group(1).lower() == "iye" else "ये",
        normalized,
    )


def _has_romanized_hindi_cue(text: str) -> bool:
    """Return True when `text` contains unambiguous romanized Hindi tokens or pronoun phrases."""
    if _CONTEXTUAL_MAIN_PRONOUN_RE.search(text):
        return True
    for match in _LATIN_TOKEN_RE.finditer(text):
        tok = match.group(0)
        if tok.isupper() and len(tok) <= 3:
            continue
        if tok.lower() in _UNAMBIGUOUS_ROMANIZED_HINDI_MAP:
            return True
    return False


def _convert_romanized_hindi_to_devanagari(text: str) -> tuple[str, bool]:
    """Convert common romanized Hindi words to Devanagari without altering English."""
    has_hindi_cue = _has_devanagari(text) or _has_romanized_hindi_cue(text)
    if not has_hindi_cue:
        return text, False

    changed = False

    def _replace_unambiguous(match: re.Match[str]) -> str:
        nonlocal changed
        tok = match.group(0)
        if tok.isupper() and len(tok) <= 3:
            return tok
        replacement = _UNAMBIGUOUS_ROMANIZED_HINDI_MAP.get(tok.lower())
        if replacement is None:
            return tok
        changed = True
        return replacement

    converted = _LATIN_TOKEN_RE.sub(_replace_unambiguous, text)

    def _replace_contextual_main(match: re.Match[str]) -> str:
        nonlocal changed
        changed = True
        return "मैं"

    converted = _CONTEXTUAL_MAIN_PRONOUN_RE.sub(_replace_contextual_main, converted)

    def _replace_contextual(match: re.Match[str]) -> str:
        nonlocal changed
        tok = match.group(0)
        if tok.isupper():
            return tok
        replacement = _CONTEXTUAL_ROMANIZED_HINDI_MAP.get(tok.lower())
        if replacement is None:
            return tok
        changed = True
        return replacement

    converted = _LATIN_TOKEN_RE.sub(_replace_contextual, converted)
    return converted, changed


_URDU_SLIP_TO_DEVANAGARI_MAP: dict[str, str] = {
    "بہت": "बहुत",
    "جی": "जी",
    "ہاں": "हाँ",
    "نہیں": "नहीं",
    "کیا": "क्या",
    "اور": "और",
    "ہے": "है",
    "ہیں": "हैं",
    "میں": "में",
    "آپ": "आप",
    "بڑھیا": "बढ़िया",
    "اچھا": "अच्छा",
    "ٹھیک": "ठीक",
}
_ARABIC_WORD_RE = re.compile(r"[\u0600-\u06FF]+")


def _normalize_urdu_slips_in_hindi(text: str) -> str:
    """Replace stray Perso-Arabic script Hindi words (e.g. 'بہت') with Devanagari equivalents."""
    if not _ARABIC_WORD_RE.search(text):
        return text
    return _ARABIC_WORD_RE.sub(
        lambda m: _URDU_SLIP_TO_DEVANAGARI_MAP.get(m.group(0), m.group(0)),
        text,
    )


_ONE_TO_ONE_RATIO_RE = re.compile(r"(?<![0-9:])(?:1\s*:\s*1|1-on-1)(?![0-9:])", flags=re.IGNORECASE)
_BTECH_DOT_RE = re.compile(r"\b([BM])\.\s*Tech\b", flags=re.IGNORECASE)
_GLUED_DASH_RE = re.compile(r"(?<=[A-Za-z\u0900-\u0d7f])[—–]+(?=[A-Za-z\u0900-\u0d7f])")
_SARA_NAME_RE = re.compile(r"\bSara\b")
_TTS_SPOKEN_URL_RE = re.compile(
    r"(?:https?://[^\s<>()\"']+|www\.[^\s<>()\"']+|\b(?:t\.me|bit\.ly|wa\.me|tinyurl\.com)/[^\s<>()\"']+)",
    re.IGNORECASE,
)


_HINDI_0_TO_99: tuple[str, ...] = (
    "शून्य", "एक", "दो", "तीन", "चार", "पाँच", "छह", "सात", "आठ", "नौ",
    "दस", "ग्यारह", "बारह", "तेरह", "चौदह", "पंद्रह", "सोलह", "सत्रह", "अठारह", "उन्नीस",
    "बीस", "इक्कीस", "बाईस", "तेईस", "चौबीस", "पच्चीस", "छब्बीस", "सत्ताईस", "अट्ठाईस", "उनतीस",
    "तीस", "इकतीस", "बत्तीस", "तैंतीस", "चौंतीस", "पैंतीस", "छत्तीस", "सैंतीस", "अड़तीस", "उनतालीस",
    "चालीस", "इकतालीस", "बयालीस", "तैंतालीस", "चौवालीस", "पैंतालीस", "छियालीस", "सैंतालीस", "अड़तालीस", "उनचास",
    "पचास", "इक्यावन", "बावन", "तिरेपन", "चौवन", "पचपन", "छप्पन", "सत्तावन", "अट्ठावन", "उनसठ",
    "साठ", "इकसठ", "बासठ", "तिरेसठ", "चौंसठ", "पैंसठ", "छियासठ", "सड़सठ", "अड़सठ", "उनहत्तर",
    "सत्तर", "इकहत्तर", "बहत्तर", "तिहत्तर", "चौहत्तर", "पचहत्तर", "छिहत्तर", "सतहत्तर", "अठहत्तर", "उनासी",
    "अस्सी", "इक्यासी", "बयासी", "तिरासी", "चौरासी", "पचासी", "छियासी", "सत्तासी", "अठासी", "नवासी",
    "नब्बे", "इक्यानवे", "बानवे", "तिरानवे", "चौरानवे", "पचानवे", "छियानवे", "सत्तानवे", "अट्ठानवे", "निन्यानवे",
)

_EN_UNDER_20: tuple[str, ...] = (
    "zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine",
    "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen",
    "seventeen", "eighteen", "nineteen",
)
_EN_TENS: tuple[str, ...] = (
    "", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety",
)


def _number_to_hindi_words(value: int) -> str | None:
    """Convert non-negative integer (< 1 arab) into natural Hindi Devanagari words."""
    if value < 0 or value > 99_99_99_999:
        return None
    if value == 0:
        return _HINDI_0_TO_99[0]
    parts: list[str] = []
    crore, rem = divmod(value, 10_000_000)
    if crore:
        parts.append(f"{_HINDI_0_TO_99[crore]} करोड़")
    lakh, rem = divmod(rem, 100_000)
    if lakh:
        parts.append(f"{_HINDI_0_TO_99[lakh]} लाख")
    thousand, rem = divmod(rem, 1_000)
    if thousand:
        parts.append(f"{_HINDI_0_TO_99[thousand]} हज़ार")
    hundred, rem = divmod(rem, 100)
    if hundred:
        parts.append(f"{_HINDI_0_TO_99[hundred]} सौ")
    if rem:
        parts.append(_HINDI_0_TO_99[rem])
    return " ".join(parts)


def _en_under_100(value: int) -> str:
    if value < 20:
        return _EN_UNDER_20[value]
    tens, ones = divmod(value, 10)
    return _EN_TENS[tens] if ones == 0 else f"{_EN_TENS[tens]} {_EN_UNDER_20[ones]}"


def _number_to_english_indian_words(value: int) -> str | None:
    """Convert non-negative integer (< 1 arab) into English words using Indian grouping."""
    if value < 0 or value > 99_99_99_999:
        return None
    if value == 0:
        return "zero"
    parts: list[str] = []
    crore, rem = divmod(value, 10_000_000)
    if crore:
        parts.append(f"{_en_under_100(crore)} crore")
    lakh, rem = divmod(rem, 100_000)
    if lakh:
        parts.append(f"{_en_under_100(lakh)} lakh")
    thousand, rem = divmod(rem, 1_000)
    if thousand:
        parts.append(f"{_en_under_100(thousand)} thousand")
    hundred, rem = divmod(rem, 100)
    if hundred:
        parts.append(f"{_en_under_100(hundred)} hundred")
    if rem:
        parts.append(_en_under_100(rem))
    return " ".join(parts)


_TTS_CURRENCY_PREFIX_RE = re.compile(
    r"(?<![A-Za-z0-9.])(?:₹|Rs\.?|INR)\s*([0-9][0-9,]{0,11})(?![0-9.])(?:\s*(?:रुपये|रुपए|रु\.?|rupaye|rupees|rupee))?",
    re.IGNORECASE,
)
_TTS_CURRENCY_SUFFIX_RE = re.compile(
    r"(?<![A-Za-z0-9.+:\-#/])([0-9][0-9,]{0,11})\s*(?:रुपये|रुपए|rupaye|rupees|rupee)(?![A-Za-z0-9\u0900-\u097F])",
    re.IGNORECASE,
)
_TTS_COMMA_NUMBER_RE = re.compile(
    r"(?<![A-Za-z0-9.+:\-#/])(\d{1,3}(?:,\d{2,3})+)(?![0-9.])"
)
_TTS_ROUND_THOUSAND_RE = re.compile(
    r"(?<![A-Za-z0-9.+:\-#/])([1-9]\d{0,4}000)(?![0-9.:-])"
)


def _normalize_indian_currency_and_numbers(
    text: str, *, in_hindi_context: bool
) -> str:
    """Expand Indian currency & grouped numbers so TTS never reads '₹10,000' as '10 rupay 0 0 0'."""
    if not any(ch.isdigit() for ch in text):
        return text

    def _to_words(raw_digits: str) -> str | None:
        clean_digits = raw_digits.replace(",", "")
        if not clean_digits.isdigit():
            return None
        val = int(clean_digits)
        return (
            _number_to_hindi_words(val)
            if in_hindi_context
            else _number_to_english_indian_words(val)
        )

    def _replace_currency(match: re.Match[str]) -> str:
        spoken = _to_words(match.group(1))
        if spoken is None:
            return match.group(0)
        if in_hindi_context:
            return f"{spoken} रुपये"
        clean_val = int(match.group(1).replace(",", ""))
        unit = "rupee" if clean_val == 1 else "rupees"
        return f"{spoken} {unit}"

    out = _TTS_CURRENCY_PREFIX_RE.sub(_replace_currency, text)
    out = _TTS_CURRENCY_SUFFIX_RE.sub(_replace_currency, out)

    def _replace_comma_number(match: re.Match[str]) -> str:
        spoken = _to_words(match.group(1))
        return spoken if spoken is not None else match.group(0)

    out = _TTS_COMMA_NUMBER_RE.sub(_replace_comma_number, out)

    def _replace_round_thousand(match: re.Match[str]) -> str:
        raw = match.group(1)
        val = int(raw)
        if val == 2000:
            return match.group(0)
        spoken = _to_words(raw)
        return spoken if spoken is not None else match.group(0)

    return _TTS_ROUND_THOUSAND_RE.sub(_replace_round_thousand, out)


def _normalize_pronunciation_tokens(text: str) -> str:
    """Normalize punctuation and degree tokens for accurate Hindi and English TTS."""
    normalized = unicodedata.normalize("NFC", text.strip())
    if _TTS_SPOKEN_URL_RE.search(normalized):
        normalized = _TTS_SPOKEN_URL_RE.sub(" ", normalized)
        normalized = re.sub(r"[ \t]{2,}", " ", normalized)
        normalized = re.sub(r"\s+([,.;:!?।])", r"\1", normalized).strip()
    normalized = _ONE_TO_ONE_RATIO_RE.sub("one-to-one", normalized)
    normalized = _GLUED_DASH_RE.sub(", ", normalized)
    normalized = _BTECH_DOT_RE.sub(lambda m: f"{m.group(1).upper()} Tech", normalized)
    return expand_weekday_abbreviations_for_tts(normalized)


def prepare_tts_text_and_language(
    text: str,
    *,
    language_mode: str = "auto",
    language_code: str | None = None,
) -> tuple[str, str]:
    """Normalize TTS text (romanized Hindi & unexpected Indic script) and select BCP-47 lang."""
    expanded = _normalize_pronunciation_tokens(text)
    cleaned_mode = language_mode.strip()
    explicit_mode = (
        cleaned_mode if cleaned_mode and cleaned_mode.lower() != "auto" else None
    )
    cleaned_code = language_code.strip() if isinstance(language_code, str) else ""
    explicit_lang = (
        cleaned_code if cleaned_code and cleaned_code.lower() != "auto" else None
    )

    if not expanded:
        return "", explicit_lang or explicit_mode or "en-IN"

    # Respect deliberate non-Hindi Indic language settings/replies untouched.
    if explicit_mode in _NON_HINDI_INDIC_LANGUAGES or explicit_lang in _NON_HINDI_INDIC_LANGUAGES:
        return expanded, explicit_lang or explicit_mode or "en-IN"

    has_devanagari = _has_devanagari(expanded)
    other_indic_lang = _detect_non_devanagari_indic_language(expanded)
    has_roman_hindi = _has_romanized_hindi_cue(expanded)
    in_hindi_context = (
        explicit_lang == "hi-IN"
        or explicit_mode == "hi-IN"
        or has_devanagari
        or has_roman_hindi
    )

    normalized = expanded
    normalized = _normalize_indian_currency_and_numbers(
        normalized, in_hindi_context=in_hindi_context
    )
    if in_hindi_context:
        normalized = _normalize_urdu_slips_in_hindi(normalized)
        normalized = _SARA_NAME_RE.sub("सारा", normalized)
        has_devanagari = _has_devanagari(normalized)
    if other_indic_lang is not None and in_hindi_context:
        normalized = _transliterate_non_devanagari_indic_to_devanagari(normalized)
        has_devanagari = True

    if explicit_mode in (None, "hi-IN") and (has_devanagari or has_roman_hindi):
        normalized, _ = _convert_romanized_hindi_to_devanagari(normalized)

    final_has_devanagari = _has_devanagari(normalized)
    if explicit_mode is not None:
        return normalized, explicit_mode
    if explicit_lang is not None:
        if explicit_lang == "en-IN" and final_has_devanagari:
            return normalized, "hi-IN"
        if explicit_lang == "en-IN" and other_indic_lang is not None and not in_hindi_context:
            return normalized, other_indic_lang
        return normalized, explicit_lang

    if final_has_devanagari:
        return normalized, "hi-IN"
    if other_indic_lang is not None:
        return normalized, other_indic_lang
    return normalized, "en-IN"


def detect_text_language(text: str) -> str:
    """Select Sarvam TTS BCP-47 language code from text script and romanized Hindi cues."""
    _, resolved_lang = prepare_tts_text_and_language(text, language_mode="auto")
    return resolved_lang


_WEEKDAY_ABBREV_MAP: dict[str, str] = {
    "mon": "Monday",
    "tue": "Tuesday",
    "tues": "Tuesday",
    "wed": "Wednesday",
    "thu": "Thursday",
    "thur": "Thursday",
    "thurs": "Thursday",
    "fri": "Friday",
    "sat": "Saturday",
    "sun": "Sunday",
}

_WEEKDAY_TOKEN_PATTERN = r"(?:mon|tues?|wed|thurs?|thur|fri|sat|sun)\.?"
_WEEKDAY_RANGE_RE = re.compile(
    rf"\b({_WEEKDAY_TOKEN_PATTERN})\s*(?P<sep>-|–|—|\bto\b|से)\s*({_WEEKDAY_TOKEN_PATTERN})\b",
    flags=re.IGNORECASE,
)
# Expand TitleCase/UPPERCASE weekday abbreviations anywhere (e.g., Mon, MON, Sat, SAT),
# and lowercase unambiguous abbreviations (mon, tue, tues, thu, thur, thurs, fri) without
# touching normal lowercase English words like "sat", "sun", or "wed".
_WEEKDAY_CASE_SENSITIVE_RE = re.compile(
    r"\b(Mon|MON|Tue|TUE|Tues|TUES|Wed|WED|Thu|THU|Thur|THUR|Thurs|THURS|Fri|FRI|Sat|SAT|Sun|SUN)(?=\s|$|[.,;:!?।\-–—/])"
)
_WEEKDAY_UNAMBIGUOUS_LOWER_RE = re.compile(
    r"\b(mon|tue|tues|thu|thur|thurs|fri)(?=\s|$|[.,;:!?।\-–—/])"
)


def expand_weekday_abbreviations_for_tts(text: str) -> str:
    """Expand abbreviated weekday names (`Mon-Sat`, `MON`, `Sat`) for natural TTS pronunciation."""
    if not text:
        return text

    def _expand_token(raw: str) -> str:
        key = raw.rstrip(".").lower()
        return _WEEKDAY_ABBREV_MAP.get(key, raw)

    def _expand_range(match: re.Match[str]) -> str:
        sep = match.group("sep")
        connector = "से" if sep == "से" else "to"
        return f"{_expand_token(match.group(1))} {connector} {_expand_token(match.group(3))}"

    normalized = _WEEKDAY_RANGE_RE.sub(_expand_range, text)
    normalized = _WEEKDAY_CASE_SENSITIVE_RE.sub(
        lambda m: _expand_token(m.group(1)),
        normalized,
    )
    normalized = _WEEKDAY_UNAMBIGUOUS_LOWER_RE.sub(
        lambda m: _expand_token(m.group(1)),
        normalized,
    )
    return normalized


def select_tts_language(text: str, language_mode: str = "auto") -> str:
    """Resolve the TTS language code from `language_mode` and `text`."""
    _, resolved_lang = prepare_tts_text_and_language(
        text, language_mode=language_mode
    )
    return resolved_lang


def split_tts_text(text: str, max_chars: int = MAX_TTS_CHARS_PER_REQUEST) -> list[str]:
    """Split long text into chunks within Sarvam's character limit."""
    cleaned = text.strip()
    if not cleaned:
        return []
    if len(cleaned) <= max_chars:
        return [cleaned]

    chunks: list[str] = []
    remaining = cleaned
    while len(remaining) > max_chars:
        window = remaining[:max_chars]
        split_at = max(
            window.rfind(". "),
            window.rfind("। "),
            window.rfind("! "),
            window.rfind("? "),
            window.rfind("\n"),
            window.rfind(" "),
        )
        if split_at <= 0:
            split_at = max_chars
        else:
            split_at += 1
        chunk = remaining[:split_at].strip()
        if chunk:
            chunks.append(chunk)
        remaining = remaining[split_at:].strip()

    if remaining:
        chunks.append(remaining)
    return chunks


def _decode_single_wav(wav_bytes: bytes) -> tuple[np.ndarray, int, int]:
    """Decode an in-memory WAV byte buffer into an int16 NumPy array."""
    try:
        with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
            channels = wf.getnchannels()
            sampwidth = wf.getsampwidth()
            sample_rate = wf.getframerate()
            frame_count = wf.getnframes()
            raw_pcm = wf.readframes(frame_count)
    except (wave.Error, EOFError) as exc:
        raise SarvamTTSAudioError(f"Invalid WAV audio payload from Sarvam TTS: {exc}") from exc

    if channels <= 0 or sample_rate <= 0 or frame_count <= 0 or not raw_pcm:
        raise SarvamTTSAudioError("Sarvam TTS returned an empty WAV audio buffer.")
    if sampwidth != 2:
        raise SarvamTTSAudioError(
            f"Unsupported WAV sample width ({sampwidth * 8}-bit); expected 16-bit PCM."
        )

    samples = np.frombuffer(raw_pcm, dtype="<i2").copy()
    if channels > 1:
        samples = samples.reshape(-1, channels)
    return samples, sample_rate, channels


def decode_tts_audio(
    audios: Sequence[str],
    *,
    codec: str = "wav",
    default_sample_rate: int = 22050,
) -> tuple[np.ndarray, int, int, float]:
    """Decode Base64 audio strings returned by Sarvam TTS into playback-ready PCM."""
    if not audios:
        raise SarvamTTSAudioError("Sarvam TTS returned no audio clips.")

    decoded_segments: list[np.ndarray] = []
    resolved_rate: int | None = None
    resolved_channels: int | None = None
    normalized_codec = codec.strip().lower()

    for encoded in audios:
        if not isinstance(encoded, str) or not encoded.strip():
            raise SarvamTTSAudioError("Sarvam TTS returned an empty audio string.")
        try:
            raw_bytes = base64.b64decode(encoded, validate=True)
        except (binascii.Error, ValueError) as exc:
            raise SarvamTTSAudioError("Sarvam TTS returned invalid Base64 audio data.") from exc

        if not raw_bytes:
            raise SarvamTTSAudioError("Decoded Sarvam TTS audio buffer is empty.")

        if normalized_codec == "wav":
            seg, rate, ch = _decode_single_wav(raw_bytes)
        elif normalized_codec == "linear16":
            if len(raw_bytes) % 2 != 0:
                raise SarvamTTSAudioError("Invalid linear16 audio buffer length.")
            seg = np.frombuffer(raw_bytes, dtype="<i2").copy()
            rate = default_sample_rate
            ch = 1
        else:
            raise SarvamTTSConfigurationError(
                f"Unsupported TTS playback codec '{codec}'."
            )

        if resolved_rate is None:
            resolved_rate = rate
            resolved_channels = ch
        elif rate != resolved_rate or ch != resolved_channels:
            raise SarvamTTSAudioError("Inconsistent audio stream parameters across TTS segments.")

        decoded_segments.append(seg)

    assert resolved_rate is not None and resolved_channels is not None
    combined = (
        decoded_segments[0]
        if len(decoded_segments) == 1
        else np.concatenate(decoded_segments, axis=0)
    )
    duration_s = len(combined) / float(resolved_rate)
    return combined, resolved_rate, resolved_channels, duration_s


def _classify_tts_exception(exc: Exception) -> SarvamTTSError:
    """Classify Sarvam SDK / transport errors without exposing API keys or headers."""
    if isinstance(exc, SarvamTTSError):
        return exc

    if isinstance(exc, (UnauthorizedError, ForbiddenError)):
        return SarvamTTSAuthenticationError(
            f"Sarvam TTS authentication failed (HTTP {exc.status_code}). Verify SARVAM_API_KEY in .env."
        )

    if isinstance(exc, TooManyRequestsError):
        return SarvamTTSRateLimitError(
            f"Sarvam TTS rate limit or quota exceeded (HTTP {exc.status_code})."
        )

    if isinstance(exc, BadRequestError):
        body = exc.body if exc.body is not None else "Invalid TTS request parameters."
        return SarvamTTSConfigurationError(
            f"Sarvam TTS rejected request parameters (HTTP {exc.status_code}): {body}"
        )

    if isinstance(exc, (RequestTimeoutError, GatewayTimeoutError, asyncio.TimeoutError, TimeoutError, httpx.TimeoutException)):
        return SarvamTTSTimeoutError("Sarvam TTS request timed out.")

    if isinstance(exc, ApiError):
        status = getattr(exc, "status_code", None)
        body = getattr(exc, "body", None) or "No details provided."
        if status in (401, 403):
            return SarvamTTSAuthenticationError(
                f"Sarvam TTS authentication failed (HTTP {status}). Verify SARVAM_API_KEY in .env."
            )
        if status == 429:
            return SarvamTTSRateLimitError(
                f"Sarvam TTS rate limit or quota exceeded (HTTP {status})."
            )
        if status == 400:
            return SarvamTTSConfigurationError(
                f"Sarvam TTS configuration error (HTTP {status}): {body}"
            )
        return SarvamTTSError(f"Sarvam TTS API error (HTTP {status}): {body}")

    if isinstance(exc, (httpx.HTTPError, OSError)):
        return SarvamTTSNetworkError(
            f"Network error contacting Sarvam TTS: {type(exc).__name__}: {exc}"
        )

    return SarvamTTSError(f"Unexpected Sarvam TTS error ({type(exc).__name__}): {exc}")


class SarvamTTS:
    """Async Sarvam AI Bulbul v4 Flash Text-to-Speech client."""

    def __init__(
        self,
        settings: Settings,
        *,
        client_factory: Callable[[str], Any] | None = None,
    ) -> None:
        resolved_key_fn = getattr(settings, "resolved_tts_api_key", None)
        api_key = (
            resolved_key_fn()
            if callable(resolved_key_fn)
            else getattr(settings, "sarvam_api_key", "")
        )
        if not api_key:
            raise SarvamTTSAuthenticationError(
                "Missing SARVAM_API_KEY in .env. Set SARVAM_API_KEY before using TTS."
            )

        self._settings = settings
        self._client_factory = client_factory or (
            lambda key: AsyncSarvamAI(
                api_subscription_key=key,
                timeout=float(settings.sarvam_tts_timeout_seconds),
            )
        )
        self._client: Any = self._client_factory(api_key)
        self._audio_cache: OrderedDict[tuple[Any, ...], TTSResult] = OrderedDict()
        self._ws_lock = asyncio.Lock()
        self._ws_cm: Any | None = None
        self._ws_sock: Any | None = None
        self._ws_config_key: tuple[Any, ...] | None = None

    def _cache_key(self, cleaned_text: str, resolved_lang: str) -> tuple[Any, ...]:
        return (
            cleaned_text,
            resolved_lang,
            self._settings.sarvam_tts_model,
            self._settings.sarvam_tts_speaker,
            self._settings.sarvam_tts_output_codec,
            round(float(self._settings.sarvam_tts_pace), 3),
            round(float(self._settings.sarvam_tts_pitch), 3),
            round(float(self._settings.sarvam_tts_loudness), 3),
            round(float(self._settings.sarvam_tts_temperature), 3),
        )

    def _get_prewarmed(self, cleaned_text: str, resolved_lang: str) -> TTSResult | None:
        key = self._cache_key(cleaned_text, resolved_lang)
        hit = self._audio_cache.get(key)
        if hit is not None:
            self._audio_cache.move_to_end(key)
        return hit

    def _store_prewarmed(self, cleaned_text: str, resolved_lang: str, result: TTSResult) -> None:
        key = self._cache_key(cleaned_text, resolved_lang)
        self._audio_cache[key] = result
        self._audio_cache.move_to_end(key)
        while len(self._audio_cache) > 64:
            self._audio_cache.popitem(last=False)

    def get_cached_backchannel(self, *, language_code: str | None = None) -> TTSResult | None:
        """Return pre-cached zero-latency backchannel audio clip without making network calls."""
        candidates = ("Okay.", "ठीक है।") if language_code == "en-IN" else ("ठीक है।", "Okay.")
        for phrase in candidates:
            cleaned, resolved_lang = prepare_tts_text_and_language(
                phrase,
                language_mode=self._settings.sarvam_tts_language_mode,
                language_code=language_code,
            )
            if not cleaned:
                continue
            cached = self._get_prewarmed(cleaned, resolved_lang)
            if cached is not None:
                return cached
        return None

    async def prewarm(
        self,
        phrases: Sequence[str],
        *,
        language_code: str | None = None,
    ) -> int:
        """Synthesize and cache static phrases ahead of turns for 0 ms TTS latency."""
        warmed = 0
        for raw in phrases:
            if not isinstance(raw, str) or not raw.strip():
                continue
            cleaned, resolved_lang = prepare_tts_text_and_language(
                raw,
                language_mode=self._settings.sarvam_tts_language_mode,
                language_code=language_code,
            )
            if not cleaned or len(cleaned) > 220:
                continue
            if self._get_prewarmed(cleaned, resolved_lang) is not None:
                continue
            try:
                res = await self.synthesize(raw, language_code=language_code)
                if res is not None:
                    self._store_prewarmed(cleaned, resolved_lang, res)
                    warmed += 1
            except Exception as exc:  # noqa: BLE001
                logger.debug("Ignoring TTS prewarm failure for phrase: %s", exc)
        return warmed

    async def prewarm_ws(self, language_code: str = "hi-IN") -> None:
        """Pre-open and configure the Sarvam TTS WebSocket connection ahead of Turn 1."""
        streaming_ns = getattr(self._client, "text_to_speech_streaming", None)
        if streaming_ns is None or not callable(getattr(streaming_ns, "connect", None)):
            return
        async with self._ws_lock:
            try:
                await asyncio.wait_for(self._ensure_ws(language_code), timeout=4.0)
            except Exception as exc:  # noqa: BLE001
                logger.debug("Ignoring TTS WS prewarm failure: %s", exc)

    async def _close_ws(self) -> None:
        if self._ws_cm is not None:
            try:
                await self._ws_cm.__aexit__(None, None, None)
            except Exception:  # noqa: BLE001
                pass
        self._ws_cm = None
        self._ws_sock = None
        self._ws_config_key = None

    async def _ensure_ws(self, resolved_lang: str) -> Any:
        streaming_ns = getattr(self._client, "text_to_speech_streaming", None)
        if streaming_ns is None or not callable(getattr(streaming_ns, "connect", None)):
            return None

        desired_cfg = (
            resolved_lang,
            self._settings.sarvam_tts_speaker,
            self._settings.sarvam_tts_model,
            round(float(self._settings.sarvam_tts_pace), 3),
            round(float(self._settings.sarvam_tts_pitch), 3),
            round(float(self._settings.sarvam_tts_loudness), 3),
            round(float(self._settings.sarvam_tts_temperature), 3),
        )
        if self._ws_sock is None:
            self._ws_cm = streaming_ns.connect(
                model=self._settings.sarvam_tts_model,
                send_completion_event="true",
            )
            self._ws_sock = await self._ws_cm.__aenter__()
            self._ws_config_key = None

        if self._ws_config_key != desired_cfg:
            await self._ws_sock.configure(
                target_language_code=resolved_lang,
                speaker=self._settings.sarvam_tts_speaker,
                pitch=self._settings.sarvam_tts_pitch,
                pace=self._settings.sarvam_tts_pace,
                loudness=self._settings.sarvam_tts_loudness,
                speech_sample_rate=22050,
                enable_preprocessing=True,
                output_audio_codec="linear16",
                min_buffer_size=30,
                max_chunk_length=150,
                temperature=self._settings.sarvam_tts_temperature,
            )
            self._ws_config_key = desired_cfg
        return self._ws_sock

    async def synthesize_stream(
        self,
        text: str,
        *,
        turn_id: int | None = None,
        language_code: str | None = None,
    ) -> AsyncIterator[TTSResult]:
        """Stream decoded PCM chunks via Sarvam WebSocket TTS, falling back cleanly to REST."""
        cleaned, resolved_lang = prepare_tts_text_and_language(
            text,
            language_mode=self._settings.sarvam_tts_language_mode,
            language_code=language_code,
        )
        if not cleaned:
            return

        cached = self._get_prewarmed(cleaned, resolved_lang)
        if cached is not None:
            yield replace(cached, chars_synthesized=len(cleaned), cache_hit=True)
            return

        streaming_ns = getattr(self._client, "text_to_speech_streaming", None)
        if streaming_ns is None or not callable(getattr(streaming_ns, "connect", None)):
            res = await self.synthesize(text, turn_id=turn_id, language_code=language_code)
            if res is not None:
                yield res
            return

        turn_label = f"TURN {turn_id:03d}" if turn_id is not None else "TURN ---"
        text_chunks = split_tts_text(cleaned)
        request_timeout = float(self._settings.sarvam_tts_timeout_seconds)
        started_at = time.perf_counter()
        yielded_any = False
        last_request_id: str | None = None

        async with self._ws_lock:
            try:
                sock = await asyncio.wait_for(
                    self._ensure_ws(resolved_lang), timeout=request_timeout + 2.0
                )
                logger.info(
                    "[%s] Streaming TTS WS request (model=%s, speaker=%s, lang=%s, chunks=%d).",
                    turn_label,
                    self._settings.sarvam_tts_model,
                    self._settings.sarvam_tts_speaker,
                    resolved_lang,
                    len(text_chunks),
                )
                for chunk_text in text_chunks:
                    await sock.convert(chunk_text)
                await sock.flush()

                while True:
                    msg = await asyncio.wait_for(sock.recv(), timeout=request_timeout + 2.0)
                    msg_type = getattr(msg, "type", None) or (
                        msg.get("type") if isinstance(msg, dict) else None
                    )
                    data = getattr(msg, "data", None) or (
                        msg.get("data") if isinstance(msg, dict) else None
                    )
                    if msg_type == "audio" and data is not None:
                        b64_audio = getattr(data, "audio", None) or (
                            data.get("audio") if isinstance(data, dict) else None
                        )
                        last_request_id = getattr(data, "request_id", None) or (
                            data.get("request_id") if isinstance(data, dict) else last_request_id
                        )
                        if not isinstance(b64_audio, str) or not b64_audio.strip():
                            continue
                        raw_bytes = base64.b64decode(b64_audio, validate=True)
                        if not raw_bytes:
                            continue
                        if raw_bytes.startswith(b"RIFF"):
                            samples, sr, ch = _decode_single_wav(raw_bytes)
                        else:
                            if len(raw_bytes) % 2 != 0:
                                raw_bytes = raw_bytes[:-1]
                            if not raw_bytes:
                                continue
                            samples = np.frombuffer(raw_bytes, dtype="<i2").copy()
                            sr = 22050
                            ch = 1
                        yielded_any = True
                        yield TTSResult(
                            samples=samples,
                            sample_rate=sr,
                            channels=ch,
                            language_code=resolved_lang,
                            duration_seconds=len(samples) / float(sr),
                            request_id=last_request_id,
                            chars_synthesized=len(cleaned),
                            cache_hit=False,
                        )
                    elif msg_type == "event" and data is not None:
                        ev_type = getattr(data, "event_type", None) or (
                            data.get("event_type") if isinstance(data, dict) else None
                        )
                        if ev_type == "final":
                            break
                    elif msg_type == "error":
                        err_msg = (
                            getattr(data, "message", None)
                            or (data.get("message") if isinstance(data, dict) else None)
                            or "Sarvam streaming TTS error."
                        )
                        raise SarvamTTSError(str(err_msg))
                logger.info(
                    "[%s] Sarvam WS TTS stream finished in %.2fs (request_id=%s).",
                    turn_label,
                    time.perf_counter() - started_at,
                    last_request_id,
                )
                return
            except asyncio.CancelledError:
                await self._close_ws()
                raise
            except Exception as exc:  # noqa: BLE001
                await self._close_ws()
                if yielded_any:
                    raise _classify_tts_exception(exc) from exc
                logger.warning(
                    "[%s] Sarvam WS TTS unavailable (%s); falling back to REST TTS.",
                    turn_label,
                    exc,
                )

        fallback_res = await self.synthesize(text, turn_id=turn_id, language_code=language_code)
        if fallback_res is not None:
            yield fallback_res

    async def synthesize(
        self,
        text: str,
        *,
        turn_id: int | None = None,
        language_code: str | None = None,
    ) -> TTSResult | None:
        """Synthesize speech audio from `text` using Bulbul v4 Flash.

        Returns None without calling Sarvam when `text` is empty/whitespace.
        """
        cleaned, resolved_lang = prepare_tts_text_and_language(
            text,
            language_mode=self._settings.sarvam_tts_language_mode,
            language_code=language_code,
        )
        if not cleaned:
            logger.debug("Skipping empty text before Sarvam TTS call.")
            return None
        cached = self._get_prewarmed(cleaned, resolved_lang)
        if cached is not None:
            logger.debug("Using prewarmed Sarvam TTS audio cache hit.")
            return replace(cached, chars_synthesized=len(cleaned), cache_hit=True)
        turn_label = f"TURN {turn_id:03d}" if turn_id is not None else "TURN ---"
        text_chunks = split_tts_text(cleaned)
        request_timeout = float(self._settings.sarvam_tts_timeout_seconds)

        logger.info(
            "[%s] Sending TTS request (model=%s, speaker=%s, lang=%s, codec=%s, chunks=%d).",
            turn_label,
            self._settings.sarvam_tts_model,
            self._settings.sarvam_tts_speaker,
            resolved_lang,
            self._settings.sarvam_tts_output_codec,
            len(text_chunks),
        )
        started_at = time.perf_counter()

        all_encoded_audios: list[str] = []
        last_request_id: str | None = None

        try:
            for chunk_text in text_chunks:
                response = await asyncio.wait_for(
                    self._client.text_to_speech.convert(
                        text=chunk_text,
                        language_code=resolved_lang,
                        speaker=self._settings.sarvam_tts_speaker,
                        model=self._settings.sarvam_tts_model,
                        output_audio_codec=self._settings.sarvam_tts_output_codec,
                        pace=self._settings.sarvam_tts_pace,
                        pitch=self._settings.sarvam_tts_pitch,
                        loudness=self._settings.sarvam_tts_loudness,
                        temperature=self._settings.sarvam_tts_temperature,
                        enable_preprocessing=True,
                    ),
                    timeout=request_timeout + 2.0,
                )
                audios = getattr(response, "audios", None)
                if not audios:
                    raise SarvamTTSAudioError("Sarvam TTS response contained no audio.")
                all_encoded_audios.extend(audios)
                last_request_id = getattr(response, "request_id", None)

            samples, sample_rate, channels, audio_duration_s = decode_tts_audio(
                all_encoded_audios,
                codec=self._settings.sarvam_tts_output_codec,
            )
        except Exception as exc:
            duration_s = time.perf_counter() - started_at
            classified = _classify_tts_exception(exc)
            logger.error(
                "[%s] Sarvam TTS failed after %.2fs: %s",
                turn_label,
                duration_s,
                classified,
            )
            raise classified from exc

        duration_s = time.perf_counter() - started_at
        logger.info(
            "[%s] Sarvam TTS succeeded in %.2fs (audio_duration=%.2fs, sample_rate=%d Hz, request_id=%s).",
            turn_label,
            duration_s,
            audio_duration_s,
            sample_rate,
            last_request_id,
        )
        return TTSResult(
            samples=samples,
            sample_rate=sample_rate,
            channels=channels,
            language_code=resolved_lang,
            duration_seconds=audio_duration_s,
            request_id=last_request_id,
            chars_synthesized=len(cleaned),
            cache_hit=False,
        )

    async def close(self) -> None:
        """Close any underlying async WebSocket and HTTP client resources."""
        await self._close_ws()
        client_wrapper = getattr(self._client, "_client_wrapper", None)
        httpx_client = getattr(client_wrapper, "httpx_client", None)
        aclose = getattr(httpx_client, "aclose", None)
        if callable(aclose):
            try:
                await aclose()
            except Exception as exc:  # noqa: BLE001
                logger.debug("Ignoring error closing SarvamTTS HTTP client: %s", exc)
