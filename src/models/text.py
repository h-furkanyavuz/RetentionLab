"""Text helpers shared by both pipelines. Hook text is never translated."""
from __future__ import annotations

import re
import unicodedata

_TURKISH_CHARS = set("çğıöşüÇĞİÖŞÜ")
_TURKISH_WORDS = {
    "bir", "bu", "ve", "için", "ama", "çok", "gibi", "da", "de", "ne", "mi", "mı", "bu", "şey",
    "olan", "neden", "nasıl", "eğer", "sonra", "kadar", "adam", "kadın", "işte", "hiç", "en",
}
_ENGLISH_WORDS = {
    "the", "this", "and", "was", "his", "her", "he", "she", "what", "when", "but", "to", "of",
    "a", "is", "they", "with", "for", "you", "that", "it", "be", "why", "how",
}


_APOSTROPHES = str.maketrans({"’": "'", "‘": "'", "ʼ": "'", "`": "'"})
_QUOTES = str.maketrans({"“": '"', "”": '"'})


def _normalise(text: str) -> str:
    return unicodedata.normalize("NFC", str(text)).translate(_APOSTROPHES).translate(_QUOTES)


def preprocess_en(text: str) -> str:
    """English: normalise typographic apostrophes/quotes, lower-case, collapse whitespace.

    Contractions keep their apostrophe ("don't", "it's"); the TF-IDF token pattern
    splits them into "don" + "t", which is consistent between training and prediction.
    """
    return re.sub(r"\s+", " ", _normalise(text).lower()).strip()


def preprocess_tr(text: str) -> str:
    """Turkish: locale-correct lower-casing (I -> ı, İ -> i) before the generic lower().

    Python's str.lower() maps "I" to "i" and "İ" to "i" + combining dot, which would
    merge distinct Turkish words (e.g. "ışık" vs "isik") and split identical ones.
    Apostrophes before suffixes ("YouTube'da") are normalised to one character.
    """
    text = _normalise(text).replace("I", "ı").replace("İ", "i").lower()
    return re.sub(r"\s+", " ", text).strip()


PREPROCESSORS = {"EN": preprocess_en, "TR": preprocess_tr}


def detect_language(text: str) -> str:
    """Rough EN/TR detector used only for user warnings in the app.

    Returns 'EN', 'TR' or 'unknown'. It is a heuristic, not a model input.
    """
    if not text or not text.strip():
        return "unknown"
    text = unicodedata.normalize("NFC", text)
    words = re.findall(r"[\wçğıöşüÇĞİÖŞÜ]+", text.lower())
    tr_score = sum(w in _TURKISH_WORDS for w in words) + 2 * sum(ch in _TURKISH_CHARS for ch in text)
    en_score = sum(w in _ENGLISH_WORDS for w in words)
    if tr_score == 0 and en_score == 0:
        return "unknown"
    if tr_score > en_score:
        return "TR"
    if en_score > tr_score:
        return "EN"
    return "unknown"


def word_count(text: str) -> int:
    return len(re.findall(r"\w+", unicodedata.normalize("NFC", str(text))))
