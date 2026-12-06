"""Utilitas pemrosesan teks bersama (pemecah kalimat & normalisasi)."""

import re

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z\"“(])")


def split_sentences(text: str) -> list[str]:
    """Memecah teks menjadi kalimat berdasarkan tanda baca dan huruf kapital."""
    sentences = []
    for raw in _SENTENCE_SPLIT_RE.split(text or ""):
        sentence = raw.strip()
        if sentence:
            sentences.append(sentence)
    return sentences


def normalize_sentence(sentence: str) -> str:
    """Kunci pembanding kalimat (huruf kecil, tanpa angka/punglatan)."""
    sentence = re.sub(r"\d+", " ", sentence.lower())
    sentence = re.sub(r"[^\w\s]", " ", sentence)
    return re.sub(r"\s+", " ", sentence).strip()
