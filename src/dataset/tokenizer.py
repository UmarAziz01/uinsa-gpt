import json
import re
from collections import Counter
from pathlib import Path

UNK_TOKEN = "<|unk|>"
SEP_TOKEN = "<|sep|>"
EOS_TOKEN = "<|eos|>"
SPECIAL_TOKENS = (UNK_TOKEN, SEP_TOKEN, EOS_TOKEN)

# Pola token kata + tanda baca (huruf kecil)
_WORD_RE = re.compile(r"\w+|[^\w\s]")
# URL, surel, dan nomor telepon/HP dibuang agar tidak mengotori kosakata
_URL_RE = re.compile(r"(?:https?://|www\.)\S+", re.IGNORECASE)
_EMAIL_RE = re.compile(r"\S+@\S+\.\S+")
_PHONE_RE = re.compile(r"(?:\+62|62|0)\d{2,4}[\s.-]?\d{3,4}[\s.-]?\d{3,5}")
# Token yang seluruhnya angka (termasuk ribuan/tahun/kode) diabaikan
_NUMERIC_RE = re.compile(r"^[\d.,%+\-/:]+$")
# Pola untuk memisahkan marker special sebelum tokenisasi biasa
_SPECIAL_SPLIT_RE = re.compile(r"(<\|sep\|>|<\|eos\|>)")


def normalize_text(text: str) -> str:
    """Membuang URL/surel/nomor telepon dan merapikan whitespace."""
    if not text:
        return ""
    text = _URL_RE.sub(" ", text)
    text = _EMAIL_RE.sub(" ", text)
    text = _PHONE_RE.sub(" ", text)
    text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


class WordTokenizer:
    """
    Word-level tokenizer berbasis regex (sesuai notebook MiniGPT dosen).
    Ditambah: token special (<|unk|>, <|sep|>, <|eos|>), penyaringan frekuensi
    minimum, dan pembuangan token yang murni angka.
    """

    def __init__(self, vocab: list[str]):
        self.vocab = list(vocab)
        self.vocab_size = len(self.vocab)
        self.stoi = {word: i for i, word in enumerate(self.vocab)}
        self.itos = {i: word for i, word in enumerate(self.vocab)}
        self.unk_id = self.stoi.get(UNK_TOKEN, 0)
        self.sep_id = self.stoi.get(SEP_TOKEN, 1)
        self.eos_id = self.stoi.get(EOS_TOKEN, 2)

    @staticmethod
    def tokenize(text: str) -> list[str]:
        """Memecah teks menjadi token kata dan tanda baca (huruf kecil)."""
        return _WORD_RE.findall(normalize_text(text).lower())

    @classmethod
    def build_from_text(
        cls,
        corpus_text: str,
        min_freq: int = 5,
        max_vocab: int = 20000,
    ) -> "WordTokenizer":
        """
        Membangun vocabulary dari korpus dengan penyaringan frekuensi minimum.

        Token yang muncul < min_freq kali atau yang murni angka dibuang supaya
        tabel embedding tidak didominasi token langka yang tidak pernah belajar.
        """
        counts = Counter(cls.tokenize(corpus_text))

        kept = [
            (word, count)
            for word, count in counts.items()
            if count >= min_freq and not _NUMERIC_RE.match(word)
        ]
        # Urutkan berdasarkan frekuensi (desc), lalu alfabetis agar deterministik
        kept.sort(key=lambda item: (-item[1], item[0]))
        limited = kept[:max_vocab]

        vocab = list(SPECIAL_TOKENS) + [word for word, _ in limited]
        return cls(vocab)

    def encode(self, text: str) -> list[int]:
        """Mengubah string teks menjadi daftar token ID (marker special ikut dikenali)."""
        ids: list[int] = []
        for part in _SPECIAL_SPLIT_RE.split(text):
            if part == SEP_TOKEN:
                ids.append(self.sep_id)
            elif part == EOS_TOKEN:
                ids.append(self.eos_id)
            elif part:
                ids.extend(self.stoi.get(w, self.unk_id) for w in self.tokenize(part))
        return ids

    def decode(self, ids: list[int], skip_special: bool = True) -> str:
        """Mengubah daftar token ID kembali menjadi teks yang rapi."""
        words: list[str] = []
        for raw_id in ids:
            idx = int(raw_id)
            word = self.itos.get(idx, UNK_TOKEN)
            if word in SPECIAL_TOKENS:
                if skip_special:
                    continue
                if word == SEP_TOKEN:
                    words.append("\n\n")
                continue
            words.append(word)

        text = " ".join(words)
        # Menghilangkan spasi sebelum tanda baca (sesuai kode dosen)
        text = re.sub(r"\s+([.,!?;:])", r"\1", text)
        return text.strip()

    def save(self, filepath: Path) -> None:
        """Menyimpan daftar vocabulary ke file JSON."""
        filepath.parent.mkdir(parents=True, exist_ok=True)
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump({"vocab": self.vocab}, f, ensure_ascii=False, indent=2)

    @classmethod
    def load(cls, filepath: Path) -> "WordTokenizer":
        """Memuat kembali tokenizer dari file vocab.json."""
        if not filepath.exists():
            raise FileNotFoundError(
                f"File vocabulary tidak ditemukan di {filepath}. "
                "Jalankan src/dataset/build_corpus.py terlebih dahulu."
            )
        with open(filepath, "r", encoding="utf-8") as f:
            data = json.load(f)
        return cls(data["vocab"])
