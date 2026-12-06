import json
import re
from pathlib import Path


class WordTokenizer:
    """
    Word-level tokenizer berbasis reguler expression sesuai notebook MiniGPT dosen.
    Mendukung penyimpanan dan pemuatan kamus vocabulary (stoi & itos) ke JSON.
    """

    def __init__(self, vocab: list[str]):
        self.vocab = vocab
        self.vocab_size = len(vocab)
        self.stoi = {word: i for i, word in enumerate(vocab)}
        self.itos = {i: word for i, word in enumerate(vocab)}

    @staticmethod
    def tokenize(text: str) -> list[str]:
        """Memecah teks menjadi token kata dan tanda baca (huruf kecil)."""
        return re.findall(r"\w+|[^\w\s]", text.lower())

    @classmethod
    def build_from_text(cls, corpus_text: str) -> "WordTokenizer":
        """Membangun vocabulary unik dari teks korpus dengan <UNK> di indeks 0."""
        tokens = cls.tokenize(corpus_text)
        vocab = ["<UNK>"] + sorted(set(tokens))
        return cls(vocab)

    def encode(self, text: str) -> list[int]:
        """Mengubah string teks menjadi daftar token ID."""
        words = self.tokenize(text)
        unk_id = self.stoi["<UNK>"]
        return [self.stoi.get(word, unk_id) for word in words]

    def decode(self, ids: list[int]) -> str:
        """Mengubah daftar token ID kembali menjadi teks yang rapi."""
        words = [self.itos.get(int(i), "<UNK>") for i in ids]
        text = " ".join(words)
        # Menghilangkan spasi sebelum tanda baca (sesuai kode dosen)
        text = re.sub(r"\s+([.,!?;:])", r"\1", text)
        return text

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