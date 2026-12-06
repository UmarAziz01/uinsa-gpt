from pathlib import Path
import torch

from config.settings import (
    BATCH_SIZE,
    BLOCK_SIZE,
    CORPUS_TXT_PATH,
    DEVICE,
    TRAIN_SPLIT_RATIO,
    VOCAB_JSON_PATH,
)
from src.dataset.tokenizer import WordTokenizer


class CorpusDataLoader:
    """
    Mengelola pemuatan tensor korpus, pemisahan train/validation (90:10),
    serta pengambilan batch acak (x, y) untuk pelatihan MiniGPT.
    """

    def __init__(
        self,
        corpus_path: Path = CORPUS_TXT_PATH,
        vocab_path: Path = VOCAB_JSON_PATH,
        block_size: int = BLOCK_SIZE,
        batch_size: int = BATCH_SIZE,
        train_ratio: float = TRAIN_SPLIT_RATIO,
        device: str = DEVICE,
    ):
        if not corpus_path.exists():
            raise FileNotFoundError(
                f"Korpus tidak ditemukan di {corpus_path}. "
                "Jalankan src/dataset/build_corpus.py terlebih dahulu."
            )

        self.tokenizer = WordTokenizer.load(vocab_path)
        self.block_size = block_size
        self.batch_size = batch_size
        self.device = device

        with open(corpus_path, "r", encoding="utf-8") as f:
            corpus_text = f.read()

        # Ubah korpus menjadi tensor 1D berisi token ID
        data = torch.tensor(self.tokenizer.encode(corpus_text), dtype=torch.long)

        # Split data 90% training dan 10% validation (sesuai notebook dosen)
        split_idx = int(train_ratio * len(data))
        self.train_data = data[:split_idx]
        self.val_data = data[split_idx:]

        if len(self.val_data) <= self.block_size + 1:
            raise ValueError(
                f"Data validasi terlalu kecil ({len(self.val_data)} token) untuk "
                f"block_size={self.block_size}. Tambahkan data crawling atau kecilkan BLOCK_SIZE."
            )

    def get_batch(self, split: str) -> tuple[torch.Tensor, torch.Tensor]:
        """Mengambil satu batch pasangan input (x) dan target geser kanan (y)."""
        source = self.train_data if split == "train" else self.val_data

        if len(source) <= self.block_size + 1:
            raise ValueError(
                f"Dataset {split} terlalu kecil. Jumlah token: {len(source)}, "
                f"block_size: {self.block_size}."
            )

        ix = torch.randint(len(source) - self.block_size - 1, (self.batch_size,))
        x = torch.stack([source[i : i + self.block_size] for i in ix])
        y = torch.stack([source[i + 1 : i + self.block_size + 1] for i in ix])

        return x.to(self.device), y.to(self.device)