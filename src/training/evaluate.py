import math

import torch
import torch.nn.functional as F

from config.settings import EVAL_ITERS
from src.dataset.dataloader import CorpusDataLoader


def calculate_perplexity(loss: float) -> float:
    """Menghitung Perplexity dari nilai Cross-Entropy Loss (PPL = exp(loss))."""
    try:
        return round(math.exp(min(loss, 20.0)), 4)
    except OverflowError:
        return float("inf")


@torch.no_grad()
def estimate_loss(
    model: torch.nn.Module,
    dataloader: CorpusDataLoader,
    eval_iters: int = EVAL_ITERS,
    device: str | None = None,
) -> dict[str, float]:
    """Mengevaluasi rata-rata loss pada split train dan val tanpa menghitung gradien."""
    was_training = model.training
    model.eval()
    results = {}

    for split in ["train", "val"]:
        losses = []
        for _ in range(eval_iters):
            x, y = dataloader.get_batch(split)
            _, loss = model(x, y)
            losses.append(loss.item())
        results[split] = sum(losses) / len(losses)

    if was_training:
        model.train()
    return results


@torch.no_grad()
def estimate_topk_accuracy(
    model: torch.nn.Module,
    dataloader: CorpusDataLoader,
    eval_iters: int = EVAL_ITERS,
    ks: tuple[int, ...] = (1, 5),
) -> dict[str, float]:
    """
    Mengukur akurasi prediksi token (Top-1 & Top-5) pada split validasi.

    Metrik ini melengkapi Cross-Entropy Loss: loss tinggi bisa jadi karena
    ketidakpastian (bukan tebakan salah), sedangkan Top-1/Top-5 menunjukkan
    apakah model benar-benar bisa "mengarang kata selanjutnya".
    """
    was_training = model.training
    model.eval()

    max_k = max(ks)
    hits = {k: 0 for k in ks}
    total = 0

    for _ in range(eval_iters):
        x, y = dataloader.get_batch("val")
        logits, _ = model(x, y)

        # Top-k prediksi untuk setiap posisi token
        top_indices = logits.topk(max_k, dim=-1).indices
        for k in ks:
            match = (top_indices[:, :, :k] == y.unsqueeze(-1)).any(dim=-1)
            hits[k] += int(match.sum().item())
        total += y.numel()

    if was_training:
        model.train()

    return {f"top{k}_accuracy": round(hits[k] / max(total, 1), 4) for k in ks}
