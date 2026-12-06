import math
import torch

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
) -> dict[str, float]:
    """Mengevaluasi rata-rata loss pada split train dan val tanpa menghitung gradien."""
    model.eval()
    results = {}

    for split in ["train", "val"]:
        losses = []
        for _ in range(eval_iters):
            x, y = dataloader.get_batch(split)
            _, loss = model(x, y)
            losses.append(loss.item())
        results[split] = sum(losses) / len(losses)

    model.train()
    return results