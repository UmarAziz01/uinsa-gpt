"""
Tahap 4 — Latih model MiniGPT (decoder-only Transformer) dari nol.

Perubahan utama dibanding versi awal:
  * Jadwal learning rate: warmup -> cosine decay
  * Gradient clipping
  * Mixed precision (AMP) agar muat pada GPU 2GB (Quadro P400)
  * Metrik Top-1 / Top-5 token accuracy
  * Checkpoint menyimpan optimizer state sehingga training bisa dilanjutkan
"""

import csv
import math
import sys
import time
from pathlib import Path

import torch

BASE_DIR = Path(__file__).resolve().parent.parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.append(str(BASE_DIR))

from config.settings import (
    BATCH_SIZE,
    BLOCK_SIZE,
    DEVICE,
    DROPOUT,
    EVAL_INTERVAL,
    EVAL_ITERS,
    GRAD_CLIP,
    LEARNING_RATE,
    MAX_ITERS,
    MIN_LEARNING_RATE,
    MODEL_CHECKPOINT_PATH,
    N_EMBD,
    N_HEAD,
    N_LAYER,
    SEED,
    TRAINING_HISTORY_PATH,
    USE_AMP,
    WARMUP_ITERS,
    WEIGHT_DECAY,
    ensure_directories,
)
from src.dataset.dataloader import CorpusDataLoader
from src.model.minigpt import MiniGPT
from src.training.evaluate import (
    calculate_perplexity,
    estimate_loss,
    estimate_topk_accuracy,
)


def lr_lambda(iteration: int) -> float:
    """Faktor learning rate: linear warmup lalu cosine decay."""
    if iteration < WARMUP_ITERS:
        return (iteration + 1) / max(1, WARMUP_ITERS)
    decay_span = max(1, MAX_ITERS - WARMUP_ITERS)
    progress = min(1.0, (iteration - WARMUP_ITERS) / decay_span)
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    floor = MIN_LEARNING_RATE / LEARNING_RATE
    return floor + (1.0 - floor) * cosine


def train():
    ensure_directories()
    torch.manual_seed(SEED)

    if DEVICE == "cuda":
        torch.cuda.manual_seed_all(SEED)
        print(f"[*] GPU: {torch.cuda.get_device_name(0)} "
              f"(VRAM {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB)")

    print(f"[*] Memuat dataset & vocabulary pada device: {DEVICE}...")
    dataloader = CorpusDataLoader(block_size=BLOCK_SIZE, batch_size=BATCH_SIZE, device=DEVICE)
    vocab_size = dataloader.tokenizer.vocab_size

    model = MiniGPT(
        vocab_size=vocab_size,
        n_embd=N_EMBD,
        n_head=N_HEAD,
        n_layer=N_LAYER,
        block_size=BLOCK_SIZE,
        dropout=DROPOUT,
    ).to(DEVICE)

    total_params = sum(p.numel() for p in model.parameters())
    print(f"[+] Model MiniGPT berhasil diinisialisasi | Total parameter: {total_params:,}")

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
        betas=(0.9, 0.95),
    )
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    amp_enabled = USE_AMP and DEVICE == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)
    if amp_enabled:
        print("[*] Mixed precision (FP16) aktif.")

    # Lanjutkan training dari checkpoint terakhir bila tersedia
    start_iteration = 0
    best_val_loss = float("inf")
    checkpoint: dict = {}
    if MODEL_CHECKPOINT_PATH.exists():
        checkpoint = torch.load(MODEL_CHECKPOINT_PATH, map_location=DEVICE, weights_only=False)
        if "optimizer_state_dict" in checkpoint:
            model.load_state_dict(checkpoint["model_state_dict"])
            optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
            scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
            best_val_loss = checkpoint.get("best_val_loss", float("inf"))
            start_iteration = checkpoint.get("iteration", -1) + 1
            print(f"[*] Melanjutkan training dari iterasi {start_iteration} "
                  f"(best val loss {best_val_loss:.4f})")

    history_rows = []
    if start_iteration > 0 and "history_rows" in checkpoint:
        # Lanjutkan riwayat dari checkpoint (bukan dari CSV, agar tidak tercampur
        # dengan riwayat model sebelumnya)
        history_rows = list(checkpoint["history_rows"])

    model.train()
    print(f"[*] Mulai pre-training {MAX_ITERS} iterasi (warmup {WARMUP_ITERS})...\n")
    started_at = time.time()

    for iteration in range(start_iteration, MAX_ITERS):
        # Evaluasi berkala
        if iteration % EVAL_INTERVAL == 0 or iteration == MAX_ITERS - 1:
            losses = estimate_loss(model, dataloader, eval_iters=EVAL_ITERS)
            train_loss = losses["train"]
            val_loss = losses["val"]
            train_ppl = calculate_perplexity(train_loss)
            val_ppl = calculate_perplexity(val_loss)
            accuracy = estimate_topk_accuracy(model, dataloader, eval_iters=max(10, EVAL_ITERS // 5))

            elapsed = time.time() - started_at
            print(
                f"Iterasi {iteration:6d}/{MAX_ITERS} | "
                f"LR {scheduler.get_last_lr()[0]:.2e} | "
                f"Train Loss {train_loss:.4f} (PPL {train_ppl:.1f}) | "
                f"Val Loss {val_loss:.4f} (PPL {val_ppl:.1f}) | "
                f"Top-1 {accuracy['top1_accuracy']:.3f} Top-5 {accuracy['top5_accuracy']:.3f} | "
                f"{elapsed / 60:.1f} menit"
            )

            history_rows.append({
                "iteration": iteration,
                "train_loss": round(train_loss, 4),
                "val_loss": round(val_loss, 4),
                "train_perplexity": train_ppl,
                "val_perplexity": val_ppl,
                "top1_accuracy": accuracy["top1_accuracy"],
                "top5_accuracy": accuracy["top5_accuracy"],
                "learning_rate": round(scheduler.get_last_lr()[0], 8),
            })

            # Simpan checkpoint terbaik berdasarkan validation loss terendah
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                torch.save(
                    {
                        "model_state_dict": model.state_dict(),
                        "optimizer_state_dict": optimizer.state_dict(),
                        "scheduler_state_dict": scheduler.state_dict(),
                        "config": {
                            "vocab_size": vocab_size,
                            "n_embd": N_EMBD,
                            "n_head": N_HEAD,
                            "n_layer": N_LAYER,
                            "block_size": BLOCK_SIZE,
                            "dropout": DROPOUT,
                        },
                        "best_val_loss": best_val_loss,
                        "iteration": iteration,
                        "history_rows": history_rows,
                    },
                    MODEL_CHECKPOINT_PATH,
                )

        # Forward pass & backpropagation
        x, y = dataloader.get_batch("train")

        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=amp_enabled):
            _, loss = model(x, y)

        optimizer.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()

    # Simpan riwayat pelatihan ke CSV untuk visualisasi di Streamlit
    with open(TRAINING_HISTORY_PATH, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "iteration", "train_loss", "val_loss", "train_perplexity",
                "val_perplexity", "top1_accuracy", "top5_accuracy", "learning_rate",
            ],
            extrasaction="ignore",
        )
        writer.writeheader()
        writer.writerows(history_rows)

    print("\n================ PELATIHAN SELESAI ================")
    print(f"Best Validation Loss : {best_val_loss:.4f}")
    print(f"Checkpoint tersimpan : {MODEL_CHECKPOINT_PATH}")
    print(f"Riwayat training     : {TRAINING_HISTORY_PATH}")
    print("==========================================================")


if __name__ == "__main__":
    train()
