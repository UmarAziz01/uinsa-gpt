import csv
import sys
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
    LEARNING_RATE,
    MAX_ITERS,
    MODEL_CHECKPOINT_PATH,
    N_EMBD,
    N_HEAD,
    N_LAYER,
    SEED,
    TRAINING_HISTORY_PATH,
    WEIGHT_DECAY,
    ensure_directories,
)
from src.dataset.dataloader import CorpusDataLoader
from src.model.minigpt import MiniGPT
from src.training.evaluate import calculate_perplexity, estimate_loss


def train():
    ensure_directories()
    torch.manual_seed(SEED)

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
    )

    best_val_loss = float("inf")
    history_rows = []

    model.train()
    print(f"[*] Memulai pre-training selama {MAX_ITERS} iterasi...\n")

    for iteration in range(MAX_ITERS):
        # Evaluasi berkala
        if iteration % EVAL_INTERVAL == 0 or iteration == MAX_ITERS - 1:
            losses = estimate_loss(model, dataloader)
            train_loss = losses["train"]
            val_loss = losses["val"]
            train_ppl = calculate_perplexity(train_loss)
            val_ppl = calculate_perplexity(val_loss)

            print(
                f"Iterasi {iteration:4d}/{MAX_ITERS} | "
                f"Train Loss: {train_loss:.4f} (PPL: {train_ppl:.2f}) | "
                f"Val Loss: {val_loss:.4f} (PPL: {val_ppl:.2f})"
            )

            history_rows.append({
                "iteration": iteration,
                "train_loss": round(train_loss, 4),
                "val_loss": round(val_loss, 4),
                "train_perplexity": train_ppl,
                "val_perplexity": val_ppl,
            })

            # Simpan checkpoint terbaik berdasarkan validation loss terendah
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                checkpoint_payload = {
                    "model_state_dict": model.state_dict(),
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
                }
                torch.save(checkpoint_payload, MODEL_CHECKPOINT_PATH)

        # Forward pass & backpropagation
        x, y = dataloader.get_batch("train")
        _, loss = model(x, y)

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

    # Simpan riwayat pelatihan ke CSV untuk visualisasi di Streamlit
    with open(TRAINING_HISTORY_PATH, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["iteration", "train_loss", "val_loss", "train_perplexity", "val_perplexity"],
        )
        writer.writeheader()
        writer.writerows(history_rows)

    print("\n================ PELATIHAN SELESAI ================")
    print(f"Best Validation Loss : {best_val_loss:.4f}")
    print(f"Checkpoint tersimpan : {MODEL_CHECKPOINT_PATH}")
    print(f"Riwayat training     : {TRAINING_HISTORY_PATH}")
    print("===================================================")


if __name__ == "__main__":
    train()