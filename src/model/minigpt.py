import torch
import torch.nn as nn
import torch.nn.functional as F

from .layers import DecoderBlock


class MiniGPT(nn.Module):
    """
    Arsitektur Decoder-Only Transformer (MiniGPT) sesuai Modul 08 perkuliahan.
    """

    def __init__(
        self,
        vocab_size: int,
        n_embd: int,
        n_head: int,
        n_layer: int,
        block_size: int,
        dropout: float,
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.n_embd = n_embd
        self.n_head = n_head
        self.n_layer = n_layer
        self.block_size = block_size
        self.dropout_rate = dropout

        # Token embedding & Positional embedding
        self.token_embedding = nn.Embedding(vocab_size, n_embd)
        self.position_embedding = nn.Embedding(block_size, n_embd)

        # Susunan decoder blocks
        self.blocks = nn.Sequential(
            *[
                DecoderBlock(n_embd, n_head, block_size, dropout)
                for _ in range(n_layer)
            ]
        )

        self.final_norm = nn.LayerNorm(n_embd)
        self.lm_head = nn.Linear(n_embd, vocab_size)

    def forward(
        self, idx: torch.Tensor, targets: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        B, T = idx.shape

        # Embedding token dan posisi
        token_emb = self.token_embedding(idx)
        positions = torch.arange(T, device=idx.device)
        position_emb = self.position_embedding(positions)

        x = token_emb + position_emb

        # Memproses melalui tumpukan decoder blocks
        x = self.blocks(x)
        x = self.final_norm(x)

        # Logits untuk prediksi token berikutnya
        logits = self.lm_head(x)

        loss = None
        if targets is not None:
            B, T, C = logits.shape
            logits_flat = logits.view(B * T, C)
            targets_flat = targets.view(B * T)
            loss = F.cross_entropy(logits_flat, targets_flat)

        return logits, loss

    @torch.no_grad()
    def generate(
        self,
        idx: torch.Tensor,
        max_new_tokens: int,
        temperature: float = 0.8,
        top_k: int | None = None,
    ) -> torch.Tensor:
        """Menghasilkan token lanjutan secara autoregresif."""
        self.eval()
        for _ in range(max_new_tokens):
            # Membatasi konteks agar tidak melebihi block_size
            idx_cond = idx[:, -self.block_size :]

            logits, _ = self(idx_cond)
            # Mengambil prediksi pada langkah token terakhir
            logits = logits[:, -1, :]

            # Pengaturan temperature
            temp = max(temperature, 1e-5)
            logits = logits / temp

            # Pengembangan opsional: Top-K Filtering agar sampling lebih fokus
            if top_k is not None and top_k > 0:
                k = min(top_k, logits.size(-1))
                v, _ = torch.topk(logits, k)
                logits[logits < v[:, [-1]]] = float("-inf")

            probs = F.softmax(logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)
            idx = torch.cat((idx, next_token), dim=1)

        return idx