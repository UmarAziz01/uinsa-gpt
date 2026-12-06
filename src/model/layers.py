import torch
import torch.nn as nn

from .attention import CausalSelfAttention


class FeedForward(nn.Module):
    """Position-wise Feed-Forward Network dengan ekspansi 4x dan aktivasi GELU."""

    def __init__(self, n_embd: int, dropout: float):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(n_embd, 4 * n_embd),
            nn.GELU(),
            nn.Linear(4 * n_embd, n_embd),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x)


class DecoderBlock(nn.Module):
    """Satu blok Transformer Decoder (Causal Self-Attention + FeedForward)."""

    def __init__(self, n_embd: int, n_head: int, block_size: int, dropout: float):
        super().__init__()
        self.ln1 = nn.LayerNorm(n_embd)
        self.ln2 = nn.LayerNorm(n_embd)
        self.attention = CausalSelfAttention(n_embd, n_head, block_size, dropout)
        self.feed_forward = FeedForward(n_embd, dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Residual connection pada attention
        x = x + self.attention(self.ln1(x))
        # Residual connection pada feed forward
        x = x + self.feed_forward(self.ln2(x))
        return x