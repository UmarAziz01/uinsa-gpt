import torch
import torch.nn as nn
import torch.nn.functional as F


class CausalSelfAttention(nn.Module):
    """
    Multi-Head Causal Self-Attention (Modul 08).
    Menggunakan causal mask agar setiap token hanya dapat memperhatikan token sebelumnya.
    """

    def __init__(self, n_embd: int, n_head: int, block_size: int, dropout: float):
        super().__init__()
        assert n_embd % n_head == 0, "n_embd harus habis dibagi n_head"

        self.n_head = n_head
        self.head_size = n_embd // n_head

        self.key = nn.Linear(n_embd, n_embd, bias=False)
        self.query = nn.Linear(n_embd, n_embd, bias=False)
        self.value = nn.Linear(n_embd, n_embd, bias=False)

        self.proj = nn.Linear(n_embd, n_embd)
        self.dropout = nn.Dropout(dropout)

        # Causal mask segitiga bawah: mencegah model melihat token masa depan
        self.register_buffer(
            "mask",
            torch.tril(torch.ones(block_size, block_size)),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape

        # Membuat Query, Key, Value
        q = self.query(x)
        k = self.key(x)
        v = self.value(x)

        # Memisahkan menjadi beberapa attention head paralel
        q = q.view(B, T, self.n_head, self.head_size).transpose(1, 2)
        k = k.view(B, T, self.n_head, self.head_size).transpose(1, 2)
        v = v.view(B, T, self.n_head, self.head_size).transpose(1, 2)

        # Menghitung Scaled Dot-Product Attention score
        scores = (q @ k.transpose(-2, -1)) / (self.head_size ** 0.5)

        # Masking token masa depan dengan -inf
        scores = scores.masked_fill(
            self.mask[:T, :T] == 0,
            float("-inf"),
        )

        attention = F.softmax(scores, dim=-1)
        attention = self.dropout(attention)

        # Mengalikan bobot attention dengan Value
        out = attention @ v

        # Menggabungkan kembali seluruh attention head
        out = out.transpose(1, 2).contiguous().view(B, T, C)

        return self.dropout(self.proj(out))