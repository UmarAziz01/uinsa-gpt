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

        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        """Inisialisasi bobot (standar GPT: normal 0.02, residual diskalakan 1/sqrt(2L))."""
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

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
        temperature: float = 0.7,
        top_k: int | None = None,
        top_p: float | None = None,
        repetition_penalty: float = 1.0,
        eos_id: int | None = None,
        use_amp: bool = True,
    ) -> tuple[torch.Tensor, dict]:
        """
        Menghasilkan token lanjutan secara autoregresif.

        Decoder: temperature, top-k, nucleus (top-p), repetition penalty, dan
        penghentian otomatis saat model memancarkan token <|eos|>.
        """
        was_training = self.training
        self.eval()

        device = idx.device
        amp_enabled = use_amp and device.type == "cuda"

        prompt_len = idx.shape[1]
        token_probs: list[float] = []
        stopped_by_eos = False

        for _ in range(max_new_tokens):
            # Membatasi konteks agar tidak melebihi block_size
            idx_cond = idx[:, -self.block_size :]

            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=amp_enabled):
                logits, _ = self(idx_cond)
            logits = logits[:, -1, :].float()

            # Penalti pengulangan token yang sudah muncul
            if repetition_penalty and repetition_penalty != 1.0:
                unique_ids = torch.unique(idx_cond)
                scores = logits[0, unique_ids]
                logits[0, unique_ids] = torch.where(
                    scores > 0, scores / repetition_penalty, scores * repetition_penalty
                )

            # Pengaturan temperature
            temp = max(temperature, 1e-5)
            logits = logits / temp

            # Top-K Filtering: hanya pertimbangkan k token dengan probabilitas tertinggi
            if top_k is not None and top_k > 0:
                k = min(top_k, logits.size(-1))
                v, _ = torch.topk(logits, k)
                logits[logits < v[:, [-1]]] = float("-inf")

            probs = F.softmax(logits, dim=-1)

            # Nucleus sampling (top-p): potong ekor distribusi kumulatif
            if top_p is not None and 0 < top_p < 1.0:
                sorted_probs, sorted_idx = torch.sort(probs, descending=True, dim=-1)
                cumulative = torch.cumsum(sorted_probs, dim=-1)
                remove = cumulative - sorted_probs > top_p
                sorted_probs[remove] = 0.0
                probs = torch.zeros_like(probs).scatter_(1, sorted_idx, sorted_probs)

            next_token = torch.multinomial(probs, num_samples=1)
            token_probs.append(float(probs[0, next_token[0, 0]].item()))
            idx = torch.cat((idx, next_token), dim=1)

            if eos_id is not None and int(next_token.item()) == eos_id:
                stopped_by_eos = True
                break

        if was_training:
            self.train()

        stats = {
            "confidence": sum(token_probs) / len(token_probs) if token_probs else 0.0,
            "generated_tokens": len(token_probs),
            "stopped_by_eos": stopped_by_eos,
            "prompt_length": prompt_len,
        }
        return idx, stats
