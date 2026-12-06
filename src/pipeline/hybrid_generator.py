from pathlib import Path
import torch

from config.settings import (
    DEFAULT_MAX_NEW_TOKENS,
    DEFAULT_TEMPERATURE,
    DEFAULT_TOP_K,
    DEVICE,
    MODEL_CHECKPOINT_PATH,
    RETRIEVAL_TOP_K,
    TFIDF_INDEX_PATH,
    VOCAB_JSON_PATH,
)
from src.dataset.tokenizer import WordTokenizer
from src.model.minigpt import MiniGPT
from src.retrieval.searcher import TfidfRetriever


class UinsaHybridEngine:
    """
    Orkestrator utama UINSAGPT yang menggabungkan:
    1. TfidfRetriever (Modul 03 - pencarian dokumen & skor Cosine Similarity)
    2. MiniGPT (Modul 08 - Transformer Decoder-Only dari nol)
    """

    def __init__(
        self,
        checkpoint_path: Path = MODEL_CHECKPOINT_PATH,
        vocab_path: Path = VOCAB_JSON_PATH,
        tfidf_path: Path = TFIDF_INDEX_PATH,
        device: str = DEVICE,
    ):
        if not checkpoint_path.exists():
            raise FileNotFoundError(
                f"Checkpoint model tidak ditemukan di {checkpoint_path}. "
                "Jalankan src/training/train.py terlebih dahulu."
            )

        self.device = device
        self.tokenizer = WordTokenizer.load(vocab_path)
        self.retriever = TfidfRetriever(tfidf_path)

        # Muat bobot & konfigurasi model terlatih
        checkpoint = torch.load(checkpoint_path, map_location=device)
        cfg = checkpoint["config"]

        self.model = MiniGPT(
            vocab_size=cfg["vocab_size"],
            n_embd=cfg["n_embd"],
            n_head=cfg["n_head"],
            n_layer=cfg["n_layer"],
            block_size=cfg["block_size"],
            dropout=cfg["dropout"],
        ).to(device)

        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.model.eval()
        self.model_config = cfg
        self.best_val_loss = checkpoint.get("best_val_loss", None)

    def generate_response(
        self,
        user_prompt: str,
        mode: str = "hybrid",
        subdomain_filter: str = "Semua Subdomain",
        top_k_docs: int = RETRIEVAL_TOP_K,
        max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS,
        temperature: float = DEFAULT_TEMPERATURE,
        top_k_tokens: int = DEFAULT_TOP_K,
    ) -> dict:
        """
        Menghasilkan teks menggunakan mode 'hybrid' (TF-IDF + MiniGPT)
        atau 'pure_minigpt' (tanpa retrieval).
        """
        clean_prompt = user_prompt.strip()
        if not clean_prompt:
            return {
                "mode": mode,
                "user_prompt": user_prompt,
                "conditioned_prompt": "",
                "generated_continuation": "",
                "full_output": "",
                "references": [],
            }

        references = []
        if mode == "hybrid":
            references = self.retriever.search(
                query=clean_prompt,
                top_k=top_k_docs,
                subdomain_filter=subdomain_filter,
            )

        # Susun teks awal (prompt conditioning) dengan menjaga agar tidak melebihi block_size
        if mode == "hybrid" and references:
            context_snippets = " ".join(ref["snippet"] for ref in references)
            # Sisakan ruang sekitar 35% dari block_size untuk user_prompt
            max_context_words = max(20, int(self.model.block_size * 0.65))
            trimmed_context = " ".join(context_snippets.split()[:max_context_words])
            conditioned_text = f"{trimmed_context} {clean_prompt}"
        else:
            conditioned_text = clean_prompt

        encoded_ids = self.tokenizer.encode(conditioned_text)
        if not encoded_ids:
            encoded_ids = [self.tokenizer.stoi["<UNK>"]]

        context_tensor = torch.tensor([encoded_ids], dtype=torch.long, device=self.device)

        generated_tensor = self.model.generate(
            idx=context_tensor,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_k=top_k_tokens,
        )

        all_ids = generated_tensor[0].tolist()
        prompt_len = len(encoded_ids)

        full_output = self.tokenizer.decode(all_ids)
        generated_continuation = self.tokenizer.decode(all_ids[prompt_len:])

        return {
            "mode": mode,
            "user_prompt": clean_prompt,
            "conditioned_prompt": conditioned_text,
            "generated_continuation": generated_continuation,
            "full_output": full_output,
            "references": references,
        }