from pathlib import Path

import re

import torch

from config.settings import (
    DEFAULT_MAX_NEW_TOKENS,
    DEFAULT_REPETITION_PENALTY,
    DEFAULT_TEMPERATURE,
    DEFAULT_TOP_K,
    DEFAULT_TOP_P,
    DEVICE,
    MIN_GENERATION_CONFIDENCE,
    MODEL_CHECKPOINT_PATH,
    RETRIEVAL_TOP_K,
    TFIDF_INDEX_PATH,
    VOCAB_JSON_PATH,
)
from src.dataset.tokenizer import WordTokenizer
from src.model.minigpt import MiniGPT
from src.retrieval.searcher import TfidfRetriever

# Kata umum yang tidak membawa informasi (untuk assessing kualitas keluaran model)
STOPWORDS = {
    "yang", "untuk", "pada", "dengan", "dari", "dan", "atau", "dalam", "ini",
    "itu", "adalah", "akan", "telah", "oleh", "sebagai", "juga", "tidak",
    "bisa", "dapat", "sudah", "masih", "lebih", "sangat", "kepada", "agar",
    "bagi", "saat", "setelah", "sebelum", "karena", "namun", "tapi", "yaitu",
    "yakni", "hingga", "serta", "para", "usai", "ke", "di", "the", "and",
    "for", "with", "from", "that", "this", "are", "was", "were", "akan",
    "jawabannya", "jawaban", "konteks", "pertanyaan", "informasi",
    # kata tanya (tidak boleh dipakai sebagai penanda topik)
    "kapan", "dimana", "bagaimana", "mengapa", "apakah", "beserta", "jelaskan",
    "sebutkan", "tolong", "mohon", "boleh", "seorang", "kalian", "anda",
}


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
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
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

    def _build_prompt_ids(self, question: str, context: str) -> list[int]:
        """
        Menyusun token ID prompt dengan format yang PERSIS sama seperti format
        sampel pelatihan ("Konteks / Pertanyaan / Jawaban") agar model berada
        pada distribusi yang sama dengan saat training.
        """
        tokenizer = self.tokenizer

        question_ids = tokenizer.encode(f"Pertanyaan: {question}")
        tail_ids = tokenizer.encode("Jawaban:")
        context_ids = tokenizer.encode(f"Konteks: {context}") if context else []

        # Sisakan ruang agar seluruh prompt muat di block_size
        budget = self.model.block_size - len(question_ids) - len(tail_ids) - 4
        if len(context_ids) > budget:
            context_ids = context_ids[:budget]

        return [tokenizer.sep_id] + context_ids + question_ids + tail_ids

    @staticmethod
    def _is_degenerate(text: str) -> bool:
        """Deteksi output yang mengulang-ulang kata yang sama (gegara dekoder)."""
        words = [w for w in text.lower().split() if len(w) > 2]
        if len(words) < 12:
            return False
        return len(set(words)) / len(words) < 0.25

    @staticmethod
    def _question_terms(question: str) -> set[str]:
        """Kata kunci konten dari pertanyaan pengguna."""
        return {
            word for word in re.findall(r"[a-z]{4,}", question.lower())
            if word not in STOPWORDS
        }

    @classmethod
    def _is_off_topic(cls, question: str, answer: str) -> bool:
        """
        True bila jawaban tidak menyentuh sama sekali topik yang ditanyakan.

        Ini penting karena model MiniGPT cenderung menghasilkan prosa UINSA yang
        lancar namun generik; jawaban seperti itu lebih baik digantikan kalimat
        jawaban yang benar-benar diambil dari dokumen hasil retrieval.
        """
        terms = cls._question_terms(question)
        if not terms:
            return False
        answer_words = set(re.findall(r"[a-z]{4,}", answer.lower()))
        return not (terms & answer_words)

    @staticmethod
    def _content_ratio(text: str) -> float:
        """
        Rasio kata bermakna (bukan kata kerja umum/simbol) terhadap seluruh kata.

        Generasi yang isinya sampangan ("dan ( ) dengan ini") punya rasio rendah,
        sedangkan jawaban yang menyalin kalimat sumber punya rasio tinggi.
        """
        words = [w.strip(".,!?;:()[]{}\"'").lower() for w in text.split()]
        words = [w for w in words if w]
        if not words:
            return 0.0
        meaningful = [
            w for w in words
            if len(w) >= 4 and w not in STOPWORDS and not w.isdigit()
        ]
        return len(meaningful) / len(words)

    def generate_response(
        self,
        user_prompt: str,
        mode: str = "hybrid",
        subdomain_filter: str = "Semua Subdomain",
        top_k_docs: int = RETRIEVAL_TOP_K,
        max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS,
        temperature: float = DEFAULT_TEMPERATURE,
        top_k_tokens: int = DEFAULT_TOP_K,
        top_p: float = DEFAULT_TOP_P,
        repetition_penalty: float = DEFAULT_REPETITION_PENALTY,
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
                "answer": "",
                "answer_source": "empty",
                "confidence": 0.0,
                "references": [],
            }

        references = []
        if mode == "hybrid":
            references = self.retriever.search(
                query=clean_prompt,
                top_k=top_k_docs,
                subdomain_filter=subdomain_filter,
            )

        context = " ".join(ref["snippet"] for ref in references) if references else ""
        prompt_ids = self._build_prompt_ids(clean_prompt, context)
        context_tensor = torch.tensor([prompt_ids], dtype=torch.long, device=self.device)

        generated_tensor, stats = self.model.generate(
            idx=context_tensor,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_k=top_k_tokens,
            top_p=top_p,
            repetition_penalty=repetition_penalty,
            eos_id=self.tokenizer.eos_id,
        )

        all_ids = generated_tensor[0].tolist()
        prompt_len = len(prompt_ids)

        generated_continuation = self.tokenizer.decode(all_ids[prompt_len:])
        full_output = self.tokenizer.decode(all_ids)
        confidence = float(stats.get("confidence", 0.0))

        # Jaring pengaman: jawaban diambil dari dokumen retrieval bila generasi
        # model tidak meyakinkan, terlalu pendek, isinya didominasi kata umum,
        # atau sama sekali tidak menyentuh topik yang ditanyakan.
        answer = generated_continuation.strip()
        answer_source = "model"

        too_short = len(answer.split()) < 8
        low_content = self._content_ratio(answer) < 0.40
        off_topic = self._is_off_topic(clean_prompt, answer)

        needs_fallback = (
            not answer
            or self._is_degenerate(answer)
            or too_short
            or low_content
            or off_topic
            or confidence < MIN_GENERATION_CONFIDENCE
        )
        if needs_fallback and references:
            fallback = references[0].get("answer") or references[0].get("snippet", "")
            if fallback.strip():
                answer = fallback.strip()
                answer_source = "retrieval"
        elif needs_fallback:
            answer_source = "model-low-confidence"

        return {
            "mode": mode,
            "user_prompt": clean_prompt,
            "conditioned_prompt": self.tokenizer.decode(prompt_ids),
            "generated_continuation": generated_continuation,
            "full_output": full_output,
            "answer": answer,
            "answer_source": answer_source,
            "confidence": round(confidence, 4),
            "content_ratio": round(self._content_ratio(answer), 4),
            "generated_tokens": stats.get("generated_tokens", 0),
            "stopped_by_eos": stats.get("stopped_by_eos", False),
            "references": references,
        }
