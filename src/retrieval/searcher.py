import pickle
import re
from pathlib import Path

import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

from config.settings import (
    RETRIEVAL_TOP_K,
    SIMILARITY_THRESHOLD,
    TFIDF_INDEX_PATH,
)
from src.dataset.textutils import split_sentences


class TfidfRetriever:
    """
    Mesin pencarian dokumen berbasis TF-IDF + Cosine Similarity (Modul 03).
    Mengambil potongan konteks paling relevan untuk dikondisikan ke MiniGPT.
    """

    def __init__(self, index_path: Path = TFIDF_INDEX_PATH):
        if not index_path.exists():
            raise FileNotFoundError(
                f"Indeks TF-IDF tidak ditemukan di {index_path}. "
                "Jalankan src/retrieval/build_tfidf.py terlebih dahulu."
            )

        with open(index_path, "rb") as f:
            payload = pickle.load(f)

        self.vectorizer = payload["vectorizer"]
        self.tfidf_matrix = payload["tfidf_matrix"]
        self.documents: list[dict] = payload["documents"]
        self.available_subdomains: list[str] = sorted(
            {doc.get("subdomain", "") for doc in self.documents if doc.get("subdomain")}
        )

    @staticmethod
    def extract_best_snippet(content: str, query: str, max_words: int = 45) -> str:
        """
        Memilih potongan kalimat/jendela kata paling relevan dari dokumen panjang
        agar tidak menghabiskan jendela konteks (BLOCK_SIZE) milik MiniGPT.
        """
        words = content.split()
        if len(words) <= max_words:
            return content

        query_terms = set(re.findall(r"\w+", query.lower()))
        best_score = -1
        best_start = 0

        # Geser jendela per 15 kata untuk mencari bagian dengan kecocokan kata kunci terbanyak
        step = 15
        for start in range(0, len(words) - max_words + 1, step):
            window = words[start : start + max_words]
            score = sum(
                1 for w in window if re.sub(r"\W+", "", w.lower()) in query_terms
            )
            if score > best_score:
                best_score = score
                best_start = start

        return " ".join(words[best_start : best_start + max_words])

    @staticmethod
    def extract_answer_sentences(
        content: str,
        query: str,
        max_sentences: int = 3,
        max_words: int = 120,
    ) -> str:
        """
        Menyusun jawaban ekstraktif: kalimat-kalimat yang paling cocok dengan query.

        Dipakai sebagai jaring pengaman ketika generasi MiniGPT terlalu yakin
        tetapi isinya tidak nyambung dengan pertanyaan.
        """
        sentences = split_sentences(content)
        if not sentences:
            return ""

        query_terms = {w for w in re.findall(r"\w+", query.lower()) if len(w) > 2}
        scored = []
        for index, sentence in enumerate(sentences):
            words = re.findall(r"\w+", sentence.lower())
            if not words:
                continue
            hits = sum(1 for term in query_terms if term in words)
            if hits:
                scored.append((hits / len(words) ** 0.5, index))

        if not scored:
            return " ".join(sentences[:max_sentences])[:max_words * 6]

        scored.sort(reverse=True)
        chosen = sorted(index for _, index in scored[:max_sentences])

        answer = " ".join(sentences[index] for index in chosen)
        words = answer.split()
        if len(words) > max_words:
            answer = " ".join(words[:max_words])
        return answer

    def search(
        self,
        query: str,
        top_k: int = RETRIEVAL_TOP_K,
        subdomain_filter: str | None = None,
        min_score: float = SIMILARITY_THRESHOLD,
    ) -> list[dict]:
        """
        Mencari top-k dokumen paling mirip dengan query menggunakan Cosine Similarity.
        """
        if not query or not query.strip():
            return []

        query_vec = self.vectorizer.transform([query])
        scores = cosine_similarity(query_vec, self.tfidf_matrix).flatten()

        # Urutkan indeks dokumen dari skor similarity tertinggi ke terendah
        ranked_indices = np.argsort(scores)[::-1]

        results = []
        for idx in ranked_indices:
            score = float(scores[idx])
            if score < min_score:
                break

            doc = self.documents[idx]
            if subdomain_filter and subdomain_filter != "Semua Subdomain":
                if doc.get("subdomain", "") != subdomain_filter:
                    continue

            snippet = self.extract_best_snippet(doc.get("content", ""), query)
            answer = self.extract_answer_sentences(doc.get("content", ""), query)
            results.append({
                "id": doc.get("id"),
                "score": round(score, 4),
                "source": doc.get("source", "web"),
                "subdomain": doc.get("subdomain", ""),
                "url": doc.get("url", ""),
                "title": doc.get("title", ""),
                "snippet": snippet,
                "answer": answer,
            })

            if len(results) >= top_k:
                break

        return results
