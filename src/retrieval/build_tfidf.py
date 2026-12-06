import json
import pickle
import sys
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer

BASE_DIR = Path(__file__).resolve().parent.parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.append(str(BASE_DIR))

from config.settings import (
    DOCUMENTS_JSONL_PATH,
    TFIDF_INDEX_PATH,
    TFIDF_MAX_FEATURES,
    TFIDF_NGRAM_RANGE,
    ensure_directories,
)


def load_documents(filepath: Path) -> list[dict]:
    """Memuat seluruh dokumen terproses dari documents.jsonl."""
    if not filepath.exists():
        raise FileNotFoundError(
            f"File {filepath} tidak ditemukan. "
            "Jalankan src/dataset/build_corpus.py terlebih dahulu."
        )

    documents = []
    with open(filepath, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                documents.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return documents


def build_tfidf_index():
    ensure_directories()
    documents = load_documents(DOCUMENTS_JSONL_PATH)

    if not documents:
        print("[!] Tidak ada dokumen di documents.jsonl untuk diindeks.")
        return

    print(f"[*] Membangun matriks TF-IDF dari {len(documents)} dokumen...")

    # Gabungkan judul dan konten agar kata kunci pada judul ikut terbobot
    corpus_texts = [
        f"{doc.get('title', '')} {doc.get('content', '')}".strip()
        for doc in documents
    ]

    vectorizer = TfidfVectorizer(
        lowercase=True,
        max_features=TFIDF_MAX_FEATURES,
        ngram_range=TFIDF_NGRAM_RANGE,
        sublinear_tf=True,  # Menggunakan 1 + log(tf) agar kata berulang tidak mendominasi
    )

    tfidf_matrix = vectorizer.fit_transform(corpus_texts)

    index_payload = {
        "vectorizer": vectorizer,
        "tfidf_matrix": tfidf_matrix,
        "documents": documents,
    }

    with open(TFIDF_INDEX_PATH, "wb") as f:
        pickle.dump(index_payload, f)

    print("\n================ RINGKASAN TF-IDF INDEX ================")
    print(f"Jumlah dokumen terindeks : {tfidf_matrix.shape[0]:,}")
    print(f"Jumlah fitur (vocab/ngram): {tfidf_matrix.shape[1]:,}")
    print(f"Lokasi file indeks       : {TFIDF_INDEX_PATH}")
    print("========================================================")


if __name__ == "__main__":
    build_tfidf_index()