import hashlib
import json
import re
import sys
from pathlib import Path
from urllib.parse import urldefrag, urlparse, urlunparse

import fitz  # PyMuPDF

BASE_DIR = Path(__file__).resolve().parent.parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.append(str(BASE_DIR))

from config.settings import (
    CORPUS_TXT_PATH,
    CRAWLEE_DIR,
    DOCUMENTS_JSONL_PATH,
    MIN_DOC_LENGTH,
    PDF_DIR,
    SCRAPY_DIR,
    VOCAB_JSON_PATH,
    ensure_directories,
)
from src.dataset.tokenizer import WordTokenizer

CRAWLEE_JSONL = CRAWLEE_DIR / "output_crawlee_uinsa.jsonl"
SCRAPY_JSONL = SCRAPY_DIR / "output_scrapy_uinsa.jsonl"
PDF_MANIFEST = PDF_DIR / "pdf_manifest.jsonl"


def canonical_url(url: str) -> str:
    """Menyamakan format URL untuk mencegah duplikasi lintas crawler."""
    if not url:
        return ""
    url, _ = urldefrag(url.strip())
    parsed = urlparse(url)
    host = parsed.netloc.split(":")[0].lower()
    path = parsed.path.rstrip("/") or "/"
    return urlunparse((parsed.scheme.lower(), host, path, "", parsed.query, ""))


def clean_text(text: str) -> str:
    """Membersihkan whitespace berlebih dan karakter kontrol yang mengganggu."""
    if not text:
        return ""
    # Hilangkan karakter non-printable dan rapikan spasi/baris baru
    text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def load_jsonl_records(filepath: Path) -> list[dict]:
    """Membaca baris demi baris record dari file JSONL."""
    records = []
    if not filepath.exists():
        print(f"[INFO] File tidak ditemukan (dilewati): {filepath}")
        return records

    with open(filepath, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return records


def extract_pdf_documents() -> list[dict]:
    """Mengekstrak teks seluruh dokumen PDF di PDF_DIR menggunakan PyMuPDF."""
    pdf_docs = []
    if not PDF_DIR.exists():
        return pdf_docs

    # Baca manifest jika ada agar URL asli dan subdomain PDF tetap tercatat
    manifest_map = {}
    for entry in load_jsonl_records(PDF_MANIFEST):
        fname = entry.get("filename")
        if fname:
            manifest_map[fname] = entry

    pdf_files = sorted(PDF_DIR.glob("*.pdf"))
    print(f"[*] Mengekstrak teks dari {len(pdf_files)} file PDF...")

    for pdf_path in pdf_files:
        try:
            doc = fitz.open(pdf_path)
            pages_text = [page.get_text("text") for page in doc]
            doc.close()

            full_text = clean_text(" ".join(pages_text))
            if len(full_text) < MIN_DOC_LENGTH:
                continue

            meta = manifest_map.get(pdf_path.name, {})
            url = meta.get("url", f"file://pdfs/{pdf_path.name}")
            subdomain = meta.get("subdomain", "pdf.uinsa.ac.id")
            title = meta.get("title", pdf_path.stem)

            pdf_docs.append({
                "source": "pdf",
                "subdomain": subdomain,
                "url": url,
                "title": clean_text(title),
                "content": full_text,
            })
        except Exception as e:
            print(f"[!] Gagal membaca PDF {pdf_path.name}: {e}")

    return pdf_docs


def build_corpus():
    ensure_directories()

    raw_records = []
    raw_records.extend(load_jsonl_records(CRAWLEE_JSONL))
    raw_records.extend(load_jsonl_records(SCRAPY_JSONL))
    raw_records.extend(extract_pdf_documents())

    if not raw_records:
        print("[!] Tidak ada data mentah yang ditemukan. Jalankan crawler terlebih dahulu.")
        return

    seen_urls = set()
    seen_hashes = set()
    unique_docs = []
    corpus_blocks = []

    for rec in raw_records:
        url = canonical_url(rec.get("url", ""))
        title = clean_text(rec.get("title", ""))
        content = clean_text(rec.get("content", ""))

        if len(content) < MIN_DOC_LENGTH:
            continue

        # Deduplikasi berdasarkan URL dan hash isi konten
        content_hash = hashlib.md5(content.encode("utf-8")).hexdigest()
        if (url and url in seen_urls) or content_hash in seen_hashes:
            continue

        if url:
            seen_urls.add(url)
        seen_hashes.add(content_hash)

        subdomain = rec.get("subdomain", "").split(":")[0].lower()
        if not subdomain and url.startswith("http"):
            subdomain = urlparse(url).netloc.split(":")[0].lower()

        doc_entry = {
            "id": len(unique_docs),
            "source": rec.get("source", "web"),
            "subdomain": subdomain,
            "url": url,
            "title": title,
            "content": content,
        }
        unique_docs.append(doc_entry)

        # Gabungkan judul + konten sebagai blok paragraf dalam korpus MiniGPT
        block = f"{title}. {content}" if title else content
        corpus_blocks.append(block)

    # 1. Simpan documents.jsonl untuk modul TF-IDF Retrieval
    with open(DOCUMENTS_JSONL_PATH, "w", encoding="utf-8") as f:
        for doc in unique_docs:
            f.write(json.dumps(doc, ensure_ascii=False) + "\n")

    # 2. Simpan uinsa_corpus.txt untuk pelatihan MiniGPT
    full_corpus_text = "\n\n".join(corpus_blocks)
    with open(CORPUS_TXT_PATH, "w", encoding="utf-8") as f:
        f.write(full_corpus_text)

    # 3. Bangun dan simpan kosakata (vocab.json) sesuai logika notebook dosen
    tokenizer = WordTokenizer.build_from_text(full_corpus_text)
    tokenizer.save(VOCAB_JSON_PATH)

    print("\n================ RINGKASAN PRE-PROCESSING ================")
    print(f"Total dokumen mentah   : {len(raw_records)}")
    print(f"Total dokumen unik     : {len(unique_docs)} -> {DOCUMENTS_JSONL_PATH}")
    print(f"Total karakter korpus  : {len(full_corpus_text):,} -> {CORPUS_TXT_PATH}")
    print(f"Ukuran kosakata (vocab): {tokenizer.vocab_size:,} token -> {VOCAB_JSON_PATH}")
    print("==========================================================")


if __name__ == "__main__":
    build_corpus()