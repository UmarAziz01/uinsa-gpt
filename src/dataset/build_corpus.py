"""
Tahap 2 — Pembersihan data & pembentukan korpus.

Menghasilkan tiga artefak:
  1. documents.jsonl   : dokumen bersih (untuk indeks TF-IDF)
  2. uinsa_corpus.txt  : korpus pelatihan MiniGPT dalam format instruksi
                         ("Konteks / Pertanyaan / Jawaban") + teks mentah
  3. vocab.json        : kamus token dengan penyaringan frekuensi minimum

Format korpus sengaja dibuat sama dengan format prompt saat inferensi supaya
MiniGPT belajar tugas yang sama: menyelesaikan pertanyaan dari konteks.
"""

import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path
from urllib.parse import urldefrag, urlparse, urlunparse

import fitz  # PyMuPDF

BASE_DIR = Path(__file__).resolve().parent.parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.append(str(BASE_DIR))

from config.settings import (
    ANSWER_WORDS,
    CONTEXT_WORDS,
    CORPUS_TXT_PATH,
    CRAWLEE_DIR,
    DOCUMENTS_JSONL_PATH,
    MAX_QA_SAMPLES_PER_DOC,
    MAX_VOCAB_SIZE,
    MIN_DOC_LENGTH,
    MIN_TOKEN_FREQ,
    PDF_DIR,
    RAW_WORDS_PER_DOC,
    SCRAPY_DIR,
    VOCAB_JSON_PATH,
    ensure_directories,
)
from src.dataset.tokenizer import EOS_TOKEN, SEP_TOKEN, WordTokenizer

CRAWLEE_JSONL = CRAWLEE_DIR / "output_crawlee_uinsa.jsonl"
SCRAPY_JSONL = SCRAPY_DIR / "output_scrapy_uinsa.jsonl"
PDF_MANIFEST = PDF_DIR / "pdf_manifest.jsonl"

# Frasa menu/footer/CTA yang selalu muncul di halaman UINSA
BOILERPLATE_PHRASES = {
    "langsung ke konten",
    "cari program studi berdasarkan minat belajar anda",
    "lihat detail program",
    "lihat program studi",
    "lihat detail",
    "selengkapnya",
    "baca selengkapnya",
    "lihat juga",
    "bagikan ke",
    "share this",
    "cari",
    "search",
    "menu",
    "beranda",
    "home",
    "login",
    "daftar",
    "sitemap",
    "peta situs",
    "hubungi kami",
    "follow kami",
    "ikuti kami",
    "kontak",
    "copyright",
    "semua hak cipta dilindungi",
    "privacy policy",
    "kebijakan privasi",
    "disclaimer",
    "cookies",
    "faq",
    "skip to main content",
    "toggle navigation",
    "skip navigation",
    "cari program studi berdasarkan minat belajar anda",
    "lihat data terpadu",
    "universitas islam negeri berkelas nasional dan internasional",
    "dosen profesional",
    "eksplorasi jenjang pendidikan",
    "uinsa dalam angka",
    "lihat program studi",
    "program magister",
    "program doktoral",
    "program sarjana",
    "program profesi",
    "pascasarjana",
    "statistik",
    "institutional",
}

# Kata umum yang tidak informatif untuk membuat pertanyaan otomatis
STOPWORDS = {
    "yang", "untuk", "pada", "dengan", "dari", "dan", "atau", "di", "ke", "dalam",
    "ini", "itu", "adalah", "akan", "telah", "oleh", "sebagai", "juga", "atau",
    "tidak", "bisa", "dapat", "sudah", "masih", "lebih", "sangat", "sebagai",
    "kepada", "agar", "bagi", "saat", "setelah", "sebelum", "karena", "namun",
    "tapi", "atau", "yaitu", "yakni", "hingga", "serta", "para", "yaitu", "usai",
    "the", "and", "for", "with", "from", "that", "this", "are", "was", "were",
    "yang", "uinsa", "uin", "sunan", "ampel", "surabaya", "serta", "atau",
}

_REPLACEMENT_CHAR = "�"


def canonical_url(url: str) -> str:
    """Menyamakan format URL untuk mencegah duplikasi lintas crawler."""
    if not url:
        return ""
    url, _ = urldefrag(url.strip())
    parsed = urlparse(url)
    host = parsed.netloc.split(":")[0].lower()
    path = parsed.path.rstrip("/") or "/"
    return urlunparse((parsed.scheme.lower(), host, path, "", parsed.query, ""))


def fix_mojibake(text: str) -> str:
    """
    Memperbaiki teks yang sempat ter-decode salah (contoh: "â€“" atau "\\ufffd").
    Hasil scraping PDF/web sering mengandung byte UTF-8 yang dibaca sebagai latin-1.
    """
    if _REPLACEMENT_CHAR not in text:
        return text
    for encoding in ("cp1252", "latin-1"):
        try:
            repaired = text.encode(encoding, errors="ignore").decode("utf-8", errors="ignore")
        except (UnicodeEncodeError, UnicodeDecodeError):
            continue
        if repaired.count(_REPLACEMENT_CHAR) < text.count(_REPLACEMENT_CHAR):
            return repaired
    return text


def clean_text(text: str) -> str:
    """Membersihkan whitespace berlebih dan karakter kontrol yang mengganggu."""
    if not text:
        return ""
    text = fix_mojibake(text)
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


def find_boilerplate_ngrams(
    docs: list[dict],
    n: int = 5,
    head_words: int = 200,
) -> tuple[set[str], int]:
    """
    Mendeteksi boilerplate berbasis n-gram.

    Hasil crawling tidak menyimpan batas paragraf (semua blok HTML disambung
    dengan spasi), sehingga boilerplate tidak bisa dideteksi per kalimat.
    Solusinya: n-gram yang muncul di banyak dokumen (mis. menu & footer situs)
    pasti template, bukan informasi akademik.
    """
    counter: Counter = Counter()
    for doc in docs:
        words = doc["content"].split()[:head_words]
        seen = set()
        for index in range(len(words) - n + 1):
            gram = " ".join(word.lower() for word in words[index : index + n])
            if gram not in seen:
                seen.add(gram)
                counter[gram] += 1

    threshold = max(10, int(0.02 * len(docs)))
    return {gram for gram, count in counter.items() if count >= threshold}, threshold


def strip_boilerplate_words(words: list[str], boilerplate: set[str], n: int = 5) -> list[str]:
    """Menghapus kemunculan n-gram boilerplate dari daftar kata sebuah dokumen."""
    if not boilerplate:
        return words

    kept: list[str] = []
    index = 0
    length = len(words)
    while index < length:
        if index + n <= length:
            gram = " ".join(word.lower() for word in words[index : index + n])
            if gram in boilerplate:
                index += n
                continue
        kept.append(words[index])
        index += 1
    return kept


def remove_boilerplate(docs: list[dict]) -> None:
    """
    Membersihkan menu, footer, dan CTA situs dari isi dokumen.

    Dua tahap:
      1. Penghapusan frasa chrome yang dikenal (dilakukan sebagai substring)
      2. Penghapusan n-gram yang muncul di >= ambang dokumen
    """
    # Tahap 1: frasa chrome UINSA
    for doc in docs:
        text = doc["content"]
        for phrase in BOILERPLATE_PHRASES:
            pattern = re.compile(r"\b" + re.escape(phrase) + r"\b", re.IGNORECASE)
            text = pattern.sub(" ", text)
        doc["content"] = re.sub(r"\s+", " ", text).strip()

    # Tahap 2: n-gram yang muncul di banyak dokumen
    boilerplate, threshold = find_boilerplate_ngrams(docs)
    print(f"    -> {len(boilerplate)} n-gram boilerplate terdeteksi "
          f"(ambang {threshold} dokumen)")

    for doc in docs:
        words = strip_boilerplate_words(doc["content"].split(), boilerplate)
        doc["content"] = re.sub(r"\s+", " ", " ".join(words)).strip()


def top_keywords(text: str, limit: int = 3) -> list[str]:
    """Mengambil kata kunci paling sering dari sebuah potongan teks."""
    counts = Counter(
        word for word in re.findall(r"[a-z]{4,}", text.lower()) if word not in STOPWORDS
    )
    return [word for word, _ in counts.most_common(limit)]


def build_questions(title: str, context_text: str, answer_text: str) -> list[str]:
    """
    Membuat pertanyaan otomatis yang varyanya nyata dan relevan dengan isi jawaban.

    Tiga jenis pertanyaan dipakai bergantian antar potongan dokumen:
      1. berbasis judul dokumen  -> "Informasi apa saja terkait {judul}?"
      2. berbasis kata kunci konteks -> "Apa yang perlu diketahui tentang {kunci} di UINSA?"
      3. berbasis kata kunci jawaban -> "Jelaskan mengenai {kunci} di UINSA?"

    Jenis (3) penting: kata kunci pertanyaan benar-benar muncul di dalam
    "Jawaban:", sehingga model belajar mengaitkan pertanyaan dengan isi jawaban
    (bukan sekadar menghasilkan prosa UINSA yang generik).
    """
    questions: list[str] = []

    topic = re.sub(r"\s*[-–|]\s*UINSA.*$", "", title, flags=re.IGNORECASE).strip()
    topic = re.sub(r"\s*[-–|]\s*UIN Sunan Ampel.*$", "", topic, flags=re.IGNORECASE).strip()
    if len(topic.split()) >= 2:
        questions.append(f"Informasi apa saja terkait {topic}?")

    context_keywords = top_keywords(context_text)
    if len(context_keywords) >= 2:
        joined = ", ".join(context_keywords[:-1]) + " dan " + context_keywords[-1]
        questions.append(f"Apa yang perlu diketahui tentang {joined} di UINSA?")

    answer_keywords = top_keywords(answer_text)
    if len(answer_keywords) >= 2:
        joined = ", ".join(answer_keywords[:-1]) + " dan " + answer_keywords[-1]
        questions.append(f"Jelaskan mengenai {joined} di UINSA?")

    return questions


def build_corpus_samples(doc: dict) -> list[str]:
    """
    Menyusun sampel latih untuk satu dokumen.

    - Sampel instruksi  : "Konteks: ... Pertanyaan: ... Jawaban: ..."
      (konteks & jawaban diambil dari potongan berbeda dokumen yang sama)
    - Sampel teks mentah : dokumen apa adanya untuk menjaga kelancaran bahasa
    """
    words = doc["content"].split()
    samples: list[str] = []

    fallback_question = doc["title"] or "Informasi UINSA"

    step = CONTEXT_WORDS + ANSWER_WORDS
    variant = 0
    for offset in range(0, len(words) - step + 1, step):
        if variant >= MAX_QA_SAMPLES_PER_DOC:
            break
        context = words[offset : offset + CONTEXT_WORDS]
        answer = words[offset + CONTEXT_WORDS : offset + step]
        if len(context) < CONTEXT_WORDS or len(answer) < ANSWER_WORDS:
            break

        chunk_questions = build_questions(
            doc["title"], " ".join(context), " ".join(answer)
        )
        if chunk_questions:
            question = chunk_questions[variant % len(chunk_questions)]
        else:
            question = fallback_question

        samples.append(
            f"{SEP_TOKEN}\n"
            f"Konteks: {' '.join(context)}\n"
            f"Pertanyaan: {question}\n"
            f"Jawaban: {' '.join(answer)}{EOS_TOKEN}"
        )
        variant += 1

    if len(words) >= 40:
        samples.append(f"{SEP_TOKEN}\n{' '.join(words[:RAW_WORDS_PER_DOC])}{EOS_TOKEN}")

    return samples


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

        unique_docs.append({
            "id": len(unique_docs),
            "source": rec.get("source", "web"),
            "subdomain": subdomain,
            "url": url,
            "title": title,
            "content": content,
        })

    print(f"[*] Menghapus boilerplate lintas dokumen dari {len(unique_docs)} dokumen...")
    remove_boilerplate(unique_docs)

    unique_docs = [d for d in unique_docs if len(d["content"]) >= MIN_DOC_LENGTH]
    for index, doc in enumerate(unique_docs):
        doc["id"] = index

    # 1. Simpan documents.jsonl untuk modul TF-IDF Retrieval
    with open(DOCUMENTS_JSONL_PATH, "w", encoding="utf-8") as f:
        for doc in unique_docs:
            f.write(json.dumps(doc, ensure_ascii=False) + "\n")

    # 2. Susun korpus pelatihan MiniGPT (format instruksi + teks mentah)
    corpus_samples = []
    for doc in unique_docs:
        corpus_samples.extend(build_corpus_samples(doc))
    full_corpus_text = "\n".join(corpus_samples)

    with open(CORPUS_TXT_PATH, "w", encoding="utf-8") as f:
        f.write(full_corpus_text)

    # 3. Bangun dan simpan kosakata (vocab.json) dengan penyaringan frekuensi
    tokenizer = WordTokenizer.build_from_text(
        full_corpus_text,
        min_freq=MIN_TOKEN_FREQ,
        max_vocab=MAX_VOCAB_SIZE,
    )
    tokenizer.save(VOCAB_JSON_PATH)

    total_tokens = len(tokenizer.encode(full_corpus_text))
    print("\n================ RINGKASAN PRE-PROCESSING ================")
    print(f"Total dokumen mentah   : {len(raw_records)}")
    print(f"Total dokumen unik     : {len(unique_docs)} -> {DOCUMENTS_JSONL_PATH}")
    print(f"Jumlah sampel korpus   : {len(corpus_samples)}")
    print(f"Total token korpus     : {total_tokens:,}")
    print(f"Total karakter korpus  : {len(full_corpus_text):,} -> {CORPUS_TXT_PATH}")
    print(f"Ukuran kosakata (vocab): {tokenizer.vocab_size:,} token -> {VOCAB_JSON_PATH}")
    print("==========================================================")


if __name__ == "__main__":
    build_corpus()
