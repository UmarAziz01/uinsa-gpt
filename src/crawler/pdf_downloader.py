import hashlib
import json
import sys
import time
from pathlib import Path
from urllib.parse import urlparse

import requests

BASE_DIR = Path(__file__).resolve().parent.parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.append(str(BASE_DIR))

from config.settings import (
    BFS_DIR,
    PDF_DIR,
    USER_AGENT,
    ensure_directories,
)

PDF_LIST_FILE = BFS_DIR / "daftar_url_pdf.txt"
PDF_MANIFEST_FILE = PDF_DIR / "pdf_manifest.jsonl"
HEADERS = {"User-Agent": USER_AGENT}
TIMEOUT = 25
DELAY_SECONDS = 1.0


def collect_pdf_urls() -> list[str]:
    """Membaca daftar URL PDF dari hasil BFS crawler."""
    if not PDF_LIST_FILE.exists():
        print(f"[!] File {PDF_LIST_FILE} tidak ditemukan. Jalankan bfs_crawler.py terlebih dahulu.")
        return []

    urls = set()
    with open(PDF_LIST_FILE, "r", encoding="utf-8") as f:
        for line in f:
            url = line.strip()
            if url.startswith(("http://", "https://")):
                urls.add(url)
    return sorted(urls)


def build_safe_filename(url: str) -> str:
    """Membuat nama file PDF yang aman dan unik menggunakan 10 karakter hash MD5."""
    parsed = urlparse(url)
    url_hash = hashlib.md5(url.encode("utf-8")).hexdigest()[:10]
    raw_name = Path(parsed.path).name or "dokumen.pdf"
    if not raw_name.lower().endswith(".pdf"):
        raw_name += ".pdf"
    # Bersihkan karakter aneh pada nama file
    safe_name = "".join(c if c.isalnum() or c in ("-", "_", ".") else "_" for c in raw_name)
    return f"{url_hash}_{safe_name[:80]}"


def download_pdfs():
    ensure_directories()
    urls = collect_pdf_urls()
    if not urls:
        return

    print(f"[*] Ditemukan {len(urls)} URL PDF untuk diunduh ke {PDF_DIR}...")
    session = requests.Session()
    session.headers.update(HEADERS)

    # Muat URL yang sudah pernah diunduh agar bisa resume jika terhenti
    downloaded_urls = set()
    if PDF_MANIFEST_FILE.exists():
        with open(PDF_MANIFEST_FILE, "r", encoding="utf-8") as f:
            for line in f:
                try:
                    record = json.loads(line)
                    downloaded_urls.add(record["url"])
                except json.JSONDecodeError:
                    continue

    success_count = 0
    for idx, url in enumerate(urls, start=1):
        if url in downloaded_urls:
            print(f"[{idx}/{len(urls)}] [SKIP - SUDAH ADA] {url}")
            continue

        filename = build_safe_filename(url)
        filepath = PDF_DIR / filename

        try:
            resp = session.get(url, timeout=TIMEOUT, stream=True)
            ctype = resp.headers.get("Content-Type", "").lower()

            if resp.status_code == 200 and ("pdf" in ctype or url.lower().endswith(".pdf")):
                with open(filepath, "wb") as f:
                    for chunk in resp.iter_content(chunk_size=8192):
                        if chunk:
                            f.write(chunk)

                # Catat ke manifest agar build_corpus.py tahu URL asli & subdomain PDF ini
                subdomain = urlparse(url).netloc.split(":")[0].lower()
                manifest_entry = {
                    "filename": filename,
                    "url": url,
                    "subdomain": subdomain,
                    "title": Path(urlparse(url).path).name or filename,
                }
                with open(PDF_MANIFEST_FILE, "a", encoding="utf-8") as mf:
                    mf.write(json.dumps(manifest_entry, ensure_ascii=False) + "\n")

                success_count += 1
                print(f"[{idx}/{len(urls)}] [OK] {filename}")
            else:
                print(f"[{idx}/{len(urls)}] [GAGAL HTTP {resp.status_code}] {url}")

        except requests.RequestException as e:
            print(f"[{idx}/{len(urls)}] [ERROR] {url}: {e}")

        time.sleep(DELAY_SECONDS)

    print(f"\n[Selesai] Berhasil mengunduh {success_count} dokumen PDF baru.")


if __name__ == "__main__":
    download_pdfs()