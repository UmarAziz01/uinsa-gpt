import sys
import time
from collections import deque
from pathlib import Path
from urllib import robotparser
from urllib.parse import parse_qsl, urlencode, urldefrag, urljoin, urlparse, urlunparse

import requests
from bs4 import BeautifulSoup

# Pastikan root proyek terbaca saat dijalankan langsung
BASE_DIR = Path(__file__).resolve().parent.parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.append(str(BASE_DIR))

from config.settings import (
    BFS_DIR,
    START_URL,
    TARGET_DOMAIN,
    USER_AGENT,
    ensure_directories,
)

# ===================== KONFIGURASI =====================
OUTPUT_WEB = BFS_DIR / "daftar_url_web.txt"
OUTPUT_PDF = BFS_DIR / "daftar_url_pdf.txt"
DELAY_SECONDS = 1.5
TIMEOUT = 15
MAX_PAGES = 1000000000000
HEADERS = {"User-Agent": USER_AGENT}

JUNK_PATH_KEYWORDS = [
    "/tag/", "/author/", "/page/", "/wp-admin", "/wp-login", "/wp-json",
    "/feed", "login", "logout", "/sso", "/xmlrpc", "/cart", "/search",
]
JUNK_QUERY_KEYS = {"share", "replytocom", "amp", "print"}
SKIP_EXTENSIONS = (
    ".jpg", ".jpeg", ".png", ".gif", ".webp", ".svg", ".ico", ".css", ".js",
    ".zip", ".rar", ".mp3", ".mp4", ".doc", ".docx", ".xls", ".xlsx", ".ppt", ".pptx",
)

web_urls = set()
pdf_urls = set()
_robots = {}


def normalize(url: str):
    """Hapus fragment (#), buang parameter sampah, dan samakan trailing slash."""
    url, _ = urldefrag(url)
    p = urlparse(url)
    if p.scheme not in ("http", "https") or not p.netloc:
        return None
    query = [
        (k, v)
        for k, v in parse_qsl(p.query, keep_blank_values=True)
        if k.lower() not in JUNK_QUERY_KEYS
    ]
    path = p.path.rstrip("/") or "/"
    return urlunparse((p.scheme, p.netloc.lower(), path, "", urlencode(query), ""))


def in_scope(url: str) -> bool:
    host = urlparse(url).netloc.split(":")[0]
    return host == TARGET_DOMAIN or host.endswith("." + TARGET_DOMAIN)


def is_junk(url: str) -> bool:
    path = urlparse(url).path.lower()
    if path.endswith(SKIP_EXTENSIONS):
        return True
    return any(keyword in path for keyword in JUNK_PATH_KEYWORDS)


def robots_ok(url: str) -> bool:
    """Cek robots.txt per host. Jika robots.txt tidak bisa diambil, dianggap boleh."""
    p = urlparse(url)
    base = f"{p.scheme}://{p.netloc}"
    if base not in _robots:
        rp = None
        try:
            r = requests.get(base + "/robots.txt", headers=HEADERS, timeout=TIMEOUT)
            if r.status_code == 200:
                rp = robotparser.RobotFileParser()
                rp.parse(r.text.splitlines())
        except requests.RequestException:
            rp = None
        _robots[base] = rp
    rp = _robots[base]
    return rp is None or rp.can_fetch(USER_AGENT, url)


def crawl():
    session = requests.Session()
    session.headers.update(HEADERS)

    queue = deque([START_URL])
    visited = {START_URL}
    requests_done = 0

    while queue and requests_done < MAX_PAGES:
        url = queue.popleft()

        if not robots_ok(url):
            print(f"[ROBOTS] dilewati: {url}")
            continue

        try:
            resp = session.get(url, timeout=TIMEOUT, allow_redirects=True)
        except requests.RequestException as e:
            print(f"[ERROR] {url}: {e}")
            time.sleep(DELAY_SECONDS)
            continue

        requests_done += 1
        time.sleep(DELAY_SECONDS)

        final_url = normalize(resp.url)
        if resp.status_code != 200 or not final_url or not in_scope(final_url):
            continue

        ctype = resp.headers.get("Content-Type", "").lower()

        if "application/pdf" in ctype or final_url.lower().endswith(".pdf"):
            pdf_urls.add(final_url)
            print(f"[PDF] {final_url}")
            continue

        if "text/html" not in ctype:
            continue

        web_urls.add(final_url)
        print(f"[WEB {len(web_urls)}] {final_url}")

        soup = BeautifulSoup(resp.text, "html.parser")
        for a in soup.find_all("a", href=True):
            link = normalize(urljoin(final_url, a["href"]))
            if not link or not in_scope(link):
                continue
            if link.lower().endswith(".pdf"):
                pdf_urls.add(link)
                continue
            if link in visited or is_junk(link):
                continue
            visited.add(link)
            queue.append(link)

    print(f"\nSelesai. Total request: {requests_done}, antrian tersisa: {len(queue)}")


def save():
    ensure_directories()
    with open(OUTPUT_WEB, "w", encoding="utf-8") as f:
        if web_urls:
            f.write("\n".join(sorted(web_urls)) + "\n")
    with open(OUTPUT_PDF, "w", encoding="utf-8") as f:
        if pdf_urls:
            f.write("\n".join(sorted(pdf_urls)) + "\n")
    print(f"Halaman web: {len(web_urls)} -> {OUTPUT_WEB}")
    print(f"Dokumen PDF: {len(pdf_urls)} -> {OUTPUT_PDF}")


if __name__ == "__main__":
    try:
        crawl()
    except KeyboardInterrupt:
        print("\nDihentikan manual, menyimpan hasil sementara...")
    finally:
        save()