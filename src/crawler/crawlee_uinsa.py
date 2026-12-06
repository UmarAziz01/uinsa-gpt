import asyncio
import json
import sys
from pathlib import Path
from urllib.parse import urlparse

import requests
from crawlee.crawlers import BeautifulSoupCrawler, BeautifulSoupCrawlingContext

BASE_DIR = Path(__file__).resolve().parent.parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.append(str(BASE_DIR))

from config.settings import CRAWLEE_DIR, TARGET_DOMAIN, ensure_directories

OUTPUT_FILE = CRAWLEE_DIR / "output_crawlee_uinsa.jsonl"
SUBDOMAIN_FILE = CRAWLEE_DIR / "subdomains_crawlee.txt"


def discover_initial_subdomains(domain: str) -> list[str]:
    """Mencari daftar awal subdomain menggunakan public CT logs (crt.sh) via requests."""
    print(f"[*] Mencari subdomain awal untuk {domain} via crt.sh...")
    subdomains = {domain, f"www.{domain}"}
    try:
        resp = requests.get(f"https://crt.sh/?q=%.{domain}&output=json", timeout=15)
        if resp.status_code == 200:
            for entry in resp.json():
                names = entry.get("name_value", "").split("\n")
                for name in names:
                    name = name.strip().lower()
                    if name.endswith(domain) and "*" not in name:
                        subdomains.add(name)
    except Exception as e:
        print(f"[!] Gagal mengambil dari crt.sh: {e}")

    sorted_subs = sorted(subdomains)
    print(f"[+] Ditemukan {len(sorted_subs)} kandidat subdomain awal.")
    return sorted_subs


async def main() -> None:
    ensure_directories()
    initial_subdomains = discover_initial_subdomains(TARGET_DOMAIN)
    start_urls = [f"https://{sub}" for sub in initial_subdomains]
    active_subdomains = set()

    # Kosongkan file output sebelum mulai
    open(OUTPUT_FILE, "w", encoding="utf-8").close()

    crawler = BeautifulSoupCrawler(
        max_requests_per_crawl=500,  # Naikkan batas ini jika ingin crawl lebih banyak halaman
        max_request_retries=2,
    )

    @crawler.router.default_handler
    async def request_handler(context: BeautifulSoupCrawlingContext) -> None:
        url = context.request.url
        parsed = urlparse(url)
        domain = parsed.netloc.lower()

        if domain not in active_subdomains:
            active_subdomains.add(domain)
            context.log.info(f"[SUBDOMAIN AKTIF]: {domain}")

        soup = context.soup
        # Hapus tag yang tidak relevan untuk korpus MiniGPT & TF-IDF
        for tag in soup(["script", "style", "nav", "footer", "header"]):
            tag.decompose()

        title = soup.title.string.strip() if soup.title and soup.title.string else ""
        text_content = " ".join(soup.stripped_strings)

        if text_content:
            record = {
                "source": "crawlee",
                "subdomain": domain,
                "url": url,
                "title": title,
                "content": text_content,
            }
            with open(OUTPUT_FILE, "a", encoding="utf-8") as f:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")

        # Enqueue semua link yang masih dalam lingkup *.uinsa.ac.id
        await context.enqueue_links(
            strategy="same-domain",
            globs=[f"http*://*.{TARGET_DOMAIN}/**", f"http*://{TARGET_DOMAIN}/**"],
        )

    await crawler.run(start_urls)

    with open(SUBDOMAIN_FILE, "w", encoding="utf-8") as f:
        for sub in sorted(active_subdomains):
            f.write(sub + "\n")
    print(f"[Selesai] Total subdomain aktif ter-crawl: {len(active_subdomains)}")
    print(f"[Selesai] Output tersimpan di: {OUTPUT_FILE}")


if __name__ == "__main__":
    asyncio.run(main())