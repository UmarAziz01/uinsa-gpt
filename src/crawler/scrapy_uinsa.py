import sys
from pathlib import Path
from urllib.parse import urlparse

import scrapy
from scrapy.crawler import CrawlerProcess
from scrapy.linkextractors import LinkExtractor

BASE_DIR = Path(__file__).resolve().parent.parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.append(str(BASE_DIR))

from config.settings import (
    SCRAPY_DIR,
    START_URL,
    TARGET_DOMAIN,
    USER_AGENT,
    ensure_directories,
)

OUTPUT_JSONL = SCRAPY_DIR / "output_scrapy_uinsa.jsonl"
SUBDOMAIN_FILE = SCRAPY_DIR / "subdomains_scrapy.txt"


class UinsaSpider(scrapy.Spider):
    name = "uinsa_spider"
    allowed_domains = [TARGET_DOMAIN]
    start_urls = [START_URL]

    custom_settings = {
        "USER_AGENT": USER_AGENT,
        "ROBOTSTXT_OBEY": True,
        "CONCURRENT_REQUESTS": 16,
        "DOWNLOAD_DELAY": 0.5,
        "DEPTH_LIMIT": 4,  # Ubah atau hapus jika ingin full depth
        "FEEDS": {
            str(OUTPUT_JSONL): {"format": "jsonlines", "overwrite": True},
        },
        "LOG_LEVEL": "INFO",
    }

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.discovered_subdomains = set()
        self.link_extractor = LinkExtractor(allow_domains=self.allowed_domains)

    def parse(self, response):
        # Cek & catat subdomain baru (hapus port :443 jika ada)
        domain = urlparse(response.url).netloc.split(":")[0].lower()
        if domain not in self.discovered_subdomains:
            self.discovered_subdomains.add(domain)
            self.logger.info(f"[SUBDOMAIN DITEMUKAN]: {domain}")

        # Ekstrak teks bersih untuk dataset UINSAGPT
        title = response.css("title::text").get(default="").strip()
        paragraphs = response.css("p::text, h1::text, h2::text, h3::text, li::text").getall()
        clean_text = " ".join([p.strip() for p in paragraphs if p.strip()])

        if clean_text:
            yield {
                "source": "scrapy",
                "subdomain": domain,
                "url": response.url,
                "title": title,
                "content": clean_text,
            }

        # Telusuri semua tautan internal & subdomain
        for link in self.link_extractor.extract_links(response):
            yield scrapy.Request(url=link.url, callback=self.parse)

    def closed(self, reason):
        with open(SUBDOMAIN_FILE, "w", encoding="utf-8") as f:
            for sub in sorted(self.discovered_subdomains):
                f.write(sub + "\n")
        self.logger.info(f"Total subdomain ditemukan: {len(self.discovered_subdomains)}")
        self.logger.info(f"Output JSONL tersimpan di: {OUTPUT_JSONL}")


if __name__ == "__main__":
    ensure_directories()
    process = CrawlerProcess()
    process.crawl(UinsaSpider)
    process.start()