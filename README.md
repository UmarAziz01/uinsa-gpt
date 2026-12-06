Proyek **UINSAGPT** (berbasis arsitektur *Retrieval-Augmented Generation* / RAG), yang mengintegrasikan skrip *crawling* (`requests`/BFS, `crawlee`, dan `scrapy`) yang sudah Anda miliki hingga ke tahap *preprocessing*, *vector database*, dan antarmuka pengguna dengan **Streamlit**.

## Struktur Folder Proyek `uinsagpt/`

```text
uinsagpt/
│
├── .env                          # Menyimpan API keys (OpenAI, Gemini, Qdrant/Pinecone, dll.)
├── .gitignore                    # Mengabaikan folder data/, vectordb/, .env, __pycache__/
├── requirements.txt              # Daftar pustaka (beautifulsoup4, scrapy, crawlee, langchain, streamlit, dll.)
├── README.md                     # Dokumentasi cara menjalankan setiap tahapan pipeline
│
├── config/
│   └── settings.py               # Konfigurasi terpusat (domain target, parameter chunking, model LLM/embedding)
│
├── data/                         # Penyimpanan data lokal (diabaikan di Git)
│   ├── 01_raw/                   # Hasil mentah dari proses crawling
│   │   ├── bfs/
│   │   │   ├── daftar_url_web.txt
│   │   │   └── daftar_url_pdf.txt
│   │   ├── crawlee/
│   │   │   ├── output_crawlee_uinsa.jsonl
│   │   │   └── subdomains_crawlee.txt
│   │   ├── scrapy/
│   │   │   ├── output_scrapy_uinsa.jsonl
│   │   │   └── subdomains_scrapy.txt
│   │   └── pdfs/                 # File PDF hasil unduhan dari daftar_url_pdf.txt
│   │
│   ├── 02_processed/             # Data hasil penggabungan, pembersihan, dan ekstraksi PDF
│   │   ├── merged_corpus.jsonl   # Gabungan unik (deduplicated) dari BFS, Crawlee, Scrapy, & PDF
│   │   └── chunks.jsonl          # Teks yang sudah dipotong (chunked) beserta metadata URL & subdomain
│   │
│   └── 03_vectordb/              # Penyimpanan lokal Vector Store (misal: ChromaDB / FAISS)
│       └── chroma_uinsa/
│
├── src/                          # Kode sumber utama (modular pipeline)
│   ├── __init__.py
│   │
│   ├── crawler/                  # Tahap 1: Pengumpulan Data (Data Ingestion)
│   │   ├── __init__.py
│   │   ├── bfs_crawler.py        # Skrip requests + BeautifulSoup (milik Anda)
│   │   ├── crawlee_uinsa.py      # Skrip Crawlee + crt.sh (milik Anda)
│   │   ├── scrapy_uinsa.py       # Skrip Scrapy Spider (milik Anda)
│   │   └── pdf_downloader.py     # Mengunduh file PDF berdasarkan daftar_url_pdf.txt
│   │
│   ├── processing/               # Tahap 2: Pembersihan & Chunking
│   │   ├── __init__.py
│   │   ├── pdf_extractor.py      # Ekstraksi teks dari PDF (PyMuPDF / pdfplumber)
│   │   ├── cleaner_merger.py     # Deduplikasi URL, normalisasi teks, gabung JSONL + PDF
│   │   └── chunker.py            # Pemotongan teks (RecursiveCharacterTextSplitter) + metadata
│   │
│   ├── indexing/                 # Tahap 3: Embedding & Vector Database
│   │   ├── __init__.py
│   │   └── build_index.py        # Mengubah chunks.jsonl menjadi vektor dan simpan ke Chroma/FAISS
│   │
│   └── rag/                      # Tahap 4: Mesin Pencarian & Generasi Jawaban
│       ├── __init__.py
│       ├── retriever.py          # Mencari top-k dokumen relevan (bisa filter per subdomain)
│       ├── prompts.py            # System prompt khusus asisten kampus UINSA (anti-halusinasi)
│       └── chain.py              # Orkestrasi konteks + riwayat chat + panggilan LLM
│
├── app/                          # Tahap 5: Antarmuka Pengguna (Streamlit)
│   ├── main.py                   # Entry point utama aplikasi web Streamlit
│   ├── components/
│   │   ├── sidebar.py            # Filter subdomain (misal: pmb, digilib, akademik), tombol reset chat
│   │   └── chat_ui.py            # Tampilan gelembung chat & rendering sitasi/sumber URL UINSA
│   └── assets/
│       └── logo_uinsa.png        # Aset visual/logo aplikasi
│
├── scripts/                      # Skrip otomasi eksekusi end-to-end
│   ├── run_crawlers.sh           # Menjalankan semua crawler secara berurutan
│   └── run_pipeline.py           # Menjalankan cleaning -> chunking -> indexing dalam satu perintah
│
└── tests/                        # Pengujian kualitas sistem
    ├── test_crawler.py           # Unit test fungsi normalize() dan in_scope()
    └── evaluate_rag.py           # Evaluasi akurasi jawaban berdasarkan dataset soal uji

```

---

## Penjelasan Alur Kerja Tiap Direktori

| Tahap | Folder / Modul | Peran dalam Pipeline UINSAGPT |
| --- | --- | --- |
| **1. Crawling** | `src/crawler/` -> `data/01_raw/` | Menjalankan tiga strategi *crawling* (`bfs_crawler.py`, `crawlee_uinsa.py`, `scrapy_uinsa.py`) untuk menjangkau halaman statis, subdomain dari *CT logs*, serta memisahkan tautan `.pdf` untuk diunduh oleh `pdf_downloader.py`.

 |
| **2. Processing** | `src/processing/` -> `data/02_processed/` | Mengekstrak teks PDF, menghapus duplikasi URL lintas *crawler*, membuang *boilerplate* navigasi/footer, lalu memecah teks menjadi potongan kecil (*chunks*) lengkap dengan metadata (`url`, `subdomain`, `title`). |
| **3. Indexing** | `src/indexing/` -> `data/03_vectordb/` | Membaca `chunks.jsonl`, menghitung representasi vektor menggunakan model *embedding*, dan menyimpannya ke *Vector Database* lokal (seperti ChromaDB atau FAISS). |
| **4. RAG Core** | `src/rag/` | Mengambil potongan dokumen paling relevan berdasarkan pertanyaan pengguna, menyuntikkannya ke dalam *system prompt*, dan meminta LLM menyusun jawaban beserta rujukan tautan aslinya. |
| **5. Streamlit UI** | `app/` | Menyediakan antarmuka *chatbot* interaktif di browser, dilengkapi fitur *filter* berdasarkan subdomain (misalnya khusus mencari di `pmb.uinsa.ac.id` atau `digilib.uinsa.ac.id`) dan daftar sumber referensi yang bisa diklik. |

## Cara Menjalankan Proyek (Alur Eksekusi)

1. **Jalankan Crawling:**
```bash
python src/crawler/bfs_crawler.py
python src/crawler/crawlee_uinsa.py
python src/crawler/scrapy_uinsa.py
python src/crawler/pdf_downloader.py

```


2. **Proses Data & Bangun Vector Database:**
```bash
python scripts/run_pipeline.py

```


3. **Jalankan Aplikasi Streamlit:**
```bash
streamlit run app/main.py

```



Apakah Anda ingin saya buatkan contoh kode penghubung untuk salah satu bagian di atas, seperti `cleaner_merger.py` (untuk menggabungkan hasil BFS, Crawlee, dan Scrapy) atau kode `app/main.py` untuk tampilan Streamlit-nya?