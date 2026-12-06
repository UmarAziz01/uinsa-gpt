# UINSAGPT: Hybrid TF-IDF Retrieval & MiniGPT Decoder-Only Transformer

Proyek Ujian Akhir / Praktikum Mata Kuliah **Text Analytics (SIF121146)**  
Program Studi Sistem Informasi, Fakultas Sains dan Teknologi — UIN Sunan Ampel Surabaya.

## Arsitektur Sistem (Hybrid)
Sistem ini mengintegrasikan dua pilar utama pembelajaran Text Analytics tanpa bergantung pada API LLM eksternal:
1. **Lapisan Retrieval (Modul 03 — TF-IDF & Cosine Similarity):** Mencari dokumen/paragraf paling relevan dari korpus website UINSA (`*.uinsa.ac.id`) berdasarkan kemiripan vektor kata dengan pertanyaan pengguna.
2. **Lapisan Generasi (Modul 08 — MiniGPT Transformer dari Nol):** Model *Decoder-only Transformer* berbasis PyTorch (*Token & Positional Embedding*, *Multi-Head Causal Self-Attention*, *FeedForward GELU*, dan *LayerNorm*) yang dilatih dari nol pada korpus UINSA untuk menghasilkan jawaban secara autoregresif.

> **Penting:** format prompt saat inferensi **harus sama** dengan format sampel saat training.
> Model dilatih pada sampel `Konteks / Pertanyaan / Jawaban`, sehingga di aplikasi pun
> MiniGPT menerima konteks hasil retrieval dengan format yang persis sama.

---

## Ringkasan Pipeline (versi terbaru)

```
Crawl (crawlee/scrapy/pdf)      -> data/01_raw/
        |
Pre-processing + boilerplate   -> data/02_processed/{documents.jsonl, uinsa_corpus.txt, vocab.json}
        |                            (boilerplate 5-gram, kosakata freq>=5, token special)
        +--> TF-IDF + Cosine      -> checkpoints/tfidf_index.pkl
        |
MiniGPT decoder-only training  -> checkpoints/minigpt_uinsa_best.pt
        (warmup+cosine LR, AMP, grad clip, 256 dim / 6 layer)
        |
Evaluasi tingkat tugas          -> checkpoints/evaluation_report.json
        |
Streamlit UI                   -> app/main.py
```

---

## Langkah-Langkah Pengerjaan (Dari Awal Sampai Akhir)

### Tahap 0: Persiapan Lingkungan (*Environment Setup*)
1. Buat dan aktifkan *virtual environment*:
   ```powershell
   python -m venv venv
   .\venv\Scripts\Activate.ps1
   ```

2. Instal seluruh pustaka yang dibutuhkan:
   ```powershell
   pip install --upgrade pip
   pip install -r requirements.txt
   ```

3. **Pasang PyTorch versi CUDA** (training model jauh lebih cepat di GPU):
   ```powershell
   .\venv\Scripts\python.exe -m pip install torch==2.6.0+cu124 --index-url https://download.pytorch.org/whl/cu124
   .\venv\Scripts\python.exe -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_arch_list())"
   ```
   Untuk GPU Pascal (mis. Quadro P400) pastikan `sm_61` ada di daftar arsitektur.

### Tahap 1: Pengumpulan Data (*Data Collection* — Modul 02)
Jalankan skrip *crawling* untuk mengumpulkan halaman web dan tautan PDF dari seluruh subdomain `uinsa.ac.id`:

```powershell
python src/crawler/bfs_crawler.py
python src/crawler/crawlee_uinsa.py
python src/crawler/scrapy_uinsa.py
python src/crawler/pdf_downloader.py
```

*Output tahap ini tersimpan di folder `data/01_raw/`.*

### Tahap 2: Pembersihan Data & Pembentukan Korpus (*Pre-processing* — Modul 02)

```powershell
python src/dataset/build_corpus.py
```

Yang dilakukan skrip ini:
* Perbaikan *mojibake* hasil ekstraksi PDF, pembuangan URL/surel/nomor telepon.
* **Penghapusan boilerplate dua tahap**: frasa *chrome* situs (menu, footer, CTA) secara substring dengan batas kata, lalu *n-gram* 5 kata yang muncul di ≥2% dokumen (hasil crawling tidak menyimpan batas paragraf, sehingga deteksi per kalimat tidak dapat dipakai).
* **Kosakata terfilter**: token dengan frekuensi < 5 atau yang murni angka dibuang → tabel embedding tidak lagi didominasi token langka yang tidak pernah belajar. Token special `<|unk|>`, `<|sep|>`, `<|eos|>` ditambahkan.
* **Pemformatan korpus instruksi**: setiap dokumen dipecah menjadi sampel
  `Konteks: ... / Pertanyaan: ... / Jawaban: ...` (pertanyaan dibuat otomatis dari judul dokumen & kata kunci konten) plus sampel teks mentah.

*Output tahap ini:*
* `data/02_processed/documents.jsonl` (untuk indeks pencarian TF-IDF).
* `data/02_processed/uinsa_corpus.txt` (untuk melatih MiniGPT, ±2,9 juta token).
* `data/02_processed/vocab.json` (kamus token `stoi` dan `itos`, ±20.000 token).

### Tahap 3: Membangun Indeks TF-IDF (*Text Representation* — Modul 03)

```powershell
python src/retrieval/build_tfidf.py
```

*Output:* `checkpoints/tfidf_index.pkl`.

### Tahap 4: Melatih Model Transformer MiniGPT (*Model Training* — Modul 06 & 08)

```powershell
.\venv\Scripts\python.exe src/training/train.py
```

Hyperparameter (semua terpusat di `config/settings.py`):

| Parameter | Nilai | Catatan |
|---|---|---|
| `BLOCK_SIZE` | 256 | panjang konteks token |
| `N_EMBD` / `N_HEAD` / `N_LAYER` | 256 / 8 / 6 | ≈15 juta parameter |
| `BATCH_SIZE` | 8 | muat pada VRAM 2 GB |
| `MAX_ITERS` | 8000 | ≈6 epoch atas korpus |
| `LEARNING_RATE` | 3e-4 | warmup 200 iterasi → cosine decay ke 3e-5 |
| `DROPOUT` / `WEIGHT_DECAY` | 0.1 / 0.01 | regularisasi |
| `GRAD_CLIP` | 1.0 | gradient clipping |
| `USE_AMP` | True | mixed precision ( hemat VRAM ) |

*Output tahap ini:*
* `checkpoints/minigpt_uinsa_best.pt` (bobot model terbaik berdasarkan *validation loss* terendah).
* `checkpoints/training_history.csv` (riwayat *Train Loss*, *Validation Loss*, *Perplexity*, *Top-1/Top-5 Accuracy*).

> **Catatan GPU:** pada Quadro P400 (2 GB) satu iterasi ≈ 0,6 detik bila tidak ada proses lain
> yang memakai GPU. Training dapat **dilanjutkan** dari checkpoint terakhir bila terputus:
> jalankan ulang perintah yang sama.

### Tahap 5: Evaluasi Tingkat Tugas

```powershell
.\venv\Scripts\python.exe src/training/eval_questions.py
```

Menguji 12 pertanyaan representatif UINSA dalam mode Hybrid dan menghitung
*keyword hit rate*, rata-rata *confidence*, dan rata-rata *Cosine Similarity*.
*Output:* `checkpoints/evaluation_report.json` (ditampilkan juga di tab **Analitik Model**).

### Tahap 6: Menjalankan Aplikasi Web Streamlit

```powershell
.\venv\Scripts\streamlit.exe run app/main.py
```

Akses aplikasi melalui browser di alamat `http://localhost:8501`.
Tersedia dua mode eksperimen: **Hybrid (TF-IDF + MiniGPT)** dan **Pure MiniGPT**.

---

## Struktur Evaluasi Model

* **Evaluasi Intrinsik Model Bahasa:** penurunan *Cross-Entropy Loss* pada data *training* dan *validation*, *Perplexity* ($\text{PPL} = e^{\text{loss}}$), serta *Top-1/Top-5 Accuracy* akurasi prediksi token pada split validasi.
* **Evaluasi Retrieval:** *Cosine Similarity* dan sumber URL asli (`*.uinsa.ac.id`) yang dipakai sebagai konteks sebelum generasi teks.
* **Evaluasi Tingkat Tugas:** *keyword hit rate* pada 12 pertanyaan uji UINSA.
* **Evaluasi Kualitas Keluaran:** bila generasi model terlalu pendek, berulang, atau didominasi kata umum, sistem otomatis turun ke jawaban *extractive* dari dokumen hasil retrieval (ditandai pada UI).

---

## Alur Eksekusi Hybrid saat Pengguna Bertanya di Streamlit

1. **Input Pengguna:** pengguna mengetik pertanyaan (misal: *"jadwal pendaftaran mahasiswa baru jalur mandiri uinsa"*).
2. **Tahap Retrieval (`searcher.py`):** sistem menghitung *Cosine Similarity* antara query dengan `tfidf_index.pkl`, lalu mengambil dokumen teratas beserta potongan konteks dan kalimat jawaban (*extractive*) terbaik.
3. **Penyusunan Konteks (`hybrid_generator.py`):** konteks TF-IDF + pertanyaan pengguna disusun menjadi token ID dengan format **persis sama** seperti sampel training (`Konteks / Pertanyaan / Jawaban`), lalu dipotong agar muat dalam `BLOCK_SIZE`.
4. **Tahap Generasi (`minigpt.py`):** `model.generate()` memprediksi token lanjutan secara autoregresif dengan *temperature*, *top-k*, *nucleus (top-p)*, *repetition penalty*, dan berhenti otomatis saat memancarkan `<|eos|>`.
5. **Gerbang Kualitas:** keluaran yang berulang/terlalu pendek/didominasi kata umum digantikan dengan kalimat jawaban dari dokumen retrieval.
6. **Tampilan Output (`app/main.py`):** Streamlit menampilkan jawaban lengkap dengan label sumber jawaban, nilai *confidence*, kartu URL rujukan, dan tab analitik performa model.

---

## Catatan Teknis & Troubleshooting

| Gejala | Penyebab & Solusi |
|---|---|
| `torch.cuda.is_available()` = `False` | PyTorch versi `+cpu`. Pasang ulang versi `cu124` (Tahap 0 langkah 3). |
| Training sangat lambat | Proses lain (Chrome, jupyter, VS Code) memakai GPU. Tutup atau tunggu. |
| `CUDA out of memory` | Turunkan `BATCH_SIZE` (8 → 4) atau `BLOCK_SIZE` (256 → 128) di `config/settings.py`. |
| Jawaban kosong / berulang | Model belum cukup terlatih. Tambah `MAX_ITERS` dan lanjutkan training (perintah yang sama). |
| `FileNotFoundError: checkpoint` | Jalankan `src/training/train.py` lebih dulu. |
| Jawaban jelek walau retrieval benar | Naikkan `TFIDF_MAX_FEATURES` (10.000 → 30.000) lalu bangun ulang indeks & evaluasi ulang. |

---

## Struktur Folder

```
config/settings.py            -> seluruh hyperparameter terpusat
data/01_raw/                  -> hasil crawling (tidak di-commit)
data/02_processed/            -> korpus, documents.jsonl, vocab.json (tidak di-commit)
checkpoints/                  -> model .pt, indeks .pkl, riwayat training, laporan evaluasi
src/crawler/                  -> Tahap 1: bfs, crawlee, scrapy, pdf_downloader
src/dataset/                  -> Tahap 2: build_corpus, tokenizer, dataloader, textutils
src/retrieval/                -> Tahap 3: build_tfidf, searcher
src/model/                    -> Tahap 4: attention, layers, minigpt
src/training/                 -> Tahap 4-5: train, evaluate, eval_questions
src/pipeline/                 -> Tahap 6: hybrid_generator (orkestrasi)
app/                          -> Tahap 7: main.py + components (chat_ui, sidebar, analytics_tab)
scripts/                      -> otomasi pipeline (run_build_and_train.py)
```
