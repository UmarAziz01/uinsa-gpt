# UINSAGPT: Hybrid TF-IDF Retrieval & MiniGPT Decoder-Only Transformer

Proyek Ujian Akhir / Praktikum Mata Kuliah **Text Analytics (SIF121146)**  
Program Studi Sistem Informasi, Fakultas Sains dan Teknologi — UIN Sunan Ampel Surabaya.

## Arsitektur Sistem (Hybrid)
Sistem ini mengintegrasikan dua pilar utama pembelajaran Text Analytics tanpa bergantung pada API LLM eksternal:
1. **Lapisan Retrieval (Modul 03 — TF-IDF & Cosine Similarity):** Mencari dokumen/paragraf paling relevan dari korpus website UINSA (`*.uinsa.ac.id`) berdasarkan kemiripan vektor kata dengan pertanyaan pengguna.
2. **Lapisan Generasi (Modul 08 — MiniGPT Transformer dari Nol):** Model *Decoder-only Transformer* berbasis PyTorch (*Token & Positional Embedding*, *Multi-Head Causal Self-Attention*, *FeedForward GELU*, dan *LayerNorm*) yang dilatih dari nol pada korpus UINSA untuk menghasilkan jawaban secara autoregresif.

---

## Langkah-Langkah Pengerjaan (Dari Awal Sampai Akhir)

### Tahap 0: Persiapan Lingkungan (Environment Setup)
1. Buka terminal (PowerShell / CMD) di direktori utama `uinsagpt/`.
2. Buat dan aktifkan *virtual environment*:
   ```powershell
   python -m venv venv
   .\venv\Scripts\Activate.ps1

```

3. Instal seluruh pustaka yang dibutuhkan:
```powershell
pip install --upgrade pip
pip install -r requirements.txt

```



### Tahap 1: Pengumpulan Data (*Data Collection* — Modul 02)

Jalankan skrip *crawling* untuk mengumpulkan halaman web dan tautan PDF dari seluruh subdomain `uinsa.ac.id`:

1. Jalankan crawler BFS (`requests` + `BeautifulSoup`):
```powershell
python src/crawler/bfs_crawler.py

```


2. Jalankan crawler Crawlee (dengan penemuan subdomain via `crt.sh`):
```powershell
python src/crawler/crawlee_uinsa.py

```


3. Jalankan crawler Scrapy:
```powershell
python src/crawler/scrapy_uinsa.py

```


4. Unduh dokumen PDF dari daftar URL yang terkumpul:
```powershell
python src/crawler/pdf_downloader.py

```



*Output tahap ini tersimpan di folder `data/01_raw/`.*

### Tahap 2: Pembersihan Data & Pembentukan Korpus (*Pre-processing* — Modul 02)

Gabungkan hasil *crawling* dari Crawlee, Scrapy, dan teks ekstraksi PDF, hapus duplikasi URL, lalu bentuk kamus kosakata (`vocab.json`):

```powershell
python src/dataset/build_corpus.py

```

*Output tahap ini:*

* `data/02_processed/documents.jsonl` (untuk indeks pencarian TF-IDF).
* `data/02_processed/uinsa_corpus.txt` (untuk melatih MiniGPT).
* `data/02_processed/vocab.json` (kamus token `stoi` dan `itos`).

### Tahap 3: Membangun Indeks TF-IDF (*Text Representation* — Modul 03)

Bangun matriks pembobotan TF-IDF dari `documents.jsonl` untuk komponen *Retrieval*:

```powershell
python src/retrieval/build_tfidf.py

```

*Output tahap ini tersimpan di `checkpoints/tfidf_index.pkl`.*

### Tahap 4: Melatih Model Transformer MiniGPT (*Model Training* — Modul 06 & 08)

Latih model `MiniGPT` dari nol menggunakan PyTorch pada `uinsa_corpus.txt` (pembagian data 90% *training* dan 10% *validation*):

```powershell
python src/training/train.py

```

*Output tahap ini:*

* `checkpoints/minigpt_uinsa_best.pt` (bobot model terbaik berdasarkan *validation loss* terendah).
* `checkpoints/training_history.csv` (riwayat *Train Loss*, *Validation Loss*, dan *Perplexity*).

*(Catatan: Tahap 2, 3, dan 4 juga dapat dijalankan sekaligus menggunakan perintah `python scripts/run_build_and_train.py`.)*

### Tahap 5: Menjalankan Aplikasi Web Streamlit

Jalankan antarmuka web UINSAGPT untuk menguji mode **Hybrid (TF-IDF + MiniGPT)** maupun mode **Pure MiniGPT**:

```powershell
streamlit run app/main.py

```

Akses aplikasi melalui browser di alamat `http://localhost:8501`.

---

## Struktur Evaluasi Model

* **Evaluasi Intrinsik Model Bahasa:** Memantau penurunan *Cross-Entropy Loss* pada data *training* dan *validation* serta menghitung skor **Perplexity** ($\text{PPL} = e^{\text{loss}}$).
* **Evaluasi Retrieval:** Menampilkan skor **Cosine Similarity** dan sumber URL asli (`*.uinsa.ac.id`) yang digunakan sebagai konteks sebelum generasi teks dilakukan.


---

## Alur Eksekusi Hybrid saat Pengguna Bertanya di Streamlit

1. **Input Pengguna:** Pengguna mengetik pertanyaan/awalan kalimat (misal: *"jadwal pendaftaran mahasiswa baru jalur mandiri uinsa"*).
2. **Tahap Retrieval (`searcher.py`):** Sistem menghitung *Cosine Similarity* antara *query* pengguna dengan `tfidf_index.pkl`, lalu mengambil 1–2 potongan teks teratas beserta sumber URL-nya (misal dari `pmb.uinsa.ac.id`)[cite: 3, 4].
3. **Penyusunan Konteks (`hybrid_generator.py`):** Konteks hasil TF-IDF digabungkan dengan *prompt* pengguna menjadi urutan token ID menggunakan `encode()`[cite: 5].
4. **Tahap Generasi (`minigpt.py`):** Tensor token diproses melalui *Token + Positional Embedding* dan *Decoder Blocks* (`CausalSelfAttention` + `FeedForward`), lalu `model.generate()` memprediksi token lanjutan secara autoregresif[cite: 5].
5. **Tampilan Output (`app/main.py`):** Streamlit menampilkan teks hasil generasi MiniGPT lengkap dengan kartu sumber referensi URL dari TF-IDF dan tab analitik performa model.

