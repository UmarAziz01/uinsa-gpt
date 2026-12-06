from pathlib import Path
try:
    import torch
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
except ImportError:
    DEVICE = "cpu"
# ==============================================================================
# 1. DIREKTORI PROYEK & PATH FILE
# ==============================================================================
BASE_DIR = Path(__file__).resolve().parent.parent

# Data Mentah (Hasil Crawling)
RAW_DATA_DIR = BASE_DIR / "data" / "01_raw"
BFS_DIR = RAW_DATA_DIR / "bfs"
CRAWLEE_DIR = RAW_DATA_DIR / "crawlee"
SCRAPY_DIR = RAW_DATA_DIR / "scrapy"
PDF_DIR = RAW_DATA_DIR / "pdfs"

# Data Terproses (Korpus & Kamus Token)
PROCESSED_DATA_DIR = BASE_DIR / "data" / "02_processed"
DOCUMENTS_JSONL_PATH = PROCESSED_DATA_DIR / "documents.jsonl"
CORPUS_TXT_PATH = PROCESSED_DATA_DIR / "uinsa_corpus.txt"
VOCAB_JSON_PATH = PROCESSED_DATA_DIR / "vocab.json"

# Artefak Model & Indeks Retrieval
CHECKPOINT_DIR = BASE_DIR / "checkpoints"
MODEL_CHECKPOINT_PATH = CHECKPOINT_DIR / "minigpt_uinsa_best.pt"
TFIDF_INDEX_PATH = CHECKPOINT_DIR / "tfidf_index.pkl"
TRAINING_HISTORY_PATH = CHECKPOINT_DIR / "training_history.csv"


# ==============================================================================
# 2. KONFIGURASI CRAWLING & DATA PROCESSING
# ==============================================================================
TARGET_DOMAIN = "uinsa.ac.id"
START_URL = "https://uinsa.ac.id/"
USER_AGENT = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) UINSAGPT-Bot/1.0"
MIN_DOC_LENGTH = 50  # Minimal karakter teks agar halaman dianggap valid


# ==============================================================================
# 3. KONFIGURASI RETRIEVAL (TF-IDF - MODUL 03)
# ==============================================================================
TFIDF_MAX_FEATURES = 10000
TFIDF_NGRAM_RANGE = (1, 2)  # Unigram dan Bigram
RETRIEVAL_TOP_K = 2         # Jumlah dokumen referensi teratas yang diambil
SIMILARITY_THRESHOLD = 0.05 # Ambang batas minimal skor Cosine Similarity


# ==============================================================================
# 4. HYPERPARAMETER MODEL TRANSFORMER (MINIGPT - MODUL 08)
# ==============================================================================
# DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
SEED = 42

# Arsitektur Model (Disesuaikan dengan notebook dosen & siap untuk korpus UINSA)
BLOCK_SIZE = 128            # Panjang maksimum konteks token (dinaikkan dari 64 ke 128 untuk menampung konteks TF-IDF)
N_EMBD = 128                # Dimensi embedding token & posisi (syarat: harus habis dibagi N_HEAD)
N_HEAD = 4                  # Jumlah attention head paralel (head_size = 128 // 4 = 32)
N_LAYER = 3                 # Jumlah tumpukan DecoderBlock (bisa diatur 2–4 tergantung ukuran korpus)
DROPOUT = 0.1               # Probabilitas dropout untuk mencegah overfitting

assert N_EMBD % N_HEAD == 0, "N_EMBD harus habis dibagi N_HEAD!"


# ==============================================================================
# 5. KONFIGURASI TRAINING & EVALUASI (MODUL 06)
# ==============================================================================
TRAIN_SPLIT_RATIO = 0.9     # 90% Training, 10% Validation
BATCH_SIZE = 16             # Jumlah sequence per iterasi training
MAX_ITERS = 2000            # Total iterasi pelatihan (sesuaikan dengan ukuran uinsa_corpus.txt)
EVAL_INTERVAL = 100         # Interval pengecekan train_loss & val_loss
EVAL_ITERS = 25             # Jumlah batch saat menghitung rata-rata loss evaluasi
LEARNING_RATE = 3e-4        # Learning rate optimizer AdamW
WEIGHT_DECAY = 0.01         # Regularisasi L2 pada AdamW


# ==============================================================================
# 6. DEFAULT PARAMETER GENERASI TEKS (INFERENCE / STREAMLIT)
# ==============================================================================
DEFAULT_MAX_NEW_TOKENS = 60
DEFAULT_TEMPERATURE = 0.8
DEFAULT_TOP_K = 30          # Membatasi sampling ke 30 token dengan probabilitas tertinggi


def ensure_directories() -> None:
    """Memastikan seluruh direktori data dan checkpoint tersedia."""
    for directory in [
        BFS_DIR,
        CRAWLEE_DIR,
        SCRAPY_DIR,
        PDF_DIR,
        PROCESSED_DATA_DIR,
        CHECKPOINT_DIR,
    ]:
        directory.mkdir(parents=True, exist_ok=True)