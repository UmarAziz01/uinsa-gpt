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
EVAL_REPORT_PATH = CHECKPOINT_DIR / "evaluation_report.json"


# ==============================================================================
# 2. KONFIGURASI CRAWLING & DATA PROCESSING
# ==============================================================================
TARGET_DOMAIN = "uinsa.ac.id"
START_URL = "https://uinsa.ac.id/"
USER_AGENT = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) UINSAGPT-Bot/1.0"
MIN_DOC_LENGTH = 50  # Minimal karakter teks agar halaman dianggap valid

# Pembersihan korpus
BOILERPLATE_MIN_DOCS = 8  # Kalimat yang muncul di >= N dokumen dianggap template situs

# Kosakata: token yang jarang (freq < MIN_TOKEN_FREQ) atau murni angka dibuang
MIN_TOKEN_FREQ = 5
MAX_VOCAB_SIZE = 20000

# Panjang potongan untuk korpus instruksi (dalam kata)
CONTEXT_WORDS = 60
ANSWER_WORDS = 90
RAW_WORDS_PER_DOC = 250
MAX_QA_SAMPLES_PER_DOC = 8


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
SEED = 42

# Arsitektur Model (MiniGPT decoder-only, dilatih dari nol pada korpus UINSA)
BLOCK_SIZE = 256            # Panjang maksimum konteks token
N_EMBD = 256                # Dimensi embedding token & posisi
N_HEAD = 8                  # Jumlah attention head paralel (head_size = 256 // 8 = 32)
N_LAYER = 6                 # Jumlah tumpukan DecoderBlock
DROPOUT = 0.1               # Probabilitas dropout untuk mencegah overfitting

assert N_EMBD % N_HEAD == 0, "N_EMBD harus habis dibagi N_HEAD!"


# ==============================================================================
# 5. KONFIGURASI TRAINING & EVALUASI (MODUL 06)
# ==============================================================================
TRAIN_SPLIT_RATIO = 0.9     # 90% Training, 10% Validation
BATCH_SIZE = 8              # Jumlah sequence per iterasi training
MAX_ITERS = 8000            # Total iterasi pelatihan (>= 6 epoch atas korpus)
EVAL_INTERVAL = 500         # Interval pengecekan train_loss & val_loss
EVAL_ITERS = 50             # Jumlah batch saat menghitung rata-rata loss evaluasi
LEARNING_RATE = 3e-4        # Learning rate maksimum (AdamW, jadwal warmup + cosine decay)
MIN_LEARNING_RATE = 3e-5    # Learning rate akhir setelah decay
WARMUP_ITERS = 200          # Iterasi warmup sebelum decay dimulai
WEIGHT_DECAY = 0.01         # Regularisasi L2 pada AdamW
GRAD_CLIP = 1.0             # Norm maksimum untuk gradient clipping
USE_AMP = True              # Mixed precision (hemat VRAM pada GPU 2GB)


# ==============================================================================
# 6. DEFAULT PARAMETER GENERASI TEKS (INFERENCE / STREAMLIT)
# ==============================================================================
DEFAULT_MAX_NEW_TOKENS = 120
DEFAULT_TEMPERATURE = 0.7
DEFAULT_TOP_K = 40          # Membatasi sampling ke N token dengan probabilitas tertinggi
DEFAULT_TOP_P = 0.9         # Nucleus sampling: hanya kumulatif probabilitas 90% yang dipertimbangkan
DEFAULT_REPETITION_PENALTY = 1.15  # Menekan pengulangan kata yang sama

# Jaring pengaman: bila keyakinan model di bawah ambang, jawaban diambil dari
# dokumen hasil retrieval (extractive) alih-alih dari generasi model.
MIN_GENERATION_CONFIDENCE = 0.12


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
