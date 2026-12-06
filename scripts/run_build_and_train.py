import sys
import time
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.append(str(BASE_DIR))

from src.dataset.build_corpus import build_corpus
from src.retrieval.build_tfidf import build_tfidf_index
from src.training.train import train


def format_duration(seconds: float) -> str:
    mins, secs = divmod(int(seconds), 60)
    return f"{mins} menit {secs} detik" if mins > 0 else f"{secs} detik"


def run_all():
    total_start = time.time()
    print("=================================================================")
    print("   UINSAGPT - OTOMASI PIPELINE (CORPUS -> TF-IDF -> MINIGPT)     ")
    print("=================================================================\n")

    # Langkah 1: Pre-processing & Pembentukan Korpus + Vocab
    step1_start = time.time()
    print(">>> [TAHAP 1/3] Membangun Korpus & Vocabulary (build_corpus.py)...")
    build_corpus()
    print(f"    Selesai dalam {format_duration(time.time() - step1_start)}\n")

    # Langkah 2: Membangun Matriks TF-IDF untuk Retrieval
    step2_start = time.time()
    print(">>> [TAHAP 2/3] Membangun Indeks TF-IDF (build_tfidf.py)...")
    build_tfidf_index()
    print(f"    Selesai dalam {format_duration(time.time() - step2_start)}\n")

    # Langkah 3: Pre-training Model Transformer MiniGPT
    step3_start = time.time()
    print(">>> [TAHAP 3/3] Melatih Model Transformer MiniGPT (train.py)...")
    train()
    print(f"    Selesai dalam {format_duration(time.time() - step3_start)}\n")

    print("=================================================================")
    print(f"   SELURUH PIPELINE SELESAI! Total waktu: {format_duration(time.time() - total_start)}")
    print("   Sekarang Anda cukup menjalankan: streamlit run app/main.py")
    print("=================================================================")


if __name__ == "__main__":
    run_all()