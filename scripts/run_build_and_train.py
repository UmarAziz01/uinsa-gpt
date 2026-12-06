import sys
import time
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.append(str(BASE_DIR))

from src.dataset.build_corpus import build_corpus
from src.retrieval.build_tfidf import build_tfidf_index
from src.training.train import train
from src.training.eval_questions import run_evaluation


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
    print(">>> [TAHAP 1/4] Membangun Korpus & Vocabulary (build_corpus.py)...")
    build_corpus()
    print(f"    Selesai dalam {format_duration(time.time() - step1_start)}\n")

    # Langkah 2: Membangun Matriks TF-IDF untuk Retrieval
    step2_start = time.time()
    print(">>> [TAHAP 2/4] Membangun Indeks TF-IDF (build_tfidf.py)...")
    build_tfidf_index()
    print(f"    Selesai dalam {format_duration(time.time() - step2_start)}\n")

    # Langkah 3: Pre-training Model Transformer MiniGPT
    step3_start = time.time()
    print(">>> [TAHAP 3/4] Melatih Model Transformer MiniGPT (train.py)...")
    train()
    print(f"    Selesai dalam {format_duration(time.time() - step3_start)}\n")

    # Langkah 4: Evaluasi tingkat tugas (12 pertanyaan uji UINSA)
    step4_start = time.time()
    print(">>> [TAHAP 4/4] Menjalankan Evaluasi Tingkat Tugas (eval_questions.py)...")
    run_evaluation()
    print(f"    Selesai dalam {format_duration(time.time() - step4_start)}\n")

    print("=================================================================")
    print(f"   SELURUH PIPELINE SELESAI! Total waktu: {format_duration(time.time() - total_start)}")
    print("   Sekarang Anda cukup menjalankan: streamlit run app/main.py")
    print("=================================================================")


if __name__ == "__main__":
    run_all()