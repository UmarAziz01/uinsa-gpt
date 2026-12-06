"""
Evaluasi tingkat tugas (task-level evaluation) untuk UINSAGPT.

Menguji 12 pertanyaan representatif tentang UINSA dengan mode Hybrid
(TF-IDF + MiniGPT) dan menghitung:
  * Keyword Hit Rate  : apakah jawaban mengandung kata kunci yang diharapkan
  * Rata-rata confidence model
  * Rata-rata Cosine Similarity dokumen sumber
"""

import json
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.append(str(BASE_DIR))

from config.settings import (
    DEFAULT_MAX_NEW_TOKENS,
    DEFAULT_REPETITION_PENALTY,
    DEFAULT_TEMPERATURE,
    DEFAULT_TOP_K,
    DEFAULT_TOP_P,
    EVAL_REPORT_PATH,
    MODEL_CHECKPOINT_PATH,
    ensure_directories,
)
from src.pipeline.hybrid_generator import UinsaHybridEngine

# (pertanyaan, kata kunci yang(seharusnya) muncul di jawaban, subdomain yang diharapkan)
EVAL_QUESTIONS: list[tuple[str, list[str], str]] = [
    ("Apa itu UINSA?", ["uinsa", "sunan ampel", "islamic state"], "uinsa.ac.id"),
    ("Di mana alamat kampus UINSA?", ["alamat", "surabaya", "jln"], "uinsa.ac.id"),
    ("Apa saja program studi yang tersedia di UINSA?", ["program studi", "fakultas"], "uinsa.ac.id"),
    ("Bagaimana cara mendaftar sebagai mahasiswa baru UINSA?", ["pendaftaran", "daftar", "pmb"], "pmb.uinsa.ac.id"),
    ("Kapan jadwal UTS semester genap UINSA?", ["uts", "ujian tengah semester"], ""),
    ("Bagaimana alur pengajuan Kerja Praktik di UINSA?", ["kerja praktik", "practical", "kp"], ""),
    ("Apa saja persyaratan.skripsi di UINSA?", ["skripsi", "proposal", "sidang"], ""),
    ("Berapa biaya studi kuliah di UINSA?", ["biaya", "ukt", "spp"], ""),
    ("Apa itu PPID UINSA?", ["ppid", "informasi publik"], ""),
    ("Siapa Rektor UINSA saat ini?", ["rektor", "uinsa"], ""),
    ("Apa saja program prioritas UINSA tahun 2026?", ["program prioritas", "2026"], ""),
    ("Bagaimana cara Motivation Proposal di UINSA?", ["proposal", "seminar", "sidang"], ""),
]


def run_evaluation(checkpoint_path: Path | None = None) -> dict:
    """Menjalankan seluruh pertanyaan uji dan menyimpan laporan evaluasi."""
    ensure_directories()
    engine = UinsaHybridEngine(
        checkpoint_path=checkpoint_path or MODEL_CHECKPOINT_PATH
    )

    results = []
    hits = 0
    confidences = []
    similarities = []

    for question, expected_keywords, _expected_subdomain in EVAL_QUESTIONS:
        output = engine.generate_response(
            user_prompt=question,
            mode="hybrid",
            max_new_tokens=DEFAULT_MAX_NEW_TOKENS,
            temperature=DEFAULT_TEMPERATURE,
            top_k_tokens=DEFAULT_TOP_K,
            top_p=DEFAULT_TOP_P,
            repetition_penalty=DEFAULT_REPETITION_PENALTY,
        )

        answer = output.get("answer", "").lower()
        matched = [keyword for keyword in expected_keywords if keyword in answer]
        is_hit = bool(matched)
        hits += int(is_hit)
        confidences.append(output.get("confidence", 0.0))

        top_score = output["references"][0]["score"] if output.get("references") else 0.0
        similarities.append(top_score)

        results.append({
            "question": question,
            "expected_keywords": expected_keywords,
            "matched_keywords": matched,
            "keyword_hit": is_hit,
            "answer_source": output.get("answer_source"),
            "confidence": output.get("confidence"),
            "top_similarity": top_score,
            "top_url": output["references"][0]["url"] if output.get("references") else None,
            "answer": output.get("answer", "")[:400],
        })

        status = "HIT " if is_hit else "MISS"
        print(f"[{status}] {question} "
              f"(conf {output.get('confidence', 0):.3f}, sumber: {output.get('answer_source')})")

    total = len(EVAL_QUESTIONS)
    report = {
        "total_questions": total,
        "keyword_hit_rate": round(hits / max(total, 1), 4),
        "average_confidence": round(sum(confidences) / max(len(confidences), 1), 4),
        "average_top_similarity": round(sum(similarities) / max(len(similarities), 1), 4),
        "best_val_loss": engine.best_val_loss,
        "model_config": engine.model_config,
        "results": results,
    }

    with open(EVAL_REPORT_PATH, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    print("\n================ HASIL EVALUASI TUGAS ================")
    print(f"Keyword Hit Rate      : {report['keyword_hit_rate']:.1%} ({hits}/{total})")
    print(f"Rata-rata confidence  : {report['average_confidence']:.3f}")
    print(f"Rata-rata similarity  : {report['average_top_similarity']:.3f}")
    print(f"Laporan tersimpan     : {EVAL_REPORT_PATH}")
    print("======================================================")
    return report


if __name__ == "__main__":
    # Jalankan: python src/training/eval_questions.py [path/checkpoint.pt]
    target = Path(sys.argv[1]) if len(sys.argv) > 1 else None
    run_evaluation(target)
