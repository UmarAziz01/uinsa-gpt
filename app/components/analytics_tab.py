"""Tab analitik: kurva loss, perplexity, akurasi token, dan laporan evaluasi."""

import json

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from config.settings import EVAL_REPORT_PATH, TRAINING_HISTORY_PATH

DARK_BG = "#0F172A"
GRID_COLOR = "#1E293B"
TEXT_COLOR = "#94A3B8"
ACCENT_1 = "#34D399"
ACCENT_2 = "#38BDF8"
ACCENT_3 = "#FBBF24"


def _style_axis(ax) -> None:
    ax.set_facecolor(DARK_BG)
    ax.grid(True, color=GRID_COLOR, linewidth=0.8, alpha=0.8)
    ax.tick_params(colors=TEXT_COLOR, labelsize=9)
    for spine in ax.spines.values():
        spine.set_color(GRID_COLOR)
    ax.xaxis.label.set_color(TEXT_COLOR)
    ax.yaxis.label.set_color(TEXT_COLOR)
    ax.title.set_color("#E2E8F0")


def render_analytics_tab() -> None:
    """Menampilkan metrik evaluasi model MiniGPT."""
    st.markdown("### 📊 Analitik Performa Model MiniGPT")

    if not TRAINING_HISTORY_PATH.exists():
        st.info("Riwayat training belum tersedia. Jalankan `python src/training/train.py` terlebih dahulu.")
        return

    history = pd.read_csv(TRAINING_HISTORY_PATH)
    if history.empty:
        st.info("Riwayat training masih kosong.")
        return

    last = history.iloc[-1]
    columns = st.columns(5)
    columns[0].metric("Best Val Loss", f"{history['val_loss'].min():.4f}")
    columns[1].metric("Val Perplexity", f"{last['val_perplexity']:.1f}")
    columns[2].metric("Top-1 Accuracy", f"{last.get('top1_accuracy', float('nan')):.1%}")
    columns[3].metric("Top-5 Accuracy", f"{last.get('top5_accuracy', float('nan')):.1%}")
    columns[4].metric("Iterasi Terakhir", f"{int(last['iteration']):,}")

    figure, axes = plt.subplots(1, 3, figsize=(15, 4))

    axes[0].plot(history["iteration"], history["train_loss"], label="Train", color=ACCENT_1)
    axes[0].plot(history["iteration"], history["val_loss"], label="Validation", color=ACCENT_2)
    axes[0].set_title("Cross-Entropy Loss")
    axes[0].set_xlabel("Iterasi")
    axes[0].set_ylabel("Loss")
    axes[0].legend(facecolor=DARK_BG, edgecolor=GRID_COLOR, labelcolor="#E2E8F0", fontsize=8)

    axes[1].plot(history["iteration"], history["train_perplexity"], label="Train", color=ACCENT_1)
    axes[1].plot(history["iteration"], history["val_perplexity"], label="Validation", color=ACCENT_2)
    axes[1].set_title("Perplexity (e^loss)")
    axes[1].set_xlabel("Iterasi")
    axes[1].set_ylabel("PPL")
    axes[1].set_yscale("log")
    axes[1].legend(facecolor=DARK_BG, edgecolor=GRID_COLOR, labelcolor="#E2E8F0", fontsize=8)

    if "top1_accuracy" in history.columns:
        axes[2].plot(history["iteration"], history["top1_accuracy"], label="Top-1", color=ACCENT_1)
        axes[2].plot(history["iteration"], history["top5_accuracy"], label="Top-5", color=ACCENT_3)
        axes[2].set_title("Akurasi Prediksi Token")
        axes[2].set_xlabel("Iterasi")
        axes[2].set_ylabel("Akurasi")
        axes[2].legend(facecolor=DARK_BG, edgecolor=GRID_COLOR, labelcolor="#E2E8F0", fontsize=8)

    for ax in axes:
        _style_axis(ax)

    figure.patch.set_facecolor(DARK_BG)
    st.pyplot(figure, use_container_width=True)
    plt.close(figure)

    if EVAL_REPORT_PATH.exists():
        with open(EVAL_REPORT_PATH, "r", encoding="utf-8") as f:
            report = json.load(f)

        st.markdown("#### Evaluasi Tingkat Tugas (12 pertanyaan uji UINSA)")
        report_columns = st.columns(3)
        report_columns[0].metric("Keyword Hit Rate", f"{report['keyword_hit_rate']:.1%}")
        report_columns[1].metric("Rata-rata Confidence", f"{report['average_confidence']:.3f}")
        report_columns[2].metric(
            "Rata-rata Cosine Similarity", f"{report['average_top_similarity']:.3f}"
        )

        table = pd.DataFrame([
            {
                "Pertanyaan": item["question"],
                "Keyword kunci": ", ".join(item["matched_keywords"]) or "-",
                "Hit": "Ya" if item["keyword_hit"] else "Tidak",
                "Confidence": item["confidence"],
                "Sumber": item["answer_source"],
            }
            for item in report["results"]
        ])
        st.dataframe(table, use_container_width=True, hide_index=True)
    else:
        st.info(
            "Laporan evaluasi tugas belum dibuat. Jalankan "
            "`python src/training/eval_questions.py` setelah training selesai."
        )
