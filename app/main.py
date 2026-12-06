import html
import sys
from pathlib import Path
import streamlit as st

# Pastikan root project (D:\Aziz\UINSA-GPT-OLD) masuk ke sys.path
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from styles.theme import apply_dark_theme
from components.sidebar import render_sidebar
from components.chat_ui import (
    render_hero_banner,
    render_quick_prompts,
    render_message,
)
from components.analytics_tab import render_analytics_tab
from src.pipeline.hybrid_generator import UinsaHybridEngine

st.set_page_config(
    page_title="UINSAGPT — Asisten Akademik Sistem Informasi UINSA",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

apply_dark_theme()

if "messages" not in st.session_state:
    st.session_state.messages = []


@st.cache_resource(show_spinner="Memuat model MiniGPT & indeks TF-IDF UINSA...")
def load_engine() -> UinsaHybridEngine:
    """Memuat checkpoint minigpt_uinsa_best.pt dan tfidf_index.pkl satu kali."""
    return UinsaHybridEngine()


def query_uinsagpt(engine: UinsaHybridEngine, user_prompt: str, config: dict) -> dict:
    """Menjalankan inferensi nyata melalui UinsaHybridEngine."""
    result = engine.generate_response(
        user_prompt=user_prompt,
        mode=config["mode"],
        subdomain_filter=config["subdomain_filter"],
        top_k_docs=config["top_k_docs"],
        max_new_tokens=config["max_new_tokens"],
        temperature=config["temperature"],
        top_k_tokens=config["top_k_tokens"],
        top_p=config["top_p"],
        repetition_penalty=config["repetition_penalty"],
    )

    answer = result.get("answer", "").strip()
    references = result.get("references", [])
    answer_source = result.get("answer_source", "model")
    confidence = result.get("confidence", 0.0)

    safe_output = html.escape(answer) if answer else "(Model tidak menghasilkan token lanjutan)"

    # Label sumber jawaban: generasi model atau ringkasan dokumen hasil retrieval
    if answer_source == "retrieval":
        source_label = "Ringkasan Dokumen (TF-IDF)"
        source_color = "#FBBF24"
    elif answer_source == "model-low-confidence":
        source_label = "Generasi MiniGPT (keyakinan rendah)"
        source_color = "#FBBF24"
    else:
        source_label = "Generasi MiniGPT"
        source_color = "#34D399"

    meta_line = (
        f"<span style='font-size:0.72rem; color:#94A3B8;'>"
        f"sumber: {source_label} • confidence: {confidence:.3f}"
        f"</span>"
    )

    # Jika mode hybrid menemukan konteks relevan, tampilkan ringkasan konteks teratas + jawaban
    if config["mode"] == "hybrid" and references:
        top_snippet = html.escape(references[0].get("snippet", "").strip())
        content_html = (
            f"<div style='margin-bottom:0.75rem;'>"
            f"<strong style='color:#34D399;'>Konteks Dokumen Terkait:</strong><br>"
            f"<span style='color:#E2E8F0;'>{top_snippet}</span>"
            f"</div>"
            f"<div style='border-top:1px solid #333333; padding-top:0.65rem;'>"
            f"<strong style='color:{source_color};'>Jawaban:</strong><br>"
            f"<span>{safe_output}</span>"
            f"</div>"
            f"<div style='margin-top:0.5rem;'>{meta_line}</div>"
        )
    else:
        content_html = (
            f"<div><strong style='color:{source_color};'>Jawaban:</strong><br>"
            f"<span>{safe_output}</span></div>"
            f"<div style='margin-top:0.5rem;'>{meta_line}</div>"
        )

    # Format daftar referensi untuk expander
    formatted_sources = []
    for ref in references:
        title = ref.get("title") or ref.get("subdomain") or "Dokumen UINSA"
        url = ref.get("url", "")
        score = ref.get("score") or ref.get("similarity")
        score_str = f" (Skor: {score:.3f})" if isinstance(score, (int, float)) else ""
        if url:
            formatted_sources.append(f"[{title}]({url}){score_str}")
        else:
            formatted_sources.append(f"{title}{score_str}")

    return {
        "role": "assistant",
        "content": content_html,
        "sources": formatted_sources,
    }


def main():
    try:
        engine = load_engine()
        best_val_loss = engine.best_val_loss
    except Exception as exc:
        st.error(f"Gagal memuat UinsaHybridEngine: {exc}")
        st.stop()

    config = render_sidebar(best_val_loss=best_val_loss)
    render_hero_banner()

    chat_tab, analytics_tab = st.tabs(["💬 Percakapan", "📊 Analitik Model"])

    with chat_tab:
        selected_prompt = None
        if not st.session_state.messages:
            selected_prompt = render_quick_prompts()

        for msg in st.session_state.messages:
            render_message(msg, show_sources=config["show_sources"])

        user_input = st.chat_input("Tulis pertanyaan akademik seputar Prodi Sistem Informasi UINSA...")
        prompt = selected_prompt or user_input

        if prompt:
            st.session_state.messages.append({"role": "user", "content": html.escape(prompt)})
            with st.spinner("Mencari dokumen TF-IDF & menyusun respons MiniGPT..."):
                reply = query_uinsagpt(engine, prompt, config)
                st.session_state.messages.append(reply)
            st.rerun()

    with analytics_tab:
        render_analytics_tab()


if __name__ == "__main__":
    main()