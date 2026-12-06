import time
import streamlit as st
from styles.theme import apply_dark_theme
from components.sidebar import render_sidebar
from components.chat_ui import (
    render_hero_banner,
    render_quick_prompts,
    render_message,
)

st.set_page_config(
    page_title="UINSAGPT — Asisten Akademik Sistem Informasi UINSA",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

apply_dark_theme()

if "messages" not in st.session_state:
    st.session_state.messages = []


def generate_ui_mock_response(user_prompt: str, kategori: str) -> dict:
    """Simulasi respons UI sebelum dihubungkan ke model Transformer + RAG."""
    return {
        "role": "assistant",
        "content": (
            f"Terima kasih atas pertanyaan Anda pada kategori <strong>{kategori}</strong>:<br><br>"
            f"<em>\"{user_prompt}\"</em><br><br>"
            "Saat ini antarmuka <strong>UINSAGPT</strong> berjalan dalam mode pratinjau UI. "
            "Setelah backend model Transformer dan indeks dokumen panduan akademik Prodi Sistem Informasi UINSA terhubung, "
            "jawaban terstruktur beserta sitasi dokumen resmi akan ditampilkan langsung di area ini."
        ),
        "sources": [
            "Buku Pedoman Akademik Fakultas Sains dan Teknologi UINSA",
            "Kurikulum Program Studi Sistem Informasi (OBE)",
            "SOP Pengajuan Kerja Praktik & Tugas Akhir Prodi SI",
        ],
    }


def main():
    config = render_sidebar()
    render_hero_banner()

    # Tampilkan quick prompts hanya saat riwayat percakapan masih kosong
    selected_prompt = None
    if not st.session_state.messages:
        selected_prompt = render_quick_prompts()

    # Render riwayat chat
    for msg in st.session_state.messages:
        render_message(msg, show_sources=config["show_sources"])

    # Tangkap input dari tombol quick prompt atau kolom chat
    user_input = st.chat_input("Tulis pertanyaan akademik seputar Prodi Sistem Informasi UINSA...")
    prompt = selected_prompt or user_input

    if prompt:
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.spinner("Menyiapkan respons..."):
            time.sleep(0.35)
            reply = generate_ui_mock_response(prompt, config["kategori"])
            st.session_state.messages.append(reply)
        st.rerun()


if __name__ == "__main__":
    main()