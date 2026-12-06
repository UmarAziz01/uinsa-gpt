import streamlit as st
from assets.icons import SVG_SINF_LOGO, get_uinsa_logo_html
from config.settings import (
    DEFAULT_MAX_NEW_TOKENS,
    DEFAULT_REPETITION_PENALTY,
    DEFAULT_TEMPERATURE,
    DEFAULT_TOP_K,
    DEFAULT_TOP_P,
)


def render_sidebar(best_val_loss: float | None = None) -> dict:
    """Merender sidebar UINSAGPT dan mengembalikan parameter pengaturan aktif."""
    uinsa_logo_html = get_uinsa_logo_html("logo_uinsa.png", width=34)
    val_loss_str = f"{best_val_loss:.4f}" if best_val_loss is not None else "Loaded"

    with st.sidebar:
        brand_html = (
            f'<div class="sidebar-brand">'
            f'<div class="brand-logos">'
            f'{uinsa_logo_html}'
            f'<div class="brand-divider"></div>'
            f'{SVG_SINF_LOGO}'
            f'</div>'
            f'<div>'
            f'<div class="brand-title">UINSAGPT</div>'
            f'<div class="brand-sub">Sistem Informasi • FST</div>'
            f'</div>'
            f'</div>'
        )
        st.markdown(brand_html, unsafe_allow_html=True)

        status_html = (
            '<div class="status-card">'
            '<div class="status-row">'
            '<span>Status Mesin</span>'
            '<span class="badge-online"><span class="dot-pulse"></span> Active</span>'
            '</div>'
            '<div class="status-row">'
            '<span>Arsitektur</span>'
            '<span style="font-weight:600; color:#F8FAFC;">TF-IDF + MiniGPT</span>'
            '</div>'
            '<div class="status-row">'
            '<span>Best Val Loss</span>'
            f'<span style="font-weight:600; color:#34D399;">{val_loss_str}</span>'
            '</div>'
            '</div>'
        )
        st.markdown(status_html, unsafe_allow_html=True)

        if st.button("+ Percakapan Baru", use_container_width=True):
            st.session_state.messages = []
            st.rerun()

        st.markdown("---")
        st.markdown(
            "<p style='font-size:0.75rem; font-weight:700; color:#94A3B8; "
            "letter-spacing:0.05em; margin-bottom:0.5rem;'>KONFIGURASI MODEL & RAG</p>",
            unsafe_allow_html=True,
        )

        mode_label = st.radio(
            "Mode Generasi",
            ["Hybrid (TF-IDF + MiniGPT)", "Pure MiniGPT (Tanpa RAG)"],
            index=0,
        )
        mode = "hybrid" if "Hybrid" in mode_label else "pure_minigpt"

        subdomain_filter = st.selectbox(
            "Filter Subdomain",
            [
                "Semua Subdomain",
                "uinsa.ac.id",
                "fst.uinsa.ac.id",
                "sinf.uinsa.ac.id",
                "digilib.uinsa.ac.id",
            ],
        )

        with st.expander("Parameter Decoding MiniGPT"):
            temperature = st.slider("Temperature", 0.1, 1.5, DEFAULT_TEMPERATURE, 0.05)
            top_k_tokens = st.slider("Top-K Sampling", 1, 100, DEFAULT_TOP_K, 1)
            top_p = st.slider("Top-P (Nucleus)", 0.1, 1.0, DEFAULT_TOP_P, 0.05)
            repetition_penalty = st.slider(
                "Repetition Penalty", 1.0, 1.5, DEFAULT_REPETITION_PENALTY, 0.05
            )
            max_new_tokens = st.slider(
                "Max New Tokens", 20, 250, DEFAULT_MAX_NEW_TOKENS, 10
            )
            top_k_docs = st.slider("Top-K Dokumen RAG", 1, 5, 3, 1)

        show_sources = st.toggle("Tampilkan Rujukan Dokumen", value=True)

    return {
        "mode": mode,
        "subdomain_filter": subdomain_filter,
        "temperature": temperature,
        "top_k_tokens": top_k_tokens,
        "top_p": top_p,
        "repetition_penalty": repetition_penalty,
        "max_new_tokens": max_new_tokens,
        "top_k_docs": top_k_docs,
        "show_sources": show_sources,
    }