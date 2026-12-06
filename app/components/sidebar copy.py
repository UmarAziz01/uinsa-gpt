import streamlit as st
from assets.icons import SVG_SINF_LOGO, get_uinsa_logo_html


def render_sidebar() -> dict:
    """Merender sidebar UINSAGPT dan mengembalikan parameter pengaturan aktif."""
    uinsa_logo_html = get_uinsa_logo_html("logo_uinsa.png", width=34)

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
            '<span class="badge-online"><span class="dot-pulse"></span> UI Ready</span>'
            '</div>'
            '<div class="status-row">'
            '<span>Arsitektur</span>'
            '<span style="font-weight:600; color:#F8FAFC;">Transformer + RAG</span>'
            '</div>'
            '<div class="status-row">'
            '<span>Cakupan Data</span>'
            '<span style="font-weight:600; color:#F8FAFC;">Prodi SI UINSA</span>'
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
            "letter-spacing:0.05em; margin-bottom:0.5rem;'>KONFIGURASI LAYANAN</p>",
            unsafe_allow_html=True,
        )

        kategori = st.selectbox(
            "Fokus Informasi Akademik",
            [
                "Semua Topik Prodi SI",
                "Kurikulum & Mata Kuliah",
                "Skripsi & Tugas Akhir",
                "Kerja Praktik (KP)",
                "Administrasi & Layanan FST",
            ],
        )

        show_sources = st.toggle("Tampilkan Rujukan Dokumen", value=True)

        st.markdown("---")
        st.markdown(
            '<div style="font-size:0.74rem; color:#94A3B8; line-height:1.55;">'
            '<strong style="color:#E2E8F0;">Catatan Pengembangan:</strong><br>'
            'Antarmuka ini merupakan purwarupa interaksi awal sebelum integrasi model Transformer dan basis pengetahuan akademik UINSA.'
            '</div>',
            unsafe_allow_html=True,
        )

    return {
        "kategori": kategori,
        "show_sources": show_sources,
    }