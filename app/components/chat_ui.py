import streamlit as st
from assets.icons import SVG_BOT_AVATAR, SVG_USER_AVATAR


QUICK_PROMPTS = [
    ("Struktur Kurikulum", "Bagaimana struktur kurikulum dan sebaran SKS di Prodi Sistem Informasi UINSA?"),
    ("Syarat Kerja Praktik", "Apa saja persyaratan dan alur pengajuan Kerja Praktik (KP) mahasiswa SI?"),
    ("Alur Pengajuan Skripsi", "Jelaskan tahapan pengajuan judul proposal hingga sidang skripsi di Prodi SI."),
    ("Konsentrasi Peminatan", "Apa saja bidang peminatan atau fokus riset yang tersedia di Sistem Informasi UINSA?"),
]


def render_hero_banner():
    st.markdown(
        """
        <div class="hero-box">
            <div class="hero-badge">PROTOTYPE ANTARMUKA • PRODI SISTEM INFORMASI UINSA</div>
            <h1 class="hero-title">Asisten Akademik Cerdas UINSAGPT</h1>
            <p class="hero-desc">
                Tanyakan informasi seputar kurikulum, aturan akademik, prosedur Kerja Praktik,
                hingga panduan Tugas Akhir Program Studi Sistem Informasi, Fakultas Sains dan Teknologi UIN Sunan Ampel Surabaya.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_quick_prompts() -> str | None:
    st.markdown(
        "<p style='font-size:0.78rem; font-weight:600; color:#94A3B8; "
        "letter-spacing:0.04em; margin-bottom:0.6rem;'>CONTOH PERTANYAAN CEPAT</p>",
        unsafe_allow_html=True,
    )

    selected_prompt = None
    col1, col2 = st.columns(2)
    for idx, (label, full_prompt) in enumerate(QUICK_PROMPTS):
        target_col = col1 if idx % 2 == 0 else col2
        with target_col:
            if st.button(f"{label} — {full_prompt[:46]}...", key=f"qp_{idx}", use_container_width=True):
                selected_prompt = full_prompt

    return selected_prompt


def render_message(msg: dict, show_sources: bool = True):
    role = msg["role"]
    content = msg["content"]

    if role == "user":
        st.markdown(
            f"""
            <div class="chat-row user">
                <div class="avatar-circle avatar-user">{SVG_USER_AVATAR}</div>
                <div class="bubble bubble-user">
                    <span class="bubble-meta meta-user">Mahasiswa</span>
                    {content}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            f"""
            <div class="chat-row">
                <div class="avatar-circle avatar-bot">{SVG_BOT_AVATAR}</div>
                <div class="bubble bubble-bot">
                    <span class="bubble-meta meta-bot">UINSAGPT Assistant</span>
                    {content}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        if show_sources and msg.get("sources"):
            with st.expander("Sumber Rujukan Akademik"):
                for src in msg["sources"]:
                    st.markdown(f"- {src}")