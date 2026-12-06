import streamlit as st


def apply_dark_theme():
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

        /* === BASE DARK THEME (#171717) === */
        html, body, [class*="css"] {
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
            color: #F8FAFC;
        }

        .stApp, [data-testid="stAppViewContainer"] {
            background-color: #171717 !important;
            color: #F8FAFC !important;
        }

        header[data-testid="stHeader"] {
            background-color: #171717 !important;
            border-bottom: 1px solid #262626 !important;
        }

        [data-testid="stBottom"] > div {
            background-color: #171717 !important;
        }

        /* === SIDEBAR === */
        section[data-testid="stSidebar"] {
            background-color: #1E1E1E !important;
            border-right: 1px solid #2D2D2D !important;
        }

        section[data-testid="stSidebar"] p,
        section[data-testid="stSidebar"] span,
        section[data-testid="stSidebar"] label,
        section[data-testid="stSidebar"] div {
            color: #E2E8F0 !important;
        }

        /* === SIDEBAR BRAND & DUAL LOGO === */
        .sidebar-brand {
            display: flex;
            align-items: center;
            gap: 12px;
            padding: 0.85rem;
            background: #262626;
            border: 1px solid #383838;
            border-radius: 12px;
            margin-bottom: 1rem;
        }

        .brand-logos {
            display: flex;
            align-items: center;
            gap: 8px;
            flex-shrink: 0;
        }

        .brand-divider {
            width: 1px;
            height: 28px;
            background-color: #404040;
        }

        .brand-title {
            font-weight: 700;
            font-size: 1.02rem;
            color: #FFFFFF !important;
            line-height: 1.2;
            letter-spacing: -0.01em;
        }

        .brand-sub {
            font-size: 0.72rem;
            color: #10B981 !important;
            font-weight: 600;
            margin-top: 2px;
        }

        /* === SIDEBAR STATUS CARD === */
        .status-card {
            background: #262626;
            border: 1px solid #383838;
            border-radius: 10px;
            padding: 0.8rem 0.9rem;
            margin-bottom: 0.85rem;
        }

        .status-row {
            display: flex;
            align-items: center;
            justify-content: space-between;
            font-size: 0.8rem;
            color: #CBD5E1 !important;
            margin-bottom: 0.45rem;
        }
        .status-row:last-child { margin-bottom: 0; }

        .badge-online {
            display: inline-flex;
            align-items: center;
            gap: 6px;
            background: rgba(16, 185, 129, 0.15);
            color: #34D399 !important;
            border: 1px solid rgba(16, 185, 129, 0.35);
            padding: 2px 9px;
            border-radius: 999px;
            font-size: 0.72rem;
            font-weight: 600;
        }

        .dot-pulse {
            width: 7px;
            height: 7px;
            background: #10B981;
            border-radius: 50%;
            display: inline-block;
        }

        /* === MAIN CONTAINER === */
        .block-container {
            max-width: 880px !important;
            padding-top: 2rem !important;
            padding-bottom: 6.5rem !important;
        }

        /* === HERO BANNER === */
        .hero-box {
            background: linear-gradient(135deg, #1E1E1E 0%, #242424 100%);
            border: 1px solid #333333;
            border-top: 3px solid #10B981;
            border-radius: 14px;
            padding: 1.5rem 1.75rem;
            margin-bottom: 1.5rem;
        }

        .hero-badge {
            display: inline-block;
            background: rgba(16, 185, 129, 0.14);
            color: #34D399 !important;
            border: 1px solid rgba(16, 185, 129, 0.3);
            font-size: 0.72rem;
            font-weight: 600;
            padding: 0.25rem 0.7rem;
            border-radius: 999px;
            margin-bottom: 0.65rem;
            letter-spacing: 0.02em;
        }

        .hero-title {
            font-size: 1.5rem;
            font-weight: 700;
            color: #FFFFFF !important;
            margin: 0 0 0.45rem 0;
            letter-spacing: -0.02em;
        }

        .hero-desc {
            font-size: 0.9rem;
            color: #CBD5E1 !important;
            margin: 0;
            line-height: 1.6;
        }

        /* === BUTTONS === */
        div[data-testid="stButton"] > button {
            background-color: #262626 !important;
            color: #F1F5F9 !important;
            border: 1px solid #3A3A3A !important;
            border-radius: 10px !important;
            padding: 0.6rem 0.9rem !important;
            font-size: 0.83rem !important;
            font-weight: 500 !important;
            text-align: left !important;
            transition: all 0.18s ease !important;
        }

        div[data-testid="stButton"] > button:hover {
            background-color: #2F2F2F !important;
            border-color: #10B981 !important;
            color: #FFFFFF !important;
        }

        section[data-testid="stSidebar"] div[data-testid="stButton"] > button {
            background-color: #065F46 !important;
            border: 1px solid #10B981 !important;
            color: #FFFFFF !important;
            font-weight: 600 !important;
            text-align: center !important;
            justify-content: center !important;
        }

        section[data-testid="stSidebar"] div[data-testid="stButton"] > button:hover {
            background-color: #047857 !important;
        }

        /* === CHAT BUBBLES === */
        .chat-row {
            display: flex;
            align-items: flex-start;
            gap: 12px;
            margin-bottom: 1.15rem;
        }

        .chat-row.user {
            flex-direction: row-reverse;
        }

        .avatar-circle {
            width: 36px;
            height: 36px;
            border-radius: 10px;
            display: flex;
            align-items: center;
            justify-content: center;
            flex-shrink: 0;
        }

        .avatar-bot {
            background: #1E2923;
            border: 1px solid #10B981;
        }

        .avatar-user {
            background: #2D2D2D;
            border: 1px solid #475569;
        }

        .bubble {
            max-width: 82%;
            padding: 0.9rem 1.15rem;
            border-radius: 14px;
            font-size: 0.92rem;
            line-height: 1.65;
        }

        .bubble-bot {
            background: #222222;
            border: 1px solid #333333;
            color: #F8FAFC !important;
            border-top-left-radius: 4px;
        }

        .bubble-user {
            background: #065F46;
            border: 1px solid #059669;
            color: #FFFFFF !important;
            border-top-right-radius: 4px;
        }

        .bubble-meta {
            font-size: 0.7rem;
            font-weight: 600;
            margin-bottom: 0.35rem;
            display: block;
            letter-spacing: 0.02em;
        }

        .meta-bot { color: #34D399 !important; }
        .meta-user { color: #A7F3D0 !important; text-align: right; }

        /* === EXPANDER REFERENSI === */
        [data-testid="stExpander"] {
            background-color: #1E1E1E !important;
            border: 1px solid #333333 !important;
            border-radius: 10px !important;
            margin-left: 48px;
            margin-top: -0.5rem;
            margin-bottom: 1.25rem;
            max-width: 76%;
        }

        [data-testid="stExpander"] summary,
        [data-testid="stExpander"] summary p {
            color: #94A3B8 !important;
            font-size: 0.8rem !important;
            font-weight: 500 !important;
        }

        /* === CHAT INPUT === */
        [data-testid="stChatInput"] {
            background-color: #242424 !important;
            border: 1px solid #3E3E3E !important;
            border-radius: 12px !important;
        }

        [data-testid="stChatInput"] textarea {
            color: #FFFFFF !important;
            caret-color: #10B981 !important;
        }

        [data-testid="stChatInput"] textarea::placeholder {
            color: #94A3B8 !important;
        }

        [data-testid="stChatInput"]:focus-within {
            border-color: #10B981 !important;
            box-shadow: 0 0 0 2px rgba(16, 185, 129, 0.2) !important;
        }

        #MainMenu {visibility: hidden;}
        footer {visibility: hidden;}
        </style>
        """,
        unsafe_allow_html=True,
    )