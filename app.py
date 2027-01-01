# -*- coding: utf-8 -*-
"""
Sistem Cerdas Prediksi & Rekomendasi Risiko Penyakit Jantung
=============================================================
Implementasi Predictive AI (Machine Learning scikit-learn/XGBoost) dan
Generative AI (Google Gemini LLM) Terintegrasi pada satu aplikasi Streamlit,
dilengkapi Sistem Autentikasi Google OAuth 2.0 (Single Sign-On / SSO).
"""
import asyncio
import base64
import hashlib
import html
import io
import json
import logging
import os
import sys
import textwrap

import joblib
import numpy as np
import pandas as pd
import streamlit as st

log = logging.getLogger("heart_screening_app")
_auth_init_error = False
_db_init_error = False

# ---------------------------------------------------------------------------
# Konfigurasi dasar & secret (.env)
# ---------------------------------------------------------------------------
try:
    from dotenv import load_dotenv
    load_dotenv(override=True)
except ImportError:
    pass

# Import modul manajemen autentikasi dan pemulihan kata sandi
_src_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "src")
if _src_dir not in sys.path:
    sys.path.insert(0, _src_dir)

try:
    import auth_manager
    auth_manager.init_users_db()
except Exception:
    log.exception("Inisialisasi autentikasi gagal.")
    _auth_init_error = True
    auth_manager = None


# Persistensi SQLite (riwayat pemeriksaan) + notifikasi WhatsApp gateway
try:
    import db_store
    db_store.init_db()
except Exception:
    log.exception("Inisialisasi basis data gagal.")
    _db_init_error = True
    db_store = None

try:
    import whatsapp_notifier
except Exception:
    whatsapp_notifier = None

# Router model AI multi-peran (gateway lokal 9Router; fallback: Gemini langsung)
try:
    import ai_router
except Exception:
    ai_router = None

if ai_router:
    print("[ROUTER] diagnostics:", ai_router.diagnose())

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash")
HAS_GENAI = False
if GEMINI_API_KEY and GEMINI_API_KEY != "ISI_API_KEY_ANDA_DISINI":
    try:
        import google.generativeai as genai
        genai.configure(api_key=GEMINI_API_KEY)
        HAS_GENAI = True
    except ImportError:
        pass

# Konfigurasi Google OAuth 2.0. Streamlit Cloud menyimpan nilainya di st.secrets,
# sedangkan pengembangan lokal biasanya memakai environment/.env.
def _oauth_setting(name: str, default: str = "") -> str:
    value = os.getenv(name, "").strip()
    if value:
        return value
    try:
        value = st.secrets.get(name, default)
    except Exception:
        value = default
    return str(value).strip()


GOOGLE_CLIENT_ID = _oauth_setting("GOOGLE_CLIENT_ID")
GOOGLE_CLIENT_SECRET = _oauth_setting("GOOGLE_CLIENT_SECRET")
REDIRECT_URI = (
    _oauth_setting("GOOGLE_REDIRECT_URI")
    or _oauth_setting("REDIRECT_URI")
    or "http://localhost:8501/"
)

HAS_GOOGLE_AUTH = False
oauth_client = None
if GOOGLE_CLIENT_ID and GOOGLE_CLIENT_SECRET and "contoh" not in GOOGLE_CLIENT_ID:
    try:
        from httpx_oauth.clients.google import GoogleOAuth2
        oauth_client = GoogleOAuth2(GOOGLE_CLIENT_ID, GOOGLE_CLIENT_SECRET)
        HAS_GOOGLE_AUTH = True
    except ImportError:
        pass

st.set_page_config(
    page_title="Sistem Cerdas Prediksi Risiko Penyakit Jantung",
    page_icon="❤️",
    layout="wide",
    initial_sidebar_state="expanded",
    menu_items={"About": "Sistem Cerdas Prediksi & Rekomendasi Risiko Penyakit Jantung — Predictive AI × Generative AI."},
)

if _auth_init_error:
    st.error("Layanan autentikasi tidak tersedia. Silakan coba lagi atau hubungi operator.")
if _db_init_error:
    st.error("Basis data tidak tersedia. Fitur riwayat/persistensi dinonaktifkan.")

# ---------------------------------------------------------------------------
# Tema UI/UX Presisi Tinggi & Responsif
# ---------------------------------------------------------------------------
is_authenticated = "user" in st.session_state

CUSTOM_CSS = f"""
<style>
/* ===== Google Fonts: Inter ===== */
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800;900&display=swap');

/* ===== Keyframe Animations ===== */
@keyframes fadeInUp {{
  from {{ opacity: 0; transform: translate3d(0, 20px, 0); }}
  to {{ opacity: 1; transform: translate3d(0, 0, 0); }}
}}
@keyframes fadeIn {{
  from {{ opacity: 0; }}
  to {{ opacity: 1; }}
}}
@keyframes scaleIn {{
  from {{ opacity: 0; transform: scale(0.95); }}
  to {{ opacity: 1; transform: scale(1); }}
}}
@keyframes slideInRight {{
  from {{ opacity: 0; transform: translate3d(30px, 0, 0); }}
  to {{ opacity: 1; transform: translate3d(0, 0, 0); }}
}}
@keyframes pulse-ring {{
  0% {{ box-shadow: 0 0 0 0 rgba(239, 68, 68, 0.4); }}
  70% {{ box-shadow: 0 0 0 10px rgba(239, 68, 68, 0); }}
  100% {{ box-shadow: 0 0 0 0 rgba(239, 68, 68, 0); }}
}}
@keyframes shimmer {{
  0% {{ background-position: -200% center; }}
  100% {{ background-position: 200% center; }}
}}
@keyframes popPill {{
  0% {{ transform: scale(0.92); opacity: 0.9; }}
  60% {{ transform: scale(1.04); opacity: 1; }}
  100% {{ transform: scale(1.0); }}
}}
@keyframes pulseEmoji {{
  0% {{ transform: scale(0.85); }}
  50% {{ transform: scale(1.15); }}
  100% {{ transform: scale(1.0); }}
}}
@keyframes float {{
  0%, 100% {{ transform: translateY(0px); }}
  50% {{ transform: translateY(-6px); }}
}}
@keyframes heartbeat {{
  0%, 100% {{ transform: scale(1); }}
  14% {{ transform: scale(1.1); }}
  28% {{ transform: scale(1); }}
  42% {{ transform: scale(1.08); }}
  70% {{ transform: scale(1); }}
}}

/* ===== Performa: hentikan animasi/transisi berat bila pengguna memilih reduced-motion ===== */
@media (prefers-reduced-motion: reduce) {{
  html {{ scroll-behavior: auto !important; }}
  *, *::before, *::after {{
    animation-duration: 0.001ms !important;
    animation-delay: 0ms !important;
    animation-iteration-count: 1 !important;
    transition-duration: 0.001ms !important;
    transition-delay: 0ms !important;
    scroll-behavior: auto !important;
  }}
}}

/* ===== Reset & Chrome Streamlit ===== */
#MainMenu {{visibility: hidden;}}
footer {{visibility: hidden;}}
[data-testid="stToolbar"] {{visibility: hidden;}}
[data-testid="stHeader"] {{background: transparent !important; min-height: 2.75rem !important; height: 2.75rem !important; padding: 0 !important;}}

/* ===== App shell: sidebar navy desktop / hamburger pada mobile ===== */
[data-testid="stSidebar"], section[data-testid="stSidebar"] {{
  background: linear-gradient(180deg, #061b3a 0%, #082650 52%, #04152f 100%) !important;
  border-right: 1px solid rgba(125, 211, 252, .16) !important;
}}
[data-testid="stSidebar"] > div:first-child {{
  background: transparent !important;
}}
[data-testid="stSidebar"] .stButton > button {{
  background: transparent !important;
  border: 1px solid transparent !important;
  color: #cbd5e1 !important;
  justify-content: flex-start !important;
  min-height: 42px !important;
  padding: .55rem .7rem !important;
  transition: background-color .18s ease, color .18s ease, transform .18s ease !important;
}}
[data-testid="stSidebar"] .stButton > button:hover {{
  background: rgba(14, 165, 233, .16) !important;
  color: #fff !important;
  transform: translateX(2px) !important;
}}
[data-testid="stSidebar"] .stCaption,
[data-testid="stSidebar"] p {{ color: #94a3b8 !important; }}
.sidebar-brand {{
  display:flex; align-items:center; gap:10px; padding:10px 4px 22px;
  color:#fff;
}}
.sidebar-brand img {{ width:38px; height:38px; object-fit:contain; }}
.sidebar-brand strong {{ display:block; font-size:.92rem; line-height:1.15; }}
.sidebar-brand span {{ display:block; color:#7dd3fc; font-size:.68rem; margin-top:3px; }}
.sidebar-section {{
  color:#7dd3fc; font-size:.68rem; font-weight:800; letter-spacing:.11em;
  text-transform:uppercase; margin:16px 0 6px;
}}
.sidebar-bottom {{ border-top:1px solid rgba(148,163,184,.24); margin-top:28px; padding-top:12px; }}
[data-testid="stSidebar"] .stButton > button[kind="primary"] {{
  background:#0ea5e9 !important; border-color:#38bdf8 !important; color:#fff !important;
  box-shadow:0 8px 18px rgba(14,165,233,.22) !important;
}}

/* Mengatur padding halaman agar luas dan leluasa */
.block-container {{
  padding-top: 0.8rem !important;
  padding-bottom: 2rem !important;
  padding-left: 2rem !important;
  padding-right: 2rem !important;
  max-width: 1540px !important;
}}

/* Hilangkan padding ekstra pada kolom bertingkat agar tidak menyempit */
div[data-testid="column"] div[data-testid="column"] {{
  padding: 0 !important;
}}

/* ===== Font & Background Utama ===== */
html, body, [class*="css"] {{
  font-family: 'Inter', -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif !important;
}}
.stApp {{
  background:
    radial-gradient(circle at 82% 86%, rgba(14, 165, 233, .23), transparent 26%),
    linear-gradient(135deg, #06345a 0%, #045a83 46%, #082a52 100%) !important;
  background-attachment: fixed !important;
  min-height: 100vh !important;
}}

/* ===== Performa & Fluiditas Global + Cegah Limpah Horizontal ===== */
html {{ scroll-behavior: smooth; -webkit-text-size-adjust: 100%; }}
*, *::before, *::after {{ box-sizing: border-box; }}
html, body {{ overflow-x: hidden; max-width: 100%; }}
#root, .stApp,
[data-testid="stAppViewContainer"],
[data-testid="stMain"],
[data-testid="stMainBlockContainer"],
.main {{ overflow-x: clip; max-width: 100vw; }}
.block-container {{ width: 100%; }}
img, video, canvas {{ max-width: 100%; height: auto; }}
svg {{ max-width: 100%; }}
* {{ -webkit-tap-highlight-color: transparent; }}
/* Hilangkan jeda-tap 300ms & tingkatkan responsivitas sentuh */
button, a, input, select, label, [role="button"], [role="tab"] {{
  touch-action: manipulation;
}}
/* Isyaratkan layer GPU untuk elemen yang sering bertransisi (halus, tanpa reflow) */
.hds-vital-card, .hds-summary-item, .stat-indicator-card,
.rekom-item, .hds-panel-card, .riwayat-stat-card {{
  will-change: transform;
  backface-visibility: hidden;
}}

/* ===== Top Navbar Bar ===== */
.navbar-box {{
  background: rgba(3, 26, 61, 0.94) !important;
  border: 1px solid rgba(125, 211, 252, .17) !important;
  border-radius: 16px !important;
  padding: 10px 20px !important;
  box-shadow: 0 12px 30px rgba(2, 12, 30, .24) !important;
  display: flex !important;
  align-items: center !important;
  justify-content: space-between !important;
  min-height: 68px !important;
  position: sticky !important;
  top: 0.5rem !important;
  z-index: 60 !important;
  margin-bottom: 14px !important;
  animation: fadeInUp 0.5s cubic-bezier(0.34, 1.56, 0.64, 1) !important;
}}
.brand-group {{
  display: flex;
  align-items: center;
  gap: 14px;
}}
.brand-icon {{
  display: flex;
  align-items: center;
  justify-content: center;
  flex-shrink: 0;
  animation: heartbeat 1.4s ease-in-out 1;
  filter: drop-shadow(0 2px 8px rgba(239,68,68,0.3));
}}
.brand-title {{
  font-size: 1.18rem !important;
  font-weight: 800 !important;
  color: #f8fafc !important;
  letter-spacing: -0.4px !important;
  line-height: 1.25 !important;
  background: none !important;
  -webkit-text-fill-color: #f8fafc !important;
}}
.brand-subtitle {{
  font-size: 0.80rem !important;
  font-weight: 500 !important;
  color: #7dd3fc !important;
  margin-top: 2px !important;
  display: flex !important;
  align-items: center !important;
  gap: 4px !important;
}}
.quick-links {{ display:flex; align-items:center; gap:4px; margin-left:auto; margin-right:18px; }}
.quick-links a {{ color:#cbd5e1; text-decoration:none; font-size:.82rem; font-weight:600; padding:7px 10px; border-radius:8px; transition:background-color .18s ease,color .18s ease; }}
.quick-links a:hover {{ background:rgba(14,165,233,.16); color:#fff; }}

/* ===== Navbar Tabs Styling (Segmented Pill Navbar) ===== */
div[data-testid="stTabs"] {{
  position: relative !important;
}}
div[data-testid="stTabs"] > div:first-child {{
  border-bottom: none !important;
  margin-bottom: 0 !important;
  padding: 0 !important;
}}

/* Hilangkan highlight bawaan Streamlit */
div[data-testid="stTabs"] [data-baseweb="tab-highlight"] {{
  display: none !important;
}}

/* Bar navigasi sebagai segmented control rapi di bawah navbar (hindari overlap) */
@media (min-width: 1024px) {{
  div[data-testid="stTabs"] [data-baseweb="tab-list"] {{
    position: static !important;
    background: #f1f5f9 !important;
    padding: 5px !important;
    border-radius: 14px !important;
    border: 1px solid #e2e8f0 !important;
    display: flex !important;
    width: fit-content !important;
    margin: 0 auto 20px auto !important;
    gap: 4px !important;
  }}

  .stTabs [data-baseweb="tab"] {{
    background: transparent !important;
    border: none !important;
    border-radius: 8px !important;
    padding: 6px 12px !important;
    color: #475467 !important;
    font-weight: 600 !important;
    font-size: 0.84rem !important;
    cursor: pointer !important;
    transition: background-color 0.16s ease,
                color 0.16s ease,
                border-color 0.16s ease,
                box-shadow 0.16s ease,
                transform 0.1s ease !important;
    display: inline-flex !important;
    align-items: center !important;
    gap: 6px !important;
  }}

  .stTabs [data-baseweb="tab"]:hover {{
    color: #0f172a !important;
    background: rgba(255, 255, 255, 0.8) !important;
  }}

  .stTabs [data-baseweb="tab"]:active {{
    transform: scale(0.93) !important;
    background-color: #bfdbfe !important;
    color: #1d4ed8 !important;
    box-shadow: 0 0 0 6px rgba(21, 112, 239, 0.35) !important;
    transition: none !important;
  }}

  .stTabs [aria-selected="true"] {{
    color: #ffffff !important;
    background: #0f2942 !important;
    font-weight: 700 !important;
    box-shadow: 0 4px 12px rgba(15, 41, 66, 0.25) !important;
    border: 1px solid #0f2942 !important;
    border-radius: 10px !important;
  }}
  .stTabs [aria-selected="true"] p {{
    color: #ffffff !important;
  }}
}}

@media (max-width: 1023px) {{
  div[data-testid="stTabs"] [data-baseweb="tab-list"] {{
    background: #f1f5f9 !important;
    padding: 5px !important;
    border-radius: 12px !important;
    border: 1px solid #e2e8f0 !important;
    display: flex !important;
    flex-wrap: wrap !important;
    gap: 4px !important;
    margin-bottom: 16px !important;
  }}

  .stTabs [data-baseweb="tab"] {{
    border-radius: 8px !important;
    padding: 8px 14px !important;
    font-size: 0.88rem !important;
    font-weight: 600 !important;
    color: #475467 !important;
    background: transparent !important;
    border: none !important;
    transition: background-color 0.16s ease,
                color 0.16s ease,
                border-color 0.16s ease,
                box-shadow 0.16s ease,
                transform 0.1s ease !important;
  }}

  .stTabs [data-baseweb="tab"]:active {{
    transform: scale(0.93) !important;
    background-color: #bfdbfe !important;
    color: #1d4ed8 !important;
    box-shadow: 0 0 0 6px rgba(21, 112, 239, 0.35) !important;
    transition: none !important;
  }}

  .stTabs [aria-selected="true"] {{
    color: #1570ef !important;
    background: #ffffff !important;
    font-weight: 700 !important;
    box-shadow: 0 1px 3px rgba(16, 24, 40, 0.1) !important;
  }}
}}

.stTabs [data-baseweb="tab"] p {{
  font-size: inherit !important;
  font-weight: inherit !important;
  color: inherit !important;
  margin: 0 !important;
}}

/* ===== Kartu & Container ===== */
div[data-testid="stVerticalBlockBorderWrapper"] {{
  background: rgba(255, 255, 255, 0.97) !important;
  border: 1px solid rgba(228, 231, 236, 0.8) !important;
  border-radius: 18px !important;
  box-shadow: 0 4px 20px rgba(16, 24, 40, 0.06), 0 1px 3px rgba(16, 24, 40, 0.04) !important;
  padding: 20px 22px !important;
  transition: box-shadow 0.3s ease, transform 0.2s ease !important;
}}
div[data-testid="stVerticalBlockBorderWrapper"]:hover {{
  box-shadow: 0 8px 30px rgba(16, 24, 40, 0.09), 0 2px 6px rgba(16, 24, 40, 0.05) !important;
}}
div[data-testid="stVerticalBlockBorderWrapper"] > div[data-testid="stVerticalBlock"] {{
  gap: 0.65rem !important;
}}

/* ===== Header Judul Kartu ===== */
.card-header {{
  display: flex;
  align-items: center;
  gap: 8px;
  font-size: 1.02rem;
  font-weight: 800;
  color: #101828;
  margin-bottom: 14px;
  padding-bottom: 10px;
  border-bottom: 1px solid #f2f4f7;
  white-space: nowrap;
  font-family: 'Inter', sans-serif;
}}
.card-header-plain {{
  font-size: 1.05rem;
  font-weight: 800;
  color: #101828;
  margin-bottom: 14px;
  font-family: 'Inter', sans-serif;
  background: linear-gradient(135deg, #101828 0%, #1d4ed8 100%);
  -webkit-background-clip: text;
  -webkit-text-fill-color: transparent;
  background-clip: text;
}}

/* ===== Form Labels & Rows ===== */
.field-label-top {{
  font-size: 0.84rem;
  font-weight: 600;
  color: #344054;
  margin-bottom: 4px;
}}
.row-label {{
  font-size: 0.80rem !important;
  font-weight: 500 !important;
  color: #344054 !important;
  line-height: 1.25 !important;
  height: 38px !important;
  display: flex !important;
  align-items: center !important;
  margin: 0 !important;
  white-space: nowrap !important;
}}

/* ===== Unit Box (mmHg, mg/dL, bpm) ===== */
.unit-badge {{
  background: #f2f4f7;
  border: 1px solid #d0d5dd;
  border-radius: 8px;
  height: 38px;
  display: flex;
  align-items: center;
  justify-content: center;
  font-size: 0.8rem;
  font-weight: 600;
  color: #475467;
  user-select: none;
  white-space: nowrap;
}}

/* ===== Form Controls (Input & Select) ===== */
.stNumberInput div[data-baseweb="input"],
.stNumberInput input,
.stSelectbox div[data-baseweb="select"] > div {{
  border-radius: 10px !important;
  height: 38px !important;
  min-height: 38px !important;
  font-size: 0.88rem !important;
  color: #101828 !important;
}}
.stNumberInput div[data-baseweb="input"],
.stSelectbox div[data-baseweb="select"] > div {{
  border: 1px solid #d0d5dd !important;
  background-color: #ffffff !important;
  box-shadow: none !important;
  transition: border-color 0.2s ease, box-shadow 0.2s ease !important;
}}
.stNumberInput div[data-baseweb="input"]:hover,
.stSelectbox div[data-baseweb="select"]:hover > div {{
  border-color: #1570ef !important;
  box-shadow: 0 0 0 3px rgba(21, 112, 239, 0.08) !important;
}}
.stNumberInput input {{
  padding-left: 10px !important;
  padding-right: 10px !important;
}}
[data-testid="stWidgetLabel"] {{
  min-height: 0 !important;
  margin-bottom: 2px !important;
}}
[data-testid="stWidgetLabel"] p {{
  font-size: 0.84rem !important;
  font-weight: 600 !important;
  color: #344054 !important;
}}

/* ===== Stepper Buttons (- dan +) dengan Efek Warna Membekas Sesaat ===== */
.stNumberInput button,
div[data-testid="stNumberInput"] button,
button[data-testid="stNumberInputStepDown"],
button[data-testid="stNumberInputStepUp"] {{
  height: 36px !important;
  width: 28px !important;
  border: none !important;
  background: transparent !important;
  color: #475467 !important;
  border-radius: 6px !important;
  transition: background-color 0.16s ease,
              color 0.16s ease,
              box-shadow 0.16s ease,
              transform 0.1s ease !important;
}}
.stNumberInput button:hover,
div[data-testid="stNumberInput"] button:hover,
button[data-testid="stNumberInputStepDown"]:hover,
button[data-testid="stNumberInputStepUp"]:hover {{
  background: #eff6ff !important;
  color: #1570ef !important;
}}
.stNumberInput button:active,
div[data-testid="stNumberInput"] button:active,
button[data-testid="stNumberInputStepDown"]:active,
button[data-testid="stNumberInputStepUp"]:active {{
  background-color: #1570ef !important;
  color: #ffffff !important;
  transform: scale(0.88) !important;
  box-shadow: 0 0 0 6px rgba(21, 112, 239, 0.38) !important;
  transition: none !important;
}}
.stNumberInput button:focus,
div[data-testid="stNumberInput"] button:focus {{
  outline: none !important;
}}

/* ===== Radio Segmented (Pria / Wanita) & Animasi Klik Warna-Warni ===== */
@keyframes popPill {{
  0% {{ transform: scale(0.92); opacity: 0.9; }}
  60% {{ transform: scale(1.04); opacity: 1; }}
  100% {{ transform: scale(1.0); }}
}}
@keyframes pulseEmoji {{
  0% {{ transform: scale(0.85); }}
  50% {{ transform: scale(1.15); }}
  100% {{ transform: scale(1.0); }}
}}
div[data-testid="stRadio"] [data-baseweb="radio"] > div:first-child {{
  display: none !important;
}}
.stRadio div[role="radiogroup"] {{
  display: flex !important;
  flex-direction: row !important;
  flex-wrap: nowrap !important;
  gap: 8px !important;
  width: 100% !important;
  margin-top: 2px !important;
}}
.stRadio label {{
  border: 1.5px solid #d0d5dd !important;
  border-radius: 8px !important;
  padding: 6px 8px !important;
  background-color: #ffffff !important;
  margin: 0 !important;
  cursor: pointer !important;
  white-space: nowrap !important;
  flex: 1 1 50% !important;
  text-align: center !important;
  justify-content: center !important;
  display: flex !important;
  align-items: center !important;
  transition: background 0.16s ease,
              background-color 0.16s ease,
              border-color 0.16s ease,
              box-shadow 0.16s ease,
              color 0.16s ease,
              transform 0.1s ease !important;
  position: relative !important;
  user-select: none !important;
}}

/* Tombol Pria (Opsi Pertama): Warna Biru Medis Maskulin & Kilau Membekas */
.stRadio label:first-of-type:hover {{
  border-color: #60a5fa !important;
  background-color: #eff6ff !important;
  transform: translateY(-1px) !important;
  box-shadow: 0 2px 6px rgba(37, 99, 235, 0.12) !important;
}}
.stRadio label:first-of-type:active {{
  transform: scale(0.92) !important;
  background-color: #bfdbfe !important;
  border-color: #1d4ed8 !important;
  box-shadow: 0 0 0 6px rgba(29, 78, 216, 0.35) !important;
  transition: none !important;
}}
.stRadio label:first-of-type[data-checked="true"],
.stRadio label:first-of-type:has(input:checked) {{
  background: linear-gradient(135deg, #1d4ed8 0%, #1570ef 100%) !important;
  border-color: #1d4ed8 !important;
  box-shadow: 0 0 0 3px rgba(21, 112, 239, 0.25), 0 4px 14px rgba(29, 78, 216, 0.38) !important;
  animation: popPill 0.26s cubic-bezier(0.34, 1.56, 0.64, 1) !important;
  transform: translateY(0) !important;
}}

/* Tombol Wanita (Opsi Kedua): Warna Rose / Pink Magenta & Kilau Membekas */
.stRadio label:last-of-type:hover {{
  border-color: #f472b6 !important;
  background-color: #fdf2f8 !important;
  transform: translateY(-1px) !important;
  box-shadow: 0 2px 6px rgba(225, 29, 72, 0.12) !important;
}}
.stRadio label:last-of-type:active {{
  transform: scale(0.92) !important;
  background-color: #fbcfe8 !important;
  border-color: #e11d48 !important;
  box-shadow: 0 0 0 6px rgba(225, 29, 72, 0.35) !important;
  transition: none !important;
}}
.stRadio label:last-of-type[data-checked="true"],
.stRadio label:last-of-type:has(input:checked) {{
  background: linear-gradient(135deg, #db2777 0%, #e11d48 100%) !important;
  border-color: #be123c !important;
  box-shadow: 0 0 0 3px rgba(225, 29, 72, 0.25), 0 4px 14px rgba(225, 29, 72, 0.38) !important;
  animation: popPill 0.26s cubic-bezier(0.34, 1.56, 0.64, 1) !important;
  transform: translateY(0) !important;
}}

.stRadio label[data-checked="true"] p,
.stRadio label:has(input:checked) p {{
  color: #ffffff !important;
  font-weight: 700 !important;
  animation: pulseEmoji 0.26s cubic-bezier(0.34, 1.56, 0.64, 1) !important;
}}
.stRadio label p {{
  white-space: nowrap !important;
  font-size: 0.82rem !important;
  color: #344054 !important;
  margin: 0 !important;
  display: inline-block !important;
  transition: color 0.18s ease, transform 0.18s ease !important;
}}
.stRadio label svg {{
  display: none !important;
}}

/* ===== Toggle Switch dengan Warna Membekas Sesaat ===== */
[data-testid="stToggle"] {{
  margin-top: 2px !important;
}}
[data-testid="stToggle"] span[data-baseweb="toggle"] {{
  background-color: #d0d5dd !important;
  transition: background-color 0.5s cubic-bezier(0.2, 0.8, 0.2, 1),
              box-shadow 0.7s cubic-bezier(0.2, 0.8, 0.2, 1) !important;
}}
[data-testid="stToggle"]:active span[data-baseweb="toggle"] {{
  box-shadow: 0 0 0 7px rgba(21, 112, 239, 0.35) !important;
  transition: none !important;
}}
[data-testid="stToggle"] [aria-checked="true"] span[data-baseweb="toggle"] {{
  background-color: #1570ef !important;
  box-shadow: 0 0 0 3px rgba(21, 112, 239, 0.25) !important;
}}
[data-testid="stToggle"] p {{
  font-size: 0.85rem !important;
  color: #344054 !important;
  font-weight: 500 !important;
}}

/* ===== Tombol Prediksi Utama & Tombol Utama Streamlit ===== */
button[kind="primary"],
button[data-testid="baseButton-primary"],
div[data-testid="stButton"] > button[kind="primary"] {{
  background: linear-gradient(135deg, #0d1527 0%, #1a253c 100%) !important;
  color: #ffffff !important;
  border: 1.5px solid transparent !important;
  border-radius: 12px !important;
  font-size: 0.95rem !important;
  font-weight: 700 !important;
  padding: 0.75rem 1.4rem !important;
  box-shadow: 0 4px 16px rgba(13, 21, 39, 0.3), 0 2px 6px rgba(13, 21, 39, 0.15) !important;
  transition: all 0.3s cubic-bezier(0.2, 0.8, 0.2, 1) !important;
  letter-spacing: 0.3px !important;
  margin-top: 4px !important;
  position: relative !important;
  font-family: 'Inter', sans-serif !important;
}}
button[kind="primary"]:hover,
button[data-testid="baseButton-primary"]:hover {{
  background: linear-gradient(135deg, #1a253c 0%, #243052 100%) !important;
  transform: translateY(-2px) !important;
  box-shadow: 0 8px 24px rgba(13, 21, 39, 0.35), 0 4px 12px rgba(13, 21, 39, 0.2) !important;
}}
button[kind="primary"]:active,
button[data-testid="baseButton-primary"]:active {{
  transform: scale(0.96) !important;
  background: linear-gradient(135deg, #1570ef 0%, #0052cc 100%) !important;
  border-color: #1570ef !important;
  color: #ffffff !important;
  box-shadow: 0 0 0 8px rgba(21, 112, 239, 0.35), 0 4px 16px rgba(21, 112, 239, 0.4) !important;
  transition: none !important;
}}
button[kind="primary"]:focus,
button[data-testid="baseButton-primary"]:focus {{
  outline: none !important;
}}

/* ===== Tombol Sekunder & Semua Tombol Lainnya (Demo, Tamu, Upload, Unduh, dsb) ===== */
button[kind="secondary"],
button[data-testid="baseButton-secondary"],
div[data-testid="stButton"] > button:not([kind="primary"]):not([data-testid="baseButton-primary"]),
div[data-testid="stDownloadButton"] button,
div[data-testid="stFileUploader"] button {{
  border-radius: 10px !important;
  font-weight: 600 !important;
  border: 1.5px solid #d0d5dd !important;
  background-color: #ffffff !important;
  color: #344054 !important;
  transition: background 0.16s ease,
              background-color 0.16s ease,
              border-color 0.16s ease,
              box-shadow 0.16s ease,
              color 0.16s ease,
              transform 0.12s ease !important;
}}
button[kind="secondary"]:hover,
button[data-testid="baseButton-secondary"]:hover,
div[data-testid="stButton"] > button:not([kind="primary"]):not([data-testid="baseButton-primary"]):hover,
div[data-testid="stDownloadButton"] button:hover,
div[data-testid="stFileUploader"] button:hover {{
  background-color: #f8fafc !important;
  border-color: #98a2b3 !important;
  color: #101828 !important;
  transform: translateY(-1px) !important;
  box-shadow: 0 2px 6px rgba(16, 24, 40, 0.08) !important;
}}
button[kind="secondary"]:active,
button[data-testid="baseButton-secondary"]:active,
div[data-testid="stButton"] > button:not([kind="primary"]):not([data-testid="baseButton-primary"]):active,
div[data-testid="stDownloadButton"] button:active,
div[data-testid="stFileUploader"] button:active {{
  transform: scale(0.96) !important;
  background-color: #dbeafe !important;
  border-color: #1570ef !important;
  color: #1570ef !important;
  box-shadow: 0 0 0 6px rgba(21, 112, 239, 0.35) !important;
  transition: none !important;
}}

/* ===== Gauge Section Styling ===== */
.gauge-card-content {{
  display: flex;
  align-items: center;
  gap: 16px;
  margin: 8px 0 14px;
  animation: fadeIn 0.5s ease;
}}
.gauge-visual {{
  flex: 0 0 150px;
  width: 150px;
}}
.gauge-svg {{
  width: 100%;
  height: auto;
  overflow: visible;
  filter: drop-shadow(0 4px 12px rgba(0,0,0,0.08));
}}
.gauge-center-text {{
  font-size: 2.0rem;
  font-weight: 900;
  fill: #101828;
  font-family: 'Inter', sans-serif;
}}
.gauge-info {{
  flex: 1;
  min-width: 150px;
  animation: slideInRight 0.5s ease;
}}
.gauge-headline {{
  font-size: 1.05rem;
  font-weight: 800;
  letter-spacing: 0.3px;
  margin-bottom: 6px;
  white-space: normal;
  line-height: 1.35;
  font-family: 'Inter', sans-serif;
}}
.gauge-description {{
  font-size: 0.86rem;
  color: #475467;
  line-height: 1.5;
  margin: 0;
}}

/* ===== Expander Ringkas Model dengan Efek Warna Klik Membekas Sesaat ===== */
[data-testid="stExpander"] {{
  border: 1px solid #d0d7de !important;
  border-radius: 8px !important;
  background: #f6f8fa !important;
  box-shadow: none !important;
  margin-top: 8px !important;
}}
[data-testid="stExpander"] details {{
  border: none !important;
}}
[data-testid="stExpander"] summary {{
  padding: 8px 14px !important;
  border-radius: 8px !important;
  background: #f6f8fa !important;
  cursor: pointer !important;
  transition: background-color 0.16s ease,
              color 0.16s ease,
              box-shadow 0.16s ease,
              transform 0.1s ease !important;
}}
[data-testid="stExpander"] summary:hover {{
  background: #eff6ff !important;
}}
[data-testid="stExpander"] summary:active {{
  transform: scale(0.98) !important;
  background-color: #dbeafe !important;
  color: #1d4ed8 !important;
  box-shadow: 0 0 0 6px rgba(21, 112, 239, 0.32) !important;
  transition: none !important;
}}
[data-testid="stExpander"] details[open] > summary {{
  background: #eff6ff !important;
  color: #1570ef !important;
  border-bottom: 1px solid #d0d7de !important;
}}
[data-testid="stExpander"] summary p {{
  font-size: 0.84rem !important;
  font-weight: 600 !important;
  color: #24292f !important;
}}

/* ===== Rekomendasi Grid & Items ===== */
.rekom-container {{
  display: flex;
  flex-direction: column;
  gap: 10px;
  margin-top: 8px;
}}
.rekom-item {{
  display: flex;
  align-items: flex-start;
  gap: 14px;
  background: linear-gradient(135deg, #ffffff 0%, #fafbff 100%);
  border: 1px solid #e8ecf4;
  border-radius: 14px;
  padding: 14px 16px;
  box-shadow: 0 2px 8px rgba(16, 24, 40, 0.04);
  transition: transform 0.2s ease, box-shadow 0.2s ease;
}}
.rekom-item:hover {{
  transform: translateY(-1px);
  box-shadow: 0 4px 16px rgba(16, 24, 40, 0.08);
}}
.rekom-icon-box {{
  width: 44px;
  height: 44px;
  border-radius: 12px;
  background: #f2f4f7;
  display: flex;
  align-items: center;
  justify-content: center;
  font-size: 1.4rem;
  flex-shrink: 0;
  box-shadow: 0 2px 6px rgba(0,0,0,0.06);
}}
.rekom-text-box {{
  flex: 1;
}}
.rekom-title {{
  font-size: 0.90rem;
  font-weight: 700;
  color: #101828;
  margin-bottom: 4px;
  font-family: 'Inter', sans-serif;
}}
.rekom-desc {{
  font-size: 0.83rem;
  color: #475467;
  line-height: 1.55;
  margin: 0;
}}

/* ===== Banner Peringatan Bawah ===== */
.disclaimer-banner {{
  display: flex;
  align-items: center;
  gap: 12px;
  margin-top: 24px;
  background: linear-gradient(135deg, #fff5f5 0%, #fee4e2 100%);
  border: 1px solid #fecdca;
  border-radius: 14px;
  padding: 14px 20px;
  font-size: 0.88rem;
  color: #101828;
  line-height: 1.5;
  box-shadow: 0 2px 8px rgba(239, 68, 68, 0.06);
}}
.disclaimer-banner b {{
  font-weight: 800;
}}

/* ===== Halaman Login UI ===== */
.login-hero {{
  background: linear-gradient(145deg, #0f172a 0%, #1e3a8a 50%, #1d4ed8 100%);
  border-radius: 24px 24px 0 0;
  padding: 36px 32px 32px;
  text-align: center;
  position: relative;
  overflow: hidden;
}}
.login-hero::before {{
  content: '';
  position: absolute;
  top: -50%;
  left: -50%;
  width: 200%;
  height: 200%;
  background: radial-gradient(circle at 30% 40%, rgba(99, 102, 241, 0.3) 0%, transparent 50%),
              radial-gradient(circle at 70% 70%, rgba(236, 72, 153, 0.2) 0%, transparent 50%);
  pointer-events: none;
}}
.login-hero-icon {{
  display: flex;
  justify-content: center;
  margin-bottom: 18px;
  animation: float 1.6s ease-in-out 1;
  position: relative;
  z-index: 1;
}}
.login-hero-title {{
  font-size: 1.5rem;
  font-weight: 900;
  color: #ffffff;
  margin-bottom: 8px;
  letter-spacing: -0.5px;
  font-family: 'Inter', sans-serif;
  position: relative;
  z-index: 1;
}}
.login-hero-subtitle {{
  font-size: 0.88rem;
  color: rgba(255, 255, 255, 0.75);
  line-height: 1.5;
  position: relative;
  z-index: 1;
}}
.login-body {{
  background: #ffffff;
  border-radius: 0 0 24px 24px;
  padding: 28px 32px 32px;
  border: 1px solid #e2e8f0;
  border-top: none;
}}
.login-card {{
  background: transparent;
  border: none;
  border-radius: 24px;
  max-width: 480px;
  margin: 40px auto 20px;
  text-align: center;
  overflow: hidden;
  box-shadow: 0 20px 60px -15px rgba(0, 0, 0, 0.15), 0 8px 20px -8px rgba(0, 0, 0, 0.1);
  animation: scaleIn 0.5s cubic-bezier(0.34, 1.56, 0.64, 1);
}}
.login-header-icon {{
  display: flex;
  justify-content: center;
  margin-bottom: 16px;
}}
.login-title {{
  font-size: 1.35rem;
  font-weight: 800;
  color: #0f172a;
  margin-bottom: 6px;
  letter-spacing: -0.2px;
  font-family: 'Inter', sans-serif;
}}
.login-subtitle {{
  font-size: 0.88rem;
  color: #64748b;
  line-height: 1.5;
  margin-bottom: 24px;
}}
.google-login-btn {{
  display: inline-flex;
  align-items: center;
  justify-content: center;
  gap: 12px;
  width: 100%;
  background: #ffffff;
  color: #1f1f1f;
  border: 1px solid #747775;
  border-radius: 20px;
  padding: 10px 20px;
  font-size: 0.95rem;
  font-weight: 600;
  text-decoration: none;
  box-shadow: 0 1px 3px rgba(0, 0, 0, 0.08);
  transition: background-color 0.16s ease,
              border-color 0.16s ease,
              box-shadow 0.16s ease,
              color 0.16s ease,
              transform 0.1s ease !important;
  cursor: pointer;
  box-sizing: border-box;
}}
.google-login-btn:hover {{
  background: #f8fafd;
  border-color: #1a73e8;
  box-shadow: 0 2px 6px rgba(26, 115, 232, 0.15);
  color: #1a73e8;
}}
.google-login-btn:active {{
  transform: scale(0.96) !important;
  background-color: #e8f0fe !important;
  border-color: #1a73e8 !important;
  color: #1a73e8 !important;
  box-shadow: 0 0 0 6px rgba(26, 115, 232, 0.35) !important;
  transition: none !important;
}}
.login-footer-note {{
  margin-top: 24px;
  padding-top: 16px;
  border-top: 1px solid #f1f5f9;
  font-size: 0.78rem;
  color: #94a3b8;
  line-height: 1.4;
}}
.google-login-btn-modern {{
  display: flex !important;
  align-items: center !important;
  justify-content: center !important;
  gap: 12px !important;
  width: 100% !important;
  background: #ffffff !important;
  color: #1e293b !important;
  border: 1.5px solid #d0d7de !important;
  border-radius: 26px !important;
  padding: 10px 20px !important;
  font-size: 0.94rem !important;
  font-weight: 600 !important;
  text-decoration: none !important;
  box-shadow: 0 2px 6px rgba(0, 0, 0, 0.04) !important;
  transition: all 0.2s ease !important;
  box-sizing: border-box !important;
  height: 44px !important;
}}
.google-login-btn-modern:hover {{
  background: #f8fafc !important;
  border-color: #0a7295 !important;
  color: #0a7295 !important;
  box-shadow: 0 4px 12px rgba(10, 114, 149, 0.15) !important;
  transform: translateY(-1px) !important;
}}
.modern-login-card {{
  background: #ffffff !important;
  border-radius: 28px !important;
  box-shadow: 0 20px 50px -12px rgba(12, 49, 80, 0.14), 0 4px 16px rgba(0, 0, 0, 0.03) !important;
  border: 1px solid rgba(226, 232, 240, 0.85) !important;
  padding: 32px 30px 24px !important;
  max-width: 440px !important;
  margin: 0 auto !important;
}}

/* ===== Profil Akun Google di Pojok Landing Page / Navbar ===== */
.user-corner-box {{
  display: flex !important;
  align-items: center !important;
  gap: 10px !important;
  background: linear-gradient(135deg, #f8fafc, #f0f4ff) !important;
  border: 1px solid #e2e8f0 !important;
  border-radius: 30px !important;
  padding: 4px 12px 4px 5px !important;
  box-shadow: 0 2px 8px rgba(16, 24, 40, 0.07) !important;
  flex-shrink: 0 !important;
  margin-left: auto !important;
  animation: fadeIn 0.4s ease !important;
}}
.user-corner-avatar {{
  width: 36px !important;
  height: 36px !important;
  border-radius: 50% !important;
  border: 2px solid #1570ef !important;
  object-fit: cover !important;
  flex-shrink: 0 !important;
}}
.user-corner-avatar-placeholder {{
  width: 36px !important;
  height: 36px !important;
  border-radius: 50% !important;
  background: #e0f2fe !important;
  color: #0284c7 !important;
  display: flex !important;
  align-items: center !important;
  justify-content: center !important;
  font-size: 1.1rem !important;
  flex-shrink: 0 !important;
}}
.user-corner-info {{
  display: flex !important;
  flex-direction: column !important;
  line-height: 1.15 !important;
  max-width: 130px !important;
}}
.user-corner-name {{
  font-size: 0.84rem !important;
  font-weight: 700 !important;
  color: #0f172a !important;
  white-space: nowrap !important;
  overflow: hidden !important;
  text-overflow: ellipsis !important;
}}
.user-corner-status {{
  font-size: 0.70rem !important;
  font-weight: 600 !important;
  color: #16a34a !important;
  white-space: nowrap !important;
}}
.user-corner-logout-btn {{
  display: inline-flex !important;
  align-items: center !important;
  gap: 4px !important;
  background: #ffffff !important;
  color: #dc2626 !important;
  border: 1px solid #fecaca !important;
  border-radius: 16px !important;
  padding: 4px 9px !important;
  font-size: 0.75rem !important;
  font-weight: 600 !important;
  text-decoration: none !important;
  cursor: pointer !important;
  transition: background-color 0.16s ease,
              border-color 0.16s ease,
              box-shadow 0.16s ease,
              color 0.16s ease,
              transform 0.1s ease !important;
  white-space: nowrap !important;
}}
.user-corner-logout-btn:hover {{
  background: #fee2e2 !important;
  border-color: #ef4444 !important;
  color: #b91c1c !important;
}}
.user-corner-logout-btn:active {{
  transform: scale(0.92) !important;
  background-color: #ef4444 !important;
  color: #ffffff !important;
  border-color: #dc2626 !important;
  box-shadow: 0 0 0 6px rgba(239, 68, 68, 0.4) !important;
  transition: none !important;
}}
.google-corner-login-btn {{
  display: inline-flex !important;
  align-items: center !important;
  gap: 8px !important;
  background: #ffffff !important;
  color: #1f1f1f !important;
  border: 1px solid #747775 !important;
  border-radius: 20px !important;
  padding: 6px 14px !important;
  font-size: 0.82rem !important;
  font-weight: 600 !important;
  text-decoration: none !important;
  box-shadow: 0 1px 2px rgba(0, 0, 0, 0.06) !important;
  transition: background-color 0.16s ease,
              border-color 0.16s ease,
              box-shadow 0.16s ease,
              color 0.16s ease,
              transform 0.1s ease !important;
  cursor: pointer !important;
  white-space: nowrap !important;
}}
.google-corner-login-btn:hover {{
  background: #f8fafd !important;
  border-color: #1a73e8 !important;
  color: #1a73e8 !important;
  box-shadow: 0 2px 4px rgba(26, 115, 232, 0.15) !important;
}}
.google-corner-login-btn:active {{
  transform: scale(0.94) !important;
  background-color: #e8f0fe !important;
  border-color: #1a73e8 !important;
  color: #1a73e8 !important;
  box-shadow: 0 0 0 6px rgba(26, 115, 232, 0.35) !important;
  transition: none !important;
}}

/* ===== Halaman Login UI Lanjutan ===== */
.auth-divider {{
  display: flex !important;
  align-items: center !important;
  text-align: center !important;
  color: #94a3b8 !important;
  font-size: 0.78rem !important;
  font-weight: 600 !important;
  text-transform: uppercase !important;
  letter-spacing: 0.5px !important;
  margin: 18px 0 !important;
}}
.auth-divider::before,
.auth-divider::after {{
  content: '' !important;
  flex: 1 !important;
  border-bottom: 1px solid #e2e8f0 !important;
}}
.auth-divider:not(:empty)::before {{
  margin-right: .75em !important;
}}
.auth-divider:not(:empty)::after {{
  margin-left: .75em !important;
}}
.auth-trust-box {{
  background: #f8fafc !important;
  border: 1px solid #e2e8f0 !important;
  border-radius: 12px !important;
  padding: 12px 14px !important;
  margin-top: 18px !important;
  text-align: center !important;
}}
.auth-trust-badges {{
  display: flex !important;
  justify-content: center !important;
  align-items: center !important;
  gap: 12px !important;
  flex-wrap: wrap !important;
  font-size: 0.76rem !important;
  font-weight: 600 !important;
  color: #475467 !important;
  margin-bottom: 6px !important;
}}
.auth-trust-note {{
  font-size: 0.73rem !important;
  color: #64748b !important;
  line-height: 1.4 !important;
  margin: 0 !important;
}}

/* ===== Dashboard Klinis Modern (Halaman Hasil: Profil + Ringkasan + Ring Gauge) ===== */
.hds-panel-card {{
  background: #ffffff !important;
  border: 1px solid #e6ecf4 !important;
  border-radius: 24px !important;
  padding: 18px 20px !important;
  box-shadow: 0 10px 30px -14px rgba(10, 114, 149, 0.18) !important;
  animation: fadeInUp 0.5s ease !important;
}}
.hds-section-title {{
  display: flex !important;
  align-items: center !important;
  gap: 9px !important;
  font-size: 1.02rem !important;
  font-weight: 800 !important;
  color: #0f172a !important;
  margin-bottom: 14px !important;
  font-family: 'Inter', sans-serif !important;
  letter-spacing: -0.2px !important;
}}
.hds-badge-soft {{
  margin-left: auto !important;
  background: #E0F2FE !important;
  color: #0A7295 !important;
  border: 1px solid #BAE6FD !important;
  border-radius: 20px !important;
  padding: 3px 12px !important;
  font-size: 0.72rem !important;
  font-weight: 700 !important;
  white-space: nowrap !important;
}}

/* ----- Left Sidebar: Kartu Profil Pasien ----- */
.hds-profile-card {{
  background: #ffffff !important;
  border: 1px solid #e2e8f0 !important;
  border-radius: 24px !important;
  overflow: hidden !important;
  box-shadow: 0 14px 36px -16px rgba(10, 114, 149, 0.26) !important;
  animation: fadeInUp 0.45s ease !important;
}}
.hds-profile-head {{
  background: linear-gradient(150deg, #0A7295 0%, #0EA5E9 100%) !important;
  padding: 24px 18px 22px !important;
  text-align: center !important;
  position: relative !important;
}}
.hds-avatar {{
  width: 88px !important;
  height: 88px !important;
  border-radius: 50% !important;
  background: #ffffff !important;
  margin: 0 auto !important;
  display: flex !important;
  align-items: center !important;
  justify-content: center !important;
  box-shadow: 0 8px 22px rgba(2, 6, 23, 0.28) !important;
  border: 3px solid rgba(255, 255, 255, 0.85) !important;
}}
.hds-profile-head .hds-name {{
  color: #ffffff !important;
  font-size: 1.12rem !important;
  font-weight: 800 !important;
  margin-top: 12px !important;
  letter-spacing: -0.2px !important;
  word-break: break-word !important;
}}
.hds-profile-head .hds-role {{
  color: rgba(255, 255, 255, 0.85) !important;
  font-size: 0.74rem !important;
  font-weight: 600 !important;
  margin-top: 3px !important;
}}
.hds-profile-body {{ padding: 6px 16px 18px !important; }}
.hds-meta-row {{
  display: flex !important;
  align-items: flex-start !important;
  gap: 10px !important;
  padding: 11px 2px !important;
  border-bottom: 1px dashed #e6ecf3 !important;
}}
.hds-meta-row:last-of-type {{ border-bottom: none !important; }}
.hds-meta-ico {{
  width: 32px !important;
  height: 32px !important;
  border-radius: 10px !important;
  background: #E0F2FE !important;
  color: #0A7295 !important;
  display: flex !important;
  align-items: center !important;
  justify-content: center !important;
  font-size: 0.98rem !important;
  flex-shrink: 0 !important;
}}
.hds-meta-label {{
  font-size: 0.66rem !important;
  color: #64748b !important;
  font-weight: 700 !important;
  text-transform: uppercase !important;
  letter-spacing: 0.4px !important;
}}
.hds-meta-val {{
  font-size: 0.86rem !important;
  color: #0f172a !important;
  font-weight: 700 !important;
  word-break: break-word !important;
  line-height: 1.35 !important;
}}
.hds-tag {{
  display: flex !important;
  align-items: center !important;
  justify-content: center !important;
  gap: 6px !important;
  border-radius: 20px !important;
  padding: 8px 12px !important;
  font-size: 0.78rem !important;
  font-weight: 800 !important;
  margin-top: 14px !important;
  border: 1px solid transparent !important;
}}

/* ----- Main Top: Kartu Ringkasan Parameter ----- */
.hds-summary-card {{
  background: #ffffff !important;
  border: 1px solid #e6ecf4 !important;
  border-radius: 24px !important;
  padding: 18px 20px !important;
  box-shadow: 0 8px 26px -14px rgba(10, 114, 149, 0.16) !important;
  margin-bottom: 16px !important;
  animation: fadeInUp 0.5s ease !important;
}}
.hds-summary-grid {{
  display: grid !important;
  grid-template-columns: repeat(4, 1fr) !important;
  gap: 12px !important;
}}
.hds-summary-item {{
  display: flex !important;
  align-items: center !important;
  gap: 12px !important;
  background: linear-gradient(135deg, #f8fbff 0%, #eef6fd 100%) !important;
  border: 1px solid #e0ecf7 !important;
  border-radius: 16px !important;
  padding: 14px 16px !important;
  transition: transform 0.2s ease, box-shadow 0.2s ease !important;
}}
.hds-summary-item:hover {{
  transform: translateY(-2px) !important;
  box-shadow: 0 10px 22px -12px rgba(10, 114, 149, 0.30) !important;
}}
.hds-summary-ico {{
  width: 44px !important;
  height: 44px !important;
  border-radius: 12px !important;
  display: flex !important;
  align-items: center !important;
  justify-content: center !important;
  font-size: 1.3rem !important;
  background: #ffffff !important;
  box-shadow: 0 3px 9px rgba(10, 114, 149, 0.14) !important;
  flex-shrink: 0 !important;
}}
.hds-summary-label {{
  font-size: 0.72rem !important;
  color: #64748b !important;
  font-weight: 700 !important;
}}
.hds-summary-val {{
  font-size: 1.12rem !important;
  color: #0f172a !important;
  font-weight: 900 !important;
  font-family: 'Inter', sans-serif !important;
  line-height: 1.2 !important;
}}
.hds-summary-unit {{
  font-size: 0.68rem !important;
  font-weight: 700 !important;
  color: #64748b !important;
}}

/* ----- Ring Gauge Sirkular ----- */
.hds-ring-wrap {{
  display: flex !important;
  justify-content: center !important;
  align-items: center !important;
  padding: 6px 0 4px !important;
}}
.hds-ring-svg {{
  width: 210px !important;
  max-width: 76% !important;
  height: auto !important;
  overflow: visible !important;
  filter: drop-shadow(0 10px 20px rgba(10, 114, 149, 0.16)) !important;
}}
.hds-ring-track {{ fill: none !important; stroke: #eef2f6 !important; stroke-width: 13 !important; }}
.hds-ring-fill {{
  fill: none !important;
  stroke-width: 13 !important;
  stroke-linecap: round !important;
  transform: rotate(-90deg) !important;
  transform-origin: 70px 70px !important;
  transition: stroke-dashoffset 0.9s cubic-bezier(0.22, 1, 0.36, 1) !important;
}}
.hds-ring-value {{
  font-size: 1.9rem !important;
  font-weight: 900 !important;
  fill: #0f172a !important;
  font-family: 'Inter', sans-serif !important;
}}
.hds-ring-caption {{
  font-size: 0.52rem !important;
  font-weight: 800 !important;
  fill: #94a3b8 !important;
  letter-spacing: 1.6px !important;
  font-family: 'Inter', sans-serif !important;
}}
.hds-gauge-verdict {{ text-align: center !important; margin-top: 4px !important; }}
.hds-gauge-badge {{
  font-size: 1.0rem !important;
  font-weight: 900 !important;
  letter-spacing: 0.4px !important;
  font-family: 'Inter', sans-serif !important;
}}
.hds-gauge-pesan {{
  font-size: 0.82rem !important;
  color: #475569 !important;
  line-height: 1.55 !important;
  margin: 6px auto 0 !important;
  max-width: 380px !important;
}}

/* ----- Kartu Indikator Vital ----- */
.hds-vital-grid {{
  display: grid !important;
  grid-template-columns: repeat(3, 1fr) !important;
  gap: 10px !important;
  margin-top: 16px !important;
}}
.hds-vital-card {{
  background: #ffffff !important;
  border: 1px solid #e6ecf4 !important;
  border-top: 3px solid #0EA5E9 !important;
  border-radius: 14px !important;
  padding: 12px 10px !important;
  text-align: center !important;
  box-shadow: 0 4px 14px -8px rgba(16, 24, 40, 0.12) !important;
  transition: transform 0.2s ease, box-shadow 0.2s ease !important;
}}
.hds-vital-card:hover {{
  transform: translateY(-2px) !important;
  box-shadow: 0 8px 18px -8px rgba(16, 24, 40, 0.18) !important;
}}
.hds-vital-ico {{ font-size: 1.2rem !important; }}
.hds-vital-label {{
  font-size: 0.66rem !important;
  color: #64748b !important;
  font-weight: 700 !important;
  margin-top: 3px !important;
}}
.hds-vital-value {{
  font-size: 1.0rem !important;
  color: #0f172a !important;
  font-weight: 900 !important;
  font-family: 'Inter', sans-serif !important;
  margin-top: 2px !important;
}}
.hds-vital-status {{ font-size: 0.70rem !important; font-weight: 800 !important; }}
@media (max-width: 860px) {{
  .hds-summary-grid {{ grid-template-columns: repeat(2, 1fr) !important; }}
  .hds-vital-grid {{ grid-template-columns: repeat(3, 1fr) !important; }}
}}

/* ===== Output Page UI ===== */
.patient-summary-box {{
  background: linear-gradient(135deg, rgba(255, 255, 255, 0.98) 0%, rgba(239, 246, 255, 0.5) 100%) !important;
  border: 1px solid rgba(228, 231, 236, 0.9) !important;
  border-radius: 18px !important;
  padding: 16px 20px !important;
  margin-bottom: 20px !important;
  box-shadow: 0 4px 16px rgba(16, 24, 40, 0.06) !important;
  animation: fadeInUp 0.4s ease !important;
}}
.patient-summary-header {{
  display: flex !important;
  align-items: center !important;
  justify-content: space-between !important;
  margin-bottom: 10px !important;
  flex-wrap: wrap !important;
  gap: 8px !important;
}}
.patient-title-group {{
  display: flex !important;
  align-items: center !important;
  gap: 10px !important;
}}
.patient-title-text {{
  font-size: 1.08rem !important;
  font-weight: 800 !important;
  color: #0f172a !important;
}}
.patient-badge-chip {{
  display: inline-flex !important;
  align-items: center !important;
  gap: 6px !important;
  background: #eff6ff !important;
  border: 1px solid #bfdbfe !important;
  border-radius: 20px !important;
  padding: 4px 12px !important;
  font-size: 0.80rem !important;
  font-weight: 700 !important;
  color: #1d4ed8 !important;
}}
.chips-flex-row {{
  display: flex !important;
  flex-wrap: wrap !important;
  gap: 8px !important;
}}
.param-chip {{
  background: #f8fafc !important;
  border: 1px solid #e2e8f0 !important;
  border-radius: 8px !important;
  padding: 6px 12px !important;
  font-size: 0.80rem !important;
  color: #334155 !important;
  display: inline-flex !important;
  align-items: center !important;
  gap: 6px !important;
}}
.param-chip b {{
  color: #0f172a !important;
  font-weight: 700 !important;
}}
.stat-indicator-grid {{
  display: grid !important;
  grid-template-columns: repeat(auto-fit, minmax(130px, 1fr)) !important;
  gap: 8px !important;
  margin-top: 12px !important;
}}
.stat-indicator-card {{
  background: linear-gradient(135deg, #f8fafc 0%, #f0f4ff 100%) !important;
  border: 1px solid #e2e8f0 !important;
  border-radius: 12px !important;
  padding: 10px 12px !important;
  text-align: center !important;
  transition: transform 0.2s ease, box-shadow 0.2s ease !important;
}}
.stat-indicator-card:hover {{
  transform: translateY(-2px) !important;
  box-shadow: 0 4px 14px rgba(16, 24, 40, 0.09) !important;
}}
.stat-indicator-label {{
  font-size: 0.72rem !important;
  font-weight: 600 !important;
  color: #64748b !important;
  margin-bottom: 3px !important;
}}
.stat-indicator-value {{
  font-size: 0.92rem !important;
  font-weight: 900 !important;
  color: #0f172a !important;
  font-family: 'Inter', sans-serif !important;
}}

/* ===== Streamlit Metrics Upgrade ===== */
[data-testid="stMetric"] {{
  background: rgba(255, 255, 255, 0.9) !important;
  border: 1px solid rgba(228, 231, 236, 0.8) !important;
  border-radius: 14px !important;
  padding: 12px 16px !important;
  box-shadow: 0 2px 8px rgba(16, 24, 40, 0.05) !important;
}}
[data-testid="stMetricLabel"] p {{
  font-size: 0.82rem !important;
  font-weight: 600 !important;
  color: #64748b !important;
}}
[data-testid="stMetricValue"] {{
  font-family: 'Inter', sans-serif !important;
  font-weight: 900 !important;
}}

/* ===== Streamlit Text Input Upgrade ===== */
.stTextInput div[data-baseweb="input"] {{
  border-radius: 10px !important;
  border: 1px solid #d0d5dd !important;
  transition: border-color 0.2s ease, box-shadow 0.2s ease !important;
}}
.stTextInput div[data-baseweb="input"]:focus-within {{
  border-color: #1570ef !important;
  box-shadow: 0 0 0 3px rgba(21, 112, 239, 0.12) !important;
}}

/* ===== Auth Trust Box ===== */
.auth-trust-box {{
  background: linear-gradient(135deg, #f8fafc, #f0f4ff) !important;
  border: 1px solid #e2e8f0 !important;
  border-radius: 14px !important;
  padding: 14px 16px !important;
  margin-top: 18px !important;
  text-align: center !important;
}}

/* ===== Dashboard Riwayat Pasien ===== */
.riwayat-title {{
  display: flex;
  align-items: center;
  gap: 10px;
  font-size: 1.18rem;
  font-weight: 800;
  color: #0f172a;
  letter-spacing: -0.3px;
  margin-bottom: 4px;
  font-family: 'Inter', sans-serif;
}}
.riwayat-sub {{
  font-size: 0.82rem;
  color: #64748b;
  margin-bottom: 16px;
}}
.riwayat-stat {{
  display: flex;
  gap: 10px;
  flex-wrap: wrap;
  margin-bottom: 16px;
}}
.riwayat-stat-card {{
  flex: 1;
  min-width: 120px;
  background: linear-gradient(135deg, #f8fafc 0%, #f0f4ff 100%);
  border: 1px solid #e2e8f0;
  border-radius: 12px;
  padding: 12px 14px;
  text-align: center;
}}
.riwayat-stat-num {{
  font-size: 1.35rem;
  font-weight: 900;
  color: #0f172a;
  font-family: 'Inter', sans-serif;
  line-height: 1.1;
}}
.riwayat-stat-label {{
  font-size: 0.72rem;
  font-weight: 600;
  color: #64748b;
  margin-top: 2px;
}}
.riwayat-table-wrap {{
  width: 100%;
  overflow-x: auto;
  border-radius: 14px;
  border: 1px solid #e8ecf4;
  background: #ffffff;
  box-shadow: 0 2px 10px rgba(16, 24, 40, 0.05);
  -webkit-overflow-scrolling: touch;
}}
table.riwayat-table {{
  width: 100%;
  min-width: 640px;
  border-collapse: collapse;
  font-family: 'Inter', sans-serif;
}}
.riwayat-table thead th {{
  background: #f8fafc;
  color: #475467;
  font-size: 0.76rem;
  font-weight: 700;
  text-transform: uppercase;
  letter-spacing: 0.4px;
  text-align: left;
  padding: 12px 16px;
  border-bottom: 1px solid #eaecf0;
  white-space: nowrap;
}}
.riwayat-table tbody td {{
  padding: 12px 16px;
  font-size: 0.85rem;
  color: #101828;
  border-bottom: 1px solid #f2f4f7;
  vertical-align: middle;
  white-space: nowrap;
}}
.riwayat-table tbody tr:last-child td {{
  border-bottom: none;
}}
.riwayat-table tbody tr:hover {{
  background: #fafbff;
}}
.riwayat-id {{
  font-family: 'SFMono-Regular', Consolas, monospace;
  font-weight: 700;
  color: #1d4ed8;
  font-size: 0.82rem;
}}
.riwayat-date {{
  color: #475467;
  font-size: 0.82rem;
}}
.risk-badge {{
  display: inline-flex;
  align-items: center;
  gap: 6px;
  padding: 4px 12px;
  border-radius: 20px;
  font-size: 0.78rem;
  font-weight: 700;
  border: 1px solid transparent;
}}
.risk-rendah {{ background: #ecfdf5; color: #059669; border-color: #a7f3d0; }}
.risk-sedang {{ background: #fffbeb; color: #d97706; border-color: #fde68a; }}
.risk-tinggi {{ background: #fef2f2; color: #dc2626; border-color: #fecaca; }}
.status-chip {{
  display: inline-flex;
  align-items: center;
  gap: 6px;
  padding: 4px 12px;
  border-radius: 8px;
  font-size: 0.76rem;
  font-weight: 700;
  border: 1px solid transparent;
}}
.status-terkirim {{ background: #f1f5f9; color: #475467; border-color: #e2e8f0; }}
.status-eskalasi {{ background: #f5f3ff; color: #7c3aed; border-color: #ddd6fe; }}
.wa-sent {{ background: #ecfdf5; color: #059669; border-color: #a7f3d0; }}
.wa-failed {{ background: #fef2f2; color: #dc2626; border-color: #fecaca; }}
.wa-invalid {{ background: #fff7ed; color: #ea580c; border-color: #fed7aa; }}
.wa-skipped {{ background: #f1f5f9; color: #64748b; border-color: #e2e8f0; }}
.wa-pending {{ background: #fffbeb; color: #d97706; border-color: #fde68a; }}
.riwayat-empty {{
  text-align: center;
  padding: 32px 16px;
  color: #94a3b8;
  font-size: 0.88rem;
}}
.pagination-bar {{
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 10px;
  margin-top: 14px;
  padding: 4px 2px;
}}
.pagination-info {{
  font-size: 0.82rem;
  color: #475467;
  font-weight: 600;
}}

/* ===== Custom Scrollbar ===== */
::-webkit-scrollbar {{
  width: 6px;
  height: 6px;
}}
::-webkit-scrollbar-track {{
  background: #f1f5f9;
  border-radius: 3px;
}}
::-webkit-scrollbar-thumb {{
  background: linear-gradient(135deg, #c7d2e0, #94a3b8);
  border-radius: 3px;
}}
::-webkit-scrollbar-thumb:hover {{
  background: linear-gradient(135deg, #94a3b8, #64748b);
}}

/* ===== Mobile Optimization ≤760px (Responsif & Sentuh) ===== */
@media (max-width: 760px) {{
  /* 1. Container: padding lebih lega untuk layar kecil */
  .block-container {{
    padding-left: 0.75rem !important;
    padding-right: 0.75rem !important;
    padding-top: 0.5rem !important;
    padding-bottom: 1.5rem !important;
  }}

  /* 2. Navbar: ringkas satu baris */
  .navbar-box {{
    padding: 8px 12px !important;
    border-radius: 14px !important;
    min-height: auto !important;
    gap: 8px !important;
    margin-bottom: 12px !important;
    animation: none !important;
  }}
  .brand-icon svg {{ width: 34px !important; height: 34px !important; }}
  .brand-title {{ font-size: 0.88rem !important; letter-spacing: -0.2px !important; }}
  .brand-subtitle {{ font-size: 0.70rem !important; }}
  .user-corner-box {{ padding: 3px 8px 3px 4px !important; gap: 6px !important; }}
  .user-corner-avatar, .user-corner-avatar-placeholder {{ width: 28px !important; height: 28px !important; }}
  .user-corner-info {{ max-width: 72px !important; }}
  .user-corner-name {{ font-size: 0.74rem !important; }}
  .user-corner-status {{ font-size: 0.62rem !important; }}
  .user-corner-logout-btn {{ padding: 3px 7px !important; font-size: 0.66rem !important; }}
  .google-corner-login-btn {{ padding: 5px 10px !important; font-size: 0.76rem !important; gap: 5px !important; }}
  .quick-links {{ display:none !important; }}

  /* 3. Paksa semua kolom Streamlit menumpuk vertikal */
  div[data-testid="stHorizontalBlock"] {{
    flex-direction: column !important;
    gap: 8px !important;
  }}
  div[data-testid="stHorizontalBlock"] > div[data-testid="column"],
  div[data-testid="stHorizontalBlock"] > div[data-testid="stColumn"] {{
    width: 100% !important;
    min-width: 100% !important;
    max-width: 100% !important;
    flex: 1 1 auto !important;
    padding: 0 !important;
  }}

  /* 4. Kartu: padding & radius lebih kecil */
  div[data-testid="stVerticalBlockBorderWrapper"] {{
    padding: 14px 13px !important;
    border-radius: 14px !important;
  }}

  /* 5. Header kartu */
  .card-header {{ font-size: 0.90rem !important; margin-bottom: 10px !important; padding-bottom: 8px !important; white-space: normal !important; }}
  .card-header-plain {{ font-size: 0.90rem !important; margin-bottom: 10px !important; }}

  /* 6. Label form & tipografi */
  .field-label-top {{ font-size: 0.78rem !important; margin-bottom: 3px !important; }}
  .row-label {{ height: auto !important; white-space: normal !important; font-size: 0.82rem !important; margin-bottom: 4px !important; line-height: 1.3 !important; }}
  [data-testid="stWidgetLabel"] p {{ font-size: 0.82rem !important; }}

  /* 7. Input angka: target sentuh 48px */
  .stNumberInput div[data-baseweb="input"],
  .stNumberInput input {{ height: 48px !important; min-height: 48px !important; font-size: 1rem !important; border-radius: 12px !important; }}
  .stNumberInput input {{ padding-left: 14px !important; }}
  .stNumberInput button,
  div[data-testid="stNumberInput"] button,
  button[data-testid="stNumberInputStepDown"],
  button[data-testid="stNumberInputStepUp"] {{ width: 38px !important; height: 46px !important; }}

  /* 8. Selectbox: 48px */
  .stSelectbox div[data-baseweb="select"] > div {{ height: 48px !important; min-height: 48px !important; font-size: 0.95rem !important; border-radius: 12px !important; }}

  /* 9. Text input: 48px */
  .stTextInput div[data-baseweb="input"] {{ height: 48px !important; min-height: 48px !important; font-size: 1rem !important; border-radius: 12px !important; }}

  /* 10. Badge satuan: samakan tinggi input */
  .unit-badge {{ height: 48px !important; font-size: 0.82rem !important; border-radius: 12px !important; }}

  /* 11. Radio pill: area sentuh lebih besar */
  .stRadio label {{ padding: 12px 8px !important; border-radius: 12px !important; min-height: 48px !important; }}
  .stRadio label p {{ font-size: 0.90rem !important; }}

  /* 12. Toggle: spasi vertikal */
  [data-testid="stToggle"] {{ padding: 6px 0 !important; }}

  /* 13. Tombol primer CTA */
  button[kind="primary"],
  button[data-testid="baseButton-primary"],
  div[data-testid="stButton"] > button[kind="primary"] {{
    padding: 14px 1.2rem !important;
    font-size: 1rem !important;
    min-height: 54px !important;
    border-radius: 14px !important;
  }}

  /* 14. Tombol sekunder & unduh */
  button[kind="secondary"],
  button[data-testid="baseButton-secondary"],
  div[data-testid="stButton"] > button:not([kind="primary"]):not([data-testid="baseButton-primary"]),
  div[data-testid="stDownloadButton"] button {{
    padding: 12px 1rem !important;
    min-height: 48px !important;
    border-radius: 12px !important;
    font-size: 0.90rem !important;
  }}

  /* 15. Gauge: vertikal & terpusat */
  .gauge-card-content {{ flex-direction: column !important; align-items: center !important; gap: 10px !important; margin: 6px 0 12px !important; }}
  .gauge-visual {{ flex: unset !important; width: 100% !important; max-width: 190px !important; }}
  .gauge-info {{ min-width: 0 !important; text-align: center !important; animation: none !important; }}
  .gauge-center-text {{ font-size: 1.7rem !important; }}
  .gauge-headline {{ font-size: 0.98rem !important; }}
  .gauge-description {{ font-size: 0.82rem !important; }}

  /* 16. Grid indikator vital: 2 kolom */
  .stat-indicator-grid {{ grid-template-columns: repeat(2, 1fr) !important; gap: 6px !important; }}
  .stat-indicator-card {{ padding: 8px 10px !important; border-radius: 10px !important; }}
  .stat-indicator-label {{ font-size: 0.66rem !important; margin-bottom: 2px !important; }}
  .stat-indicator-value {{ font-size: 0.86rem !important; }}

  /* 17. Ringkasan pasien: lebih padat */
  .patient-summary-box {{ padding: 12px 13px !important; border-radius: 14px !important; margin-bottom: 12px !important; animation: none !important; }}
  .patient-summary-header {{ flex-direction: column !important; align-items: flex-start !important; gap: 8px !important; margin-bottom: 10px !important; }}
  .patient-title-text {{ font-size: 0.92rem !important; }}
  .patient-badge-chip {{ padding: 4px 10px !important; font-size: 0.73rem !important; }}
  .chips-flex-row {{ display: grid !important; grid-template-columns: repeat(2, 1fr) !important; gap: 6px !important; }}
  .param-chip {{ padding: 7px 10px !important; font-size: 0.75rem !important; border-radius: 8px !important; }}

  /* 18. Kartu rekomendasi */
  .rekom-container {{ gap: 8px !important; }}
  .rekom-item {{ padding: 12px 13px !important; border-radius: 12px !important; gap: 10px !important; }}
  .rekom-icon-box {{ width: 36px !important; height: 36px !important; font-size: 1.15rem !important; border-radius: 10px !important; }}
  .rekom-title {{ font-size: 0.84rem !important; margin-bottom: 3px !important; }}
  .rekom-desc {{ font-size: 0.78rem !important; }}

  /* 19. Banner disclaimer */
  .disclaimer-banner {{ padding: 12px 13px !important; font-size: 0.80rem !important; border-radius: 12px !important; margin-top: 16px !important; }}

  /* 20. Expander */
  [data-testid="stExpander"] {{ margin-top: 6px !important; }}
  [data-testid="stExpander"] summary {{ padding: 10px 12px !important; }}
  [data-testid="stExpander"] summary p {{ font-size: 0.82rem !important; }}

  /* 21. Metrik Streamlit */
  [data-testid="stMetric"] {{ padding: 10px 12px !important; border-radius: 12px !important; }}
  [data-testid="stMetricValue"] {{ font-size: 1.05rem !important; }}
  [data-testid="stMetricLabel"] p {{ font-size: 0.76rem !important; }}

  /* 22. Kartu login: lebar penuh */
  .login-card {{ margin: 12px 0 10px !important; max-width: 100% !important; border-radius: 18px !important; animation: none !important; }}
  .login-hero {{ padding: 22px 14px 18px !important; border-radius: 18px 18px 0 0 !important; }}
  .login-hero-icon svg {{ width: 48px !important; height: 48px !important; }}
  .login-hero-title {{ font-size: 1.12rem !important; }}
  .login-hero-subtitle {{ font-size: 0.78rem !important; }}
  .login-body {{ padding: 18px 14px 22px !important; border-radius: 0 0 18px 18px !important; }}
  .login-title {{ font-size: 1.08rem !important; }}
  .login-subtitle {{ font-size: 0.80rem !important; margin-bottom: 16px !important; }}
  .google-login-btn {{ padding: 12px 16px !important; font-size: 0.92rem !important; border-radius: 16px !important; }}

  /* 23. Area kepercayaan autentikasi */
  .auth-trust-badges {{ flex-direction: column !important; gap: 5px !important; font-size: 0.70rem !important; }}
  .auth-trust-box {{ padding: 10px 12px !important; margin-top: 14px !important; border-radius: 10px !important; }}
  .auth-trust-note {{ font-size: 0.68rem !important; }}

  /* 24. Tab: margin lebih kecil */
  div[data-testid="stTabs"] > div:first-child {{ margin-bottom: 12px !important; }}
}}

/* ===== Layar Sangat Kecil (ponsel <= 480px): jaga keterbacaan, tanpa limpah ===== */
@media (max-width: 480px) {{
  /* Gauge & tipografi halaman hasil: perkecil agar muat layar sempit */
  .hds-ring-svg {{ width: 168px !important; max-width: 84% !important; }}
  .hds-ring-value {{ font-size: 1.55rem !important; }}
  .hds-ring-caption {{ font-size: 0.46rem !important; letter-spacing: 1.2px !important; }}
  .hds-gauge-badge {{ font-size: 0.92rem !important; }}
  .hds-gauge-pesan {{ font-size: 0.78rem !important; }}

  /* Kartu vital: satu kolom penuh agar teks tidak terpotong */
  .hds-vital-grid {{ grid-template-columns: 1fr !important; gap: 8px !important; }}

  /* Ringkasan klinis tetap dua kolom tapi lebih padat */
  .hds-summary-grid {{ gap: 8px !important; }}
  .hds-summary-val {{ font-size: 1rem !important; }}
  .hds-summary-ico {{ width: 38px !important; height: 38px !important; }}

  /* Panel & profil: kurangi jarak */
  .hds-panel-card, .hds-profile-card {{ padding: 14px 14px !important; border-radius: 18px !important; }}
  .hds-section-title {{ font-size: 0.95rem !important; }}

  /* Navbar boleh wrap dua baris pada layar sempit */
  .navbar-box {{ flex-wrap: wrap !important; }}


  /* Tabel riwayat: gulir sentuh yang mulus */
  .riwayat-table-wrap {{ -webkit-overflow-scrolling: touch !important; }}

  /* Container paling lega di tepi layar */
  .block-container {{ padding-left: 0.6rem !important; padding-right: 0.6rem !important; }}
}}


/* Login form: batasi styling pada komponen autentikasi saja.
   Jangan menargetkan semua div/kolom Streamlit karena akan merusak layout. */
[data-testid="stForm"] {{
  background: #ffffff !important;
  border: 1px solid rgba(226,232,240,.9) !important;
  border-top: 0 !important;
  border-radius: 0 0 28px 28px !important;
  box-shadow: 0 20px 50px -12px rgba(12,49,80,.12), 0 4px 16px rgba(0,0,0,.03) !important;
  padding: 0 32px 28px !important;
}}
[data-testid="stForm"] [data-testid="stTextInput"] {{ margin-bottom: 7px !important; }}
[data-testid="stForm"] [data-testid="stFormSubmitButton"] {{ margin-top: 8px !important; }}

@media (max-width: 860px) {{
  .block-container {{ padding: 1.25rem 1rem 2rem !important; }}
  [data-testid="stForm"] {{ padding: 0 20px 22px !important; }}
  .modern-white-card {{ border-radius: 22px 22px 0 0 !important; padding: 26px 20px 20px !important; }}
}}
</style>
"""

# Satu stylesheet akhir mengatur tema, layout, dan komponen. Blok override lama
# yang memaksa semua teks hitam/tebal dan membuat tombol primer transparan
# sudah dihapus agar cascade memiliki satu sumber kebenaran.
CUSTOM_CSS += """
<style>
:root {
  --ui-ink:#0F172A;
  --ui-muted:#475569;
  --ui-border:#E2E8F0;
  --ui-primary:#0A7295;
  --ui-primary-dark:#075B78;
  --ui-surface:#FFFFFF;
  --ui-canvas:#F4F8FC;
}

/* Shell dan tipografi: jangan memaksa warna/berat pada setiap elemen. */
html, body, .stApp { font-family:'Inter',-apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif !important; }
.stApp,
[data-testid="stAppViewContainer"],
[data-testid="stMain"],
[data-testid="stMainBlockContainer"],
.block-container { background:var(--ui-canvas) !important; color:var(--ui-ink) !important; }
[data-testid="stMain"] { color:var(--ui-ink) !important; }
[data-testid="stMain"] p,
[data-testid="stMain"] label,
[data-testid="stMain"] h1,
[data-testid="stMain"] h2,
[data-testid="stMain"] h3,
[data-testid="stMain"] h4 { color:inherit; font-weight:inherit; }
[data-testid="stWidgetLabel"] p,
.stTextInput label p,
.stNumberInput label p { color:#344054 !important; font-weight:600 !important; white-space:normal !important; }
[data-testid="stWidgetLabel"] { min-width:0 !important; }

/* Kolom tidak boleh memaksa track melebihi container. */
div[data-testid="stHorizontalBlock"] { max-width:100% !important; }
div[data-testid="stHorizontalBlock"] > div[data-testid="column"],
div[data-testid="stHorizontalBlock"] > div[data-testid="stColumn"] {
  min-width:0 !important;
  max-width:100% !important;
}

/* Kartu native dan heading yang aman untuk wrap. */
[data-testid="stVerticalBlockBorderWrapper"] {
  background:var(--ui-surface) !important;
  border:1px solid var(--ui-border) !important;
  border-radius:18px !important;
  box-shadow:0 4px 16px rgba(15,23,42,.06) !important;
  padding:20px 22px !important;
}
[data-testid="stVerticalBlockBorderWrapper"]:hover { transform:none !important; }
.card-header, .card-header-plain, .field-label-top, .row-label { color:#0C3150 !important; }
.card-header {
  white-space:normal !important;
  overflow-wrap:anywhere;
  line-height:1.35 !important;
}
.row-label {
  height:auto !important;
  min-height:38px !important;
  white-space:normal !important;
  overflow-wrap:anywhere;
  line-height:1.3 !important;
}
.unit-badge { background:#F1F5F9 !important; border-color:#CBD5E1 !important; color:#475569 !important; }

/* Tombol primer tetap jelas, termasuk saat disabled. */
button[kind="primary"],
button[data-testid="baseButton-primary"],
div[data-testid="stButton"] > button[kind="primary"],
div[data-testid="stFormSubmitButton"] > button[kind="primary"] {
  background:linear-gradient(135deg,var(--ui-primary-dark),var(--ui-primary)) !important;
  color:#FFFFFF !important;
  border:1px solid var(--ui-primary) !important;
  border-radius:12px !important;
  font-weight:700 !important;
  box-shadow:0 4px 14px rgba(10,114,149,.20) !important;
}
button[kind="primary"] p,
button[kind="primary"] span,
button[data-testid="baseButton-primary"] p,
button[data-testid="baseButton-primary"] span { color:#FFFFFF !important; }
button[kind="primary"]:hover,
button[data-testid="baseButton-primary"]:hover,
div[data-testid="stButton"] > button[kind="primary"]:hover,
div[data-testid="stFormSubmitButton"] > button[kind="primary"]:hover { background:linear-gradient(135deg,#064B63,#0A7295) !important; }
button[kind="secondary"],
button[data-testid="baseButton-secondary"] {
  background:#FFFFFF !important;
  color:#344054 !important;
  border:1px solid #CBD5E1 !important;
  box-shadow:none !important;
}
button[kind="secondary"] p,
button[kind="secondary"] span { color:#344054 !important; }
button:disabled { opacity:.52 !important; cursor:not-allowed !important; transform:none !important; }

/* Sidebar terang yang konsisten; tombol aktif hanya satu. */
[data-testid="stSidebar"],
[data-testid="stSidebar"] > div:first-child { background:#E0F2FE !important; border-right:1px solid #BAE6FD !important; }
[data-testid="stSidebar"] .sidebar-brand strong,
[data-testid="stSidebar"] .sidebar-user strong { color:#0F172A !important; }
[data-testid="stSidebar"] .sidebar-brand span { color:#0369A1 !important; }
[data-testid="stSidebar"] .sidebar-section { color:#0284C7 !important; }
[data-testid="stSidebar"] .sidebar-user { background:rgba(255,255,255,.68) !important; border-color:#BAE6FD !important; }
[data-testid="stSidebar"] .sidebar-user span { color:#475569 !important; }
[data-testid="stSidebar"] .stButton > button {
  min-height:42px !important;
  margin:4px 0 !important;
  padding:9px 12px !important;
  border:1px solid #93C5FD !important;
  border-radius:10px !important;
  background:#FFFFFF !important;
  color:#0F172A !important;
  box-shadow:none !important;
  justify-content:flex-start !important;
}
[data-testid="stSidebar"] .stButton > button p,
[data-testid="stSidebar"] .stButton > button span { color:#0F172A !important; }
[data-testid="stSidebar"] .stButton > button:hover { background:#BAE6FD !important; border-color:#38BDF8 !important; }
[data-testid="stSidebar"] .stButton > button[kind="primary"] { background:#0284C7 !important; border-color:#0284C7 !important; }
[data-testid="stSidebar"] .stButton > button[kind="primary"] p,
[data-testid="stSidebar"] .stButton > button[kind="primary"] span { color:#FFFFFF !important; }
[data-testid="stSidebar"] .sidebar-user + button,
[data-testid="stSidebar"] .sidebar-user + div button { background:#FEE2E2 !important; border-color:#FCA5A5 !important; color:#B91C1C !important; }
[data-testid="stSidebar"] .sidebar-user + button p,
[data-testid="stSidebar"] .sidebar-user + div button p,
[data-testid="stSidebar"] .sidebar-user + button span,
[data-testid="stSidebar"] .sidebar-user + div button span { color:#B91C1C !important; }

/* Header harus tetap berada di atas sidebar dan tombol collapse tetap dapat diklik. */
[data-testid="stHeader"], header[data-testid="stHeader"] {
  height:2.75rem !important;
  min-height:2.75rem !important;
  padding:0 !important;
  background:transparent !important;
  z-index:1000 !important;
}
[data-testid="collapsedControl"],
[data-testid="stExpandSidebarButton"],
[data-testid="stSidebarCollapseButton"] { visibility:visible !important; display:flex !important; opacity:1 !important; pointer-events:auto !important; }

/* Grid klinis: track nol-minimum agar label panjang tidak memperlebar kartu. */
.hds-section-title { flex-wrap:wrap !important; min-width:0 !important; overflow-wrap:anywhere; }
.hds-badge-soft { flex-shrink:0 !important; }
.hds-summary-grid { grid-template-columns:repeat(auto-fit,minmax(min(100%,150px),1fr)) !important; }
.hds-vital-grid { grid-template-columns:repeat(auto-fit,minmax(min(100%,120px),1fr)) !important; }
.hds-summary-item, .hds-vital-card, .riwayat-stat-card { min-width:0 !important; }
.hds-summary-item > div:last-child, .hds-meta-row > div:last-child, .rekom-text-box { min-width:0 !important; }
.hds-summary-label, .hds-summary-val, .hds-vital-label, .hds-vital-value, .hds-vital-status { overflow-wrap:anywhere; }
.hds-tag { text-align:center; line-height:1.35; overflow-wrap:anywhere; }

/* Riwayat dan tabel: scroll berada di dalam kartu, bukan halaman. */
.riwayat-title { margin:4px 0 6px !important; line-height:1.3 !important; }
.riwayat-sub { margin-bottom:18px !important; line-height:1.5 !important; }
.riwayat-table-wrap { max-width:100% !important; }
table.riwayat-table { min-width:720px !important; }
.pagination-bar { flex-wrap:wrap !important; }
[data-testid="stMetricLabel"] p,
[data-testid="stMetricValue"] { white-space:normal !important; overflow-wrap:anywhere; }
[data-testid="stFileUploader"],
[data-testid="stFileUploader"] * { min-width:0 !important; max-width:100% !important; }
[data-testid="stFileUploader"] span {
  white-space:normal !important;
  overflow:visible !important;
  overflow-wrap:anywhere;
  text-overflow:clip !important;
}

/* Layout utama menumpuk sebelum kolom form bersarang menjadi terlalu sempit. */
@media (max-width:1100px) {
  .block-container { padding:1rem 1rem 2rem !important; }
  .st-key-dashboard-layout [data-testid="stHorizontalBlock"],
  .st-key-output-layout [data-testid="stHorizontalBlock"] {
    flex-direction:column !important;
    gap:16px !important;
  }
  .st-key-dashboard-layout [data-testid="stHorizontalBlock"] > div[data-testid="column"],
  .st-key-dashboard-layout [data-testid="stHorizontalBlock"] > div[data-testid="stColumn"],
  .st-key-output-layout [data-testid="stHorizontalBlock"] > div[data-testid="column"],
  .st-key-output-layout [data-testid="stHorizontalBlock"] > div[data-testid="stColumn"] {
    width:100% !important;
    min-width:0 !important;
    max-width:100% !important;
    height:auto !important;
    flex:1 1 auto !important;
    padding:0 !important;
    overflow:visible !important;
  }
  .hds-summary-grid { grid-template-columns:repeat(2,minmax(0,1fr)) !important; }
  .hds-vital-grid { grid-template-columns:repeat(2,minmax(0,1fr)) !important; }
}

@media (max-width:760px) {
  .block-container { padding:.75rem .75rem 1.5rem !important; }
  [data-testid="stForm"] { padding:0 18px 20px !important; }
  .card-header { font-size:.94rem !important; margin-bottom:10px !important; }
  .row-label { font-size:.80rem !important; }
  .hds-panel-card, .hds-profile-card, .hds-summary-card { border-radius:18px !important; }
  .hds-section-title { font-size:.96rem !important; }
  .hds-badge-soft { margin-left:0 !important; }
  .disclaimer-banner { align-items:flex-start !important; padding:12px 14px !important; }
}

@media (max-width:480px) {
  .block-container { padding:.6rem .6rem 1.25rem !important; }
  [data-testid="stVerticalBlockBorderWrapper"] { padding:16px 14px !important; border-radius:14px !important; }
  .hds-summary-grid { gap:8px !important; }
  .hds-summary-item { padding:10px !important; gap:8px !important; }
  .hds-summary-ico { width:34px !important; height:34px !important; }
  .hds-vital-grid { grid-template-columns:1fr !important; }
  .hds-ring-svg { width:168px !important; max-width:84% !important; }
  .riwayat-table-wrap { -webkit-overflow-scrolling:touch !important; }
}

/* Final contrast pass for the patient input dashboard. */
:root { --ui-canvas:#F8FAFC; --ui-ink:#0F172A; --ui-border:#E2E8F0; }
.stApp,
[data-testid="stAppViewContainer"],
[data-testid="stMain"],
[data-testid="stMainBlockContainer"],
.block-container { background-color:#F8FAFC !important; color:#0F172A !important; }

[data-testid="stVerticalBlockBorderWrapper"] {
  background:#FFFFFF !important;
  border:1px solid #E2E8F0 !important;
  border-radius:12px !important;
  box-shadow:0 2px 8px rgba(15,23,42,.05) !important;
}

/* Native input surfaces and their inner values must stay white and dark. */
input,
textarea,
select,
div[data-testid="stTextInput"] input,
div[data-testid="stNumberInput"] input,
.stTextInput input,
.stNumberInput input,
.stSelectbox div[data-baseweb="select"],
.stSelectbox div[data-baseweb="select"] > div {
  background-color:#FFFFFF !important;
  color:#0F172A !important;
  border-color:#CBD5E1 !important;
  border-radius:8px !important;
  opacity:1 !important;
}
input, textarea, select,
div[data-testid="stTextInput"] input,
div[data-testid="stNumberInput"] input {
  border:1px solid #CBD5E1 !important;
  -webkit-text-fill-color:#0F172A !important;
  caret-color:#0F172A !important;
}
input::placeholder, textarea::placeholder,
div[data-testid="stTextInput"] input::placeholder,
div[data-testid="stNumberInput"] input::placeholder {
  color:#64748B !important;
  -webkit-text-fill-color:#64748B !important;
  opacity:1 !important;
}
.stSelectbox div[data-baseweb="select"] span,
.stSelectbox div[data-baseweb="select"] input { color:#0F172A !important; }
div[data-testid="stTextInput"] input:focus,
div[data-testid="stNumberInput"] input:focus,
.stSelectbox div[data-baseweb="select"]:focus-within {
  border-color:#0284C7 !important;
  box-shadow:0 0 0 3px rgba(2,132,199,.14) !important;
}

/* Number steppers have a visible, quiet control surface. */
div[data-testid="stNumberInput"] button,
.stNumberInput button,
button[data-testid="stNumberInputStepDown"],
button[data-testid="stNumberInputStepUp"] {
  background:#F1F5F9 !important;
  color:#0F172A !important;
  border:1px solid #CBD5E1 !important;
  border-radius:7px !important;
  min-width:32px !important;
}
div[data-testid="stNumberInput"] button svg,
.stNumberInput button svg,
button[data-testid="stNumberInputStepDown"] svg,
button[data-testid="stNumberInputStepUp"] svg { color:#0F172A !important; fill:#0F172A !important; }
div[data-testid="stNumberInput"] button:hover,
.stNumberInput button:hover { background:#E2E8F0 !important; color:#0F172A !important; }

/* Labels and radio choices remain readable in every state. */
[data-testid="stWidgetLabel"] p,
[data-testid="stWidgetLabel"] label,
[data-testid="stWidgetLabel"] {
  color:#1E293B !important;
  font-weight:600 !important;
}
.st-key-patient_sex div[role="radiogroup"] { display:flex !important; flex-direction:row !important; gap:8px !important; }
.st-key-patient_sex div[role="radiogroup"] label {
  flex:1 1 0 !important;
  justify-content:center !important;
  border:1px solid #CBD5E1 !important;
  border-radius:8px !important;
  background:#FFFFFF !important;
  box-shadow:none !important;
}
.st-key-patient_sex div[role="radiogroup"] label p { color:#334155 !important; font-weight:600 !important; }
.st-key-patient_sex div[role="radiogroup"] label:has(input:checked) {
  background:#E0F2FE !important;
  border-color:#0284C7 !important;
}
.st-key-patient_sex div[role="radiogroup"] label:has(input:checked) p { color:#075985 !important; }

/* Heart-rate values need strong contrast on the white metric cards. */
[data-testid="stMetric"] {
  background:#FFFFFF !important;
  border:1px solid #E2E8F0 !important;
  border-radius:12px !important;
  box-shadow:0 2px 8px rgba(15,23,42,.05) !important;
}
[data-testid="stMetricLabel"],
[data-testid="stMetricLabel"] p { color:#475569 !important; font-weight:600 !important; }
[data-testid="stMetricValue"],
[data-testid="stMetricValue"] div,
[data-testid="stMetricValue"] span {
  color:#0F172A !important;
  -webkit-text-fill-color:#0F172A !important;
  font-size:1.8rem !important;
  font-weight:700 !important;
  opacity:1 !important;
}

/* Sidebar navigation: distinct inactive, hover, focus, and active states. */
[data-testid="stSidebar"] [data-testid="stButton"] > button {
  min-height:48px !important;
  margin:5px 0 !important;
  padding:10px 14px !important;
  border:1px solid #94A3B8 !important;
  border-radius:10px !important;
  background:#FFFFFF !important;
  color:#0F172A !important;
  font-size:.96rem !important;
  font-weight:650 !important;
  box-shadow:0 1px 2px rgba(15,23,42,.06) !important;
  opacity:1 !important;
}
[data-testid="stSidebar"] [data-testid="stButton"] > button p,
[data-testid="stSidebar"] [data-testid="stButton"] > button span,
[data-testid="stSidebar"] [data-testid="stButton"] > button svg {
  color:#0F172A !important;
  fill:#0F172A !important;
  opacity:1 !important;
}
[data-testid="stSidebar"] [data-testid="stButton"] > button:hover {
  background:#EFF6FF !important;
  border-color:#0284C7 !important;
  box-shadow:0 2px 6px rgba(2,132,199,.12) !important;
}
[data-testid="stSidebar"] [data-testid="stButton"] > button:focus-visible {
  outline:3px solid rgba(2,132,199,.32) !important;
  outline-offset:2px !important;
}
[data-testid="stSidebar"] [data-testid="stButton"] > button[kind="primary"] {
  background:#0284C7 !important;
  border-color:#0369A1 !important;
  color:#FFFFFF !important;
  box-shadow:0 3px 9px rgba(2,132,199,.22) !important;
}
[data-testid="stSidebar"] [data-testid="stButton"] > button[kind="primary"] p,
[data-testid="stSidebar"] [data-testid="stButton"] > button[kind="primary"] span,
[data-testid="stSidebar"] [data-testid="stButton"] > button[kind="primary"] svg {
  color:#FFFFFF !important;
  fill:#FFFFFF !important;
}

/* Sidebar expand/collapse control in the top-left header. */
header[data-testid="stHeader"] button[data-testid="stSidebarCollapseButton"],
header[data-testid="stHeader"] button[data-testid="stExpandSidebarButton"],
header[data-testid="stHeader"] [data-testid="stSidebarCollapseButton"],
header[data-testid="stHeader"] [data-testid="stExpandSidebarButton"],
header[data-testid="stHeader"] [data-testid="collapsedControl"] button,
header[data-testid="stHeader"] [data-testid="stSidebarCollapsedControl"] button {
  width:40px !important;
  height:40px !important;
  min-width:40px !important;
  min-height:40px !important;
  display:flex !important;
  align-items:center !important;
  justify-content:center !important;
  background:#E0F2FE !important;
  border:1px solid #7DD3FC !important;
  border-radius:10px !important;
  color:#0F172A !important;
  opacity:1 !important;
  box-shadow:0 1px 3px rgba(15,23,42,.12) !important;
}
header[data-testid="stHeader"] button[data-testid="stSidebarCollapseButton"] svg,
header[data-testid="stHeader"] button[data-testid="stExpandSidebarButton"] svg,
header[data-testid="stHeader"] [data-testid="stSidebarCollapseButton"] svg,
header[data-testid="stHeader"] [data-testid="stExpandSidebarButton"] svg,
header[data-testid="stHeader"] [data-testid="collapsedControl"] svg,
header[data-testid="stHeader"] [data-testid="stSidebarCollapsedControl"] svg {
  color:#0F172A !important;
  fill:#0F172A !important;
  stroke:#0F172A !important;
  opacity:1 !important;
}
header[data-testid="stHeader"] button[data-testid="stSidebarCollapseButton"]:hover,
header[data-testid="stHeader"] button[data-testid="stExpandSidebarButton"]:hover,
header[data-testid="stHeader"] [data-testid="collapsedControl"] button:hover,
header[data-testid="stHeader"] [data-testid="stSidebarCollapsedControl"] button:hover {
  background:#BAE6FD !important;
  border-color:#0284C7 !important;
}
header[data-testid="stHeader"] button[data-testid="stSidebarCollapseButton"]:focus-visible,
header[data-testid="stHeader"] button[data-testid="stExpandSidebarButton"]:focus-visible,
header[data-testid="stHeader"] [data-testid="collapsedControl"] button:focus-visible,
header[data-testid="stHeader"] [data-testid="stSidebarCollapsedControl"] button:focus-visible {
  outline:3px solid rgba(2,132,199,.35) !important;
  outline-offset:2px !important;
}
</style>
"""

st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

# ===========================================================================
# SIDEBAR NAVIGATION - legacy block removed; navigation is defined below
# ===========================================================================

if False:
    st.markdown('<h1 style="font-size:1.5rem; font-weight:800; color:#ffffff; margin-bottom:24px;">📋 Menu Navigasi</h1>', unsafe_allow_html=True)
    
    # Initialize session state for page navigation
    if 'current_page' not in st.session_state:
        st.session_state.current_page = '🏠 Dashboard'
    
    # Navigation menu
    menu_options = [
        '🏠 Dashboard',
        '🩺 Skrining Baru',
        '📁 Riwayat Medis',
        '💬 Pesan',
        '🔔 Notifikasi',
        '⚙️ Settings'
    ]
    
    st.session_state.current_page = st.radio(
        'Pilih Menu:', 
        menu_options,
        index=menu_options.index(st.session_state.current_page),
        label_visibility='collapsed'
    )
    
    st.markdown('---')
    st.markdown('<p style="color:#94a3b8; font-size:0.75rem; margin-top:32px;">© 2026 Sistem Cerdas Deteksi Jantung</p>', unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Fungsi OAuth Google
# ---------------------------------------------------------------------------
def generate_google_auth_url() -> str:
    """Menghasilkan URL otorisasi login Google OAuth 2.0."""
    if not oauth_client:
        return "#"
    try:
        url = asyncio.run(oauth_client.get_authorization_url(
            redirect_uri=REDIRECT_URI,
            scope=["openid", "https://www.googleapis.com/auth/userinfo.email", "https://www.googleapis.com/auth/userinfo.profile"],
            extras_params={"prompt": "select_account"},
        ))
        return url
    except Exception as e:
        st.warning(f"Gagal menghasilkan link Google OAuth: {e}")
        return "#"


def exchange_code_for_profile(code: str) -> dict | None:
    """Tukar kode otorisasi dari callback Google dengan data profil pengguna."""
    if not oauth_client:
        return None
    try:
        import httpx
        async def _exchange():
            token_resp = await oauth_client.get_access_token(code, REDIRECT_URI)
            access_token = token_resp["access_token"]
            async with httpx.AsyncClient() as client:
                res = await client.get(
                    "https://www.googleapis.com/oauth2/v2/userinfo",
                    headers={"Authorization": f"Bearer {access_token}"}
                )
                return res.json() if res.status_code == 200 else None
        return asyncio.run(_exchange())
    except Exception as e:
        st.error(f"Gagal verifikasi akun Google: {e}")
        return None


# Cek Permintaan Logout (?logout=true)
if st.query_params.get("logout") == "true":
    st.session_state.pop("user", None)
    st.session_state.clear()
    st.query_params.clear()
    st.rerun()

# Cek Callback Otorisasi dari Google (parameter ?code=...)
auth_code = st.query_params.get("code")
if auth_code and "user" not in st.session_state:
    with st.spinner("Memverifikasi login dengan Akun Google..."):
        user_profile = exchange_code_for_profile(auth_code)
        if user_profile:
            local_user, local_user_error = (
                auth_manager.get_or_create_google_user(user_profile)
                if auth_manager else (None, "Modul autentikasi tidak tersedia.")
            )
            if local_user:
                st.session_state["logged_in"] = True
                st.session_state["user"] = {
                    "id": local_user.get("id", ""),
                    "email": local_user.get("email", ""),
                    "name": local_user.get("name", user_profile.get("email", "Pengguna")),
                    "picture": local_user.get("picture", ""),
                    "google_id": local_user.get("google_id", ""),
                }
                st.query_params.clear()
                st.rerun()
            else:
                st.query_params.clear()
                st.error(local_user_error or "Akun Google tidak dapat disiapkan saat ini.")

# Pemulihan kata sandi kini menggunakan kode OTP dari email.
# Blok reset_token lama tetap dibiarkan untuk kompatibilitas tautan lama.
reset_token_param = st.query_params.get("reset_token")
if reset_token_param:
    token_record = auth_manager.verify_reset_token(reset_token_param) if auth_manager else None

    col_r_left, col_r_mid, col_r_right = st.columns([0.8, 1.6, 0.8])
    with col_r_mid:
        if not token_record:
            st.markdown("""
            <div class="login-card">
              <div class="login-hero" style="background: linear-gradient(135deg, #ef4444 0%, #b91c1c 100%);">
                <div class="login-hero-icon" style="background: rgba(255,255,255,0.2);">⚠️</div>
                <div class="login-hero-title">Tautan Pemulihan Tidak Valid</div>
                <div class="login-hero-subtitle">Tautan telah kedaluwarsa (lebih dari 30 menit) atau sudah pernah digunakan.</div>
              </div>
            </div>
            """, unsafe_allow_html=True)
            st.error("Tautan instruksi pemulihan kata sandi tidak valid atau telah usang. Demi keamanan akun Anda, silakan minta tautan baru melalui form masuk.")
            if st.button("⬅️ Kembali ke Halaman Masuk", type="primary", width="stretch"):
                st.query_params.clear()
                st.rerun()
            st.stop()
        else:
            target_email = token_record["email"]
            target_email_html = html.escape(str(target_email), quote=True)
            st.markdown(f"""
            <div class="login-card">
              <div class="login-hero" style="background: linear-gradient(135deg, #0284c7 0%, #1e40af 100%);">
                <div class="login-hero-icon" style="background: rgba(255,255,255,0.2);">🔐</div>
                <div class="login-hero-title">Atur Ulang Kata Sandi Akun</div>
                <div class="login-hero-subtitle">Masukkan kata sandi baru untuk mengamankan kembali akses akun Anda.</div>
                <div style="margin-top: 12px;">
                  <span style="background: rgba(255,255,255,0.2); border: 1px solid rgba(255,255,255,0.3); padding: 4px 14px; border-radius: 20px; font-size: 0.82rem; font-weight: 600; color: #ffffff;">
                    📧 {target_email_html}
                  </span>
                </div>
              </div>
            </div>
            """, unsafe_allow_html=True)

            with st.form("form_reset_password_action", clear_on_submit=False):
                new_pass = st.text_input("Kata Sandi Baru", type="password", placeholder="Minimal 6 karakter", help="Gunakan kombinasi huruf dan angka untuk keamanan optimal.")
                confirm_pass = st.text_input("Konfirmasi Kata Sandi Baru", type="password", placeholder="Ulangi kata sandi baru")
                btn_do_reset = st.form_submit_button("💾 Simpan Kata Sandi Baru", type="primary", width="stretch")

                if btn_do_reset:
                    if not new_pass or not confirm_pass:
                        st.error("Harap isi kedua kolom kata sandi.")
                    elif len(new_pass) < 6:
                        st.error("Kata sandi baru minimal harus 6 karakter.")
                    elif new_pass != confirm_pass:
                        st.error("Konfirmasi kata sandi tidak cocok. Harap periksa kembali.")
                    else:
                        success, message = auth_manager.complete_password_reset(reset_token_param, new_pass)
                        if success:
                            st.session_state["reset_success_flag"] = True
                            st.success("Kata sandi berhasil diperbarui. Silakan masuk kembali.")
                        else:
                            st.error(f"❌ {message}")

            if st.session_state.get("reset_success_flag"):
                if st.button("🚀 Masuk dengan Kata Sandi Baru Sekarang", type="primary", width="stretch"):
                    st.session_state.pop("reset_success_flag", None)
                    st.query_params.clear()
                    st.rerun()
            else:
                if st.button("⬅️ Batal / Kembali ke Halaman Masuk", width="stretch"):
                    st.query_params.clear()
                    st.rerun()

            st.stop()

# ---------------------------------------------------------------------------
# Penanganan Layar Login (Jika belum terautentikasi)
# ---------------------------------------------------------------------------
if "user" not in st.session_state:
    st.session_state.setdefault("logged_in", False)
    login_url = generate_google_auth_url() if HAS_GOOGLE_AUTH else "#"

    illus_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets", "heart_ai_illustration.png")

    # CSS Khusus Layar Login Modern Medis
    st.markdown("""
    <style>
    /* Latar Belakang Biru Lembut Bernuansa Medis Terpercaya */
    .stApp {
      background: linear-gradient(135deg, #e4f3fd 0%, #edf7ff 45%, #dff2fe 100%) !important;
      background-attachment: fixed !important;
    }
    header[data-testid="stHeader"] { background: transparent !important; }
    .block-container {
      max-width: 1160px !important;
      padding-top: 2.2rem !important;
      padding-bottom: 2.5rem !important;
    }

    /* Input Minimalis dengan Sudut Membulat */
    div[data-testid="stTextInput"] input {
      border-radius: 12px !important;
      border: 1.5px solid #dbe3eb !important;
      padding: 11px 14px !important;
      font-size: 0.92rem !important;
      background: #ffffff !important;
      color: #0f172a !important;
      transition: all 0.2s ease !important;
    }
    div[data-testid="stTextInput"] input:focus {
      border-color: #0a7295 !important;
      box-shadow: 0 0 0 3px rgba(10, 114, 149, 0.15) !important;
    }
    div[data-testid="stTextInput"] label p {
      font-size: 0.88rem !important;
      font-weight: 600 !important;
      color: #1e293b !important;
      margin-bottom: 5px !important;
    }

    /* Tombol Utama Soft Teal */
    div.stButton > button[kind="primary"], div.stFormSubmitButton > button[kind="primary"] {
      background-color: #0a7295 !important;
      background: #0a7295 !important;
      color: #ffffff !important;
      border-radius: 26px !important;
      border: none !important;
      padding: 10px 24px !important;
      font-weight: 600 !important;
      font-size: 1rem !important;
      box-shadow: 0 4px 14px rgba(10, 114, 149, 0.28) !important;
      transition: all 0.2s ease !important;
      height: 46px !important;
      letter-spacing: 0.2px !important;
    }
    div.stButton > button[kind="primary"]:hover, div.stFormSubmitButton > button[kind="primary"]:hover {
      background-color: #085f7c !important;
      background: #085f7c !important;
      box-shadow: 0 6px 18px rgba(10, 114, 149, 0.38) !important;
      transform: translateY(-1px) !important;
    }

    /* Tombol Sekunder Outline */
    div.stButton > button[kind="secondary"] {
      border-radius: 20px !important;
      border: 1px solid #d0d5dd !important;
      background: #ffffff !important;
      color: #334155 !important;
      font-weight: 600 !important;
      font-size: 0.84rem !important;
      height: 38px !important;
      transition: all 0.2s ease !important;
    }
    div.stButton > button[kind="secondary"]:hover {
      border-color: #0a7295 !important;
      color: #0a7295 !important;
      background: #f8fafc !important;
    }

    /* Tombol Google OAuth Modern */
    .google-login-btn-modern {
      display: flex !important;
      align-items: center !important;
      justify-content: center !important;
      gap: 12px !important;
      width: 100% !important;
      background: #ffffff !important;
      color: #1e293b !important;
      border: 1.5px solid #d0d7de !important;
      border-radius: 26px !important;
      padding: 10px 20px !important;
      font-size: 0.94rem !important;
      font-weight: 600 !important;
      text-decoration: none !important;
      box-shadow: 0 2px 6px rgba(0, 0, 0, 0.04) !important;
      transition: all 0.2s ease !important;
      box-sizing: border-box !important;
      height: 46px !important;
    }
    .google-login-btn-modern:hover {
      background: #f8fafc !important;
      border-color: #0a7295 !important;
      color: #0a7295 !important;
      box-shadow: 0 4px 12px rgba(10, 114, 149, 0.15) !important;
      transform: translateY(-1px) !important;
    }

    /* Kartu Putih Bersih dengan Sudut Membulat */
    .modern-white-card {
      background: #ffffff;
      border-radius: 28px;
      box-shadow: 0 20px 50px -12px rgba(12, 49, 80, 0.12), 0 4px 16px rgba(0, 0, 0, 0.03);
      border: 1px solid rgba(226, 232, 240, 0.85);
      padding: 34px 32px 28px;
      margin: 0 auto;
      max-width: 450px;
    }

    /* Checkbox Medis */
    div[data-testid="stCheckbox"] label span {
      font-size: 0.86rem !important;
      color: #475569 !important;
      font-weight: 500 !important;
    }
    div[data-testid="stCheckbox"] div[role="checkbox"][aria-checked="true"] {
      background-color: #0a7295 !important;
      border-color: #0a7295 !important;
    }

    /* Animasi Halus */
    .fade-in-up {
      animation: fadeInUp 0.6s cubic-bezier(0.16, 1, 0.3, 1);
    }
    
/* TYPOGRAPHY - Dark text on white background */
body, html, [class*="css"], p, span, div {{
  color: #212529 !important;
  line-height: 1.6 !important;
}}

h1, h2, h3, h4, h5, h6 {{
  color: #212529 !important;
  font-weight: 700 !important;
}}

.stMarkdown {{
  color: #212529 !important;
}}

/* CARD STYLING - Clean white cards */
.element-container {{
  background: #FFFFFF !important;
  border: 1px solid #E0E0E0 !important;
  border-radius: 12px !important;
  box-shadow: 0 2px 8px rgba(0,0,0,0.08) !important;
  padding: 24px !important;
  margin-bottom: 16px !important;
}}

div[data-testid="column"] {{
  background: #FFFFFF !important;
  border: 1px solid #E0E0E0 !important;
  border-radius: 12px !important;
  box-shadow: 0 2px 8px rgba(0,0,0,0.08) !important;
  padding: 20px !important;
}}

.block-container {{
  background: #F8F9FA !important;
  padding: 2rem !important;
}}
</style>
    """, unsafe_allow_html=True)

    # Inisialisasi status mode autentikasi (login / register)
    if "auth_mode" not in st.session_state:
        st.session_state["auth_mode"] = "login"
    st.session_state.setdefault("reset_step", 1)

    # Layout Split 2 Kolom (Kiri: Ilustrasi & Tipografi, Kanan: Formulir Kartu Putih)
    if st.session_state["auth_mode"] == "reset":
        col_hero, col_center, col_right = st.columns([1.0, 1.2, 1.0])
        col_card = col_center
    else:
        col_hero, col_spacer, col_card = st.columns([1.15, 0.08, 1.0])

    with col_hero:
      if st.session_state["auth_mode"] != "reset":
        # Gunakan komponen media Streamlit agar gambar tetap termuat setelah rerun.
        if os.path.isfile(illus_path):
            st.image(illus_path, width=400, alt="Ilustrasi AI dan jantung")
            illus_markup = ""
        else:
            illus_markup = """
            <div style="background: radial-gradient(circle, #e0f2fe 0%, #bae6fd 100%); border-radius: 24px; padding: 40px; text-align: center; margin-bottom: 20px;">
              <svg width="120" height="120" viewBox="0 0 24 24" fill="none" stroke="#0a7295" stroke-width="1.8">
                <path d="M12 21.35l-1.45-1.32C5.4 15.36 2 12.28 2 8.5 2 5.42 4.42 3 7.5 3c1.74 0 3.41.81 4.5 2.09C13.09 3.81 14.76 3 16.5 3 19.58 3 22 5.42 22 8.5c0 3.78-3.4 6.86-8.55 11.54L12 21.35z"/>
              </svg>
            </div>
            """

        st.markdown(f"""
        <div class="fade-in-up" style="padding: 10px 10px 20px 6px;">
          {illus_markup}
          <h1 style="font-size: 2.35rem; font-weight: 800; color: #0c3150; line-height: 1.2; letter-spacing: -0.6px; margin: 16px 0 12px; font-family: 'Inter', -apple-system, sans-serif;">
            Deteksi Dini,<br>Lindungi Jantung Anda
          </h1>
          <p style="font-size: 1.05rem; color: #435b75; line-height: 1.55; margin-bottom: 24px; max-width: 440px;">
            Sistem Cerdas Analisis Risiko Jantung berbasis Predictive &amp; Generative AI.
          </p>
          <div style="display:flex; flex-wrap:wrap; gap:8px; align-items:center;">
            <span style="background:rgba(255,255,255,0.85); border:1px solid rgba(12,49,80,0.12); border-radius:20px; padding:4px 12px; font-size:0.75rem; font-weight:600; color:#1e3a5f;">🔒 Enkripsi TLS 256-bit</span>
            <span style="background:rgba(255,255,255,0.85); border:1px solid rgba(12,49,80,0.12); border-radius:20px; padding:4px 12px; font-size:0.75rem; font-weight:600; color:#1e3a5f;">🏥 Standar HIPAA</span>
            <span style="background:rgba(255,255,255,0.85); border:1px solid rgba(12,49,80,0.12); border-radius:20px; padding:4px 12px; font-size:0.75rem; font-weight:600; color:#1e3a5f;">🇮🇩 UU PDP No. 27/2022</span>
          </div>
        </div>
        """, unsafe_allow_html=True)

    with col_card:
      if st.session_state["auth_mode"] == "reset":
        step = st.session_state.get("reset_step", 1)
        st.markdown("""
        <div style="background:#fff; border:1px solid #e2e8f0; border-radius:20px; padding:28px 26px 24px; box-shadow:0 14px 38px rgba(15,23,42,.08);">
          <div style="text-align:center; color:#0a7295; font-size:.78rem; font-weight:700; letter-spacing:.08em; text-transform:uppercase;">Pemulihan akun</div>
          <div style="text-align:center; color:#0c3150; font-size:1.55rem; font-weight:800; margin-top:7px;">Atur Ulang Kata Sandi</div>
          <div style="text-align:center; color:#64748b; font-size:.9rem; margin-top:5px;">Pulihkan akses akun Anda dengan aman.</div>
        </div>
        """, unsafe_allow_html=True)

        if step == 1:
            st.markdown("#### Langkah 1 dari 2 · Email terdaftar")
            with st.form("form_reset_email_step", clear_on_submit=False):
                reset_email = st.text_input("Email Terdaftar", placeholder="nama@email.com", key="reset_email_input_modern")
                send_reset = st.form_submit_button("Kirim Kode Verifikasi", type="primary", width="stretch")
            if send_reset:
                if not reset_email.strip() or "@" not in reset_email:
                    st.error("Harap masukkan format email yang valid.")
                elif not auth_manager:
                    st.error("Modul autentikasi tidak tersedia.")
                else:
                    clean_reset_email = reset_email.strip().lower()
                    with st.spinner("Membuat dan mengirim kode verifikasi..."):
                        reset_result = auth_manager.request_password_reset(clean_reset_email)
                    delivery_status = reset_result.get("delivery_status", "NOT_SENT")
                    st.session_state["reset_delivery_status"] = delivery_status
                    st.session_state["reset_delivery_reason"] = reset_result.get("delivery_reason", "")
                    if delivery_status == "SENT":
                        st.session_state["reset_email_pending"] = clean_reset_email
                        st.session_state["reset_step"] = 2
                        st.rerun()
                    elif delivery_status == "RATE_LIMITED":
                        st.warning("Batas permintaan kode tercapai (maksimal 3 kali per jam untuk satu alamat). Tunggu hingga satu jam sebelum meminta kode lagi.")
                    elif delivery_status == "FAILED":
                        reason = st.session_state["reset_delivery_reason"]
                        if reason == "GMAIL_OTP_AUTH_FAILED":
                            st.error("Google menolak refresh token Gmail OTP. Jalankan ulang setup izin Gmail OTP.")
                        elif reason == "GMAIL_OTP_SEND_FAILED":
                            st.error("Gmail API menolak email OTP. Periksa konfigurasi dan log server.")
                        elif reason == "GMAIL_OTP_NOT_CONFIGURED":
                            st.error("Konfigurasi Gmail OTP belum lengkap. Periksa pengaturan email pengirim.")
                        else:
                            st.error("Layanan email gagal mengirim kode. Silakan coba lagi nanti.")
                    else:
                        st.info("Jika email terdaftar dan layanan tersedia, kode verifikasi akan dikirim. Periksa inbox dan folder spam.")
            if st.button("Kembali ke Login", key="btn_reset_back_login", width="stretch"):
                st.session_state["auth_mode"] = "login"
                st.session_state["reset_step"] = 1
                st.rerun()
        else:
            st.markdown("#### Langkah 2 dari 2 · Verifikasi kode")
            st.success(f"Kode verifikasi telah dikirim ke {st.session_state.get('reset_email_pending', 'email terdaftar')}. Periksa inbox dan folder spam.")
            with st.form("form_reset_password_step", clear_on_submit=False):
                reset_code_input = st.text_input("Kode Verifikasi 6 Digit", max_chars=6, key="reset_code_input", placeholder="Contoh: 123456")
                reset_new_pass = st.text_input("Kata Sandi Baru", type="password", key="reset_new_pass_input", placeholder="Minimal 6 karakter")
                reset_confirm_pass = st.text_input("Konfirmasi Kata Sandi Baru", type="password", key="reset_confirm_pass_input")
                verify_reset = st.form_submit_button("Verifikasi Kode & Simpan Password", type="primary", width="stretch")
            if verify_reset:
                if not reset_code_input or not reset_code_input.isdigit() or len(reset_code_input) != 6:
                    st.error("Masukkan kode verifikasi 6 digit yang dikirim ke email.")
                elif len(reset_new_pass) < 6:
                    st.error("Kata sandi baru minimal harus 6 karakter.")
                elif reset_new_pass != reset_confirm_pass:
                    st.error("Konfirmasi kata sandi tidak cocok.")
                elif auth_manager:
                    success, message = auth_manager.complete_password_reset_with_code(
                        st.session_state.get("reset_email_pending", ""), reset_code_input, reset_new_pass
                    )
                    if success:
                        st.session_state["reset_success_msg"] = message
                        st.session_state.pop("reset_email_pending", None)
                        st.session_state.pop("reset_delivery_status", None)
                        st.session_state.pop("reset_delivery_reason", None)
                        st.session_state["reset_step"] = 1
                        st.session_state["auth_mode"] = "login"
                        st.rerun()
                    else:
                        st.error(message)
            if st.button("Ubah Email / Kirim Ulang Kode", key="btn_reset_change_email", width="stretch"):
                st.session_state["reset_email_pending"] = ""
                st.session_state["reset_step"] = 1
                st.rerun()
      elif st.session_state["auth_mode"] in {"login", "register"}:
        # Header Logo Medis di Dalam Kartu
        icon_markup = """
        <svg width="34" height="34" viewBox="0 0 24 24" fill="#0a7295" aria-hidden="true">
          <path d="M12 21.35l-1.45-1.32C5.4 15.36 2 12.28 2 8.5 2 5.42 4.42 3 7.5 3c1.74 0 3.41.81 4.5 2.09C13.09 3.81 14.76 3 16.5 3 19.58 3 22 5.42 22 8.5c0 3.78-3.4 6.86-8.55 11.54L12 21.35z"/>
        </svg>
        """

        # Tampilan 1: Mode Masuk (Login)
        if st.session_state["auth_mode"] == "login":
            reset_success_msg = st.session_state.pop("reset_success_msg", None)
            if reset_success_msg:
                st.success(reset_success_msg)
            register_success_msg = st.session_state.pop("register_success_msg", None)
            if register_success_msg:
                st.success(register_success_msg)
            st.html(textwrap.dedent(f"""
            <div class="fade-in-up modern-white-card">
              <div style="display:flex; align-items:center; justify-content:center; gap:10px; margin-bottom:16px;">
                {icon_markup}
                <div style="font-size:0.95rem; font-weight:700; color:#0c3150; line-height:1.2; text-align:left;">
                  Sistem Cerdas<br><span style="font-weight:800; color:#0a7295;">Deteksi Jantung</span>
                </div>
              </div>
              <div style="font-size:1.65rem; font-weight:800; color:#0c3150; text-align:center; margin-bottom:4px; letter-spacing:-0.4px;">
                Selamat Datang
              </div>
              <div style="font-size:0.88rem; color:#64748b; text-align:center; margin-bottom:20px;">
                Masuk ke akun Anda untuk memulai analisis
              </div>
            </div>
            """))

            with st.form("form_login_manual", clear_on_submit=False):
                login_email = st.text_input("Email atau Username", placeholder="[ Masukkan email Anda ]")
                login_pass = st.text_input("Kata Sandi", type="password", placeholder="••••••••••••")

                c_chk, c_fgt = st.columns([1.1, 1.0])
                with c_chk:
                    remember_me = st.checkbox("Ingat Saya", value=True)
                with c_fgt:
                    st.markdown("<div style='padding-top:6px;'></div>", unsafe_allow_html=True)

                btn_submit_login = st.form_submit_button("Masuk", type="primary", width="stretch")

                if btn_submit_login:
                    # [ CEK INPUT ] Tahap 1 alur login: kedua kolom wajib terisi
                    if not login_email.strip() or not login_pass:
                        st.error("Harap isi semua kolom (Email/Username dan Kata Sandi).")
                    elif auth_manager:
                        # [ KONEKSI DB -> CEK AKUN -> VERIFIKASI SANDI ]
                        # sanitize + verifikasi + brute-force guard ditangani auth_manager
                        user_obj, err_msg, err_type = auth_manager.authenticate_user(login_email.strip(), login_pass)
                        if err_msg:
                            if err_type == "locked":
                                st.warning(err_msg)
                            elif err_type == "input":
                                st.error(err_msg)
                            else:
                                # Pesan ambigu: "Email atau kata sandi salah"
                                st.error(err_msg)
                                st.caption(
                                    "💡 Belum punya akun? Klik **Daftar Sekarang** di bawah, "
                                    "atau gunakan **Lupa Kata Sandi?** untuk pemulihan."
                                )
                        else:
                            # [ BUAT SESI ] Hanya data profil yang disimpan, bukan kata sandi
                            st.session_state["logged_in"] = True
                            st.session_state["user"] = {
                                "id": user_obj.get("id", ""),
                                "email": user_obj.get("email", login_email.strip().lower()),
                                "name": user_obj.get("name", login_email.strip().title()),
                                "picture": user_obj.get("picture", "")
                            }
                            st.success(f"Selamat datang, {st.session_state['user']['name']}!")
                            # [ REDIRECT ] Tahap akhir alur: arahkan ke dashboard utama
                            st.rerun()
                    else:
                        st.error("Modul autentikasi tidak tersedia. Mohon hubungi administrator.")

            if st.button("Lupa Kata Sandi?", key="btn_open_reset", width="stretch"):
                st.session_state["auth_mode"] = "reset"
                st.session_state["reset_step"] = 1
                st.rerun()

            # Pembatas "atau"
            st.markdown("""
            <div style="display:flex; align-items:center; text-align:center; margin:14px 0 12px; color:#64748b; font-size:0.84rem; font-weight:500;">
              <span style="flex:1; border-bottom:1px solid #e2e8f0;"></span>
              <span style="padding:0 12px; color:#94a3b8;">atau</span>
              <span style="flex:1; border-bottom:1px solid #e2e8f0;"></span>
            </div>
            """, unsafe_allow_html=True)

            # Tombol SSO Google
            if HAS_GOOGLE_AUTH:
                st.markdown(f"""
                <a href="{login_url}" class="google-login-btn-modern" target="_self">
                  <svg width="18" height="18" viewBox="0 0 48 48">
                    <path fill="#EA4335" d="M24 9.5c3.54 0 6.71 1.22 9.21 3.6l6.85-6.85C35.9 2.38 30.47 0 24 0 14.62 0 6.51 5.38 2.56 13.22l7.98 6.19C12.43 13.72 17.74 9.5 24 9.5z"/>
                    <path fill="#4285F4" d="M46.98 24.55c0-1.57-.15-3.09-.38-4.55H24v9.02h12.94c-.58 2.96-2.26 5.48-4.78 7.18l7.73 6c4.51-4.18 7.09-10.36 7.09-17.65z"/>
                    <path fill="#FBBC05" d="M10.53 28.59c-.48-1.45-.76-2.99-.76-4.59s.27-3.14.76-4.59l-7.98-6.19C.92 16.46 0 20.12 0 24c0 3.88.92 7.54 2.56 10.78l7.97-6.19z"/>
                    <path fill="#34A853" d="M24 48c6.48 0 11.93-2.13 15.89-5.81l-7.73-6c-2.15 1.45-4.92 2.3-8.16 2.3-6.26 0-11.57-4.22-13.47-9.91l-7.98 6.19C6.51 42.62 14.62 48 24 48z"/>
                  </svg>
                  <span>Lanjutkan dengan Google</span>
                </a>
                """, unsafe_allow_html=True)
            else:
                st.info(
                    "Login Google belum dikonfigurasi. Tambahkan `GOOGLE_CLIENT_ID`, "
                    "`GOOGLE_CLIENT_SECRET`, dan `GOOGLE_REDIRECT_URI` di App settings → Secrets."
                )

            # Footer: Belum punya akun? Daftar Sekarang
            c_f1, c_f2 = st.columns([1.1, 1.0])
            with c_f1:
                st.markdown("<p style='font-size:0.86rem; color:#64748b; margin-top:8px;'>Belum punya akun?</p>", unsafe_allow_html=True)
            with c_f2:
                if st.button("Daftar Sekarang", key="btn_to_register", width="stretch"):
                    st.session_state["auth_mode"] = "register"
                    st.rerun()

            # Akses cepat demo untuk evaluasi internal
            st.markdown("<div style='margin-top:12px;'></div>", unsafe_allow_html=True)
            if st.button("⚡ Pasien Demo", key="btn_quick_demo", width="stretch"):
                st.session_state["user"] = {
                    "id": "demo-12345",
                    "email": "pasien.jantung@gmail.com",
                    "name": "Budi Santoso",
                    "picture": "https://api.dicebear.com/7.x/avataaars/svg?seed=Budi"
                }
                st.rerun()

        # Tampilan 2: Mode Pendaftaran (Register)
        elif st.session_state["auth_mode"] == "register":
            st.html(textwrap.dedent(f"""
            <div class="fade-in-up modern-white-card">
              <div style="display:flex; align-items:center; justify-content:center; gap:10px; margin-bottom:16px;">
                {icon_markup}
                <div style="font-size:0.95rem; font-weight:700; color:#0c3150; line-height:1.2; text-align:left;">
                  Sistem Cerdas<br><span style="font-weight:800; color:#0a7295;">Deteksi Jantung</span>
                </div>
              </div>
              <div style="font-size:1.65rem; font-weight:800; color:#0c3150; text-align:center; margin-bottom:4px; letter-spacing:-0.4px;">
                Daftar Akun Baru
              </div>
              <div style="font-size:0.88rem; color:#64748b; text-align:center; margin-bottom:20px;">
                Mulai skrining dan analisis kardiovaskular cerdas
              </div>
            </div>
            """))

            with st.form("form_register_modern", clear_on_submit=False):
                reg_name = st.text_input("Nama Lengkap", placeholder="dr. Ahmad Dahlan / Siti Rahma")
                reg_email = st.text_input("Alamat Email", placeholder="nama@email.com")
                c_p1, c_p2 = st.columns(2)
                with c_p1:
                    reg_p1 = st.text_input("Kata Sandi", type="password", placeholder="Min. 6 karakter")
                with c_p2:
                    reg_p2 = st.text_input("Ulangi Sandi", type="password", placeholder="Konfirmasi sandi")

                agree_terms = st.checkbox("Saya menyetujui Kebijakan Privasi Data Medis", value=True)
                btn_reg = st.form_submit_button("Daftar Akun Baru", type="primary", width="stretch")

                if btn_reg:
                    if not reg_name.strip() or not reg_email.strip() or not reg_p1:
                        st.error("Harap lengkapi semua kolom pendaftaran.")
                    elif "@" not in reg_email:
                        st.error("Format alamat email tidak valid.")
                    elif reg_p1 != reg_p2:
                        st.error("Konfirmasi kata sandi tidak cocok.")
                    elif len(reg_p1) < 6:
                        st.error("Kata sandi minimal harus 6 karakter.")
                    elif not agree_terms:
                        st.warning("Anda harus menyetujui Kebijakan Privasi untuk mendaftar.")
                    else:
                        if auth_manager:
                            user_obj, err_msg = auth_manager.register_user(reg_name.strip(), reg_email.strip(), reg_p1)
                            if err_msg:
                                st.error(err_msg)
                            else:
                                st.session_state.pop("user", None)
                                st.session_state["logged_in"] = False
                                st.session_state["auth_mode"] = "login"
                                st.session_state["register_success_msg"] = (
                                    "Akun berhasil dibuat. Silakan masuk menggunakan email dan kata sandi yang Anda daftarkan."
                                )
                                st.rerun()
                        else:
                            st.error("Modul autentikasi tidak tersedia. Mohon hubungi administrator.")

            c_b1, c_b2 = st.columns([1.1, 1.0])
            with c_b1:
                st.markdown("<p style='font-size:0.86rem; color:#64748b; margin-top:8px;'>Sudah punya akun?</p>", unsafe_allow_html=True)
            with c_b2:
                if st.button("Masuk Sekarang", key="btn_to_login_view", width="stretch"):
                    st.session_state["auth_mode"] = "login"
                    st.rerun()

        # Kebijakan Privasi & Syarat Ketentuan Layanan
        if st.session_state["auth_mode"] != "reset":
          with st.expander("📜 Kebijakan Privasi & Syarat Ketentuan Layanan"):
            st.markdown("""
            **Kebijakan Privasi Data Medis:**
            - Dengan persetujuan Anda, data pemeriksaan dapat disimpan di basis data lokal untuk riwayat akun.
            - Jika fitur AI digunakan, data klinis dan/atau dokumen yang Anda kirimkan diproses oleh penyedia AI eksternal (Gemini atau router yang dikonfigurasi). Jangan unggah dokumen yang belum Anda tinjau atau yang memuat identitas pribadi yang tidak diperlukan.
            - Hasil WhatsApp hanya dikirim jika Anda memberi persetujuan terpisah. Data layanan ini bukan rekam medis rumah sakit; penghapusan dan retensi dikelola untuk akun pasien Anda.
            
            **Syarat & Ketentuan Layanan:**
            - Aplikasi **Sistem Cerdas Deteksi Jantung** berfungsi sebagai instrumen skrining dini dan media edukasi kesehatan kardiovaskular.
            - Skor model dan saran AI **BUKAN diagnosis medis** dan tidak menggantikan konsultasi dengan tenaga medis profesional.
            """)

    st.stop()


# ---------------------------------------------------------------------------
# Loader artefak & Model
# ---------------------------------------------------------------------------
ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(ROOT_DIR, "models", "best_model.pkl")
METRICS_PATH = os.path.join(ROOT_DIR, "models", "metrics.json")
IMPORTANCE_PATH = os.path.join(ROOT_DIR, "models", "feature_importance.json")


def _artifact_mtime(path: str) -> float:
    return os.path.getmtime(path) if os.path.exists(path) else 0.0


@st.cache_resource(max_entries=2)
def load_model(model_mtime: float):
    if not os.path.exists(MODEL_PATH):
        return None
    return joblib.load(MODEL_PATH)


@st.cache_data(max_entries=2)
def load_meta(metrics_mtime: float, importance_mtime: float):
    metrics, importance = {}, {}
    for path, target in ((METRICS_PATH, metrics), (IMPORTANCE_PATH, importance)):
        if os.path.exists(path):
            with open(path, encoding="utf-8") as fh:
                target.update(json.load(fh))
    return metrics, importance


@st.cache_data
def load_knowledge_base():
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        "knowledge_base.txt")
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            return f.read()
    return "Terapkan pola makan sehat, aktivitas fisik teratur, tidak merokok."


MODEL = load_model(_artifact_mtime(MODEL_PATH))
METRICS, IMPORTANCE = load_meta(
    _artifact_mtime(METRICS_PATH), _artifact_mtime(IMPORTANCE_PATH))
KB_TEXT = load_knowledge_base()


def _prediction_threshold() -> float:
    try:
        threshold = float(METRICS.get("recommended_threshold", 0.5))
    except (TypeError, ValueError):
        return 0.5
    return min(max(threshold, 0.01), 0.99)


PREDICTION_THRESHOLD = _prediction_threshold()
MODEL_VERSION = str(METRICS.get("model_version") or "unknown")

# ---------------------------------------------------------------------------
# Lapisan Generative AI (Gemini)
# ---------------------------------------------------------------------------
# Mesin RAG (Blueprint §4 langkah 4): pencarian konteks knowledge_base per
# indikator pasien via ChromaDB. Bila basis vektor/API tidak tersedia, sistem
# otomatis kembali ke injeksi penuh knowledge_base.txt (tetap aman offline).
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))
try:
    import rag_engine
    HAS_RAG = True
except ImportError:
    rag_engine = None
    HAS_RAG = False

try:
    import ai_safety
    import input_validation
except ImportError:
    ai_safety = None
    input_validation = None

SYSTEM_PROMPT_TEMPLATE = """Kamu adalah asisten kesehatan virtual cerdas yang berfokus pada pencegahan penyakit jantung. Peranmu adalah memberikan edukasi dan dukungan moral, BUKAN sebagai dokter.

Berikut adalah data pasien saat ini:
- Hasil Ekstraksi Lab: {data_lab_pasien}
- Skor skrining awal model (bukan probabilitas klinis): {persentase_risiko}/100
- Label skrining model: {label_model} (threshold {threshold_prediksi})
- Versi model: {model_version}
- Pangkalan Pengetahuan Terkait (RAG — paragraf paling relevan untuk pasien ini): {panduan_kemenkes}

TUGASMU:
1. Berikan analisis singkat tentang angka lab pasien dengan bahasa yang menenangkan, berempati, dan awam.
2. Berikan rekomendasi langkah pencegahan yang FOKUS HANYA pada gaya hidup sehat berdasarkan panduan yang diberikan.
3. ATURAN MUTLAK: Kamu DILARANG KERAS meresepkan obat, menyebutkan nama obat, atau memberikan diagnosis medis pasti.
4. Jangan menyimpulkan probabilitas penyakit individual dari skor model.
5. Selalu tutup dengan disclaimer bahwa hasil adalah skrining awal, bukan diagnosis medis, dan perlu dibahas dengan tenaga kesehatan.
"""

EKSTRAKSI_PROMPT = """Baca dokumen medis/lab pada lampiran ini. Ekstrak nilai metrik
pasien ke SATU objek JSON dengan key berikut (gunakan null bila tidak ada di dokumen):
{
  "age": integer, "sex": "Male" atau "Female",
  "cp": salah satu dari "typical angina","atypical angina","non-anginal","asymptomatic",
  "trestbps": angka mmHg, "chol": angka mg/dL,
  "fbs": true/false (gula darah puasa > 120 mg/dL),
  "restecg": salah satu "normal","st-t abnormality","lv hypertrophy",
  "thalach": angka detak jantung maksimal,
  "exang": true/false (nyeri dada saat olahraga),
  "oldpeak": angka, "slope": salah satu "upsloping","flat","downsloping",
  "ca": integer 0-3, "thal": salah satu "normal","fixed defect","reversable defect"
}
HANYA keluarkan JSON, tanpa teks lain."""


def gemini_ekstraksi_dokumen(file_bytes: bytes, mime: str) -> dict | None:
    """Multimodal: dokumen lab (gambar/PDF) -> dict metrik terstruktur."""
    if not HAS_GENAI:
        return None
    if mime not in {"application/pdf", "image/jpeg", "image/png"}:
        st.error("Tipe dokumen tidak didukung. Gunakan PDF, JPG, atau PNG.")
        return None
    if len(file_bytes) > 10 * 1024 * 1024:
        st.error("Ukuran dokumen maksimal 10 MB.")
        return None
    try:
        model = genai.GenerativeModel(GEMINI_MODEL)
        resp = model.generate_content(
            [EKSTRAKSI_PROMPT, {"mime_type": mime, "data": file_bytes}],
            request_options={"timeout": 60},
        )
        teks = resp.text.strip()
        if teks.startswith("```"):
            teks = teks.split("```")[1]
            teks = teks[4:] if teks.startswith("json") else teks
        return json.loads(teks.strip())
    except Exception as e:
        st.warning(f"Ekstraksi Gemini gagal: {e}")
        return None


def gemini_rekomendasi(data_lab: dict, persentase: float) -> str:
    """Text-gen: rakit prompt ber-guardrail -> narasi rekomendasi personal.
    Pembagian peran model pada gateway 9Router:
      - model utama (ROLE_MAIN) menulis narasi konsultasi untuk pengguna
      - model support_2 (ROLE_ANALYST) menganalisis angka lab menjadi ringkasan
        klinis yang memperkaya prompt (tugas latar belakang)
      - model support_1 (ROLE_RAG) meninjau guardrail medis dan memicu satu kali
        penulisan ulang bila ditemukan pelanggaran
    Konteks panduan diambil via RAG (ChromaDB) agar presisi sesuai indikator
    lab pasien; fallback ke knowledge base penuh bila RAG tidak tersedia.
    Bila router mati/tidak terkonfigurasi: jatuh ke Gemini, lalu template lokal."""
    if ai_safety is None:
        return "Rekomendasi AI tidak tersedia. Diskusikan hasil skrining dengan tenaga kesehatan."
    konteks = None
    if HAS_RAG:
        try:
            if rag_engine.is_rag_available():
                konteks = rag_engine.retrieve_context(data_lab, n_results=3)
        except Exception:
            konteks = None

    def _rakit_prompt(extra: str | None = None) -> str:
        p = SYSTEM_PROMPT_TEMPLATE.format(
            data_lab_pasien=json.dumps(data_lab, ensure_ascii=False, default=str),
            persentase_risiko=f"{persentase:.0f}",
            label_model=("Positif" if persentase / 100.0 >= PREDICTION_THRESHOLD else "Negatif"),
            threshold_prediksi=f"{PREDICTION_THRESHOLD:.4f}",
            model_version=MODEL_VERSION,
            panduan_kemenkes=konteks or KB_TEXT,
        )
        return f"{p}\n{extra}" if extra else p

    router_aktif = bool(ai_router and ai_router.is_configured())

    # Tugas latar belakang 1: analisis indikator lab oleh model support_2
    digest = None
    if router_aktif:
        try:
            digest = ai_router.analyze_lab(data_lab, persentase)
        except Exception:
            digest = None
    prompt = _rakit_prompt(
        f"ANALISIS PENDUKUNG (ringkasan indikator oleh model internal):\n{digest}"
        if digest else None)

    # Model utama: narasi konsultasi untuk pengguna
    narasi = ai_router.chat(prompt, role=ai_router.ROLE_MAIN) if router_aktif else None

    # Tugas latar belakang 2: peninjauan guardrail oleh model support_1
    st.session_state["ai_review_note"] = None
    narasi_aman = (
        ai_router.patient_safe_lifestyle_text(narasi)
        if narasi and ai_router and hasattr(ai_router, "patient_safe_lifestyle_text")
        else narasi if narasi and ai_safety.is_safe_patient_text(narasi) else None
    )
    if narasi and not narasi_aman:
        st.session_state["ai_review_note"] = (
            "Jawaban AI tidak ditampilkan karena tidak lolos pemeriksaan keselamatan.")
        return ai_safety.safe_static_recommendation()
    if narasi and router_aktif:
        try:
            ulasan = ai_router.review_guardrails(narasi)
        except Exception:
            ulasan = None
        if not ulasan or not ulasan.strip().upper().startswith("PASS"):
            st.session_state["ai_review_note"] = (
                "Jawaban AI tidak ditampilkan karena peninjauan keselamatan gagal.")
            return ai_safety.safe_static_recommendation()
        else:
            st.session_state["ai_review_note"] = (
                "Rekomendasi lolos peninjauan guardrail otomatis.")

    if narasi_aman:
        return narasi_aman

    # Fallback: Gemini langsung (perilaku lama)
    if HAS_GENAI:
        try:
            model = genai.GenerativeModel(GEMINI_MODEL)
            text = model.generate_content(
                prompt, request_options={"timeout": 90}).text
            text_aman = (
                ai_router.patient_safe_lifestyle_text(text)
                if ai_router and hasattr(ai_router, "patient_safe_lifestyle_text")
                else text if ai_safety.is_safe_patient_text(text) else None
            )
            if text_aman:
                return text_aman
            st.session_state["ai_review_note"] = (
                "Jawaban Gemini tidak ditampilkan karena tidak lolos pemeriksaan keselamatan.")
        except Exception:
            st.warning("Layanan AI sedang tidak tersedia; gunakan informasi statis dan konsultasikan ke tenaga kesehatan.")
    if ai_safety:
        return ai_safety.safe_static_recommendation()
    return rekomendasi_fallback(data_lab, persentase)


def rekomendasi_fallback(data_lab: dict, persentase: float) -> str:
    """Conservative static fallback; never invents patient-specific treatment."""
    if ai_safety:
        return ai_safety.safe_static_recommendation()
    return (
        "Rekomendasi personal belum tersedia. Ikuti arahan tenaga kesehatan dan "
        "konsultasikan hasil skrining ini; hasil bukan diagnosis medis."
    )


# ---------------------------------------------------------------------------
# Lapisan Predictive AI: preprocessing & prediksi
# ---------------------------------------------------------------------------
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "scripts"))
from preprocessing import ALL_FEATURES, prepare_input


def hitung_risiko(values: dict) -> float:
    if input_validation is None:
        raise RuntimeError("Modul validasi input tidak tersedia.")
    if MODEL is None:
        raise RuntimeError("Model machine learning belum tersedia.")
    errors = input_validation.validate_patient_data(values)
    if errors:
        raise ValueError("Data pemeriksaan tidak valid: " + "; ".join(errors))
    model_features = list(getattr(MODEL, "feature_names_in_", ALL_FEATURES))
    metadata = getattr(MODEL, "training_metadata_", {})
    if model_features != ALL_FEATURES or metadata.get("input_features") != ALL_FEATURES:
        raise RuntimeError("Skema fitur model tidak sinkron dengan form skrining.")
    if str(metadata.get("model_version", "unknown")) != MODEL_VERSION:
        raise RuntimeError("Versi artefak model tidak sinkron dengan metadata aplikasi.")
    X = prepare_input(values)
    return float(MODEL.predict_proba(X)[0, 1])


def prediksi_model(values: dict) -> tuple[float, bool]:
    """Return the model score and threshold-based screening label."""
    score = hitung_risiko(values)
    return score, score >= PREDICTION_THRESHOLD


@st.cache_data(max_entries=1)
def _training_numeric_bounds() -> dict[str, tuple[float, float]]:
    """Load robust training bounds used only for an OOD warning."""
    path = os.path.join(ROOT_DIR, "data", "heart_disease.csv")
    try:
        frame = pd.read_csv(path).rename(columns={"thalch": "thalach"})
        bounds = {}
        for field in ("age", "trestbps", "chol", "thalach", "oldpeak", "ca"):
            values = pd.to_numeric(frame.get(field), errors="coerce").dropna()
            if not values.empty:
                bounds[field] = (float(values.quantile(0.01)),
                                 float(values.quantile(0.99)))
        return bounds
    except Exception:
        log.warning("Batas OOD data latih tidak dapat dimuat.", exc_info=True)
        return {}


def _ood_warnings(values: dict) -> list[str]:
    """Return warnings for numeric inputs outside the central training range."""
    warnings = []
    for field, (lower, upper) in _training_numeric_bounds().items():
        try:
            value = float(values.get(field))
        except (TypeError, ValueError):
            continue
        if value < lower or value > upper:
            warnings.append(
                f"{field}={value:g} berada di luar sebaran utama data latih "
                f"({lower:g}–{upper:g}). Hasil hanya indikatif dan perlu "
                "ditinjau tenaga kesehatan."
            )
    return warnings


def saran_kartu(data_lab: dict) -> list[dict]:
    """Menghasilkan kartu rekomendasi terstruktur sesuai tampilan desain acuan."""
    out = []
    tb = data_lab.get("trestbps")
    chol = data_lab.get("chol")
    fbs = data_lab.get("fbs")
    thalach = data_lab.get("thalach")
    age = data_lab.get("age")

    try:
        # 1. Kolesterol
        if chol is not None and float(chol) > 200:
            out.append({
                "ikon": "🥗",
                "bg": "#f0fdf4",
                "judul": "🥗 Kolesterol",
                "teks": "Kolesterol di atas normal (>200 mg/dL) — kurangi gorengan & jeroan, perbanyak serat dan protein ikan."
            })
        # 2. Kebugaran / Detak jantung
        if thalach is not None and age is not None:
            maks = 220 - int(age)
            if float(thalach) <= 0.90 * maks:
                out.append({
                    "ikon": "🏃‍♀️",
                    "bg": "#fef9c3",
                    "judul": "🏃‍♀️ Kebugaran",
                    "teks": "Kapasitas latih jantung rendah — jalan cepat 30 menit/hari (target 150 menit/minggu)."
                })
        # 3. Tekanan darah
        if tb is not None and float(tb) >= 140:
            out.append({
                "ikon": "🩺",
                "bg": "#fee4e2",
                "judul": "🩺 Tekanan Darah",
                "teks": f"Tekanan darah tinggi ({int(tb)} mmHg) — batasi garam maks 1 sdt/hari dan kelola stres."
            })
        # 4. Gula darah
        if fbs in (True, 1, "1"):
            out.append({
                "ikon": "🩸",
                "bg": "#fef3c7",
                "judul": "🩸 Gula Darah",
                "teks": "Gula darah puasa >120 mg/dL — batasi konsumsi gula dan pilih karbohidrat kompleks."
            })
    except (TypeError, ValueError):
        pass

    if not out:
        out.append({
            "ikon": "✅",
            "bg": "#f0fdf4",
            "judul": "✅ Kondisi Optimal",
            "teks": "Hasil pemeriksaan Anda dalam rentang wajar. Pertahankan gaya hidup aktif dan pola makan seimbang!"
        })
    return out[:2]


def render_gauge_svg(percentage: float, warna: str, badge: str, pesan: str) -> str:
    """Render semi-circle gauge SVG dengan viewBox proporsional agar hemat ruang."""
    p = max(0.0, min(1.0, percentage / 100.0))
    # R = 70, semi-circle arc length = pi * 70 = 219.91
    arc_len = 219.91
    offset = arc_len * (1.0 - p)

    if p <= 0.40:
        grad_start = "#22c55e"  # Hijau segar
        grad_end = "#a3e635"    # Lime terang
    elif p <= 0.70:
        grad_start = "#f59e0b"  # Kuning / amber
        grad_end = "#f97316"    # Orange
    else:
        grad_start = "#ef4444"  # Merah
        grad_end = "#b91c1c"    # Crimson

    return f"""
    <div class="gauge-card-content">
      <div class="gauge-visual">
        <svg viewBox="0 0 170 95" class="gauge-svg">
          <defs>
            <linearGradient id="gaugeGrad" x1="0%" y1="0%" x2="100%" y2="0%">
              <stop offset="0%" stop-color="{grad_start}" />
              <stop offset="100%" stop-color="{grad_end}" />
            </linearGradient>
          </defs>
          <path d="M 15 82 A 70 70 0 0 1 155 82" fill="none" stroke="#e9edf2" stroke-width="14" stroke-linecap="round" />
          <path d="M 15 82 A 70 70 0 0 1 155 82" fill="none" stroke="url(#gaugeGrad)" stroke-width="14" stroke-linecap="round"
                stroke-dasharray="{arc_len}" stroke-dashoffset="{offset:.2f}" />
          <text x="85" y="78" text-anchor="middle" class="gauge-center-text">{percentage:.0f}%</text>
        </svg>
      </div>
      <div class="gauge-info">
        <div class="gauge-headline" style="color: {warna};">{percentage:.0f}% - {badge}</div>
        <div class="gauge-description">{pesan}</div>
      </div>
    </div>
    """


def render_ring_gauge_svg(percentage: float, caption: str, grad_start: str, grad_end: str) -> str:
    """Render nilai skor model pada skala 0–100; bukan probabilitas klinis."""
    p = max(0.0, min(1.0, percentage / 100.0))
    r = 52.0
    circ = 2.0 * 3.141592653589793 * r
    offset = circ * (1.0 - p)
    return f"""
    <div class="hds-ring-wrap">
      <svg viewBox="0 0 140 140" class="hds-ring-svg">
        <defs>
          <linearGradient id="hdsRingGrad" x1="0%" y1="0%" x2="100%" y2="100%">
            <stop offset="0%" stop-color="{grad_start}"/>
            <stop offset="100%" stop-color="{grad_end}"/>
          </linearGradient>
        </defs>
        <circle class="hds-ring-track" cx="70" cy="70" r="{r}"/>
        <circle class="hds-ring-fill" cx="70" cy="70" r="{r}" stroke="url(#hdsRingGrad)"
                stroke-dasharray="{circ:.1f}" stroke-dashoffset="{offset:.1f}"/>
        <text class="hds-ring-value" x="70" y="74" text-anchor="middle">{percentage:.0f}/100</text>
        <text class="hds-ring-caption" x="70" y="92" text-anchor="middle">{caption}</text>
      </svg>
    </div>
    """


def _html_kartu_saran(kartu: list[dict]) -> str:
    """Render daftar saran menjadi kartu ala desain acuan."""
    cards_html = []
    for k in kartu:
        cards_html.append(
            f'<div class="rekom-item">'
            f'<div class="rekom-icon-box" style="background:{k["bg"]};">{k["ikon"]}</div>'
            f'<div class="rekom-text-box">'
            f'<div class="rekom-title">{k["judul"]}</div>'
            f'<div class="rekom-desc">{k["teks"]}</div>'
            f'</div></div>'
        )
    return f'<div class="rekom-container">{"".join(cards_html)}</div>'


def generate_pdf_report(values: dict, risiko: float, badge: str, pesan: str, user_name: str = "Pasien") -> bytes:
    """Menghasilkan berkas PDF laporan analisis risiko jantung medis menggunakan ReportLab."""
    import datetime
    from reportlab.lib.pagesizes import letter
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, HRFlowable
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib import colors

    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=letter, rightMargin=36, leftMargin=36, topMargin=36, bottomMargin=36)
    styles = getSampleStyleSheet()
    story = []

    title_style = ParagraphStyle(
        'DocTitle',
        parent=styles['Heading1'],
        fontName='Helvetica-Bold',
        fontSize=18,
        textColor=colors.HexColor('#0f172a'),
        spaceAfter=4,
    )
    subtitle_style = ParagraphStyle(
        'DocSub',
        parent=styles['Normal'],
        fontName='Helvetica',
        fontSize=9.5,
        textColor=colors.HexColor('#64748b'),
        spaceAfter=12,
    )
    story.append(Paragraph("Sistem Cerdas Analisis Risiko Penyakit Jantung", title_style))
    story.append(Paragraph(f"Laporan Klinis Predictive AI &bull; Waktu Analisis: {datetime.datetime.now().strftime('%d %B %Y, %H:%M WIB')}", subtitle_style))
    story.append(HRFlowable(width="100%", thickness=1.5, color=colors.HexColor('#1d4ed8'), spaceAfter=14))

    u_sex_str = "Pria" if values.get("sex") == "Male" else "Wanita"
    p_data = [
        ["Nama Pasien:", html.escape(str(user_name)), "ID Pemeriksaan:", f"#JTG-{values.get('age', 58)}{str(values.get('trestbps', 130))[:2]}"],
        ["Usia:", f"{values.get('age', 58)} Tahun", "Jenis Kelamin:", u_sex_str],
        ["Tekanan Darah:", f"{values.get('trestbps', 130)} mmHg", "Kolesterol Total:", f"{values.get('chol', 220)} mg/dL"],
        ["Detak Jantung Maks:", f"{values.get('thalach', 140)} bpm", "Gula Darah Puasa:", ">120 mg/dL" if values.get("fbs") else "Normal (≤120 mg/dL)"],
        ["Tipe Nyeri Dada:", str(values.get("cp", "asymptomatic")), "Hasil EKG:", str(values.get("restecg", "normal"))],
        ["Kemiringan ST:", str(values.get("slope", "downsloping")), "Penurunan ST:", f"{float(values.get('oldpeak', 0.5)):.2f}"],
    ]
    t_patient = Table(p_data, colWidths=[110, 160, 110, 160])
    t_patient.setStyle(TableStyle([
        ('FONTNAME', (0,0), (-1,-1), 'Helvetica'),
        ('FONTSIZE', (0,0), (-1,-1), 8.5),
        ('TEXTCOLOR', (0,0), (0,-1), colors.HexColor('#475467')),
        ('TEXTCOLOR', (2,0), (2,-1), colors.HexColor('#475467')),
        ('FONTNAME', (0,0), (0,-1), 'Helvetica-Bold'),
        ('FONTNAME', (2,0), (2,-1), 'Helvetica-Bold'),
        ('BACKGROUND', (0,0), (-1,-1), colors.HexColor('#f8fafc')),
        ('GRID', (0,0), (-1,-1), 0.5, colors.HexColor('#e2e8f0')),
        ('PADDING', (0,0), (-1,-1), 4.5),
    ]))
    story.append(t_patient)
    story.append(Spacer(1, 14))

    threshold_percent = PREDICTION_THRESHOLD * 100.0
    risk_color = colors.HexColor('#16a34a') if risiko < threshold_percent else (colors.HexColor('#f59e0b') if risiko <= 70 else colors.HexColor('#dc2626'))
    res_style = ParagraphStyle(
        'RiskRes',
        parent=styles['Heading2'],
        fontName='Helvetica-Bold',
        fontSize=14,
        textColor=risk_color,
        spaceAfter=4
    )
    story.append(Paragraph(f"Skor Skrining Awal Model: {risiko:.1f}/100 &mdash; {badge}", res_style))
    label_pdf = "Positif" if risiko / 100.0 >= PREDICTION_THRESHOLD else "Negatif"

    story.append(Paragraph(
        f"Model {html.escape(MODEL_VERSION)} &bull; threshold {PREDICTION_THRESHOLD:.4f} &bull; "
        f"label skrining: {label_pdf}",
        ParagraphStyle('ModelMeta', parent=styles['Normal'], fontSize=8.5,
                       textColor=colors.HexColor('#64748b'), spaceAfter=6)))
    story.append(Paragraph(html.escape(str(pesan)), ParagraphStyle('RiskMsg', parent=styles['Normal'], fontSize=9.5, textColor=colors.HexColor('#334155'), spaceAfter=14)))

    story.append(Paragraph("<b>Rekomendasi Personal Klinis (AI):</b>", ParagraphStyle('RecHead', parent=styles['Normal'], fontSize=11, textColor=colors.HexColor('#0f172a'), spaceAfter=6)))
    saran_items = saran_kartu(values)
    for s in saran_items:
        story.append(Paragraph(f"&bull; <b>{s['judul']}:</b> {s['teks']}", ParagraphStyle('RecItem', parent=styles['Normal'], fontSize=9, textColor=colors.HexColor('#334155'), spaceAfter=4)))

    story.append(Spacer(1, 14))
    story.append(HRFlowable(width="100%", thickness=0.8, color=colors.HexColor('#cbd5e1'), spaceAfter=8))
    story.append(Paragraph("<i>Catatan: skor ini merupakan skrining komputasional awal yang belum tervalidasi sebagai probabilitas klinis individual; bukan diagnosis dan bukan pengganti penilaian tenaga kesehatan.</i>", ParagraphStyle('Disc', parent=styles['Italic'], fontSize=8, textColor=colors.HexColor('#64748b'))))

    doc.build(story)
    return buf.getvalue()


def _pesan_whatsapp(values: dict, risiko: float, badge: str, pesan: str, nama: str, narasi: str = "") -> str:
    """Rangkai pesan ringkas + rekomendasi AI untuk notifikasi WhatsApp."""
    jk = "Pria" if values.get("sex") == "Male" else "Wanita"
    baris = [
        "🩺 *HASIL SKRINING AWAL MODEL*",
        f"Pasien : {nama}",
        f"Usia : {values.get('age')} thn ({jk})",
        f"Tekanan Darah : {values.get('trestbps')} mmHg",
        f"Kolesterol : {values.get('chol')} mg/dL",
        "",
        f"Skor skrining awal model : *{risiko:.0f}/100* ({badge})",
        f"Label model : {'Positif' if risiko / 100.0 >= PREDICTION_THRESHOLD else 'Negatif'} "
        f"(threshold {PREDICTION_THRESHOLD:.4f}, model {MODEL_VERSION})",
        pesan,
        "",
        "🌿 Rekomendasi:",
    ]
    for k in saran_kartu(values):
        baris.append(f"• {k['teks']}")
    if narasi:
        baris.append("")
        baris.append(str(narasi).strip()[:1200])
    baris.append("")
    baris.append("_Analisis oleh AI — bukan pengganti diagnosis dokter._")
    return "\n".join(baris)


def _auto_send_whatsapp(values: dict, risiko: float, badge: str, pesan: str, narasi: str = "") -> None:
    """Kirim hasil ke WhatsApp hanya setelah persetujuan eksplisit pasien."""
    rid = st.session_state.get("last_rid")
    if not rid:
        return
    owner_id = st.session_state.get("last_owner_id")
    if not st.session_state.get("wa_delivery_consent", False):
        st.session_state["wa_auto_note"] = (
            "Pengiriman WhatsApp tidak dilakukan karena persetujuan pengiriman belum diberikan.")
        return

    done = st.session_state.setdefault("wa_auto_sent", set())
    if rid in done:
        return
    done.add(rid)  # tandai agar tidak terkirim ulang pada setiap rerun

    kontak = st.session_state.get("pasien_kontak", {})
    nama = (kontak.get("nama") or "").strip() or st.session_state.get("user", {}).get("name", "Pasien")
    no_wa = (kontak.get("no_wa") or "").strip()
    configured = bool(whatsapp_notifier) and whatsapp_notifier.is_configured()

    if not configured:
        st.session_state["wa_auto_note"] = "ℹ️ Pengiriman otomatis belum aktif — gateway WhatsApp belum dikonfigurasi di `.env`."
        if db_store and owner_id:
            db_store.update_whatsapp_status(rid, "skipped", owner_id)
        return
    if not no_wa:
        st.session_state["wa_auto_note"] = "⚠️ Pengiriman WhatsApp otomatis dilewati — nomor WhatsApp pasien belum diisi."
        if db_store and owner_id:
            db_store.update_whatsapp_status(rid, "skipped", owner_id)
        return
    # Validasi dinamis: nomor baru mana pun boleh dikirim selama formatnya
    # valid — tidak perlu ada di daftar kontak gateway terlebih dahulu.
    if not whatsapp_notifier.is_valid_number(no_wa):
        n_fmt = whatsapp_notifier.normalize_number(no_wa)
        st.session_state["wa_auto_note"] = f"⚠️ Nomor WhatsApp '{no_wa}' tidak valid — gunakan format 08xxxxxxxxxx atau +62xxxxxxxxxx."
        print(f"[WA] auto_send rid={rid} nomor invalid input={no_wa!r} normalized={n_fmt!r}")
        if db_store and owner_id:
            db_store.update_whatsapp_status(rid, "invalid", owner_id)
        return

    msg = _pesan_whatsapp(values, risiko, badge, pesan, nama, narasi)
    n_tujuan = whatsapp_notifier.normalize_number(no_wa)
    st.session_state["wa_auto_note"] = f"📲 Hasil & rekomendasi sedang dikirim otomatis ke WhatsApp {nama} ({n_tujuan})."

    def _task():
        ok, info = whatsapp_notifier.send_whatsapp(no_wa, msg)
        print(f"[WA] send to={n_tujuan} ok={ok} info={info}")
        if db_store and owner_id:
            db_store.update_whatsapp_status(rid, "sent" if ok else "failed", owner_id)

    try:
        import threading
        threading.Thread(target=_task, name=f"wa_send_{rid}", daemon=True).start()
    except Exception:
        _task()


def render_output_page(values: dict) -> None:
    """Halaman Hasil Analisis AI — dashboard klinis dua kolom: sidebar profil
    pasien di kiri dan area hasil (ringkasan + risiko + rekomendasi) di kanan."""
    # ---- Komputasi skor skrining model (bukan probabilitas klinis) ----
    if input_validation is None:
        st.error("Validasi input tidak tersedia; hasil tidak dapat ditampilkan.")
        return
    errors = input_validation.validate_patient_data(values)
    if errors:
        st.error("Data pemeriksaan tidak valid:")
        for error in errors:
            st.write(f"- {error}")
        return
    probabilitas, label_positif = prediksi_model(values)
    risiko = probabilitas * 100.0
    for warning in _ood_warnings(values):
        st.warning("Peringatan OOD: " + warning)
    threshold_percent = PREDICTION_THRESHOLD * 100.0
    if risiko < threshold_percent:
        warna, badge, cap = "#16a34a", "SKOR AWAL RELATIF RENDAH", "SKRINING"
        gs, ge = "#22c55e", "#a3e635"
        tag_bg, tag_fg, tag_bd = "#ECFDF5", "#059669", "#A7F3D0"
        pesan = "Skor model relatif rendah; hasil ini tidak menyingkirkan kemungkinan kondisi kesehatan. Diskusikan kekhawatiran Anda dengan tenaga kesehatan."
    elif risiko <= 70:
        warna, badge, cap = "#f59e0b", "SKOR AWAL SEDANG", "SKRINING"
        gs, ge = "#f59e0b", "#f97316"
        tag_bg, tag_fg, tag_bd = "#FFFBEB", "#D97706", "#FDE68A"
        pesan = "Skor model berada pada kelompok sedang; bicarakan hasil skrining dan faktor kesehatan Anda dengan tenaga kesehatan."
    else:
        warna, badge, cap = "#dc2626", "SKOR AWAL RELATIF TINGGI", "SKRINING"
        gs, ge = "#ef4444", "#b91c1c"
        tag_bg, tag_fg, tag_bd = "#FEF2F2", "#DC2626", "#FECACA"
        pesan = "Skor model relatif tinggi; jadwalkan konsultasi dengan tenaga kesehatan untuk penilaian klinis yang sesuai."

    # ---- Konteks parameter klinis ----
    u_age = values.get("age", 58)
    jk = "Pria" if values.get("sex") == "Male" else "Wanita"
    u_bp = values.get("trestbps", 130)
    u_chol = values.get("chol", 220)
    u_thalach = values.get("thalach", 140)
    u_fbs = "Tinggi (>120 mg/dL)" if values.get("fbs") in (True, 1, "1") else "Normal (≤120 mg/dL)"
    u_cp_map = {
        "typical angina": "Typical Angina",
        "atypical angina": "Atypical Angina",
        "non-anginal": "Non-anginal",
        "asymptomatic": "Asimptomatik (tanpa nyeri)"
    }
    u_cp = u_cp_map.get(str(values.get("cp")), str(values.get("cp")))
    u_restecg = str(values.get("restecg", "normal"))
    u_slope = str(values.get("slope", "downsloping"))
    u_oldpeak = float(values.get("oldpeak", 0.5))

    # ---- Konteks identitas & kontak pasien (sesi) ----
    user = st.session_state.get("user", {})
    kontak = st.session_state.get("pasien_kontak", {})
    nama = (kontak.get("nama") or "").strip() or user.get("name", "Pasien")
    no_wa = (kontak.get("no_wa") or "").strip() or "Belum diisi"
    email = user.get("email", "—") or "—"
    nama_html = html.escape(str(nama), quote=True)
    no_wa_html = html.escape(str(no_wa), quote=True)
    email_html = html.escape(str(email), quote=True)
    exam_id = f"JTG-{u_age}{str(u_bp)[:2]}"

    bp_val = int(u_bp)
    chol_val = int(u_chol)
    bp_status = "Optimal" if bp_val < 120 else ("Pre-Hipertensi" if bp_val < 140 else "Hipertensi")
    bp_color = "#16a34a" if bp_val < 120 else ("#f59e0b" if bp_val < 140 else "#dc2626")
    chol_status = "Normal" if chol_val < 200 else ("Batas Waspada" if chol_val < 240 else "Tinggi")
    chol_color = "#16a34a" if chol_val < 200 else ("#f59e0b" if chol_val < 240 else "#dc2626")

    avatar_svg = (
        '<svg width="50" height="50" viewBox="0 0 24 24" fill="none" xmlns="http://www.w3.org/2000/svg">'
        '<circle cx="12" cy="8.1" r="4.05" fill="#0A7295"/>'
        '<path d="M3.7 20.6c0-4.05 3.72-6.3 8.3-6.3s8.3 2.25 8.3 6.3v.3a1 1 0 0 1-1 1H4.7a1 1 0 0 1-1-1z" fill="#0EA5E9"/>'
        '</svg>'
    )

    # ================== LAYOUT DUA KOLOM UTAMA ==================
    col_profile, col_main = st.columns([0.29, 1.05], gap="medium")

    # ---------- LEFT SIDEBAR: Profil Pasien ----------
    with col_profile:
        st.markdown(f"""
        <div class="hds-profile-card">
          <div class="hds-profile-head">
            <div class="hds-avatar">{avatar_svg}</div>
            <div class="hds-name">{nama_html}</div>
            <div class="hds-role">🫀 Pasien Skrining Kardiovaskular</div>
          </div>
          <div class="hds-profile-body">
            <div class="hds-meta-row"><div class="hds-meta-ico">🆔</div><div><div class="hds-meta-label">ID Pasien</div><div class="hds-meta-val">#{exam_id}</div></div></div>
            <div class="hds-meta-row"><div class="hds-meta-ico">👤</div><div><div class="hds-meta-label">Nama Lengkap</div><div class="hds-meta-val">{nama_html}</div></div></div>
            <div class="hds-meta-row"><div class="hds-meta-ico">🎂</div><div><div class="hds-meta-label">Usia &amp; Gender</div><div class="hds-meta-val">{u_age} thn · {jk}</div></div></div>
            <div class="hds-meta-row"><div class="hds-meta-ico">📱</div><div><div class="hds-meta-label">Kontak / WhatsApp</div><div class="hds-meta-val">{no_wa_html}</div></div></div>
            <div class="hds-meta-row"><div class="hds-meta-ico">✉️</div><div><div class="hds-meta-label">Email</div><div class="hds-meta-val">{email_html}</div></div></div>
            <div class="hds-tag" style="background:{tag_bg};color:{tag_fg};border-color:{tag_bd};">{badge} · {risiko:.0f}/100</div>
          </div>
        </div>
        """, unsafe_allow_html=True)
        st.space("small")
        if st.button("⬅️ Kembali ke Input", type="primary", key="btn_kembali_sidebar", width="stretch", wrap=True):
            st.session_state["screening_step"] = "input"
            st.session_state["screening_loading"] = False
            st.session_state.page = "input"
            st.rerun()

    # ---------- MAIN CONTENT AREA ----------
    with col_main:
        # TOP: Kartu Ringkasan Parameter Klinis
        st.markdown(textwrap.dedent(f"""
        <div class="hds-summary-card">
          <div class="hds-section-title">🧾 Ringkasan Parameter Klinis
            <span class="hds-badge-soft">✅ Analisis Selesai</span>
          </div>
          <div class="hds-summary-grid">
            <div class="hds-summary-item"><div class="hds-summary-ico">🎂</div><div><div class="hds-summary-label">Usia</div><div class="hds-summary-val">{u_age} <span class="hds-summary-unit">thn</span></div></div></div>
            <div class="hds-summary-item"><div class="hds-summary-ico">⚥</div><div><div class="hds-summary-label">Jenis Kelamin</div><div class="hds-summary-val">{jk}</div></div></div>
            <div class="hds-summary-item"><div class="hds-summary-ico">🩺</div><div><div class="hds-summary-label">Tekanan Darah</div><div class="hds-summary-val">{bp_val} <span class="hds-summary-unit">mmHg</span></div></div></div>
            <div class="hds-summary-item"><div class="hds-summary-ico">🧪</div><div><div class="hds-summary-label">Kolesterol</div><div class="hds-summary-val">{chol_val} <span class="hds-summary-unit">mg/dL</span></div></div></div>
          </div>
        </div>
        """), unsafe_allow_html=True)

        # BOTTOM: grid responsif (Risiko | Rekomendasi)
        result_grid = st.grid(2, min_column_width=340, gap="medium")

        with result_grid.cell():
            panel_html = (
                '<div class="hds-panel-card">'
                '<div class="hds-section-title">📈 Skor Skrining Awal Model'
                '<span class="hds-badge-soft">Predictive AI</span></div>'
                f'{render_ring_gauge_svg(risiko, cap, gs, ge).strip()}'
                '<div class="hds-gauge-verdict">'
                f'<div class="hds-gauge-badge" style="color:{warna};">{badge}</div>'
                f'<div class="hds-gauge-pesan">{pesan}</div>'
                '</div><div class="hds-vital-grid">'
                f'<div class="hds-vital-card" style="border-top-color:{bp_color};"><div class="hds-vital-ico">🩺</div><div class="hds-vital-label">Tekanan Darah</div><div class="hds-vital-value">{bp_val} mmHg</div><div class="hds-vital-status" style="color:{bp_color};">{bp_status}</div></div>'
                f'<div class="hds-vital-card" style="border-top-color:{chol_color};"><div class="hds-vital-ico">🧪</div><div class="hds-vital-label">Kolesterol</div><div class="hds-vital-value">{chol_val} mg/dL</div><div class="hds-vital-status" style="color:{chol_color};">{chol_status}</div></div>'
                f'<div class="hds-vital-card" style="border-top-color:#0EA5E9;"><div class="hds-vital-ico">💓</div><div class="hds-vital-label">Detak Maksimal</div><div class="hds-vital-value">{u_thalach} bpm</div><div class="hds-vital-status" style="color:#0A7295;">Zona Latihan</div></div>'
                '</div></div>'
            )
            st.markdown(panel_html, unsafe_allow_html=True)
            st.caption(
                f"Model {MODEL_VERSION} • threshold klasifikasi "
                f"{PREDICTION_THRESHOLD:.3f} • label skrining: "
                f"{'Positif' if label_positif else 'Negatif'}"
            )

            # Tombol aksi memakai horizontal container native agar wrap otomatis.
            st.space("small")
            with st.container(horizontal=True, gap="small", vertical_alignment="center"):
                if st.button("🔄 Sesuaikan", width="stretch", type="secondary", key="btn_sesuaikan_gauge", wrap=True):
                    st.session_state.page = "input"
                    st.session_state.screening_step = "input"
                    st.session_state.screening_loading = False
                    st.rerun()
                st.download_button(
                    "📥 Unduh JSON",
                    data=json.dumps({
                        "input_pasien": values,
                        "skor_skrining_model_0_100": round(risiko, 1),
                        "kategori_skrining": badge,
                        "label_model": "positif" if label_positif else "negatif",
                        "threshold_prediksi": PREDICTION_THRESHOLD,
                        "model_version": MODEL_VERSION,
                    }, indent=2),
                    file_name=f"analisis_jantung_{u_age}thn.json",
                    mime="application/json",
                    width="stretch",
                    key="dl_json_gauge",
                    wrap=True,
                )
                try:
                    user_name = st.session_state.get("user", {}).get("name", "Pasien")
                    pdf_bytes = generate_pdf_report(values, risiko, badge, pesan, user_name)
                    st.download_button(
                        "📄 Unduh PDF",
                        data=pdf_bytes,
                        file_name=f"laporan_medis_jantung_{u_age}thn.pdf",
                        mime="application/pdf",
                        width="stretch",
                        key="dl_pdf_gauge",
                        wrap=True,
                    )
                except Exception as e:
                    st.caption(f"PDF: {e}")

            with st.expander("🔍 Lihat angka yang dipakai model", expanded=False):
                st.json(values)

            with st.expander("🏥 Langkah Tindak Lanjut Klinis", expanded=False):
                st.markdown("""
                <div style="font-size: 0.85rem; color: #334155; line-height: 1.6;">
                  <div style="display: flex; gap: 10px; margin-bottom: 10px; align-items: flex-start;">
                    <span style="font-size: 1.1rem;">🩺</span>
                    <div><b>Konsultasi Medis:</b> Diskusikan hasil evaluasi skrining ini kepada dokter umum atau spesialis jantung (Sp.JP) untuk pemeriksaan klinis lanjutan.</div>
                  </div>
                  <div style="display: flex; gap: 10px; margin-bottom: 10px; align-items: flex-start;">
                    <span style="font-size: 1.1rem;">📅</span>
                    <div><b>Pemeriksaan Ulang:</b> Jadwalkan cek profil lipid darah (kolesterol LDL, HDL, trigliserida) dan tensi secara berkala tiap 3–6 bulan.</div>
                  </div>
                  <div style="display: flex; gap: 10px; align-items: flex-start;">
                    <span style="font-size: 1.1rem;">🎯</span>
                    <div><b>Target Pengendalian:</b> Tekanan darah &lt; 120/80 mmHg, Kolesterol total &lt; 200 mg/dL, dan aktivitas fisik teratur minimal 150 menit/minggu.</div>
                  </div>
                </div>
                """, unsafe_allow_html=True)

            with st.expander("📋 Semua parameter klinis lengkap", expanded=False):
                st.markdown(f"""
                <div class="chips-flex-row">
                  <div class="param-chip">💓 Detak Maksimal: <b>{u_thalach} bpm</b></div>
                  <div class="param-chip">🩸 Gula Darah Puasa: <b>{u_fbs}</b></div>
                  <div class="param-chip">🫀 Tipe Nyeri Dada: <b>{u_cp}</b></div>
                  <div class="param-chip">📉 Penurunan ST: <b>{u_oldpeak:.2f}</b></div>
                  <div class="param-chip">📈 Hasil EKG: <b>{u_restecg}</b></div>
                  <div class="param-chip">📐 ST Slope: <b>{u_slope}</b></div>
                </div>
                """, unsafe_allow_html=True)

        with result_grid.cell():
            st.markdown(
                '<div class="hds-panel-card"><div class="hds-section-title">🌱 Rekomendasi Personal Klinis'
                '<span class="hds-badge-soft">Generative AI</span></div>'
                + _html_kartu_saran(saran_kartu(values)) + '</div>',
                unsafe_allow_html=True)

            # Narasi mendalam Router AI / Gemini / Fallback
            nilai_kunci = json.dumps(values, sort_keys=True, ensure_ascii=False, default=str)
            kunci_hasil = hashlib.sha256(nilai_kunci.encode("utf-8")).hexdigest()
            if st.session_state.get("rekom_key") != kunci_hasil:
                st.session_state.pop("rekom_text", None)
            if "rekom_text" not in st.session_state:
                with st.spinner("Menyusun rekomendasi personal klinis (Generative AI)..."):
                    router_siap = bool(ai_router and ai_router.is_configured())
                    if (HAS_GENAI or router_siap) and risiko >= (PREDICTION_THRESHOLD * 100.0):
                        st.session_state["rekom_text"] = gemini_rekomendasi(values, risiko)
                    else:
                        st.session_state["rekom_text"] = rekomendasi_fallback(values, risiko)
                    st.session_state["rekom_key"] = kunci_hasil

            if "rekom_text" in st.session_state:
                st.divider()
                st.markdown(st.session_state["rekom_text"])
                if st.session_state.get("ai_review_note"):
                    st.caption(st.session_state["ai_review_note"])

            # Persistensi rekomendasi ke SQLite + pengiriman WhatsApp otomatis (latar belakang)
            rid = st.session_state.get("last_rid")
            if db_store and rid:
                db_store.update_rekomendasi(
                    rid, st.session_state.get("rekom_text", ""), _current_owner_id())
            _auto_send_whatsapp(values, risiko, badge, pesan, st.session_state.get("rekom_text", ""))
            if st.session_state.get("wa_auto_note"):
                st.caption(st.session_state["wa_auto_note"])

    # Disclaimer bawah full-width + CTA kembali (navigasi mobile)
    st.markdown(
        '<div class="disclaimer-banner">⚠️ <div><b>Penting:</b> skor ini adalah keluaran skrining komputasional awal, '
        'bukan probabilitas klinis individual yang tervalidasi dan <b>BUKAN</b> diagnosis medis. '
        'Hasil harus ditafsirkan tenaga kesehatan.</div></div>',
        unsafe_allow_html=True)
    st.space("small")
    if st.button("⬅️ Kembali ke Input Data", type="primary", width="stretch", key="btn_kembali_page_bottom", wrap=True):
        st.session_state["screening_step"] = "input"
        st.session_state["screening_loading"] = False
        st.session_state.page = "input"
        st.rerun()


def render_hasil_prediksi(values: dict) -> None:
    """Wrapper kompatibilitas untuk render hasil prediksi."""
    render_output_page(values)


# ---------------------------------------------------------------------------
# Dashboard Riwayat Pasien (Data Riwayat Pemeriksaan)
# ---------------------------------------------------------------------------
def _kategori_risiko(risiko: float) -> tuple[str, str, str]:
    """Petakan skor model -> label skrining non-diagnostik dan kelas UI."""
    if risiko < (PREDICTION_THRESHOLD * 100.0):
        return "Skor skrining awal model: relatif rendah", "risk-rendah", "Terkirim"
    elif risiko <= 70:
        return "Skor skrining awal model: sedang", "risk-sedang", "Terkirim"
    return "Skor skrining awal model: relatif tinggi", "risk-tinggi", "Eskalasi"


def _buat_id_pemeriksaan(values: dict) -> str:
    """ID pemeriksaan ringkas dari usia + tekanan darah."""
    import hashlib
    import datetime
    seed = f"{values.get('age')}{values.get('trestbps')}{datetime.datetime.now().strftime('%H%M%S%f')}"
    suf = hashlib.md5(seed.encode()).hexdigest()[:4].upper()
    return f"JTG-{suf}"


def _current_owner_id() -> str | None:
    user = st.session_state.get("user") or {}
    user_id = str(user.get("id") or "").strip().lower()
    if user_id == "guest" or user_id.startswith("demo"):
        return None
    email = str(user.get("email") or "").strip().lower()
    return email or (user_id if user_id else None)


def _current_patient_wa() -> str:
    """Return the active patient's WhatsApp number in canonical ``628...`` form."""
    kontak = st.session_state.get("pasien_kontak") or {}
    nomor = str(kontak.get("no_wa") or "").strip()
    if not nomor:
        nomor = str((st.session_state.get("user") or {}).get("no_wa") or "").strip()
    if not nomor and db_store is not None:
        owner_id = _current_owner_id()
        if owner_id:
            try:
                riwayat = db_store.load_riwayat(owner_id, limit=1)
                nomor = str((riwayat[0] if riwayat else {}).get("no_wa") or "").strip()
            except Exception:
                nomor = ""
    if not nomor:
        return ""
    if whatsapp_notifier is None:
        return nomor
    try:
        return whatsapp_notifier.normalize_wa_number(nomor)
    except Exception:
        return nomor


def _catat_riwayat(values: dict) -> str:
    """Mencatat hasil prediksi ke riwayat (session state) sekaligus persisten ke SQLite."""
    import datetime
    if input_validation is None:
        st.error("Validasi input tidak tersedia; prediksi dibatalkan.")
        return ""
    errors = input_validation.validate_patient_data(values)
    if errors:
        st.error("Data pemeriksaan perlu diperbaiki sebelum prediksi:")
        for error in errors:
            st.write(f"- {error}")
        return ""
    try:
        probabilitas, label_positif = prediksi_model(values)
        risiko = probabilitas * 100.0
    except Exception as exc:
        st.error(f"Prediksi tidak dapat diproses: {exc}")
        return ""
    label, _css, status = _kategori_risiko(risiko)
    now = datetime.datetime.now()
    kontak = st.session_state.get("pasien_kontak", {})
    user = st.session_state.get("user", {})
    owner_id = _current_owner_id()
    rid = _buat_id_pemeriksaan(values)
    nama = (kontak.get("nama") or "").strip() or user.get("name", "Pasien")
    rek = {
        "id": rid,
        "nama": nama,
        "no_wa": kontak.get("no_wa", ""),
        "email": user.get("email", ""),
        "dt": now,
        "tanggal": now.strftime("%d %b %Y, %H:%M"),
        "usia": int(values.get("age", 0) or 0),
        "risiko": round(risiko, 1),
        "kategori": label,
        "status": status,
        "label_model": "positif" if label_positif else "negatif",
        "threshold_prediksi": PREDICTION_THRESHOLD,
        "model_version": MODEL_VERSION,
    }
    st.session_state.setdefault("riwayat", []).append(rek)
    st.session_state["riwayat_page"] = 0
    st.session_state["last_rid"] = rid
    if db_store and owner_id:
        saved = db_store.save_pemeriksaan({
            "id": rid,
            "user_id": owner_id,
            "nama": nama,
            "email": user.get("email", ""),
            "no_wa": kontak.get("no_wa", ""),
            "tanggal": now.isoformat(timespec="seconds"),
            "usia": rek["usia"],
            "jenis_kelamin": values.get("sex", ""),
            "risiko": rek["risiko"],
            "kategori": label,
            "status": status,
            "nilai_json": json.dumps({
                **values,
                "label_model": rek["label_model"],
                "threshold_prediksi": rek["threshold_prediksi"],
                "model_version": rek["model_version"],
            }, ensure_ascii=False, default=str),
            "rekomendasi": "",
            "whatsapp_status": "pending",
            "consent_at": now.isoformat(timespec="seconds"),
            "consent_version": "2026-11-08-v1",
            "wa_consent_at": (
                now.isoformat(timespec="seconds")
                if st.session_state.get("wa_delivery_consent") else None
            ),
        })
        if not saved:
            st.error("Riwayat gagal disimpan. Hasil tetap tersedia pada sesi ini.")
    elif not owner_id:
        st.info("Mode tamu/demo: hasil tidak disimpan ke riwayat bersama.")
    st.session_state["last_owner_id"] = owner_id
    return rid


def _seed_riwayat_demo() -> list[dict]:
    """Seed beberapa catatan contoh agar dashboard langsung bermakna visual."""
    import datetime
    base = datetime.datetime.now()
    demo = [
        ("JTG-4F2A", "Budi Santoso", 3, 62, 148, 12.0, "sent"),
        ("JTG-9C1B", "Siti Rahma", 6, 54, 130, 34.0, "failed"),
        ("JTG-7E30", "Ahmad Dahlan", 11, 71, 155, 52.0, "invalid"),
        ("JTG-2B8D", "Dewi Lestari", 19, 45, 118, 8.0, "skipped"),
        ("JTG-5A9F", "Joko Prasetyo", 26, 68, 160, 78.0, "sent"),
        ("JTG-1D6E", "Rina Wati", 33, 59, 142, 45.0, "pending"),
        ("JTG-8G2C", "Bambang Utomo", 40, 66, 150, 83.0, "sent"),
    ]
    out = []
    for rid, nama, d_off, usia, trestbps, risiko, wa_st in demo:
        dt = base - datetime.timedelta(days=d_off)
        label, _css, status = _kategori_risiko(risiko)
        out.append({
            "id": rid, "nama": nama, "dt": dt,
            "tanggal": dt.strftime("%d %b %Y, %H:%M"), "usia": usia,
            "risiko": risiko, "kategori": label, "status": status,
            "whatsapp_status": wa_st,
        })
    return out


# Petakan status WA baku (db_store.WA_STATUSES) ke ikon, label, dan kelas CSS
# badge di tabel riwayat — termasuk nilai 'invalid' dari validasi nomor baru.
_WA_STATUS_META = {
    "sent": ("✅", "Terkirim WA", "wa-sent"),
    "failed": ("❌", "Gagal Kirim", "wa-failed"),
    "invalid": ("🚫", "Nomor Invalid", "wa-invalid"),
    "skipped": ("⏭️", "Dilewati", "wa-skipped"),
    "pending": ("⏳", "Menunggu", "wa-pending"),
}


def _wa_status_meta(val: str) -> tuple[str, str, str]:
    st = db_store.normalize_wa_status(val) if db_store else (val or "pending")
    return _WA_STATUS_META.get(st, _WA_STATUS_META["pending"])


def _canonical_wa_status(val: str) -> str:
    """Normalize WA status without requiring a live database module."""
    if db_store:
        return db_store.normalize_wa_status(val)
    value = str(val or "pending").strip().lower()
    return value if value in _WA_STATUS_META else "pending"


def _history_score(record: dict) -> float:
    """Return a safe numeric score for legacy or partially malformed rows."""
    try:
        score = float(record.get("risiko", 0) or 0)
        return score if score == score else 0.0
    except (TypeError, ValueError):
        return 0.0


def _history_text(record: dict, key: str, default: str = "") -> str:
    value = record.get(key, default)
    return str(default if value is None else value)


def render_riwayat_dashboard() -> None:
    """Halaman Dashboard 'DATA RIWAYAT PEMERIKSAAN' dengan pencarian, filter,
    tabel responsif, badge risiko berwarna, chip status, dan paginasi."""
    riwayat = st.session_state.get("riwayat", [])

    # --- Header judul ---
    st.markdown(
        '<div class="riwayat-title">📁 DATA RIWAYAT PEMERIKSAAN</div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div class="riwayat-sub">Kelola, cari, dan pantau riwayat analisis risiko '
        'kardiovaskular Anda secara terpusat.</div>',
        unsafe_allow_html=True,
    )

    # --- Kartu statistik ringkas ---
    total = len(riwayat)
    eskalasi = sum(1 for r in riwayat if _history_text(r, "status") == "Eskalasi")
    rata_risiko = round(sum(_history_score(r) for r in riwayat) / total, 1) if total else 0.0
    stat_total, stat_eskalasi, stat_rata = st.columns(3, gap="small")
    with stat_total:
        st.metric("Total Pemeriksaan", total, border=True, height="stretch")
    with stat_eskalasi:
        st.metric("Perlu Eskalasi", eskalasi, border=True, height="stretch")
    with stat_rata:
        st.metric("Rata-rata Skor Skrining", f"{rata_risiko}/100", border=True, height="stretch")

    # --- Bar Pencarian (kiri) + Filter (kanan) ---
    col_cari, col_filter = st.columns([2.0, 1.15], gap="small")
    with col_cari:
        kata_kunci = st.text_input(
            "Cari Riwayat", placeholder="Masukkan ID atau Nama...",
            key="riwayat_search", label_visibility="collapsed",
        )
    with col_filter:
        urutan = st.selectbox(
            "Filter & Urutkan",
            ["Terbaru", "Terlama", "Skor Tertinggi", "Skor Terendah",
             "Status: Eskalasi", "Status: Terkirim", "Notifikasi WhatsApp"],
            key="riwayat_filter", label_visibility="collapsed",
        )

    # Reset pagination when the active query changes; otherwise a previous
    # page can point beyond the filtered result set and look like data loss.
    filter_signature = (kata_kunci.strip().lower(), urutan)
    if st.session_state.get("riwayat_filter_signature") != filter_signature:
        st.session_state["riwayat_filter_signature"] = filter_signature
        st.session_state["riwayat_page"] = 0

    # --- Terapkan pencarian + filter ---
    data = list(riwayat)
    if kata_kunci:
        k = kata_kunci.lower().strip()
        data = [r for r in data if k in _history_text(r, "id").lower()
                or k in _history_text(r, "nama").lower()]
    if urutan == "Terbaru":
        data.sort(key=lambda r: r.get("dt") or datetime.datetime.min, reverse=True)
    elif urutan == "Terlama":
        data.sort(key=lambda r: r.get("dt") or datetime.datetime.min)
    elif urutan == "Skor Tertinggi":
        data.sort(key=_history_score, reverse=True)
    elif urutan == "Skor Terendah":
        data.sort(key=_history_score)
    elif urutan == "Status: Eskalasi":
        data = [r for r in data if _history_text(r, "status") == "Eskalasi"]
        data.sort(key=lambda r: r.get("dt") or datetime.datetime.min, reverse=True)
    elif urutan == "Status: Terkirim":
        data = [r for r in data if _history_text(r, "status") == "Terkirim"]
        data.sort(key=lambda r: r.get("dt") or datetime.datetime.min, reverse=True)
    elif urutan == "Notifikasi WhatsApp":
        # Kumpulkan catatan bermasalah (failed/invalid/skipped/pending) —
        # termasuk nomor pasien baru yang gagal divalidasi ('invalid').
        data = [r for r in data if _canonical_wa_status(r.get("whatsapp_status")) != "sent"]
        data.sort(key=lambda r: r.get("dt") or datetime.datetime.min, reverse=True)

    # --- Paginasi ---
    per_page = 5
    total_halaman = max(1, (len(data) + per_page - 1) // per_page)
    st.session_state.setdefault("riwayat_page", 0)
    halaman = min(st.session_state["riwayat_page"], total_halaman - 1)
    st.session_state["riwayat_page"] = halaman
    mulai = halaman * per_page
    baris = data[mulai:mulai + per_page]

    # --- Render tabel (HTML kustom agar badge & chip penuh warna) ---
    if not baris:
        empty_message = (
            "Belum ada riwayat pemeriksaan. Jalankan skrining untuk menyimpan hasil pertama."
            if not riwayat
            else "Tidak ada riwayat yang cocok dengan pencarian/filter."
        )
        st.markdown(
            f'<div class="riwayat-table-wrap"><div class="riwayat-empty">'
            f'{html.escape(empty_message)}</div></div>',
            unsafe_allow_html=True,
        )
    else:
        rows_html = []
        for r in baris:
            score = _history_score(r)
            _lbl, css, _st = _kategori_risiko(score)
            status = _history_text(r, "status", "Terkirim")
            status_css = "status-eskalasi" if status == "Eskalasi" else "status-terkirim"
            status_ikon = "⚡" if r["status"] == "Eskalasi" else "✓"
            wa_ikon, wa_lbl, wa_css = _wa_status_meta(r.get("whatsapp_status", "pending"))
            rows_html.append(
                '<tr>'
                    f'<td><span class="riwayat-id">{html.escape(_history_text(r, "id"))}</span><br>'
                    f'<span class="riwayat-date">{html.escape(_history_text(r, "nama", "Pasien"))}</span></td>'
                    f'<td><span class="riwayat-date">{html.escape(_history_text(r, "tanggal"))}</span></td>'
                f'<td>{html.escape(_history_text(r, "usia", "-"))} thn</td>'
                    f'<td><span class="risk-badge {css}">{r["risiko"]:.0f}/100 · {html.escape(str(r["kategori"]))}</span></td>'
                    f'<td><span class="status-chip {status_css}">{status_ikon} {html.escape(str(r["status"]))}</span></td>'
                f'<td><span class="status-chip {wa_css}">{wa_ikon} {wa_lbl}</span></td>'
                '</tr>'
            )
        st.markdown(
            '<div class="riwayat-table-wrap"><table class="riwayat-table">'
            '<thead><tr>'
            '<th>ID Pasien</th><th>Tanggal Periksa</th><th>Usia</th>'
            '<th>Skor Skrining Awal Model</th><th>Status Rekomendasi</th><th>Notifikasi WA</th>'
            '</tr></thead><tbody>' + "".join(rows_html) + '</tbody></table></div>',
            unsafe_allow_html=True,
        )

    # --- Kontrol Paginasi ---
    if data:
        st.caption(f"Menampilkan {mulai + 1}–{mulai + len(baris)} dari {len(data)} catatan")
        if total_halaman > 1:
            with st.container(horizontal=True, horizontal_alignment="center", gap="small", vertical_alignment="center"):
                if st.button("‹ Prev", key="riwayat_prev", disabled=(halaman <= 0), width="content", wrap=True):
                    st.session_state["riwayat_page"] = max(0, halaman - 1)
                    st.rerun()
                st.markdown(
                    f'<div class="pagination-info">Halaman {halaman + 1} dari {total_halaman}</div>',
                    unsafe_allow_html=True,
                )
                if st.button("Next ›", key="riwayat_next", disabled=(halaman >= total_halaman - 1), width="content", wrap=True):
                    st.session_state["riwayat_page"] = min(total_halaman - 1, halaman + 1)
                    st.rerun()

    # --- Ekspor CSV (hasil filter aktif, termasuk status WA ternormalisasi) ---
    import csv, io
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(["id", "nama", "tanggal", "usia", "skor_skrining_model_0_100", "kategori_skrining",
                     "status", "whatsapp_status", "no_wa"])
    for r in data:
        writer.writerow([
            _history_text(r, "id"), _history_text(r, "nama", "Pasien"),
            _history_text(r, "tanggal"), _history_text(r, "usia", "-"),
            _history_score(r), _history_text(r, "kategori"),
            _history_text(r, "status", "Terkirim"),
            _canonical_wa_status(r.get("whatsapp_status")),
            r.get("no_wa", ""),
        ])
    st.download_button(
        "📥 Unduh Riwayat (CSV)", data=buf.getvalue().encode("utf-8-sig"),
        file_name="riwayat_pemeriksaan_jantung.csv",
        mime="text/csv", key="btn_riwayat_csv",
        width="stretch", wrap=True, disabled=not data,
    )


# ---------------------------------------------------------------------------
# Header Bar (Navbar Card: Logo + Title + Profil Akun Google di Pojok Kanan)
# ---------------------------------------------------------------------------
user_info = st.session_state.get("user")
if user_info:
    pic = user_info.get("picture", "")
    avatar_html = f'<img src="{html.escape(str(pic), quote=True)}" class="user-corner-avatar" alt="Avatar" />' if pic else '<div class="user-corner-avatar-placeholder">👨‍💼</div>'
    u_name = html.escape(str(user_info.get("name", "Pasien")), quote=True)
    u_email = html.escape(str(user_info.get("email", "")), quote=True)
    user_corner_html = (
        f'<div class="user-corner-box">'
        f'{avatar_html}'
        f'<div class="user-corner-info">'
        f'<div class="user-corner-name" title="{u_email}">{u_name}</div>'
        f'<div class="user-corner-status">🟢 {html.escape("Google SSO" if user_info.get("google_id") else "Akun lokal")}</div>'
        f'</div>'
        f'<a href="?logout=true" target="_self" class="user-corner-logout-btn" title="Keluar dari Akun">'
        f'<svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round">'
        f'<path d="M9 21H5a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2h4"></path>'
        f'<polyline points="16 17 21 12 16 7"></polyline>'
        f'<line x1="21" y1="12" x2="9" y2="12"></line>'
        f'</svg>'
        f'<span>Keluar</span>'
        f'</a>'
        f'</div>'
    )
else:
    login_url = generate_google_auth_url() if HAS_GOOGLE_AUTH else "#"
    login_url = html.escape(str(login_url), quote=True)
    user_corner_html = (
        f'<div class="user-corner-box">'
        f'<a href="{login_url}" target="_self" class="google-corner-login-btn">'
        f'<svg width="18" height="18" viewBox="0 0 48 48">'
        f'<path fill="#EA4335" d="M24 9.5c3.54 0 6.71 1.22 9.21 3.6l6.85-6.85C35.9 2.38 30.47 0 24 0 14.62 0 6.51 5.38 2.56 13.22l7.98 6.19C12.43 13.72 17.74 9.5 24 9.5z"/>'
        f'<path fill="#4285F4" d="M46.98 24.55c0-1.57-.15-3.09-.38-4.55H24v9.02h12.94c-.58 2.96-2.26 5.48-4.78 7.18l7.73 6c4.51-4.18 7.09-10.36 7.09-17.65z"/>'
        f'<path fill="#FBBC05" d="M10.53 28.59c-.48-1.45-.76-2.99-.76-4.59s.27-3.14.76-4.59l-7.98-6.19C.92 16.46 0 20.12 0 24c0 3.88.92 7.54 2.56 10.78l7.97-6.19z"/>'
        f'<path fill="#34A853" d="M24 48c6.48 0 11.93-2.13 15.89-5.81l-7.73-6c-2.15 1.45-4.92 2.3-8.16 2.3-6.26 0-11.57-4.22-13.47-9.91l-7.98 6.19C6.51 42.62 14.62 48 24 48z"/>'
        f'</svg>'
        f'<span>Masuk Google</span>'
        f'</a>'
        f'</div>'
    )

nav_icon_b64 = ""
fp_nav_ico = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets", "logo elrahma.jpg")
if os.path.exists(fp_nav_ico):
    with open(fp_nav_ico, "rb") as fh:
        nav_icon_b64 = base64.b64encode(fh.read()).decode("utf-8")

nav_logo_tag = f'<img src="data:image/jpeg;base64,{nav_icon_b64}" alt="Logo El Rahma" style="height:38px;width:auto;" />' if nav_icon_b64 else (
    '<svg width="40" height="40" viewBox="0 0 48 48" fill="none">'
    '<path d="M24 40C24 40 7 28 7 16C7 10.4772 11.4772 6 17 6C20.3197 6 23.2384 7.61695 24.8789 10.0913C26.5194 7.61695 29.4381 6 32.7578 6C38.2806 6 42.7578 10.4772 42.7578 16C42.7578 28 25.7578 40 25.7578 40L24 40Z" fill="#ef4444"/>'
    '<path d="M11 21H17L20 15L24 27L28 18L31 21H37" stroke="#ffffff" stroke-width="2.5" stroke-linecap="round"/>'
    '</svg>'
)

# Shell navigasi tunggal. Pada layar ponsel Streamlit mengubah sidebar ini
# menjadi panel hamburger bawaan, sehingga area formulir tetap lapang.
if "active_page" not in st.session_state:
    st.session_state.active_page = "Dashboard"

def set_page(page_name: str) -> None:
    st.session_state.active_page = page_name
    st.session_state.page = "input"
    st.session_state.screening_step = "input"

with st.sidebar:
    st.markdown(
        f'<div class="sidebar-brand">{nav_logo_tag}<div><strong>Pusat Pendidikan<br>El Rahma</strong>'
        '<span>Heart Health Center</span></div></div>',
        unsafe_allow_html=True,
    )
    st.markdown('<div class="sidebar-section">Menu utama</div>', unsafe_allow_html=True)
    st.button("Dashboard", icon=":material/dashboard:", key="side_dashboard", on_click=set_page, args=("Dashboard",), type="primary" if st.session_state.active_page == "Dashboard" else "secondary", width="stretch", wrap=True)
    st.button("Skrining Baru", icon=":material/favorite:", key="side_screening", on_click=set_page, args=("Skrining Baru",), type="primary" if st.session_state.active_page == "Skrining Baru" else "secondary", width="stretch", wrap=True)
    for _label, _icon, _key in [
        ("Upload Lab (AI)", ":material/upload_file:", "side_upload"),
        ("Riwayat Pasien", ":material/history:", "side_history"),
    ]:
        st.button(_label, icon=_icon, key=_key, on_click=set_page, args=(_label,), type="primary" if st.session_state.active_page == _label else "secondary", width="stretch", wrap=True)
    st.markdown('<div class="sidebar-bottom"></div>', unsafe_allow_html=True)
    sidebar_user = st.session_state.get("user", {})
    sidebar_picture = html.escape(str(sidebar_user.get("picture", "")), quote=True)
    sidebar_name = str(sidebar_user.get("name", "Pengguna"))
    sidebar_initials = "".join(part[0] for part in sidebar_name.split()[:2]).upper() or "U"
    sidebar_avatar = f'<img src="{sidebar_picture}" alt="Avatar" />' if sidebar_picture else f'<span class="sidebar-avatar-fallback">{html.escape(sidebar_initials)}</span>'
    sidebar_id = str(sidebar_user.get("id", "")).lower()
    sidebar_auth_label = "Google SSO" if sidebar_user.get("google_id") else "Akun lokal"
    st.markdown(
        f'<div class="sidebar-user"><div class="sidebar-user-row">{sidebar_avatar}<div class="sidebar-user-copy">'
        f'<strong>{html.escape(sidebar_name)}</strong>'
        f'<span class="sidebar-sso">● {html.escape(sidebar_auth_label)}</span></div></div></div>',
        unsafe_allow_html=True,
    )
    if st.button("Logout", icon=":material/logout:", key="side_logout", width="stretch", wrap=True):
        st.session_state["logged_in"] = False
        for _key in ("user", "auth_mode", "sidebar_page", "active_page", "page", "hasil_form"):
            st.session_state.pop(_key, None)
        st.query_params.clear()
        st.rerun()

bell_btn_html = (
    '<div style="width:38px;height:38px;border-radius:50%;background:#ffffff;border:1px solid #e2e8f0;'
    'display:flex;align-items:center;justify-content:center;box-shadow:0 1px 3px rgba(0,0,0,0.05);'
    'cursor:pointer;margin-right:10px;" title="Pemberitahuan Kesehatan">'
    '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="#334155" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
    '<path d="M18 8A6 6 0 0 0 6 8c0 7-3 9-3 9h18s-3-2-3-9"></path>'
    '<path d="M13.73 21a2 2 0 0 1-3.46 0"></path>'
    '</svg>'
    '</div>'
)

navbar_html = (
    f'<div class="navbar-box">'
    f'<div class="brand-group">'
    f'<div class="brand-icon">{nav_logo_tag}</div>'
    f'<div>'
    f'<div class="brand-title">Sistem Cerdas Deteksi Jantung</div>'
    f'<div class="brand-subtitle">Predictive AI × Generative AI 🩺</div>'
    f'</div>'
    f'</div>'
    f'<nav class="quick-links" aria-label="Navigasi cepat">'
    f'<a href="#beranda">Beranda</a>'
    f'<a href="#skrining">Skrining Mandiri</a>'
    f'<a href="#riwayat">Riwayat</a>'
    f'<a href="#kebijakan">Kebijakan</a>'
    f'</nav>'
    f'<div style="display:flex;align-items:center;">'
    f'{bell_btn_html}'
    f'{user_corner_html}'
    f'</div>'
    f'</div>'
)
# Top navbar intentionally removed; navigation lives in the sidebar.

if MODEL is None:
    st.error("Model `models/best_model.pkl` belum ditemukan. Jalankan dulu: `python scripts/train_model.py`")
    st.stop()

show_processing_consent = (
    st.session_state.get("page", "input") != "output"
    and st.session_state.get("screening_step", "input") != "result"
    and st.session_state.get("active_page", "Dashboard") in {"Dashboard", "Skrining Baru", "Upload Lab (AI)"}
)
if show_processing_consent:
    processing_consent = st.checkbox(
        "Saya memahami bahwa skor ini hanya skrining awal. Saya menyetujui data pemeriksaan "
        "disimpan untuk riwayat akun dan, jika memakai AI, data klinis/dokumen diproses "
        "oleh penyedia AI eksternal yang dikonfigurasi.",
        key="processing_consent",
        wrap=True,
    )
    st.caption(
        "Sebelum mengunggah dokumen, tutupi nama, NIK, alamat, nomor rekam medis, dan "
        "identitas lain yang tidak diperlukan. Persetujuan WhatsApp diminta terpisah."
    )
else:
    processing_consent = False

# Inisialisasi status halaman
if "page" not in st.session_state:
    st.session_state.page = "input"

# Inisialisasi nilai awal
if "hasil_form" not in st.session_state:
    st.session_state["hasil_form"] = dict(
        age=58, sex="Male", cp="asymptomatic", trestbps=130, chol=220,
        fbs=False, thalach=140, exang=False,
        restecg="lv hypertrophy", slope="downsloping", ca=0, thal="normal", oldpeak=0.50
    )

# Riwayat selalu dibatasi pada pemilik login; tamu/demo tidak membaca atau
# menulis riwayat persisten, dan catatan lama tanpa owner tidak ditampilkan.
_owner_id = _current_owner_id()
if st.session_state.get("riwayat_owner") != _owner_id:
    st.session_state["riwayat"] = (
        db_store.load_riwayat(_owner_id) if db_store and _owner_id else [])
    st.session_state["riwayat_owner"] = _owner_id
    st.session_state.pop("last_rid", None)
    st.session_state.pop("last_owner_id", None)
if "riwayat_page" not in st.session_state:
    st.session_state["riwayat_page"] = 0


def render_all_patients_dashboard() -> None:
    """Halaman Dashboard 'DAFTAR SEMUA PASIEN' - menampilkan semua data pemeriksaan
    dari semua user (untuk admin/tenaga kesehatan)."""
    
    # Load semua data pemeriksaan
    if not db_store:
        st.error("Database tidak tersedia.")
        return
    
    all_data = db_store.load_all_pemeriksaan(_current_owner_id(), limit=200)
    
    # Header
    st.markdown(
        '<div class="riwayat-title">👥 DAFTAR SEMUA PASIEN</div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div class="riwayat-sub">Pantau dan kelola semua data pemeriksaan pasien secara terpusat.</div>',
        unsafe_allow_html=True,
    )
    
    # Statistik ringkas
    total = len(all_data)
    risiko_tinggi = sum(1 for r in all_data if r["risiko"] >= 70)
    risiko_sedang = sum(1 for r in all_data if 40 <= r["risiko"] < 70)
    risiko_rendah = sum(1 for r in all_data if r["risiko"] < 40)
    
    stat_total, stat_tinggi, stat_sedang, stat_rendah = st.columns(4, gap="small")
    with stat_total:
        st.metric("Total Pasien", total, border=True, height="stretch")
    with stat_tinggi:
        st.metric("Risiko Tinggi", risiko_tinggi, border=True, height="stretch")
    with stat_sedang:
        st.metric("Risiko Sedang", risiko_sedang, border=True, height="stretch")
    with stat_rendah:
        st.metric("Risiko Rendah", risiko_rendah, border=True, height="stretch")

    # Filter dan Pencarian
    col_cari, col_filter = st.columns([2.0, 1.15], gap="small")
    with col_cari:
        kata_kunci = st.text_input(
            "Cari Pasien", placeholder="Masukkan ID, Nama, Email, atau No. WA...",
            key="all_patients_search", label_visibility="collapsed",
        )
    with col_filter:
        urutan = st.selectbox(
            "Filter & Urutkan",
            ["Terbaru", "Terlama", "Skor Tertinggi", "Skor Terendah",
             "Risiko Tinggi", "Risiko Sedang", "Risiko Rendah"],
            key="all_patients_filter", label_visibility="collapsed",
        )
    
    # Terapkan pencarian dan filter
    data = list(all_data)
    if kata_kunci:
        k = kata_kunci.lower().strip()
        data = [r for r in data if (
            k in r["id"].lower() or 
            k in r["nama"].lower() or 
            k in r["email"].lower() or 
            k in r["no_wa"]
        )]
    
    if urutan == "Terbaru":
        data.sort(key=lambda r: r["dt"], reverse=True)
    elif urutan == "Terlama":
        data.sort(key=lambda r: r["dt"])
    elif urutan == "Skor Tertinggi":
        data.sort(key=lambda r: r["risiko"], reverse=True)
    elif urutan == "Skor Terendah":
        data.sort(key=lambda r: r["risiko"])
    elif urutan == "Risiko Tinggi":
        data = [r for r in data if r["risiko"] >= 70]
        data.sort(key=lambda r: r["dt"], reverse=True)
    elif urutan == "Risiko Sedang":
        data = [r for r in data if 40 <= r["risiko"] < 70]
        data.sort(key=lambda r: r["dt"], reverse=True)
    elif urutan == "Risiko Rendah":
        data = [r for r in data if r["risiko"] < 40]
        data.sort(key=lambda r: r["dt"], reverse=True)
    
    # Paginasi
    per_page = 10
    total_halaman = max(1, (len(data) + per_page - 1) // per_page)
    st.session_state.setdefault("all_patients_page", 0)
    halaman = min(st.session_state["all_patients_page"], total_halaman - 1)
    st.session_state["all_patients_page"] = halaman
    mulai = halaman * per_page
    baris = data[mulai:mulai + per_page]
    
    # Tampilkan data
    if not baris:
        empty_message = (
            "Belum ada data pemeriksaan pasien."
            if not all_data
            else "Tidak ada data pasien yang cocok dengan pencarian/filter."
        )
        st.markdown(
            f'<div class="riwayat-table-wrap"><div class="riwayat-empty">'
            f'{html.escape(empty_message)}</div></div>',
            unsafe_allow_html=True,
        )
    else:
        # Buat tabel dengan pandas
        import pandas as pd
        
        table_data = []
        for r in baris:
            # Tentukan kategori risiko
            if r["risiko"] >= 70:
                kategori_badge = "🔴 Tinggi"
            elif r["risiko"] >= 40:
                kategori_badge = "🟡 Sedang"
            else:
                kategori_badge = "🟢 Rendah"
            
            table_data.append({
                "Tanggal": r["tanggal"],
                "Nama": r["nama"],
                "Usia": f"{r['usia']} th",
                "Gender": r["jenis_kelamin"][:1].upper() if r["jenis_kelamin"] else "-",
                "Skor": f"{r['risiko']:.1f}",
                "Risiko": kategori_badge,
                "No. WA": r["no_wa"] or "-",
                "Email": r["email"] or "-",
                "ID": r["id"][:8] + "...",
            })
        
        df = pd.DataFrame(table_data)
        st.dataframe(
            df,
            width="stretch",
            hide_index=True,
            height=min(len(baris) * 35 + 38, 400)
        )
    
    # Kontrol paginasi hanya muncul bila ada hasil.
    if data:
        st.caption(f"Menampilkan {mulai + 1}–{mulai + len(baris)} dari {len(data)} pasien")
        if total_halaman > 1:
            with st.container(horizontal=True, horizontal_alignment="center", gap="small", vertical_alignment="center"):
                if st.button("◀ Sebelumnya", disabled=halaman == 0, key="all_pat_prev", width="content", wrap=True):
                    st.session_state["all_patients_page"] = max(0, halaman - 1)
                    st.rerun()
                st.markdown(
                    f'<div class="pagination-info">Halaman {halaman + 1} dari {total_halaman}</div>',
                    unsafe_allow_html=True,
                )
                if st.button("Selanjutnya ▶", disabled=halaman >= total_halaman - 1, key="all_pat_next", width="content", wrap=True):
                    st.session_state["all_patients_page"] = min(total_halaman - 1, halaman + 1)
                    st.rerun()

    # Ekspor langsung tanpa tombol tambahan; cakupan tetap seluruh data pasien.
    if total > 0:
        import pandas as pd

        export_data = []
        for r in all_data:
            export_data.append({
                "Tanggal": r["tanggal"],
                "Nama": r["nama"],
                "Usia": r["usia"],
                "Jenis Kelamin": r["jenis_kelamin"],
                "Skor Risiko": r["risiko"],
                "Kategori": r["kategori"],
                "Status": r["status"],
                "No. WhatsApp": r["no_wa"],
                "Email": r["email"],
                "Rekomendasi": r["rekomendasi"],
                "ID": r["id"],
                "User ID": r["user_id"],
            })

        df_export = pd.DataFrame(export_data)
        csv = df_export.to_csv(index=False).encode('utf-8-sig')
        st.space("small")
        st.download_button(
            label="📥 Export Semua Data ke CSV",
            data=csv,
            file_name="daftar_pasien_semua.csv",
            mime="text/csv",
            key="all_patients_csv",
            width="stretch",
            wrap=True,
        )



def render_chatbot_whatsapp() -> None:
    """Show webhook health, usage guidance, and this patient's WhatsApp history."""
    st.markdown('<div class="riwayat-title">💬 Chatbot WhatsApp</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="riwayat-sub">Balas langsung pesan hasil skrining di WhatsApp Anda. '
        'Chatbot memakai riwayat skrining akun ini sebagai konteks edukasi.</div>',
        unsafe_allow_html=True,
    )

    health_url = os.getenv(
        "WA_WEBHOOK_HEALTH_URL", "http://localhost:8503/health"
    ).strip()
    webhook_ok = False
    health_detail = "Server webhook belum aktif atau tidak dapat dijangkau."
    try:
        import httpx

        response = httpx.get(health_url, timeout=2)
        payload = response.json() if response.status_code == 200 else {}
        webhook_ok = response.status_code == 200 and payload.get("status") == "ok"
        health_detail = (
            "Endpoint webhook merespons dengan baik."
            if webhook_ok else f"Endpoint webhook merespons HTTP {response.status_code}."
        )
    except Exception:
        pass

    status_grid = st.grid(2, min_column_width=280, gap="medium")
    with status_grid.cell():
        (st.success if webhook_ok else st.warning)(
            f"Webhook WhatsApp: {'Aktif' if webhook_ok else 'Mati'}")
        st.caption(health_detail)
    with status_grid.cell():
        st.info(
            "Cara membalas: lakukan skrining dan pastikan nomor WhatsApp benar. "
            "Balas pesan hasil skrining yang diterima di aplikasi WhatsApp; "
            "chatbot akan menjawab otomatis. Untuk gejala darurat, segera hubungi IGD."
        )

    if db_store is None:
        st.error("Penyimpanan chat belum tersedia.")
        return
    owner_id = _current_owner_id()
    if not owner_id:
        st.info("Masuk dengan akun pasien untuk melihat riwayat chat pribadi.")
        return
    patient_wa = _current_patient_wa()
    if not patient_wa:
        st.warning("Isi nomor WhatsApp Anda di Dashboard agar chat dapat ditautkan ke akun ini.")
        return

    if st.button("↻ Refresh Riwayat Chat", key="refresh_wa_chat", width="content"):
        st.rerun()

    logs = db_store.load_wa_chat_logs(owner_id, patient_wa, limit=100)
    st.subheader("Riwayat Percakapan Saya")
    st.caption(f"Nomor WhatsApp akun: {patient_wa}")
    if not logs:
        st.caption("Belum ada percakapan WhatsApp pada akun ini.")
        return

    for row in reversed(logs):
        inbound = row.get("direction") == "inbound"
        with st.chat_message("user" if inbound else "assistant"):
            st.caption(f"{row.get('created_at', '')} · {row.get('status', '')}")
            st.write(row.get("message", ""))
# Skrining memakai satu tahap aktif agar form dan hasil tidak pernah dirender bersamaan.
if "screening_step" not in st.session_state:
    st.session_state.screening_step = "result" if st.session_state.page == "output" else "input"
stage_container = st.empty()

# Routing Halaman: Jika pengguna di halaman hasil analisis AI
if st.session_state.page == "output" or st.session_state.screening_step == "result":
    with stage_container.container(key="output-layout"):
        render_output_page(st.session_state["hasil_form"])
else:
    # Routing halaman tunggal melalui sidebar.
    active_page = st.session_state.get("active_page", "Dashboard")
    if active_page == "Chatbot WhatsApp":
        active_page = "Dashboard"
        st.session_state.active_page = active_page

    # ============================ TAB 1: FORM ==================================
    if active_page in {"Dashboard", "Skrining Baru"}:
        dashboard_stage = stage_container.container(key="dashboard-layout")
        curr = st.session_state.get("hasil_form", {})
        idt = st.session_state.get("pasien_kontak", {})
        user_name_default = st.session_state.get("user", {}).get("name", "Tamu")
        p_nama_init = idt.get("nama") if idt.get("nama") else user_name_default
        p_wa_init = idt.get("no_wa", "")
        p_nama_html = html.escape(str(p_nama_init or "Tamu"), quote=True)
        p_wa_html = html.escape(str(p_wa_init or "08xxxxxxxxxx"), quote=True)

        # Header Judul Halaman Dashboard Kesehatan Pasien
        dashboard_stage.markdown(f"""
        <div style="margin: 4px 0 16px;">
          <h2 style="font-size: 1.85rem; font-weight: 800; color: #0c3150; margin: 0 0 4px; letter-spacing: -0.4px;">
            Dashboard Kesehatan Pasien
          </h2>
          <div style="font-size: 0.90rem; color: #475569; font-weight: 500;">
            Identitas &amp; Kontak Pasien: <strong style="color: #0c3150;">{p_nama_html}</strong> | <span>{p_wa_html}</span>
          </div>
        </div>
        """, unsafe_allow_html=True)

        # Layout Split: Formulir Data di Kiri & Statistik/Rekomendasi di Kanan
        col_main_form, col_side_stats = dashboard_stage.columns([1.62, 1.0], gap="medium")

        output_rendered = False
        with col_main_form:
            # Card 1: Identitas & Kontak Pasien
            with st.container(border=True):
                st.markdown('<div class="card-header" style="font-weight:700; color:#0c3150; font-size:1.02rem; margin-bottom:10px;">Identitas &amp; Kontak Pasien 👤</div>', unsafe_allow_html=True)
                identity_grid = st.grid(2, min_column_width=240, gap="medium")
                with identity_grid.cell():
                    p_nama = st.text_input("Nama Pasien", value=p_nama_init, placeholder="Tamu", key="patient_name")
                with identity_grid.cell():
                    p_wa = st.text_input("Nomor WhatsApp", value=p_wa_init, placeholder="08xxxxxxxxx atau +62xxxxxxxxx", help="Untuk menyimpan hasil & menerima rekomendasi via WhatsApp.", key="patient_whatsapp")

            st.session_state["pasien_kontak"] = {"nama": (p_nama or "").strip(), "no_wa": (p_wa or "").strip()}
            st.checkbox(
                "Saya setuju hasil skrining dikirim ke nomor WhatsApp ini.",
                key="wa_delivery_consent",
                wrap=True,
            )

            # Grid native menurunkan jumlah kolom saat lebar kartu tidak cukup.
            form_grid = st.grid(2, min_column_width=280, gap="medium")

            with form_grid.cell():
                with st.container(border=True):
                    st.markdown('<div class="card-header" style="font-weight:700; color:#0c3150; font-size:0.98rem;">🧑‍💼 Data Dasar, Lab &amp; Gejala 🩸</div>', unsafe_allow_html=True)

                    age_min, age_max = input_validation.FIELD_RANGES["age"]
                    age_default = min(max(float(curr.get("age", 58)), age_min), age_max)
                    age = st.number_input(
                        "Usia (tahun)", int(age_min), int(age_max), int(age_default), step=1,
                        key="patient_age")
                    sex_idx = 0 if curr.get("sex", "Male") == "Male" else 1
                    sex = st.radio(
                        "Jenis kelamin", ["Male", "Female"], index=sex_idx, horizontal=True,
                        format_func=lambda v: "👨 Pria" if v == "Male" else "👩 Wanita",
                        key="patient_sex")

                    bp_min, bp_max = input_validation.FIELD_RANGES["trestbps"]
                    bp_default = min(max(float(curr.get("trestbps", 130)), bp_min), bp_max)
                    trestbps = st.number_input(
                        "Tekanan darah istirahat (mmHg)", int(bp_min), int(bp_max), int(bp_default),
                        step=1, key="patient_trestbps")

                    chol_min, chol_max = input_validation.FIELD_RANGES["chol"]
                    chol_default = min(max(float(curr.get("chol", 220)), chol_min), chol_max)
                    chol = st.number_input(
                        "Kolesterol total (mg/dL)", int(chol_min), int(chol_max), int(chol_default),
                        step=1, key="patient_chol")

                    cp_opts = ["typical angina", "atypical angina", "non-anginal", "asymptomatic"]
                    curr_cp = str(curr.get("cp", "asymptomatic"))
                    cp_idx = cp_opts.index(curr_cp) if curr_cp in cp_opts else 3
                    cp = st.selectbox(
                        "Tipe nyeri dada",
                        cp_opts,
                        index=cp_idx,
                        format_func=lambda v: {
                            "typical angina": "Typical angina",
                            "atypical angina": "Atypical angina",
                            "non-anginal": "Non-anginal",
                            "asymptomatic": "Asimptomatik (Tanpa Nyeri)"
                        }[v],
                        key="patient_cp",
                    )

                    fbs = st.toggle(
                        "Gula darah puasa >120 mg/dL",
                        value=bool(curr.get("fbs", False)), key="patient_fbs", wrap=True)
                    exang = st.toggle(
                        "Nyeri saat olahraga",
                        value=bool(curr.get("exang", False)), key="exang_key", wrap=True)

            with form_grid.cell():
                with st.container(border=True):
                    st.markdown('<div class="card-header" style="font-weight:700; color:#0c3150; font-size:0.98rem;">🫀 Pemeriksaan Jantung &amp; EKG 🏥</div>', unsafe_allow_html=True)

                    hr_min, hr_max = input_validation.FIELD_RANGES["thalach"]
                    hr_default = min(max(float(curr.get("thalach", 140)), hr_min), hr_max)
                    thalach = st.number_input(
                        "Detak jantung maksimal (bpm)", int(hr_min), int(hr_max), int(hr_default),
                        step=1, key="patient_thalach")

                    ecg_opts = ["normal", "st-t abnormality", "lv hypertrophy"]
                    curr_ecg = str(curr.get("restecg", "lv hypertrophy"))
                    ecg_idx = ecg_opts.index(curr_ecg) if curr_ecg in ecg_opts else 2
                    restecg = st.selectbox(
                        "Hasil EKG istirahat", ecg_opts, index=ecg_idx, key="patient_restecg")

                    slope_opts = ["upsloping", "flat", "downsloping"]
                    curr_slope = str(curr.get("slope", "downsloping"))
                    slope_idx = slope_opts.index(curr_slope) if curr_slope in slope_opts else 2
                    slope = st.selectbox(
                        "Kemiringan segmen ST", slope_opts, index=slope_idx, key="patient_slope")

                    thal_opts = ["normal", "fixed defect", "reversable defect"]
                    curr_thal = str(curr.get("thal", "normal"))
                    thal_idx = thal_opts.index(curr_thal) if curr_thal in thal_opts else 0
                    thal = st.selectbox(
                        "Hasil thalassemia", thal_opts, index=thal_idx, key="patient_thal")

                    st_min, st_max = input_validation.FIELD_RANGES["oldpeak"]
                    st_default = min(max(float(curr.get("oldpeak", 0.50)), st_min), st_max)
                    oldpeak = st.number_input(
                        "Penurunan segmen ST", float(st_min), float(st_max), st_default,
                        0.01, format="%.2f", key="patient_oldpeak")

                    ca_opts = [0, 1, 2, 3]
                    curr_ca = int(curr.get("ca", 0))
                    ca_idx = ca_opts.index(curr_ca) if curr_ca in ca_opts else 0
                    ca = st.selectbox(
                        "Pembuluh darah tersumbat (0–3)", ca_opts, index=ca_idx, key="patient_ca")

            # Tombol Prediksi Risiko Utama (Dark Teal CTA)
            st.space("medium")
            submitted = st.button(
                "🧠 Proses Analisis & Prediksi Sekarang", type="primary",
                width="stretch", disabled=not processing_consent,
                key="predict_screening", wrap=True)
            if submitted:
                values = dict(
                    age=age, sex=sex, cp=cp, trestbps=trestbps, chol=chol,
                    fbs=fbs, thalach=thalach, exang=exang,
                    restecg=restecg, slope=slope, ca=ca, thal=thal, oldpeak=oldpeak
                )
                errors = input_validation.validate_patient_data(values)
                if errors:
                    st.error("Data pemeriksaan perlu diperbaiki sebelum prediksi:")
                    for error in errors:
                        st.write(f"- {error}")
                else:
                    stage_container.empty()
                    with stage_container.container(key="output-layout"):
                        with st.spinner("Menyiapkan analisis risiko pasien..."):
                            st.session_state["screening_loading"] = True
                            st.session_state["pasien_kontak"] = {
                                "nama": (p_nama or "").strip(), "no_wa": (p_wa or "").strip()}
                            st.session_state["hasil_form"] = values
                            record_id = _catat_riwayat(values)
                        if record_id:
                            st.session_state["prediction_result"] = values
                            st.session_state["screening_step"] = "result"
                            st.session_state["screening_loading"] = False
                            st.session_state.page = "output"
                            render_output_page(values)
                            output_rendered = True
                        else:
                            st.error("Hasil belum dapat ditampilkan. Silakan coba kembali dari menu Skrining Baru.")

        if not output_rendered:
            with col_side_stats:
                # Memuat aset gambar statistik 3D Jantung & grafik EKG ungu
                heart_3d_b64 = ""
                fp_h = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets", "heart_3d_statistic.png")
                if os.path.exists(fp_h):
                    with open(fp_h, "rb") as fh:
                        heart_3d_b64 = base64.b64encode(fh.read()).decode("utf-8")

                purple_wave_b64 = ""
                fp_w = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets", "purple_wave_graph.png")
                if os.path.exists(fp_w):
                    with open(fp_w, "rb") as fh:
                        purple_wave_b64 = base64.b64encode(fh.read()).decode("utf-8")

                # Metrik dan saran mengikuti nilai widget yang sedang terlihat.
                current_values = dict(
                    age=age, sex=sex, cp=cp, trestbps=trestbps, chol=chol,
                    fbs=fbs, thalach=thalach, exang=exang,
                    restecg=restecg, slope=slope, ca=ca, thal=thal, oldpeak=oldpeak,
                )
                cur_max_bpm = int(thalach)
                cur_avg_bpm = round(cur_max_bpm * 0.70)
                cur_min_bpm = round(cur_max_bpm * 0.35)

                # Kartu native agar padding, gambar, dan metrik mengikuti layout Streamlit.
                with st.container(border=True, key="heart-statistics"):
                    st.markdown('<div class="card-header">Statistik Detak Jantung</div>', unsafe_allow_html=True)
                    if heart_3d_b64:
                        with st.container(horizontal_alignment="center"):
                            st.image(io.BytesIO(base64.b64decode(heart_3d_b64)), width=230)
                    with st.container(horizontal=True, gap="small", vertical_alignment="center"):
                        st.metric("Rata-rata*", f"{cur_avg_bpm} BPM", border=True)
                        st.metric("Minimum*", f"{cur_min_bpm} BPM", border=True)
                        st.metric("Maksimal", f"{cur_max_bpm} BPM", border=True)
                    st.caption("*Perkiraan turunan dari detak maksimal, bukan hasil pengukuran sensor.")

                with st.container(border=True, key="pre-analysis-recommendations"):
                    st.markdown('<div class="card-header">Rekomendasi Awal Personal</div>', unsafe_allow_html=True)
                    st.info("Skor skrining awal belum dihitung. Lengkapi data pasien lalu jalankan analisis untuk melihat hasil personal.")
                    for saran in saran_kartu(current_values):
                        st.markdown(f"**{saran['judul']}**  \n{saran['teks']}")
                    if purple_wave_b64:
                        st.image(io.BytesIO(base64.b64decode(purple_wave_b64)), width="stretch")

    # ============================ TAB 2: DOKUMEN ===============================
    elif active_page == "Upload Lab (AI)":
        upload_stage = stage_container.container(key="upload-layout")
        with upload_stage.container(border=True):
            st.markdown('<div class="card-header">📸 Unggah Foto / Scan / PDF Hasil Lab</div>', unsafe_allow_html=True)
            st.markdown(
                "**Gemini Multimodal** membaca dokumen lab dan mengekstrak metrik kesehatan secara otomatis. "
                "Anda dapat memverifikasi nilai sebelum menekan tombol prediksi."
            )
            if not HAS_GENAI:
                st.info("Fitur ekstraksi otomatis memerlukan `GEMINI_API_KEY` di file `.env`. Gunakan tab **📋 Input Manual** untuk input langsung.")

            uploaded = st.file_uploader("Dokumen lab (JPG/PNG/PDF)", type=["jpg", "jpeg", "png", "pdf"])
            document_redacted = st.checkbox(
                "Saya sudah menutupi identitas pribadi yang tidak diperlukan pada dokumen.",
                key="document_redacted",
            )
            ekstrak_btn = st.button(
                "🔍 Ekstrak Data dengan Gemini", type="primary", width="stretch",
                disabled=(uploaded is None or not HAS_GENAI or not processing_consent
                          or not document_redacted))
            if ekstrak_btn and uploaded is not None:
                mime = "application/pdf" if uploaded.type == "application/pdf" else f"image/{uploaded.type.split('/')[-1]}"
                with st.spinner("Gemini sedang mengekstrak data dari dokumen lab..."):
                    extracted = gemini_ekstraksi_dokumen(uploaded.getvalue(), mime)
                    if extracted:
                        st.session_state["ekstrak"] = extracted

            extracted = st.session_state.get("ekstrak")

        if extracted:
            with upload_stage.container(border=True):
                st.markdown('<div class="card-header">✅ Hasil Ekstraksi Dokumen</div>', unsafe_allow_html=True)
                st.warning(
                    "Periksa dan koreksi setiap nilai. Semua fitur wajib tersedia; "
                    "nilai kosong tidak akan diisi otomatis dari formulir lain."
                )
                with st.form("form_review_ocr"):
                    review_df = pd.DataFrame([
                        {
                            "fitur": field,
                            "nilai": "" if extracted.get(field) is None
                            else str(extracted.get(field)),
                        }
                        for field in sorted(input_validation.REQUIRED_FIELDS)
                    ])
                    reviewed = st.data_editor(
                        review_df,
                        column_config={
                            "fitur": st.column_config.TextColumn(),
                            "nilai": st.column_config.TextColumn(
                                help="Periksa nilai terhadap dokumen asli."),
                        },
                        disabled=["fitur"],
                        hide_index=True,
                        num_rows="fixed",
                        width="stretch",
                    )
                    confirmed = st.checkbox(
                        "Saya telah meninjau dan mengonfirmasi seluruh nilai terhadap dokumen asli.",
                        key="ocr_values_confirmed",
                    )
                    review_submit = st.form_submit_button(
                        "🧠 Prediksi dari data yang dikonfirmasi",
                        type="primary",
                        disabled=not processing_consent,
                    )
                if review_submit:
                    reviewed_values = dict(zip(reviewed["fitur"], reviewed["nilai"]))
                    for field in ("fbs", "exang"):
                        value = str(reviewed_values.get(field, "")).strip().lower()
                        reviewed_values[field] = (
                            True if value in {"true", "1", "yes", "ya"}
                            else False if value in {"false", "0", "no", "tidak"}
                            else value
                        )
                    for field in ("age", "trestbps", "chol", "thalach", "oldpeak", "ca"):
                        value = str(reviewed_values.get(field, "")).strip()
                        if value:
                            try:
                                reviewed_values[field] = float(value)
                                if field in {"age", "ca"}:
                                    reviewed_values[field] = int(reviewed_values[field])
                            except ValueError:
                                pass
                        else:
                            reviewed_values[field] = None
                    errors = input_validation.validate_extracted_data(reviewed_values)
                    if not confirmed:
                        st.error("Konfirmasi pemeriksaan nilai wajib diberikan.")
                    elif errors:
                        st.error("Hasil ekstraksi perlu diperbaiki:")
                        for error in errors:
                            st.write(f"- {error}")
                    else:
                        stage_container.empty()
                        with stage_container.container(key="output-layout"):
                            with st.spinner("Menyiapkan analisis dari dokumen lab..."):
                                st.session_state["screening_loading"] = True
                                st.session_state["hasil_form"] = reviewed_values
                                record_id = _catat_riwayat(reviewed_values)
                            if record_id:
                                st.session_state["prediction_result"] = reviewed_values
                                st.session_state["screening_step"] = "result"
                                st.session_state["screening_loading"] = False
                                st.session_state.page = "output"
                                render_output_page(reviewed_values)
                            else:
                                st.error("Hasil belum dapat ditampilkan. Silakan coba kembali dari menu Upload Lab (AI).")

    # ============================ TAB 3: INFO MODEL ============================
    elif False:  # Halaman Model & EDA dihapus dari produk ML pengguna.
        with st.container(border=True):
            st.markdown('<div class="card-header">📊 Tentang Model AI & Evaluasi</div>', unsafe_allow_html=True)
            st.markdown(
                "Aplikasi ini menggabungkan **Predictive AI** (model Machine Learning scikit-learn / XGBoost) untuk menghitung skor skrining awal "
                "dan **Generative AI** (Google Gemini) untuk menghasilkan edukasi dan rekomendasi personal secara empatik."
            )

        st.subheader("Metrik Evaluasi Model (Hold-out Test 20%)")
        if METRICS:
            t = METRICS.get("test", {})
            cm = t.get("confusion_matrix", {})
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Recall (Sensitivitas) ⭐", f"{t.get('recall', 0):.3f}", help="Prioritas utama untuk menekan False Negative (kasus sakit lolos).")
            m2.metric("ROC-AUC", f"{t.get('roc_auc', 0):.3f}")
            m3.metric("Presisi", f"{t.get('precision', 0):.3f}")
            m4.metric("Akurasi", f"{t.get('accuracy', 0):.3f}")

            if cm:
                st.markdown("**Confusion Matrix:**")
                st.markdown(
                    f"| | Prediksi Sehat | Prediksi Sakit |\n|---|---|---|\n"
                    f"| **Aktual Sehat** | {cm.get('tn', 0)} | {cm.get('fp', 0)} |\n"
                    f"| **Aktual Sakit** | {cm.get('fn', 0)} ⚠️ | {cm.get('tp', 0)} |"
                )

        if IMPORTANCE:
            st.divider()
            st.subheader("Faktor Paling Berpengaruh terhadap Prediksi")
            imp = pd.Series(IMPORTANCE).sort_values(ascending=False)
            st.bar_chart(imp, horizontal=True)

    # ============================ TAB 4: RIWAYAT PASIEN =======================
    elif active_page == "Riwayat Pasien":
        with stage_container.container(key="history-layout"):
            render_riwayat_dashboard()

    else:
        with stage_container.container():
            st.info("Halaman belum tersedia.")

# ---------------------------------------------------------------------------
# Banner Peringatan Medis (Footer Disclaimer)
# ---------------------------------------------------------------------------
if not (st.session_state.get("page") == "output" or st.session_state.get("screening_step") == "result"):
    st.markdown(
        '<div class="disclaimer-banner">'
        '⚠️ <div><b>Alat deteksi dini & edukasi — BUKAN pengganti diagnosis dokter.</b> Mohon konsultasikan hasil ini dengan dokter Anda.</div>'
        '</div>',
        unsafe_allow_html=True,
    )

