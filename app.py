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

# Konfigurasi Google OAuth 2.0
GOOGLE_CLIENT_ID = os.getenv("GOOGLE_CLIENT_ID", "").strip()
GOOGLE_CLIENT_SECRET = os.getenv("GOOGLE_CLIENT_SECRET", "").strip()
REDIRECT_URI = os.getenv("REDIRECT_URI", "http://localhost:8501/").strip()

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
    initial_sidebar_state="auto",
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
[data-testid="stHeader"] {{background: transparent; height: 0; padding: 0;}}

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
.rekom-item, .hds-panel-card, .sch-card, .riwayat-stat-card {{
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

  /* Kartu Penjadwalan: hero menumpuk, kartu lebih lega */
  .sch-hero {{ flex-direction: column !important; align-items: flex-start !important; padding: 16px 16px !important; }}
  .sch-card {{ padding: 4px 14px 14px !important; }}

  /* Tabel riwayat: gulir sentuh yang mulus */
  .riwayat-table-wrap {{ -webkit-overflow-scrolling: touch !important; }}

  /* Container paling lega di tepi layar */
  .block-container {{ padding-left: 0.6rem !important; padding-right: 0.6rem !important; }}
}}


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
"""

st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

# ===========================================================================
# SIDEBAR NAVIGATION - Clean White Theme
# ===========================================================================

with st.sidebar:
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
            scope=["openid", "https://www.googleapis.com/auth/userinfo.email", "https://www.googleapis.com/auth/userinfo.profile"]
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
            
            # Ambil data profil dari standard Google userinfo endpoint
            async with httpx.AsyncClient() as client:
                res = await client.get(
                    "https://www.googleapis.com/oauth2/v2/userinfo",
                    headers={"Authorization": f"Bearer {access_token}"}
                )
                if res.status_code == 200:
                    return res.json()
                else:
                    st.error(f"Google Userinfo API Error ({res.status_code}): {res.text}")
                    return None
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
            st.session_state["user"] = {
                "id": user_profile.get("id", ""),
                "email": user_profile.get("email", ""),
                "name": user_profile.get("name", user_profile.get("email", "Pengguna")),
                "picture": user_profile.get("picture", ""),
            }
            st.query_params.clear()
            st.rerun()

# Cek Tautan Pemulihan Kata Sandi (?reset_token=...)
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
    login_url = generate_google_auth_url() if HAS_GOOGLE_AUTH else "#"

    # Helper untuk memuat aset base64
    def _get_asset_b64(fname):
        fp = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets", fname)
        if os.path.exists(fp):
            with open(fp, "rb") as fh:
                return base64.b64encode(fh.read()).decode("utf-8")
        return ""

    illus_b64 = _get_asset_b64("heart_ai_illustration.png")
    icon_b64 = _get_asset_b64("medical_heart_icon.png")

    # CSS Khusus Layar Login Modern Medis
    st.markdown("""
    <style>
    /* Latar Belakang Biru Lembut Bernuansa Medis Terpercaya */
    .stApp {
      background: linear-gradient(135deg, #e4f3fd 0%, #edf7ff 45%, #dff2fe 100%) !important;
      background-attachment: fixed !important;
    }
    [data-testid="stSidebar"] { display: none !important; }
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

    # Layout Split 2 Kolom (Kiri: Ilustrasi & Tipografi, Kanan: Formulir Kartu Putih)
    col_hero, col_spacer, col_card = st.columns([1.15, 0.08, 1.0])

    with col_hero:
        # Ilustrasi Vektor Jantung AI Modern
        if illus_b64:
            illus_markup = f'<img src="data:image/png;base64,{illus_b64}" alt="AI Heart Illustration" style="max-width:400px;width:100%;height:auto;border-radius:24px;filter:drop-shadow(0 12px 28px rgba(10,114,149,0.12));margin-bottom:18px;display:block;" />'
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
        # Header Logo Medis di Dalam Kartu
        if icon_b64:
            icon_markup = f'<img src="data:image/png;base64,{icon_b64}" alt="Heart AI Logo" style="height:36px;width:auto;" />'
        else:
            icon_markup = """
            <svg width="34" height="34" viewBox="0 0 24 24" fill="#0a7295">
              <path d="M12 21.35l-1.45-1.32C5.4 15.36 2 12.28 2 8.5 2 5.42 4.42 3 7.5 3c1.74 0 3.41.81 4.5 2.09C13.09 3.81 14.76 3 16.5 3 19.58 3 22 5.42 22 8.5c0 3.78-3.4 6.86-8.55 11.54L12 21.35z"/>
            </svg>
            """

        # Tampilan 1: Mode Masuk (Login)
        if st.session_state["auth_mode"] == "login":
            st.markdown(f"""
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
            """, unsafe_allow_html=True)

            with st.form("form_login_manual", clear_on_submit=False):
                login_email = st.text_input("Email atau Username", placeholder="[ Masukkan email Anda ]")
                login_pass = st.text_input("Kata Sandi", type="password", placeholder="••••••••••••")

                c_chk, c_fgt = st.columns([1.1, 1.0])
                with c_chk:
                    remember_me = st.checkbox("Ingat Saya", value=True)
                with c_fgt:
                    st.markdown("""
                    <div style="text-align:right; padding-top:6px;">
                      <a href="#bantuan-lupa-sandi" style="color:#0a7295; font-size:0.84rem; font-weight:600; text-decoration:none;">Lupa Kata Sandi?</a>
                    </div>
                    """, unsafe_allow_html=True)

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
                st.caption("ℹ️ Kredensial Google OAuth dapat diatur di `.env`.")

            # Footer: Belum punya akun? Daftar Sekarang
            c_f1, c_f2 = st.columns([1.1, 1.0])
            with c_f1:
                st.markdown("<p style='font-size:0.86rem; color:#64748b; margin-top:8px;'>Belum punya akun?</p>", unsafe_allow_html=True)
            with c_f2:
                if st.button("Daftar Sekarang", key="btn_to_register", width="stretch"):
                    st.session_state["auth_mode"] = "register"
                    st.rerun()

            # Akses Cepat Demo & Tamu untuk Evaluasi Cepat
            st.markdown("<div style='margin-top:12px;'></div>", unsafe_allow_html=True)
            c_d1, c_d2 = st.columns(2)
            with c_d1:
                if st.button("⚡ Pasien Demo", key="btn_quick_demo", width="stretch"):
                    st.session_state["user"] = {
                        "id": "demo-12345",
                        "email": "pasien.jantung@gmail.com",
                        "name": "Budi Santoso",
                        "picture": "https://api.dicebear.com/7.x/avataaars/svg?seed=Budi"
                    }
                    st.rerun()
            with c_d2:
                if st.button("👁️ Mode Tamu", key="btn_quick_guest", width="stretch"):
                    st.session_state["user"] = {
                        "id": "guest",
                        "email": "tamu@klinik.id",
                        "name": "Tamu",
                        "picture": ""
                    }
                    st.rerun()

        # Tampilan 2: Mode Pendaftaran (Register)
        elif st.session_state["auth_mode"] == "register":
            st.markdown(f"""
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
            """, unsafe_allow_html=True)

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
                                st.session_state["user"] = {
                                    "id": user_obj["id"],
                                    "email": user_obj["email"],
                                    "name": user_obj["name"],
                                    "picture": user_obj["picture"]
                                }
                                st.success(f"Akun berhasil dibuat! Selamat datang, {reg_name}!")
                                st.rerun()
                        else:
                            st.session_state["user"] = {
                                "id": f"reg-{abs(hash(reg_email)) % 100000}",
                                "email": reg_email.strip(),
                                "name": reg_name.strip(),
                                "picture": f"https://api.dicebear.com/7.x/avataaars/svg?seed={reg_name.strip()}"
                            }
                            st.success(f"Akun berhasil dibuat! Selamat datang, {reg_name}!")
                            st.rerun()

            c_b1, c_b2 = st.columns([1.1, 1.0])
            with c_b1:
                st.markdown("<p style='font-size:0.86rem; color:#64748b; margin-top:8px;'>Sudah punya akun?</p>", unsafe_allow_html=True)
            with c_b2:
                if st.button("Masuk Sekarang", key="btn_to_login_view", width="stretch"):
                    st.session_state["auth_mode"] = "login"
                    st.rerun()

        # Fitur Pemulihan Akun (Lupa Kata Sandi)
        st.markdown("<div id='bantuan-lupa-sandi'></div>", unsafe_allow_html=True)
        with st.expander("🔑 Lupa Kata Sandi? Pulihkan Akun", expanded=("last_reset_res" in st.session_state)):
            st.markdown("<small style='color: #64748b;'>Masukkan alamat email terdaftar untuk menerima tautan pemulihan kata sandi (aktif 30 menit).</small>", unsafe_allow_html=True)
            reset_email = st.text_input("Email Terdaftar", placeholder="nama@email.com", key="reset_email_input_modern")
            if st.button("Kirim Tautan Pemulihan", key="btn_send_reset_modern", width="stretch"):
                if reset_email.strip() and "@" in reset_email:
                    clean_reset_email = reset_email.strip().lower()
                    with st.spinner("Memproses pembuatan tautan pemulihan..."):
                        if auth_manager:
                            auth_manager.request_password_reset(clean_reset_email)
                            st.session_state["last_reset_res"] = True
                        else:
                            st.error("Modul autentikasi tidak tersedia.")
                else:
                    st.error("Harap masukkan format email yang valid.")

            if st.session_state.get("last_reset_res"):
                st.info(
                    "Jika alamat email tersebut terdaftar dan layanan email tersedia, "
                    "instruksi pemulihan akan dikirim. Periksa inbox atau spam, atau "
                    "coba lagi nanti. Demi keamanan, token pemulihan tidak ditampilkan."
                )
                if st.button("Tutup Notifikasi", key="btn_close_reset_mod", width="stretch"):
                    st.session_state.pop("last_reset_res", None)
                    st.rerun()

        # Kebijakan Privasi & Syarat Ketentuan Layanan
        with st.expander("📜 Kebijakan Privasi & Syarat Ketentuan Layanan"):
            st.markdown("""
            **Kebijakan Privasi Data Medis:**
            - Dengan persetujuan Anda, data pemeriksaan dapat disimpan di basis data lokal untuk riwayat akun.
            - Jika fitur AI digunakan, data klinis dan/atau dokumen yang Anda kirimkan diproses oleh penyedia AI eksternal (Gemini atau router yang dikonfigurasi). Jangan unggah dokumen yang belum Anda tinjau atau yang memuat identitas pribadi yang tidak diperlukan.
            - Hasil WhatsApp hanya dikirim jika Anda memberi persetujuan terpisah. Data layanan ini bukan rekam medis rumah sakit; penghapusan dan retensi perlu dikelola oleh operator sistem.
            
            **Syarat & Ketentuan Layanan:**
            - Aplikasi **Sistem Cerdas Deteksi Jantung** berfungsi sebagai instrumen skrining dini dan media edukasi kesehatan kardiovaskular.
            - Skor model dan saran AI **BUKAN diagnosis medis** dan tidak menggantikan konsultasi dengan tenaga medis profesional.
            """)

    st.stop()


# ---------------------------------------------------------------------------
# Loader artefak & Model
# ---------------------------------------------------------------------------
@st.cache_resource
def load_model():
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        "models", "best_model.pkl")
    if not os.path.exists(path):
        return None
    return joblib.load(path)


@st.cache_data
def load_meta():
    metrics, importance = {}, {}
    root = os.path.dirname(os.path.abspath(__file__))
    for relative, d in (("models/metrics.json", metrics),
                        ("models/feature_importance.json", importance)):
        path = os.path.join(root, relative)
        if os.path.exists(path):
            with open(path, encoding="utf-8") as fh:
                d.update(json.load(fh))
    return metrics, importance


@st.cache_data
def load_knowledge_base():
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        "knowledge_base.txt")
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            return f.read()
    return "Terapkan pola makan sehat, aktivitas fisik teratur, tidak merokok."


MODEL = load_model()
METRICS, IMPORTANCE = load_meta()
KB_TEXT = load_knowledge_base()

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
    if narasi and not ai_safety.is_safe_patient_text(narasi):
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

    if narasi:
        return narasi

    # Fallback: Gemini langsung (perilaku lama)
    if HAS_GENAI:
        try:
            model = genai.GenerativeModel(GEMINI_MODEL)
            text = model.generate_content(
                prompt, request_options={"timeout": 90}).text
            if ai_safety.is_safe_patient_text(text):
                return text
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
    errors = input_validation.validate_patient_data(values)
    if errors:
        raise ValueError("Data pemeriksaan tidak valid: " + "; ".join(errors))
    X = prepare_input(values)
    return float(MODEL.predict_proba(X)[0, 1])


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

    risk_color = colors.HexColor('#16a34a') if risiko <= 40 else (colors.HexColor('#f59e0b') if risiko <= 70 else colors.HexColor('#dc2626'))
    res_style = ParagraphStyle(
        'RiskRes',
        parent=styles['Heading2'],
        fontName='Helvetica-Bold',
        fontSize=14,
        textColor=risk_color,
        spaceAfter=4
    )
    story.append(Paragraph(f"Skor Skrining Awal Model: {risiko:.1f}/100 &mdash; {badge}", res_style))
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
    risiko = hitung_risiko(values) * 100.0
    if risiko <= 40:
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
        st.write("")
        if st.button("⬅️ Kembali ke Input", type="primary", key="btn_kembali_sidebar", width="stretch"):
            st.session_state.page = "input"
            st.rerun()

    # ---------- MAIN CONTENT AREA ----------
    with col_main:
        # TOP: Kartu Ringkasan Parameter Klinis
        st.markdown(f"""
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
        """, unsafe_allow_html=True)

        # BOTTOM: Split Layout (Risiko | Rekomendasi)
        col_pred, col_rekom = st.columns([1.0, 1.12], gap="medium")

        with col_pred:
            st.markdown(f"""
            <div class="hds-panel-card">
              <div class="hds-section-title">📈 Skor Skrining Awal Model
                <span class="hds-badge-soft">Predictive AI</span>
              </div>
              {render_ring_gauge_svg(risiko, cap, gs, ge)}
              <div class="hds-gauge-verdict">
                <div class="hds-gauge-badge" style="color:{warna};">{badge}</div>
                <div class="hds-gauge-pesan">{pesan}</div>
              </div>
              <div class="hds-vital-grid">
                <div class="hds-vital-card" style="border-top-color:{bp_color};"><div class="hds-vital-ico">🩺</div><div class="hds-vital-label">Tekanan Darah</div><div class="hds-vital-value">{bp_val} mmHg</div><div class="hds-vital-status" style="color:{bp_color};">{bp_status}</div></div>
                <div class="hds-vital-card" style="border-top-color:{chol_color};"><div class="hds-vital-ico">🧪</div><div class="hds-vital-label">Kolesterol</div><div class="hds-vital-value">{chol_val} mg/dL</div><div class="hds-vital-status" style="color:{chol_color};">{chol_status}</div></div>
                <div class="hds-vital-card" style="border-top-color:#0EA5E9;"><div class="hds-vital-ico">💓</div><div class="hds-vital-label">Detak Maksimal</div><div class="hds-vital-value">{u_thalach} bpm</div><div class="hds-vital-status" style="color:#0A7295;">Zona Latihan</div></div>
              </div>
            </div>
            """, unsafe_allow_html=True)

            # 3 Tombol aksi (Sesuaikan, Unduh JSON, Unduh PDF)
            st.write("")
            c_act1, c_act2, c_act3 = st.columns(3, gap="small")
            with c_act1:
                if st.button("🔄 Sesuaikan", width="stretch", type="secondary", key="btn_sesuaikan_gauge"):
                    st.session_state.page = "input"
                    st.rerun()
            with c_act2:
                st.download_button(
                    "📥 Unduh JSON",
                    data=json.dumps({"input_pasien": values, "skor_skrining_model_0_100": round(risiko, 1), "kategori_skrining": badge}, indent=2),
                    file_name=f"analisis_jantung_{u_age}thn.json",
                    mime="application/json",
                    width="stretch",
                    key="dl_json_gauge"
                )
            with c_act3:
                try:
                    user_name = st.session_state.get("user", {}).get("name", "Pasien")
                    pdf_bytes = generate_pdf_report(values, risiko, badge, pesan, user_name)
                    st.download_button(
                        "📄 Unduh PDF",
                        data=pdf_bytes,
                        file_name=f"laporan_medis_jantung_{u_age}thn.pdf",
                        mime="application/pdf",
                        width="stretch",
                        key="dl_pdf_gauge"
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

        with col_rekom:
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
                    if (HAS_GENAI or router_siap) and risiko > 40.0:
                        st.session_state["rekom_text"] = gemini_rekomendasi(values, risiko)
                    else:
                        st.session_state["rekom_text"] = rekomendasi_fallback(values, risiko)
                    st.session_state["rekom_key"] = kunci_hasil

            if "rekom_text" in st.session_state:
                st.markdown("---")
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
    st.write("")
    if st.button("⬅️ Kembali ke Input Data", type="primary", width="stretch", key="btn_kembali_page_bottom"):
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
    if risiko <= 40:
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


def _is_wa_admin() -> bool:
    email = str((st.session_state.get("user") or {}).get("email") or "").strip().lower()
    admins = {
        value.strip().lower()
        for value in os.getenv("WA_ADMIN_EMAILS", "").split(",")
        if value.strip()
    }
    return bool(email and email in admins)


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
        risiko = hitung_risiko(values) * 100.0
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
            "nilai_json": json.dumps(values, ensure_ascii=False, default=str),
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
    eskalasi = sum(1 for r in riwayat if r["status"] == "Eskalasi")
    rata_risiko = round(sum(r["risiko"] for r in riwayat) / total, 1) if total else 0.0
    s1, s2, s3 = st.columns(3, gap="small")
    with s1:
        st.markdown(
            f'<div class="riwayat-stat-card"><div class="riwayat-stat-num">{total}</div>'
            f'<div class="riwayat-stat-label">Total Pemeriksaan</div></div>',
            unsafe_allow_html=True,
        )
    with s2:
        st.markdown(
            f'<div class="riwayat-stat-card"><div class="riwayat-stat-num">{eskalasi}</div>'
            f'<div class="riwayat-stat-label">Perlu Eskalasi</div></div>',
            unsafe_allow_html=True,
        )
    with s3:
        st.markdown(
            f'<div class="riwayat-stat-card"><div class="riwayat-stat-num">{rata_risiko}/100</div>'
            f'<div class="riwayat-stat-label">Rata-rata Skor Skrining</div></div>',
            unsafe_allow_html=True,
        )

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

    # --- Terapkan pencarian + filter ---
    data = list(riwayat)
    if kata_kunci:
        k = kata_kunci.lower().strip()
        data = [r for r in data if k in r["id"].lower() or k in r["nama"].lower()]
    if urutan == "Terbaru":
        data.sort(key=lambda r: r["dt"], reverse=True)
    elif urutan == "Terlama":
        data.sort(key=lambda r: r["dt"])
    elif urutan == "Skor Tertinggi":
        data.sort(key=lambda r: r["risiko"], reverse=True)
    elif urutan == "Skor Terendah":
        data.sort(key=lambda r: r["risiko"])
    elif urutan == "Status: Eskalasi":
        data = [r for r in data if r["status"] == "Eskalasi"]
        data.sort(key=lambda r: r["dt"], reverse=True)
    elif urutan == "Status: Terkirim":
        data = [r for r in data if r["status"] == "Terkirim"]
        data.sort(key=lambda r: r["dt"], reverse=True)
    elif urutan == "Notifikasi WhatsApp":
        # Kumpulkan catatan bermasalah (failed/invalid/skipped/pending) —
        # termasuk nomor pasien baru yang gagal divalidasi ('invalid').
        data = [r for r in data if db_store.normalize_wa_status(r.get("whatsapp_status")) != "sent"]
        data.sort(key=lambda r: r["dt"], reverse=True)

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
        st.markdown(
            '<div class="riwayat-table-wrap"><div class="riwayat-empty">'
            '🔍 Tidak ada riwayat yang cocok dengan pencarian/filter.</div></div>',
            unsafe_allow_html=True,
        )
    else:
        rows_html = []
        for r in baris:
            _lbl, css, _st = _kategori_risiko(r["risiko"])
            status_css = "status-eskalasi" if r["status"] == "Eskalasi" else "status-terkirim"
            status_ikon = "⚡" if r["status"] == "Eskalasi" else "✓"
            wa_ikon, wa_lbl, wa_css = _wa_status_meta(r.get("whatsapp_status", "pending"))
            rows_html.append(
                '<tr>'
                    f'<td><span class="riwayat-id">{html.escape(str(r["id"]))}</span><br>'
                    f'<span class="riwayat-date">{html.escape(str(r["nama"]))}</span></td>'
                    f'<td><span class="riwayat-date">{html.escape(str(r["tanggal"]))}</span></td>'
                f'<td>{r["usia"]} thn</td>'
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
    st.markdown(
        f'<div class="pagination-bar"><span class="pagination-info">'
        f'Menampilkan {mulai + 1}–{mulai + len(baris)} dari {len(data)} catatan'
        f'</span></div>',
        unsafe_allow_html=True,
    )
    col_prev, col_info, col_next = st.columns([1, 1.6, 1], gap="small")
    with col_prev:
        if st.button("‹ Prev", key="riwayat_prev", disabled=(halaman <= 0), width="stretch"):
            st.session_state["riwayat_page"] = max(0, halaman - 1)
            st.rerun()
    with col_info:
        st.markdown(
            f'<div class="pagination-info" style="text-align:center; padding-top:10px;">'
            f'Halaman {halaman + 1} dari {total_halaman}</div>',
            unsafe_allow_html=True,
        )
    with col_next:
        if st.button("Next ›", key="riwayat_next", disabled=(halaman >= total_halaman - 1), width="stretch"):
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
            r["id"], r["nama"], r["tanggal"], r["usia"], r["risiko"], r["kategori"],
            r["status"],
            db_store.normalize_wa_status(r.get("whatsapp_status")) if db_store else r.get("whatsapp_status", "pending"),
            r.get("no_wa", ""),
        ])
    st.download_button(
        "📥 Unduh Riwayat (CSV)", data=buf.getvalue().encode("utf-8-sig"),
        file_name="riwayat_pemeriksaan_jantung.csv",
        mime="text/csv", key="btn_riwayat_csv",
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
        f'<div class="user-corner-status">🟢 Google SSO</div>'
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
fp_nav_ico = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets", "medical_heart_icon.png")
if os.path.exists(fp_nav_ico):
    with open(fp_nav_ico, "rb") as fh:
        nav_icon_b64 = base64.b64encode(fh.read()).decode("utf-8")

nav_logo_tag = f'<img src="data:image/png;base64,{nav_icon_b64}" alt="Logo" style="height:38px;width:auto;" />' if nav_icon_b64 else (
    '<svg width="40" height="40" viewBox="0 0 48 48" fill="none">'
    '<path d="M24 40C24 40 7 28 7 16C7 10.4772 11.4772 6 17 6C20.3197 6 23.2384 7.61695 24.8789 10.0913C26.5194 7.61695 29.4381 6 32.7578 6C38.2806 6 42.7578 10.4772 42.7578 16C42.7578 28 25.7578 40 25.7578 40L24 40Z" fill="#ef4444"/>'
    '<path d="M11 21H17L20 15L24 27L28 18L31 21H37" stroke="#ffffff" stroke-width="2.5" stroke-linecap="round"/>'
    '</svg>'
)

# Shell navigasi desktop. Pada layar ponsel Streamlit mengubah sidebar ini
# menjadi panel hamburger bawaan, sehingga area formulir tetap lapang.
with st.sidebar:
    st.markdown(
        f'<div class="sidebar-brand">{nav_logo_tag}<div><strong>Pusat Pendidikan<br>El Rahma</strong>'
        '<span>Heart Health Center</span></div></div>',
        unsafe_allow_html=True,
    )
    st.markdown('<div class="sidebar-section">Menu utama</div>', unsafe_allow_html=True)
    st.button("Dashboard", icon=":material/dashboard:", key="side_dashboard", width="stretch")
    if st.button("Skrining Baru", icon=":material/favorite:", key="side_screening", type="primary", width="stretch"):
        st.session_state.page = "input"
        st.rerun()
    st.button("Riwayat Medis", icon=":material/history:", key="side_history", width="stretch")
    st.button("Pesan", icon=":material/mail:", key="side_messages", width="stretch")
    st.button("Notifikasi", icon=":material/notifications:", key="side_notifications", width="stretch")
    st.markdown('<div class="sidebar-bottom"></div>', unsafe_allow_html=True)
    st.button("Settings", icon=":material/settings:", key="side_settings", width="stretch")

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
st.markdown(navbar_html, unsafe_allow_html=True)

if MODEL is None:
    st.error("Model `models/best_model.pkl` belum ditemukan. Jalankan dulu: `python scripts/train_model.py`")
    st.stop()

processing_consent = st.checkbox(
    "Saya memahami bahwa skor ini hanya skrining awal. Saya menyetujui data pemeriksaan "
    "disimpan untuk riwayat akun dan, jika memakai AI, data klinis/dokumen diproses "
    "oleh penyedia AI eksternal yang dikonfigurasi.",
    key="processing_consent",
)
st.caption(
    "Sebelum mengunggah dokumen, tutupi nama, NIK, alamat, nomor rekam medis, dan "
    "identitas lain yang tidak diperlukan. Persetujuan WhatsApp diminta terpisah."
)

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


def _sched_style() -> None:
    """Suntik CSS kartu Penjadwalan (dipakai mode standalone maupun terpadu)."""
    st.markdown("""
    <style>
    .sch-wrap > div { }
    .sch-hero {
      background: linear-gradient(135deg,#0A7295 0%,#0EA5E9 100%);
      color:#fff; border-radius:20px; padding:18px 22px; margin:6px 0 14px;
      box-shadow:0 10px 26px rgba(10,114,149,.22); display:flex;
      align-items:center; justify-content:space-between; flex-wrap:wrap; gap:12px;
    }
    .sch-hero h3 { margin:0; font-size:1.24rem; font-weight:800; letter-spacing:-.2px; }
    .sch-hero .sch-sub { opacity:.9; font-size:.82rem; margin-top:2px; }
    .sch-chip {
      background:rgba(255,255,255,.18); border:1px solid rgba(255,255,255,.35);
      border-radius:999px; padding:6px 14px; font-weight:700; font-size:.82rem;
      display:inline-flex; align-items:center; gap:7px;
    }
    .sch-dot { width:10px; height:10px; border-radius:50%; display:inline-block; }
    .sch-dot-on { background:#22c55e; box-shadow:0 0 0 4px rgba(34,197,94,.25); }
    .sch-dot-off { background:#f87171; box-shadow:0 0 0 4px rgba(248,113,113,.22); }
    .sch-card {
      background:#fff; border:1px solid #e6eef5; border-radius:20px;
      padding:6px 20px 16px; box-shadow:0 8px 22px rgba(15,42,74,.06);
    }
    .sch-card-title {
      font-size:1.02rem; font-weight:800; color:#0f172a; margin:14px 0 4px;
      display:flex; align-items:center; gap:9px;
    }
    .sch-hint { color:#64748b; font-size:.8rem; margin:0 0 10px; }
    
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


def _asisten_status_konfig(stt: dict) -> None:
    """Panel status & konfigurasi BERSAMA untuk modul Asisten + Penjadwalan."""
    _sched_style()
    bot_aktif = bool(stt.get("pengingat_thread")) and bool(stt["gateway"].get("configured"))
    antrean = int(stt.get("inbox_tertunda") or 0)
    dot = "sch-dot-on" if bot_aktif else "sch-dot-off"
    status_txt = "Aktif" if bot_aktif else "Tidak Aktif"
    st.markdown(
        f'<div class="sch-hero"><div><h3>\U0001F4AC Asisten WhatsApp & Pengingat AI</h3>'
        f'<div class="sch-sub">Webhook {"aktif" if stt["webhook_aktif"] else "mati"} '
        f'· scheduler {"berjalan" if stt["pengingat_thread"] else "mati"} '
        f'· rencana tersimpan {stt["rencana_aktif"]}</div></div>'
        f'<div style="display:flex;gap:10px;flex-wrap:wrap">'
        f'<span class="sch-chip"><span class="sch-dot {dot}"></span>Status Bot: {status_txt}</span>'
        f'<span class="sch-chip">Antrean Pesan: {antrean}</span></div></div>',
        unsafe_allow_html=True,
    )
    if not stt["gateway"]["configured"]:
        st.warning(
            "Gateway WhatsApp belum dikonfigurasi (WHATSAPP_PROVIDER/URL/KEY di `.env`). "
            "Jawaban AI tetap dapat diuji, tetapi tidak akan dikirim ke pasien.")
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Webhook", "Aktif" if stt["webhook_aktif"] else "Mati")
    k2.metric("Scheduler", "Aktif" if stt["pengingat_thread"] else "Mati",
              help=f"Siklus ke-{stt['pengingat_siklus']}, terakhir "
                   f"{stt['pengingat_terakhir'] or '-'}")
    k3.metric("Rencana tersimpan", stt["rencana_aktif"])
    k4.metric("Inbox belum dijawab", stt["inbox_tertunda"])
    for catatan in (stt["webhook_error"], stt["pengingat_error"]):
        if catatan:
            st.error(f"Galat latar belakang: {catatan}")
    if stt["webhook_url"]:
        st.code(stt["webhook_url"] + "?token=<WA_WEBHOOK_TOKEN>", language="text")
        st.caption(
            "Daftarkan URL ini pada dashboard Fonnte (Webhook Reply Message). Penerima "
            "berjalan di mesin lokal, jadi expose lewat tunnel (ngrok/cloudflared) "
            "agar Fonnte dapat menjangkaunya.")
    elif not stt["webhook_token_diisi"]:
        st.info("Balasan otomatis dari WhatsApp belum aktif: isi `WA_WEBHOOK_ENABLED=true` "
                "dan `WA_WEBHOOK_TOKEN` di `.env`, lalu jalankan ulang aplikasi.")


def _panel_uji(stt: dict, no_wa_login: str) -> None:
    """Kartu uji pesan simulasi (dipanggil saat Penjadwalan tampil standalone)."""
    st.markdown('<div class="sch-card"><div class="sch-card-title">'
                '\U0001F9EA Uji Pesan (Simulasi)</div>'
                '<div class="sch-hint">Kirim pesan contoh untuk melihat '
                'jawaban asisten AI. Centang kirim hanya bila gateway aktif.</div>',
                unsafe_allow_html=True)
    uji_no = st.text_input("Nomor", value=no_wa_login or "081234567890",
                           key="sched_uji_no")
    uji_pesan = st.text_area(
        "Pesan", value="tolong atur jadwal olahraga saya",
        key="sched_uji_pesan", height=90)
    kirim_gw = st.checkbox("Kirim balasan lewat gateway",
                           value=bool(stt["gateway"].get("configured")),
                           key="sched_uji_gw")
    if st.button("\U0001F4E4 Kirim Pesan Uji", width="stretch",
                 key="sched_uji_kirim"):
        if not uji_pesan.strip():
            st.warning("Tulis pesan terlebih dahulu.")
        else:
            prof = db_store.profil_pasien_wa(uji_no.strip()) or {}
            with st.spinner("Model AI memproses..."):
                res = whatsapp_notifier.proses_balasan(
                    uji_no.strip(), uji_pesan.strip(),
                    nama=prof.get("nama", ""), kirim=kirim_gw)
            st.session_state["sched_uji_hasil"] = res
    res = st.session_state.get("sched_uji_hasil")
    if res:
        st.caption(f"Niat: **{res.get('intent')}**"
                   + (" · rencana tersimpan" if res.get("rencana_baru") else ""))
        st.write(res.get("balasan", ""))
        if res.get("info"):
            st.caption(("Terkirim — " if res.get("dikirim") else "Tidak dikirim — ")
                       + str(res["info"]))
    st.markdown("</div>", unsafe_allow_html=True)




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
    
    s1, s2, s3, s4 = st.columns(4, gap="small")
    with s1:
        st.markdown(
            f'<div class="riwayat-stat-card"><div class="riwayat-stat-num">{total}</div>'
            f'<div class="riwayat-stat-label">Total Pasien</div></div>',
            unsafe_allow_html=True,
        )
    with s2:
        st.markdown(
            f'<div class="riwayat-stat-card" style="background: linear-gradient(135deg, #dc2626 0%, #f87171 100%);">'
            f'<div class="riwayat-stat-num" style="color: white;">{risiko_tinggi}</div>'
            f'<div class="riwayat-stat-label" style="color: rgba(255,255,255,0.9);">Risiko Tinggi</div></div>',
            unsafe_allow_html=True,
        )
    with s3:
        st.markdown(
            f'<div class="riwayat-stat-card" style="background: linear-gradient(135deg, #f59e0b 0%, #fbbf24 100%);">'
            f'<div class="riwayat-stat-num" style="color: white;">{risiko_sedang}</div>'
            f'<div class="riwayat-stat-label" style="color: rgba(255,255,255,0.9);">Risiko Sedang</div></div>',
            unsafe_allow_html=True,
        )
    with s4:
        st.markdown(
            f'<div class="riwayat-stat-card" style="background: linear-gradient(135deg, #10b981 0%, #34d399 100%);">'
            f'<div class="riwayat-stat-num" style="color: white;">{risiko_rendah}</div>'
            f'<div class="riwayat-stat-label" style="color: rgba(255,255,255,0.9);">Risiko Rendah</div></div>',
            unsafe_allow_html=True,
        )
    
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
        st.markdown(
            '<div class="riwayat-table-wrap"><div class="riwayat-empty">'
            '🔍 Tidak ada data pasien yang cocok dengan pencarian/filter.</div></div>',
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
                badge_color = "#dc2626"
            elif r["risiko"] >= 40:
                kategori_badge = "🟡 Sedang"
                badge_color = "#f59e0b"
            else:
                kategori_badge = "🟢 Rendah"
                badge_color = "#10b981"
            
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
    
    # Kontrol paginasi
    if total_halaman > 1:
        col_prev, col_info, col_next = st.columns([1, 2, 1])
        with col_prev:
            if st.button("◀ Sebelumnya", disabled=halaman == 0, key="all_pat_prev"):
                st.session_state["all_patients_page"] = max(0, halaman - 1)
                st.rerun()
        with col_info:
            st.markdown(
                f'<div style="text-align:center;padding-top:6px;font-size:0.9rem;color:#64748b;">'
                f'Halaman {halaman + 1} dari {total_halaman}</div>',
                unsafe_allow_html=True,
            )
        with col_next:
            if st.button("Selanjutnya ▶", disabled=halaman >= total_halaman - 1, key="all_pat_next"):
                st.session_state["all_patients_page"] = min(total_halaman - 1, halaman + 1)
                st.rerun()
    
    # Export ke CSV (opsional)
    if total > 0:
        st.markdown("---")
        if st.button("📥 Export Data ke CSV"):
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
            
            st.download_button(
                label="Download CSV",
                data=csv,
                file_name="daftar_pasien_semua.csv",
                mime="text/csv",
            )



def render_penjadwalan(embed: bool = False) -> None:
    """Halaman 'Penjadwalan Pola Hidup': pengaturan jadwal pengingat per hari +
    jam, rencana AI, dan uji pesan. embed=True -> tanpa judul/hero/uji sendiri
    (status & konfigurasi dirender terpusat oleh modul terpadu)."""
    _sched_style()
    if not embed:
        st.markdown(
            '<div class="riwayat-title">\U0001F5D3️ Penjadwalan Pola Hidup</div>',
            unsafe_allow_html=True)
        st.markdown(
            '<div class="riwayat-sub">atur pengingat harian, hari aktif, dan rencana '
            'pola hidup sehat personal untuk tiap pasien.</div>',
            unsafe_allow_html=True)

    if whatsapp_notifier is None or db_store is None:
        st.info("Modul notifikasi WhatsApp atau basis data riwayat tidak tersedia.")
        return

    try:
        stt = whatsapp_notifier.status_asisten()
    except Exception as err:  # noqa: BLE001
        st.error(f"Gagal membaca status asisten: {err}")
        return

    if not embed:
        _asisten_status_konfig(stt)

    HARI_LABEL = ["Senin", "Selasa", "Rabu", "Kamis", "Jumat", "Sabtu", "Minggu"]

    def _jam_ke_12(jam24: str) -> tuple[str, str, str]:
        try:
            h, m = (int(x) for x in jam24.split(":"))
        except Exception:  # noqa: BLE001
            h, m = 7, 0
        si = "PM" if h >= 12 else "AM"
        h12 = h % 12 or 12
        return f"{h12:02d}", f"{m:02d}", si

    # --- Kumpulkan pasien: tersimpan di DB + (opsi) pasien login saat ini ---
    daftar = db_store.daftar_pola_hidup(aktif_only=False)
    peta: dict[str, dict] = {}
    for r in daftar:
        nama = r.get("nama") or "Pasien"
        peta[f"{nama} · {r['no_wa']}"] = r
    kontak = st.session_state.get("pasien_kontak", {})
    user = st.session_state.get("user", {}) or {}
    no_wa_login = (kontak.get("no_wa") or "").strip()
    if no_wa_login and not any(no_wa_login in k for k in peta):
        nama_login = kontak.get("nama") or user.get("name") or "Pasien"
        peta[f"{nama_login} · {no_wa_login} (pasien aktif)"] = {
            "no_wa": whatsapp_notifier.normalize_number(no_wa_login),
            "nama": nama_login, "rencana": "", "permintaan": "",
            "jam_pengingat": "07:00", "hari": "0,1,2,3,4,5,6", "aktif": 0,
        }
    if not peta:
        st.info(
            "Belum ada pasien untuk dijadwalkan. Jalankan prediksi atau isi "
            "nomor WhatsApp pasien pada tab Input Manual terlebih dahulu.")
        return

    opsi = list(peta.keys())
    default_idx = next((i for i, k in enumerate(opsi) if "pasien aktif" in k), 0)

    if embed:
        col_a = st.container()
        col_b = None
    else:
        col_a, col_b = st.columns([1.35, 1.0], gap="medium")

    with col_a:
        st.markdown('<div class="sch-card"><div class="sch-card-title">'
                    '\U0001F5D3️ Pengaturan Jadwal Pengingat Pasien</div>'
                    '<div class="sch-hint">Pilih pasien, tentukan hari & jam '
                    'pengingat, lalu simpan.</div>', unsafe_allow_html=True)
        pilih = st.selectbox("Pilih Pasien", opsi, index=default_idx, key="sched_pasien")
        rek = peta[pilih]
        no_wa = rek["no_wa"]
        nama = rek.get("nama") or ""

        set_hari = db_store.parse_hari(rek.get("hari"))
        hari_default = [HARI_LABEL[i] for i in sorted(set_hari)]
        hb, hm, hs = _jam_ke_12(rek.get("jam_pengingat") or "07:00")

        hari_pilih = st.multiselect(
            "Hari Pengingat Aktif", HARI_LABEL, default=hari_default,
            key=f"sched_hari_{no_wa}",
            help="Hari saat pengingat otomatis dikirim (0=Senin..6=Minggu).")

        jc, mc, sc = st.columns(3, gap="small")
        with jc:
            jam_12 = st.selectbox("Jam", [f"{i:02d}" for i in range(1, 13)],
                                  index=int(hb) - 1, key=f"sched_jam_{no_wa}")
        with mc:
            menit = st.selectbox("Menit", ["00", "15", "30", "45"],
                                 index=["00", "15", "30", "45"].index(hm) if hm in ("00", "15", "30", "45") else 0,
                                 key=f"sched_menit_{no_wa}")
        with sc:
            siang = st.selectbox("AM/PM", ["AM", "PM"], index=0 if hs == "AM" else 1,
                                 key=f"sched_amPM_{no_wa}")
        h24 = (int(jam_12) % 12) + (12 if siang == "PM" else 0)
        jam_24 = f"{h24:02d}:{menit}"
        st.caption(f'Jam pengingat tersimpan dalam 24 jam: **{jam_24}**')

        permintaan = st.text_input(
            "Permintaan / fokus rencana (opsional)",
            value=rek.get("permintaan") or "",
            placeholder="mis. turunkan kolesterol & jalan pagi", key=f"sched_req_{no_wa}")

        st.markdown('<div class="sch-card-title">\U0001F4DD Rencana Pola Hidup '
                    '(Otomatis dari AI)</div>', unsafe_allow_html=True)
        kolom_rencana = st.text_area(
            "Isi rencana (bisa diedit manual atau dibangkitkan AI)",
            value=rek.get("rencana") or "",
            height=210, key=f"sched_rencana_{no_wa}",
            label_visibility="collapsed")

        gc1, gc2 = st.columns([1, 1.4], gap="small")
        with gc1:
            if st.button("✨ Bangkitkan dengan AI", width="stretch",
                         key=f"sched_ai_{no_wa}"):
                profil = db_store.profil_pasien_wa(no_wa) or {}
                with st.spinner("Model AI menyusun rencana pola hidup..."):
                    teks = ""
                    if ai_router is not None:
                        try:
                            teks = ai_router.rencana_pola_hidup(
                                permintaan or "atur jadwal pola hidup sehat",
                                profil, nama)
                        except Exception as err:  # noqa: BLE001
                            st.warning(f"AI gagal: {err}")
                    if teks:
                        st.session_state[f"sched_rencana_{no_wa}"] = teks
                        st.rerun()
                    else:
                        st.info("Tidak ada keluaran AI; isi rencana secara manual.")
        with gc2:
            if st.button("\U0001F4BE Simpan & Aktifkan Jadwal", type="primary",
                         width="stretch", key=f"sched_save_{no_wa}"):
                if not kolom_rencana.strip():
                    st.warning("Isi atau bangkitkan rencana terlebih dahulu.")
                elif not hari_pilih:
                    st.warning("Pilih minimal satu hari pengingat.")
                else:
                    idx = [HARI_LABEL.index(h) for h in hari_pilih]
                    ok = db_store.simpan_pola_hidup(
                        no_wa, nama, kolom_rencana.strip(), permintaan.strip(),
                        jam_24, ",".join(str(i) for i in idx))
                    if ok:
                        st.success(f"Jadwal aktif: {', '.join(hari_pilih)} pukul {jam_24} "
                                   f"untuk {nama or no_wa}.")
                    else:
                        st.error("Gagal menyimpan jadwal.")
        st.markdown("</div>", unsafe_allow_html=True)

    if col_b is not None:
        with col_b:
            _panel_uji(stt, no_wa_login)


def render_asisten_whatsapp(embed: bool = False) -> None:
    """Tab/panel Asisten WhatsApp: uji chat dua arah, kelola rencana, dan inbox.
    embed=True -> status & konfigurasi dirender terpusat oleh modul terpadu."""
    if not embed:
        st.markdown(
            '<div class="card-header-plain">💬 Asisten WhatsApp Pasien (AI Dua Arah)</div>',
            unsafe_allow_html=True)
        st.caption(
            "Model utama 9Router menjawab chat pasien secara empatik, menyusun rencana "
            "pola hidup berdasar riwayat di database, dan mengirim pengingat harian "
            "yang isinya berganti tiap hari.")
        st.caption(
            "Di WhatsApp, pasien dapat membalas 'ubah jadwal jam 08:30', "
            "'hentikan pengingat', atau 'aktifkan pengingat' untuk mengelola jadwalnya.")

    if whatsapp_notifier is None or db_store is None:
        st.info("Modul notifikasi WhatsApp atau basis data riwayat tidak tersedia.")
        return

    try:
        stt = whatsapp_notifier.status_asisten()
    except Exception as err:
        st.error(f"Gagal membaca status asisten: {err}")
        return

    if not embed:
        _asisten_status_konfig(stt)

    kiri, kanan = st.columns(2, gap="medium")

    with kiri:
        with st.container(border=True):
            st.markdown("**Uji chat dua arah (simulasi pesan pasien)**")
            with st.form("form_uji_wa_chat", clear_on_submit=False):
                uji_no = st.text_input("Nomor WhatsApp pengirim",
                                       placeholder="contoh: 081234567890")
                uji_pesan = st.text_area(
                    "Isi pesan pasien",
                    placeholder="mis. tolong atur jadwal olahraga dan menu makan saya")
                uji_kirim = st.checkbox("Kirim balasan lewat gateway",
                                        value=bool(stt["gateway"]["configured"]))
                btn_uji = st.form_submit_button("🤖 Jawab dengan AI", type="primary",
                                                width="stretch",
                                                disabled=not st.session_state.get(
                                                    "processing_consent", False))
            if btn_uji:
                if not uji_pesan.strip():
                    st.warning("Tulis dulu pesan pasien untuk dijawab.")
                else:
                    profil_uji = db_store.profil_pasien_wa(uji_no.strip()) or {}
                    with st.spinner("Model AI menyusun jawaban..."):
                        st.session_state["uji_wa_hasil"] = whatsapp_notifier.proses_balasan(
                            uji_no.strip(), uji_pesan.strip(),
                            nama=profil_uji.get("nama", ""), kirim=uji_kirim)
            uji = st.session_state.get("uji_wa_hasil")
            if uji:
                st.caption(f"Niat terdeteksi: **{uji['intent']}**"
                           + (" · rencana pola hidup tersimpan" if uji.get("rencana_baru") else ""))
                st.write(uji["balasan"])
                if uji.get("info"):
                    st.caption(("Terkirim — " if uji.get("dikirim") else "Tidak dikirim — ")
                               + str(uji["info"]))

    with kanan:
        with st.container(border=True):
            st.markdown("**Rencana pola hidup & pengingat harian**")
            daftar = db_store.daftar_pola_hidup(aktif_only=False)
            if not daftar:
                st.info("Belum ada rencana tersimpan. Uji formulir di kiri dengan "
                        "permintaan seperti 'atur jadwal olahraga saya'.")
            else:
                peta = {f"{(r['nama'] or 'Pasien')} · {r['no_wa']}": r for r in daftar}
                pilih = st.selectbox("Pasien", list(peta.keys()))
                aktif = peta[pilih]
                st.caption(f"Jam pengingat {aktif['jam_pengingat']} · "
                           f"status {'aktif' if aktif['aktif'] else 'nonaktif'} · "
                           f"diperbarui {aktif['diperbarui']}")
                st.text_area("Isi rencana", value=aktif["rencana"], height=190,
                             disabled=True, key=f"renc_{aktif['no_wa']}")
                b1, b2, b3 = st.columns(3)
                with b1:
                    if st.button("📣 Kirim sekarang", width="stretch"):
                        with st.spinner("Menyusun dan mengirim pengingat..."):
                            terk = whatsapp_notifier.kirim_pengingat_harian(
                                paksakan=True, target_no_wa=aktif["no_wa"])
                        if not terk:
                            st.warning("Gateway belum siap atau nomor tidak cocok.")
                        for t in terk:
                            (st.success if t["sukses"] else st.error)(
                                f"{t['nama'] or t['no_wa']}: {t['info']}")
                with b2:
                    label_ubah = "⏸️ Nonaktifkan" if aktif["aktif"] else "▶️ Aktifkan"
                    if st.button(label_ubah, width="stretch"):
                        db_store.set_pola_hidup_aktif(aktif["no_wa"], not aktif["aktif"])
                        st.rerun()
                with b3:
                    jam_baru = st.text_input("Jam pengingat", value=aktif["jam_pengingat"],
                                            help="Format HH:MM (24 jam)")
                    if st.button("💾 Simpan jam", width="stretch"):
                        bagian = jam_baru.strip().split(":")
                        cukup = (len(bagian) == 2 and all(x.isdigit() for x in bagian)
                                 and 0 <= int(bagian[0]) <= 23 and 0 <= int(bagian[1]) <= 59)
                        if not cukup:
                            st.error("Format jam tidak valid, gunakan HH:MM.")
                        else:
                            db_store.simpan_pola_hidup(
                                aktif["no_wa"], aktif["nama"], aktif["rencana"],
                                aktif["permintaan"], jam_baru.strip(),
                                aktif.get("hari"))
                            st.success(f"Pengingat harian disimpan pada jam {jam_baru.strip()}.")

    with st.expander("📥 Kotak masuk WhatsApp (pesan masuk & balasan AI)"):
        baris = db_store.ambil_wa_inbox(limit=50)
        if not baris:
            st.caption("Belum ada pesan masuk.")
        else:
            st.dataframe(pd.DataFrame([{
                "Waktu": b["masuk_pada"],
                "Dari": b["nama"] or b["pengirim"],
                "Pesan": b["pesan"],
                "Balasan AI": (b["balasan"] or "")[:180],
                "Status": "dijawab" if b["diproses"] else "menunggu",
            } for b in baris]), width="stretch", hide_index=True)


def render_asisten_terpadu() -> None:
    """Modul TERPADU: menyatukan Asisten WhatsApp & Penjadwalan Pola Hidup dalam
    satu antarmuka dengan status & konfigurasi bersama, plus navigasi tab inner
    untuk Penjadwalan/Pengingat dan Asisten Chat/Inbox tanpa kehilangan kemampuan."""
    st.markdown(
        '<div class="riwayat-title">\U0001F4AC Asisten WhatsApp &amp; Penjadwalan '
        'Pola Hidup</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="riwayat-sub">kelola pengingat kesehatan AI, jadwal pola hidup '
        'pasien, dan notifikasi WhatsApp dari satu tempat yang terpusat.</div>',
        unsafe_allow_html=True)

    if whatsapp_notifier is None or db_store is None:
        st.info("Modul notifikasi WhatsApp atau basis data riwayat tidak tersedia.")
        return
    if not _is_wa_admin():
        st.info(
            "Panel pengelolaan WhatsApp dan inbox pasien hanya tersedia untuk "
            "operator yang tercantum pada konfigurasi WA_ADMIN_EMAILS."
        )
        return

    try:
        stt = whatsapp_notifier.status_asisten()
    except Exception as err:  # noqa: BLE001
        st.error(f"Gagal membaca status asisten: {err}")
        return

    # --- Status & konfigurasi BERSAMA (satu panel untuk asisten + scheduler) ---
    _asisten_status_konfig(stt)

    st.write("")
    t_jadwal, t_asisten = st.tabs(
        ["\U0001F5D3️ Penjadwalan & Pengingat", "\U0001F4AC Asisten Chat & Inbox"])
    with t_jadwal:
        render_penjadwalan(embed=True)
    with t_asisten:
        render_asisten_whatsapp(embed=True)


# Routing Halaman: Jika pengguna di halaman hasil analisis AI
if st.session_state.page == "output":
    render_output_page(st.session_state["hasil_form"])
else:
    # Halaman Input Data Pasien (100% fokus pengisian parameter klinis)
    tab_form, tab_doc, tab_model, tab_riwayat, tab_asisten = st.tabs(
        ["📋 Input Manual", "🖼️ Upload Lab (AI)", "📊 Model & EDA", "📁 Riwayat Pasien",
         "💬 Asisten & Penjadwalan"]
    )

    # ============================ TAB 1: FORM ==================================
    with tab_form:
        curr = st.session_state.get("hasil_form", {})
        idt = st.session_state.get("pasien_kontak", {})
        user_name_default = st.session_state.get("user", {}).get("name", "Tamu")
        p_nama_init = idt.get("nama") if idt.get("nama") else user_name_default
        p_wa_init = idt.get("no_wa", "")
        p_nama_html = html.escape(str(p_nama_init or "Tamu"), quote=True)
        p_wa_html = html.escape(str(p_wa_init or "08xxxxxxxxxx"), quote=True)

        # Header Judul Halaman Dashboard Kesehatan Pasien
        st.markdown(f"""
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
        col_main_form, col_side_stats = st.columns([1.62, 1.0], gap="medium")

        with col_main_form:
            # Card 1: Identitas & Kontak Pasien
            with st.container(border=True):
                st.markdown('<div class="card-header" style="font-weight:700; color:#0c3150; font-size:1.02rem; margin-bottom:10px;">Identitas &amp; Kontak Pasien 👤</div>', unsafe_allow_html=True)
                c_nm, c_wa = st.columns([1.3, 1.3], gap="medium")
                with c_nm:
                    p_nama = st.text_input("Nama Pasien", value=p_nama_init, placeholder="Tamu")
                with c_wa:
                    p_wa = st.text_input("Nomor WhatsApp", value=p_wa_init, placeholder="08xxxxxxxxx atau +62xxxxxxxxx", help="Untuk menyimpan hasil & menerima rekomendasi via WhatsApp.")

            st.session_state["pasien_kontak"] = {"nama": (p_nama or "").strip(), "no_wa": (p_wa or "").strip()}
            st.checkbox(
                "Saya setuju hasil skrining dikirim ke nomor WhatsApp ini.",
                key="wa_delivery_consent",
            )

            # Sub-Grid: 2 Kolom Parameter Klinis
            sub1, sub2 = st.columns([1.0, 1.1], gap="medium")

            with sub1:
                with st.container(border=True):
                    st.markdown('<div class="card-header" style="font-weight:700; color:#0c3150; font-size:0.98rem;">🧑‍💼 Data Dasar, Lab &amp; Gejala 🩸</div>', unsafe_allow_html=True)

                    c_u, c_jk = st.columns([0.8, 1.4], gap="small")
                    with c_u:
                        age = st.number_input("Usia", 20, 95, int(curr.get("age", 58)), step=1)
                    with c_jk:
                        sex_idx = 0 if curr.get("sex", "Male") == "Male" else 1
                        sex = st.radio("Jenis Kelamin", ["Male", "Female"], index=sex_idx, horizontal=True,
                                       format_func=lambda v: "👨 Pria" if v == "Male" else "👩 Wanita")

                    st.markdown('<div class="field-label-top">Tekanan Darah Istirahat</div>', unsafe_allow_html=True)
                    c_tb1, c_tb2 = st.columns([3.0, 1.2], gap="small")
                    with c_tb1:
                        trestbps = st.number_input("trestbps", 70, 240, int(curr.get("trestbps", 130)), step=1, label_visibility="collapsed")
                    with c_tb2:
                        st.markdown('<div class="unit-badge">mmHg</div>', unsafe_allow_html=True)

                    st.markdown('<div class="field-label-top">Kolesterol Total</div>', unsafe_allow_html=True)
                    c_ch1, c_ch2 = st.columns([3.0, 1.2], gap="small")
                    with c_ch1:
                        chol = st.number_input("chol", 80, 650, int(curr.get("chol", 220)), step=1, label_visibility="collapsed")
                    with c_ch2:
                        st.markdown('<div class="unit-badge">mg/dL</div>', unsafe_allow_html=True)

                    st.markdown('<div class="field-label-top">Tipe Nyeri Dada</div>', unsafe_allow_html=True)
                    cp_opts = ["typical angina", "atypical angina", "non-anginal", "asymptomatic"]
                    curr_cp = str(curr.get("cp", "asymptomatic"))
                    cp_idx = cp_opts.index(curr_cp) if curr_cp in cp_opts else 3
                    cp = st.selectbox(
                        "cp",
                        cp_opts,
                        index=cp_idx,
                        format_func=lambda v: {
                            "typical angina": "Typical angina",
                            "atypical angina": "Atypical angina",
                            "non-anginal": "Non-anginal",
                            "asymptomatic": "Asimptomatik (Tanpa Nyeri)"
                        }[v],
                        label_visibility="collapsed"
                    )

                    c_fbs, c_exang = st.columns(2, gap="small")
                    with c_fbs:
                        st.markdown('<div class="field-label-top">Gula Darah &gt; 120</div>', unsafe_allow_html=True)
                        fbs = st.toggle("fbs", value=bool(curr.get("fbs", False)), label_visibility="collapsed")
                    with c_exang:
                        st.markdown('<div class="field-label-top">Nyeri Saat Olahraga</div>', unsafe_allow_html=True)
                        curr_exang = bool(curr.get("exang", False))
                        exang = st.toggle("exang", value=curr_exang, key="exang_key", label_visibility="collapsed")

            with sub2:
                with st.container(border=True):
                    st.markdown('<div class="card-header" style="font-weight:700; color:#0c3150; font-size:0.98rem;">🫀 Pemeriksaan Jantung &amp; EKG 🏥</div>', unsafe_allow_html=True)

                    r1, r2 = st.columns([1.1, 1.25], gap="small")
                    with r1:
                        st.markdown('<div class="row-label">Detak jantung maksimal</div>', unsafe_allow_html=True)
                    with r2:
                        ci, cu = st.columns([2.0, 1.0], gap="small")
                        thalach = ci.number_input("thalach", 50, 230, int(curr.get("thalach", 140)), step=1, label_visibility="collapsed")
                        cu.markdown('<div class="unit-badge">bpm</div>', unsafe_allow_html=True)

                    r1, r2 = st.columns([1.1, 1.25], gap="small")
                    with r1:
                        st.markdown('<div class="row-label">Hasil EKG istirahat</div>', unsafe_allow_html=True)
                    with r2:
                        ecg_opts = ["normal", "st-t abnormality", "lv hypertrophy"]
                        curr_ecg = str(curr.get("restecg", "lv hypertrophy"))
                        ecg_idx = ecg_opts.index(curr_ecg) if curr_ecg in ecg_opts else 2
                        restecg = st.selectbox("restecg", ecg_opts, index=ecg_idx, label_visibility="collapsed")

                    r1, r2 = st.columns([1.1, 1.25], gap="small")
                    with r1:
                        st.markdown('<div class="row-label">Kemiringan segmen ST</div>', unsafe_allow_html=True)
                    with r2:
                        slope_opts = ["upsloping", "flat", "downsloping"]
                        curr_slope = str(curr.get("slope", "downsloping"))
                        slope_idx = slope_opts.index(curr_slope) if curr_slope in slope_opts else 2
                        slope = st.selectbox("slope", slope_opts, index=slope_idx, label_visibility="collapsed")

                    r1, r2 = st.columns([1.1, 1.25], gap="small")
                    with r1:
                        st.markdown('<div class="row-label">Hasil thalassemia</div>', unsafe_allow_html=True)
                    with r2:
                        thal_opts = ["normal", "fixed defect", "reversable defect"]
                        curr_thal = str(curr.get("thal", "normal"))
                        thal_idx = thal_opts.index(curr_thal) if curr_thal in thal_opts else 0
                        thal = st.selectbox("thal", thal_opts, index=thal_idx, label_visibility="collapsed")

                    r1, r2 = st.columns([1.1, 1.25], gap="small")
                    with r1:
                        st.markdown('<div class="row-label">Penurunan segmen ST</div>', unsafe_allow_html=True)
                    with r2:
                        oldpeak = st.number_input("oldpeak", -3.0, 7.0, float(curr.get("oldpeak", 0.50)), 0.01, format="%.2f",
                                                  label_visibility="collapsed")

                    r1, r2 = st.columns([1.1, 1.25], gap="small")
                    with r1:
                        st.markdown('<div class="row-label">Pembuluh darah tersumbat</div>', unsafe_allow_html=True)
                    with r2:
                        ca_opts = [0, 1, 2, 3]
                        curr_ca = int(curr.get("ca", 0))
                        ca_idx = ca_opts.index(curr_ca) if curr_ca in ca_opts else 0
                        ca = st.selectbox("ca", ca_opts, index=ca_idx, label_visibility="collapsed")

            # Tombol Prediksi Risiko Utama (Dark Teal CTA)
            st.markdown("<div style='margin-top: 14px;'></div>", unsafe_allow_html=True)
            submitted = st.button(
                "🧠 Proses Analisis & Prediksi Sekarang", type="primary",
                width="stretch", disabled=not processing_consent)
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
                    st.session_state["pasien_kontak"] = {
                        "nama": (p_nama or "").strip(), "no_wa": (p_wa or "").strip()}
                    st.session_state["hasil_form"] = values
                    if _catat_riwayat(values):
                        st.session_state.page = "output"
                        st.rerun()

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

            # Kalkulasi metrik detak jantung dinamis
            cur_max_bpm = int(thalach) if "thalach" in locals() else 118
            cur_avg_bpm = round(cur_max_bpm * 0.70)
            cur_min_bpm = round(cur_max_bpm * 0.35)

            heart_img_tag = f'<img src="data:image/png;base64,{heart_3d_b64}" alt="3D Heart EKG" style="max-width:230px;width:100%;height:auto;display:block;margin:0 auto 10px;" />' if heart_3d_b64 else '🫀'
            wave_img_tag = f'<img src="data:image/png;base64,{purple_wave_b64}" alt="EKG Pulse Wave" style="width:100%;height:auto;display:block;margin-top:12px;border-radius:10px;" />' if purple_wave_b64 else ''

            # Kartu 1: Your Heart Statistic & AI Recommendation
            st.markdown(f"""
            <div style="background:#ffffff; border-radius:24px; padding:22px 20px 18px; border:1px solid rgba(226,232,240,0.85); box-shadow:0 10px 30px -10px rgba(12,49,80,0.08); margin-bottom:16px;">
              <div style="font-size:1.02rem; font-weight:800; color:#0c3150; margin-bottom:12px; text-align:left;">
                Your Heart Statistic &amp; AI Recommendation
              </div>
              <div style="text-align:center;">
                {heart_img_tag}
              </div>
              <div style="display:flex; justify-content:space-around; align-items:center; margin-top:8px; padding-top:10px; border-top:1px solid #f1f5f9;">
                <div style="text-align:center;">
                  <div style="font-size:0.75rem; color:#475569; font-weight:600;"><span style="color:#2563eb;">●</span> Average</div>
                  <div style="font-size:1.15rem; font-weight:800; color:#0c3150;">{cur_avg_bpm} <span style="font-size:0.72rem; font-weight:600; color:#64748b;">BPM</span></div>
                </div>
                <div style="text-align:center;">
                  <div style="font-size:0.75rem; color:#475569; font-weight:600;"><span style="color:#9333ea;">●</span> Minimum</div>
                  <div style="font-size:1.15rem; font-weight:800; color:#0c3150;">{cur_min_bpm} <span style="font-size:0.72rem; font-weight:600; color:#64748b;">BPM</span></div>
                </div>
                <div style="text-align:center;">
                  <div style="font-size:0.75rem; color:#475569; font-weight:600;"><span style="color:#0284c7;">●</span> Maximum</div>
                  <div style="font-size:1.15rem; font-weight:800; color:#0c3150;">{cur_max_bpm} <span style="font-size:0.72rem; font-weight:600; color:#64748b;">BPM</span></div>
                </div>
              </div>
            </div>
            """, unsafe_allow_html=True)

            # Kartu 2: Rekomendasi Personal (Generative AI)
            st.markdown(f"""
            <div style="background:#ffffff; border-radius:24px; padding:20px 20px 16px; border:1px solid rgba(226,232,240,0.85); box-shadow:0 10px 30px -10px rgba(12,49,80,0.08);">
              <div style="font-size:1.0rem; font-weight:800; color:#0c3150; margin-bottom:10px;">
                Rekomendasi Personal (Generative AI)
              </div>
              <div style="margin-bottom:10px;">
                <span style="background:#fef3c7; color:#b45309; border:1px solid #fde68a; border-radius:20px; padding:3px 12px; font-size:0.78rem; font-weight:700;">
                  Tingkat Risiko: 41% (Tren Sedang)
                </span>
              </div>
              <ul style="font-size:0.83rem; color:#334155; line-height:1.55; margin:0 0 10px; padding-left:18px;">
                <li>Kurangi asupan kolesterol dan lemak jenuh</li>
                <li>Jaga aktivitas fisik intensitas sedang 30 menit sehari</li>
                <li>Lakukan pemantauan EKG berkala</li>
              </ul>
              {wave_img_tag}
            </div>
            """, unsafe_allow_html=True)

    # ============================ TAB 2: DOKUMEN ===============================
    with tab_doc:
        with st.container(border=True):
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
            with st.container(border=True):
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
                        st.session_state["hasil_form"] = reviewed_values
                        if _catat_riwayat(reviewed_values):
                            st.session_state.page = "output"
                            st.rerun()

    # ============================ TAB 3: INFO MODEL ============================
    with tab_model:
        with st.container(border=True):
            st.markdown('<div class="card-header">📊 Tentang Model AI & Evaluasi</div>', unsafe_allow_html=True)
            st.markdown(
                "Aplikasi ini menggabungkan **Predictive AI** (model Machine Learning scikit-learn / XGBoost) untuk estimasi probabilitas risiko "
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
    with tab_riwayat:
        sub_tab1, sub_tab2 = st.tabs(["📂 Riwayat Saya", "👥 Daftar Semua Pasien"])
        
        with sub_tab1:
            render_riwayat_dashboard()
        
        with sub_tab2:
            render_all_patients_dashboard()

    # ============ TAB 5: ASISTEN WHATSAPP & PENJADWALAN (TERPADU) =============
    with tab_asisten:
        render_asisten_terpadu()

# ---------------------------------------------------------------------------
# Banner Peringatan Medis (Footer Disclaimer)
# ---------------------------------------------------------------------------
st.markdown(
    '<div class="disclaimer-banner">'
    '⚠️ <div><b>Alat deteksi dini & edukasi — BUKAN pengganti diagnosis dokter.</b> Mohon konsultasikan hasil ini dengan dokter Anda.</div>'
    '</div>',
    unsafe_allow_html=True,
)

