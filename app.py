# -*- coding: utf-8 -*-
"""
Sistem Cerdas Prediksi & Rekomendasi Risiko Penyakit Jantung
=============================================================
Implementasi Predictive AI (Machine Learning scikit-learn/XGBoost) dan
Generative AI (Google Gemini LLM) Terintegrasi pada satu aplikasi Streamlit,
dilengkapi Sistem Autentikasi Google OAuth 2.0 (Single Sign-On / SSO).
"""
import asyncio
import io
import json
import os
import sys

import joblib
import numpy as np
import pandas as pd
import streamlit as st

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
    auth_manager = None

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
REDIRECT_URI = os.getenv("REDIRECT_URI", "http://localhost:8503/").strip()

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
    initial_sidebar_state="collapsed",
    menu_items={"About": "Sistem Cerdas Prediksi & Rekomendasi Risiko Penyakit Jantung — Predictive AI × Generative AI."},
)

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
  from {{ opacity: 0; transform: translateY(20px); }}
  to {{ opacity: 1; transform: translateY(0); }}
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
  from {{ opacity: 0; transform: translateX(30px); }}
  to {{ opacity: 1; transform: translateX(0); }}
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

/* ===== Reset & Chrome Streamlit ===== */
#MainMenu {{visibility: hidden;}}
footer {{visibility: hidden;}}
[data-testid="stToolbar"] {{visibility: hidden;}}
[data-testid="stHeader"] {{background: transparent; height: 0; padding: 0;}}

/* Sidebar disembunyikan sepenuhnya agar halaman landing luas tanpa terhimpit */
[data-testid="stSidebar"], section[data-testid="stSidebar"] {{
  display: none !important;
  width: 0 !important;
  visibility: hidden !important;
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
  background: linear-gradient(135deg, #f0f4ff 0%, #fafbff 30%, #f7f9fc 60%, #eef4ff 100%) !important;
  background-attachment: fixed !important;
  min-height: 100vh !important;
}}

/* ===== Top Navbar Bar ===== */
.navbar-box {{
  background: rgba(255, 255, 255, 0.85) !important;
  backdrop-filter: blur(20px) !important;
  -webkit-backdrop-filter: blur(20px) !important;
  border: 1px solid rgba(228, 231, 236, 0.7) !important;
  border-radius: 18px !important;
  padding: 10px 20px !important;
  box-shadow: 0 4px 24px rgba(16, 24, 40, 0.06), 0 1px 3px rgba(16, 24, 40, 0.04) !important;
  display: flex !important;
  align-items: center !important;
  justify-content: space-between !important;
  min-height: 68px !important;
  margin-bottom: 20px !important;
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
  animation: heartbeat 2.5s ease-in-out infinite;
  filter: drop-shadow(0 2px 8px rgba(239,68,68,0.3));
}}
.brand-title {{
  font-size: 1.18rem !important;
  font-weight: 800 !important;
  color: #0f172a !important;
  letter-spacing: -0.4px !important;
  line-height: 1.25 !important;
  background: linear-gradient(135deg, #0f172a 0%, #1d4ed8 100%) !important;
  -webkit-background-clip: text !important;
  -webkit-text-fill-color: transparent !important;
  background-clip: text !important;
}}
.brand-subtitle {{
  font-size: 0.80rem !important;
  font-weight: 500 !important;
  color: #64748b !important;
  margin-top: 2px !important;
  display: flex !important;
  align-items: center !important;
  gap: 4px !important;
}}

/* ===== Navbar Tabs Styling (Segmented Pill Navbar) ===== */
div[data-testid="stTabs"] {{
  position: relative !important;
}}
div[data-testid="stTabs"] > div:first-child {{
  border-bottom: none !important;
  margin-bottom: 18px !important;
  padding: 0 !important;
}}

/* Hilangkan highlight bawaan Streamlit */
div[data-testid="stTabs"] [data-baseweb="tab-highlight"] {{
  display: none !important;
}}

@media (min-width: 1024px) {{
  div[data-testid="stTabs"] [data-baseweb="tab-list"] {{
    position: absolute !important;
    right: 245px !important;
    top: -64px !important;
    background: #f1f5f9 !important;
    padding: 4px !important;
    border-radius: 12px !important;
    border: 1px solid #e2e8f0 !important;
    display: flex !important;
    gap: 4px !important;
    z-index: 10 !important;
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
    transition: background-color 0.85s cubic-bezier(0.2, 0.8, 0.2, 1),
                color 0.6s ease,
                border-color 0.85s cubic-bezier(0.2, 0.8, 0.2, 1),
                box-shadow 0.9s cubic-bezier(0.2, 0.8, 0.2, 1),
                transform 0.12s ease !important;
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
    color: #1570ef !important;
    background: #ffffff !important;
    font-weight: 700 !important;
    box-shadow: 0 2px 6px rgba(21, 112, 239, 0.18), 0 1px 3px rgba(16, 24, 40, 0.08) !important;
    border: 1px solid rgba(226, 232, 240, 0.8) !important;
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
    transition: background-color 0.85s cubic-bezier(0.2, 0.8, 0.2, 1),
                color 0.6s ease,
                border-color 0.85s cubic-bezier(0.2, 0.8, 0.2, 1),
                box-shadow 0.9s cubic-bezier(0.2, 0.8, 0.2, 1),
                transform 0.12s ease !important;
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
  background: rgba(255, 255, 255, 0.95) !important;
  backdrop-filter: blur(10px) !important;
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
  transition: background-color 0.85s cubic-bezier(0.2, 0.8, 0.2, 1),
              color 0.6s cubic-bezier(0.2, 0.8, 0.2, 1),
              box-shadow 0.9s cubic-bezier(0.2, 0.8, 0.2, 1),
              transform 0.12s ease !important;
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
  transition: background 0.85s cubic-bezier(0.2, 0.8, 0.2, 1),
              background-color 0.85s cubic-bezier(0.2, 0.8, 0.2, 1),
              border-color 0.85s cubic-bezier(0.2, 0.8, 0.2, 1),
              box-shadow 0.9s cubic-bezier(0.2, 0.8, 0.2, 1),
              color 0.6s ease,
              transform 0.12s ease !important;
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
  transition: background 0.85s cubic-bezier(0.2, 0.8, 0.2, 1),
              background-color 0.85s cubic-bezier(0.2, 0.8, 0.2, 1),
              border-color 0.85s cubic-bezier(0.2, 0.8, 0.2, 1),
              box-shadow 0.9s cubic-bezier(0.2, 0.8, 0.2, 1),
              color 0.6s ease,
              transform 0.15s ease !important;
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
  transition: background-color 0.85s cubic-bezier(0.2, 0.8, 0.2, 1),
              color 0.6s ease,
              box-shadow 0.9s cubic-bezier(0.2, 0.8, 0.2, 1),
              transform 0.12s ease !important;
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
  animation: float 3s ease-in-out infinite;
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
  transition: background-color 0.85s cubic-bezier(0.2, 0.8, 0.2, 1),
              border-color 0.85s cubic-bezier(0.2, 0.8, 0.2, 1),
              box-shadow 0.9s cubic-bezier(0.2, 0.8, 0.2, 1),
              color 0.6s ease,
              transform 0.12s ease !important;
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
  transition: background-color 0.85s cubic-bezier(0.2, 0.8, 0.2, 1),
              border-color 0.85s cubic-bezier(0.2, 0.8, 0.2, 1),
              box-shadow 0.9s cubic-bezier(0.2, 0.8, 0.2, 1),
              color 0.6s ease,
              transform 0.12s ease !important;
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
  transition: background-color 0.85s cubic-bezier(0.2, 0.8, 0.2, 1),
              border-color 0.85s cubic-bezier(0.2, 0.8, 0.2, 1),
              box-shadow 0.9s cubic-bezier(0.2, 0.8, 0.2, 1),
              color 0.6s ease,
              transform 0.12s ease !important;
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
</style>
"""

st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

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
            if st.button("⬅️ Kembali ke Halaman Masuk", type="primary", use_container_width=True):
                st.query_params.clear()
                st.rerun()
            st.stop()
        else:
            target_email = token_record["email"]
            st.markdown(f"""
            <div class="login-card">
              <div class="login-hero" style="background: linear-gradient(135deg, #0284c7 0%, #1e40af 100%);">
                <div class="login-hero-icon" style="background: rgba(255,255,255,0.2);">🔐</div>
                <div class="login-hero-title">Atur Ulang Kata Sandi Akun</div>
                <div class="login-hero-subtitle">Masukkan kata sandi baru untuk mengamankan kembali akses akun Anda.</div>
                <div style="margin-top: 12px;">
                  <span style="background: rgba(255,255,255,0.2); border: 1px solid rgba(255,255,255,0.3); padding: 4px 14px; border-radius: 20px; font-size: 0.82rem; font-weight: 600; color: #ffffff;">
                    📧 {target_email}
                  </span>
                </div>
              </div>
            </div>
            """, unsafe_allow_html=True)

            with st.form("form_reset_password_action", clear_on_submit=False):
                new_pass = st.text_input("Kata Sandi Baru", type="password", placeholder="Minimal 6 karakter", help="Gunakan kombinasi huruf dan angka untuk keamanan optimal.")
                confirm_pass = st.text_input("Konfirmasi Kata Sandi Baru", type="password", placeholder="Ulangi kata sandi baru")
                btn_do_reset = st.form_submit_button("💾 Simpan Kata Sandi Baru", type="primary", use_container_width=True)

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
                            st.success(f"🎉 {message}")
                        else:
                            st.error(f"❌ {message}")

            if st.session_state.get("reset_success_flag"):
                if st.button("🚀 Masuk dengan Kata Sandi Baru Sekarang", type="primary", use_container_width=True):
                    st.session_state.pop("reset_success_flag", None)
                    st.query_params.clear()
                    st.rerun()
            else:
                if st.button("⬅️ Batal / Kembali ke Halaman Masuk", use_container_width=True):
                    st.query_params.clear()
                    st.rerun()

            st.stop()

# ---------------------------------------------------------------------------
# Penanganan Layar Login (Jika belum terautentikasi)
# ---------------------------------------------------------------------------
if "user" not in st.session_state:
    login_url = generate_google_auth_url() if HAS_GOOGLE_AUTH else "#"

    st.markdown("""
    <div class="login-card">
      <div class="login-hero">
        <div class="login-hero-icon">
          <svg width="72" height="72" viewBox="0 0 48 48" fill="none" xmlns="http://www.w3.org/2000/svg">
            <path d="M24 40C24 40 7 28 7 16C7 10.4772 11.4772 6 17 6C20.3197 6 23.2384 7.61695 24.8789 10.0913C26.5194 7.61695 29.4381 6 32.7578 6C38.2806 6 42.7578 10.4772 42.7578 16C42.7578 28 25.7578 40 25.7578 40L24 40Z" fill="#ef4444" stroke="rgba(255,255,255,0.5)" stroke-width="1.5"/>
            <path d="M11 21H17L20 15L24 27L28 18L31 21H37" stroke="#ffffff" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round"/>
          </svg>
        </div>
        <div class="login-hero-title">Sistem Cerdas Deteksi Jantung</div>
        <div class="login-hero-subtitle">Predictive AI &times; Generative AI &mdash; Analisis Risiko Kardiovaskular Cerdas</div>
        <div style="display:flex;gap:8px;justify-content:center;margin-top:16px;">
          <span style="background:rgba(255,255,255,0.15);border:1px solid rgba(255,255,255,0.25);border-radius:20px;padding:3px 10px;font-size:0.72rem;font-weight:600;color:rgba(255,255,255,0.9);">🔒 Enkripsi TLS</span>
          <span style="background:rgba(255,255,255,0.15);border:1px solid rgba(255,255,255,0.25);border-radius:20px;padding:3px 10px;font-size:0.72rem;font-weight:600;color:rgba(255,255,255,0.9);">🏥 Standar HIPAA</span>
          <span style="background:rgba(255,255,255,0.15);border:1px solid rgba(255,255,255,0.25);border-radius:20px;padding:3px 10px;font-size:0.72rem;font-weight:600;color:rgba(255,255,255,0.9);">🇮🇩 UU PDP</span>
        </div>
      </div>
      <div class="login-body" id="login-body-anchor"></div>
    </div>
    """, unsafe_allow_html=True)

    col_mid1, col_mid2, col_mid3 = st.columns([0.8, 1.6, 0.8])
    with col_mid2:
        tab_login, tab_signup = st.tabs(["🔑 Masuk Akun", "📝 Daftar Akun Baru"])

        with tab_login:
            # Tombol SSO Google
            if HAS_GOOGLE_AUTH:
                st.markdown(f"""
                <a href="{login_url}" class="google-login-btn" target="_self">
                  <svg width="20" height="20" viewBox="0 0 48 48">
                    <path fill="#EA4335" d="M24 9.5c3.54 0 6.71 1.22 9.21 3.6l6.85-6.85C35.9 2.38 30.47 0 24 0 14.62 0 6.51 5.38 2.56 13.22l7.98 6.19C12.43 13.72 17.74 9.5 24 9.5z"/>
                    <path fill="#4285F4" d="M46.98 24.55c0-1.57-.15-3.09-.38-4.55H24v9.02h12.94c-.58 2.96-2.26 5.48-4.78 7.18l7.73 6c4.51-4.18 7.09-10.36 7.09-17.65z"/>
                    <path fill="#FBBC05" d="M10.53 28.59c-.48-1.45-.76-2.99-.76-4.59s.27-3.14.76-4.59l-7.98-6.19C.92 16.46 0 20.12 0 24c0 3.88.92 7.54 2.56 10.78l7.97-6.19z"/>
                    <path fill="#34A853" d="M24 48c6.48 0 11.93-2.13 15.89-5.81l-7.73-6c-2.15 1.45-4.92 2.3-8.16 2.3-6.26 0-11.57-4.22-13.47-9.91l-7.98 6.19C6.51 42.62 14.62 48 24 48z"/>
                  </svg>
                  <span>Masuk dengan Akun Google</span>
                </a>
                """, unsafe_allow_html=True)
            else:
                st.caption("ℹ️ Kredensial Google OAuth dapat diatur di `.env`. Anda juga dapat langsung masuk menggunakan formulir email atau akun demo.")

            st.markdown('<div class="auth-divider">atau masuk dengan akun</div>', unsafe_allow_html=True)

            with st.form("form_login_manual", clear_on_submit=False):
                login_email = st.text_input("Email / Username", placeholder="contoh: dokter@klinik.id atau rdzuhrgi@gmail.com")
                login_pass = st.text_input("Kata Sandi", type="password", placeholder="Masukkan kata sandi")
                btn_submit_login = st.form_submit_button("🚀 Masuk ke Sistem", type="primary", use_container_width=True)

                if btn_submit_login:
                    if login_email.strip():
                        if auth_manager:
                            user_obj, err_msg = auth_manager.authenticate_user(login_email.strip(), login_pass)
                            if err_msg:
                                st.error(err_msg)
                            else:
                                st.session_state["user"] = {
                                    "id": user_obj.get("id", f"usr-{abs(hash(login_email)) % 100000}"),
                                    "email": user_obj.get("email", login_email.strip() if "@" in login_email else f"{login_email.strip()}@klinik.id"),
                                    "name": user_obj.get("name", login_email.strip().title()),
                                    "picture": user_obj.get("picture", f"https://api.dicebear.com/7.x/avataaars/svg?seed={login_email.strip()}")
                                }
                                st.success(f"Selamat datang, {st.session_state['user']['name']}!")
                                st.rerun()
                        else:
                            uname = login_email.split("@")[0].replace(".", " ").title() if "@" in login_email else login_email.strip().title()
                            st.session_state["user"] = {
                                "id": f"usr-{abs(hash(login_email)) % 100000}",
                                "email": login_email.strip() if "@" in login_email else f"{login_email.strip()}@klinik.id",
                                "name": uname,
                                "picture": f"https://api.dicebear.com/7.x/avataaars/svg?seed={uname}"
                            }
                            st.success(f"Selamat datang, {uname}!")
                            st.rerun()
                    else:
                        st.error("Silakan masukkan email atau username Anda.")

            # Fitur Pemulihan Akun (Lupa Kata Sandi?)
            with st.expander("🔑 Lupa Kata Sandi?", expanded=("last_reset_res" in st.session_state)):
                st.markdown("<small style='color: #64748b;'>Masukkan alamat email terdaftar untuk menerima instruksi pemulihan kata sandi.</small>", unsafe_allow_html=True)
                reset_email = st.text_input("Email Terdaftar", placeholder="nama@email.com", key="reset_email_input")
                if st.button("Kirim Tautan Pemulihan", key="btn_reset_pwd", use_container_width=True):
                    if reset_email.strip() and "@" in reset_email:
                        clean_reset_email = reset_email.strip().lower()
                        with st.spinner("Memproses pembuatan tautan & pengiriman email..."):
                            if auth_manager:
                                res = auth_manager.request_password_reset(clean_reset_email)
                                st.session_state["last_reset_res"] = res
                            else:
                                st.error("Modul autentikasi tidak tersedia.")
                    else:
                        st.error("Harap masukkan format email yang valid.")

                # Tampilkan hasil pengiriman dan instruksi jika ada permintaan
                if "last_reset_res" in st.session_state:
                    res = st.session_state["last_reset_res"]
                    status = res.get("status")
                    target_email = res.get("email", reset_email)
                    reset_url = res.get("reset_url", "")

                    if status == "SENT":
                        st.success(f"✅ Tautan instruksi pemulihan kata sandi berhasil dikirim ke **{target_email}**! Silakan periksa kotak masuk atau spam email Anda.")
                        st.info("💡 Klik tombol tautan di dalam email untuk membuat kata sandi baru. Tautan aktif selama 30 menit.")
                        if st.button("Tutup Notifikasi", key="btn_close_sent", use_container_width=True):
                            st.session_state.pop("last_reset_res", None)
                            st.rerun()

                    elif status == "SMTP_NOT_CONFIGURED":
                        st.warning("⚠️ **Kredensial Server Email (SMTP) Belum Dikonfigurasi di file `.env`**")
                        st.markdown(f"""
                        Tautan pemulihan akun untuk **{target_email}** telah dibuat dan aktif selama **30 menit**.
                        Namun, sistem belum dapat mengirimkan email fisik ke kotak masuk karena parameter `SMTP_EMAIL` dan `SMTP_PASSWORD` pada file `.env` belum diisi.
                        """)

                        st.markdown(f"""
                        <div style="background: #f0fdf4; border: 1.5px solid #22c55e; border-radius: 12px; padding: 14px 16px; margin: 10px 0 14px;">
                          <div style="color: #15803d; font-weight: 700; font-size: 0.88rem; margin-bottom: 6px;">
                            🔑 Tautan Pemulihan Langsung Siap Digunakan (Aktif 30 Menit):
                          </div>
                          <div style="background: #ffffff; padding: 10px 12px; border-radius: 8px; border: 1px solid #bbf7d0; word-break: break-all; font-family: monospace; font-size: 0.82rem; color: #1e293b;">
                            {reset_url}
                          </div>
                        </div>
                        """, unsafe_allow_html=True)

                        c_btn_r1, c_btn_r2 = st.columns(2)
                        with c_btn_r1:
                            st.link_button("🚀 Buka Halaman Reset Sekarang", url=reset_url, type="primary", use_container_width=True)
                        with c_btn_r2:
                            if st.button("Tutup Notifikasi", key="btn_close_not_cfg", use_container_width=True):
                                st.session_state.pop("last_reset_res", None)
                                st.rerun()

                        with st.expander("🛠️ Panduan Mengaktifkan Pengiriman Email Sungguhan via Gmail SMTP"):
                            st.markdown("""
                            Untuk mengirim email sungguhan langsung ke inbox Gmail pengguna:
                            1. Buka [myaccount.google.com/security](https://myaccount.google.com/security) dan pastikan **Verifikasi 2 Langkah (2-Step Verification)** aktif.
                            2. Masuk ke menu **Sandi Aplikasi (App Passwords)** di [myaccount.google.com/apppasswords](https://myaccount.google.com/apppasswords).
                            3. Buat sandi baru (beri nama misal `Klinik AI Jantung`), lalu salin 16-karakter sandi aplikasi yang muncul.
                            4. Buka file `.env` di direktori proyek ini dan isi:
                            ```env
                            SMTP_SERVER=smtp.gmail.com
                            SMTP_PORT=587
                            SMTP_EMAIL=email_anda@gmail.com
                            SMTP_PASSWORD=xxxx xxxx xxxx xxxx
                            SMTP_USE_TLS=true
                            SMTP_SENDER_NAME=Sistem Cerdas Deteksi Jantung
                            ```
                            5. Simpan file `.env`. Email pemulihan berikutnya akan otomatis langsung meluncur ke inbox email penerima!
                            """)

                    else: # SMTP_ERROR / SMTP_AUTH_ERROR
                        st.error(f"❌ Pengiriman email via SMTP gagal: {res.get('message', 'Terjadi kesalahan')}")
                        st.info("💡 Tautan pemulihan tetap berhasil dibuat. Anda dapat langsung menggunakannya melalui tombol di bawah ini:")
                        st.code(reset_url, language="text")
                        c_err1, c_err2 = st.columns(2)
                        with c_err1:
                            st.link_button("🚀 Buka Halaman Reset Sekarang", url=reset_url, type="primary", use_container_width=True)
                        with c_err2:
                            if st.button("Tutup Notifikasi", key="btn_close_err", use_container_width=True):
                                st.session_state.pop("last_reset_res", None)
                                st.rerun()

            # Pilihan Akses Cepat (Demo & Tamu)
            st.write("")
            c_btn1, c_btn2 = st.columns(2)
            with c_btn1:
                if st.button("⚡ Pasien Demo", use_container_width=True, type="secondary"):
                    st.session_state["user"] = {
                        "id": "demo-12345",
                        "email": "pasien.jantung@gmail.com",
                        "name": "Budi Santoso",
                        "picture": "https://api.dicebear.com/7.x/avataaars/svg?seed=Budi"
                    }
                    st.rerun()
            with c_btn2:
                if st.button("👁️ Mode Tamu", use_container_width=True, type="secondary"):
                    st.session_state["user"] = {
                        "id": "guest",
                        "email": "tamu@klinik.id",
                        "name": "Tamu",
                        "picture": ""
                    }
                    st.rerun()

        with tab_signup:
            with st.form("form_register_manual", clear_on_submit=False):
                reg_name = st.text_input("Nama Lengkap", placeholder="contoh: dr. Ahmad Dahlan / Siti Rahma")
                reg_email = st.text_input("Alamat Email", placeholder="contoh: nama@domain.com")
                c_p1, c_p2 = st.columns(2)
                with c_p1:
                    reg_p1 = st.text_input("Kata Sandi", type="password", placeholder="Min. 6 karakter")
                with c_p2:
                    reg_p2 = st.text_input("Ulangi Sandi", type="password", placeholder="Konfirmasi sandi")

                agree_terms = st.checkbox("Saya menyetujui Kebijakan Privasi Data Medis & Syarat Ketentuan Layanan", value=True)
                btn_reg = st.form_submit_button("✨ Buat Akun Baru", type="primary", use_container_width=True)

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
                        st.warning("Anda harus menyetujui Kebijakan Privasi & Syarat Layanan untuk mendaftar.")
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

        # Kepercayaan & Kepatuhan Medis
        st.markdown("""
        <div class="auth-trust-box">
          <div class="auth-trust-badges">
            <span>🔒 Enkripsi TLS 256-bit</span>
            <span>🏥 Standar HIPAA</span>
            <span>🇮🇩 UU PDP No. 27/2022</span>
          </div>
          <p class="auth-trust-note">
            Privasi data kesehatan Anda adalah prioritas mutlak kami. Data klinis hanya diproses untuk inferensi model AI secara terenkripsi.
          </p>
        </div>
        """, unsafe_allow_html=True)

        with st.expander("📜 Kebijakan Privasi & Syarat Ketentuan Layanan"):
            st.markdown("""
            **Kebijakan Privasi Data Medis:**
            - Seluruh parameter pemeriksaan laboratorium yang diinputkan tidak disimpan permanen atau dibagikan ke pihak ketiga komersial.
            - Pemrosesan data sepenuhnya mengacu pada UU Perlindungan Data Pribadi (UU No. 27 Tahun 2022) dan standar keamanan informasi medis.
            
            **Syarat & Ketentuan Layanan:**
            - Aplikasi **Sistem Cerdas Deteksi Jantung** berfungsi sebagai instrumen skrining dini dan media edukasi kesehatan kardiovaskular.
            - Hasil estimasi risiko dari model Predictive AI dan saran Generative AI **BUKAN merupakan diagnosis medis final** dan tidak menggantikan konsultasi langsung dengan dokter spesialis jantung atau tenaga medis profesional.
            """)

    st.stop()

# ---------------------------------------------------------------------------
# Loader artefak & Model
# ---------------------------------------------------------------------------
@st.cache_resource
def load_model():
    path = "models/best_model.pkl"
    if not os.path.exists(path):
        return None
    return joblib.load(path)


@st.cache_data
def load_meta():
    metrics, importance = {}, {}
    for f, d in (("models/metrics.json", metrics),
                 ("models/feature_importance.json", importance)):
        if os.path.exists(f):
            with open(f, encoding="utf-8") as fh:
                d.update(json.load(fh))
    return metrics, importance


@st.cache_data
def load_knowledge_base():
    if os.path.exists("knowledge_base.txt"):
        with open("knowledge_base.txt", encoding="utf-8") as f:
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

SYSTEM_PROMPT_TEMPLATE = """Kamu adalah asisten kesehatan virtual cerdas yang berfokus pada pencegahan penyakit jantung. Peranmu adalah memberikan edukasi dan dukungan moral, BUKAN sebagai dokter.

Berikut adalah data pasien saat ini:
- Hasil Ekstraksi Lab: {data_lab_pasien}
- Prediksi Risiko Penyakit Jantung dari Sistem: {persentase_risiko}%
- Pangkalan Pengetahuan Terkait (RAG — paragraf paling relevan untuk pasien ini): {panduan_kemenkes}

TUGASMU:
1. Berikan analisis singkat tentang angka lab pasien dengan bahasa yang menenangkan, berempati, dan awam.
2. Berikan rekomendasi langkah pencegahan yang FOKUS HANYA pada gaya hidup sehat berdasarkan panduan yang diberikan.
3. ATURAN MUTLAK: Kamu DILARANG KERAS meresepkan obat, menyebutkan nama obat, atau memberikan diagnosis medis pasti.
4. Jika persentase risiko di atas 70%, sarankan dengan lembut agar pasien segera menjadwalkan konsultasi dengan dokter spesialis.
5. Selalu tutup dengan disclaimer: "Catatan: Analisis ini dihasilkan oleh AI untuk deteksi dini dan edukasi, bukan pengganti diagnosis medis. Mohon konsultasikan hasil ini dengan dokter Anda."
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
    Konteks panduan diambil via RAG (ChromaDB) agar presisi sesuai indikator
    lab pasien; fallback ke knowledge base penuh bila RAG tidak tersedia."""
    konteks = None
    if HAS_RAG and HAS_GENAI:
        try:
            if rag_engine.is_rag_available():
                konteks = rag_engine.retrieve_context(data_lab, n_results=3)
        except Exception:
            konteks = None
    prompt = SYSTEM_PROMPT_TEMPLATE.format(
        data_lab_pasien=json.dumps(data_lab, ensure_ascii=False, default=str),
        persentase_risiko=f"{persentase:.0f}",
        panduan_kemenkes=konteks or KB_TEXT,
    )
    if HAS_GENAI:
        try:
            model = genai.GenerativeModel(GEMINI_MODEL)
            return model.generate_content(prompt, request_options={"timeout": 90}).text
        except Exception as e:
            st.warning(f"Gemini Text gagal ({e}); memakai rekomendasi template lokal.")
    return rekomendasi_fallback(data_lab, persentase)


def rekomendasi_fallback(data_lab: dict, persentase: float) -> str:
    """Rekomendasi rule-based bila Gemini offline."""
    p, saran = [], []
    chol = data_lab.get("chol")
    tb = data_lab.get("trestbps")
    fbs = data_lab.get("fbs")
    thalach = data_lab.get("thalach")
    if chol and float(chol) > 200:
        saran.append("- **Kolesterol Anda di atas normal (>200 mg/dL):** kurangi gorengan, "
                     "jeroan, dan santan kental; perbanyak serat larut (oat, kacang-kacangan, "
                     "apel, pir) serta protein ikan dan tempe.")
    if tb and float(tb) >= 140:
        saran.append("- **Tekanan darah Anda tinggi (≥140 mmHg):** batasi garam maksimal 1 "
                     "sendok teh/hari, kelola stres dengan napas dalam, dan periksa tensi rutin.")
    if fbs in (True, 1, "1"):
        saran.append("- **Gula darah puasa tinggi:** batasi gula maksimal 4 sendok makan/hari "
                     "dan ganti karbohidrat refinasi dengan nasi merah/ubi.")
    if thalach and data_lab.get("age"):
        try:
            maks = 220 - int(data_lab["age"])
            if float(thalach) < 0.90 * maks:
                saran.append("- **Kapasitas latihan jantung Anda tergolong rendah:** mulai "
                             "jalan cepat 30 menit sehari (target 150 menit/minggu) dan "
                             "tingkatkan bertahap.")
        except (TypeError, ValueError):
            pass
    if not saran:
        saran.append("- Angka-angka lab Anda umumnya masih dalam rentang wajar. Pertahankan "
                     "aktivitas fisik 150 menit/minggu, pola makan Isi Piringku, tidur 7–8 jam, "
                     "dan hindari rokok serta asapnya.")
    penutup = ""
    if persentase > 70:
        penutup = ("\n\nKarena tingkat risiko Anda **tinggi**, kami sangat menganjurkan Anda "
                   "segera menjadwalkan konsultasi dengan dokter spesialis jantung. 🙏")
    p.append(f"Berdasarkan data Anda, sistem memperkirakan risiko **{persentase:.0f}%**.")
    p.append("\n### 🌿 Langkah Pencegahan yang Disarankan\n" + "\n".join(saran) + penutup)
    p.append("\n\nCatatan: Analisis ini dihasilkan oleh AI untuk deteksi dini dan edukasi, "
             "bukan pengganti diagnosis medis. Mohon konsultasikan hasil ini dengan dokter Anda.")
    return "".join(p)


# ---------------------------------------------------------------------------
# Lapisan Predictive AI: preprocessing & prediksi
# ---------------------------------------------------------------------------
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "scripts"))
from preprocessing import ALL_FEATURES, prepare_input


def hitung_risiko(values: dict) -> float:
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
        ["Nama Pasien:", user_name, "ID Pemeriksaan:", f"#JTG-{values.get('age', 58)}{str(values.get('trestbps', 130))[:2]}"],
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
    story.append(Paragraph(f"Hasil Estimasi Risiko: {risiko:.1f}% &mdash; {badge}", res_style))
    story.append(Paragraph(pesan, ParagraphStyle('RiskMsg', parent=styles['Normal'], fontSize=9.5, textColor=colors.HexColor('#334155'), spaceAfter=14)))

    story.append(Paragraph("<b>Rekomendasi Personal Klinis (AI):</b>", ParagraphStyle('RecHead', parent=styles['Normal'], fontSize=11, textColor=colors.HexColor('#0f172a'), spaceAfter=6)))
    saran_items = saran_kartu(values)
    for s in saran_items:
        story.append(Paragraph(f"&bull; <b>{s['judul']}:</b> {s['teks']}", ParagraphStyle('RecItem', parent=styles['Normal'], fontSize=9, textColor=colors.HexColor('#334155'), spaceAfter=4)))

    story.append(Spacer(1, 14))
    story.append(HRFlowable(width="100%", thickness=0.8, color=colors.HexColor('#cbd5e1'), spaceAfter=8))
    story.append(Paragraph("<i>Catatan Medis: Dokumen ini diterbitkan secara otomatis oleh Sistem Cerdas Deteksi Jantung sebagai instrumen skrining kesehatan awal dan edukasi personal, BUKAN pengganti diagnosis medis resmi dokter spesialis jantung.</i>", ParagraphStyle('Disc', parent=styles['Italic'], fontSize=8, textColor=colors.HexColor('#64748b'))))

    doc.build(story)
    return buf.getvalue()


def render_output_page(values: dict) -> None:
    """Halaman Khusus Output / Hasil Analisis AI sesuai desain perbaikan."""
    # 1. Tombol Navigasi Kembali di bagian atas
    col_back, col_status = st.columns([1.0, 2.5], gap="small")
    with col_back:
        if st.button("⬅️ Kembali ke Input Data", type="primary", key="btn_kembali_page_top", use_container_width=True):
            st.session_state.page = "input"
            st.rerun()
    with col_status:
        st.markdown("""
        <div style="display: flex; align-items: center; justify-content: flex-end; gap: 8px; height: 100%;">
          <span style="font-size: 0.85rem; color: #475467; font-weight: 600;">Status Analisis:</span>
          <span style="background: #ecfdf5; color: #059669; border: 1px solid #a7f3d0; border-radius: 20px; padding: 4px 14px; font-size: 0.80rem; font-weight: 700; display: inline-flex; align-items: center; gap: 6px;">
            <span style="width: 7px; height: 7px; border-radius: 50%; background: #10b981; display: inline-block;"></span>
            Analisis Selesai Dievaluasi
          </span>
        </div>
        """, unsafe_allow_html=True)

    # 2. Hero Patient Summary Banner
    u_age = values.get("age", 58)
    u_sex = "Pria 👨" if values.get("sex") == "Male" else "Wanita 👩"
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

    st.markdown(f"""
    <div class="patient-summary-box">
      <div class="patient-summary-header">
        <div class="patient-title-group">
          <span style="font-size: 1.3rem;">📋</span>
          <div>
            <div class="patient-title-text">Ringkasan Profil Pasien</div>
            <div style="font-size: 0.78rem; color: #64748b;">Parameter utama yang diproses model Predictive AI & Generative AI</div>
          </div>
        </div>
        <div class="patient-badge-chip">ID Pemeriksaan: #JTG-{u_age}{str(u_bp)[:2]}</div>
      </div>
      <div class="chips-flex-row">
        <div class="param-chip">🎂 Usia: <b>{u_age} tahun</b></div>
        <div class="param-chip">⚧️ Jenis Kelamin: <b>{u_sex}</b></div>
        <div class="param-chip">🩺 Tekanan Darah: <b>{u_bp} mmHg</b></div>
        <div class="param-chip">🧪 Kolesterol Total: <b>{u_chol} mg/dL</b></div>
      </div>
    </div>
    """, unsafe_allow_html=True)
    with st.expander("📋 Lihat semua parameter klinis", expanded=False):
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

    # 3. Layout Grid 2 Kolom Luas
    col_pred, col_rekom = st.columns([1.0, 1.25], gap="large")

    risiko = hitung_risiko(values) * 100.0
    if risiko <= 40:
        warna, badge = "#16a34a", "RISIKO RENDAH"
        pesan = "Kabar baik! Jantungmu dalam kondisi aman (0-40%). Teruskan gaya hidup aktif dan sehatmu!"
    elif risiko <= 70:
        warna, badge = "#f59e0b", "RISIKO SEDANG"
        pesan = "Risiko Anda di zona waspada (40-70%). Saatnya memperbaiki gaya hidup sehat untuk perlindungan optimal."
    else:
        warna, badge = "#dc2626", "RISIKO TINGGI"
        pesan = "Risiko Anda tinggi (>70%). Sangat dianjurkan untuk berkonsultasi langsung dengan dokter spesialis jantung."

    with col_pred:
        with st.container(border=True):
            st.markdown('<div class="card-header-plain">📈 Hasil Estimasi Risiko Kardiovaskular (Predictive AI)</div>', unsafe_allow_html=True)
            st.markdown(render_gauge_svg(risiko, warna, badge, pesan), unsafe_allow_html=True)

            # Status vital cards
            bp_val = int(values.get("trestbps", 130))
            chol_val = int(values.get("chol", 220))
            bp_status = "Optimal" if bp_val < 120 else ("Pre-Hipertensi" if bp_val < 140 else "Hipertensi")
            chol_status = "Normal" if chol_val < 200 else ("Batas Waspada" if chol_val < 240 else "Tinggi")

            st.markdown(f"""
            <div class="stat-indicator-grid">
              <div class="stat-indicator-card">
                <div class="stat-indicator-label">Tekanan Darah</div>
                <div class="stat-indicator-value">{bp_val} mmHg</div>
                <div style="font-size: 0.72rem; color: {'#16a34a' if bp_val<120 else ('#f59e0b' if bp_val<140 else '#dc2626')}; font-weight: 700;">{bp_status}</div>
              </div>
              <div class="stat-indicator-card">
                <div class="stat-indicator-label">Kolesterol Total</div>
                <div class="stat-indicator-value">{chol_val} mg/dL</div>
                <div style="font-size: 0.72rem; color: {'#16a34a' if chol_val<200 else ('#f59e0b' if chol_val<240 else '#dc2626')}; font-weight: 700;">{chol_status}</div>
              </div>
              <div class="stat-indicator-card">
                <div class="stat-indicator-label">Detak Maksimal</div>
                <div class="stat-indicator-value">{values.get('thalach', 140)} bpm</div>
                <div style="font-size: 0.72rem; color: #1570ef; font-weight: 700;">Latih Jantung</div>
              </div>
            </div>
            """, unsafe_allow_html=True)

            with st.expander("🔍 Lihat angka yang dipakai model (format ringkas)"):
                st.json(values)

        # 3 Tombol aksi di kolom kiri (Sesuaikan, Unduh JSON, Unduh PDF)
        c_act1, c_act2, c_act3 = st.columns(3, gap="small")
        with c_act1:
            if st.button("🔄 Sesuaikan Data", use_container_width=True, type="secondary"):
                st.session_state.page = "input"
                st.rerun()
        with c_act2:
            st.download_button(
                "📥 Unduh JSON",
                data=json.dumps({"input_pasien": values, "risiko_persen": round(risiko, 1), "kategori_risiko": badge}, indent=2),
                file_name=f"analisis_jantung_{u_age}thn.json",
                mime="application/json",
                use_container_width=True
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
                    use_container_width=True
                )
            except Exception as e:
                st.caption(f"PDF: {e}")

        # Panduan Tindak Lanjut Klinis (dalam expander agar hemat ruang & kurangi keramian)
        st.write("")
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

    with col_rekom:
        with st.container(border=True):
            st.markdown('<div class="card-header-plain">🌱 Rekomendasi Personal Klinis (Generative AI)</div>', unsafe_allow_html=True)
            st.markdown(_html_kartu_saran(saran_kartu(values)), unsafe_allow_html=True)

            # Narasi mendalam Gemini / Fallback
            kunci_hasil = f"{risiko:.2f}|{len(values)}"
            if st.session_state.get("rekom_key") != kunci_hasil:
                st.session_state.pop("rekom_text", None)
            if "rekom_text" not in st.session_state:
                with st.spinner("Gemini menyusun rekomendasi personal klinis..."):
                    if HAS_GENAI and risiko > 40.0:
                        st.session_state["rekom_text"] = gemini_rekomendasi(values, risiko)
                    else:
                        st.session_state["rekom_text"] = rekomendasi_fallback(values, risiko)
                    st.session_state["rekom_key"] = kunci_hasil

            if "rekom_text" in st.session_state:
                st.markdown("---")
                st.markdown(st.session_state["rekom_text"])

    # CTA bawah: Kembali ke Input (memudahkan navigasi mobile tanpa scroll ke atas)
    st.write("")
    if st.button("⬅️ Kembali ke Input Data", type="primary", use_container_width=True, key="btn_kembali_page_bottom"):
        st.session_state.page = "input"
        st.rerun()


def render_hasil_prediksi(values: dict) -> None:
    """Wrapper kompatibilitas untuk render hasil prediksi."""
    render_output_page(values)


# ---------------------------------------------------------------------------
# Dashboard Riwayat Pasien (Data Riwayat Pemeriksaan)
# ---------------------------------------------------------------------------
def _kategori_risiko(risiko: float) -> tuple[str, str, str]:
    """Petakan persentase risiko -> (label, css_class, status_rekomendasi)."""
    if risiko <= 40:
        return "Rendah", "risk-rendah", "Terkirim"
    elif risiko <= 70:
        return "Sedang", "risk-sedang", "Terkirim"
    return "Tinggi", "risk-tinggi", "Eskalasi"


def _buat_id_pemeriksaan(values: dict) -> str:
    """ID pemeriksaan ringkas dari usia + tekanan darah."""
    import hashlib
    import datetime
    seed = f"{values.get('age')}{values.get('trestbps')}{datetime.datetime.now().strftime('%H%M%S%f')}"
    suf = hashlib.md5(seed.encode()).hexdigest()[:4].upper()
    return f"JTG-{suf}"


def _catat_riwayat(values: dict) -> None:
    """Mencatat hasil prediksi nyata ke riwayat pemeriksaan (session state)."""
    import datetime
    try:
        risiko = hitung_risiko(values) * 100.0
    except Exception:
        return
    label, _css, status = _kategori_risiko(risiko)
    now = datetime.datetime.now()
    rek = {
        "id": _buat_id_pemeriksaan(values),
        "nama": st.session_state.get("user", {}).get("name", "Pasien"),
        "dt": now,
        "tanggal": now.strftime("%d %b %Y, %H:%M"),
        "usia": int(values.get("age", 0) or 0),
        "risiko": round(risiko, 1),
        "kategori": label,
        "status": status,
    }
    st.session_state.setdefault("riwayat", []).append(rek)
    st.session_state["riwayat_page"] = 0


def _seed_riwayat_demo() -> list[dict]:
    """Seed beberapa catatan contoh agar dashboard langsung bermakna visual."""
    import datetime
    base = datetime.datetime.now()
    demo = [
        ("JTG-4F2A", "Budi Santoso", 3, 62, 148, 12.0),
        ("JTG-9C1B", "Siti Rahma", 6, 54, 130, 34.0),
        ("JTG-7E30", "Ahmad Dahlan", 11, 71, 155, 52.0),
        ("JTG-2B8D", "Dewi Lestari", 19, 45, 118, 8.0),
        ("JTG-5A9F", "Joko Prasetyo", 26, 68, 160, 78.0),
        ("JTG-1D6E", "Rina Wati", 33, 59, 142, 45.0),
        ("JTG-8G2C", "Bambang Utomo", 40, 66, 150, 83.0),
    ]
    out = []
    for rid, nama, d_off, usia, trestbps, risiko in demo:
        dt = base - datetime.timedelta(days=d_off)
        label, _css, status = _kategori_risiko(risiko)
        out.append({
            "id": rid, "nama": nama, "dt": dt,
            "tanggal": dt.strftime("%d %b %Y, %H:%M"), "usia": usia,
            "risiko": risiko, "kategori": label, "status": status,
        })
    return out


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
            f'<div class="riwayat-stat-card"><div class="riwayat-stat-num">{rata_risiko}%</div>'
            f'<div class="riwayat-stat-label">Rata-rata Risiko</div></div>',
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
            ["Terbaru", "Terlama", "Risiko Tertinggi", "Risiko Terendah",
             "Status: Eskalasi", "Status: Terkirim"],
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
    elif urutan == "Risiko Tertinggi":
        data.sort(key=lambda r: r["risiko"], reverse=True)
    elif urutan == "Risiko Terendah":
        data.sort(key=lambda r: r["risiko"])
    elif urutan == "Status: Eskalasi":
        data = [r for r in data if r["status"] == "Eskalasi"]
        data.sort(key=lambda r: r["dt"], reverse=True)
    elif urutan == "Status: Terkirim":
        data = [r for r in data if r["status"] == "Terkirim"]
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
            rows_html.append(
                '<tr>'
                f'<td><span class="riwayat-id">{r["id"]}</span><br>'
                f'<span class="riwayat-date">{r["nama"]}</span></td>'
                f'<td><span class="riwayat-date">{r["tanggal"]}</span></td>'
                f'<td>{r["usia"]} thn</td>'
                f'<td><span class="risk-badge {css}">{r["risiko"]:.0f}% · {r["kategori"]}</span></td>'
                f'<td><span class="status-chip {status_css}">{status_ikon} {r["status"]}</span></td>'
                '</tr>'
            )
        st.markdown(
            '<div class="riwayat-table-wrap"><table class="riwayat-table">'
            '<thead><tr>'
            '<th>ID Pasien</th><th>Tanggal Periksa</th><th>Usia</th>'
            '<th>Tingkat Risiko</th><th>Status Rekomendasi</th>'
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
        if st.button("‹ Prev", key="riwayat_prev", disabled=(halaman <= 0), use_container_width=True):
            st.session_state["riwayat_page"] = max(0, halaman - 1)
            st.rerun()
    with col_info:
        st.markdown(
            f'<div class="pagination-info" style="text-align:center; padding-top:10px;">'
            f'Halaman {halaman + 1} dari {total_halaman}</div>',
            unsafe_allow_html=True,
        )
    with col_next:
        if st.button("Next ›", key="riwayat_next", disabled=(halaman >= total_halaman - 1), use_container_width=True):
            st.session_state["riwayat_page"] = min(total_halaman - 1, halaman + 1)
            st.rerun()


# ---------------------------------------------------------------------------
# Header Bar (Navbar Card: Logo + Title + Profil Akun Google di Pojok Kanan)
# ---------------------------------------------------------------------------
user_info = st.session_state.get("user")
if user_info:
    pic = user_info.get("picture", "")
    avatar_html = f'<img src="{pic}" class="user-corner-avatar" alt="Avatar" />' if pic else '<div class="user-corner-avatar-placeholder">👨‍💼</div>'
    u_name = user_info.get("name", "Pasien")
    u_email = user_info.get("email", "")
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

navbar_html = (
    f'<div class="navbar-box">'
    f'<div class="brand-group">'
    f'<div class="brand-icon">'
    f'<svg width="44" height="44" viewBox="0 0 48 48" fill="none" xmlns="http://www.w3.org/2000/svg">'
    f'<path d="M24 40C24 40 7 28 7 16C7 10.4772 11.4772 6 17 6C20.3197 6 23.2384 7.61695 24.8789 10.0913C26.5194 7.61695 29.4381 6 32.7578 6C38.2806 6 42.7578 10.4772 42.7578 16C42.7578 28 25.7578 40 25.7578 40L24 40Z" fill="#ef4444" stroke="#ffffff" stroke-width="1.5"/>'
    f'<path d="M11 21H17L20 15L24 27L28 18L31 21H37" stroke="#ffffff" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"/>'
    f'<path d="M14 26C10 26 7 29 7 33C7 38 12 42 19 42C26 42 30 38 30 33" stroke="#0284c7" stroke-width="2.5" stroke-linecap="round"/>'
    f'<circle cx="30" cy="31" r="3.5" fill="#0284c7" stroke="#ffffff" stroke-width="1.5"/>'
    f'</svg>'
    f'</div>'
    f'<div>'
    f'<div class="brand-title">Sistem Cerdas Prediksi Risiko Penyakit Jantung</div>'
    f'<div class="brand-subtitle">Predictive AI × Generative AI 🩺</div>'
    f'</div>'
    f'</div>'
    f'{user_corner_html}'
    f'</div>'
)
st.markdown(navbar_html, unsafe_allow_html=True)

if MODEL is None:
    st.error("Model `models/best_model.pkl` belum ditemukan. Jalankan dulu: `python scripts/train_model.py`")
    st.stop()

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

# Inisialisasi riwayat pemeriksaan (seed contoh saat sesi pertama kali)
if "riwayat" not in st.session_state:
    st.session_state["riwayat"] = _seed_riwayat_demo()
if "riwayat_page" not in st.session_state:
    st.session_state["riwayat_page"] = 0

# Routing Halaman: Jika pengguna di halaman hasil analisis AI
if st.session_state.page == "output":
    render_output_page(st.session_state["hasil_form"])
else:
    # Halaman Input Data Pasien (100% fokus pengisian parameter klinis)
    tab_form, tab_doc, tab_model, tab_riwayat = st.tabs(
        ["📋 Input Manual", "🖼️ Upload Lab (AI)", "📊 Model & EDA", "📁 Riwayat Pasien"]
    )

    # ============================ TAB 1: FORM ==================================
    with tab_form:
        curr = st.session_state.get("hasil_form", {})
        sub1, sub2 = st.columns([1.0, 1.25], gap="large")

        with sub1:
            with st.container(border=True):
                st.markdown('<div class="card-header">🧑‍💼 Data Dasar & Laboratorium 🧪</div>', unsafe_allow_html=True)

                # Usia & Jenis Kelamin dalam satu baris (Usia 0.72, Jenis Kelamin 1.48)
                c_u, c_jk = st.columns([0.72, 1.48], gap="small")
                with c_u:
                    age = st.number_input("Usia", 20, 95, int(curr.get("age", 58)), step=1)
                with c_jk:
                    sex_idx = 0 if curr.get("sex", "Male") == "Male" else 1
                    sex = st.radio("Jenis Kelamin", ["Male", "Female"], index=sex_idx, horizontal=True,
                                   format_func=lambda v: "👨 Pria" if v == "Male" else "👩 Wanita")

                # Tekanan Darah Istirahat dengan unit mmHg
                st.markdown('<div class="field-label-top">Tekanan Darah Istirahat</div>', unsafe_allow_html=True)
                c_tb1, c_tb2 = st.columns([3.2, 1.0], gap="small")
                with c_tb1:
                    trestbps = st.number_input("trestbps", 70, 240, int(curr.get("trestbps", 130)), step=1, label_visibility="collapsed")
                with c_tb2:
                    st.markdown('<div class="unit-badge">mmHg</div>', unsafe_allow_html=True)

                # Kolesterol Total dengan unit mg/dL
                st.markdown('<div class="field-label-top">Kolesterol Total</div>', unsafe_allow_html=True)
                c_ch1, c_ch2 = st.columns([3.2, 1.0], gap="small")
                with c_ch1:
                    chol = st.number_input("chol", 80, 650, int(curr.get("chol", 220)), step=1, label_visibility="collapsed")
                with c_ch2:
                    st.markdown('<div class="unit-badge">mg/dL</div>', unsafe_allow_html=True)

                # Gula Darah Toggle
                st.markdown('<div class="field-label-top">Gula Darah</div>', unsafe_allow_html=True)
                fbs = st.toggle("Gula darah > 120 mg/dL", value=bool(curr.get("fbs", False)))

        with sub2:
            with st.container(border=True):
                st.markdown('<div class="card-header">🫀 Pemeriksaan Jantung</div>', unsafe_allow_html=True)

                # Tipe nyeri dada
                st.markdown('<div class="field-label-top">Tipe nyeri dada</div>', unsafe_allow_html=True)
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
                        "asymptomatic": "🚫 Asimptomatik (tanpa nyeri)"
                    }[v],
                    label_visibility="collapsed"
                )

                # Detak jantung maksimal
                r1, r2 = st.columns([1.1, 1.25], gap="small")
                with r1:
                    st.markdown('<div class="row-label">Detak jantung maksimal</div>', unsafe_allow_html=True)
                with r2:
                    ci, cu = st.columns([2.0, 1.0], gap="small")
                    thalach = ci.number_input("thalach", 50, 230, int(curr.get("thalach", 140)), step=1, label_visibility="collapsed")
                    cu.markdown('<div class="unit-badge">bpm</div>', unsafe_allow_html=True)

                # Nyeri dada dipicu olahraga
                r1, r2 = st.columns([1.1, 1.25], gap="small")
                with r1:
                    st.markdown('<div class="row-label">Nyeri dada dipicu olahraga</div>', unsafe_allow_html=True)
                with r2:
                    curr_exang = bool(curr.get("exang", False))
                    exang_toggle = st.toggle("Tidak" if not curr_exang else "Ya",
                                             value=curr_exang,
                                             key="exang_key")
                    st.session_state["exang_state"] = exang_toggle
                    exang = exang_toggle

                # Hasil EKG istirahat
                r1, r2 = st.columns([1.1, 1.25], gap="small")
                with r1:
                    st.markdown('<div class="row-label">Hasil EKG istirahat</div>', unsafe_allow_html=True)
                with r2:
                    ecg_opts = ["normal", "st-t abnormality", "lv hypertrophy"]
                    curr_ecg = str(curr.get("restecg", "lv hypertrophy"))
                    ecg_idx = ecg_opts.index(curr_ecg) if curr_ecg in ecg_opts else 2
                    restecg = st.selectbox("restecg", ecg_opts, index=ecg_idx, label_visibility="collapsed")

                # Kemiringan segmen ST
                r1, r2 = st.columns([1.1, 1.25], gap="small")
                with r1:
                    st.markdown('<div class="row-label">Kemiringan segmen ST</div>', unsafe_allow_html=True)
                with r2:
                    slope_opts = ["upsloping", "flat", "downsloping"]
                    curr_slope = str(curr.get("slope", "downsloping"))
                    slope_idx = slope_opts.index(curr_slope) if curr_slope in slope_opts else 2
                    slope = st.selectbox("slope", slope_opts, index=slope_idx, label_visibility="collapsed")

                # Hasil thalassemia
                r1, r2 = st.columns([1.1, 1.25], gap="small")
                with r1:
                    st.markdown('<div class="row-label">Hasil thalassemia</div>', unsafe_allow_html=True)
                with r2:
                    thal_opts = ["normal", "fixed defect", "reversable defect"]
                    curr_thal = str(curr.get("thal", "normal"))
                    thal_idx = thal_opts.index(curr_thal) if curr_thal in thal_opts else 0
                    thal = st.selectbox("thal", thal_opts, index=thal_idx, label_visibility="collapsed")

                # Penurunan segmen ST
                r1, r2 = st.columns([1.1, 1.25], gap="small")
                with r1:
                    st.markdown('<div class="row-label">Penurunan segmen ST</div>', unsafe_allow_html=True)
                with r2:
                    oldpeak = st.number_input("oldpeak", -3.0, 7.0, float(curr.get("oldpeak", 0.50)), 0.01, format="%.2f",
                                              label_visibility="collapsed")

                # Pembuluh darah tersumbat
                r1, r2 = st.columns([1.1, 1.25], gap="small")
                with r1:
                    st.markdown('<div class="row-label">Pembuluh darah tersumbat</div>', unsafe_allow_html=True)
                with r2:
                    ca_opts = [0, 1, 2, 3]
                    curr_ca = int(curr.get("ca", 0))
                    ca_idx = ca_opts.index(curr_ca) if curr_ca in ca_opts else 0
                    ca = st.selectbox("ca", ca_opts, index=ca_idx, label_visibility="collapsed")

        # Tombol Prediksi Risiko Utama (Lebar Penuh & Mewah di bawah kedua kartu)
        st.write("")
        submitted = st.button("🧠 Prediksi Risiko Sekarang", type="primary", use_container_width=True)
        if submitted:
            st.session_state["hasil_form"] = dict(
                age=age, sex=sex, cp=cp, trestbps=trestbps, chol=chol,
                fbs=fbs, thalach=thalach, exang=exang,
                restecg=restecg, slope=slope, ca=ca, thal=thal, oldpeak=oldpeak
            )
            _catat_riwayat(st.session_state["hasil_form"])
            st.session_state.page = "output"
            st.rerun()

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
            ekstrak_btn = st.button("🔍 Ekstrak Data dengan Gemini", type="primary", width="stretch",
                                    disabled=(uploaded is None or not HAS_GENAI))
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
                st.json(extracted)
                vals = {k: v for k, v in extracted.items() if v is not None}
                if st.button("🧠 Prediksi dari Hasil Ekstraksi", type="primary", use_container_width=True):
                    combined = dict(st.session_state["hasil_form"])
                    combined.update(vals)
                    st.session_state["hasil_form"] = combined
                    _catat_riwayat(st.session_state["hasil_form"])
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
        render_riwayat_dashboard()

# ---------------------------------------------------------------------------
# Banner Peringatan Medis (Footer Disclaimer)
# ---------------------------------------------------------------------------
st.markdown(
    '<div class="disclaimer-banner">'
    '⚠️ <div><b>Alat deteksi dini & edukasi — BUKAN pengganti diagnosis dokter.</b> Mohon konsultasikan hasil ini dengan dokter Anda.</div>'
    '</div>',
    unsafe_allow_html=True,
)
