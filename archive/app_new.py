# -*- coding: utf-8 -*-
"""Archived static UI prototype.

This file used HTML/JavaScript controls that could not submit values to the
Python prediction pipeline. The supported application is the repository-root
``app.py``. Keep this prototype only as a visual reference; do not use it with
patient data.
"""
import io
import json
import os

import joblib
import numpy as np
import pandas as pd
import streamlit as st

# ---------------------------------------------------------------------------
# Konfigurasi dasar & secret
# ---------------------------------------------------------------------------
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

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

st.set_page_config(
    page_title="Sistem Cerdas Prediksi Risiko Penyakit Jantung",
    page_icon="❤️",
    layout="wide",
    initial_sidebar_state="collapsed",
    menu_items={"About": "Sistem Cerdas Prediksi & Rekomendasi Risiko Penyakit Jantung"},
)

# ---------------------------------------------------------------------------
# Custom CSS
# ---------------------------------------------------------------------------
st.markdown("""
<style>
* {
  margin: 0;
  padding: 0;
  box-sizing: border-box;
}

html, body, [class*="css"] {
  font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif;
}

.stApp {
  background: #f5f6f8;
}

.main .block-container {
  max-width: 1600px;
  padding-top: 20px;
  padding-bottom: 40px;
}

/* ===== Header ===== */
.header-wrapper {
  background: white;
  border-bottom: 1px solid #e3e8f0;
  padding: 16px 0;
  margin-bottom: 24px;
}

.header-container {
  max-width: 1600px;
  margin: 0 auto;
  padding: 0 24px;
  display: flex;
  justify-content: space-between;
  align-items: center;
}

.header-left {
  display: flex;
  gap: 16px;
  align-items: center;
  flex: 1;
}

.header-icon {
  font-size: 2rem;
  line-height: 1;
}

.header-text h1 {
  margin: 0;
  font-size: 1.1rem;
  font-weight: 800;
  color: #0a0e27;
  line-height: 1.3;
}

.header-text p {
  margin: 4px 0 0;
  font-size: 0.8rem;
  color: #8b92a3;
  font-weight: 500;
}

.header-tabs {
  display: flex;
  gap: 32px;
  align-items: center;
}

.header-tab {
  background: none;
  border: none;
  padding: 8px 0;
  font-size: 0.9rem;
  font-weight: 500;
  color: #8b92a3;
  cursor: pointer;
  border-bottom: 2px solid transparent;
  transition: all 0.2s ease;
}

.header-tab.active {
  color: #0066cc;
  border-bottom-color: #0066cc;
}

.header-tab:hover {
  color: #0066cc;
}

/* ===== Main Layout ===== */
.main-grid {
  display: grid;
  grid-template-columns: 1fr 1fr 1fr;
  gap: 20px;
  max-width: 1600px;
  margin: 0 auto;
  padding: 0 24px;
}

.card {
  background: white;
  border-radius: 12px;
  border: 1px solid #e8ecf1;
  box-shadow: 0 2px 8px rgba(10, 14, 39, 0.08);
  padding: 20px;
  overflow: hidden;
}

.card-title {
  display: flex;
  align-items: center;
  gap: 10px;
  margin-bottom: 16px;
  font-weight: 700;
  font-size: 0.95rem;
  color: #0a0e27;
  border-bottom: 2px solid #f0f3f8;
  padding-bottom: 12px;
}

.card-title-icon {
  font-size: 1.2rem;
}

/* ===== Form Styles ===== */
.form-section {
  margin-bottom: 14px;
}

.form-section-title {
  font-size: 0.75rem;
  font-weight: 700;
  color: #0a0e27;
  text-transform: uppercase;
  letter-spacing: 0.5px;
  margin-bottom: 10px;
}

.form-row {
  display: grid;
  grid-template-columns: 1fr 1fr;
  gap: 12px;
  margin-bottom: 14px;
}

.form-group {
  display: flex;
  flex-direction: column;
}

.form-label {
  font-size: 0.75rem;
  font-weight: 600;
  color: #6b7584;
  margin-bottom: 4px;
  text-transform: uppercase;
  letter-spacing: 0.4px;
}

.form-input,
.form-select {
  padding: 8px 10px;
  border: 1px solid #d5dce5;
  border-radius: 8px;
  font-size: 0.9rem;
  background: white;
  color: #1c2434;
  font-family: inherit;
}

.form-input:focus,
.form-select:focus {
  outline: none;
  border-color: #0066cc;
  box-shadow: 0 0 0 3px rgba(0, 102, 204, 0.1);
}

.input-with-unit {
  display: grid;
  grid-template-columns: 1fr auto;
  gap: 6px;
  align-items: end;
}

.input-unit {
  font-size: 0.75rem;
  font-weight: 600;
  color: #6b7584;
  padding: 8px 8px;
  background: #f5f6f8;
  border-radius: 6px;
}

.gender-group {
  display: grid;
  grid-template-columns: 1fr 1fr;
  gap: 8px;
  margin-top: 4px;
}

.gender-btn {
  padding: 8px 12px;
  border: 1px solid #d5dce5;
  border-radius: 8px;
  background: white;
  cursor: pointer;
  font-size: 0.85rem;
  font-weight: 600;
  color: #1c2434;
  transition: all 0.2s ease;
  text-align: center;
}

.gender-btn.active {
  background: #0066cc;
  color: white;
  border-color: #0066cc;
}

.gender-btn:hover:not(.active) {
  border-color: #0066cc;
  background: #f5f6f8;
}

.num-input-group {
  display: grid;
  grid-template-columns: 1fr auto auto;
  gap: 6px;
  align-items: center;
}

.num-btn {
  background: #f5f6f8;
  border: 1px solid #d5dce5;
  border-radius: 6px;
  width: 32px;
  height: 32px;
  cursor: pointer;
  font-size: 1rem;
  transition: all 0.2s ease;
  display: flex;
  align-items: center;
  justify-content: center;
}

.num-btn:hover {
  background: #e8ecf1;
  border-color: #b8c1cf;
}

.toggle-group {
  display: flex;
  align-items: center;
  gap: 10px;
  margin-top: 4px;
}

.toggle-switch {
  position: relative;
  width: 50px;
  height: 26px;
  background: #d5dce5;
  border-radius: 13px;
  cursor: pointer;
  transition: background 0.3s ease;
}

.toggle-switch.active {
  background: #0066cc;
}

.toggle-circle {
  position: absolute;
  width: 22px;
  height: 22px;
  background: white;
  border-radius: 11px;
  top: 2px;
  left: 2px;
  transition: left 0.3s ease;
}

.toggle-switch.active .toggle-circle {
  left: 26px;
}

/* ===== Hasil Prediksi ===== */
.gauge-section {
  text-align: center;
  margin: 20px 0;
}

.gauge {
  width: 160px;
  height: 110px;
  margin: 0 auto 16px;
  position: relative;
}

.gauge-value {
  position: absolute;
  top: 50%;
  left: 50%;
  transform: translate(-50%, -50%);
  font-size: 2.2rem;
  font-weight: 800;
  line-height: 1;
}

.gauge-label {
  font-size: 0.7rem;
  font-weight: 800;
  text-transform: uppercase;
  letter-spacing: 0.8px;
}

.gauge-green {
  color: #16a34a;
}

.gauge-orange {
  color: #f46036;
}

.gauge-red {
  color: #d7263c;
}

.gauge-description {
  background: #f0fdf4;
  border-left: 4px solid #16a34a;
  padding: 12px 14px;
  border-radius: 6px;
  font-size: 0.85rem;
  color: #166534;
  line-height: 1.5;
  text-align: left;
}

/* ===== Rekomendasi ===== */
.recommendation-item {
  display: grid;
  grid-template-columns: 40px 1fr;
  gap: 12px;
  padding: 12px 14px;
  background: #f9fafb;
  border-radius: 10px;
  border: 1px solid #e8ecf1;
  margin-bottom: 10px;
}

.recommendation-icon {
  width: 40px;
  height: 40px;
  display: flex;
  align-items: center;
  justify-content: center;
  background: #f0fdf4;
  border-radius: 8px;
  font-size: 1.3rem;
  flex-shrink: 0;
}

.recommendation-content h4 {
  margin: 0 0 2px 0;
  font-size: 0.85rem;
  font-weight: 700;
  color: #0a0e27;
}

.recommendation-content p {
  margin: 0;
  font-size: 0.8rem;
  color: #6b7584;
  line-height: 1.4;
}

/* ===== Button ===== */
.btn-predict {
  width: 100%;
  padding: 14px;
  background: linear-gradient(135deg, #1a1a3e 0%, #2d2d5f 100%);
  color: white;
  border: none;
  border-radius: 10px;
  font-weight: 700;
  font-size: 0.95rem;
  cursor: pointer;
  margin-top: 14px;
  transition: all 0.3s ease;
  box-shadow: 0 4px 12px rgba(26, 26, 62, 0.3);
  display: flex;
  align-items: center;
  justify-content: center;
  gap: 8px;
}

.btn-predict:hover {
  transform: translateY(-2px);
  box-shadow: 0 6px 16px rgba(26, 26, 62, 0.4);
}

/* ===== Alert ===== */
.alert-banner {
  background: #fef3c7;
  border: 1px solid #fcd34d;
  border-left: 4px solid #f59e0b;
  border-radius: 8px;
  padding: 12px 14px;
  display: flex;
  gap: 10px;
  font-size: 0.85rem;
  color: #92400e;
  line-height: 1.5;
  margin-top: 20px;
}

.alert-icon {
  flex-shrink: 0;
}

/* ===== Responsive ===== */
@media (max-width: 1200px) {
  .main-grid {
    grid-template-columns: 1fr 1fr;
  }
}

@media (max-width: 768px) {
  .main-grid {
    grid-template-columns: 1fr;
  }
  
  .header-container {
    flex-direction: column;
    align-items: flex-start;
  }
  
  .header-tabs {
    width: 100%;
    gap: 12px;
  }
  
  .form-row {
    grid-template-columns: 1fr;
  }
  
  .gender-group {
    grid-template-columns: 1fr 1fr;
  }
}

/* ===== Streamlit Override ===== */
#MainMenu {display: none;}
footer {display: none;}
[data-testid="stToolbar"] {display: none;}
[data-testid="stHeader"] {background: transparent; padding: 0;}

</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Loader artefak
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
# Predictive AI
# ---------------------------------------------------------------------------
import sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "scripts"))
from preprocessing import ALL_FEATURES, prepare_input


def hitung_risiko(values: dict) -> float:
    X = prepare_input(values)
    return float(MODEL.predict_proba(X)[0, 1])


# ---------------------------------------------------------------------------
# Generative AI (Gemini)
# ---------------------------------------------------------------------------
def gemini_rekomendasi(data_lab: dict, persentase: float) -> str:
    """Rekomendasi dari Gemini atau fallback lokal."""
    p, saran = [], []
    chol = data_lab.get("chol")
    tb = data_lab.get("trestbps")
    fbs = data_lab.get("fbs")
    thalach = data_lab.get("thalach")
    
    if chol and float(chol) > 200:
        saran.append("Kolesterol Anda di atas normal (>200 mg/dL) — kurangi gorengan, jeroan, "
                    "dan santan kental; perbanyak serat.")
    if tb and float(tb) >= 140:
        saran.append("Tekanan darah Anda tinggi (≥140 mmHg) — batasi garam maksimal 1 sendok "
                    "teh/hari dan kelola stres.")
    if fbs in (True, 1, "1"):
        saran.append("Gula darah puasa tinggi — batasi gula maksimal 4 sendok makan/hari.")
    if thalach and data_lab.get("age"):
        try:
            maks = 220 - int(data_lab["age"])
            if float(thalach) < 0.85 * maks:
                saran.append("Kapasitas latihan jantung rendah — mulai jalan cepat 30 menit sehari "
                            "(target 150 menit/minggu).")
        except (TypeError, ValueError):
            pass
    
    if not saran:
        saran.append("Angka-angka lab Anda umumnya dalam rentang wajar. Pertahankan pola hidup sehat!")
    
    return "\n".join(["• " + s for s in saran])


# ---------------------------------------------------------------------------
# Main UI
# ---------------------------------------------------------------------------

if MODEL is None:
    st.error("Model belum ditemukan. Jalankan: python scripts/train_model.py")
    st.stop()

# Header
st.markdown("""
<div class="header-wrapper">
    <div class="header-container">
        <div class="header-left">
            <div class="header-icon">❤️🩺</div>
            <div class="header-text">
                <h1>Sistem Cerdas Prediksi Risiko Penyakit Jantung</h1>
                <p>Predictive AI × Generative AI 🔮</p>
            </div>
        </div>
        <div class="header-tabs">
            <button class="header-tab active">📋 Input Manual</button>
            <button class="header-tab">🖼️ Upload Lab (AI)</button>
            <button class="header-tab">📊 Model & EDA</button>
        </div>
    </div>
</div>
""", unsafe_allow_html=True)

# Main Layout - 3 Columns
col1, col2, col3 = st.columns(3, gap="medium")

# ========== KOLOM 1: DATA DASAR & LABORATORIUM ==========
with col1:
    st.markdown("""
    <div class="card">
        <div class="card-title">
            <span class="card-title-icon">👤</span>
            <span>Data Dasar & Laboratorium</span>
        </div>
    """, unsafe_allow_html=True)
    
    # Usia dan Jenis Kelamin
    st.markdown("""
    <div class="form-section">
        <div class="form-row">
            <div class="form-group">
                <label class="form-label">Usia</label>
                <input type="number" class="form-input" id="age" min="20" max="90" value="58">
            </div>
            <div class="form-group">
                <label class="form-label">Jenis Kelamin</label>
                <div class="gender-group">
                    <button class="gender-btn active" onclick="selectGender('Male')">👨 Pria</button>
                    <button class="gender-btn" onclick="selectGender('Female')">👩 Wanita</button>
                </div>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)
    
    # Tekanan Darah
    st.markdown("""
    <div class="form-section">
        <label class="form-label">Tekanan Darah Istirahat</label>
        <div class="input-with-unit">
            <input type="number" class="form-input" id="trestbps" min="80" max="220" value="130">
            <span class="input-unit">mmHg</span>
        </div>
    </div>
    """, unsafe_allow_html=True)
    
    # Kolesterol
    st.markdown("""
    <div class="form-section">
        <label class="form-label">Kolesterol Total</label>
        <div class="input-with-unit">
            <input type="number" class="form-input" id="chol" min="100" max="650" value="220">
            <span class="input-unit">mg/dL</span>
        </div>
    </div>
    """, unsafe_allow_html=True)
    
    # Gula Darah Toggle
    st.markdown("""
    <div class="form-section">
        <label class="form-label">Gula Darah > 120 mg/dL</label>
        <div class="toggle-group">
            <div class="toggle-switch" id="fbsToggle" onclick="toggleFBS()">
                <div class="toggle-circle"></div>
            </div>
            <span id="fbsLabel">Tidak</span>
        </div>
    </div>
    </div>
    """, unsafe_allow_html=True)

# ========== KOLOM 2: PEMERIKSAAN JANTUNG ==========
with col2:
    st.markdown("""
    <div class="card">
        <div class="card-title">
            <span class="card-title-icon">❤️</span>
            <span>Pemeriksaan Jantung</span>
        </div>
    """, unsafe_allow_html=True)
    
    # Tipe Nyeri Dada
    st.markdown("""
    <div class="form-section">
        <label class="form-label">Tipe Nyeri Dada</label>
        <select class="form-select" id="cp">
            <option value="asymptomatic">Asimptomatik (tanpa nyeri)</option>
            <option value="typical angina">Typical angina</option>
            <option value="atypical angina">Atypical angina</option>
            <option value="non-anginal">Non-anginal</option>
        </select>
    </div>
    """, unsafe_allow_html=True)
    
    # Detak Jantung
    st.markdown("""
    <div class="form-section">
        <label class="form-label">Detak Jantung Maksimal</label>
        <div class="input-with-unit">
            <input type="number" class="form-input" id="thalach" min="60" max="210" value="140">
            <span class="input-unit">bpm</span>
        </div>
    </div>
    """, unsafe_allow_html=True)
    
    # Nyeri Dada saat Olahraga
    st.markdown("""
    <div class="form-section">
        <label class="form-label">Nyeri Dada Dipicu Olahraga</label>
        <div class="toggle-group">
            <div class="toggle-switch" id="exangToggle" onclick="toggleExang()">
                <div class="toggle-circle"></div>
            </div>
            <span id="exangLabel">Tidak</span>
        </div>
    </div>
    """, unsafe_allow_html=True)
    
    # Hasil EKG
    st.markdown("""
    <div class="form-section">
        <label class="form-label">Hasil EKG Istirahat</label>
        <select class="form-select" id="restecg">
            <option value="normal">normal</option>
            <option value="st-t abnormality">st-t abnormality</option>
            <option value="lv hypertrophy">lv hypertrophy</option>
        </select>
    </div>
    """, unsafe_allow_html=True)
    
    # Kemiringan Segmen ST
    st.markdown("""
    <div class="form-section">
        <label class="form-label">Kemiringan Segmen ST</label>
        <select class="form-select" id="slope">
            <option value="upsloping">upsloping</option>
            <option value="flat">flat</option>
            <option value="downsloping">downsloping</option>
        </select>
    </div>
    """, unsafe_allow_html=True)
    
    # Penurunan Segmen ST
    st.markdown("""
    <div class="form-section">
        <label class="form-label">Penurunan Segmen ST</label>
        <div class="input-with-unit">
            <input type="number" class="form-input" id="oldpeak" min="-3" max="7" step="0.1" value="0.5">
            <span class="input-unit">mm</span>
        </div>
    </div>
    """, unsafe_allow_html=True)
    
    # Jumlah Pembuluh Darah
    st.markdown("""
    <div class="form-section">
        <label class="form-label">Jumlah Pembuluh Darah Tersumbat</label>
        <select class="form-select" id="ca">
            <option value="0">0</option>
            <option value="1">1</option>
            <option value="2">2</option>
            <option value="3">3</option>
        </select>
    </div>
    """, unsafe_allow_html=True)
    
    # Hasil Thalassemia
    st.markdown("""
    <div class="form-section">
        <label class="form-label">Hasil Thalassemia</label>
        <select class="form-select" id="thal">
            <option value="normal">normal</option>
            <option value="fixed defect">fixed defect</option>
            <option value="reversable defect">reversable defect</option>
        </select>
    </div>
    </div>
    """, unsafe_allow_html=True)

# ========== KOLOM 3: HASIL PREDIKSI ==========
with col3:
    st.markdown("""
    <div class="card">
        <div class="card-title">
            <span class="card-title-icon">🧠</span>
            <span>Hasil Prediksi Predictive AI</span>
        </div>
        <div class="gauge-section">
            <div class="gauge">
                <svg viewBox="0 0 200 140" class="gauge-svg">
                    <path d="M 20 120 A 80 80 0 0 1 180 120" fill="none" stroke="#eceff4" stroke-width="12"/>
                    <path d="M 20 120 A 80 80 0 0 1 180 120" fill="none" stroke="#16a34a" stroke-width="12"
                          stroke-dasharray="251" stroke-dashoffset="0" id="gaugePath"/>
                </svg>
                <div class="gauge-value gauge-green" id="gaugeValue">32%</div>
            </div>
            <div class="gauge-label gauge-green" id="gaugeLabel">RISIKO RENDAH</div>
        </div>
        
        <div class="gauge-description" id="gaugeDescription">
            Kabar baik! Jantung Anda dalam kondisi aman (0-40%). Teruskan gaya hidup aktif dan sehat!
        </div>
        
        <button class="btn-predict" onclick="predictRisk()">
            💓 Prediksi Risiko Sekarang
        </button>
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown("""
    <div class="card" style="margin-top: 20px;">
        <div class="card-title">
            <span class="card-title-icon">🌱</span>
            <span>Rekomendasi Personal (Generative AI)</span>
        </div>
        <div id="recommendationContainer">
            <div class="recommendation-item">
                <div class="recommendation-icon">🥗</div>
                <div class="recommendation-content">
                    <h4>Kolesterol</h4>
                    <p>Kolesterol di atas normal (>200 mg/dL) — kurangi gorengan & jeroan, perbanyak serat.</p>
                </div>
            </div>
            <div class="recommendation-item">
                <div class="recommendation-icon">💪</div>
                <div class="recommendation-content">
                    <h4>Kebugaran</h4>
                    <p>Kapasitas latih jantung rendah — jalan cepat 30 menit/hari (target 150 menit/minggu).</p>
                </div>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)

# Alert Banner at bottom
st.markdown("""
<div class="alert-banner">
    <span class="alert-icon">⚠️</span>
    <div><b>Alat deteksi dini & edukasi — BUKAN pengganti diagnosis dokter.</b> Mohon konsultasikan hasil ini dengan dokter Anda.</div>
</div>
""", unsafe_allow_html=True)

# ===== JavaScript untuk Interaksi =====
st.markdown("""
<script>
let genderSelected = 'Male';
let fbsToggled = false;
let exangToggled = false;

function selectGender(gender) {
  genderSelected = gender;
  const btns = document.querySelectorAll('.gender-btn');
  btns.forEach(btn => {
    if (btn.textContent.includes(gender === 'Male' ? 'Pria' : 'Wanita')) {
      btn.classList.add('active');
    } else {
      btn.classList.remove('active');
    }
  });
}

function toggleFBS() {
  fbsToggled = !fbsToggled;
  const toggle = document.getElementById('fbsToggle');
  const label = document.getElementById('fbsLabel');
  if (fbsToggled) {
    toggle.classList.add('active');
    label.textContent = 'Ya';
  } else {
    toggle.classList.remove('active');
    label.textContent = 'Tidak';
  }
}

function toggleExang() {
  exangToggled = !exangToggled;
  const toggle = document.getElementById('exangToggle');
  const label = document.getElementById('exangLabel');
  if (exangToggled) {
    toggle.classList.add('active');
    label.textContent = 'Ya';
  } else {
    toggle.classList.remove('active');
    label.textContent = 'Tidak';
  }
}

function predictRisk() {
  console.log('Predicting risk...');
  // This will be handled by Streamlit callback
  alert('Prediksi akan diproses');
}
</script>
""", unsafe_allow_html=True)
