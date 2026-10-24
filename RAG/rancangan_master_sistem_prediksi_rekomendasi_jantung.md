# Master Blueprint Rancangan Sistem: Prediksi & Rekomendasi Risiko Penyakit Jantung Berbasis ML, RAG (ChromaDB), dan Gemini AI

Dokumen ini merupakan panduan arsitektur dan teknis lengkap untuk membangun sistem pendukung keputusan kesehatan (*Health-Tech*) terintegrasi.

---

## 1. Arsitektur & Konsep Utama Sistem

Aplikasi ini menggabungkan 4 pilar teknologi utama:

1. **Autentikasi Pengguna (Google OAuth 2.0):** Sistem masuk satu pintu (SSO) yang aman dan praktis untuk mengidentifikasi pasien.
2. **Predictive Machine Learning (Model Lokal `.pkl`):** Menggunakan algoritma *Supervised Learning* (Random Forest/XGBoost) yang dilatih pada dataset tabular medis untuk menghitung persentase probabilitas risiko kardiovaskular.
3. **Retrieval-Augmented Generation (RAG via ChromaDB):** Basis data vektor lokal yang menyimpan dokumen *Knowledge Base* (`knowledge_base.md`) untuk memfilter dan mengambil rekomendasi pencegahan medis yang paling presisi sesuai indikator lab pasien.
4. **Generative & Multimodal AI (Google Gemini 2.5 Pro):** Bertugas mengekstrak angka medis dari foto/PDF rekam medis pasien (*Multimodal*) dan meracik narasi saran gaya hidup sehat yang ramah berdasarkan konteks RAG.

---

## 2. Spesifikasi Lingkungan & Dependency (`requirements.txt`)

* **Bahasa Pemrograman:** Python `3.10.x` atau `3.11.x`

### Isi File `requirements.txt`:
```text
pandas>=2.1.0
numpy>=1.26.0
scikit-learn>=1.3.0
xgboost>=2.0.0
joblib>=1.3.0
streamlit>=1.30.0
chromadb>=0.4.22
google-generativeai>=0.3.2
httpx-oauth>=0.13.0
python-dotenv>=1.0.0
```

---

## 3. Struktur Direktori Proyek

```text
proyek_jantung_rag/
│
├── .env                        # File rahasia berisi API Key dan Client Credentials
├── requirements.txt            # Daftar library Python
├── knowledge_base.md           # Pangkalan pengetahuan medis dasar
│
├── dataset/
│   └── heart_disease.csv       # Dataset pelatihan ML (920+ data)
│
├── chroma_db/                  # Direktori penyimpanan vektor ChromaDB (Otomatis dibuat)
│
├── models/
│   ├── scaler.pkl              # Normalisasi fitur
│   └── model_jantung.pkl       # Otak komputasi ML
│
├── src/
│   ├── ingest_rag.py           # Script membuat embedding vektor ke ChromaDB
│   ├── train_model.py          # Script melatih & menyimpan model ML
│   └── rag_engine.py           # Logic pencarian konteks & integrasi Gemini API
│
└── app.py                      # Aplikasi web utama (Streamlit Frontend + OAuth + Dashboard)
```

---

## 4. Alur Kerja Sistem Terintegrasi (End-to-End Workflow)

1. **Autentikasi (Auth Layer):** Pengguna masuk via akun Google -> Token diverifikasi -> Profil (Nama & Email) disimpan di `st.session_state`.
2. **Input Data Pasien (Data Acquisition):**
   * *Opsi A:* Pasien mengetik parameter medis manual (Tensi, Kolesterol, Gula Darah, dll).
   * *Opsi B:* Pasien mengunggah foto/PDF hasil lab -> Gemini Multimodal mengekstrak angka parameter secara otomatis.
3. **Kalkulasi Prediksi Risiko (ML Layer):**
   * Angka parameter dikirim ke `scaler.pkl` & `model_jantung.pkl`.
   * Model mengembalikan **Persentase Probabilitas Risiko** (misal: `72%`).
4. **Pengambilan Konteks Vektor (RAG Layer):**
   * Parameter pasien yang bermasalah (misal: Kolesterol 250 mg/dL) diubah menjadi pencarian vektor di **ChromaDB**.
   * ChromaDB mengembalikan paragraf panduan nutrisi/gaya hidup yang paling relevan dari `knowledge_base.md`.
5. **Penyusunan Saran (LLM Generation Layer):**
   * Gemini menerima paket: `[Data Lab] + [Persentase Risiko ML] + [Konteks dari ChromaDB] + [System Prompt Guardrails]`.
   * Gemini menyusun rekomendasi personal tanpa menyebutkan nama obat.
6. **Visualisasi Output:** Streamlit menampilkan indikator warna risiko, grafik persentase, serta rekomendasi gaya hidup yang rapi.

---

## 5. Implementasi Kode Sumber (Step-by-Step)

### Step 1: Konfigurasi File Rahasia (`.env`)
```env
GEMINI_API_KEY=AIzaSy_xxxxxxxxxxxxxxxxx
GOOGLE_CLIENT_ID=xxxxxxxxxxxx.apps.googleusercontent.com
GOOGLE_CLIENT_SECRET=GOCSPX-xxxxxxxxxxxxx
REDIRECT_URI=http://localhost:8501/
```

### Step 2: Script Ingestion RAG (`src/ingest_rag.py`)
```python
import chromadb

def build_vector_db():
    client = chromadb.PersistentClient(path="./chroma_db")
    
    # Hapus koleksi lama jika ada agar data selalu segar
    try:
        client.delete_collection("jantung_kb")
    except:
        pass
        
    collection = client.get_or_create_collection(name="jantung_kb")

    # Baca file knowledge base
    with open("knowledge_base.md", "r", encoding="utf-8") as f:
        text = f.read()

    # Pemotongan sederhana berdasarkan paragraf/bagian
    chunks = [chunk.strip() for chunk in text.split("\n\n") if chunk.strip()]

    # Masukkan ke ChromaDB
    for i, chunk in enumerate(chunks):
        collection.add(
            documents=[chunk],
            ids=[f"doc_{i}"]
        )
    print(f"✅ Berhasil memproses {len(chunks)} dokumen ke dalam ChromaDB!")

if __name__ == "__main__":
    build_vector_db()
```

### Step 3: Script Pelatihan Model ML (`src/train_model.py`)
```python
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier

def train():
    df = pd.read_csv("dataset/heart_disease.csv")
    
    X = df.drop(columns=['target'])
    y = df['target']

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)

    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train_scaled, y_train)

    # Simpan Artefak
    joblib.dump(scaler, "models/scaler.pkl")
    joblib.dump(model, "models/model_jantung.pkl")
    print("✅ Model ML dan Scaler berhasil dilatih dan disimpan!")

if __name__ == "__main__":
    train()
```

### Step 4: Mesin Pencari RAG & Integrasi LLM (`src/rag_engine.py`)
```python
import chromadb
import google.generativeai as genai
import os
from dotenv import load_dotenv

load_dotenv()
genai.configure(api_key=os.getenv("GEMINI_API_KEY"))

def get_rag_recommendation(data_pasien: dict, probabilitas_risiko: float) -> str:
    # 1. Query ChromaDB untuk mencari dokumen relevan
    client = chromadb.PersistentClient(path="./chroma_db")
    collection = client.get_collection("jantung_kb")
    
    query_text = f"Tensi: {data_pasien.get('trestbps')}, Kolesterol: {data_pasien.get('chol')}, Gula Darah: {data_pasien.get('fbs')}"
    results = collection.query(query_texts=[query_text], n_results=3)
    
    context = "\n---\n".join(results['documents'][0])
    
    # 2. Susun System Prompt dengan Guardrails
    prompt = f"""
    Kamu adalah asisten edukasi kesehatan jantung virtual.

    DATA PASIEN:
    {data_pasien}

    PROBABILITAS RISIKO JANTUNG (Sistem ML): {probabilitas_risiko:.1f}%

    PANGKALAN PENGETAHUAN TERKAIT (RAG Context):
    {context}

    TUGAS DAN ATURAN MUTLAK:
    1. Analiis singkat angka lab pasien berdasarkan konteks yang diberikan.
    2. Berikan saran gaya hidup (diet, olahraga terukur, manajemen stres) secara spesifik.
    3. DILARANG KERAS meresepkan atau menyebutkan nama obat-obatan medis (seperti Statin, Aspirin, dll).
    4. Jika risiko > 70%, sarankan pasien untuk SEGERA ke dokter/IGD secara tenang.
    5. Selalu tutup dengan disclaimer:
       "Catatan: Analisis ini merupakan edukasi deteksi dini berbasis AI, bukan pengganti diagnosis medis resmi dokter."
    """

    model = genai.GenerativeModel("gemini-2.5-pro")
    response = model.generate_content(prompt)
    return response.text
```

---

## 6. Protokol Etika & Keamanan AI (Safety Guardrails)

1. **Aturan Non-Preskriptif:** Gemini dikunci melalui instruksi *System Prompt* agar tidak pernah mengeluarkan saran obat keras.
2. **Privasi Pengguna:** Data rekam medis pasien yang diunggah diproses secara memori sementara (*in-memory*) dan tidak disimpan permanen di server luar.
3. **Medical Disclaimer:** Setiap output AI diwajibkan menyertakan penolakan tanggung jawab medis yang mengarahkan pasien ke dokter spesialis untuk verifikasi klinis.

---

## 7. Tahapan Pengujian & Peluncuran (Deployment Plan)

1. **Pengujian Lokal:**
   * Jalankan `python src/ingest_rag.py` untuk menginisialisasi vektor database.
   * Jalankan `python src/train_model.py` untuk menggenerasi file `.pkl`.
   * Jalankan `streamlit run app.py` untuk menguji alur login, input lab, dan respon AI.
2. **Deployment Hosting:**
   * Gunakan **Streamlit Community Cloud** atau **Hugging Face Spaces** (Gratis).
   * Daftarkan URL hosting publik ke **Google Cloud Console OAuth Redirect URIs**.
   * Masukkan isi file `.env` ke bagian *Secrets Manager* di platform hosting.