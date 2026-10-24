# Rancangan Lengkap Proyek Data Sains: Sistem Cerdas Prediksi & Rekomendasi Risiko Penyakit Jantung

## 1. Deskripsi Umum Proyek
Proyek ini adalah pengembangan sistem *Health-Tech* berbasis web yang menggabungkan dua lapisan Kecerdasan Buatan (AI):
1. **Predictive AI (Machine Learning Lokal):** Untuk memproses data rekam medis tabular dan menghitung persentase probabilitas risiko penyakit jantung.
2. **Generative AI (Large Language Model):** Memanfaatkan fitur Multimodal untuk mengekstrak data dari dokumen lab (gambar/PDF) dan memberikan rekomendasi gaya hidup sehat secara personal tanpa melanggar etika medis.

## 2. Spesifikasi Teknologi & Lingkungan Pengembangan (Tech Stack)

### A. Bahasa Pemrograman
*   **Python:** Versi 3.10.x atau 3.11.x (Direkomendasikan untuk stabilitas *library* ML modern dan Streamlit).

### B. Daftar Library & Versi (requirements.txt)
*   **Pengolahan Data & Komputasi:**
    *   `pandas` (v2.1.x) - Manipulasi dataset (CSV).
    *   `numpy` (v1.26.x) - Operasi matriks dan array numerik.
*   **Machine Learning & Pemodelan:**
    *   `scikit-learn` (v1.3.x) - Algoritma Random Forest, Logistic Regression, pra-pemrosesan (StandardScaler), dan metrik evaluasi.
    *   `xgboost` (v2.0.x) - Algoritma *Gradient Boosting* performa tinggi (opsional sebagai pembanding).
    *   `joblib` (v1.3.x) - Menyimpan dan memuat model `.pkl`.
*   **Visualisasi (Tahap Eksplorasi di Jupyter Notebook):**
    *   `matplotlib` (v3.8.x)
    *   `seaborn` (v0.13.x)
*   **Pengembangan Web Antarmuka (Frontend/Backend):**
    *   `streamlit` (v1.30.x atau terbaru) - Kerangka kerja aplikasi web interaktif.
*   **Integrasi Generative AI:**
    *   `google-generativeai` (v0.3.x atau terbaru) - SDK resmi untuk mengakses Google Gemini API (Multimodal dan Text).

## 3. Arsitektur Data
1.  **Data Latih (Training Data):** 
    *   **Sumber:** *Heart Disease Dataset* dari UCI Machine Learning Repository (Diunduh via Kaggle).
    *   **Format:** `.csv`
    *   **Fitur Utama:** `age`, `sex`, `cp` (chest pain), `trestbps` (tensi istirahat), `chol` (kolesterol), `fbs` (gula darah puasa), `thalach` (detak jantung maksimal), `target` (label diagnosis).
2.  **Pangkalan Pengetahuan (Knowledge Base):**
    *   **Sumber:** Rangkuman teks pedoman pencegahan kardiovaskular dari Kementerian Kesehatan RI atau WHO.
    *   **Format:** Teks statis di dalam sistem (`.txt` atau *string* variabel Python) yang disuntikkan ke instruksi Gemini.

## 4. Alur Kerja Sistem Terintegrasi
1.  **Input (Pasien/Pengguna):** Pengguna mengunggah gambar hasil tes lab/rekam medis (JPG/PDF) ke sistem web Streamlit.
2.  **Ekstraksi Data (Gemini Multimodal):** Gemini membaca gambar dokumen medis dan mengekstrak nilai metrik pasien (umur, tensi, kolesterol) menjadi angka terstruktur, menghemat waktu input manual.
3.  **Kalkulasi Prediksi (Scikit-Learn/XGBoost):** Angka hasil ekstraksi dikirim ke model `.pkl` lokal. Model melakukan kalkulasi dan mengeluarkan probabilitas (misal: Risiko 75%).
4.  **Logika Penyaringan (Python Logic):** 
    *   Jika probabilitas rendah (0-40%): Sistem mengeluarkan pesan aman.
    *   Jika probabilitas tinggi (>40%): Data lab, persentase risiko, dan panduan Kemenkes dirakit menjadi *Prompt* khusus.
5.  **Generasi Rekomendasi (Gemini Text):** *Prompt* dikirim ke Gemini. Gemini menyusun saran diet, olahraga, dan peringatan darurat yang dipersonalisasi.
6.  **Output Tampilan:** Streamlit menampilkan hasil rangkuman angka, grafik risiko, dan teks narasi saran kesehatan.

## 5. Protokol Etika Medis (System Prompt Guardrails)
Untuk mencegah AI berhalusinasi atau memberikan diagnosis ilegal, *prompt* di bawah ini ditanam di sistem backend (tidak terlihat oleh pasien):

```text
Kamu adalah asisten kesehatan virtual cerdas yang berfokus pada pencegahan penyakit jantung. Peranmu adalah memberikan edukasi dan dukungan moral, BUKAN sebagai dokter.

Berikut adalah data pasien saat ini:
- Hasil Ekstraksi Lab: {data_lab_pasien}
- Prediksi Risiko Penyakit Jantung dari Sistem: {persentase_risiko}%
- Panduan Kesehatan: {panduan_kemenkes}

TUGASMU:
1. Berikan analisis singkat tentang angka lab pasien dengan bahasa yang menenangkan, berempati, dan awam.
2. Berikan rekomendasi langkah pencegahan yang FOKUS HANYA pada gaya hidup sehat berdasarkan panduan yang diberikan.
3. ATURAN MUTLAK: Kamu DILARANG KERAS meresepkan obat, menyebutkan nama obat, atau memberikan diagnosis medis pasti.
4. Jika persentase risiko di atas 70%, sarankan dengan lembut agar pasien segera menjadwalkan konsultasi dengan dokter spesialis.
5. Selalu tutup dengan disclaimer: "Catatan: Analisis ini dihasilkan oleh AI untuk deteksi dini dan edukasi, bukan pengganti diagnosis medis. Mohon konsultasikan hasil ini dengan dokter Anda."
```

## 6. Struktur Direktori Proyek (Folder Architecture)
Saat Anda mulai mengoding, buatlah struktur folder seperti berikut di dalam laptop/komputer Anda:

```text
proyek_penyakit_jantung/
│
├── data/                       # Folder untuk menyimpan dataset mentah
│   └── heart_disease.csv       # Dataset dari Kaggle
│
├── notebooks/                  # Folder untuk eksperimen awal (CRISP-DM tahap 1-5)
│   └── 01_data_exploration_and_training.ipynb  # File Jupyter untuk EDA dan melatih model
│
├── models/                     # Folder untuk menyimpan model yang sudah dilatih
│   ├── scaler.pkl              # File untuk menstandarisasi skala data
│   └── random_forest_model.pkl # "Otak" utama machine learning
│
├── app.py                      # File UTAMA aplikasi web Streamlit (Backend & Frontend)
│
├── requirements.txt            # Daftar library dan versi yang digunakan
│
├── knowledge_base.txt          # Teks panduan Kemenkes RI untuk dibaca Gemini
│
└── .env                        # File rahasia untuk menyimpan API_KEY Gemini (JANGAN DI-UPLOAD KE GITHUB)
```

## 7. Metodologi Pengerjaan (CRISP-DM)
1.  **Business Understanding:** Menentukan tujuan mengurangi angka *False Negative* dan merumuskan batasan etika AI.
2.  **Data Understanding:** Melakukan EDA (*Exploratory Data Analysis*) pada `heart_disease.csv`.
3.  **Data Preparation:** Menangani *missing values*, menyamakan skala metrik dengan `StandardScaler`.
4.  **Modeling:** Membandingkan *Random Forest* dan *Logistic Regression*.
5.  **Evaluation:** Memilih model terbaik berdasarkan metrik *Recall* dan *ROC-AUC*.
6.  **Deployment:** Merangkai file `app.py` menggunakan Streamlit dan menghubungkan API `google-generativeai`. Meng-*hosting* kode ke Streamlit Community Cloud agar bisa diakses secara publik.