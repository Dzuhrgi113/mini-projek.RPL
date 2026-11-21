# Rencana Induk Pembenahan Sistem (Master Improvement Plan)

**Proyek:** Sistem Cerdas Prediksi Risiko Penyakit Jantung  
**Dokumen Versi:** 1.0.0  
**Fokus Utama:** Keamanan, Validasi AI, dan Keandalan Integrasi

---

## 1. Fitur Keamanan & Manajemen Pengguna (Prioritas Utama / P0)

### 1.1. Sistem Reset Kata Sandi & Proteksi Token
*   **Kondisi Saat Ini:** Fitur reset kata sandi menampilkan token/URL reset langsung pada layar antarmuka (UI) jika pengiriman email SMTP gagal.
*   **Tindakan Perbaikan:**
    *   **Hapus Token dari UI:** Jangan pernah mengembalikan variabel token ke antarmuka klien atau menyimpannya di `st.session_state` yang dapat diakses publik.
    *   **Penanganan Error SMTP:** Jika email gagal dikirim, tampilkan pesan generik (misal: "Gagal mengirim email, silakan coba lagi nanti") tanpa mengekspos token.
    *   **Rate Limiting:** Implementasikan pembatasan permintaan (contoh: maksimal 3 kali permintaan per jam per email) menggunakan cache atau basis data untuk mencegah serangan *brute-force* dan pengambilalihan akun.

### 1.2. Isolasi Data Riwayat Pasien (Multi-Tenant Access Control)
*   **Kondisi Saat Ini:** Modul riwayat pemeriksaan (`db_store.py`) memuat seluruh data dari SQLite tanpa memfilter identitas pengguna (`user_id`).
*   **Tindakan Perbaikan:**
    *   **Filter Kueri Basis Data:** Ubah semua kueri `SELECT` agar selalu menggunakan klausa `WHERE user_id = ?` berdasarkan sesi pengguna yang sedang login.
    *   **Batasi Mode Tamu:** Pastikan mode *Guest* tidak memiliki akses ke penyimpanan riwayat persisten atau data milik pengguna terdaftar.

### 1.3. Pembersihan Repositori & Kredensial
*   **Kondisi Saat Ini:** Kunci API, berkas akun (`users.json`), dan basis data (`history.db`) masih terekspos di dalam repositori.
*   **Tindakan Perbaikan:**
    *   **Implementasi `.gitignore`:** Buat berkas `.gitignore` yang secara eksplisit mengabaikan `.env`, `*.db`, `*.sqlite3`, `users.json`, dan direktori cache Python (`__pycache__/`).
    *   **Manajemen Rahasia:** Pindahkan semua *API Keys* (Gemini, Fonnte, dll.) dan kredensial SMTP ke berkas variabel lingkungan (`.env`).
    *   **Rotasi Kunci:** Segera rotasi/ganti kunci API yang sudah pernah terunggah (*commit*) ke repositori publik.

### 1.4. Modul Kebijakan Privasi & Anonimisasi Data AI
*   **Kondisi Saat Ini:** Pernyataan privasi di UI belum terintegrasi dengan alur persetujuan saat pengiriman data ke AI (Gemini) atau basis data lokal.
*   **Tindakan Perbaikan:**
    *   **Informed Consent:** Tambahkan *checkbox* wajib di UI ("Saya setuju data diproses untuk keperluan analisis...") sebelum tombol prediksi dapat ditekan.
    *   **Anonimisasi:** Lakukan *masking* atau penghapusan total pada Nama Lengkap, NIK, dan data pribadi (PII) lainnya sebelum *payload* dikirimkan ke model AI eksternal atau RAG.

---

## 2. Validasi Input & Fitur Kecerdasan Buatan / RAG (Prioritas P1)

### 2.1. Validasi Ketat Input Form & Ekstraksi Dokumen (OCR Gemini)
*   **Kondisi Saat Ini:** Fitur ekstraksi dokumen medis (JPG/PNG/PDF) belum memvalidasi tipe dan rentang nilai numerik secara ketat.
*   **Tindakan Perbaikan:**
    *   **Fungsi Validasi Klinis:** Buat rentang nilai fisiologis yang masuk akal (misal: Tekanan Darah Sistolik 70-250, Kolesterol Total 50-600). Tolak atau berikan peringatan jika nilai OCR berada di luar rentang ini.
    *   **Konfirmasi Manual (Human-in-the-Loop):** Tampilkan hasil ekstraksi OCR dalam bentuk formulir yang dapat diedit (*review card*). Pasien/Pengguna wajib meninjau dan mengonfirmasi data sebelum diteruskan ke model prediksi.

### 2.2. Guardrail Deterministik pada Rekomendasi AI
*   **Kondisi Saat Ini:** Modul RAG dan *AI Recommendation* (`ai_router.py` / `rag_engine.py`) bertumpu sepenuhnya pada instruksi *prompt* (*best-effort*).
*   **Tindakan Perbaikan:**
    *   **Output Guardrail:** Buat filter berbasis *keyword* atau Regex pada output AI untuk memastikan tidak ada resep obat keras yang diberikan.
    *   **Fallback Statis:** Siapkan templat respons statis deterministik yang disetujui secara medis untuk menggantikan output AI jika model mengalami error, *timeout*, atau terdeteksi memberikan saran yang tidak aman (halusinasi).

### 2.3. Kalibrasi Penamaan Skor Risiko Medis
*   **Kondisi Saat Ini:** UI menggunakan istilah kategori "aman" dan "persentase risiko" yang dapat menyesatkan karena belum tervalidasi klinis secara eksternal.
*   **Tindakan Perbaikan:**
    *   **Ubah Terminologi:** Ganti label "Aman" atau "Risiko Rendah" menjadi **"Skor Skrining Awal Model"**.
    *   **Disclaimer Medis:** Tambahkan peringatan permanen (*banner*) di hasil prediksi yang menyatakan bahwa hasil ini hanyalah skrining komputasional dan **bukan diagnosis medis**. Anjurkan konsultasi dengan dokter.

---

## 3. Keandalan Fitur Otomasi & Integrasi (Prioritas P2)

### 3.1. Pengamanan Endpoint Webhook WhatsApp (Fonnte)
*   **Kondisi Saat Ini:** Layanan webhook (`whatsapp_notifier.py`) belum dilengkapi pembatasan ukuran payload dan *rate limiting*.
*   **Tindakan Perbaikan:**
    *   **Validasi Header & Payload:** Periksa token verifikasi dari Fonnte. Tolak request yang ukuran `Content-Length`-nya melebihi batas (misal: > 10KB) untuk mencegah serangan DoS.
    *   **Sanitasi Input Pesan:** Pastikan pesan masuk yang diproses tidak mengandung *payload* berbahaya sebelum diproses oleh bot.

### 3.2. Isolasi Worker Scheduler & Multi-Process
*   **Kondisi Saat Ini:** Penjadwal pengingat berjalan langsung saat `import app.py`, memicu duplikasi pekerjaan jika Streamlit dijalankan dengan *multi-worker* atau *auto-reload*.
*   **Tindakan Perbaikan:**
    *   **Pemisahan Layanan:** Pindahkan logika *scheduler* ke skrip mandiri (misal: `run_scheduler.py`) dan jalankan sebagai *background process* atau *Cron Job* yang terpisah dari instance web Streamlit.

### 3.3. Integrasi Prototipe UI Alternatif (`app_new.py`)
*   **Kondisi Saat Ini:** Antarmuka alternatif masih berupa prototipe dan tidak terhubung dengan mesin ML utama.
*   **Tindakan Perbaikan:**
    *   Integrasikan fungsi prediksi utama ke tombol *submit* di `app_new.py`, atau jika tidak digunakan, pindahkan ke folder `archive/` agar tidak membingungkan saat pemeliharaan (*maintenance*).

### 3.4. Pengamanan XSS pada Tampilan UI & Ingest RAG Atomic
*   **Kondisi Saat Ini:** Penggunaan `unsafe_allow_html=True` di Streamlit rentan terhadap XSS. Pembuatan koleksi ChromaDB juga belum *atomic*.
*   **Tindakan Perbaikan:**
    *   **HTML Escaping:** Gunakan `html.escape()` dari library standar Python untuk semua input teks pengguna (seperti nama) sebelum dirender dengan `unsafe_allow_html`.
    *   **Atomic ChromaDB Ingestion:** Saat memuat dokumen RAG baru, buat koleksi dengan nama sementara (*temp collection*). Setelah *embedding* 100% selesai, lakukan *rename/swap* nama ke koleksi utama agar layanan tidak *down* atau kehilangan data saat proses *ingestion* berjalan.

### 3.5. Manajemen Lockfile Dependensi & Path Proyek
*   **Kondisi Saat Ini:** `requirements.txt` tidak mengunci versi (tanpa *lockfile*) dan *path* berkas belum dinamis.
*   **Tindakan Perbaikan:**
    *   **Kunci Versi Library:** Perbarui `requirements.txt` dengan versi spesifik (misal: `streamlit==1.32.0`, `scikit-learn==1.3.2`). Disarankan menggunakan *Pipenv* atau *Poetry* jika memungkinkan.
    *   **Path Relatif:** Gunakan library `pathlib` atau `os.path` untuk membangun *path* absolut secara dinamis berdasarkan lokasi skrip, bukan *path* lokal mesin pengembang (hardcoded).