# Laporan Pengerjaan Website

## 1. Identitas Proyek

**Nama aplikasi:** Sistem Cerdas Prediksi & Rekomendasi Risiko Penyakit Jantung  
**Teknologi utama:** Python, Streamlit, Scikit-learn/XGBoost, Google Gemini, SQLite, ChromaDB  
**Status:** Implementasi aplikasi dan modul pendukung tersedia di repository proyek.

## 2. Tujuan Pengerjaan

Aplikasi dibuat untuk membantu pengguna melakukan skrining awal risiko penyakit jantung melalui input data klinis atau unggahan dokumen laboratorium. Hasil skrining dilengkapi kategori risiko, visualisasi, rekomendasi gaya hidup berbasis AI, penyimpanan riwayat, dan opsi pengiriman informasi melalui WhatsApp.

> Aplikasi bersifat edukasi dan skrining awal, bukan pengganti diagnosis atau keputusan medis tenaga kesehatan.

## 3. Fitur yang Telah Dikerjakan

### A. Autentikasi dan manajemen akun

- Login dan pendaftaran akun lokal.
- Login Google OAuth 2.0/Google SSO.
- Mode pasien demo dan mode tamu.
- Pemulihan kata sandi melalui token berbatas waktu.
- Hashing kata sandi menggunakan PBKDF2-HMAC-SHA256.
- Pembatasan percobaan login dan penguncian sementara untuk mengurangi risiko brute force.
- Sanitasi input login dan pesan kesalahan umum untuk mencegah user enumeration.
- Pemisahan hak akses: mode tamu/demo tidak menyimpan data ke riwayat persisten dan tidak mengirim WhatsApp.

### B. Skrining risiko penyakit jantung

- Form input data pasien dan parameter klinis.
- Parameter meliputi usia, jenis kelamin, tekanan darah, kolesterol, detak jantung maksimum, nyeri dada, gula darah, hasil EKG, kemiringan ST, thalassemia, penurunan ST, dan jumlah pembuluh darah.
- Validasi dan normalisasi input klinis.
- Prediksi menggunakan pipeline model machine learning yang tersimpan di folder `models`.
- Kategori risiko rendah, sedang, dan tinggi.
- Retensi nilai input melalui `st.session_state`.

### C. Upload dokumen laboratorium

- Unggah dokumen JPG, PNG, atau PDF.
- Ekstraksi data laboratorium menggunakan Gemini multimodal jika konfigurasi API tersedia.
- Data hasil ekstraksi dapat ditinjau sebelum digunakan untuk prediksi.
- Validasi tetap diterapkan pada data hasil ekstraksi.

### D. Rekomendasi Generative AI dan keamanan AI

- Rekomendasi personal terkait pola makan, aktivitas fisik, dan tindak lanjut.
- Router AI mendukung gateway model dan fallback ke Gemini atau template lokal.
- Anonimisasi data sebelum dikirim ke layanan AI.
- Pemeriksaan guardrail dan filter keselamatan terhadap keluaran AI.
- Basis pengetahuan/RAG menggunakan ChromaDB dan embedding untuk mendukung konteks edukasi.

### E. Hasil, riwayat, dan ekspor

- Dashboard hasil dengan gauge persentase risiko dan indikator parameter vital.
- Ringkasan pasien serta penjelasan hasil.
- Rekomendasi tindak lanjut klinis.
- Ekspor laporan PDF menggunakan ReportLab.
- Ekspor hasil dalam format JSON.
- Riwayat pemeriksaan tersimpan pada session state dan SQLite untuk akun yang memiliki owner.
- Dashboard riwayat menyediakan pencarian, filter, pengurutan, pagination, dan ekspor CSV.
- Isolasi tenant/owner diterapkan agar pengguna hanya melihat riwayat miliknya.

### F. Integrasi WhatsApp

- Validasi dan normalisasi nomor WhatsApp.
- Pengiriman hasil skrining dan rekomendasi melalui gateway yang dikonfigurasi.
- Pencatatan status pengiriman: pending, sent, failed, skipped, atau invalid.
- Webhook dan worker pengingat disediakan melalui `run_whatsapp_webhook.py` dan `run_scheduler.py`.

### G. Antarmuka dan responsivitas

- Tampilan Streamlit menggunakan tema medis modern dengan CSS kustom.
- Layout dashboard, kartu informasi, gauge risiko, navbar, dan halaman login.
- Responsif untuk desktop dan perangkat mobile.
- Target sentuh diperbesar dan layout kolom ditumpuk pada layar kecil.
- Dukungan reduced-motion untuk pengguna yang mengaktifkan preferensi aksesibilitas tersebut.
- Tersedia dashboard input manual, upload lab, model/EDA, riwayat pasien, daftar pasien, dan chatbot WhatsApp.

## 4. Arsitektur Sistem

```text
Pengguna
   |
   v
Streamlit (app.py)
   |
   +--> Autentikasi lokal / Google OAuth
   +--> Validasi dan normalisasi input
   +--> Model ML --> Prediksi risiko
   +--> Gemini / Router AI / RAG --> Rekomendasi edukatif
   +--> SQLite --> Riwayat pemeriksaan berbasis owner
   +--> PDF / JSON / CSV --> Ekspor hasil
   +--> WhatsApp gateway --> Notifikasi dan chatbot
```

Modul inti dipisahkan pada folder `src`, antara lain `auth_manager.py`, `db_store.py`, `validators.py`, `ai_router.py`, `ai_safety.py`, `rag_engine.py`, `google_oauth.py`, dan `whatsapp_notifier.py`. Proses pelatihan dan preprocessing model tersedia pada folder `scripts`, sedangkan artefak model dan metrik berada di folder `models`.

## 5. Struktur File Penting

| Komponen | Fungsi |
|---|---|
| `app.py` | Entrypoint dan integrasi utama aplikasi Streamlit |
| `src/` | Modul autentikasi, database, validasi, AI, RAG, dan WhatsApp |
| `models/` | Model terlatih serta metadata metrik dan feature importance |
| `data/` | Dataset dan data runtime |
| `scripts/` | Preprocessing, profiling, dan training model |
| `tests/` | Unit test, pengujian keamanan, database, RAG, webhook, dan state Streamlit |
| `requirements.txt` | Daftar dependensi aplikasi |
| `ARCHITECTURE.md` | Dokumentasi arsitektur dan alur sesi |

## 6. Pengujian dan Validasi

Repository menyediakan pengujian untuk:

- autentikasi, reset kata sandi, dan Google OAuth;
- validasi input serta preprocessing model;
- keselamatan keluaran AI dan anonimisasi;
- isolasi data antar-owner/tenant;
- penyimpanan database;
- RAG dan proses ingest atomik;
- state widget Streamlit;
- validasi webhook dan integrasi WhatsApp.

Pada pemeriksaan lingkungan saat penyusunan laporan, interpreter Python tidak tersedia pada PATH sehingga test suite belum dapat dieksekusi dari sesi ini. Karena itu, status pelaksanaan pengujian otomatis perlu dikonfirmasi kembali pada mesin yang memiliki environment Python proyek.

## 7. Konfigurasi yang Diperlukan

Konfigurasi layanan eksternal ditempatkan melalui environment atau file `.env`, antara lain:

- `GEMINI_API_KEY` dan `GEMINI_MODEL`;
- `GOOGLE_CLIENT_ID`, `GOOGLE_CLIENT_SECRET`, dan `REDIRECT_URI`;
- konfigurasi SMTP untuk pemulihan kata sandi;
- konfigurasi gateway/router AI;
- konfigurasi WhatsApp webhook/gateway.

File `.env.example`, `GOOGLE_OAUTH_SETUP.md`, dan `rancangan_integrasi_autentikasi_google.md` dapat digunakan sebagai acuan konfigurasi.

## 8. Cara Menjalankan

Pastikan Python dan dependensi pada `requirements.txt` telah terpasang, kemudian jalankan:

```bash
python -m streamlit run app.py
```

Aplikasi biasanya dapat diakses melalui `http://localhost:8501`.

## 9. Kesimpulan

Website telah dikembangkan sebagai aplikasi skrining risiko penyakit jantung berbasis Streamlit dengan kombinasi machine learning dan generative AI. Cakupan implementasi meliputi antarmuka responsif, autentikasi, validasi klinis, prediksi, rekomendasi aman, riwayat berbasis akun, ekspor laporan, serta integrasi WhatsApp. Tahap verifikasi berikutnya yang disarankan adalah menjalankan seluruh test suite pada environment Python proyek dan melakukan uji end-to-end menggunakan konfigurasi layanan eksternal yang sebenarnya.

