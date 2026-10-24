# Changelog Perbaikan Tampilan Sesuai Desain Acuan

## Ringkasan Pembaruan Desain

### 📁 Dashboard Riwayat Pasien — "DATA RIWAYAT PEMERIKSAAN" (Terbaru)
Fitur baru untuk melihat, mencari, dan mengelola riwayat pemeriksaan jantung, terintegrasi langsung dengan hasil prediksi pengguna:

* **Tab Navigasi Baru**: Menambahkan tab **📁 Riwayat Pasien** pada navbar (di samping Input Manual / Upload Lab / Model & EDA).
* **Struktur Dashboard**: Judul tegas **"DATA RIWAYAT PEMERIKSAAN"**, diikuti 3 kartu statistik ringkas (Total Pemeriksaan, Perlu Eskalasi, Rata-rata Risiko), **kolom pencarian** di kiri (placeholder *"Masukkan ID atau Nama..."*) dan **dropdown filter** di kanan.
* **Tabel Responsif**: Kolom **ID Pasien · Tanggal Periksa · Usia · Tingkat Risiko · Status Rekomendasi**. Di layar sempit tabel dapat digulir horizontal (`overflow-x: auto`).
* **Indikator Status Visual (Badge Berwarna)**:
  * **Tingkat Risiko**: 🟢 hijau *Rendah* (≤40%), 🟠 oranye *Sedang* (40–70%), 🔴 merah *Tinggi* (>70%).
  * **Status Rekomendasi**: chip abu-abu **✓ Terkirim** (risiko rendah/sedang) dan chip ungu **⚡ Eskalasi** (risiko tinggi).
* **Filter & Urutan**: Terbaru, Terlama, Risiko Tertinggi, Risiko Terendah, Status: Eskalasi, Status: Terkirim.
* **Paginasi**: Kontrol intuitif **`‹ Prev` · Halaman X dari Y · `Next ›`** (5 baris per halaman) dengan indikator rentang catatan.
* **Logika Integrasi**: Setiap prediksi (lewat *Input Manual* maupun *Upload Lab*) otomatis dicatat ke `st.session_state["riwayat"]` melalui `_catat_riwayat()`, sehingga tabel mencerminkan hasil prediksi nyata pengguna. Disertai beberapa catatan contoh (seed) agar dashboard langsung bermakna secara visual.
* **Kesesuaian Estetika SaaS Modern**: Mengikuti gaya kartu bersih tanpa garis merah bawaan Streamlit, tipografi Inter konsisten, dan selarasan dengan sistem desain yang sudah ada.

---

### 📱 Optimasi Mobile & Penyederhanaan UI/UX
Fokus pada responsivitas perangkat mobile, penyederhanaan bagian yang ramai, dan alur pengguna yang lebih intuitif (Input → Output):

* **Responsivitas Mobile (≤760px)**: Ditambahkan blok media query khusus mobile yang memaksa seluruh kolom Streamlit (`stHorizontalBlock`) menumpuk jadi satu kolom, sehingga form dan hasil tidak lagi terhimpit di layar kecil.
* **Target Sentuh Lebih Besar**: Semua elemen interaktif diperbesar agar mudah disentuh — input angka/teks/dropdown & badge satuan setinggi **48px**, tombol radio pill & sekunder **48px**, dan tombol CTA primer **54px**.
* **Navbar Ringkas**: Logo, judul, dan widget akun dipadatkan (ikon 34px, avatar 28px, teks diperkecil) agar hemat ruang dan tetap terbaca di ponsel.
* **Penyederhanaan Bagian Ramai**:
  * **Ringkasan Pasien**: 10 chip parameter dipangkas menjadi **4 metrik kunci** (Usia, Jenis Kelamin, Tekanan Darah, Kolesterol) yang selalu tampil; 6 sisanya dipindah ke expander "📋 Lihat semua parameter klinis".
  * **Langkah Tindak Lanjut Klinis**: dari kartu penuh menjadi **expander** agar halaman hasil lebih bersih dan fokus pada gauge + rekomendasi.
* **Gauge & Indikator**: Gauge menjadi vertikal & terpusat di mobile; grid indikator vital beralih ke **2 kolom**; chip parameter memakai **grid 2 kolom** agar rapi.
* **Alur Navigasi**: Ditambahkan **tombol CTA "⬅️ Kembali ke Input Data" di bagian bawah** halaman hasil, sehingga pengguna mobile tak perlu scroll jauh ke atas untuk mengulang prediksi.
* **Kartu Login Lebar Penuh**: Hero, body, dan badge kepercayaan ditata ulang agar pas dan lega di layar ponsel.

---

Tampilan website telah diselaraskan dengan gambar desain acuan yang diunggah:

### 1. Header & Navigasi (Top Bar / Navbar Modern)
- **Desain Navbar Utuh (`.navbar-box`)**: Bagian atas kini menggunakan kotak kartu navbar putih modern yang menyatu dengan logo dan navigasi.
- **Segmented Pill Navbar Tab**: Tab navigasi (`📋 Input Manual`, `🖼️ Upload Lab (AI)`, `📊 Model & EDA`) kini berwujud *pill track* modern (`#f1f5f9`), di mana tab aktif berbentuk tombol putih terangkat (*elevated white pill* dengan *drop shadow* dan teks biru tegas `#1570ef`).
- **Bebas Garis Ganda / Merah**: Garis merah bawaan Streamlit dinonaktifkan sepenuhnya sehingga tampilan bersih dan rapi.
- **Sangat Mudah Diklik**: Target sentuh/klik tombol tab memiliki padding nyaman dengan efek hover halus.

### 2. Layout Grid & Struktur Kartu
- **Form Kiri (2 Sub-Kartu + Tombol Bawah)**:
  - Sub-kartu 1: **Data Dasar & Laboratorium 🧪**
    - Input Usia (stepper dengan tombol `-` dan `+`) berdampingan dengan Jenis Kelamin (segmented toggle `👨 Pria` & `👩 Wanita`).
    - Input Tekanan Darah Istirahat dilengkapi badge satuan `mmHg`.
    - Input Kolesterol Total dilengkapi badge satuan `mg/dL`.
    - Saklar toggle Gula Darah `> 120 mg/dL`.
  - Sub-kartu 2: **Pemeriksaan Jantung 🫀**
    - Tipe nyeri dada dropdown dengan opsi `🚫 Asimptomatik (tanpa nyeri)`.
    - Format 2 kolom presisi (Label di kiri, kontrol di kanan) untuk:
      - Detak jantung maksimal + satuan `bpm`
      - Nyeri dada dipicu olahraga (toggle dinamis `Tidak` / `Ya`)
      - Hasil EKG istirahat dropdown (`lv hypertrophy`)
      - Kemiringan segmen ST dropdown (`downsloping`)
      - Hasil thalassemia dropdown (`normal`)
      - Penurunan segmen ST input (`0,50`)
      - Jumlah pembuluh darah tersumbat select (`0`)
  - **Tombol Prediksi**: Tombol navy solid (`#0d1527`) lebar penuh `🧠 Prediksi Risiko Sekarang` di bawah kedua kartu input.

### 3. Visualisasi Hasil Prediksi (Kolom Kanan)
- **Gauge Arc SVG Halus**:
  - Menggunakan SVG semi-circle dengan gradien warna dinamis (hijau ke lime untuk risiko rendah; kuning-oranye untuk sedang; merah untuk tinggi).
  - Nilai persentase (`32%`) tepat di tengah busur gauge.
  - Teks status risiko: `32% - RISIKO RENDAH` berwarna hijau tegas.
  - Teks penjelasan: *"Kabar baik! Jantungmu dalam kondisi aman (0-40%). Teruskan gaya hidup aktif dan sehatmu!"*
- **Expander Format Ringkas**: Tombol expander `🔍 Lihat angka yang dipakai model (format ringkas)` dengan gaya pill border tipis.

### 4. Kartu Rekomendasi Personal (Generative AI)
- Menampilkan kartu rekomendasi bergaya modern:
  - **🥗 Kolesterol**: Informasi penyesuaian pola makan jika kolesterol > 200 mg/dL.
  - **🏃‍♀️ Kebugaran**: Panduan kapasitas latih jantung dan aktivitas fisik 150 menit/minggu.
- Integrasi otomatis dengan Google Gemini bila API Key tersedia.

### 5. Integrasi Autentikasi Google OAuth 2.0 di Pojok Landing Page
- **Widget Akun Google di Pojok Kanan Atas (Landing Page / Navbar)**:
  - Profil akun Google pengguna (foto avatar Google, nama pengguna, dan status badge `🟢 Google SSO`) kini terintegrasi langsung di **pojok kanan atas navbar**.
  - Tombol **🚪 Keluar (Logout)** bergaya pill minimalis terpasang tepat di samping nama akun dengan tautan instan `?logout=true`.
  - Jika belum login, tombol **Masuk Akun Google** tampil anggun di pojok kanan atas yang sama.
- **Bebas Sidebar 100% (Layar Maksimal & Lega)**:
  - Sidebar di sebelah kiri telah dinonaktifkan dan disembunyikan sepenuhnya (`display: none !important`), sehingga seluruh ruang layar (lebar penuh) digunakan 100% untuk dashboard formulir dan hasil analisis tanpa ada elemen yang terhimpit atau terpotong.

### 6. Optimasi Layout & Responsivitas (Bebas Potongan Teks)
- **Proporsi Kolom Fleksibel**:
  - Kolom form kiri diperlebar rasio `1.95` vs kolom kanan `1.05`.
  - Sub-kolom Card 2 diperlebar (`1.55`) sehingga dropdown opsi panjang (`lv hypertrophy`, `downsloping`, `reversable defect`) tampil utuh tanpa terpotong `...`.
- **Segmented Radio Button Rapi & Beranimasi Dinamis**:
  - Menghilangkan radio bullet dot default bawaan browser/Streamlit.
  - Tombol `👨 Pria` dan `👩 Wanita` tampil simetris sebagai pill button yang bersih tanpa teks terpotong (`War...`).
  - **Warna Spesifik Saat Diklik**:
    - `👨 Pria`: Gradien Biru Medis Elegan (`linear-gradient(135deg, #1d4ed8, #1570ef)`) dengan pendaran bayangan biru *electric glow*, latar hover biru pastel lembut (`#eff6ff`), dan active press (`#dbeafe`).
    - `👩 Wanita`: Gradien Rose Magenta Anggun (`linear-gradient(135deg, #db2777, #e11d48)`) dengan pendaran bayangan rose *vibrant glow*, latar hover pink pastel lembut (`#fdf2f8`), dan active press (`#fce7f3`).
  - **Efek Animasi Klik (*Active Press*)**: Tombol membal/tertekan secara responsif (`scale(0.93)`) saat diklik.
  - **Animasi Elastis (*Spring Pop-In*)**: Saat terpilih, tombol membal halus (`@keyframes popPill`) dengan kurva transisi *cubic-bezier*.
  - **Animasi Denyut Ikon (*Emoji Pulse*)**: Ikon dan teks `👨 Pria` / `👩 Wanita` berdenyut lembut (`@keyframes pulseEmoji`) sesaat setelah diklik.
  - **Efek Melayang (*Hover Lift*)**: Tombol terangkat halus (`translateY(-1px)`) dengan bayangan saat kursor diarahkan ke tombol.
- **Gauge Sizing & Header Anti-Tabrakan**:
  - SVG semi-circle gauge dioptimasi dengan `viewBox="0 0 170 95"` dan radius busur `70` agar hemat tempat dan pas di kolom hasil.
  - Penyelarasan vertikal navbar tabs dan font judul brand diatur agar berdampingan rapi dengan widget akun Google di pojok kanan.

### 7. Disclaimer Medis Bawah
- Banner peringatan di bagian bawah dengan latar belakang merah muda lembut (`#fee4e2`), border tipis (`#fecdca`), dan teks penegasan edukasi medis.

### 8. Arsitektur Pemisahan Halaman Input & Output AI (Sesuai `desain perbaikan.md`)
- **Pemisahan Layar 100% Bersih & Fokus**:
  - Halaman Input Data kini berdiri sendiri (100% lebar penuh) tanpa elemen hasil yang berhimpitan di sisi kanan.
  - Sub-kartu 1 (**Data Dasar & Laboratorium 🧪**) dan Sub-kartu 2 (**Pemeriksaan Jantung 🫀**) berdampingan secara proporsional dan leluasa.
  - Tombol aksi primer `🧠 Prediksi Risiko Sekarang` berukuran lebar dan tegas di bawah kedua sub-kartu.
  - **Retensi Input Dinamis**: Parameter pasien yang diinput tetap tersimpan dalam `st.session_state` sehingga saat pengguna menekan tombol kembali, seluruh nilai yang telah dipilih tidak ter-reset.
- **Halaman Khusus Output Hasil AI (Full-Width Dashboard)**:
  - Tombol navigasi `⬅️ Kembali ke Input Data` di pojok kiri atas untuk beralih kembali ke formulir secara instan.
  - Status evaluasi badge modern `● Analisis Selesai Dievaluasi` di kanan atas.
  - Banner **Ringkasan Profil Pasien & Parameter Klinis** horizontal dengan 10 chip parameter klinis yang tertata rapi.
  - **Gauge Arc SVG Risiko Kardiovaskular**: Tampilan busur gradien yang proporsional, persentase tajam, badge status risiko berwarna, dan teks penjelasan yang utuh tanpa terpotong.
  - **3 Indikator Vital Horizontal**: Tekanan Darah (mmHg), Kolesterol Total (mg/dL), dan Detak Jantung Maksimal (bpm) dengan status klinis (Optimal, Pre-Hipertensi, Batas Waspada, dsb.).
  - **Fitur Ekspor Laporan Medis Resmi (ReportLab PDF & JSON)**: Menyediakan tombol `📄 Unduh PDF` (laporan format dokumen klinis resmi berstandar rumah sakit) dan `📥 Unduh JSON`.
  - **Kartu Langkah Tindak Lanjut Klinis**: Panduan terarah (Konsultasi Spesialis Jantung, Jadwal Cek Lab Berkala, dan Target Pengendalian) untuk menyeimbangkan layout visual kolom kiri dan kanan.
  - **Rekomendasi Personal Generative AI**: Kartu pola makan kolesterol, target kebugaran fisik, serta narasi medis komprehensif dari Google Gemini LLM.

### 9. Sistem Pemulihan Akun, Reset Kata Sandi & Pengiriman Email SMTP
- **Alur Pemulihan Kata Sandi Mandiri**:
  - Penambahan modul manajemen otentikasi [`src/auth_manager.py`](file:///c:/Projek%20DataSet/src/auth_manager.py) dengan hashing sandi berbasis `PBKDF2-HMAC-SHA256` dan token pemulihan 32-karakter berbatas waktu 30 menit.
  - **Dukungan Pengiriman Email SMTP Sungguhan**: Mengirimkan email instruksi pemulihan langsung ke inbox/spam pengguna via SMTP (mendukung Gmail STARTTLS port 587 atau SSL port 465) dengan template HTML responsif bernuansa medis dan tombol aksi CTA.
  - **Mekanisme Fallback Cerdas**: Jika kredensial `SMTP_EMAIL` & `SMTP_PASSWORD` pada `.env` belum diisi, sistem menyajikan tautan pemulihan aktif langsung di layar beserta panduan pengaturan App Password Gmail sehingga alur pengujian tidak terhambat.
  - **Halaman Khusus Pembaruan Sandi (`?reset_token=...`)**: Formulir validasi kata sandi baru yang memverifikasi kecocokan sandi, mengamankan akun, dan membatalkan token yang telah dipakai (anti-replay).

---
### Cara Menjalankan Aplikasi
```bash
python -m streamlit run app.py
```
Aplikasi dapat diakses di browser pada: `http://localhost:8501` (atau port yang tertera pada terminal).


