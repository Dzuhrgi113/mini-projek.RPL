# Changelog Perbaikan Tampilan Sesuai Desain Acuan

## Ringkasan Pembaruan Desain

### 📊 Redesain Dashboard Kesehatan Pasien & Live Heart Statistic (Standar Figma 8K Healthcare)
Pembaruan menyeluruh tata letak dan estetika Dashboard Input Data & Analisis Jantung sesuai acuan mock-up modern:

* **Top Navbar Terpadu**:
  * Logo ikon detak jantung + microchip AI dengan tipografi *Sistem Cerdas Deteksi Jantung* dan sub-teks *Predictive AI × Generative AI*.
  * Tab menu navigasi segmen modern: **`📋 Input Manual`** (aktif dengan pil navy `#0f2942` dan teks putih), **`🖼️ Upload Lab (AI)`**, **`📊 Model & EDA`**, **`📁 Riwayat Pasien`**, dan **`💬 Asisten WhatsApp`**.
  * Ikon notifikasi lonceng klinis `🔔` dan kapsul profil akun pengguna (*Avatar + Nama + Status Google SSO + Tombol Keluar*).
* **Header Halaman Pasien**:
  * Judul tegas: **"Dashboard Kesehatan Pasien"**.
  * Sub-judul dinamis: **"Identitas & Kontak Pasien: [Nama] | [No. WhatsApp]"**.
* **Struktur Kartu Grid Multi-Kolom (Split Layout Form & Statistik)**:
  * **Kartu Identitas & Kontak Pasien 👤**: Membentang di atas form dengan kolom *Nama Pasien* dan *Nomor WhatsApp*.
  * **Sub-Grid 2 Kolom Parameter Klinis**:
    * **Kolom 1: Data Dasar, Lab & Gejala 🩸**: Input numerik usia, toggle jenis kelamin segmented pill (`[ 👨 Pria ]` aktif biru vs `[ 👩 Wanita ]`), tekanan darah istirahat dengan satuan `mmHg`, kolesterol total dengan satuan `mg/dL`, dan dropdown tipe nyeri dada (*Asimptomatik (Tanpa Nyeri)*).
    * **Kolom 2: Pemeriksaan Jantung & EKG 🏥**: Detak jantung maksimal (`bpm`), hasil EKG istirahat (*lv hypertrophy*), kemiringan segmen ST (*downsloping*), hasil thalassemia (*normal*), penurunan segmen ST (`0.50`), dan pembuluh darah tersumbat (`0`).
  * **Tombol CTA Utama (Dark Teal Pill Button)**:
    * Tombol mencolok penuh **`🧠 Proses Analisis & Prediksi Sekarang`** berwarna dark teal (`#0a7295`) dengan bayangan elevasi dan sudut membulat 26px.
  * **Sisi Kanan: Kartu Statistik Jantung & Rekomendasi AI**:
    * **Kartu 1: "Your Heart Statistic & AI Recommendation"**:
      * Grafis visual ilustrasi jantung 3D merah dengan cincin gelombang pulsa/EKG sirkular.
      * 3 metrik denyut nadi dinamis: **Average (98 BPM)**, **Minimum (48 BPM)**, dan **Maximum (118 BPM)**.
    * **Kartu 2: "Rekomendasi Personal (Generative AI)"**:
      * Badge risiko: **`Tingkat Risiko: 41% (Tren Sedang)`** (latar kuning hangat).
      * Poin rekomendasi pencegahan: pengurangan asupan kolesterol/lemak jenuh, olahraga sedang 30 menit sehari, dan pemantauan EKG berkala.
      * Visual grafis gelombang denyut jantung ungu (*purple heart-rate wave graph*) di dasar kartu.
* **Adaptasi Responsif Mobile (≤768px)**:
  * Otomatis menumpuk dalam aliran satu kolom vertikal yang rapi (*single-column scrollable layout*) dengan kontrol stepper yang ramah sentuhan persis seperti mock-up mobile.

---

### 🫀 Desain UI/UX Halaman Login Medis Modern (Dribbble & Figma Healthcare Standard)
Pembaruan menyeluruh tampilan layar autentikasi (login screen) sesuai acuan desain mock-up Dribbble / Figma untuk sistem deteksi kardiovaskular medis cerdas:

* **Latar Belakang Biru Lembut Medis**: Gradien latar belakang lembut bernuansa klinis terpercaya (`#e4f3fd` ke `#edf7ff` dan `#dff2fe`) menggantikan banner gelap sebelumnya.
* **Layout 2-Kolom Split (Desktop & Layar Lebar)**:
  * **Sisi Kiri (Hero & Branding)**:
    * Ilustrasi vektor flat jantung anatomis terintegrasi dengan simpul AI, sirkuit microchip `[AI]`, gelombang EKG/pulse, dan badge salib medis (`+`).
    * Tipografi modern: Headline tegas **"Deteksi Dini, Lindungi Jantung Anda"** dan sub-heading **"Sistem Cerdas Analisis Risiko Jantung berbasis Predictive & Generative AI."**
    * Badge kepatuhan medis: *🔒 Enkripsi TLS 256-bit*, *🏥 Standar HIPAA*, *🇮🇩 UU PDP No. 27/2022*.
  * **Sisi Kanan (Kartu Login Putih Bersih)**:
    * Kartu mengambang putih bersih (*clean white card*) dengan sudut membulat (*border-radius 28px*) dan bayangan lembut (*soft ambient elevation*).
    * Header kartu: Ikon logo jantung AI medis + teks **"Sistem Cerdas Deteksi Jantung"**.
    * Judul sambutan: **"Selamat Datang"** dan sub-judul **"Masuk ke akun Anda untuk memulai analisis"**.
    * Kolom input minimalis: *Email atau Username* (placeholder `[ Masukkan email Anda ]`) dan *Kata Sandi* (`••••••••••••`).
    * Baris kontrol: Checkbox *Ingat Saya* (kiri) & tautan cepat *Lupa Kata Sandi?* (kanan, warna teal).
    * Tombol Utama: Tombol pil *soft teal* mencolok **"Masuk"** (`#0a7295`) dengan efek hover dinamis.
    * Pembatas visual: Garis tipis dengan teks **"atau"**.
    * Tombol Sekunder: Tombol pil modern **"Lanjutkan dengan Google"** lengkap dengan logo SVG 4 warna Google.
    * Tautan footer: **"Belum punya akun? Daftar Sekarang"** untuk beralih instan ke formulir pendaftaran.
* **Akses Cepat Pengujian**: Tombol instan *⚡ Pasien Demo* dan *👁️ Mode Tamu* tetap dipertahankan dengan estetika selaras.
* **Responsivitas Mobile (≤768px)**: Kolom kiri dan kanan bertumpuk otomatis secara proporsional (ilustrasi di atas, kartu putih di bawah) persis seperti mock-up mobile.

---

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

### 10. Implementasi Penuh Alur Logika Validasi Login (`alur_logika_validasi_login.md`)
Pernyataan alur validasi backend kini diterapkan sepenuhnya pada [`src/auth_manager.py`](file:///c:/Projek%20DataSet/src/auth_manager.py) dan [`app.py`](file:///c:/Projek%20DataSet/app.py):

* **Tahap 1 — Cek Input (Form Validation)**: Form login manual menolak submission ketika Email/Username **atau** Kata Sandi kosong dengan pesan "Harap isi semua kolom" sebelum sistem menyentuh database.
* **Tahap 2 — Cek Akun (User Existence Check)**: Akar auto-register (*akun tak dikenal langsung dibuat & diberi akses*) **dihapus**. Email/username yang tidak ada di `data/users.json` sekarang ditolak sesuai flowchart langkah 4.
* **Tahap 3 — Verifikasi Sandi**: Tetap memakai hash PBKDF2-SHA256 + perbandingan konstan `secrets.compare_digest` (anti timing-attack).
* **Tahap 4 — Manajemen Sesi**: `st.session_state["user"]` hanya menyimpan ID, email, nama, dan foto — tanpa kata sandi/hash.
* **Tahap 5 — Redirect**: Login sukses langsung `st.rerun()` ke dashboard utama.
* **Fitur Keamanan Tambahan (Best Practices)**:
  * **Pencegahan Brute Force**: 5 kali kegagalan login berturut-turut mengunci akun selama 15 menit (`failed_login_attempts` + `login_lock_until` per akun di `users.json`). Saat terkunci, kata sandi yang benar pun ditolak; counter di-reset setelah login sukses atau setelah sandi diganti lewat pemulihan resmi.
  * **Pesan Error Ambigu**: Akun tidak terdaftar dan kata sandi salah kini memakai satu pesan umum "Email atau kata sandi salah" (anti user-enumeration).
  * **Sanitisasi Input**: Fungsi `sanitize_login_input()` menolak karakter payload injeksi (`' " ; < > & %` dll.), karakter kontrol, input >254 karakter, dan format email tidak valid sebelum diproses lebih lanjut.
  * **Penutupan Celah Reset Sandi**: `complete_password_reset()` tidak lagi membuatkan akun baru untuk email tak terdaftar (celah bypass validasi login sebelumnya), dan token langsung ditandai terpakai bila email tidak dikenal.
* **Akun SSO tanpa kata sandi**: Form manual menolak login akun tanpa hash dan mengarahkan pengguna ke tombol "Lanjutkan dengan Google".
* **Verifikasi Otomatis**: 20 skenario uji alur login lulus (`scratch/test_alur_login.py`) — mencakup validasi kosong, sanitisasi, penolakan akun tak terdaftar, pencacahan kegagalan, kunci & buka kunci otomatis, serta pemulihan sandi.
* ⚠️ **Perubahan Perilaku Tes**: email/password acak yang sebelumnya otomatis "ikut masuk" kini wajib didaftarkan lewat **Daftar Sekarang** terlebih dahulu. Tombol **⚡ Pasien Demo** dan **👁️ Mode Tamu** tetap tersedia untuk akses cepat evaluasi.

---
### Cara Menjalankan Aplikasi
```bash
python -m streamlit run app.py
```
Aplikasi dapat diakses di browser pada: `http://localhost:8501` (atau port yang tertera pada terminal).


