# Rancangan Sistem Autentikasi: Login & Logout via Akun Google (OAuth 2.0)

Penambahan fitur Login dengan Akun Google (Single Sign-On / SSO) akan membuat aplikasi web deteksi penyakit jantung Anda menjadi jauh lebih profesional, aman, dan mudah digunakan oleh pasien karena mereka tidak perlu menghafal kata sandi baru.

Berikut adalah tahapan teknis dan alur sistem yang harus Anda kerjakan.

## 1. Persiapan di Google Cloud Console

Ini adalah tahap konfigurasi di server Google untuk mendapatkan izin menggunakan sistem login mereka.

1. **Buat Proyek Baru:** Masuk ke [Google Cloud Console](https://console.cloud.google.com/) dan buat proyek baru (misal: `HeartRisk-App`).
2. **Konfigurasi OAuth Consent Screen:**
   * Pilih tipe **External** (agar bisa dipakai oleh siapa saja yang punya akun Google).
   * Isi nama aplikasi, email dukungan, dan logo (opsional).
   * Tentukan *Scopes* (hak akses data). Anda hanya butuh 3 scope dasar: `.../auth/userinfo.email`, `.../auth/userinfo.profile`, dan `openid`.
3. **Buat Credentials (Kredensial):**
   * Pilih **Create Credentials** -> **OAuth client ID**.
   * Pilih jenis aplikasi: **Web application**.
   * **Authorized JavaScript origins:** Isi dengan URL aplikasi web Anda nanti (misal: `http://localhost:8501` untuk percobaan di laptop).
   * **Authorized redirect URIs:** Isi dengan URL tempat Google mengembalikan pengguna setelah berhasil login (misal: `http://localhost:8501/`).
4. **Simpan Kunci Rahasia:** Google akan memberikan **Client ID** dan **Client Secret**. Simpan kedua kunci ini ke dalam file `.env` di proyek Anda.

---

## 2. Pembaruan Struktur Proyek & Library

**Tambahkan Library di Terminal:**
Anda membutuhkan library khusus untuk menangani proses OAuth di Streamlit.
```bash
pip install httpx-oauth
```

**Pembaruan file `.env`:**
File `.env` Anda sekarang akan berisi kunci dari Google dan Gemini.
```text
GEMINI_API_KEY=sk-xxxxxxxxx
GOOGLE_CLIENT_ID=123456789-xxxx.apps.googleusercontent.com
GOOGLE_CLIENT_SECRET=GOCSPX-xxxxxxxxx
REDIRECT_URI=http://localhost:8501/
```

---

## 3. Alur Sistem (System Workflow)

### A. Alur Login & Registrasi
1. **Layar Awal (Unauthenticated):** Pengguna membuka aplikasi Streamlit. Karena belum login, aplikasi hanya menampilkan halaman *Welcome* dan tombol **"Login with Google"**.
2. **Pengalihan (Redirect):** Saat tombol ditekan, Streamlit mengarahkan pengguna ke halaman server Google yang aman.
3. **Persetujuan (Consent):** Pengguna memilih akun Gmail mereka dan menyetujui aplikasi Anda untuk melihat Nama dan Email mereka.
4. **Callback (Kode Otorisasi):** Google mengembalikan pengguna ke aplikasi Streamlit (melalui *Redirect URI*) dengan membawa sebuah "Kode Otorisasi".
5. **Pertukaran Token (Backend):** Di belakang layar, Python menukar kode tersebut dengan *Access Token*.
6. **Ambil Profil:** Python menggunakan token tersebut untuk meminta data profil (Nama, Email, dan Foto Profil) dari server Google.

### B. Manajemen Sesi (Session State)
* Setelah data profil didapatkan, Streamlit akan menyimpannya ke dalam memori sementara bernama `st.session_state` (misal: `st.session_state['user_email'] = email_pengguna`).
* **Sistem Gembok (Routing):** Buat logika: *Jika `user_email` ada di dalam session state, tampilkan halaman utama (Form Input Lab & Chat AI). Jika tidak ada, sembunyikan semua fitur dan kembali ke halaman Login.*

### C. Alur Logout
1. Pengguna mengklik tombol **"Logout"** di *sidebar* aplikasi.
2. Sistem Python menghapus seluruh data pengguna dari `st.session_state` (menggunakan perintah `st.session_state.clear()`).
3. Tampilan web otomatis di-*refresh* oleh Streamlit dan kembali ke Layar Awal (menampilkan tombol Login with Google).

---

## 4. Desain Arsitektur Antarmuka (UI/UX) Terkini

* **Halaman Login (app.py):** Halaman bersih, hanya ada ilustrasi medis dan tombol besar "Masuk dengan Akun Google".
* **Halaman Utama (Setelah Login):**
  * **Sidebar (Kiri):** Menampilkan Foto Profil Google pengguna, Nama, Email pengguna, dan tombol "Logout".
  * **Area Konten Utama (Kanan):** Menampilkan fitur unggah rekam medis (PDF/Gambar), formulir manual, tombol prediksi, dan area hasil analisis dari Gemini AI.