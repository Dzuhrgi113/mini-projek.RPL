# Rancangan Desain Sistem Cerdas Deteksi Jantung

## 1. Pendahuluan
Dokumen ini memuat spesifikasi dan rancangan desain menyeluruh untuk pembaruan antarmuka (UI/UX) aplikasi web **Sistem Cerdas Deteksi Jantung**. Perubahan utama difokuskan pada pemisahan antara halaman input data pasien dan halaman hasil analisis AI agar pengalaman pengguna lebih intuitif, bersih, dan profesional.

---

## 2. Perbaikan Halaman Login
Berdasarkan evaluasi terhadap halaman login sebelumnya yang hanya menyediakan tombol Google SSO dan mode tamu, berikut adalah rancangan perbaikan untuk meningkatkan kredibilitas, fleksibilitas, dan keamanan:

* **Formulir Input Manual:** Menambahkan kolom isian teks untuk *Email/Username* dan *Password* bagi pengguna yang tidak menggunakan SSO.
* **Fitur Pemulihan Akun:** Menyediakan tautan *"Lupa Kata Sandi?"* di bawah tombol masuk.
* **Opsi Registrasi (Sign Up):** Menambahkan tautan pendaftaran bagi pengguna baru yang belum memiliki akun.
* **Kepercayaan & Kepatuhan:** Memperkuat lencana keamanan dengan ikon enkripsi data medis dan tautan langsung ke halaman Kebijakan Privasi serta Syarat & Ketentuan.

---

## 3. Arsitektur Navigasi dan Halaman Utama (Desktop)
Tampilan awal desktop kini dirancang agar 100% berfokus pada pengisian parameter kesehatan pasien tanpa elemen hasil di sisi kanan (layout satu kolom utama yang terstruktur dengan tab navigasi).

| Komponen / Tab | Elemen Utama | Fungsi / Interaksi |
| :--- | :--- | :--- |
| **Navbar Atas** | Logo Medis, Judul Aplikasi, Status Akun (Profil & Tombol Keluar) | Identifikasi sistem dan manajemen sesi pengguna. |
| **Tab Navigasi Menu** | 📋 Input Manual \| 🖼️ Upload Lab (AI) \| 📊 Model & EDA | Berpindah antar fitur utama aplikasi. |
| **Form Input Pasien** | Data Dasar (Usia, Jenis Kelamin) & Parameter Lab (Tekanan Darah, Kolesterol, Gula Darah, Tipe Nyeri Dada, Detak Jantung, EKG, dll.) | Tempat pengguna memasukkan data klinis secara lengkap dan terorganisir ke dalam grid 2 kolom. |
| **Tombol Aksi Utama** | Tombol Primer: `🧠 Prediksi Risiko Sekarang` | Memicu pemrosesan model AI dan mengalihkan halaman ke tampilan output hasil analisis. |

---

## 4. Perancangan Halaman Output / Hasil Analisis AI
Setelah pengguna menekan tombol prediksi, sistem mengalihkan tampilan ke halaman khusus hasil (menggunakan navigasi `st.session_state` atau multi-page app) dengan struktur:

* **Tombol Navigasi Kembali:** Tombol `⬅️ Kembali ke Input Data` di bagian atas untuk melakukan penyesuaian data.
* **Metrik Prediksi Utama:** Menampilkan tingkat risiko persentase (contoh: 41%) dengan indikator visual tingkat risiko (Risiko Sedang/Waspada) dan ringkasan JSON data input model.
* **Rekomendasi Personal Generative AI:** Kartu khusus yang menguraikan langkah pencegahan klinis (seperti manajemen kolesterol, target kebugaran fisik, dan peringatan bahwa sistem ini adalah alat bantu edukasi, bukan pengganti diagnosis dokter).

---

## 5. Struktur Implementasi Kode (Streamlit)

```python
import streamlit as st

st.set_page_config(
    page_title="Sistem Cerdas Deteksi Jantung",
    layout="wide",
)

if "page" not in st.session_state:
    st.session_state.page = "input"

if st.session_state.page == "input":
    st.title("Sistem Cerdas Prediksi Risiko Penyakit Jantung")
    st.markdown("*Predictive AI × Generative AI 🩺*")
    
    # Form input pasien
    col1, col2 = st.columns(2)
    with col1:
        usia = st.number_input("Usia", value=58)
        # ... parameter lainnya ...
    with col2:
        # ... parameter lainnya ...
        pass

    if st.button("🧠 Prediksi Risiko Sekarang", type="primary"):
        st.session_state.page = "output"
        st.rerun()

elif st.session_state.page == "output":
    if st.button("⬅️ Kembali ke Input Data"):
        st.session_state.page = "input"
        st.rerun()
        
    st.title("📊 Hasil Analisis & Prediksi AI")
    # Tampilan metrik dan rekomendasi AI
```
