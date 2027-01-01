# Changelog Perbaikan Riwayat Pemeriksaan

## 8 Desember 2026

### Bug yang diperbaiki

- Memperbaiki crash pada dashboard Riwayat/Daftar Pasien karena `st.metric()` diberi parameter `wrap` yang tidak didukung versi Streamlit terpasang.
- Memperbaiki filter `Notifikasi WhatsApp` agar tetap aman saat modul database tidak tersedia.
- Pagination otomatis kembali ke halaman pertama ketika pencarian atau filter berubah.
- Pencarian riwayat dibuat lebih tahan terhadap nilai ID/nama kosong atau bukan string.
- Sorting skor dibuat aman terhadap nilai kosong, non-numerik, atau data legacy.
- Ekspor CSV menggunakan status WhatsApp yang sudah dinormalisasi dan field default yang aman.
- Menambahkan smoke test untuk skenario database gagal diinisialisasi.

### Verifikasi

- `compileall`: lulus.
- `unittest discover`: **76 test lulus**.
- Streamlit smoke test pada `http://127.0.0.1:8503/`: **HTTP 200**.

### Catatan data lama

Catatan pemeriksaan tanpa `user_id` tidak otomatis ditampilkan ke akun mana pun untuk mencegah kebocoran data antar pengguna. Data tersebut memerlukan proses verifikasi/migrasi manual sebelum dikaitkan ke akun tertentu.

