# Alur Logika Validasi Login: Sistem Cerdas Deteksi Jantung

Dokumen ini menjelaskan tahapan dan logika sistematis yang harus dijalankan oleh sistem (backend) saat pengguna mencoba masuk (*login*). Tujuannya adalah untuk mencegah akses tidak sah dan memastikan hanya pengguna yang telah terdaftar dengan kredensial yang valid yang dapat masuk ke dalam *dashboard*.

---

## 1. Diagram Alur (Flowchart) Logika Validasi

Berikut adalah gambaran alur secara ringkas dari awal hingga akhir:

1.  **[ MULAI ]** Pengguna menekan tombol "Masuk".
2.  **[ CEK INPUT ]** Apakah kolom Email/Username dan Kata Sandi terisi?
    *   *Tidak:* Tampilkan pesan error "Harap isi semua kolom". (Kembali ke halaman login)
    *   *Ya:* Lanjut ke langkah 3.
3.  **[ KONEKSI DB ]** Sistem mencari Email/Username di Database (*Database Query*).
4.  **[ CEK AKUN ]** Apakah akun ditemukan di dalam Database?
    *   *Tidak:* Tampilkan pesan error "Akun tidak terdaftar". (Kembali ke halaman login)
    *   *Ya:* Ambil data Kata Sandi (yang sudah di-*hash*) dari Database. Lanjut ke langkah 5.
5.  **[ VERIFIKASI SANDI ]** Sistem mencocokkan Kata Sandi inputan dengan Kata Sandi dari Database.
    *   *Tidak Cocok:* Tampilkan pesan error "Kata sandi salah". (Kembali ke halaman login)
    *   *Cocok:* Lanjut ke langkah 6.
6.  **[ BUAT SESI ]** Sistem membuat Session/Token untuk pengguna.
7.  **[ SELESAI ]** Arahkan (*Redirect*) pengguna ke Halaman Dashboard Utama.

---

## 2. Penjelasan Rinci Setiap Tahapan

### Tahap 1: Validasi Input Sisi Klien & Server (Form Validation)
Sebelum sistem melakukan pencarian ke database (yang memakan waktu dan *resource*), sistem harus memastikan bahwa data yang dikirim tidak kosong.
*   **Logika:** `IF email == KOSONG OR password == KOSONG THEN Tolak`
*   **Tujuan:** Mencegah sistem memproses data kosong yang bisa menyebabkan *error* pada *database query*.

### Tahap 2: Pengecekan Ketersediaan Akun (User Existence Check)
Sistem menggunakan Email atau Username yang diinput untuk mencari baris data (*row*) yang sesuai di dalam tabel pengguna (*users table*) di Database.
*   **Logika:** `SELECT * FROM users WHERE email = input_email LIMIT 1`
*   **Kondisi A:** Jika hasil *query* bernilai `NULL` atau `0`, berarti akun belum pernah mendaftar. Sistem memberikan pesan peringatan.
*   **Kondisi B:** Jika data ditemukan, sistem menyimpan sementara data pengguna tersebut di dalam memori untuk tahap verifikasi selanjutnya.

### Tahap 3: Verifikasi Kata Sandi (Password Matching & Hashing)
Ini adalah tahap paling krusial. Kata sandi di dalam database **tidak boleh** disimpan dalam bentuk teks asli (*plain text*), melainkan harus dalam bentuk *Hash* (kumpulan karakter acak hasil enkripsi searah, misal menggunakan algoritma Bcrypt).
*   **Logika:** Sistem menggunakan fungsi kriptografi (seperti `bcrypt.check_password_hash(hash_dari_db, password_dari_input)`).
*   **Cara Kerja:** Sistem akan mengenkripsi kata sandi yang diketik pengguna di form login, lalu mencocokkannya dengan *hash* yang tersimpan di database. Jika berbeda 1 karakter saja, hasilnya akan *False* dan sistem menolak akses.

### Tahap 4: Manajemen Sesi (Session Initialization)
Jika Email dan Kata Sandi benar, sistem harus "mengingat" bahwa pengguna tersebut sudah berhasil login agar mereka tidak perlu memasukkan kata sandi setiap kali berpindah halaman.
*   **Logika Streamlit:** `st.session_state['logged_in'] = True`
*   **Logika Web Umum (Token/Cookies):** Sistem membuat JSON Web Token (JWT) atau ID Sesi yang aman, lalu menyimpannya di *browser* (Cookies/Local Storage).
*   **Data yang Disimpan:** ID Pengguna, Nama, dan Peran (*Role*, misalnya: 'Pasien' atau 'Dokter'). Jangan simpan kata sandi di dalam Sesi.

### Tahap 5: Pengalihan Halaman (Redirection)
Setelah sesi terbentuk, antarmuka (UI) akan beralih dari Halaman Login ke Halaman Dashboard. Sistem juga akan memuat data medis pengguna berdasarkan ID yang ada di dalam Sesi tersebut.

---

## 3. Fitur Keamanan Tambahan yang Direkomendasikan (Best Practices)

Untuk membuat sistem rumah sakit/medis Anda menjadi lebih kokoh, pertimbangkan untuk menambahkan logika ini di masa depan:

1.  **Pencegahan Brute Force (Limit Login Attempts):** Jika pengguna memasukkan kata sandi salah sebanyak 3-5 kali berturut-turut, bekukan akun tersebut selama 15 menit.
2.  **Pesan Error yang Ambigu:** Saat login gagal, jangan beri tahu pengguna spesifik "Email tidak terdaftar" atau "Kata sandi salah". Gunakan pesan umum seperti **"Email atau Kata Sandi salah"**. Ini mencegah peretas menebak-nebak email mana yang sudah terdaftar di sistem.
3.  **Sanitisasi Input (Cegah SQL Injection):** Pastikan input Email dan Kata Sandi dibersihkan dari simbol-simbol berbahaya sebelum dikirim ke database untuk mencegah peretasan *database*.