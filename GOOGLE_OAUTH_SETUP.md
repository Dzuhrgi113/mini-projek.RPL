# Konfigurasi Google Sign-In

1. Buat **OAuth client ID** tipe *Web application* di Google Cloud Console.
2. Tambahkan *Authorized redirect URI* yang persis sama dengan
   `GOOGLE_REDIRECT_URI`. Untuk app Streamlit ini gunakan
   `https://heartguard-ai-app.streamlit.app/`; lokal gunakan
   `http://localhost:8501/`.
3. Salin `.env.example` menjadi `.env`, lalu isi `GOOGLE_CLIENT_ID` dan
   `GOOGLE_CLIENT_SECRET`. Jangan commit file `.env`.
4. Untuk deploy di Streamlit Community Cloud, buka **App settings → Secrets**
   lalu isi:

   ```toml
   GOOGLE_CLIENT_ID = "...apps.googleusercontent.com"
   GOOGLE_CLIENT_SECRET = "..."
   GOOGLE_REDIRECT_URI = "https://heartguard-ai-app.streamlit.app/"
   ```

   Tombol **Lanjutkan dengan Google** muncul setelah ID dan secret tersedia.

## Email OTP untuk reset kata sandi

Pengiriman kode reset memakai Gmail API dan OAuth client khusus, terpisah dari
Google Sign-In. Setelah menjalankan `scripts/setup_gmail_otp_oauth.py` secara
lokal dan memperoleh refresh token, salin lima nilai `GMAIL_OTP_*` dari `.env`
ke **App settings → Secrets** di Streamlit Cloud:

```toml
GMAIL_OTP_CLIENT_ID = "...apps.googleusercontent.com"
GMAIL_OTP_CLIENT_SECRET = "..."
GMAIL_OTP_REDIRECT_URI = "http://127.0.0.1:8765/"
GMAIL_OTP_REFRESH_TOKEN = "..."
GMAIL_OTP_SENDER_EMAIL = "alamat-pengirim@gmail.com"
```

Jangan mengganti `GMAIL_OTP_CLIENT_ID`/`SECRET` dengan kredensial Google
Sign-In. Nilai OTP harus berasal dari client yang diberi izin scope Gmail
`gmail.send` dan refresh token-nya.

Alur memakai `state` acak yang disimpan per sesi untuk mencegah CSRF. Kode
otorisasi, access token, dan refresh token tidak disimpan pada database atau
ditulis ke log aplikasi. Setelah Google memverifikasi email, aplikasi hanya
menyimpan profil minimum yang diperlukan untuk akun lokal: ID provider, email,
nama, dan URL foto profil.
