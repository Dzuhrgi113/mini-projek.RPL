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

Alur memakai `state` acak yang disimpan per sesi untuk mencegah CSRF. Kode
otorisasi, access token, dan refresh token tidak disimpan pada database atau
ditulis ke log aplikasi. Setelah Google memverifikasi email, aplikasi hanya
menyimpan profil minimum yang diperlukan untuk akun lokal: ID provider, email,
nama, dan URL foto profil.
