# -*- coding: utf-8 -*-
"""
Modul Manajemen Autentikasi, Pengguna & Pemulihan Kata Sandi (Password Reset)
=============================================================================
Menangani:
1. Penyimpanan & verifikasi akun pengguna (hashing PBKDF2-SHA256).
2. Pembuatan dan validasi token pemulihan kata sandi (kadaluwarsa 30 menit).
3. Pengiriman email instruksi pemulihan kata sandi via SMTP (Gmail / kustom)
   dengan template HTML responsif bernuansa medis dan pesan teks fallback.
4. Pengaturan konfigurasi fallback yang elegan jika SMTP belum diatur di .env.
"""

import datetime
import hashlib
import json
import os
import secrets
import smtplib
import time
import urllib.parse
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText

# Direktori penyimpanan data
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
USERS_FILE = os.path.join(DATA_DIR, "users.json")
TOKENS_FILE = os.path.join(DATA_DIR, "reset_tokens.json")


def _ensure_data_dir():
    """Memastikan direktori data tersedia."""
    if not os.path.exists(DATA_DIR):
        os.makedirs(DATA_DIR, exist_ok=True)


def _load_json(filepath: str, default=None):
    """Membaca file JSON secara aman."""
    _ensure_data_dir()
    if not os.path.exists(filepath):
        return default if default is not None else {}
    try:
        with open(filepath, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return default if default is not None else {}


def _save_json(filepath: str, data) -> bool:
    """Menyimpan data ke file JSON secara aman dan atomik."""
    _ensure_data_dir()
    temp_path = filepath + ".tmp"
    try:
        with open(temp_path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
        if os.path.exists(filepath):
            os.remove(filepath)
        os.rename(temp_path, filepath)
        return True
    except Exception:
        try:
            with open(filepath, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=2, ensure_ascii=False)
            return True
        except Exception:
            return False


# ---------------------------------------------------------------------------
# Enkripsi & Hashing Kata Sandi
# ---------------------------------------------------------------------------
def hash_password(password: str, salt: str | None = None) -> str:
    """Hash password menggunakan PBKDF2-HMAC-SHA256 dengan salt unik."""
    if salt is None:
        salt = secrets.token_hex(16)
    pwd_bytes = password.encode("utf-8")
    salt_bytes = bytes.fromhex(salt)
    hashed = hashlib.pbkdf2_hmac("sha256", pwd_bytes, salt_bytes, 100_000)
    return f"{salt}${hashed.hex()}"


def verify_password(password: str, stored_hash: str) -> bool:
    """Verifikasi apakah password cocok dengan hash yang tersimpan."""
    if not stored_hash or "$" not in stored_hash:
        return False
    try:
        salt, expected_hash = stored_hash.split("$", 1)
        pwd_bytes = password.encode("utf-8")
        salt_bytes = bytes.fromhex(salt)
        calc_hash = hashlib.pbkdf2_hmac("sha256", pwd_bytes, salt_bytes, 100_000).hex()
        return secrets.compare_digest(calc_hash, expected_hash)
    except Exception:
        return False


# ---------------------------------------------------------------------------
# Manajemen Akun Pengguna
# ---------------------------------------------------------------------------
def init_users_db():
    """Inisialisasi database pengguna dengan akun bawaan jika belum ada."""
    _ensure_data_dir()
    users = _load_json(USERS_FILE, default=None)
    if users is None or not isinstance(users, dict) or len(users) == 0:
        default_users = {
            "dokter@klinik.id": {
                "id": "usr-1001",
                "email": "dokter@klinik.id",
                "name": "dr. Ahmad Dahlan, Sp.JP",
                "password_hash": hash_password("Dokter123!"),
                "picture": "https://api.dicebear.com/7.x/avataaars/svg?seed=Ahmad",
                "created_at": datetime.datetime.now().isoformat(),
            },
            "pasien.jantung@gmail.com": {
                "id": "demo-12345",
                "email": "pasien.jantung@gmail.com",
                "name": "Budi Santoso",
                "password_hash": hash_password("Pasien123!"),
                "picture": "https://api.dicebear.com/7.x/avataaars/svg?seed=Budi",
                "created_at": datetime.datetime.now().isoformat(),
            },
            "rdzuhrgi@gmail.com": {
                "id": "usr-8888",
                "email": "rdzuhrgi@gmail.com",
                "name": "R. D. Zuhrgi",
                "password_hash": hash_password("Klinik123!"),
                "picture": "https://api.dicebear.com/7.x/avataaars/svg?seed=Zuhrgi",
                "created_at": datetime.datetime.now().isoformat(),
            }
        }
        _save_json(USERS_FILE, default_users)
        return default_users
    return users


def get_user_by_email(email: str) -> dict | None:
    """Mendapatkan data pengguna berdasarkan email (case-insensitive)."""
    users = _load_json(USERS_FILE, default={})
    email_clean = email.strip().lower()
    return users.get(email_clean)


def register_user(name: str, email: str, password: str) -> tuple[dict | None, str | None]:
    """Mendaftarkan akun baru ke database lokal."""
    init_users_db()
    users = _load_json(USERS_FILE, default={})
    email_clean = email.strip().lower()
    
    if email_clean in users:
        return None, "Alamat email ini sudah terdaftar. Silakan langsung masuk atau gunakan opsi Lupa Kata Sandi."
    
    user_record = {
        "id": f"reg-{secrets.randbelow(90000) + 10000}",
        "email": email_clean,
        "name": name.strip(),
        "password_hash": hash_password(password),
        "picture": f"https://api.dicebear.com/7.x/avataaars/svg?seed={name.strip().replace(' ', '')}",
        "created_at": datetime.datetime.now().isoformat(),
    }
    users[email_clean] = user_record
    _save_json(USERS_FILE, users)
    return user_record, None


def authenticate_user(email_or_username: str, password: str) -> tuple[dict | None, str | None]:
    """
    Otentikasi pengguna manual.
    Jika ada di database dan memiliki hash password, dicek.
    Jika belum ada di database tetapi format email valid, auto-register / izinkan untuk kemudahan tes.
    """
    init_users_db()
    users = _load_json(USERS_FILE, default={})
    key = email_or_username.strip().lower()

    # Cari berdasarkan email atau username
    target_user = None
    if key in users:
        target_user = users[key]
    else:
        for u in users.values():
            if u.get("name", "").strip().lower() == key or u.get("id", "").lower() == key:
                target_user = u
                break

    if target_user:
        stored_hash = target_user.get("password_hash")
        if stored_hash:
            if verify_password(password, stored_hash):
                return target_user, None
            else:
                return None, "Kata sandi yang Anda masukkan salah. Silakan periksa kembali atau gunakan menu Lupa Kata Sandi."
        else:
            # Pengguna tanpa password (misal login via google/demo), izinkan masuk
            return target_user, None

    # Jika pengguna belum pernah terdaftar sebelumnya, buatkan profil langsung
    uname = key.split("@")[0].replace(".", " ").title() if "@" in key else key.title()
    new_user = {
        "id": f"usr-{abs(hash(key)) % 100000}",
        "email": key if "@" in key else f"{key}@klinik.id",
        "name": uname,
        "password_hash": hash_password(password) if password else None,
        "picture": f"https://api.dicebear.com/7.x/avataaars/svg?seed={uname.replace(' ', '')}",
        "created_at": datetime.datetime.now().isoformat()
    }
    users[new_user["email"]] = new_user
    _save_json(USERS_FILE, users)
    return new_user, None


# ---------------------------------------------------------------------------
# Manajemen Token Pemulihan Kata Sandi
# ---------------------------------------------------------------------------
def create_password_reset_token(email: str, expiry_minutes: int = 30) -> str:
    """Membuat token unik untuk pemulihan kata sandi dengan masa aktif tertentu."""
    _ensure_data_dir()
    tokens = _load_json(TOKENS_FILE, default={})
    token = secrets.token_urlsafe(32)
    email_clean = email.strip().lower()

    now = time.time()
    expires_at = now + (expiry_minutes * 60)

    tokens[token] = {
        "token": token,
        "email": email_clean,
        "created_at": datetime.datetime.now().isoformat(),
        "expires_at": expires_at,
        "used": False
    }
    _save_json(TOKENS_FILE, tokens)
    return token


def verify_reset_token(token: str) -> dict | None:
    """Memverifikasi token pemulihan kata sandi (tidak kadaluwarsa dan belum digunakan)."""
    if not token or not isinstance(token, str):
        return None
    tokens = _load_json(TOKENS_FILE, default={})
    record = tokens.get(token)
    if not record:
        return None
    if record.get("used", False):
        return None
    if time.time() > record.get("expires_at", 0):
        return None
    return record


def complete_password_reset(token: str, new_password: str) -> tuple[bool, str]:
    """Mengubah kata sandi pengguna menggunakan token pemulihan yang valid."""
    token_record = verify_reset_token(token)
    if not token_record:
        return False, "Tautan pemulihan ini tidak valid atau sudah kedaluwarsa. Silakan ajukan permohonan baru."
    
    if len(new_password) < 6:
        return False, "Kata sandi baru minimal harus terdiri dari 6 karakter."

    email = token_record["email"]
    init_users_db()
    users = _load_json(USERS_FILE, default={})

    if email in users:
        users[email]["password_hash"] = hash_password(new_password)
        users[email]["updated_at"] = datetime.datetime.now().isoformat()
    else:
        # Jika akun belum ada di users.json, buatkan entri akunnya
        uname = email.split("@")[0].replace(".", " ").title()
        users[email] = {
            "id": f"usr-{abs(hash(email)) % 100000}",
            "email": email,
            "name": uname,
            "password_hash": hash_password(new_password),
            "picture": f"https://api.dicebear.com/7.x/avataaars/svg?seed={uname.replace(' ', '')}",
            "created_at": datetime.datetime.now().isoformat()
        }

    _save_json(USERS_FILE, users)

    # Tandai token sebagai used
    tokens = _load_json(TOKENS_FILE, default={})
    if token in tokens:
        tokens[token]["used"] = True
        tokens[token]["used_at"] = datetime.datetime.now().isoformat()
        _save_json(TOKENS_FILE, tokens)

    return True, "Kata sandi Anda berhasil diperbarui! Silakan masuk dengan kata sandi baru Anda."


# ---------------------------------------------------------------------------
# Pengiriman Email Pemulihan via SMTP
# ---------------------------------------------------------------------------
def get_app_base_url() -> str:
    """Menentukan URL dasar aplikasi untuk tautan pemulihan."""
    env_base = os.getenv("APP_BASE_URL", "").strip()
    if env_base:
        return env_base.rstrip("/")

    # Cek REDIRECT_URI
    redirect_uri = os.getenv("REDIRECT_URI", "").strip()
    if redirect_uri and "contoh" not in redirect_uri:
        parsed = urllib.parse.urlparse(redirect_uri)
        if parsed.netloc:
            return f"{parsed.scheme}://{parsed.netloc}"

    # Coba deteksi port streamlit saat ini
    try:
        import streamlit as st
        port = st.config.get_option("server.port")
        if port:
            return f"http://localhost:{port}"
    except Exception:
        pass

    return "http://localhost:8501"


def build_reset_email_html(user_name: str, to_email: str, reset_url: str) -> str:
    """Membuat template email HTML profesional bernuansa medis kardiovaskular."""
    return f"""<!DOCTYPE html>
<html lang="id">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>Pemulihan Kata Sandi Akun</title>
</head>
<body style="font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif; background-color: #f8fafc; margin: 0; padding: 24px; color: #1e293b;">
  <table width="100%" border="0" cellspacing="0" cellpadding="0" style="max-width: 600px; margin: 0 auto; background-color: #ffffff; border-radius: 16px; overflow: hidden; box-shadow: 0 10px 25px rgba(15, 23, 42, 0.08); border: 1px solid #e2e8f0;">
    
    <!-- Header Medis -->
    <tr>
      <td style="background: linear-gradient(135deg, #0284c7 0%, #2563eb 100%); padding: 36px 30px; text-align: center; color: #ffffff;">
        <div style="font-size: 40px; line-height: 1; margin-bottom: 12px;">❤️🩺</div>
        <h1 style="margin: 0; font-size: 22px; font-weight: 700; letter-spacing: -0.3px; color: #ffffff;">Sistem Cerdas Deteksi Jantung</h1>
        <p style="margin: 6px 0 0; font-size: 13px; color: #e0f2fe; font-weight: 500;">Predictive AI &times; Generative AI &mdash; Layanan Skrining Medis</p>
      </td>
    </tr>

    <!-- Konten Utama -->
    <tr>
      <td style="padding: 36px 32px; background-color: #ffffff;">
        <h2 style="margin: 0 0 16px; font-size: 19px; color: #0f172a; font-weight: 700;">Instruksi Pemulihan Kata Sandi</h2>
        
        <p style="font-size: 15px; line-height: 1.6; color: #334155; margin-top: 0;">
          Halo <b>{user_name}</b>,
        </p>
        <p style="font-size: 14px; line-height: 1.6; color: #475569;">
          Kami menerima permintaan untuk mengatur ulang kata sandi akun Anda yang terdaftar dengan alamat email: 
          <span style="font-weight: 600; color: #0369a1; background: #e0f2fe; padding: 2px 8px; border-radius: 6px; font-size: 13px;">{to_email}</span>.
        </p>
        <p style="font-size: 14px; line-height: 1.6; color: #475569;">
          Untuk melanjutkan pembuatan kata sandi baru, silakan klik tombol verifikasi di bawah ini:
        </p>

        <!-- Tombol Aksi Utama -->
        <table width="100%" border="0" cellspacing="0" cellpadding="0" style="margin: 30px 0 26px;">
          <tr>
            <td align="center">
              <a href="{reset_url}" target="_blank" style="display: inline-block; background: linear-gradient(135deg, #0284c7 0%, #1d4ed8 100%); color: #ffffff; text-decoration: none; font-size: 15px; font-weight: 600; padding: 15px 36px; border-radius: 12px; box-shadow: 0 4px 14px rgba(2, 132, 199, 0.35); letter-spacing: 0.2px;">
                🔐 Atur Ulang Kata Sandi Saya
              </a>
            </td>
          </tr>
        </table>

        <!-- Link Alternatif -->
        <div style="background-color: #f1f5f9; padding: 14px 16px; border-radius: 10px; border: 1px solid #e2e8f0; margin-bottom: 24px;">
          <p style="margin: 0 0 6px; font-size: 12px; color: #64748b; font-weight: 600;">Jika tombol di atas tidak dapat diklik, salin dan buka tautan berikut di browser Anda:</p>
          <a href="{reset_url}" target="_blank" style="font-size: 12px; color: #0284c7; word-break: break-all; text-decoration: underline; line-height: 1.4;">{reset_url}</a>
        </div>

        <!-- Peringatan Keamanan -->
        <table width="100%" border="0" cellspacing="0" cellpadding="0" style="background-color: #fffbeb; border-left: 4px solid #f59e0b; border-radius: 8px; padding: 14px 16px;">
          <tr>
            <td style="font-size: 13px; color: #92400e; line-height: 1.5;">
              ⏱️ <b>Masa Berlaku:</b> Tautan ini hanya berlaku selama <b>30 menit</b> demi keamanan akun Anda.<br>
              🛡️ Jika Anda <i>tidak pernah</i> meminta pengaturan ulang kata sandi, abaikan email ini. Akun dan data klinis Anda tetap aman.
            </td>
          </tr>
        </table>
      </td>
    </tr>

    <!-- Footer -->
    <tr>
      <td style="background-color: #f8fafc; padding: 22px 30px; text-align: center; border-top: 1px solid #e2e8f0; font-size: 12px; color: #94a3b8; line-height: 1.5;">
        <div style="margin-bottom: 6px;">
          <span style="font-weight: 600; color: #64748b;">🔒 Terenkripsi TLS 256-bit</span> &bull; 
          <span style="font-weight: 600; color: #64748b;">🏥 Kepatuhan Medis HIPAA</span> &bull; 
          <span style="font-weight: 600; color: #64748b;">🇮🇩 UU PDP No. 27/2022</span>
        </div>
        &copy; {datetime.datetime.now().year} Sistem Cerdas Deteksi Jantung. Hak cipta dilindungi undang-undang.<br>
        Email ini dikirim secara otomatis oleh sistem, mohon untuk tidak membalas email ini.
      </td>
    </tr>
  </table>
</body>
</html>
"""


def send_password_reset_email(to_email: str, reset_url: str, user_name: str | None = None) -> dict:
    """
    Mengirim email pemulihan kata sandi via SMTP.
    Mendukung konfigurasi Gmail SMTP (port 587 STARTTLS atau port 465 SSL)
    serta server SMTP standar lainnya yang dikonfigurasi pada .env.
    """
    if not user_name:
        clean_email = to_email.split("@")[0].replace(".", " ").title()
        user = get_user_by_email(to_email)
        user_name = user.get("name", clean_email) if user else clean_email

    smtp_server = os.getenv("SMTP_SERVER", "smtp.gmail.com").strip()
    smtp_port_raw = os.getenv("SMTP_PORT", "587").strip()
    smtp_port = int(smtp_port_raw) if smtp_port_raw.isdigit() else 587
    smtp_email = (os.getenv("SMTP_EMAIL", "") or os.getenv("SMTP_USER", "")).strip()
    smtp_password = (os.getenv("SMTP_PASSWORD", "") or os.getenv("SMTP_APP_PASSWORD", "")).strip()
    smtp_use_tls = os.getenv("SMTP_USE_TLS", "true").strip().lower() in ("true", "1", "yes")
    sender_name = os.getenv("SMTP_SENDER_NAME", "Sistem Cerdas Deteksi Jantung").strip()

    # Periksa apakah SMTP sudah dikonfigurasi
    if not smtp_email or not smtp_password or "contoh" in smtp_email or "xxxx" in smtp_password:
        return {
            "success": False,
            "status": "SMTP_NOT_CONFIGURED",
            "reset_url": reset_url,
            "to_email": to_email,
            "message": "Kredensial SMTP pengirim (SMTP_EMAIL & SMTP_PASSWORD) belum diisi di file .env."
        }

    # Susun email multipart
    msg = MIMEMultipart("alternative")
    msg["Subject"] = "🔐 Instruksi Pemulihan Kata Sandi Akun - Sistem Cerdas Deteksi Jantung"
    msg["From"] = f'"{sender_name}" <{smtp_email}>'
    msg["To"] = to_email

    # Plain text fallback
    plain_text = f"""Halo {user_name},

Kami menerima permintaan untuk mengatur ulang kata sandi akun Sistem Cerdas Deteksi Jantung Anda ({to_email}).

Silakan buka tautan berikut untuk membuat kata sandi baru:
{reset_url}

Tautan ini hanya berlaku selama 30 menit. Jika Anda tidak pernah meminta pemulihan ini, silakan abaikan pesan ini.

Salam,
Tim Sistem Cerdas Deteksi Jantung
"""
    html_content = build_reset_email_html(user_name, to_email, reset_url)

    msg.attach(MIMEText(plain_text, "plain", "utf-8"))
    msg.attach(MIMEText(html_content, "html", "utf-8"))

    # Proses koneksi dan pengiriman
    try:
        if smtp_port == 465:
            with smtplib.SMTP_SSL(smtp_server, smtp_port, timeout=15) as server:
                server.login(smtp_email, smtp_password)
                server.sendmail(smtp_email, [to_email], msg.as_string())
        else:
            with smtplib.SMTP(smtp_server, smtp_port, timeout=15) as server:
                server.ehlo()
                if smtp_use_tls:
                    server.starttls()
                    server.ehlo()
                server.login(smtp_email, smtp_password)
                server.sendmail(smtp_email, [to_email], msg.as_string())

        return {
            "success": True,
            "status": "SENT",
            "reset_url": reset_url,
            "to_email": to_email,
            "message": f"Email instruksi pemulihan kata sandi berhasil dikirim langsung ke {to_email}."
        }
    except smtplib.SMTPAuthenticationError as auth_err:
        return {
            "success": False,
            "status": "SMTP_AUTH_ERROR",
            "reset_url": reset_url,
            "to_email": to_email,
            "message": f"Autentikasi SMTP gagal: {auth_err}. Pastikan menggunakan 'App Password' Gmail 16-karakter, bukan password biasa."
        }
    except Exception as exc:
        return {
            "success": False,
            "status": "SMTP_ERROR",
            "reset_url": reset_url,
            "to_email": to_email,
            "message": f"Gagal mengirim email via SMTP ({type(exc).__name__}): {exc}"
        }


def request_password_reset(email: str) -> dict:
    """
    Menjalankan alur lengkap permintaan reset kata sandi:
    1. Membuat token unik 30-menit.
    2. Merangkai tautan pemulihan berbasis URL aplikasi aktif.
    3. Mengirimkan email verifikasi jika SMTP aktif, atau mengembalikan tautan darurat.
    """
    email_clean = email.strip().lower()
    token = create_password_reset_token(email_clean)
    base_url = get_app_base_url()
    reset_url = f"{base_url}/?reset_token={token}&email={urllib.parse.quote(email_clean)}"

    user = get_user_by_email(email_clean)
    user_name = user.get("name") if user else email_clean.split("@")[0].replace(".", " ").title()

    send_result = send_password_reset_email(to_email=email_clean, reset_url=reset_url, user_name=user_name)
    send_result["token"] = token
    send_result["email"] = email_clean
    return send_result
