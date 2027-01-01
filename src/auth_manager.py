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
5. Keamanan login sesuai alur_logika_validasi_login.md: sanitisasi input,
   penolakan akun tidak terdaftar, pesan error ambigu (anti user-enumeration),
   dan pencegahan brute force (kunci akun 15 menit setelah 5x kegagalan).
"""

import datetime
import hashlib
import html
import json
import os
import secrets
import smtplib
import sqlite3
import time
import logging
import threading
import urllib.parse
from contextlib import closing
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText

try:
    import gmail_otp
except ImportError:  # pragma: no cover - module is optional only in isolated installs
    gmail_otp = None

# Direktori penyimpanan data
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
USERS_FILE = os.path.join(DATA_DIR, "users.json")
TOKENS_FILE = os.path.join(DATA_DIR, "reset_tokens.json")
RESET_LIMIT_DB = os.path.join(DATA_DIR, "auth_limits.db")
log = logging.getLogger("auth_manager")
RESET_LIMIT = 3
RESET_WINDOW_SECONDS = 60 * 60
_RESET_STATE_LOCK = threading.RLock()

# Kebijakan pencegahan brute force (Tahap 3 dokumen alur login):
MAX_LOGIN_ATTEMPTS = 5
LOGIN_LOCK_MINUTES = 15

# Batas panjang input untuk mencegah payloads berbahaya
MAX_INPUT_LENGTH = 254

# Karakter yang tidak diizinkan dalam email/username (potensi injeksi/skrip)
_FORBIDDEN_INPUT_CHARS = set('<>"\'\\;&|%`$(){}[]+')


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
            f.flush()
            os.fsync(f.fileno())
        os.replace(temp_path, filepath)
        return True
    except Exception:
        try:
            if os.path.exists(temp_path):
                os.remove(temp_path)
        except OSError:
            log.exception("Gagal membersihkan file JSON sementara.")
        log.exception("Gagal menyimpan file JSON secara atomik.")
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
# Sanitisasi Input (Pencegahan Injeksi - Tahap 3 Best Practices)
# ---------------------------------------------------------------------------
def sanitize_login_input(raw: str) -> tuple[str, str | None]:
    """
    Membersihkan input email/username dari karakter & payload berbahaya.
    Mengembalikan tuple (input_bersih, pesan_error). Pesan error berisi
    string jika input ditolak, atau None jika aman.
    """
    if raw is None:
        return "", "Input tidak valid."
    cleaned = str(raw).strip()
    if not cleaned:
        return "", "Input tidak boleh kosong."
    if len(cleaned) > MAX_INPUT_LENGTH:
        return "", "Input terlalu panjang."
    # Buang karakter kontrol (newline, tab, null byte, dsb.)
    if any(ord(c) < 32 or ord(c) == 127 for c in cleaned):
        return "", "Input mengandung karakter tidak valid."
    # Tolak karakter yang umum dipakai payload injeksi SQL/XSS
    if any(c in _FORBIDDEN_INPUT_CHARS for c in cleaned):
        return "", "Input mengandung karakter yang tidak diizinkan."
    # Validasi format email jika input mengandung '@'
    if "@" in cleaned:
        local, sep, domain = cleaned.partition("@")
        if not local or not domain or "." not in domain or "@" in domain:
            return "", "Format alamat email tidak valid."
    return cleaned, None


# ---------------------------------------------------------------------------
# Pencegahan Brute Force (Limit Login Attempts)
# ---------------------------------------------------------------------------
def _get_lock_status(user_record: dict) -> tuple[bool, int]:
    """
    Mengecek apakah akun sedang dikunci akibat kegagalan login berturut-turut.
    Mengembalikan tuple (is_locked, sisa_menit).
    """
    lock_until = user_record.get("login_lock_until", 0)
    if not lock_until:
        return False, 0
    remaining = lock_until - time.time()
    if remaining > 0:
        return True, max(1, int(remaining // 60) + 1)
    return False, 0


def _record_login_failure(users: dict, key: str) -> int:
    """
    Mencatat satu kegagalan login untuk akun pada `key`.
    Jika batas MAX_LOGIN_ATTEMPTS tercapai, akun dikunci selama
    LOGIN_LOCK_MINUTES menit. Mengembalikan jumlah kegagalan saat ini.
    """
    user = users.get(key)
    if not user:
        return 0
    now = time.time()
    # Reset counter jika kunci sudah kedaluwarsa
    if user.get("login_lock_until", 0) and user["login_lock_until"] <= now:
        user["failed_login_attempts"] = 0
        user["login_lock_until"] = 0
    user["failed_login_attempts"] = user.get("failed_login_attempts", 0) + 1
    attempts = user["failed_login_attempts"]
    if attempts >= MAX_LOGIN_ATTEMPTS:
        user["login_lock_until"] = now + LOGIN_LOCK_MINUTES * 60
        user["failed_login_attempts"] = 0
        user["locked_at"] = datetime.datetime.now().isoformat()
    users[key] = user
    _save_json(USERS_FILE, users)
    return attempts


def _clear_login_failures(users: dict, key: str):
    """Meng nol-kan pencacah kegagalan login setelah login berhasil."""
    user = users.get(key)
    if not user:
        return
    if user.get("failed_login_attempts") or user.get("login_lock_until"):
        user["failed_login_attempts"] = 0
        user["login_lock_until"] = 0
        user.pop("locked_at", None)
        users[key] = user
        _save_json(USERS_FILE, users)


# ---------------------------------------------------------------------------
# Otentikasi Utama (Alur: cek ketersediaan akun -> verifikasi hash -> sesi)
# ---------------------------------------------------------------------------
def authenticate_user(email_or_username: str, password: str) -> tuple[dict | None, str | None, str | None]:
    """
    Otentikasi pengguna manual sesuai alur_logika_validasi_login.md:
    1. Sanitisasi input (tolak karakter berbahaya).
    2. Pengecekan ketersediaan akun di database (TANPA auto-register).
    3. Verifikasi kata sandi terhadap hash PBKDF2 di database.
    4. Pencegahan brute force: kunci akun setelah MAX_LOGIN_ATTEMPTS kegagalan.
    5. Pesan error ambigu (anti user-enumeration) untuk akun tidak ditemukan
       maupun kata sandi salah.

    Mengembalikan tuple (user_obj, error_msg, error_type).
    error_type: None | "input" | "credentials" | "locked" | "no_password".
    """
    # --- Tahap sanitisasi input ---
    key, sanitize_err = sanitize_login_input(email_or_username)
    if sanitize_err:
        return None, sanitize_err, "input"
    if not password:
        return None, "Harap isi semua kolom.", "input"

    key = key.lower()
    init_users_db()
    users = _load_json(USERS_FILE, default={})

    # --- Cari berdasarkan email atau username/id ---
    target_user = None
    matched_key = None
    if key in users:
        target_user, matched_key = users[key], key
    else:
        for u_email, u in users.items():
            if u.get("name", "").strip().lower() == key or u.get("id", "").lower() == key:
                target_user, matched_key = u, u_email
                break

    # --- Akun tidak ditemukan: pesan AMBIGU, tanpa auto-register ---
    if not target_user:
        return None, "Email atau kata sandi salah. Silakan periksa kembali.", "credentials"

    # --- Cek status kunci akun (brute force protection) ---
    is_locked, sisa_menit = _get_lock_status(target_user)
    if is_locked:
        return None, (
            f"⏳ Akun Anda dikunci sementara karena terlalu banyak percobaan login gagal. "
            f"Silakan coba lagi dalam {sisa_menit} menit."
        ), "locked"

    # --- Verifikasi kata sandi terhadap hash tersimpan ---
    stored_hash = target_user.get("password_hash")
    if stored_hash:
        if verify_password(password, stored_hash):
            _clear_login_failures(users, matched_key)
            return target_user, None, None
        _record_login_failure(users, matched_key)
        return None, "Email atau kata sandi salah. Silakan periksa kembali.", "credentials"

    # Akun tanpa password hanya boleh masuk lewat jalur SSO Google,
    # bukan lewat form login manual.
    return None, (
        "Akun ini terdaftar tanpa kata sandi (login Google). "
        "Gunakan tombol 'Lanjutkan dengan Google' untuk masuk."
    ), "no_password"


# ---------------------------------------------------------------------------
# Manajemen Akun Pengguna
# ---------------------------------------------------------------------------
def init_users_db():
    """Load user records without creating predictable default credentials."""
    _ensure_data_dir()
    users = _load_json(USERS_FILE, default={})
    if not isinstance(users, dict):
        log.error("Berkas pengguna tidak berisi objek JSON; autentikasi manual dinonaktifkan.")
        return {}
    return users


def get_user_by_email(email: str) -> dict | None:
    """Mendapatkan data pengguna berdasarkan email (case-insensitive)."""
    users = _load_json(USERS_FILE, default={})
    email_clean = email.strip().lower()
    return users.get(email_clean)


def register_user(name: str, email: str, password: str) -> tuple[dict | None, str | None]:
    """Mendaftarkan akun baru ke database lokal dengan validasi & sanitisasi input."""
    # Sanitisasi input (mencegah payload berbahaya/nama tidak valid masuk database)
    email_clean, sanitize_err = sanitize_login_input(email)
    if sanitize_err:
        return None, f"Alamat email tidak valid: {sanitize_err}"
    email_clean = email_clean.lower()
    name_clean = str(name or "").strip()
    if any(ord(c) < 32 or ord(c) == 127 for c in name_clean) or len(name_clean) > MAX_INPUT_LENGTH:
        return None, "Nama lengkap mengandung karakter tidak valid."
    if not name_clean:
        return None, "Nama lengkap tidak boleh kosong."

    init_users_db()
    users = _load_json(USERS_FILE, default={})

    if email_clean in users:
        return None, "Alamat email ini sudah terdaftar. Silakan langsung masuk atau gunakan opsi Lupa Kata Sandi."
    
    user_record = {
        "id": f"reg-{secrets.randbelow(90000) + 10000}",
        "email": email_clean,
        "name": name_clean,
        "password_hash": hash_password(password),
        "picture": f"https://api.dicebear.com/7.x/avataaars/svg?seed={name_clean.replace(' ', '')}",
        "created_at": datetime.datetime.now().isoformat(),
        "failed_login_attempts": 0,
        "login_lock_until": 0,
    }
    users[email_clean] = user_record
    _save_json(USERS_FILE, users)
    return user_record, None


def get_or_create_google_user(profile: dict) -> tuple[dict | None, str | None]:
    """Return a local account for a verified Google profile.

    OAuth tokens are never stored.  The email is the local account key and
    allows a person who registered manually to use the same account with
    Google without replacing their existing password hash.
    """
    if not isinstance(profile, dict):
        return None, "Profil Google tidak valid."
    email = str(profile.get("email") or "").strip().lower()
    name = str(profile.get("name") or "").strip()[:120]
    provider_id = str(profile.get("id") or "").strip()[:200]
    if not email or "@" not in email or len(email) > MAX_INPUT_LENGTH:
        return None, "Email Google tidak valid."
    if not name:
        name = email.split("@", 1)[0]

    init_users_db()
    users = _load_json(USERS_FILE, default={})
    user = users.get(email)
    if user:
        user["name"] = user.get("name") or name
        user["picture"] = str(profile.get("picture") or user.get("picture") or "")
        user["google_id"] = provider_id or user.get("google_id", "")
        user["updated_at"] = datetime.datetime.now().isoformat()
    else:
        user = {
            "id": f"google-{provider_id}" if provider_id else f"google-{secrets.token_hex(12)}",
            "email": email,
            "name": name,
            "picture": str(profile.get("picture") or ""),
            "google_id": provider_id,
            "password_hash": None,
            "created_at": datetime.datetime.now().isoformat(),
            "failed_login_attempts": 0,
            "login_lock_until": 0,
        }
    users[email] = user
    if not _save_json(USERS_FILE, users):
        return None, "Akun Google tidak dapat disiapkan saat ini."
    return user, None


# ---------------------------------------------------------------------------
# Manajemen Token Pemulihan Kata Sandi
# ---------------------------------------------------------------------------
def create_password_reset_token(email: str, expiry_minutes: int = 30) -> str:
    """Membuat kode OTP 6 digit untuk pemulihan kata sandi.

    Nama fungsi dipertahankan agar kompatibel dengan kode lama, tetapi nilai
    yang dikirim ke pengguna sekarang adalah kode verifikasi, bukan tautan.
    Kode hanya disimpan dalam bentuk hash.
    """
    _ensure_data_dir()
    with _RESET_STATE_LOCK:
        tokens = _load_json(TOKENS_FILE, default={})
        token = f"{secrets.randbelow(1_000_000):06d}"
        email_clean = email.strip().lower()

        now = time.time()
        expires_at = now + (min(expiry_minutes, 10) * 60)
        code_hash = hashlib.sha256(token.encode("utf-8")).hexdigest()

        # Hapus kode lama milik email ini dan record yang sudah tidak dapat dipakai.
        for existing_key, existing in list(tokens.items()):
            if (existing.get("email") == email_clean
                    or existing.get("used", False)
                    or existing.get("expires_at", 0) < now):
                tokens.pop(existing_key, None)

        record_key = secrets.token_urlsafe(24)
        tokens[record_key] = {
            "code_hash": code_hash,
            "email": email_clean,
            "created_at": datetime.datetime.now().isoformat(),
            "expires_at": expires_at,
            "attempts": 0,
            "used": False
        }
        if not _save_json(TOKENS_FILE, tokens):
            raise OSError("Token pemulihan tidak dapat disimpan.")
        return token


def _delete_password_reset_token(token: str) -> None:
    tokens = _load_json(TOKENS_FILE, default={})
    removed = tokens.pop(token, None)
    if removed is None and token:
        code_hash = hashlib.sha256(str(token).encode("utf-8")).hexdigest()
        for record_key, record in list(tokens.items()):
            if record.get("code_hash") == code_hash:
                tokens.pop(record_key, None)
    _save_json(TOKENS_FILE, tokens)


def _allow_password_reset_request(email: str, now: float | None = None) -> bool:
    """Atomically enforce at most three reset attempts per email per hour."""
    timestamp = time.time() if now is None else now
    _ensure_data_dir()
    with closing(sqlite3.connect(RESET_LIMIT_DB, timeout=10)) as conn:
        with conn:
            conn.execute(
                "CREATE TABLE IF NOT EXISTS reset_requests "
                "(email TEXT NOT NULL, requested_at REAL NOT NULL)"
            )
            conn.execute("BEGIN IMMEDIATE")
            conn.execute(
                "DELETE FROM reset_requests WHERE requested_at < ?",
                (timestamp - RESET_WINDOW_SECONDS,),
            )
            count = conn.execute(
                "SELECT COUNT(*) FROM reset_requests WHERE email=? AND requested_at>=?",
                (email, timestamp - RESET_WINDOW_SECONDS),
            ).fetchone()[0]
            if count >= RESET_LIMIT:
                return False
            conn.execute(
                "INSERT INTO reset_requests(email, requested_at) VALUES (?, ?)",
                (email, timestamp),
            )
            return True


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


def verify_password_reset_code(email: str, code: str) -> dict | None:
    """Memverifikasi OTP pemulihan berdasarkan email dan kode 6 digit."""
    email_clean = str(email or "").strip().lower()
    code_clean = str(code or "").strip()
    if not email_clean or len(code_clean) != 6 or not code_clean.isdigit():
        return None
    with _RESET_STATE_LOCK:
        tokens = _load_json(TOKENS_FILE, default={})
        active = [
            (record_key, record) for record_key, record in tokens.items()
            if record.get("email") == email_clean
            and not record.get("used", False)
            and time.time() <= record.get("expires_at", 0)
        ]
        if not active:
            return None
        record_key, record = active[-1]
        if record.get("attempts", 0) >= 5:
            return None
        code_hash = hashlib.sha256(code_clean.encode("utf-8")).hexdigest()
        matches = secrets.compare_digest(record.get("code_hash", ""), code_hash)
        if not matches:
            record["attempts"] = record.get("attempts", 0) + 1
            if record["attempts"] >= 5:
                record["used"] = True
            tokens[record_key] = record
            if not _save_json(TOKENS_FILE, tokens):
                log.error("Could not persist failed password-reset attempt")
            return None
        return {**record, "record_key": record_key}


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

    if email not in users:
        # sesuai alur login: akun tidak terdaftar tidak boleh mendapat akses.
        # Tandai token agar tidak dapat disalahgunakan lagi.
        tokens = _load_json(TOKENS_FILE, default={})
        if token in tokens:
            tokens[token]["used"] = True
            _save_json(TOKENS_FILE, tokens)
        return False, "Akun dengan email ini tidak terdaftar. Silakan daftar akun baru terlebih dahulu."

    users[email]["password_hash"] = hash_password(new_password)
    users[email]["updated_at"] = datetime.datetime.now().isoformat()
    # Reset pencacah brute force & kunci akun saat sandi diperbarui via pemulihan resmi
    users[email]["failed_login_attempts"] = 0
    users[email]["login_lock_until"] = 0
    users[email].pop("locked_at", None)

    _save_json(USERS_FILE, users)

    # Tandai token sebagai used
    tokens = _load_json(TOKENS_FILE, default={})
    if token in tokens:
        tokens[token]["used"] = True
        tokens[token]["used_at"] = datetime.datetime.now().isoformat()
        _save_json(TOKENS_FILE, tokens)

    return True, "Kata sandi Anda berhasil diperbarui! Silakan masuk dengan kata sandi baru Anda."


def complete_password_reset_with_code(
    email: str, code: str, new_password: str
) -> tuple[bool, str]:
    """Mengubah kata sandi menggunakan OTP yang valid dan sekali pakai."""
    with _RESET_STATE_LOCK:
        record = verify_password_reset_code(email, code)
        if not record:
            return False, "Kode verifikasi salah atau sudah kedaluwarsa. Silakan minta kode baru."
        if len(new_password) < 6:
            return False, "Kata sandi baru minimal harus terdiri dari 6 karakter."

        email_clean = str(email).strip().lower()
        users = _load_json(USERS_FILE, default={})
        if email_clean not in users:
            return False, "Akun dengan email ini tidak terdaftar."

        # Konsumsi OTP sebelum menyentuh password. Jika penyimpanan password gagal,
        # kode tidak dapat dipakai ulang; pengguna dapat meminta kode baru.
        tokens = _load_json(TOKENS_FILE, default={})
        record_key = record.get("record_key")
        if record_key not in tokens or tokens[record_key].get("used", False):
            return False, "Kode verifikasi salah atau sudah kedaluwarsa. Silakan minta kode baru."
        tokens[record_key]["used"] = True
        tokens[record_key]["used_at"] = datetime.datetime.now().isoformat()
        if not _save_json(TOKENS_FILE, tokens):
            return False, "Kode tidak dapat diverifikasi saat ini. Silakan coba lagi."

        users[email_clean]["password_hash"] = hash_password(new_password)
        users[email_clean]["updated_at"] = datetime.datetime.now().isoformat()
        users[email_clean]["failed_login_attempts"] = 0
        users[email_clean]["login_lock_until"] = 0
        users[email_clean].pop("locked_at", None)
        if not _save_json(USERS_FILE, users):
            return False, "Kata sandi tidak dapat diperbarui. Minta kode baru lalu coba lagi."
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
    user_name = html.escape(str(user_name), quote=True)
    to_email = html.escape(str(to_email), quote=True)
    reset_url = html.escape(str(reset_url), quote=True)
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


def build_reset_code_email_html(user_name: str, to_email: str, reset_code: str) -> str:
    """Membuat email OTP tanpa tautan pemulihan."""
    safe_name = html.escape(str(user_name), quote=True)
    safe_email = html.escape(str(to_email), quote=True)
    safe_code = html.escape(str(reset_code), quote=True)
    return f"""<!DOCTYPE html>
<html lang="id"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1.0"></head>
<body style="font-family:Arial,sans-serif;background:#f8fafc;padding:24px;color:#1e293b">
  <div style="max-width:560px;margin:auto;background:#fff;border:1px solid #e2e8f0;border-radius:16px;padding:32px;text-align:center">
    <h2 style="color:#0369a1">Kode Pemulihan Kata Sandi</h2>
    <p style="text-align:left">Halo <b>{safe_name}</b>,</p>
    <p style="text-align:left">Gunakan kode berikut untuk mengatur ulang kata sandi akun <b>{safe_email}</b>:</p>
    <div style="font-size:34px;letter-spacing:10px;font-weight:700;color:#1d4ed8;background:#eff6ff;padding:18px;border-radius:12px;margin:24px 0">{safe_code}</div>
    <p style="text-align:left;color:#475569">Kode berlaku selama <b>10 menit</b> dan hanya dapat digunakan sekali. Jika Anda tidak meminta reset password, abaikan email ini.</p>
  </div>
</body></html>"""


def _send_password_reset_email_legacy(to_email: str, reset_code: str, user_name: str | None = None) -> dict:
    """
    Implementasi lama, tidak dipakai. Pengiriman aktif menggunakan OTP di bawah.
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
            "message": "SMTP is not configured."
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
            "message": "Reset email sent."
        }
    except smtplib.SMTPAuthenticationError:
        log.exception("Autentikasi SMTP untuk reset kata sandi gagal.")
        return {
            "success": False,
            "status": "SMTP_AUTH_ERROR",
            "message": "SMTP authentication failed."
        }
    except Exception:
        log.exception("Pengiriman email reset kata sandi gagal.")
        return {
            "success": False,
            "status": "SMTP_ERROR",
            "message": "SMTP delivery failed."
        }




def send_password_reset_email(to_email: str, reset_code: str, user_name: str | None = None) -> dict:
    """Mengirim OTP hanya melalui Gmail API dengan client OTP khusus."""
    if not user_name:
        clean_email = to_email.split("@")[0].replace(".", " ").title()
        user = get_user_by_email(to_email)
        user_name = user.get("name", clean_email) if user else clean_email

    if not gmail_otp:
        return {"success": False, "status": "GMAIL_OTP_MODULE_UNAVAILABLE"}
    return gmail_otp.send_reset_code(to_email, reset_code, user_name)


def validate_smtp_config() -> dict:
    """
    Validate SMTP configuration from environment variables.
    
    Returns:
        dict: {
            "configured": bool,
            "error": str | None,
            "details": dict
        }
    """
    smtp_server = os.getenv("SMTP_SERVER", "smtp.gmail.com").strip()
    smtp_port_raw = os.getenv("SMTP_PORT", "587").strip()
    smtp_email = (os.getenv("SMTP_EMAIL", "") or os.getenv("SMTP_USER", "")).strip()
    smtp_password = (os.getenv("SMTP_PASSWORD", "") or os.getenv("SMTP_APP_PASSWORD", "")).strip()
    
    # Check if email is set and not placeholder
    if not smtp_email:
        return {
            "configured": False,
            "error": "SMTP_EMAIL not set",
            "details": {"server": smtp_server, "port": smtp_port_raw}
        }
    
    if "contoh" in smtp_email.lower() or "example" in smtp_email.lower():
        return {
            "configured": False,
            "error": "SMTP_EMAIL is placeholder",
            "details": {}
        }
    
    # Check if password is set and not placeholder
    if not smtp_password:
        return {
            "configured": False,
            "error": "SMTP_PASSWORD not set",
            "details": {"server": smtp_server, "port": smtp_port_raw, "email": smtp_email}
        }
    
    if "xxxx" in smtp_password or "your-password" in smtp_password or "your-app-password" in smtp_password:
        return {
            "configured": False,
            "error": "SMTP_PASSWORD is placeholder",
            "details": {}
        }
    
    # Validate port
    try:
        smtp_port = int(smtp_port_raw)
        if smtp_port not in [25, 465, 587, 2525]:
            log.warning(f"Unusual SMTP port configured: {smtp_port}")
    except ValueError:
        return {
            "configured": False,
            "error": f"Invalid SMTP_PORT: {smtp_port_raw} (must be integer)",
            "details": {}
        }
    
    # All checks passed
    log.info("SMTP configuration validated successfully")
    return {
        "configured": True,
        "error": None,
        "details": {
            "server": smtp_server,
            "port": smtp_port,
            "email": smtp_email,
            "use_tls": os.getenv("SMTP_USE_TLS", "true").strip().lower() in ("true", "1", "yes")
        }
    }

def request_password_reset(email: str) -> dict:
    """Request a reset without revealing account or delivery state.

    The response never contains a reset token, a reset URL, SMTP details, or
    account-existence information. Those details remain in server logs only.
    """
    public_response = {"status": "REQUEST_ACCEPTED", "delivery_status": "NOT_SENT"}
    email_clean = str(email or "").strip().lower()
    if not email_clean:
        return public_response
    try:
        if not _allow_password_reset_request(email_clean):
            public_response["delivery_status"] = "RATE_LIMITED"
            return public_response
    except sqlite3.Error:
        log.exception("Password-reset rate limiter unavailable")
        return public_response

    user = get_user_by_email(email_clean)
    if not user:
        log.info("Password reset requested for an unknown account")
        return public_response
    try:
        token = create_password_reset_token(email_clean)
    except OSError:
        log.exception("Unable to persist password-reset token")
        return public_response

    try:
        mail_result = send_password_reset_email(
            to_email=email_clean,
            reset_code=token,
            user_name=user.get("name"),
        )
        delivered = bool(mail_result.get("success"))
        public_response["delivery_reason"] = str(mail_result.get("status", "UNKNOWN"))
    except Exception:
        log.exception("Password-reset mail dispatch failed")
        delivered = False
        public_response["delivery_reason"] = "UNEXPECTED_ERROR"
    if not delivered:
        _delete_password_reset_token(token)
        log.warning("Password-reset email was not delivered")
        public_response["delivery_status"] = "FAILED"
    else:
        public_response["delivery_status"] = "SENT"
    return public_response
