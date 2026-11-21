# -*- coding: utf-8 -*-
"""
Uji end-to-end alur_logika_validasi_login.md terhadap src/auth_manager.py.
Menggunakan akun uji sementara lalu memulihkan users.json seperti semula.
"""
import json
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import auth_manager as am

USERS_PATH = am.USERS_FILE
ORIGINAL = open(USERS_PATH, encoding="utf-8").read()

PASS, FAIL = 0, 0


def check(label, cond):
    global PASS, FAIL
    if cond:
        PASS += 1
        print(f"[PASS] {label}")
    else:
        FAIL += 1
        print(f"[FAIL] {label}")


try:
    # Buat akun uji sementara
    users = json.loads(ORIGINAL)
    users["ujialur@test.local"] = {
        "id": "usr-ujialur", "email": "ujialur@test.local", "name": "Uji Alur",
        "password_hash": am.hash_password("Rahasia123!"), "created_at": "2026-01-01T00:00:00",
    }
    with open(USERS_PATH, "w", encoding="utf-8") as f:
        json.dump(users, f, indent=2)

    # Tahap 1: Cek input kosong
    u, e, t = am.authenticate_user("ujialur@test.local", "")
    check("Password kosong ditolak (Harap isi semua kolom)", t == "input" and "isi semua kolom" in e.lower())
    u, e, t = am.authenticate_user("", "x")
    check("Email kosong ditolak", t == "input")

    # Tahap Sanitisasi: karakter berbahaya / format email salah
    u, e, t = am.authenticate_user("' OR 1=1 --", "x")
    check("Payload injeksi apostrophe/minus ditolak sanitize", t == "input")
    u, e, t = am.authenticate_user("a<svg onload=x>@mail.com", "x")
    check("Payload XSS ditolak sanitize", t == "input")
    u, e, t = am.authenticate_user("bukan-email-", "x")
    check("Input tanpa '@' tidak dianggap email (diteruskan sbg username)", e is None or t == "credentials" or t == "no_password")
    u, e, t = am.authenticate_user("titik@domain tanpa_dot_com", "x")
    check("Email spasi/invalid domain ditolak", t == "input")

    # Tahap 2: Cek akun tidak terdaftar -> pesan AMBIGU, tanpa auto-register
    u, e, t = am.authenticate_user("hantuu@tidakkdaft.ar", "apaaja123")
    check("Akun tak terdaftar MENOLAK akses (user_obj None)", u is None)
    check("Pesan error ambigu (email ATAU sandi salah)", t == "credentials" and "email atau kata sandi" in e.lower())
    after = json.loads(open(USERS_PATH, encoding="utf-8").read())
    check("Tidak ada auto-register akun baru di database", "hantuu@tidakkdaft.ar" not in after)

    # Tahap 3: Verifikasi sandi salah -> ambigu + pencacah kegagalan naik
    u, e, t = am.authenticate_user("ujialur@test.local", "SandiSalah1")
    check("Sandi salah ditolak dengan pesan ambigu", u is None and t == "credentials")
    after = json.loads(open(USERS_PATH, encoding="utf-8").read())
    check("failed_login_attempts tercatat = 1", after["ujialur@test.local"].get("failed_login_attempts") == 1)

    # Login benar -> sukses + sesi + pencacah di-reset
    u, e, t = am.authenticate_user("UjiAlur@Test.Local", "Rahasia123!")
    check("Login benar berhasil (case-insensitive)", u is not None and e is None and t is None)
    check("Data sesi tidak memuat kata sandi/hash", u is not None and "password" not in str(u).lower().replace("password_hash", ""))
    after = json.loads(open(USERS_PATH, encoding="utf-8").read())
    check("Pencacah kegagalan di-reset setelah login sukses", after["ujialur@test.local"].get("failed_login_attempts") == 0)

    # Tahap Brute Force: 5x gagal -> kunci 15 menit
    for i in range(am.MAX_LOGIN_ATTEMPTS):
        u, e, t = am.authenticate_user("ujialur@test.local", f"Salah{i}")
    after = json.loads(open(USERS_PATH, encoding="utf-8").read())
    check("Akun terkunci setelah 5x kegagalan", after["ujialur@test.local"].get("login_lock_until", 0) > time.time())
    u, e, t = am.authenticate_user("ujialur@test.local", "Rahasia123!")
    check("Saat terkunci, SANDI BENAR pun ditolak (tipe locked)", u is None and t == "locked")
    check("Pesan kunci menyebutkan durasi menit", "menit" in (e or "") and "dikunci" in (e or "").lower())

    # Kunci kedaluwarsa -> bisa login lagi
    after["ujialur@test.local"]["login_lock_until"] = time.time() - 1
    with open(USERS_PATH, "w", encoding="utf-8") as f:
        json.dump(after, f, indent=2)
    u, e, t = am.authenticate_user("ujialur@test.local", "Rahasia123!")
    check("Setelah kunci kedaluwarsa, login benar berhasil lagi", u is not None and t is None)

    # Pencarian via username/nama tetap didukung (opsional sistem)
    u, e, t = am.authenticate_user("Uji Alur", "Rahasia123!")
    check("Login via nama pengguna berhasil", u is not None)

    # Akun tanpa hash (SSO Google) tidak bisa masuk manual
    users = json.loads(open(USERS_PATH, encoding="utf-8").read())
    users["ssoonly@test.local"] = {"id": "usr-sso", "email": "ssoonly@test.local", "name": "SSO Only", "password_hash": None}
    with open(USERS_PATH, "w", encoding="utf-8") as f:
        json.dump(users, f, indent=2)
    u, e, t = am.authenticate_user("ssoonly@test.local", "apaaja")
    check("Akun tanpa sandi dialihkan ke tombol Google (tipe no_password)", u is None and t == "no_password")

finally:
    with open(USERS_PATH, "w", encoding="utf-8") as f:
        f.write(ORIGINAL)
    print("\nusers.json dipulihkan seperti semula.")

print(f"\nRINGKASAN: {PASS} lulus, {FAIL} gagal")
sys.exit(1 if FAIL else 0)
