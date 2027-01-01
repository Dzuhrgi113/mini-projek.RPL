"""Authorize the dedicated Gmail OTP sender and save its refresh token to .env.

Before running, register http://127.0.0.1:8765/ as an Authorized redirect URI
on the dedicated Gmail OTP OAuth web client in Google Cloud Console.
"""

from __future__ import annotations

import os
import secrets
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from dotenv import load_dotenv

load_dotenv(ROOT / ".env", override=True)
import gmail_otp

REDIRECT_URI = os.getenv("GMAIL_OTP_REDIRECT_URI", gmail_otp.DEFAULT_REDIRECT_URI).strip()
parsed_redirect = urlparse(REDIRECT_URI)
if parsed_redirect.scheme != "http" or parsed_redirect.hostname != "127.0.0.1" or parsed_redirect.port != 8765 or parsed_redirect.path != "/":
    raise SystemExit("Setup ini hanya menerima GMAIL_OTP_REDIRECT_URI=http://127.0.0.1:8765/")

sender_email = os.getenv("GMAIL_OTP_SENDER_EMAIL", "").strip()
if not sender_email:
    sender_email = input("Alamat Gmail pengirim OTP (akun test user): ").strip()
if "@" not in sender_email:
    raise SystemExit("Alamat Gmail pengirim tidak valid.")

state = secrets.token_urlsafe(32)
authorization = gmail_otp.authorization_url(state)
if not authorization:
    raise SystemExit("GMAIL_OTP_CLIENT_ID/SECRET belum terkonfigurasi di .env.")

callback_result: dict[str, str] = {}
callback_event = threading.Event()


class CallbackHandler(BaseHTTPRequestHandler):
    def do_GET(self) -> None:  # noqa: N802
        params = parse_qs(urlparse(self.path).query)
        received_state = (params.get("state") or [""])[0]
        code = (params.get("code") or [""])[0]
        error = (params.get("error") or [""])[0]
        if not secrets.compare_digest(received_state, state):
            callback_result["error"] = "State OAuth tidak cocok. Ulangi setup."
            status, body = 400, "State tidak cocok. Kamu bisa menutup tab ini."
        elif error:
            callback_result["error"] = "Izin Gmail OTP tidak diberikan."
            status, body = 400, "Izin tidak diberikan. Kamu bisa menutup tab ini."
        elif code:
            callback_result["code"] = code
            status, body = 200, "Izin Gmail OTP diterima. Kembali ke terminal untuk menyelesaikan setup."
        else:
            callback_result["error"] = "Callback OAuth tidak berisi authorization code."
            status, body = 400, "Callback tidak valid. Kamu bisa menutup tab ini."
        callback_event.set()
        self.send_response(status)
        self.send_header("Content-Type", "text/plain; charset=utf-8")
        self.end_headers()
        self.wfile.write(body.encode("utf-8"))

    def log_message(self, *_args) -> None:
        return


server = HTTPServer(("127.0.0.1", 8765), CallbackHandler)
server_thread = threading.Thread(target=server.serve_forever, daemon=True)
server_thread.start()
print("\nBuka URL ini, login dengan akun pengirim, lalu setujui izin Gmail:")
print(authorization)
if not callback_event.wait(timeout=600):
    server.shutdown()
    server_thread.join(timeout=5)
    server.server_close()
    raise SystemExit("Callback tidak diterima dalam 10 menit. Pastikan terminal setup tetap berjalan.")
server.shutdown()
server_thread.join(timeout=5)
server.server_close()

if "code" not in callback_result:
    raise SystemExit(callback_result.get("error", "Callback tidak diterima dalam 5 menit."))

tokens = gmail_otp.exchange_authorization_code(callback_result["code"])
if not tokens or not tokens.get("refresh_token"):
    raise SystemExit("Google tidak memberikan refresh token. Coba cabut izin aplikasi lalu jalankan setup lagi.")

env_path = ROOT / ".env"
lines = env_path.read_text(encoding="utf-8").splitlines() if env_path.exists() else []
updates = {
    "GMAIL_OTP_REDIRECT_URI": REDIRECT_URI,
    "GMAIL_OTP_REFRESH_TOKEN": tokens["refresh_token"],
    "GMAIL_OTP_SENDER_EMAIL": sender_email,
}
for key, value in updates.items():
    matching = [i for i, line in enumerate(lines) if line.startswith(f"{key}=")]
    replacement = f"{key}={value}"
    if matching:
        lines[matching[0]] = replacement
        for duplicate in reversed(matching[1:]):
            lines.pop(duplicate)
    else:
        lines.append(replacement)
env_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
print("\nGmail OTP OAuth selesai. Refresh token disimpan di .env (tidak ditampilkan).")
