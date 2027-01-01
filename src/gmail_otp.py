"""Gmail API mail delivery for password-reset OTPs.

This service uses a dedicated OAuth client and refresh token. It does not
share the Google Sign-In OAuth credentials or scopes.
"""

from __future__ import annotations

import base64
import logging
import os
from email.message import EmailMessage
from urllib.parse import urlencode

import httpx

log = logging.getLogger("gmail_otp")
AUTH_ENDPOINT = "https://accounts.google.com/o/oauth2/v2/auth"
TOKEN_ENDPOINT = "https://oauth2.googleapis.com/token"
SEND_ENDPOINT = "https://gmail.googleapis.com/gmail/v1/users/me/messages/send"
GMAIL_SEND_SCOPE = "https://www.googleapis.com/auth/gmail.send"
DEFAULT_REDIRECT_URI = "http://127.0.0.1:8765/"


def _setting(name: str, default: str = "") -> str:
    """Read a setting from the process environment or Streamlit Cloud secrets."""
    value = os.getenv(name, "").strip()
    if value:
        return value
    try:
        import streamlit as st

        value = st.secrets.get(name, default)
    except Exception:
        value = default
    return str(value).strip()


def get_config() -> dict[str, str] | None:
    """Read the dedicated Gmail OTP OAuth settings."""
    config = {
        "client_id": _setting("GMAIL_OTP_CLIENT_ID"),
        "client_secret": _setting("GMAIL_OTP_CLIENT_SECRET"),
        "redirect_uri": _setting("GMAIL_OTP_REDIRECT_URI", DEFAULT_REDIRECT_URI),
        "refresh_token": _setting("GMAIL_OTP_REFRESH_TOKEN"),
        "sender_email": _setting("GMAIL_OTP_SENDER_EMAIL"),
    }
    if not all(config.values()):
        return None
    if not config["redirect_uri"].startswith(("http://localhost", "http://127.0.0.1", "https://")):
        return None
    return config


def authorization_url(state: str) -> str | None:
    """Build a one-time consent URL for the sender mailbox."""
    client_id = _setting("GMAIL_OTP_CLIENT_ID")
    client_secret = _setting("GMAIL_OTP_CLIENT_SECRET")
    redirect_uri = _setting("GMAIL_OTP_REDIRECT_URI", DEFAULT_REDIRECT_URI)
    if not (client_id and client_secret and state and redirect_uri):
        return None
    params = {
        "client_id": client_id,
        "redirect_uri": redirect_uri,
        "response_type": "code",
        "scope": GMAIL_SEND_SCOPE,
        "access_type": "offline",
        "prompt": "consent",
        "include_granted_scopes": "true",
        "state": state,
    }
    return f"{AUTH_ENDPOINT}?{urlencode(params)}"


def exchange_authorization_code(code: str) -> dict[str, str] | None:
    """Exchange the one-time consent code for tokens without logging them."""
    client_id = _setting("GMAIL_OTP_CLIENT_ID")
    client_secret = _setting("GMAIL_OTP_CLIENT_SECRET")
    redirect_uri = _setting("GMAIL_OTP_REDIRECT_URI", DEFAULT_REDIRECT_URI)
    if not all((client_id, client_secret, redirect_uri, code)):
        return None
    try:
        response = httpx.post(TOKEN_ENDPOINT, data={
            "code": code,
            "client_id": client_id,
            "client_secret": client_secret,
            "redirect_uri": redirect_uri,
            "grant_type": "authorization_code",
        }, timeout=20)
        if response.status_code != 200:
            log.error("Gmail OTP OAuth token exchange failed (HTTP %s)", response.status_code)
            return None
        payload = response.json()
        refresh = str(payload.get("refresh_token") or "").strip()
        if not refresh:
            log.error("Google did not return a Gmail OTP refresh token; revoke access and authorize again")
            return None
        return {"refresh_token": refresh}
    except httpx.HTTPError:
        log.exception("Gmail OTP OAuth token exchange request failed")
        return None


def _access_token(config: dict[str, str]) -> str | None:
    try:
        response = httpx.post(TOKEN_ENDPOINT, data={
            "client_id": config["client_id"],
            "client_secret": config["client_secret"],
            "refresh_token": config["refresh_token"],
            "grant_type": "refresh_token",
        }, timeout=20)
        if response.status_code != 200:
            log.error("Gmail OTP access-token refresh failed (HTTP %s)", response.status_code)
            return None
        return str(response.json().get("access_token") or "") or None
    except httpx.HTTPError:
        log.exception("Gmail OTP access-token refresh request failed")
        return None


def send_reset_code(to_email: str, code: str, user_name: str = "Pengguna") -> dict[str, object]:
    """Submit an OTP email to Gmail API and report the provider response."""
    config = get_config()
    if not config:
        return {"success": False, "status": "GMAIL_OTP_NOT_CONFIGURED"}
    token = _access_token(config)
    if not token:
        return {"success": False, "status": "GMAIL_OTP_AUTH_FAILED"}

    message = EmailMessage()
    message["To"] = to_email
    message["From"] = config["sender_email"]
    message["Subject"] = "Kode Verifikasi Reset Kata Sandi"
    message.set_content(
        f"Halo {user_name},\n\nKode verifikasi reset kata sandi Anda: {code}\n\n"
        "Kode berlaku 10 menit dan hanya dapat digunakan sekali. Jika Anda tidak meminta reset, abaikan email ini."
    )
    raw = base64.urlsafe_b64encode(message.as_bytes()).decode("ascii")
    try:
        response = httpx.post(
            SEND_ENDPOINT,
            headers={"Authorization": f"Bearer {token}"},
            json={"raw": raw},
            timeout=20,
        )
        if response.status_code not in (200, 202):
            provider_status = "UNKNOWN"
            try:
                provider_status = str(response.json().get("error", {}).get("status", "UNKNOWN"))[:80]
            except (ValueError, AttributeError, TypeError):
                pass
            log.error("Gmail API rejected OTP email (HTTP %s, status %s)", response.status_code, provider_status)
            return {
                "success": False,
                "status": "GMAIL_OTP_SEND_FAILED",
                "http_status": response.status_code,
                "provider_status": provider_status,
            }
        # Gmail's message id confirms API acceptance, not recipient inbox delivery.
        return {"success": True, "status": "GMAIL_API_ACCEPTED"}
    except httpx.HTTPError:
        log.exception("Gmail API OTP request failed")
        return {"success": False, "status": "GMAIL_OTP_SEND_FAILED"}
