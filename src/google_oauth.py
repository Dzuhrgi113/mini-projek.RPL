"""Google OAuth 2.0 helpers for the Streamlit authentication screen.

Credentials are read only from environment variables.  The UI keeps the
one-time OAuth state in ``st.session_state`` and this module never logs an
authorization code, access token, or profile payload.
"""

from __future__ import annotations

import asyncio
import logging
import os
import secrets
from dataclasses import dataclass
from typing import Any

try:
    import httpx
    from httpx_oauth.clients.google import GoogleOAuth2
except ImportError:  # pragma: no cover - configuration-dependent optional package
    httpx = None
    GoogleOAuth2 = None  # type: ignore[assignment,misc]


log = logging.getLogger("google_oauth")
GOOGLE_USERINFO_URL = "https://openidconnect.googleapis.com/v1/userinfo"
GOOGLE_SCOPE = ["openid", "email", "profile"]


@dataclass(frozen=True)
class GoogleOAuthConfig:
    """The non-secret operational parameters required for a Google login."""

    client_id: str
    client_secret: str
    redirect_uri: str


def get_config() -> GoogleOAuthConfig | None:
    """Return valid environment-backed configuration, otherwise ``None``."""
    client_id = os.getenv("GOOGLE_CLIENT_ID", "").strip()
    client_secret = os.getenv("GOOGLE_CLIENT_SECRET", "").strip()
    redirect_uri = os.getenv(
        "GOOGLE_REDIRECT_URI", os.getenv("REDIRECT_URI", "http://localhost:8501/")
    ).strip()
    placeholders = ("your-", "contoh", "isi_")
    if (
        not client_id
        or not client_secret
        or not redirect_uri.startswith(("http://", "https://"))
        or any(marker in client_id.lower() for marker in placeholders)
        or any(marker in client_secret.lower() for marker in placeholders)
    ):
        return None
    return GoogleOAuthConfig(client_id, client_secret, redirect_uri)


def is_configured() -> bool:
    """Whether the app can safely offer Google OAuth."""
    return bool(get_config() and GoogleOAuth2 is not None and httpx is not None)


def new_state() -> str:
    """Create a high-entropy state value used to defend against OAuth CSRF."""
    return secrets.token_urlsafe(32)


def authorization_url(state: str) -> str | None:
    """Build Google authorization URL with OpenID scopes and caller state."""
    config = get_config()
    if not config or GoogleOAuth2 is None or not state:
        return None
    try:
        client = GoogleOAuth2(config.client_id, config.client_secret)
        return asyncio.run(client.get_authorization_url(
            redirect_uri=config.redirect_uri, state=state, scope=GOOGLE_SCOPE
        ))
    except Exception:
        log.exception("Unable to create Google authorization URL")
        return None


def exchange_code(code: str) -> dict[str, str] | None:
    """Exchange a callback code and return a minimal verified Google profile."""
    config = get_config()
    if not config or GoogleOAuth2 is None or httpx is None or not code:
        return None

    async def _exchange() -> dict[str, str] | None:
        client = GoogleOAuth2(config.client_id, config.client_secret)
        token = await client.get_access_token(code, config.redirect_uri)
        access_token = token.get("access_token")
        if not access_token:
            return None
        async with httpx.AsyncClient(timeout=15) as http_client:
            response = await http_client.get(
                GOOGLE_USERINFO_URL,
                headers={"Authorization": f"Bearer {access_token}"},
            )
        if response.status_code != 200:
            log.warning("Google userinfo request failed with HTTP %s", response.status_code)
            return None
        payload: dict[str, Any] = response.json()
        email = str(payload.get("email") or "").strip().lower()
        if not email or "@" not in email or payload.get("email_verified") is False:
            log.warning("Google returned a profile without a verified email")
            return None
        return {
            "id": str(payload.get("sub") or payload.get("id") or "").strip(),
            "email": email,
            "name": str(payload.get("name") or email.split("@", 1)[0]).strip()[:120],
            "picture": str(payload.get("picture") or "").strip(),
        }

    try:
        return asyncio.run(_exchange())
    except Exception:
        log.exception("Google OAuth callback exchange failed")
        return None
