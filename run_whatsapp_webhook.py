"""Run the FastAPI Fonnte webhook independently from Streamlit."""

import logging
import os
import sys
try:
    import uvicorn
except ImportError as exc:  # pragma: no cover - startup environment
    raise RuntimeError(
        "Dependensi webhook belum terpasang. Jalankan: "
        "python -m pip install -r requirements.txt"
    ) from exc

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT, "src"))

from dotenv import load_dotenv

load_dotenv(os.path.join(ROOT, ".env"))

try:
    from wa_webhook import app
except ImportError as exc:  # pragma: no cover - startup environment
    raise RuntimeError(
        "FastAPI belum terpasang. Jalankan: python -m pip install -r requirements.txt"
    ) from exc

logging.basicConfig(level=logging.INFO)


def main() -> None:
    host = os.getenv("WA_WEBHOOK_HOST", "127.0.0.1")
    port = int(os.getenv("WA_WEBHOOK_PORT", "8000"))
    uvicorn.run(app, host=host, port=port)


if __name__ == "__main__":
    main()
