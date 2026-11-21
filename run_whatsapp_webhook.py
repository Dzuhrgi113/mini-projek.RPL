"""Run the Fonnte webhook independently from Streamlit.

Configure a secure public HTTPS tunnel to the local webhook port separately.
Start with: python run_whatsapp_webhook.py
"""

import logging
import os
import sys
import threading

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT, "src"))

from dotenv import load_dotenv

load_dotenv(os.path.join(ROOT, ".env"))

import whatsapp_notifier

logging.basicConfig(level=logging.INFO)


def main() -> None:
    status = whatsapp_notifier.mulai_webhook_server()
    if not status.get("aktif"):
        raise RuntimeError(status.get("info", "Webhook tidak dapat dijalankan."))
    print(f"Webhook lokal aktif di {status['url']}")
    try:
        threading.Event().wait()
    except KeyboardInterrupt:
        pass
    finally:
        server = whatsapp_notifier._WEBHOOK.get("server")
        if server is not None:
            server.shutdown()
            server.server_close()
            whatsapp_notifier._WEBHOOK.update(server=None, thread=None)


if __name__ == "__main__":
    main()
