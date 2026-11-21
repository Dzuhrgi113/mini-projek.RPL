"""Run WhatsApp reminders independently from Streamlit.

Start with: python run_scheduler.py
"""

import logging
import os
import signal
import sys
import threading

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT, "src"))

from dotenv import load_dotenv

load_dotenv(os.path.join(ROOT, ".env"))

import db_store
import whatsapp_notifier

logging.basicConfig(level=logging.INFO)
log = logging.getLogger("wa_scheduler")
stop_event = threading.Event()


def _stop(*_args):
    stop_event.set()


def main() -> None:
    db_store.init_db()
    interval_minutes = max(
        1, int(os.getenv("WA_REMINDER_INTERVAL", "5")))
    signal.signal(signal.SIGINT, _stop)
    if hasattr(signal, "SIGTERM"):
        signal.signal(signal.SIGTERM, _stop)
    log.info("Scheduler aktif; interval pemeriksaan %s menit.", interval_minutes)
    while not stop_event.is_set():
        if os.getenv("WA_REMINDER_ENABLED", "true").strip().lower() != "false":
            try:
                whatsapp_notifier.kirim_pengingat_harian()
            except Exception:
                log.exception("Siklus pengingat gagal.")
        stop_event.wait(interval_minutes * 60)
    log.info("Scheduler dihentikan.")


if __name__ == "__main__":
    main()
