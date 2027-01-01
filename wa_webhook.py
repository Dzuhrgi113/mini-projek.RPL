"""FastAPI webhook dua arah Fonnte untuk chatbot pasien.

Jalankan terpisah dari Streamlit:
    uvicorn wa_webhook:app --host 0.0.0.0 --port 8000
"""
from __future__ import annotations

import hmac
import json
import logging
import os
import sys
from contextlib import asynccontextmanager
from typing import Any

from fastapi import BackgroundTasks, FastAPI, HTTPException, Request

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT, "src"))

from dotenv import load_dotenv

load_dotenv(os.path.join(ROOT, ".env"), override=True)

import db_store
import whatsapp_notifier

try:
    import rag_engine
except Exception:  # pragma: no cover - RAG bersifat opsional
    rag_engine = None

@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Initialize SQLite before the webhook starts accepting requests."""
    db_store.init_db()
    yield


app = FastAPI(title="Heart Health WhatsApp Webhook", version="1.0.0",
              lifespan=lifespan)
log = logging.getLogger("wa_webhook")


def _webhook_token() -> str:
    return (os.getenv("FONNTE_WEBHOOK_TOKEN") or
            os.getenv("WA_WEBHOOK_TOKEN") or "").strip()


def _authorized(request: Request, payload_token: str = "") -> bool:
    expected = _webhook_token()
    if not expected:
        return True
    provided = (
        request.query_params.get("token") or
        request.headers.get("x-webhook-token") or
        request.headers.get("authorization", "").removeprefix("Bearer ") or
        payload_token
    )
    return bool(provided) and hmac.compare_digest(provided, expected)


async def _payload(request: Request) -> dict[str, Any]:
    content_type = request.headers.get("content-type", "").split(";", 1)[0].strip().lower()
    if content_type == "application/json":
        try:
            value = await request.json()
        except (ValueError, TypeError) as exc:
            raise HTTPException(status_code=422, detail="invalid_json") from exc
        if not isinstance(value, dict):
            raise HTTPException(status_code=422, detail="payload_must_be_object")
        return value
    if content_type in {"application/x-www-form-urlencoded", "multipart/form-data"}:
        try:
            form = await request.form()
            return {str(key): value for key, value in form.items() if isinstance(value, str)}
        except Exception as exc:
            raise HTTPException(status_code=422, detail="invalid_form") from exc
    raise HTTPException(status_code=415, detail="unsupported_content_type")


def normalize_wa_number(number: str) -> str:
    """Normalize ``08...``, ``+628...``, and ``628...`` to ``628...``."""
    return whatsapp_notifier.normalize_wa_number(number)


def _profile_prompt(profile: dict[str, Any] | None) -> tuple[str, dict[str, Any]]:
    profile = profile or {}
    values = profile.get("nilai") or {}
    summary = {
        "nama": profile.get("nama", "Pasien"),
        "usia": profile.get("usia"),
        "jenis_kelamin": profile.get("jenis_kelamin"),
        "skor_skrining": profile.get("risiko"),
        "kategori": profile.get("kategori"),
        "label_model": values.get("label_model"),
        "threshold_prediksi": values.get("threshold_prediksi"),
        "model_version": values.get("model_version"),
        "tekanan_darah": values.get("trestbps"),
        "kolesterol": values.get("chol"),
        "detak_maksimal": values.get("thalach"),
    }
    return json.dumps(summary, ensure_ascii=False), values


def _recent_chat_context(user_id: str, no_wa: str) -> str:
    logs = db_store.load_wa_chat_logs(user_id, no_wa, limit=12)
    if not logs:
        return "Belum ada riwayat percakapan sebelumnya."
    rows = []
    for row in reversed(logs):
        speaker = "Pasien" if row.get("direction") == "inbound" else "Chatbot"
        rows.append(f"{speaker}: {row.get('message', '')}")
    return "\n".join(rows)


def _gemini_reply(question: str, profile: dict[str, Any] | None,
                  chat_history: str) -> str | None:
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key or api_key == "ISI_API_KEY_ANDA_DISINI":
        return None
    try:
        import google.generativeai as genai

        summary, values = _profile_prompt(profile)
        context = None
        if rag_engine is not None:
            try:
                if rag_engine.is_rag_available(auto_build=False):
                    context = rag_engine.retrieve_context(values, n_results=3)
            except Exception:
                log.warning("RAG context unavailable for WhatsApp reply", exc_info=True)
        prompt = f"""
Anda adalah chatbot edukasi kesehatan jantung untuk pasien.
Jawab dalam Bahasa Indonesia yang singkat, empatik, dan mudah dipahami.

KONTEKS SKRINING PASIEN:
{summary}

KONTEKS PENGETAHUAN:
{context or 'Tidak ada konteks RAG tambahan.'}

RIWAYAT PERCAKAPAN TERBARU:
{chat_history}

PERTANYAAN PASIEN:
{question}

ATURAN KESELAMATAN:
1. Berikan edukasi awal, bukan diagnosis dan bukan pengganti dokter.
2. Jangan meresepkan obat, menyebut dosis, atau menyarankan menghentikan obat.
3. Jika ada nyeri dada berat, sesak berat, pingsan, keringat dingin,
   atau gejala stroke, arahkan segera ke IGD/layanan darurat.
4. Jangan mengarang hasil pemeriksaan yang tidak ada pada konteks.
5. Tutup dengan: "Catatan: ini edukasi awal berbasis AI, bukan diagnosis dokter."
"""
        genai.configure(api_key=api_key)
        model = genai.GenerativeModel(os.getenv("GEMINI_MODEL", "gemini-3.5-flash"))
        response = model.generate_content(prompt, request_options={"timeout": 60})
        return (getattr(response, "text", "") or "").strip() or None
    except Exception:
        log.warning("Gemini reply failed", exc_info=True)
        return None


def _fallback_reply(profile: dict[str, Any] | None) -> str:
    nama = (profile or {}).get("nama") or "Bapak/Ibu"
    return (f"Terima kasih, {nama}. Chatbot sedang tidak dapat menghubungi layanan AI. "
            "Untuk keluhan darurat seperti nyeri dada atau sesak berat, segera ke IGD. "
            "Catatan: ini edukasi awal berbasis AI, bukan diagnosis dokter.")


@app.get("/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "webhook": True,
        "fonnte_configured": whatsapp_notifier.is_configured(),
        "gemini_configured": bool(
            os.getenv("GEMINI_API_KEY", "").strip()
            and os.getenv("GEMINI_API_KEY").strip() != "ISI_API_KEY_ANDA_DISINI"
        ),
    }


def _process_message(user_id: str, sender: str, message: str, name: str,
                     inboxid: str) -> None:
    """Pekerjaan lambat: RAG/Gemini/pengiriman Fonnte setelah ACK dikirim."""
    try:
        profile = db_store.profil_pasien_wa(sender, user_id=user_id) or {}
        if not name:
            name = str(profile.get("nama") or "Pasien")
        history = _recent_chat_context(user_id, sender)
        answer = _gemini_reply(message, profile, history) or _fallback_reply(profile)
        sent, detail = whatsapp_notifier.kirim_wa(sender, answer, inboxid=inboxid)
        db_store.save_wa_chat_log(
            user_id, sender, "outbound", answer,
            "sent" if sent else f"failed: {detail}", inboxid,
        )
        log.info("Auto-reply WhatsApp sender=%s sent=%s detail=%s", sender, sent, detail)
    except Exception:
        log.exception("Auto-reply WhatsApp gagal untuk sender=%s", sender)


@app.post("/webhook/fonnte")
@app.post("/wa/webhook", include_in_schema=False)
async def fonnte_webhook(request: Request, background_tasks: BackgroundTasks) -> dict[str, Any]:
    data = await _payload(request)
    if not _authorized(request, str(data.get("token") or "")):
        raise HTTPException(status_code=401, detail="Invalid webhook token")
    sender = str(data.get("sender") or data.get("from") or data.get("phone")
                  or data.get("number") or "").strip()
    message = str(data.get("message") or data.get("text") or "").strip()
    name = str(data.get("name") or data.get("sender_name") or "").strip()
    inboxid = str(data.get("inboxid") or data.get("inbox_id") or "").strip()
    if not sender or not message:
        return {"accepted": False, "reason": "sender_or_message_missing"}

    sender = normalize_wa_number(sender)
    if not sender.startswith("62") or not 10 <= len(sender) <= 15:
        return {"accepted": False, "reason": "invalid_sender"}
    user_id = db_store.owner_id_by_wa(sender)
    if not user_id:
        return {"accepted": False, "reason": "patient_not_registered"}
    if inboxid and db_store.has_wa_chat_inbound(inboxid):
        return {"accepted": True, "duplicate": True}
    log_id = db_store.save_wa_chat_log(user_id, sender, "inbound", message, "received", inboxid)
    if log_id is None:
        if inboxid and db_store.has_wa_chat_inbound(inboxid):
            return {"accepted": True, "duplicate": True}
        raise HTTPException(status_code=503, detail="chat_log_unavailable")
    background_tasks.add_task(_process_message, user_id, sender, message, name, inboxid)
    return {"accepted": True, "queued": True}

