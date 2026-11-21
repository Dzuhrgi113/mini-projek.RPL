"""Modular Streamlit application for heart-risk screening.

The UI owns navigation and ephemeral session state only. Authentication,
validation, inference, persistence, RAG, and WhatsApp delivery remain in
dedicated modules so each layer is testable without Streamlit.
"""

from __future__ import annotations

import json
import os
import uuid
import hmac
import html
from datetime import datetime
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
import streamlit as st

from . import (
    ai_router,
    auth_manager,
    db_store,
    google_oauth,
    rag_engine,
    validators,
    whatsapp_notifier,
)

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "best_model.pkl"
METRICS_PATH = ROOT / "models" / "metrics.json"
CONSENT_VERSION = "2026-11"

DEFAULT_VALUES: dict[str, Any] = {
    "age": 55, "sex": "Male", "cp": "asymptomatic", "trestbps": 130,
    "chol": 220, "fbs": False, "thalach": 140, "exang": False,
    "restecg": "normal", "slope": "flat", "oldpeak": 0.0, "ca": 0,
    "thal": "normal",
}
STEP_INPUT = "2. Input data"
STEP_REVIEW = "3. Verifikasi"
STEP_RESULT = "4. Hasil skrining"
STEP_HISTORY = "5. Riwayat & notifikasi"
STEPS = (STEP_INPUT, STEP_REVIEW, STEP_RESULT, STEP_HISTORY)


@st.cache_resource(show_spinner=False)
def load_model(path: str) -> Any:
    """Load the fitted ML pipeline once per Streamlit process."""
    return joblib.load(path)


@st.cache_resource(show_spinner=False)
def load_chroma_client(path: str) -> Any | None:
    """Create one ChromaDB client per process; ``None`` keeps RAG optional."""
    try:
        import chromadb

        return chromadb.PersistentClient(path=path)
    except Exception:
        return None


@st.cache_data(show_spinner=False)
def load_metrics(path: str) -> dict[str, Any]:
    """Read model metadata without loading it repeatedly on navigation."""
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def init_state() -> None:
    """Initialize every persistent UI value in one place."""
    defaults: dict[str, Any] = {
        "user": None,
        "current_step": STEP_INPUT,
        "nav_step": STEP_INPUT,
        "pending_step": None,
        "draft_values": dict(DEFAULT_VALUES),
        "review_values": None,
        "result": None,
        "recommendation": None,
        "processing_consent": False,
        "wa_delivery_consent": False,
        "patient_name": "",
        "patient_wa": "",
        "ocr_values": None,
    }
    for key, value in defaults.items():
        st.session_state.setdefault(key, value)


def owner_id() -> str | None:
    """Return a stable owner ID; guests deliberately have no persistent owner."""
    user = st.session_state.get("user") or {}
    if user.get("is_guest"):
        return None
    return str(user.get("id") or user.get("email") or "").strip() or None


def _set_step(step: str) -> None:
    """Queue a transition for the next rerun before navigation is rendered.

    ``nav_step`` belongs to a Streamlit widget, so it must not be mutated after
    that widget is instantiated in the same run.
    """
    st.session_state.pending_step = step


def _google_login_button() -> None:
    """Render a same-tab Google OAuth link with a state-bound callback."""
    if not google_oauth.is_configured():
        st.caption("Masuk dengan Google belum diaktifkan oleh administrator.")
        return
    state = st.session_state.setdefault("google_oauth_state", google_oauth.new_state())
    url = google_oauth.authorization_url(state)
    if not url:
        st.caption("Masuk dengan Google sementara tidak tersedia.")
        return
    safe_url = html.escape(url, quote=True)
    st.html(
        f"""
        <style>
          .google-oauth-button {{
            align-items: center; background: white; border: 1px solid #cbd5e1;
            border-radius: 0.5rem; color: #1f2937; display: flex;
            font-weight: 600; gap: 0.65rem; justify-content: center;
            min-height: 2.6rem; text-decoration: none; width: 100%;
          }}
          .google-oauth-button:hover {{ background: #f8fafc; border-color: #94a3b8; }}
        </style>
        <a class="google-oauth-button" href="{safe_url}" target="_self">
          <svg aria-hidden="true" width="18" height="18" viewBox="0 0 48 48">
            <path fill="#EA4335" d="M24 9.5c3.5 0 6.7 1.2 9.2 3.6l6.8-6.8C35.9 2.4 30.5 0 24 0 14.6 0 6.5 5.4 2.6 13.2l8 6.2C12.4 13.7 17.7 9.5 24 9.5z"/>
            <path fill="#4285F4" d="M47 24.6c0-1.6-.2-3.1-.4-4.6H24V29h12.9c-.6 3-2.3 5.5-4.8 7.2l7.7 6C44.4 38 47 31.8 47 24.6z"/>
            <path fill="#FBBC05" d="M10.5 28.6A14.4 14.4 0 0 1 9.8 24c0-1.6.3-3.1.7-4.6l-8-6.2A24 24 0 0 0 0 24c0 3.9.9 7.5 2.6 10.8l7.9-6.2z"/>
            <path fill="#34A853" d="M24 48c6.5 0 11.9-2.1 15.9-5.8l-7.7-6c-2.2 1.5-4.9 2.3-8.2 2.3-6.3 0-11.6-4.2-13.5-9.9l-8 6.2C6.5 42.6 14.6 48 24 48z"/>
          </svg>
          <span>Masuk dengan Google</span>
        </a>
        """
    )


def _handle_google_callback() -> bool:
    """Validate the OAuth state, create the local user, and start a session."""
    code = st.query_params.get("code")
    provider_error = st.query_params.get("error")
    if provider_error:
        st.query_params.clear()
        st.error("Proses masuk dengan Google dibatalkan atau tidak diizinkan.")
        return True
    if not code:
        return False
    expected_state = st.session_state.pop("google_oauth_state", "")
    returned_state = str(st.query_params.get("state") or "")
    if not expected_state or not hmac.compare_digest(returned_state, expected_state):
        st.query_params.clear()
        st.error("Sesi masuk Google tidak valid. Silakan coba lagi.")
        return True
    profile = google_oauth.exchange_code(str(code))
    st.query_params.clear()
    if not profile:
        st.error("Akun Google tidak dapat diverifikasi. Silakan coba lagi.")
        return True
    user, error = auth_manager.get_or_create_google_user(profile)
    if not user:
        st.error(error or "Akun Google tidak dapat disiapkan.")
        return True
    st.session_state.user = user
    st.rerun()
    return True


def _authenticate() -> None:
    """Render sign-in and guest entry. No account is created implicitly."""
    st.title("Skrining risiko penyakit jantung")
    st.caption("Masuk untuk menyimpan riwayat pribadi. Mode tamu tidak menyimpan data.")
    login, register = st.tabs(["Masuk", "Daftar"])
    with login:
        with st.form("login_form"):
            email = st.text_input("Email atau ID pengguna", key="login_identifier")
            password = st.text_input("Kata sandi", type="password", key="login_password")
            submit = st.form_submit_button("Masuk", type="primary", width="stretch")
        if submit:
            user, error, _kind = auth_manager.authenticate_user(email, password)
            if user:
                st.session_state.user = user
                st.rerun()
            else:
                st.error(error or "Tidak dapat masuk.")
        st.divider()
        _google_login_button()
        if st.button("Mode Tamu", icon=":material/person:", width="stretch"):
            st.session_state.user = {"id": "guest", "name": "Tamu", "is_guest": True}
            _set_step(STEP_INPUT)
            st.rerun()
    with register:
        with st.form("register_form"):
            name = st.text_input("Nama", max_chars=120)
            email = st.text_input(
                "Email",
                max_chars=254,
                placeholder="nama@contoh.com",
                help="Gunakan alamat email yang valid. Format akan diperiksa saat akun dibuat.",
            )
            password = st.text_input("Kata sandi", type="password")
            submit = st.form_submit_button("Buat akun", type="primary", width="stretch")
        if submit:
            user, error = auth_manager.register_user(name, email, password)
            if user:
                st.success("Akun dibuat. Silakan masuk.")
            else:
                st.error(error or "Akun tidak dapat dibuat.")


def _consent_panel() -> bool:
    """Require explicit consent before clinical data is processed."""
    with st.container(border=True):
        st.subheader("Persetujuan pemrosesan data")
        st.checkbox(
            "Saya menyetujui pemrosesan data klinis untuk skrining awal berbasis AI. "
            "Saya memahami hasil ini bukan diagnosis medis.",
            key="processing_consent",
        )
        st.checkbox(
            "Saya setuju hasil skrining dikirim ke nomor WhatsApp ini (opsional).",
            key="wa_delivery_consent",
            disabled=not st.session_state.processing_consent,
        )
        st.caption("Data hanya disimpan pada akun non-tamu setelah Anda memilih Simpan hasil.")
    return bool(st.session_state.processing_consent)


def _manual_values_form() -> None:
    """Collect all model features in one form to avoid expensive reruns."""
    current = dict(DEFAULT_VALUES) | dict(st.session_state.draft_values or {})
    with st.form("clinical_input_form", border=False):
        left, right = st.columns(2)
        with left:
            age = st.number_input("Usia", min_value=18, max_value=120, value=int(current["age"]))
            sex = st.segmented_control("Jenis kelamin", ["Male", "Female"], default=current["sex"])
            cp = st.selectbox("Tipe nyeri dada", sorted(validators.ENUM_FIELDS["cp"]),
                              index=sorted(validators.ENUM_FIELDS["cp"]).index(current["cp"]))
            trestbps = st.number_input("Tekanan darah istirahat (mmHg)", 70, 250, int(current["trestbps"]))
            chol = st.number_input("Kolesterol total (mg/dL)", 100, 600, int(current["chol"]))
            fbs = st.toggle("Gula darah puasa > 120 mg/dL", value=bool(current["fbs"]))
            exang = st.toggle("Nyeri saat aktivitas", value=bool(current["exang"]))
        with right:
            thalach = st.number_input("Detak jantung maksimal (bpm)", 60, 220, int(current["thalach"]))
            restecg = st.selectbox("Hasil EKG istirahat", sorted(validators.ENUM_FIELDS["restecg"]),
                                   index=sorted(validators.ENUM_FIELDS["restecg"]).index(current["restecg"]))
            slope = st.selectbox("Kemiringan segmen ST", sorted(validators.ENUM_FIELDS["slope"]),
                                 index=sorted(validators.ENUM_FIELDS["slope"]).index(current["slope"]))
            oldpeak = st.number_input("Penurunan segmen ST", -5.0, 10.0, float(current["oldpeak"]), step=0.1)
            ca = st.selectbox("Jumlah pembuluh utama", [0, 1, 2, 3], index=int(current["ca"]))
            thal = st.selectbox("Hasil thal", sorted(validators.ENUM_FIELDS["thal"]),
                                index=sorted(validators.ENUM_FIELDS["thal"]).index(current["thal"]))
        submit = st.form_submit_button("Lanjutkan ke verifikasi", type="primary", width="stretch")
    if submit:
        values = {
            "age": age, "sex": sex, "cp": cp, "trestbps": trestbps, "chol": chol,
            "fbs": fbs, "thalach": thalach, "exang": exang, "restecg": restecg,
            "slope": slope, "oldpeak": oldpeak, "ca": ca, "thal": thal,
        }
        errors = validators.validate_patient_data(values)
        if errors:
            st.error("Perbaiki nilai berikut sebelum melanjutkan:\n\n- " + "\n- ".join(errors))
            return
        st.session_state.draft_values = values
        st.session_state.review_values = values
        _set_step(STEP_REVIEW)
        st.rerun()


def _gemini_extract(file_bytes: bytes, mime_type: str) -> dict[str, Any] | None:
    """Extract only required feature values from a redacted lab document."""
    key = os.getenv("GEMINI_API_KEY", "").strip()
    if not key:
        return None
    try:
        import google.generativeai as genai

        genai.configure(api_key=key)
        prompt = (
            "Ekstrak data ke JSON murni dengan tepat untuk field ini saja: "
            f"{sorted(validators.REQUIRED_FIELDS)}. Gunakan null bila tidak terlihat. "
            "Jangan sertakan nama, alamat, nomor telepon, nomor rekam medis, atau teks lain."
        )
        response = genai.GenerativeModel(os.getenv("GEMINI_MODEL", "gemini-1.5-flash")).generate_content(
            [prompt, {"mime_type": mime_type, "data": file_bytes}], request_options={"timeout": 60}
        )
        raw = (response.text or "").strip().removeprefix("```json").removesuffix("```").strip()
        parsed = json.loads(raw)
        return parsed if isinstance(parsed, dict) else None
    except Exception:
        return None


def _ocr_upload() -> None:
    """Accept a consented, redacted upload and route it to the review step."""
    st.info("Tutup identitas pribadi yang tidak diperlukan sebelum mengunggah dokumen.")
    redacted = st.checkbox("Dokumen telah ditinjau dan identitas tidak perlu sudah ditutup.", key="ocr_redacted")
    upload = st.file_uploader("Dokumen lab", type=["jpg", "jpeg", "png", "pdf"], key="lab_upload")
    if st.button("Ekstrak nilai untuk ditinjau", type="primary", width="stretch",
                 disabled=not (redacted and upload)):
        with st.spinner("Mengekstrak nilai klinis..."):
            extracted = _gemini_extract(upload.getvalue(), upload.type or "application/octet-stream")
        if not extracted:
            st.error("Ekstraksi tidak tersedia atau gagal. Masukkan nilai secara manual.")
            return
        st.session_state.ocr_values = extracted
        st.session_state.review_values = validators.coerce_ocr_values(extracted)
        _set_step(STEP_REVIEW)
        st.rerun()


def render_input() -> None:
    st.header("Input data klinis")
    if not _consent_panel():
        st.warning("Persetujuan diperlukan sebelum data klinis diproses.")
        return
    mode = st.segmented_control("Sumber data", ["Input manual", "Unggah lab (OCR)"], default="Input manual")
    if mode == "Input manual":
        _manual_values_form()
    else:
        _ocr_upload()


def _screen(values: dict[str, Any]) -> None:
    """Run local ML inference only after validation; no external API call occurs."""
    errors = validators.validate_patient_data(values)
    if errors:
        st.error("Prediksi dihentikan:\n\n- " + "\n- ".join(errors))
        return
    try:
        from scripts.preprocessing import prepare_input

        model = load_model(str(MODEL_PATH))
        probability = float(model.predict_proba(prepare_input(values))[0][1]) * 100
    except Exception as exc:
        st.error("Model skrining tidak dapat dimuat. Hubungi operator.")
        st.exception(exc)
        return
    st.session_state.result = {"values": values, "risk": probability, "created_at": datetime.now().isoformat()}
    st.session_state.recommendation = None
    _set_step(STEP_RESULT)
    st.rerun()


def render_review() -> None:
    st.header("Verifikasi nilai klinis")
    values = st.session_state.review_values
    if not values:
        st.info("Masukkan data manual atau unggah lab terlebih dahulu.")
        if st.button("Ke input", width="stretch"):
            _set_step(STEP_INPUT)
            st.rerun()
        return
    rows = pd.DataFrame({"Parameter": sorted(validators.REQUIRED_FIELDS),
                         "Nilai": [values.get(name, "") for name in sorted(validators.REQUIRED_FIELDS)]})
    edited = st.data_editor(rows, hide_index=True, disabled=["Parameter"], key="review_editor",
                            column_config={"Nilai": st.column_config.TextColumn(required=True)},
                            alt="Nilai klinis yang perlu dikonfirmasi")
    confirmed = st.checkbox("Saya sudah memeriksa nilai terhadap sumber asli.", key="review_confirmed")
    if st.button("Jalankan skrining awal", type="primary", width="stretch"):
        reviewed = validators.coerce_ocr_values(dict(zip(edited["Parameter"], edited["Nilai"])))
        errors = validators.validate_extracted_data(reviewed)
        if not confirmed:
            st.error("Konfirmasi pemeriksaan nilai wajib diberikan.")
        elif errors:
            st.error("Perbaiki nilai berikut:\n\n- " + "\n- ".join(errors))
        else:
            st.session_state.draft_values = reviewed
            _screen(reviewed)


def _risk_label(risk: float) -> str:
    if risk >= 70:
        return "tinggi"
    if risk >= 40:
        return "sedang"
    return "lebih rendah"


def _create_recommendation(result: dict[str, Any]) -> str:
    """Use a cached Chroma client, then local output guardrails and fallback."""
    client = load_chroma_client(str(Path(rag_engine.CHROMA_PATH)))
    context = ""
    if client is not None:
        try:
            collection = client.get_collection(rag_engine.active_collection_name())
            query = rag_engine.embed_texts([rag_engine.build_query(result["values"])])[0]
            found = collection.query(query_embeddings=[query], n_results=3)
            context = "\n---\n".join(doc for doc in (found.get("documents") or [[]])[0] if doc)
        except Exception:
            context = ""
    return ai_router.safe_lifestyle_recommendation(result["values"], result["risk"], context)


def _save_result() -> bool:
    """Persist a result only for the authenticated owner; guests are memory-only."""
    result = st.session_state.get("result")
    user = st.session_state.get("user") or {}
    user_id = owner_id()
    if not result or not user_id:
        return False
    risk = float(result["risk"])
    record = {
        "id": uuid.uuid4().hex,
        "user_id": user_id,
        "nama": str(st.session_state.patient_name or user.get("name") or "Pasien")[:120],
        "email": str(user.get("email") or "")[:254],
        "no_wa": str(st.session_state.patient_wa or "")[:32],
        "tanggal": result["created_at"],
        "usia": int(result["values"]["age"]),
        "jenis_kelamin": result["values"]["sex"],
        "risiko": risk,
        "kategori": f"Skor skrining awal model: {_risk_label(risk)}",
        "status": "Tersimpan",
        "nilai_json": json.dumps(result["values"], ensure_ascii=False),
        "rekomendasi": st.session_state.recommendation or "",
        "consent_at": datetime.now().isoformat(),
        "consent_version": CONSENT_VERSION,
        "wa_consent_at": datetime.now().isoformat() if st.session_state.wa_delivery_consent else None,
    }
    return db_store.save_pemeriksaan(record)


def render_result() -> None:
    st.header("Hasil skrining model")
    result = st.session_state.get("result")
    if not result:
        st.info("Belum ada hasil skrining.")
        return
    risk = float(result["risk"])
    st.metric("Skor skrining awal model", f"{risk:.1f}%", border=True)
    st.warning(
        "Ini adalah estimasi skrining awal dari model, bukan diagnosis medis atau keputusan terapi. "
        "Nyeri dada berat, sesak berat, pingsan, atau gejala mendadak memerlukan pertolongan darurat."
    )
    if st.button("Buat rekomendasi berbasis pengetahuan", icon=":material/auto_awesome:", width="stretch"):
        with st.spinner("Menyusun edukasi aman..."):
            st.session_state.recommendation = _create_recommendation(result)
    if st.session_state.recommendation:
        st.subheader("Rekomendasi gaya hidup")
        st.write(st.session_state.recommendation)

    user = st.session_state.get("user") or {}
    if user.get("is_guest"):
        st.info("Mode tamu: hasil disimpan hanya selama sesi dan tidak dapat dikirim atau dimasukkan ke riwayat.")
        return
    with st.container(border=True):
        st.subheader("Simpan atau kirim hasil")
        st.text_input("Nama pasien", key="patient_name", max_chars=120)
        st.text_input("Nomor WhatsApp", key="patient_wa", max_chars=32)
        st.checkbox("Saya setuju hasil skrining dikirim ke nomor WhatsApp ini.", key="wa_delivery_consent")
        if st.button("Simpan ke riwayat saya", width="stretch"):
            st.success("Hasil tersimpan." if _save_result() else "Hasil tidak dapat disimpan.")
        if st.button("Kirim hasil via WhatsApp", type="primary", width="stretch",
                     disabled=not st.session_state.wa_delivery_consent):
            number = str(st.session_state.patient_wa or "")
            if not whatsapp_notifier.is_valid_number(number):
                st.error("Masukkan nomor WhatsApp Indonesia yang valid.")
            elif not whatsapp_notifier.is_configured():
                st.error("Gateway WhatsApp belum dikonfigurasi oleh operator.")
            else:
                message = (
                    f"Skor skrining awal model: {risk:.1f}% ({_risk_label(risk)}).\n\n"
                    f"{st.session_state.recommendation or ai_router.safe_lifestyle_recommendation(result['values'], risk)}"
                )
                sent, detail = whatsapp_notifier.send_whatsapp(number, message)
                if sent:
                    st.success("Hasil dikirim ke WhatsApp.")
                else:
                    st.error("Pengiriman gagal. Coba lagi nanti.")


def render_history() -> None:
    st.header("Riwayat & notifikasi")
    user_id = owner_id()
    if not user_id:
        st.info("Mode tamu tidak memiliki riwayat tersimpan.")
        return
    records = db_store.load_riwayat(user_id)
    if records:
        frame = pd.DataFrame(records)[["tanggal", "usia", "risiko", "kategori", "whatsapp_status"]]
        st.dataframe(frame, hide_index=True, alt="Riwayat skrining milik akun aktif")
    else:
        st.info("Belum ada hasil yang disimpan.")
    metrics = load_metrics(str(METRICS_PATH)).get("test", {})
    if metrics:
        st.caption(
            f"Model evaluasi: ROC-AUC {metrics.get('roc_auc', 0):.3f}; "
            f"recall {metrics.get('recall', 0):.3f}."
        )


def _navigation() -> None:
    user = st.session_state.user or {}
    with st.sidebar:
        st.write(f"Masuk sebagai: {user.get('name', 'Pengguna')}")
        if user.get("is_guest"):
            st.caption("Mode tamu — tanpa penyimpanan permanen")
        if st.button("Keluar", icon=":material/logout:", width="stretch"):
            for key in list(st.session_state):
                del st.session_state[key]
            st.rerun()
    selected = st.segmented_control("Tahap kerja", STEPS, key="nav_step")
    if selected in STEPS:
        st.session_state.current_step = selected


def main() -> None:
    """Run the single-page, stateful screening workflow."""
    st.set_page_config(page_title="Skrining Risiko Jantung", page_icon=":material/favorite:", layout="wide")
    init_state()
    pending_step = st.session_state.pending_step
    if pending_step in STEPS:
        st.session_state.current_step = pending_step
        st.session_state.nav_step = pending_step
    st.session_state.pending_step = None
    db_store.init_db()
    if not st.session_state.user:
        if _handle_google_callback():
            return
        _authenticate()
        return
    _navigation()
    views = {
        STEP_INPUT: render_input,
        STEP_REVIEW: render_review,
        STEP_RESULT: render_result,
        STEP_HISTORY: render_history,
    }
    views.get(st.session_state.current_step, render_input)()

