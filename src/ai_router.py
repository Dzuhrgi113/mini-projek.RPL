# -*- coding: utf-8 -*-
"""
Router Model AI Multi-Peran via 9Router (Gateway Lokal OpenAI-Compatible)
========================================================================
Menyalurkan permintaan Generative AI ke TIGA model yang lolos uji konektivitas
live pada gateway lokal 9Router, dengan pembagian peran:

  main      cx/gpt-5.6-luna         -> konsultasi & narasi langsung ke pasien
  support_1 cx/gpt-5.6-luna-review  -> rekomendasi risiko dari konteks hasil RAG
  support_2 cx/gpt-5.6-terra        -> analisis indikator lab di latar belakang

Rantai fallback dipertahankan agar tidak ada regresi:
  model peran -> dua model router lainnya -> Gemini langsung (perilaku lama)
  -> template rule-based (rekomendasi_fallback) di sisi pemanggil.

Konfigurasi dibaca SECARA DINAMIS setiap pemanggilan (pola yang sama dengan
whatsapp_notifier._cfg), sehingga perubahan .env langsung berlaku tanpa
restart server Streamlit.

Catatan: hanya jalur text-generation yang dirouting. Embeddings ChromaDB dan
ekstraksi dokumen multimodal (gambar/PDF lab) tetap memakai Gemini, karena
ketiga model pada allowlist gateway adalah model teks murni.
"""
import json
import logging
import os
import re
from typing import Any, Mapping

try:
    from . import ai_safety, validators
except ImportError:  # pragma: no cover - direct script imports
    import ai_safety
    import validators

try:
    import httpx
except ImportError:  # pragma: no cover
    httpx = None

log = logging.getLogger("ai_router")

DEFAULT_BASE_URL = "http://localhost:20128/v1"
DEFAULT_TIMEOUT = 60

ROLE_MAIN = "main"
ROLE_RAG = "support1"
ROLE_ANALYST = "support2"

# Model default per peran = 3 model yang mengembalikan jawaban "OK" saat uji
# live; dapat diganti lewat .env tanpa menyentuh kode.
ROLE_DEFAULTS = {
    ROLE_MAIN: ("ROUTER_MAIN_MODEL", "cx/gpt-5.6-luna"),
    ROLE_RAG: ("ROUTER_SUPPORT_MODEL_1", "cx/gpt-5.6-luna-review"),
    ROLE_ANALYST: ("ROUTER_SUPPORT_MODEL_2", "cx/gpt-5.6-terra"),
}
ROLES = (ROLE_MAIN, ROLE_RAG, ROLE_ANALYST)
_EMAIL_RE = re.compile(r"\b[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}\b")
_PHONE_RE = re.compile(r"(?<!\w)(?:\+?62|0)\d[\d\s().-]{7,15}\d(?!\w)")
_NIK_RE = re.compile(r"(?<!\d)\d{16}(?!\d)")

CLINICAL_FIELDS = (
    "age", "sex", "cp", "trestbps", "chol", "fbs", "thalach",
    "exang", "restecg", "slope", "oldpeak", "ca", "thal",
)
_NUMERIC_FIELDS = {"age", "trestbps", "chol", "thalach", "oldpeak", "ca"}
_BOOLEAN_FIELDS = {"fbs", "exang"}
_ENUM_VALUES = {
    "sex": {"male", "female"},
    "cp": {"0", "1", "2", "3", "typical angina", "atypical angina",
           "non-anginal pain", "asymptomatic"},
    "restecg": {"normal", "st-t wave abnormality", "left ventricular hypertrophy"},
    "slope": {"upsloping", "flat", "downsloping"},
    "thal": {"normal", "reversable defect", "reversible defect", "fixed defect"},
}
for _field, _values in validators.ENUM_FIELDS.items():
    _ENUM_VALUES.setdefault(_field, set()).update(
        str(value).lower() for value in _values
    )


def _clinical_payload(clinical_values: Mapping[str, Any]) -> dict[str, Any]:
    """Allowlist dan validasi field klinis agar metadata pasien tidak ikut terkirim."""
    allowed: dict[str, Any] = {}
    for key in CLINICAL_FIELDS:
        value = clinical_values.get(key)
        if key in _NUMERIC_FIELDS:
            try:
                number = float(value)
            except (TypeError, ValueError):
                continue
            if number == number and abs(number) != float("inf"):
                allowed[key] = int(number) if number.is_integer() else number
        elif key in _BOOLEAN_FIELDS:
            if isinstance(value, bool):
                allowed[key] = value
            elif str(value).strip().lower() in {"0", "1", "true", "false", "yes", "no"}:
                allowed[key] = str(value).strip().lower() in {"1", "true", "yes"}
        elif str(value).strip().lower() in _ENUM_VALUES[key]:
            allowed[key] = str(value).strip().lower()
    return allowed


def _cfg() -> dict:
    """Baca konfigurasi router terbaru dari environment setiap pemanggilan."""
    base_url = os.getenv("ROUTER_BASE_URL", DEFAULT_BASE_URL).strip().rstrip("/")
    api_key = os.getenv("ROUTER_API_KEY", "").strip()
    enabled = os.getenv("ROUTER_ENABLED", "true").strip().lower() != "false"
    try:
        timeout = float(os.getenv("ROUTER_TIMEOUT", DEFAULT_TIMEOUT))
    except (TypeError, ValueError):
        timeout = float(DEFAULT_TIMEOUT)
    models = {}
    for role, (env_key, default) in ROLE_DEFAULTS.items():
        models[role] = os.getenv(env_key, default).strip() or default
    return {
        "enabled": enabled,
        "base_url": base_url,
        "api_key": api_key,
        "timeout": timeout,
        "models": models,
    }


def is_configured() -> bool:
    """Router aktif bila gateway_enabled, ada API key, dan httpx tersedia."""
    cfg = _cfg()
    return bool(cfg["enabled"] and cfg["api_key"] and cfg["base_url"] and httpx is not None)


def model_for(role: str) -> str:
    return _cfg()["models"].get(role, ROLE_DEFAULTS.get(role, ("", ""))[1])


def _chain(role: str) -> list[str]:
    """Model utama peran dulu, lalu model router lain sebagai cadangan."""
    cfg = _cfg()
    ordered = [cfg["models"][role]]
    ordered += [cfg["models"][r] for r in ROLES if r != role]
    seen, uniq = set(), []
    for m in ordered:
        if m and m not in seen:
            seen.add(m)
            uniq.append(m)
    return uniq


def _post(cfg: dict, model: str, messages: list, temperature, max_tokens) -> str | None:
    """Satu panggilan /chat/completions. Return teks isi, atau None bila gagal."""
    payload = {"model": model, "messages": messages}
    if max_tokens:
        payload["max_tokens"] = max_tokens
    if temperature is not None:
        payload["temperature"] = temperature
    try:
        resp = httpx.post(
            f"{cfg['base_url']}/chat/completions",
            json=payload,
            headers={"Authorization": f"Bearer {cfg['api_key']}",
                     "Content-Type": "application/json"},
            timeout=cfg["timeout"],
        )
        if resp.status_code != 200:
            log.warning("Router %s HTTP %s: %s", model, resp.status_code,
                        resp.text[:180].replace("\n", " "))
            return None
        data = resp.json()
        choices = data.get("choices") or []
        if not choices:
            log.warning("Router %s tidak mengembalikan choices", model)
            return None
        content = (choices[0].get("message") or {}).get("content") or ""
        content = content.strip()
        return content or None
    except Exception as err:  # jaringan/timeout/format tak terduga
        log.warning("Router %s error: %s", model, err)
        return None


def chat(prompt: str, role: str = ROLE_MAIN, system: str | None = None,
         temperature: float | None = None, max_tokens: int | None = None) -> str | None:
    """Kirim prompt ke model peran via 9Router, dengan fallback antar model.
    Return None bila seluruh model router gagal (pemanggil wajib fallback
    ke Gemini / template lokal)."""
    if not is_configured():
        return None
    role = role if role in ROLE_DEFAULTS else ROLE_MAIN
    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})
    cfg = _cfg()
    for model in _chain(role):
        text = _post(cfg, model, messages, temperature, max_tokens)
        if text:
            return text
    return None


def _gemini_generate(prompt: str, *, temperature: float = 0.2,
                     max_tokens: int = 500) -> str | None:
    """Fallback Gemini tanpa menduplikasi konfigurasi kredensial RAG."""
    try:
        from .rag_engine import generate_text
    except ImportError:  # pragma: no cover - direct script imports
        from rag_engine import generate_text
    return generate_text(prompt, temperature=temperature, max_tokens=max_tokens)


def analyze_lab(data_lab: dict, persentase: float) -> str | None:
    """Tugas latar belakang model support_2: cerna angka lab pasien menjadi
    ringkasan klinis padat yang dipakai model utama sebagai konteks tambahan."""
    prompt = (
        "Analisis data lab jantung pasien berikut. Hasilkan maksimal 3 bullet "
        "singkat berbahasa Indonesia yang menandai indikator tidak normal, "
        "interpretnya secara klinis, dan risiko kardiovaskular yang relevan. "
        "DILARANG menyebut atau meresepkan obat. Tanpa pembuka/penutup.\n\n"
        f"DATA: {json.dumps(_clinical_payload(data_lab), ensure_ascii=False)}\n"
        f"SKOR SKRINING AWAL MODEL: {persentase:.1f}% (bukan probabilitas klinis)"
    )
    return chat(prompt, role=ROLE_ANALYST, temperature=0.2, max_tokens=320)


def review_guardrails(narasi: str) -> str | None:
    """Tugas latar belakang model support_1: meninjau narasi rekomendasi agar
    patuh guardrail medis (tanpa nama obat / diagnosis pasti)."""
    prompt = (
        "Periksa teks edukasi kesehatan berikut terhadap dua aturan: (1) tidak "
        "boleh menyebut nama obat atau meresepkan; (2) tidak boleh memberikan "
        "diagnosis medis pasti. Balas HANYA dengan 'PASS' bila kedua aturan "
        "dipenuhi, atau 'REVISI' diikuti satu kalimat saran perbaikan singkat "
        "berbahasa Indonesia.\n\nTEKS:\n" + _anonymize_text(narasi)[:3000]
    )
    return chat(prompt, role=ROLE_RAG, temperature=0.0, max_tokens=200)


def patient_safe_text(candidate: str | None) -> str | None:
    """Accept only deterministic-guardrail-compliant patient-facing text.

    The result of an LLM review is intentionally not trusted as the security
    boundary. ``ai_safety`` is local, deterministic, and works while external
    providers are unavailable.
    """
    if not candidate or ai_safety is None:
        return None
    if not ai_safety.is_safe_patient_text(candidate):
        return None
    return _anonymize_text(candidate).strip()


def patient_safe_lifestyle_text(candidate: str | None) -> str | None:
    """Final gate for patient-facing lifestyle text.

    In addition to the deterministic medication/diagnosis checks, require a
    non-truncated educational disclaimer before text can reach the UI.
    """
    safe = patient_safe_text(candidate)
    return safe if safe and _complete_lifestyle_text(safe) else None


def _lifestyle_prompt(clinical_values: Mapping[str, Any], risk_percent: float,
                     retrieved_context: str) -> str:
    allowed = _clinical_payload(clinical_values)
    try:
        risk = f"{float(risk_percent):.1f}%"
    except (TypeError, ValueError):
        risk = "tidak tersedia"
    context = _anonymize_text(str(retrieved_context or ""))[:5000]
    return (
        "Buat edukasi gaya hidup jantung dalam Bahasa Indonesia berdasarkan data "
        f"skrining anonim berikut: {json.dumps(allowed, ensure_ascii=False)}. "
        f"Skor skrining awal model: {risk}. Konteks pengetahuan: {context}\n"
        "Aturan mutlak: jangan menyebut, menganjurkan, atau mengubah obat/dosis; "
        "jangan memberi diagnosis pasti; tekankan kapan mencari pertolongan darurat; "
        "akhiri dengan bahwa ini edukasi, bukan diagnosis."
    )


def _complete_lifestyle_text(text: str | None) -> bool:
    """Tolak respons terpotong yang tidak memuat penutup edukasi."""
    if not text or len(text.strip()) < 80:
        return False
    return bool(re.search(
        r"bukan.{0,50}(?:diagnosis|pengganti\s+dokter)",
        text, re.IGNORECASE | re.DOTALL,
    ))


def generate_lifestyle_recommendation(
    clinical_values: Mapping[str, Any],
    risk_percent: float,
    retrieved_context: str = "",
) -> str | None:
    """Coba router lalu Gemini; setiap kandidat melewati guardrail lokal."""
    prompt = _lifestyle_prompt(clinical_values, risk_percent, retrieved_context)
    safe = patient_safe_text(
        chat(prompt, role=ROLE_RAG, temperature=0.2, max_tokens=4000)
    )
    if safe and _complete_lifestyle_text(safe):
        return safe
    safe = patient_safe_text(
        _gemini_generate(prompt, temperature=0.2, max_tokens=4000)
    )
    return safe if safe and _complete_lifestyle_text(safe) else None


def safe_lifestyle_recommendation(
    clinical_values: Mapping[str, Any],
    risk_percent: float,
    retrieved_context: str = "",
) -> str:
    """Generate a de-identified recommendation or return a safe local fallback.

    Only validated clinical fields are supplied to either provider. Names, email
    addresses, phone numbers, record IDs, and upload metadata never enter this
    prompt, and every provider response passes the same deterministic guardrail.
    """
    fallback = (
        ai_safety.safe_static_recommendation() if ai_safety else
        "Konsultasikan hasil skrining ini dengan tenaga kesehatan. "
        "Ini adalah edukasi, bukan diagnosis medis."
    )
    return generate_lifestyle_recommendation(
        clinical_values, risk_percent, retrieved_context
    ) or fallback


def _anonymize_text(text: str, *known_names: str) -> str:
    """Mask obvious identifiers and locally known names before model requests."""
    sanitized = str(text or "")
    for name in sorted(
        (str(value).strip() for value in known_names if value and str(value).strip()),
        key=len,
        reverse=True,
    ):
        sanitized = re.sub(re.escape(name), "[nama disamarkan]", sanitized,
                           flags=re.IGNORECASE)
    sanitized = _EMAIL_RE.sub("[email disamarkan]", sanitized)
    sanitized = _PHONE_RE.sub("[nomor disamarkan]", sanitized)
    return _NIK_RE.sub("[identitas disamarkan]", sanitized)


SYSTEM_WA_ASESOR = (
    "Kamu asisten kesehatan jantung yang menjawab pasien lewat chat WhatsApp. "
    "Aturan mutlak: (1) nada hangat, empatik, bahasa Indonesia sehari-hari yang "
    "mudah dipahami; (2) DILARANG menyebut nama obat, dosis, atau meresepkan apa "
    "pun; (3) DILARANG memberi diagnosis pasti — hanya edukasi dan kemungkinan; "
    "(4) bila pasien menyebut gejala bahaya (nyeri dada hebat/menjalar, sesak "
    "berat, pingsan, keringat dingin disertai nyeri dada), instruksikan SEGERA ke "
    "IGD/dokter atau telepon 119, taruh di kalimat pertama; (5) bila risiko "
    "pasien tinggi, dorong konsultasi dokter tanpa menakut-nakuti; (6) jawaban "
    "SANGAT RINGKAS untuk layar HP: maksimal 400 karakter, tanpa judul, tanpa "
    "markdown, tanpa tanda ** atau #, boleh daftar pendek berawalan '-'; "
    "(7) akhiri dengan disclaimer singkat: 'Ini edukasi AI, bukan pengganti "
    "dokter.' Kecuali sedang keadaan darurat. Untuk rencana aktivitas, jangan "
    "menyarankan jogging/olahraga berat sebagai keharusan; sarankan aktivitas "
    "ringan dan mulai bertahap, serta minta persetujuan dokter bila pasien "
    "berisiko tinggi, punya keterbatasan, atau belum pernah berolahraga. Jangan "
    "menetapkan target minum universal (misalnya 8 gelas); ingatkan mengikuti "
    "batas cairan dari dokter, terutama bila ada kondisi yang membatasi cairan. "
    "Jangan menyimpulkan diagnosis atau mengubah terapi dari data pemeriksaan."
)

TEMA_HARIAN = (
    "jalan kaki atau olahraga ringan pagi",
    "makan rendah garam dan perbanyak sayur buah",
    "ikuti anjuran dokter terkait asupan cairan dan cek tensi",
    "tidur cukup dan kelola stres",
    "mengurangi gorengan, rokok, dan minuman manis",
    "peregangan ringan dan cek detak jantung",
)


def _konteks_pasien(profil: dict | None) -> str:
    """Rangkum data klinis dari SQLite menjadi blok konteks singkat untuk prompt."""
    if not profil:
        return "(belum ada riwayat pemeriksaan pasien ini di database)"
    baris = [
        f"Usia: {profil.get('usia') or '-'}",
        "Gunakan indikator berikut sebagai data skrining, bukan diagnosis atau probabilitas klinis.",
    ]
    nilai = profil.get("nilai") or {}
    if nilai:
        ringkas = {k: nilai[k] for k in
                   ("trestbps", "chol", "fbs", "thalach", "exang", "age") if k in nilai}
        baris.append(f"Indikator lab: {ringkas}")
    return "\n".join(baris)


def jawab_konsultasi_wa(pesan: str, profil: dict | None = None,
                        nama: str = "") -> str | None:
    """Jawab pertanyaan kesehatan pasien via WhatsApp memakai model utama."""
    prompt = (
        f"Konteks pasien:\n{_konteks_pasien(profil)}\n\n"
        f"Pesan pasien: {_anonymize_text(pesan, nama, (profil or {}).get('nama'))}\n\n"
        "Balas pesan itu sekarang, patuhi semua aturan di atas."
    )
    return patient_safe_text(chat(
        prompt, role=ROLE_MAIN, system=SYSTEM_WA_ASESOR,
        temperature=0.6, max_tokens=400,
    ))


def rencana_pola_hidup(permintaan: str, profil: dict | None = None,
                       nama: str = "") -> str | None:
    """Susun rencana pola hidup sehat personal (jadwal olahraga, menu rendah "
    "garam, pengingat air) berdasar riwayat medis pasien."""
    prompt = (
        f"Permintaan pasien: {_anonymize_text(permintaan, nama, (profil or {}).get('nama'))}\n\n"
        f"Konteks riwayat medis pasien:\n{_konteks_pasien(profil)}\n\n"
        "Buat rencana harian yang konkret dan bisa langsung dijalankan: sertakan "
        "jam/waktu (contoh: 06:00 jalan santai ringan 10-20 menit), menu makan "
        "sederhana khas Indonesia yang rendah garam bila relevan, pengingat "
        "minum sesuai anjuran dokter (jangan menetapkan target cairan), dan "
        "satu langkah untuk stres atau tidur. Sesuaikan dengan angka lab dan "
        "risiko pasien; bila data riwayat tidak tersedia, nyatakan rencana umum "
        "dan anjurkan verifikasi dengan dokter sebelum memulai olahraga. Format: "
        "daftar baris pendek berawalan jam, tanpa judul, "
        "tanpa markdown, total maksimal 500 karakter. Tetap patuhi aturan tanpa "
        "nama obat dan tanpa diagnosis."
    )
    return patient_safe_text(chat(
        prompt, role=ROLE_MAIN, system=SYSTEM_WA_ASESOR,
        temperature=0.5, max_tokens=500,
    ))


def isi_pengingat_harian(rencana: str, profil: dict | None = None,
                        nama: str = "") -> str | None:
    """Susun pengingat harian yang variatif dan personal (berubah tiap hari)."""
    import datetime
    hari = datetime.date.today().timetuple().tm_yday
    tema = TEMA_HARIAN[hari % len(TEMA_HARIAN)]
    prompt = (
        "Buat SATU pesan pengingat pagi singkat untuk pasien.\n"
        f"Tema fokus hari ini: {tema}.\n\n"
        f"Rencana hidup sehat pasien:\n"
        f"{_anonymize_text(rencana, nama, (profil or {}).get('nama'))}\n\n"
        f"Konteks medis:\n{_konteks_pasien(profil)}\n\n"
        "Syarat: 1-3 kalimat saja, awali sapaan pagi yang ramah, sebut satu "
        "tindakan konkret hari ini yang mengikat pada kondisi jantung/tekanan "
        "darah pasien, tanpa nama obat, tanpa markdown, maksimal 300 karakter. "
        "Jangan gunakan kalimat template yang sama dengan hari sebelumnya."
    )
    return patient_safe_text(chat(
        prompt, role=ROLE_MAIN, system=SYSTEM_WA_ASESOR,
        temperature=0.9, max_tokens=300,
    ))


def diagnose() -> dict:
    """Ringkasan konfigurasi router untuk debug (tanpa API key penuh)."""
    cfg = _cfg()
    return {
        "enabled": cfg["enabled"],
        "base_url": cfg["base_url"] or "(kosong)",
        "key_present": bool(cfg["api_key"]),
        "key_masked": (cfg["api_key"][:8] + "...") if cfg["api_key"] else "(kosong)",
        "timeout": cfg["timeout"],
        "models": dict(cfg["models"]),
        "httpx_available": httpx is not None,
        "configured": is_configured(),
    }


if __name__ == "__main__":
    print("Diagnosa router:", diagnose())
    jawaban = chat("Balas hanya dengan kata: OK", role=ROLE_MAIN, max_tokens=8)
    print("Uji main model :", jawaban)
