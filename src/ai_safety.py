"""Deterministic output checks for patient-facing AI recommendations."""

import re


_UNSAFE_MEDICATION = re.compile(
    r"\b(?:"
    r"aspirin|warfarin|heparin|apixaban|rivaroxaban|clopidogrel|"
    r"atorvastatin|simvastatin|rosuvastatin|amlodipine|"
    r"captopril|lisinopril|ramipril|losartan|valsartan|"
    r"bisoprolol|propranolol|metoprolol|nitroglycerin|"
    r"metformin|insulin"
    r")\b",
    re.IGNORECASE,
)
_PRESCRIPTION_LANGUAGE = re.compile(
    r"\b(?:minum|konsumsi|gunakan|berikan|tingkatkan|kurangi|hentikan)"
    r"\b.{0,60}\b(?:obat|tablet|kapsul|dosis|mg|mcg|ml)\b",
    re.IGNORECASE | re.DOTALL,
)
_CERTAIN_DIAGNOSIS = re.compile(
    r"\b(?:anda pasti menderita|anda didiagnosis|diagnosis anda adalah|"
    r"anda mengalami penyakit jantung)\b",
    re.IGNORECASE,
)


def is_safe_patient_text(text: str) -> bool:
    """Reject explicit prescribing, common cardiac drug names, and certainty."""
    if not isinstance(text, str) or not text.strip():
        return False
    return not any(pattern.search(text) for pattern in (
        _UNSAFE_MEDICATION, _PRESCRIPTION_LANGUAGE, _CERTAIN_DIAGNOSIS,
    ))


def safe_static_recommendation() -> str:
    """Conservative fallback independent of model output or external services."""
    return (
        "Saya belum dapat menyusun rekomendasi personal dengan aman saat ini. "
        "Untuk sementara, ikuti arahan tenaga kesehatan yang merawat Anda dan "
        "jadwalkan konsultasi untuk membahas hasil skrining ini. Jangan mengubah "
        "atau menghentikan pengobatan berdasarkan jawaban chatbot. "
        "Jika mengalami nyeri dada berat, sesak napas berat, pingsan, atau "
        "gejala mendadak yang mengkhawatirkan, segera cari pertolongan darurat. "
        "Catatan: ini adalah edukasi, bukan diagnosis medis."
    )
