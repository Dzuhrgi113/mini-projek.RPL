"""Clinical input validation shared by forms, OCR review, and inference.

This module deliberately contains no Streamlit code, so the same rules are
enforced by the UI, background tasks, and automated tests.
"""

from __future__ import annotations

import math
from typing import Any, Mapping


FIELD_RANGES: dict[str, tuple[float, float]] = {
    "age": (18, 120),
    "trestbps": (70, 250),
    "chol": (100, 600),
    "thalach": (60, 220),
    "oldpeak": (-5, 10),
    "ca": (0, 3),
}
ENUM_FIELDS: dict[str, set[str]] = {
    "sex": {"Male", "Female"},
    "cp": {"typical angina", "atypical angina", "non-anginal", "asymptomatic"},
    "restecg": {"normal", "st-t abnormality", "lv hypertrophy"},
    "slope": {"upsloping", "flat", "downsloping"},
    "thal": {"normal", "fixed defect", "reversable defect"},
}
BOOLEAN_FIELDS = frozenset({"fbs", "exang"})
REQUIRED_FIELDS = frozenset(FIELD_RANGES) | frozenset(ENUM_FIELDS) | BOOLEAN_FIELDS


def coerce_ocr_values(values: Mapping[str, Any]) -> dict[str, Any]:
    """Return OCR strings converted to model-ready primitives where possible.

    Invalid values are preserved for ``validate_patient_data`` to explain to
    the patient. Missing values are never filled from another form.
    """
    normalized = dict(values)
    for field in ("fbs", "exang"):
        value = str(normalized.get(field, "")).strip().lower()
        if value in {"true", "1", "yes", "ya"}:
            normalized[field] = True
        elif value in {"false", "0", "no", "tidak"}:
            normalized[field] = False
    for field in FIELD_RANGES:
        value = normalized.get(field)
        if value in (None, ""):
            continue
        try:
            number = float(value)
        except (TypeError, ValueError):
            continue
        normalized[field] = int(number) if field in {"age", "ca"} else number
    return normalized


def validate_patient_data(values: Mapping[str, Any]) -> list[str]:
    """Return patient-facing validation errors; an empty list permits inference."""
    if not isinstance(values, Mapping):
        return ["Data pemeriksaan tidak valid."]

    errors: list[str] = []
    for field in sorted(REQUIRED_FIELDS):
        value = values.get(field)
        if value is None or value == "":
            errors.append(f"{field} wajib diisi.")
            continue
        if field in FIELD_RANGES:
            try:
                number = float(value)
            except (TypeError, ValueError):
                errors.append(f"{field} harus berupa angka.")
                continue
            lower, upper = FIELD_RANGES[field]
            if not math.isfinite(number) or not lower <= number <= upper:
                errors.append(f"{field} harus berada pada rentang {lower:g}–{upper:g}.")
            elif field in {"age", "ca"} and not number.is_integer():
                errors.append(f"{field} harus berupa bilangan bulat.")
        elif field in ENUM_FIELDS and value not in ENUM_FIELDS[field]:
            errors.append(f"Nilai {field} tidak termasuk pilihan yang valid.")
        elif field in BOOLEAN_FIELDS and not isinstance(value, bool):
            errors.append(f"{field} harus berupa pilihan ya atau tidak.")
    return errors


def validate_extracted_data(values: Mapping[str, Any]) -> list[str]:
    """Validate reviewed OCR output without silently completing missing fields."""
    if not isinstance(values, Mapping):
        return ["Hasil ekstraksi bukan objek data yang valid."]
    missing = REQUIRED_FIELDS - values.keys()
    return [f"Dokumen belum memuat data {field}." for field in sorted(missing)] + validate_patient_data(values)
