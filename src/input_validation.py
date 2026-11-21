"""Strict validation for patient-entered and OCR-extracted screening inputs."""

import math
from typing import Any


FIELD_RANGES = {
    "age": (18, 120),
    "trestbps": (70, 250),
    "chol": (50, 600),
    "thalach": (30, 250),
    "oldpeak": (-5, 10),
    "ca": (0, 3),
}
ENUM_FIELDS = {
    "sex": {"Male", "Female"},
    "cp": {"typical angina", "atypical angina", "non-anginal", "asymptomatic"},
    "restecg": {"normal", "st-t abnormality", "lv hypertrophy"},
    "slope": {"upsloping", "flat", "downsloping"},
    "thal": {"normal", "fixed defect", "reversable defect"},
}
BOOLEAN_FIELDS = {"fbs", "exang"}
REQUIRED_FIELDS = set(FIELD_RANGES) | set(ENUM_FIELDS) | BOOLEAN_FIELDS


def validate_patient_data(values: dict[str, Any]) -> list[str]:
    """Return user-readable issues; empty means the complete record is usable."""
    if not isinstance(values, dict):
        return ["Data pemeriksaan tidak valid."]

    errors = []
    for field in sorted(REQUIRED_FIELDS):
        if field not in values or values[field] is None or values[field] == "":
            errors.append(f"Data {field} belum tersedia.")
            continue

        value = values[field]
        if field in FIELD_RANGES:
            try:
                number = float(value)
            except (TypeError, ValueError):
                errors.append(f"Data {field} harus berupa angka.")
                continue
            lower, upper = FIELD_RANGES[field]
            if not math.isfinite(number) or not lower <= number <= upper:
                errors.append(f"Data {field} harus berada pada rentang {lower}–{upper}.")
            elif field in {"age", "ca"} and not number.is_integer():
                errors.append(f"Data {field} harus berupa bilangan bulat.")
        elif field in ENUM_FIELDS and value not in ENUM_FIELDS[field]:
            errors.append(f"Nilai {field} tidak termasuk pilihan yang valid.")
        elif field in BOOLEAN_FIELDS and not isinstance(value, bool):
            errors.append(f"Data {field} harus berupa ya/tidak yang valid.")

    return errors


def validate_extracted_data(values: dict[str, Any]) -> list[str]:
    """Validate OCR output without filling missing values from another source."""
    if not isinstance(values, dict):
        return ["Hasil ekstraksi bukan objek data yang valid."]
    missing = REQUIRED_FIELDS - values.keys()
    errors = [f"Dokumen belum memuat data {field}." for field in sorted(missing)]
    errors.extend(validate_patient_data(values))
    return errors


# Compatibility export: older callers import ``input_validation`` directly,
# while the modular app uses ``validators``. Keep one clinical rule source.
try:  # imported as ``src.input_validation``
    from .validators import (  # type: ignore[no-redef]
        BOOLEAN_FIELDS,
        ENUM_FIELDS,
        FIELD_RANGES,
        REQUIRED_FIELDS,
        coerce_ocr_values,
        validate_extracted_data,
        validate_patient_data,
    )
except ImportError:  # imported with ``src`` added to sys.path
    from validators import (  # type: ignore[no-redef]
        BOOLEAN_FIELDS,
        ENUM_FIELDS,
        FIELD_RANGES,
        REQUIRED_FIELDS,
        coerce_ocr_values,
        validate_extracted_data,
        validate_patient_data,
    )
