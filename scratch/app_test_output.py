# -*- coding: utf-8 -*-
"""Smoke test headless: render halaman hasil (render_output_page) via AppTest."""
import sys
from streamlit.testing.v1 import AppTest

SAMPLE = {
    "age": 40, "sex": "Male", "cp": "atypical angina", "trestbps": 118,
    "chol": 190, "fbs": False, "restecg": "normal", "thalach": 170,
    "exang": False, "oldpeak": 0.4, "slope": "upsloping", "ca": 0, "thal": "normal",
}

at = AppTest.from_file("app.py", default_timeout=60)
at.run()

at.session_state["user"] = {
    "id": "usr-test", "email": "pasien@uji.id", "name": "Budi Santoso", "picture": "",
}
at.session_state["pasien_kontak"] = {"nama": "Budi Santoso", "no_wa": "081234567890"}
at.session_state["hasil_form"] = SAMPLE
at.session_state["page"] = "output"

at.run()

exc = list(at.exception)
if exc:
    print("HAS_EXCEPTION")
    for e in exc:
        print("EXC:", str(e)[:400])
    sys.exit(1)

# Kumpulkan semua markdown untuk memastikan blok dashboard ter-render.
md_texts = " ".join(str(m.value) for m in at.markdown)
markers = [
    "hds-profile-card",
    "hds-summary-grid",
    "hds-ring-svg",
    "Hasil Estimasi Risiko Kardiovaskular",
    "Rekomendasi Personal Klinis",
    "hds-vital-card",
]
missing = [k for k in markers if k not in md_texts]
print("BUTTONS:", len(at.button))
print("MISSING_MARKERS:", missing)
print("OK" if not missing else "INCOMPLETE")
sys.exit(0 if not missing else 2)
