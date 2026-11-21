"""Smoke test: modul TERPADU (Asisten + Penjadwalan) via Streamlit AppTest tanpa login."""
from streamlit.testing.v1 import AppTest

at = AppTest.from_file("app.py", default_timeout=60)
at.run()

# Bypass login gate + duduk di halaman input (semua tab dirender).
at.session_state["user"] = {
    "id": "usr-test", "email": "pasien@uji.id", "name": "Budi Santoso", "picture": "",
}
at.session_state["pasien_kontak"] = {"nama": "Budi Santoso", "no_wa": "081234567890"}
at.session_state["page"] = "input"
at.run()

assert not at.exception, f"EXCEPTION: {at.exception}"
print("EXCEPTION:", [str(e.value) for e in at.exception] if at.exception else "none")

md = " ".join(m.value for m in at.markdown)
cap = " ".join(c.value for c in at.caption)
hay = md + " " + cap
markers = [
    "Asisten WhatsApp",              # hero terpadu
    "Pengaturan Jadwal Pengingat",   # panel penjadwalan (embed)
    "Uji chat dua arah",             # asisten chat (embed)
    "Kotak masuk WhatsApp",          # inbox (embed)
]
missing = [m for m in markers if m not in hay]
print("MISSING:", missing)

# Status bersama HANYA sekali: metrik Webhook/Scheduler harus ada.
labels = [x.label for x in at.metric]
print("METRICS:", labels)
sel = [s.label for s in at.selectbox]
print("PENGATURAN + ASISTEN SELBOX:", [x for x in sel if x in ("Pilih Pasien", "Pasien", "Jam", "AM/PM")])
print("RESULT:", "OK" if not missing and "Webhook" in labels else "FAIL")
