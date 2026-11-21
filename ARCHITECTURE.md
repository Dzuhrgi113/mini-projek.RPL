# Struktur proyek modular

```text
.
├── app.py                       # Entrypoint Streamlit
├── src/
│   ├── app_shell.py              # State machine dan UI workflow tunggal
│   ├── validators.py             # Aturan validasi klinis dan normalisasi OCR
│   ├── input_validation.py       # Compatibility export untuk validator lama
│   ├── auth_manager.py           # Akun, rate limit, reset password aman
│   ├── db_store.py               # SQLite tenant-scoped
│   ├── ai_router.py              # Router LLM, anonimisasi, guardrail output
│   ├── ai_safety.py              # Pemeriksaan keselamatan deterministik
│   ├── rag_engine.py             # Retrieval ChromaDB dan embedding
│   ├── ingest_rag.py             # Build koleksi ChromaDB secara atomik
│   └── whatsapp_notifier.py      # Gateway, webhook tervalidasi, pengingat
├── scripts/
│   ├── preprocessing.py          # Preprocessing yang sama saat latih/inferensi
│   └── train_model.py
├── models/                       # Pipeline model dan metadata evaluasi
├── data/                         # Dataset dan SQLite runtime (diabaikan Git)
├── tests/                        # Unit test dan AppTest Streamlit
├── run_scheduler.py              # Worker pengingat mandiri
└── run_whatsapp_webhook.py       # Worker webhook mandiri
```

## Alur sesi

`Autentikasi → informed consent → input manual/OCR → verifikasi → hasil ML +
RAG aman → simpan riwayat atau kirim WhatsApp dengan persetujuan terpisah`.

Mode tamu hanya menggunakan `st.session_state`; ia tidak mempunyai `user_id`,
tidak menyimpan data SQLite, dan tidak dapat mengirim hasil ke WhatsApp.
