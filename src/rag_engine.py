# -*- coding: utf-8 -*-
"""
Mesin Pencari RAG & Integrasi LLM (9Router -> Gemini)
=====================================================
Sesuai Master Blueprint bagian 4 (RAG Layer & LLM Generation Layer) dan
bagian 5 Step 4: mencari konteks rekomendasi paling relevan dari ChromaDB
berdasarkan indikator lab pasien, lalu meracik narasi saran dengan LLM.

Generasi teks memakai model support_1 pada gateway 9Router (peran
`ROLE_RAG`) lebih dulu; bila router mati/tidak terkonfigurasi, sistem jatuh
kembali ke Gemini langsung sehingga perilaku lama tetap terjaga.

Provider embedding: Gemini `gemini-embedding-001` (3072 dim) agar ruang vektor
antara ingestion dan query selalu konsisten (tetap di Gemini, karena model
router pada allowlist adalah model teks murni).
"""
import logging
import math
import os
import json
import re
from typing import Any

import chromadb

try:
    from . import ai_router
except ImportError:  # pragma: no cover - direct script imports
    import ai_router

log = logging.getLogger("rag_engine")

EMBEDDING_MODEL = os.getenv("GEMINI_EMBEDDING_MODEL", "gemini-embedding-001")
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
try:
    from dotenv import load_dotenv
    load_dotenv(os.path.join(_ROOT, ".env"), override=False)
except ImportError:  # pragma: no cover
    pass
EMBEDDING_MODEL = os.getenv("GEMINI_EMBEDDING_MODEL", "").strip() or EMBEDDING_MODEL
CHROMA_PATH = os.path.join(_ROOT, "chroma_db")
COLLECTION_NAME = "jantung_kb"
COLLECTION_MANIFEST = os.path.join(CHROMA_PATH, "active_collection.json")

_genai_ready = False
_genai_api_key = None


def _router_chat(prompt: str, role: str) -> str | None:
    """Coba generasi teks lewat gateway 9Router; None bila tidak tersedia."""
    if ai_router is None:
        return None
    try:
        return ai_router.chat(prompt, role=role)
    except Exception:
        return None


def _ensure_genai():
    """Konfigurasi genai dari .env (idempotent, aman di-import dari app)."""
    global _genai_ready, _genai_api_key, EMBEDDING_MODEL
    try:
        from dotenv import load_dotenv
        load_dotenv(os.path.join(_ROOT, ".env"), override=False)
    except ImportError:
        pass
    EMBEDDING_MODEL = (os.getenv("GEMINI_EMBEDDING_MODEL", "").strip()
                       or "gemini-embedding-001")
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key or api_key == "ISI_API_KEY_ANDA_DISINI":
        return False
    if _genai_ready and _genai_api_key == api_key:
        return True
    try:
        import google.generativeai as genai
        genai.configure(api_key=api_key)
        _genai_api_key = api_key
        _genai_ready = True
    except ImportError:
        return False
    return True


def embed_texts(texts: list[str], *, task_type: str = "RETRIEVAL_QUERY") -> list[list[float]]:
    """Embed sekelompok teks dan validasi bentuk vektor sebelum dipakai Chroma."""
    if not isinstance(texts, list) or not texts:
        raise ValueError("Daftar teks untuk embedding tidak boleh kosong.")
    if any(not isinstance(text, str) or not text.strip() for text in texts):
        raise ValueError("Semua teks embedding harus berupa string non-kosong.")
    if not _ensure_genai():
        raise RuntimeError("GEMINI_API_KEY tidak tersedia; embedding tidak dapat dibuat.")
    import google.generativeai as genai
    try:
        resp = genai.embed_content(model=EMBEDDING_MODEL, content=texts,
                                   task_type=task_type)
        emb = resp["embedding"]
    except Exception as err:
        raise RuntimeError("Permintaan embedding Gemini gagal.") from err
    if isinstance(emb, dict):
        emb = emb.get("values")
    if emb and isinstance(emb[0], (int, float)):
        emb = [emb]
    if not isinstance(emb, list) or len(emb) != len(texts):
        raise RuntimeError("Jumlah embedding tidak sesuai dengan jumlah teks.")

    vectors: list[list[float]] = []
    dimension = None
    for vector in emb:
        if not isinstance(vector, list) or not vector:
            raise RuntimeError("Embedding kosong atau memiliki format tidak valid.")
        if dimension is None:
            dimension = len(vector)
        if len(vector) != dimension:
            raise RuntimeError("Dimensi embedding tidak konsisten dalam satu batch.")
        if any(isinstance(value, bool) or not isinstance(value, (int, float))
               or not math.isfinite(float(value)) for value in vector):
            raise RuntimeError("Embedding mengandung nilai non-numerik atau non-finite.")
        vectors.append([float(value) for value in vector])
    return vectors


def generate_text(prompt: str, *, temperature: float = 0.2,
                  max_tokens: int = 4000) -> str | None:
    """Fallback generasi Gemini langsung; guardrail diterapkan oleh pemanggil."""
    if not _ensure_genai():
        return None
    try:
        import google.generativeai as genai
        model = genai.GenerativeModel(os.getenv("GEMINI_MODEL", "gemini-3.5-flash"))
        response = model.generate_content(
            prompt, request_options={"timeout": 90},
            generation_config={"temperature": temperature, "max_output_tokens": max_tokens},
        )
        candidates = getattr(response, "candidates", None) or []
        if not candidates:
            log.warning("Gemini tidak mengembalikan kandidat teks.")
            return None
        finish_reason = getattr(candidates[0], "finish_reason", None)
        if finish_reason is not None and int(finish_reason) != 1:
            log.warning("Gemini berhenti tanpa respons lengkap (finish_reason=%s).", finish_reason)
            return None
        text = (getattr(response, "text", "") or "").strip()
        return text or None
    except Exception as err:
        log.warning("Gemini text generation gagal: %s", err)
        return None


def active_collection_name() -> str:
    """Resolve the atomically published knowledge-base collection."""
    try:
        with open(COLLECTION_MANIFEST, encoding="utf-8") as file:
            name = json.load(file).get("collection", "")
        if re.fullmatch(r"jantung_kb(?:_[a-f0-9]{12})?", name):
            return name
    except (OSError, ValueError, AttributeError, TypeError):
        pass
    return COLLECTION_NAME


def build_query(data_pasien: dict) -> str:
    """Ubah hanya field klinis menjadi kalimat pencarian vektor yang presisi."""
    parts = []

    def number(key: str) -> float | None:
        try:
            value = float(data_pasien.get(key))
            return value if math.isfinite(value) else None
        except (TypeError, ValueError):
            return None

    def flag(nama, key, ambang, di_atas=True, satuan=""):
        value = number(key)
        if value is not None and (value > ambang if di_atas else value < ambang):
            parts.append(f"{nama} {value:g}{satuan} {'tinggi' if di_atas else 'rendah'}")

    def as_bool(value: Any) -> bool:
        if isinstance(value, str):
            return value.strip().lower() in {"1", "true", "yes", "ya"}
        return value in (True, 1)

    flag("Tekanan darah (tensi)", "trestbps", 140, satuan=" mmHg")
    flag("Kolesterol total", "chol", 200, satuan=" mg/dL")
    if as_bool(data_pasien.get("fbs")):
        parts.append("Gula darah puasa tinggi")

    age, thalach = number("age"), number("thalach")
    if age is not None and thalach is not None and thalach < 0.90 * (220 - age):
        parts.append("Kapasitas latihan jantung rendah, detak maksimal di bawah target")
    if as_bool(data_pasien.get("exang")):
        parts.append("Nyeri dada saat beraktivitas fisik (angina)")

    cp = str(data_pasien.get("cp") or "").strip().lower()
    cp_labels = {
        "0": "Nyeri dada angina khas", "typical angina": "Nyeri dada angina khas",
        "1": "Nyeri dada angina atipikal", "atypical angina": "Nyeri dada angina atipikal",
        "2": "Nyeri dada non-anginal", "non-anginal pain": "Nyeri dada non-anginal",
        "non-anginal": "Nyeri dada non-anginal",
        "3": "Tanpa gejala nyeri dada (asimtomatik)",
        "asymptomatic": "Tanpa gejala nyeri dada (asimtomatik)",
    }
    if cp in cp_labels:
        parts.append(cp_labels[cp])

    oldpeak = number("oldpeak")
    if oldpeak is not None and oldpeak > 0:
        parts.append(f"Depresi segmen ST saat aktivitas {oldpeak:g}")
    ca = number("ca")
    if ca is not None and ca > 0:
        parts.append(f"Jumlah pembuluh koroner utama yang terlibat {ca:g}")

    thal = str(data_pasien.get("thal") or "").strip().lower()
    thal_labels = {
        "reversable defect": "Kelainan thal reversibel",
        "reversible defect": "Kelainan thal reversibel",
        "fixed defect": "Kelainan thal tetap",
    }
    if thal in thal_labels:
        parts.append(thal_labels[thal])

    if not parts:
        parts.append("Angka lab normal, pencegahan dan gaya hidup sehat jantung")
    return ". ".join(parts)


def _compatible_collection(collection: Any) -> bool:
    stored_model = (collection.metadata or {}).get("embedding_model")
    return not stored_model or stored_model == EMBEDDING_MODEL


def is_rag_available(auto_build: bool = True) -> bool:
    """Cek koleksi aktif, ukuran, dan kesesuaian model embedding."""
    if not _ensure_genai():
        return False
    try:
        client = chromadb.PersistentClient(path=CHROMA_PATH)
        collection = client.get_collection(active_collection_name())
        if collection.count() > 0 and _compatible_collection(collection):
            return True
    except Exception as err:
        log.info("Koleksi RAG aktif belum siap: %s", err)
    if not auto_build:
        return False
    try:
        try:
            from .ingest_rag import build_vector_db
        except ImportError:  # pragma: no cover - direct script imports
            from ingest_rag import build_vector_db
        build_vector_db()
        client = chromadb.PersistentClient(path=CHROMA_PATH)
        collection = client.get_collection(active_collection_name())
        return collection.count() > 0 and _compatible_collection(collection)
    except Exception as err:
        log.warning("Pembangunan otomatis RAG gagal: %s", err)
        return False


def retrieve_context(data_pasien: dict, n_results: int = 3, *,
                     client: Any | None = None) -> str | None:
    """Cari konteks paling relevan; log penyebab dan None bila RAG gagal."""
    try:
        if not isinstance(n_results, int) or n_results < 1:
            raise ValueError("n_results harus bilangan bulat positif.")
        client = client or chromadb.PersistentClient(path=CHROMA_PATH)
        collection = client.get_collection(active_collection_name())
        count = collection.count()
        if count == 0:
            return None
        if not _compatible_collection(collection):
            log.warning("Model embedding koleksi RAG tidak sesuai; rebuild diperlukan.")
            return None
        query_vec = embed_texts(
            [build_query(data_pasien)], task_type="RETRIEVAL_QUERY"
        )[0]
        results = collection.query(
            query_embeddings=[query_vec], n_results=min(n_results, count),
            include=["documents", "metadatas", "distances"],
        )
        docs = [d for d in (results.get("documents") or [[]])[0] if d]
        if not docs:
            return None
        log.debug("RAG similarity distances: %s",
                  (results.get("distances") or [[]])[0])
        return "\n---\n".join(docs)
    except Exception as err:
        log.warning("Retrieval RAG gagal: %s", err)
        return None


def get_rag_recommendation(data_pasien: dict, probabilitas_risiko: float) -> str | None:
    """Paket konteks RAG dan data klinis teranonimasi ke generator berguardrail.

    Return None bila retrieval atau seluruh generator gagal. Pemanggil tetap
    wajib menyediakan fallback statis.
    """
    context = retrieve_context(data_pasien)
    if context is None or ai_router is None:
        return None
    generate = getattr(ai_router, "generate_lifestyle_recommendation", None)
    if generate is None:
        return None
    try:
        candidate = generate(data_pasien, probabilitas_risiko, context)
        return ai_router.patient_safe_text(candidate)
    except Exception as err:
        log.warning("Generasi rekomendasi RAG gagal: %s", err)
        return None


if __name__ == "__main__":
    demo = {"trestbps": 150, "chol": 250, "fbs": True, "age": 55, "thalach": 130}
    print("Query  :", build_query(demo))
    print("Konteks:\n", retrieve_context(demo))
