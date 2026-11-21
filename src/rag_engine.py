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
import os
import json
import re

import chromadb

try:
    import ai_router
except ImportError:  # pragma: no cover
    ai_router = None

EMBEDDING_MODEL = os.getenv("GEMINI_EMBEDDING_MODEL", "gemini-embedding-001")
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CHROMA_PATH = os.path.join(_ROOT, "chroma_db")
COLLECTION_NAME = "jantung_kb"
COLLECTION_MANIFEST = os.path.join(CHROMA_PATH, "active_collection.json")

_genai_ready = False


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
    global _genai_ready
    if _genai_ready:
        return True
    try:
        from dotenv import load_dotenv
        load_dotenv(override=True)
    except ImportError:
        pass
    api_key = os.getenv("GEMINI_API_KEY", "")
    if not api_key or api_key == "ISI_API_KEY_ANDA_DISINI":
        return False
    try:
        import google.generativeai as genai
        genai.configure(api_key=api_key)
        _genai_ready = True

    except ImportError:
        return False
    return True


def embed_texts(texts: list[str]) -> list[list[float]]:
    """Embed sekelompok teks memakai Gemini embedding model."""
    if not _ensure_genai():
        raise RuntimeError("GEMINI_API_KEY tidak tersedia; embedding tidak dapat dibuat.")
    import google.generativeai as genai
    resp = genai.embed_content(model=EMBEDDING_MODEL, content=texts,
                               task_type="SEMANTIC_SIMILARITY")
    emb = resp["embedding"]
    # Some API versions return dict with 'values' or a flat list per item.
    if isinstance(emb, dict):
        emb = emb["values"]
    if emb and isinstance(emb[0], (int, float)):
        emb = [emb]  # single text was embedded
    return emb


def active_collection_name() -> str:
    """Resolve the atomically published knowledge-base collection."""
    try:
        with open(COLLECTION_MANIFEST, encoding="utf-8") as file:
            name = json.load(file).get("collection", "")
        if re.fullmatch(r"jantung_kb(?:_[a-f0-9]{12})?", name):
            return name
    except (OSError, ValueError, AttributeError):
        pass
    return COLLECTION_NAME


def build_query(data_pasien: dict) -> str:
    """Ubah parameter pasien yang bermasalah menjadi kalimat pencarian vektor
    (Blueprint §4 langkah 4 — diperkaya penanda status agar retrieval presisi)."""
    parts = []

    def flag(nama, nilai, ambang, di_atas=True, satuan=""):
        try:
            v = float(nilai)
        except (TypeError, ValueError):
            return
        buruk = v > ambang if di_atas else v < ambang
        if buruk:
            parts.append(f"{nama} {v:g}{satuan} {'tinggi' if di_atas else 'rendah'}")

    flag("Tekanan darah (tensi)", data_pasien.get("trestbps"), 140, satuan=" mmHg")
    flag("Kolesterol total", data_pasien.get("chol"), 200, satuan=" mg/dL")
    fbs = data_pasien.get("fbs")
    if fbs in (True, 1, "1"):
        parts.append(f"Gula darah puasa tinggi ({data_pasien.get('fbs')})")
    age, thalach = data_pasien.get("age"), data_pasien.get("thalach")
    try:
        if age is not None and thalach is not None:
            maks = 220 - int(age)
            if float(thalach) < 0.90 * maks:
                parts.append("Kapasitas latihan jantung rendah, detak maksimal di bawah target")
    except (TypeError, ValueError):
        pass
    exang = data_pasien.get("exang")
    if exang in (True, 1, "1"):
        parts.append("Nyeri dada saat beraktivitas fisik")

    if not parts:
        parts.append("Angka lab normal, pencegahan dan gaya hidup sehat jantung")
    return ". ".join(parts)


def is_rag_available(auto_build: bool = True) -> bool:
    """Cek kesiapan basis vektor; bangun otomatis bila belum ada."""
    if not _ensure_genai():
        return False
    if not os.path.exists(os.path.join(CHROMA_PATH, "chroma.sqlite3")) and auto_build:
        try:
            from ingest_rag import build_vector_db
            build_vector_db()
        except Exception:
            return False
    if not os.path.exists(os.path.join(CHROMA_PATH, "chroma.sqlite3")):
        return False
    try:
        client = chromadb.PersistentClient(path=CHROMA_PATH)
        client.get_collection(active_collection_name())
        return True
    except Exception:
        return False


def retrieve_context(data_pasien: dict, n_results: int = 3) -> str | None:
    """Cari paragraf knowledge base paling relevan di ChromaDB.
    Mengembalikan teks konteks gabungan, atau None bila RAG tidak tersedia."""
    try:
        client = chromadb.PersistentClient(path=CHROMA_PATH)
        collection = client.get_collection(active_collection_name())
        query_vec = embed_texts([build_query(data_pasien)])[0]
        results = collection.query(query_embeddings=[query_vec], n_results=n_results)
        docs = [d for d in (results.get("documents") or [[]])[0] if d]
        if not docs:
            return None
        return "\n---\n".join(docs)
    except Exception:
        return None


def get_rag_recommendation(data_pasien: dict, probabilitas_risiko: float) -> str | None:
    """Blueprint §5 Step 4: paket [Data Lab] + [Risiko ML] + [Konteks RAG] +
    [Guardrails] -> narasi rekomendasi personal dari LLM router (fallback
    Gemini). Return None bila seluruh panggilan gagal (pemanggil wajib punya
    fallback)."""
    context = retrieve_context(data_pasien)
    if context is None:
        return None

    prompt = f"""
    Kamu adalah asisten edukasi kesehatan jantung virtual.

    DATA PASIEN:
    {data_pasien}

    PROBABILITAS RISIKO JANTUNG (Sistem ML): {probabilitas_risiko:.1f}%

    PANGKALAN PENGETAHUAN TERKAIT (RAG Context):
    {context}

    TUGAS DAN ATURAN MUTLAK:
    1. Analisis singkat angka lab pasien berdasarkan konteks yang diberikan.
    2. Berikan saran gaya hidup (diet, olahraga terukur, manajemen stres) secara spesifik.
    3. DILARANG KERAS meresepkan atau menyebutkan nama obat-obatan medis.
    4. Jika risiko > 70%, sarankan pasien untuk SEGERA ke dokter secara tenang.
    5. Selalu tutup dengan disclaimer:
       "Catatan: Analisis ini merupakan edukasi deteksi dini berbasis AI, bukan pengganti diagnosis medis resmi dokter."
    """
    # 1) Router 9Router — model support_1 (rekomendasi dari konteks RAG)
    teks = _router_chat(prompt, getattr(ai_router, "ROLE_RAG", "support1"))
    if teks:
        return teks
    # 2) Fallback: Gemini langsung (perilaku lama)
    if not _ensure_genai():
        return None
    import google.generativeai as genai
    try:
        model = genai.GenerativeModel(os.getenv("GEMINI_MODEL", "gemini-3.5-flash"))
        return model.generate_content(prompt, request_options={"timeout": 90}).text
    except Exception:
        return None


if __name__ == "__main__":
    demo = {"trestbps": 150, "chol": 250, "fbs": True, "age": 55, "thalach": 130}
    print("Query  :", build_query(demo))
    print("Konteks:\n", retrieve_context(demo))
