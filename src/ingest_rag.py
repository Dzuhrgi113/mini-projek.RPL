# -*- coding: utf-8 -*-
"""
Script Ingestion RAG — Membangun Basis Data Vektor ChromaDB
===========================================================
Sesuai Master Blueprint bagian 5 Step 2: memotong `knowledge_base` menjadi
paragraf (chunk), membuat embedding dengan Gemini, dan menyimpannya ke
ChromaDB persisten di ./chroma_db dengan koleksi "jantung_kb".

Cara pakai:
    python src/ingest_rag.py
"""
import os
import sys
import json
import uuid

# Konsol Windows (cp1252) tidak bisa mencetak emoji; paksa UTF-8 agar aman.
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import chromadb  # noqa: E402

from rag_engine import (CHROMA_PATH, COLLECTION_MANIFEST, COLLECTION_NAME,  # noqa: E402
                        EMBEDDING_MODEL, embed_texts)

# Kandidat sumber knowledge base (Blueprint memakai .md; proyek ini punya .txt)
KB_CANDIDATES = ["knowledge_base.md", "knowledge_base.txt"]


def locate_kb() -> str:
    for name in KB_CANDIDATES:
        path = os.path.join(ROOT, name)
        if os.path.exists(path):
            return path
    raise FileNotFoundError(
        f"Knowledge base tidak ditemukan. Pastikan salah satu file ada di root proyek: {KB_CANDIDATES}")


def chunk_text(text: str) -> list[str]:
    """Pemotongan sederhana berdasarkan paragraf/bagian (Blueprint §5 Step 2),
    dengan judul bagian disertakan agar chunk tetap berkonteks."""
    chunks = [c.strip() for c in text.split("\n\n") if c.strip()]
    # Gabungkan chunk yang terlalu pendek ke tetangganya agar retrieval bermakna
    merged = []
    for c in chunks:
        if merged and (len(c) < 80 or len(merged[-1]) < 80):
            merged[-1] = merged[-1] + "\n" + c
        else:
            merged.append(c)
    return merged


def build_vector_db(verbose: bool = True) -> int:
    kb_path = locate_kb()
    with open(kb_path, encoding="utf-8") as f:
        text = f.read()

    client = chromadb.PersistentClient(path=CHROMA_PATH)
    os.makedirs(CHROMA_PATH, exist_ok=True)
    chunks = chunk_text(text)
    if not chunks:
        raise ValueError("Knowledge base kosong; koleksi aktif tidak diubah.")

    version = uuid.uuid4().hex[:12]
    collection_name = f"{COLLECTION_NAME}_{version}"
    collection = client.create_collection(
        name=collection_name,
        metadata={"hnsw:space": "cosine", "embedding_model": EMBEDDING_MODEL,
                  "source": os.path.basename(kb_path)},
    )

    BATCH = 20
    for start in range(0, len(chunks), BATCH):
        batch = chunks[start:start + BATCH]
        embeddings = embed_texts(batch)
        collection.add(
            documents=batch,
            embeddings=embeddings,
            ids=[f"doc_{i}" for i in range(start, start + len(batch))],
            metadatas=[{"source": os.path.basename(kb_path), "chunk_index": i}
                       for i in range(start, start + len(batch))],
        )
    if collection.count() != len(chunks):
        raise RuntimeError("Verifikasi jumlah chunk gagal; koleksi aktif tidak diubah.")

    manifest_tmp = COLLECTION_MANIFEST + ".tmp"
    try:
        with open(manifest_tmp, "w", encoding="utf-8") as f:
            json.dump({"collection": collection_name}, f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(manifest_tmp, COLLECTION_MANIFEST)
    finally:
        if os.path.exists(manifest_tmp):
            os.remove(manifest_tmp)

    if verbose:
        print(f"✅ Berhasil memproses {len(chunks)} chunk dari "
              f"{os.path.basename(kb_path)} ke ChromaDB ({collection_name}).")
    return len(chunks)


if __name__ == "__main__":
    build_vector_db()
