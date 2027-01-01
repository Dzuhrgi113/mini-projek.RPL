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
import logging
import re
import uuid
from typing import Any

# Konsol Windows (cp1252) tidak bisa mencetak emoji; paksa UTF-8 agar aman.
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import chromadb  # noqa: E402
import rag_engine  # noqa: E402

from rag_engine import (CHROMA_PATH, COLLECTION_MANIFEST, COLLECTION_NAME,  # noqa: E402
                        embed_texts)

# Kandidat sumber knowledge base; semua file yang ada diindeks agar
# panduan umum dan detail parameter klinis saling melengkapi.
KB_CANDIDATES = [
    "knowledge_base.md", "knowledge_base.txt",
    "panduan_kesehatan.md", "panduan_kesehatan.txt",
]
log = logging.getLogger("ingest_rag")


def locate_kb_files() -> list[str]:
    paths = [os.path.join(ROOT, name) for name in KB_CANDIDATES
             if os.path.isfile(os.path.join(ROOT, name))]
    if not paths:
        raise FileNotFoundError(
            "Knowledge base tidak ditemukan. Pastikan salah satu file ada di root proyek: "
            f"{KB_CANDIDATES}")
    return paths


def locate_kb() -> str:
    """Kompatibilitas untuk pemanggil lama yang hanya membutuhkan sumber pertama."""
    return locate_kb_files()[0]


_HEADING_RE = re.compile(r"^\s*(\d+[.)]|[A-Z][.)])\s+(\S.*)$")


def _heading(line: str) -> tuple[int, str] | None:
    stripped = line.strip()
    match = _HEADING_RE.match(stripped)
    if match:
        level = 1 if match.group(1)[0].isdigit() else 2
        return level, stripped
    letters = [char for char in stripped if char.isalpha()]
    if stripped and len(stripped) <= 140 and letters and all(
            char.isupper() for char in letters):
        return 0, stripped
    return None


def _parse_entries(text: str) -> list[tuple[str, str]]:
    """Gabungkan paragraf dengan jalur judul yang masih berlaku."""
    entries: list[tuple[str, str]] = []
    context: list[str] = []
    paragraph: list[str] = []

    def flush_paragraph() -> None:
        body = "\n".join(paragraph).strip()
        if body:
            entries.append((" > ".join(context), body))
        paragraph.clear()

    for raw_line in text.replace("\r\n", "\n").replace("\r", "\n").splitlines():
        line = raw_line.strip()
        heading = _heading(line)
        if heading:
            flush_paragraph()
            level, title = heading
            if level == 0:
                context[:] = [title]
            elif level == 1:
                context[:] = context[:1] + [title]
            else:
                context[:] = context[:2] + [title]
        elif not line:
            flush_paragraph()
        else:
            paragraph.append(line)
    flush_paragraph()
    return entries


def _split_body(body: str, limit: int, overlap: int):
    """Pecah teks panjang di batas kata dengan sedikin overlap."""
    limit = max(1, limit)
    overlap = max(0, min(overlap, limit - 1))
    while len(body) > limit:
        end = body.rfind(" ", max(1, int(limit * 0.6)), limit)
        if end < max(1, int(limit * 0.6)):
            end = limit
        piece = body[:end].strip()
        if piece:
            yield piece
        next_start = max(0, end - overlap)
        if next_start > 0 and next_start < len(body) and not body[next_start].isspace():
            boundary = body.find(" ", next_start)
            if boundary != -1:
                next_start = boundary + 1
        if next_start <= 0:
            next_start = end
        body = body[next_start:].lstrip()
    if body:
        yield body


def chunk_text(text: str, max_chars: int = 1200, overlap: int = 120) -> list[str]:
    """Chunk berbasis bagian dengan judul kontekstual dan batas ukuran."""
    if max_chars < 100:
        raise ValueError("max_chars minimal 100.")
    if not isinstance(text, str) or not text.strip():
        return []

    chunks: list[str] = []
    pending_heading: str | None = None
    pending_parts: list[str] = []
    pending_length = 0

    def flush_pending() -> None:
        nonlocal pending_heading, pending_parts, pending_length
        if not pending_parts:
            return
        body = "\n".join(pending_parts)
        prefix = f"{pending_heading}\n" if pending_heading else ""
        for piece in _split_body(body, max_chars - len(prefix), overlap):
            chunks.append(f"{prefix}{piece}".strip())
        pending_heading = None
        pending_parts = []
        pending_length = 0

    for heading, body in _parse_entries(text.lstrip("\ufeff")):
        prefix = f"{heading}\n" if heading else ""
        body_limit = max(1, max_chars - len(prefix))
        if len(body) > body_limit:
            flush_pending()
            for piece in _split_body(body, body_limit, overlap):
                chunks.append(f"{prefix}{piece}".strip())
            continue
        if (pending_heading != heading or
                (pending_parts and pending_length + len(body) + 1 > body_limit)):
            flush_pending()
            pending_heading = heading
        pending_parts.append(body)
        pending_length += len(body) + (1 if len(pending_parts) > 1 else 0)
    flush_pending()
    return chunks


def build_vector_db(verbose: bool = True) -> int:
    kb_paths = locate_kb_files()
    documents: list[str] = []
    metadatas: list[dict[str, Any]] = []
    for source_index, kb_path in enumerate(kb_paths):
        with open(kb_path, encoding="utf-8-sig") as f:
            text = f.read()
        for chunk_index, chunk in enumerate(chunk_text(text)):
            documents.append(chunk)
            metadatas.append({
                "source": os.path.basename(kb_path),
                "source_index": source_index,
                "chunk_index": chunk_index,
            })
    if not documents:
        raise ValueError("Knowledge base kosong; koleksi aktif tidak diubah.")

    os.makedirs(CHROMA_PATH, exist_ok=True)
    client = chromadb.PersistentClient(path=CHROMA_PATH)
    version = uuid.uuid4().hex[:12]
    collection_name = f"{COLLECTION_NAME}_{version}"
    source_names = [os.path.basename(path) for path in kb_paths]
    created = False
    published = False
    try:
        collection = client.create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine", "embedding_model": rag_engine.EMBEDDING_MODEL,
                      "sources": ",".join(source_names), "chunk_count": len(documents)},
        )
        created = True

        BATCH = 20
        for start in range(0, len(documents), BATCH):
            batch = documents[start:start + BATCH]
            embeddings = embed_texts(batch, task_type="RETRIEVAL_DOCUMENT")
            collection.add(
                documents=batch,
                embeddings=embeddings,
                ids=[f"doc_{i}" for i in range(start, start + len(batch))],
                metadatas=metadatas[start:start + len(batch)],
            )
        if collection.count() != len(documents):
            raise RuntimeError("Verifikasi jumlah chunk gagal; koleksi aktif tidak diubah.")

        manifest_tmp = COLLECTION_MANIFEST + ".tmp"
        try:
            with open(manifest_tmp, "w", encoding="utf-8") as f:
                json.dump({
                    "collection": collection_name,
                    "embedding_model": rag_engine.EMBEDDING_MODEL,
                    "sources": source_names,
                    "chunk_count": len(documents),
                }, f, ensure_ascii=False)
                f.flush()
                os.fsync(f.fileno())
            os.replace(manifest_tmp, COLLECTION_MANIFEST)
            published = True
        finally:
            if os.path.exists(manifest_tmp):
                os.remove(manifest_tmp)
    except Exception:
        if created and not published:
            try:
                client.delete_collection(collection_name)
            except Exception as err:
                log.warning("Koleksi RAG gagal tidak dapat dibersihkan: %s", err)
        raise

    if verbose:
        print(f"✅ Berhasil memproses {len(documents)} chunk dari "
              f"{', '.join(source_names)} ke ChromaDB ({collection_name}).")
    return len(documents)


if __name__ == "__main__":
    build_vector_db()
