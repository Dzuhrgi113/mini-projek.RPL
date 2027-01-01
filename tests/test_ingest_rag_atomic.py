import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import mock_open, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import ingest_rag
import rag_engine


class _Collection:
    def __init__(self):
        self.documents = []
        self.metadatas = []
        self.ids = []
        self.embeddings = []

    def add(self, documents, metadatas, ids, embeddings):
        self.documents.extend(documents)
        self.metadatas.extend(metadatas)
        self.ids.extend(ids)
        self.embeddings.extend(embeddings)

    def count(self):
        return len(self.documents)


class _Client:
    def __init__(self):
        self.collection = _Collection()
        self.created = []
        self.deleted = []

    def create_collection(self, **kwargs):
        self.created.append(kwargs)
        return self.collection

    def delete_collection(self, name):
        self.deleted.append(name)


class AtomicIngestionTests(unittest.TestCase):
    def test_failed_build_keeps_previous_active_collection(self):
        with tempfile.TemporaryDirectory() as directory:
            manifest = Path(directory) / "active_collection.json"
            client = _Client()
            real_open = open
            source_open = mock_open(read_data="Konten knowledge base untuk pengujian atomik. " * 4)

            def open_source_or_file(path, *args, **kwargs):
                if str(path) == "ignored.txt":
                    return source_open(path, *args, **kwargs)
                return real_open(path, *args, **kwargs)

            patches = [
                patch.object(ingest_rag, "CHROMA_PATH", directory),
                patch.object(ingest_rag, "COLLECTION_MANIFEST", str(manifest)),
                patch.object(rag_engine, "COLLECTION_MANIFEST", str(manifest)),
                patch.object(ingest_rag.chromadb, "PersistentClient", return_value=client),
                patch.object(ingest_rag, "locate_kb_files", return_value=["ignored.txt"]),
                patch("builtins.open", side_effect=open_source_or_file),
            ]
            for item in patches:
                item.start()
            try:
                with patch.object(ingest_rag, "embed_texts",
                                  return_value=[[0.1, 0.2, 0.3]]):
                    self.assertEqual(ingest_rag.build_vector_db(verbose=False), 1)
                previous = json.loads(manifest.read_text(encoding="utf-8"))["collection"]
                self.assertEqual(rag_engine.active_collection_name(), previous)

                with patch.object(ingest_rag, "embed_texts",
                                  side_effect=RuntimeError("embedding unavailable")):
                    with self.assertRaisesRegex(RuntimeError, "embedding unavailable"):
                        ingest_rag.build_vector_db(verbose=False)
                self.assertEqual(
                    json.loads(manifest.read_text(encoding="utf-8"))["collection"],
                    previous,
                )
                self.assertTrue(client.deleted)
            finally:
                for item in reversed(patches):
                    item.stop()


class ChunkingAndSourceTests(unittest.TestCase):
    def test_all_project_knowledge_sources_are_discovered(self):
        sources = {Path(path).name for path in ingest_rag.locate_kb_files()}
        self.assertIn("knowledge_base.txt", sources)
        self.assertIn("panduan_kesehatan.txt", sources)

    def test_chunks_keep_heading_context_and_respect_size_limit(self):
        text = (
            "PANDUAN JANTUNG\r\n\r\n"
            "1. TEKANAN DARAH\r\n\r\n"
            "Tekanan darah tinggi perlu dipantau.\r\n\r\n"
            + "Kolesterol " * 180
        )
        chunks = ingest_rag.chunk_text(text, max_chars=400, overlap=60)
        self.assertGreater(len(chunks), 1)
        self.assertTrue(all(len(chunk) <= 400 for chunk in chunks))
        self.assertTrue(any("TEKANAN DARAH" in chunk for chunk in chunks))
        self.assertTrue(any("Kolesterol" in chunk for chunk in chunks))

    def test_build_ingests_every_source_with_provenance(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            first = root / "knowledge_base.txt"
            second = root / "panduan_kesehatan.txt"
            first.write_text("1. GERAK\n\nJalan cepat secara teratur.", encoding="utf-8")
            second.write_text("1. DIAM\n\nPilih sayur dan buah.", encoding="utf-8")
            chroma_path = root / "chroma_db"
            manifest = root / "active_collection.json"
            client = _Client()

            def fake_embed(texts, **_kwargs):
                return [[float(index + 1), 0.5] for index, _ in enumerate(texts)]

            with patch.object(ingest_rag, "CHROMA_PATH", str(chroma_path)), \
                 patch.object(ingest_rag, "COLLECTION_MANIFEST", str(manifest)), \
                 patch.object(ingest_rag, "locate_kb_files", return_value=[str(first), str(second)]), \
                 patch.object(ingest_rag.chromadb, "PersistentClient", return_value=client), \
                 patch.object(ingest_rag, "embed_texts", side_effect=fake_embed) as embed:
                count = ingest_rag.build_vector_db(verbose=False)

            self.assertEqual(count, client.collection.count())
            self.assertEqual(
                {item["source"] for item in client.collection.metadatas},
                {"knowledge_base.txt", "panduan_kesehatan.txt"},
            )
            self.assertEqual(len(client.collection.ids), len(set(client.collection.ids)))
            self.assertTrue(all(
                call.kwargs["task_type"] == "RETRIEVAL_DOCUMENT"
                for call in embed.call_args_list
            ))
            self.assertTrue(manifest.exists())


if __name__ == "__main__":
    unittest.main()
