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

    def add(self, documents, **_kwargs):
        self.documents.extend(documents)

    def count(self):
        return len(self.documents)


class _Client:
    def __init__(self):
        self.collection = _Collection()

    def create_collection(self, **_kwargs):
        return self.collection


class AtomicIngestionTests(unittest.TestCase):
    def test_failed_build_keeps_previous_active_collection(self):
        with tempfile.TemporaryDirectory() as directory:
            manifest = Path(directory) / "active_collection.json"
            client = _Client()
            real_open = open
            source_open = mock_open(read_data="A" * 100)

            def open_source_or_file(path, *args, **kwargs):
                if str(path) == "ignored.txt":
                    return source_open(path, *args, **kwargs)
                return real_open(path, *args, **kwargs)

            patches = [
                patch.object(ingest_rag, "CHROMA_PATH", directory),
                patch.object(ingest_rag, "COLLECTION_MANIFEST", str(manifest)),
                patch.object(rag_engine, "COLLECTION_MANIFEST", str(manifest)),
                patch.object(ingest_rag.chromadb, "PersistentClient", return_value=client),
                patch.object(ingest_rag, "locate_kb", return_value="ignored.txt"),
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
            finally:
                for item in reversed(patches):
                    item.stop()


if __name__ == "__main__":
    unittest.main()
