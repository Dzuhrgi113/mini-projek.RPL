import importlib
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

import ai_router
import rag_engine


class _Collection:
    def __init__(self, documents=None, metadata=None):
        self.documents = documents or ["relevant context"]
        self.metadata = metadata or {"embedding_model": rag_engine.EMBEDDING_MODEL}
        self.last_query = None

    def count(self):
        return len(self.documents)

    def query(self, **kwargs):
        self.last_query = kwargs
        docs = list(reversed(self.documents))
        return {
            "documents": [docs],
            "metadatas": [[{"source": "test.txt"} for _ in docs]],
            "distances": [[0.1 * (index + 1) for index in range(len(docs))]],
        }


class _Client:
    def __init__(self, collection):
        self.collection = collection

    def get_collection(self, _name):
        return self.collection


class EmbeddingValidationTests(unittest.TestCase):
    def test_embedding_request_uses_retrieval_task_type(self):
        response = {"embedding": [[0.1, 0.2], [0.3, 0.4]]}
        with patch.object(rag_engine, "_ensure_genai", return_value=True), \
             patch("google.generativeai.embed_content", return_value=response) as embed:
            result = rag_engine.embed_texts(["first", "second"], task_type="RETRIEVAL_DOCUMENT")
        self.assertEqual(result, response["embedding"])
        self.assertEqual(embed.call_args.kwargs["task_type"], "RETRIEVAL_DOCUMENT")

    def test_default_embedding_task_type_is_retrieval_query(self):
        response = {"embedding": [[0.1, 0.2]]}
        with patch.object(rag_engine, "_ensure_genai", return_value=True), \
             patch("google.generativeai.embed_content", return_value=response) as embed:
            rag_engine.embed_texts(["query"])
        self.assertEqual(embed.call_args.kwargs["task_type"], "RETRIEVAL_QUERY")

    def test_malformed_embedding_batches_are_rejected(self):
        responses = [
            {"embedding": [[0.1, 0.2]]},
            {"embedding": []},
            {"embedding": [[0.1], [0.2, 0.3]]},
            {"embedding": [["bad", "values"]]},
            {"embedding": [[float("nan"), 0.2]]},
        ]
        for response in responses:
            with self.subTest(response=response), \
                 patch.object(rag_engine, "_ensure_genai", return_value=True), \
                 patch("google.generativeai.embed_content", return_value=response):
                with self.assertRaises(RuntimeError):
                    rag_engine.embed_texts(["first", "second"])


class GenerationValidationTests(unittest.TestCase):
    def test_gemini_rejects_truncated_response(self):
        response = SimpleNamespace(
            text="Respons terpotong",
            candidates=[SimpleNamespace(finish_reason=2)],
        )
        with patch.object(rag_engine, "_ensure_genai", return_value=True), \
             patch("google.generativeai.GenerativeModel") as model_class, \
             self.assertLogs("rag_engine", level="WARNING"):
            model_class.return_value.generate_content.return_value = response
            result = rag_engine.generate_text("prompt")
        self.assertIsNone(result)

    def test_gemini_accepts_stop_response_with_adequate_budget(self):
        response = SimpleNamespace(
            text="Respons lengkap",
            candidates=[SimpleNamespace(finish_reason=1)],
        )
        with patch.object(rag_engine, "_ensure_genai", return_value=True), \
             patch("google.generativeai.GenerativeModel") as model_class:
            model_class.return_value.generate_content.return_value = response
            result = rag_engine.generate_text("prompt")
            config = model_class.return_value.generate_content.call_args.kwargs["generation_config"]
        self.assertEqual(result, "Respons lengkap")
        self.assertEqual(config["max_output_tokens"], 4000)


class QueryAndRetrievalTests(unittest.TestCase):
    def test_query_includes_additional_clinical_risk_signals(self):
        query = rag_engine.build_query({
            "age": 55, "trestbps": 150, "chol": 250, "fbs": True,
            "thalach": 130, "cp": "typical angina", "oldpeak": 2.5,
            "ca": 2, "thal": "reversable defect", "nama": "Budi",
            "email": "budi@example.test",
        })
        for term in ("angina", "ST", "pembuluh", "thal"):
            self.assertIn(term.lower(), query.lower())
        self.assertNotIn("Budi", query)
        self.assertNotIn("budi@example.test", query)
        self.assertIn("non-anginal", rag_engine.build_query({"cp": "non-anginal"}).lower())

    def test_retrieve_context_uses_injected_client_and_filters_empty_documents(self):
        collection = _Collection(["relevant context", None])
        client = _Client(collection)
        with patch.object(rag_engine.chromadb, "PersistentClient") as persistent, \
             patch.object(rag_engine, "embed_texts", return_value=[[0.1, 0.2]]) as embed:
            result = rag_engine.retrieve_context({"chol": 250}, client=client)
        self.assertEqual(result, "relevant context")
        persistent.assert_not_called()
        self.assertEqual(embed.call_args.kwargs["task_type"], "RETRIEVAL_QUERY")
        self.assertEqual(collection.last_query["n_results"], 2)

    def test_retrieve_context_rejects_embedding_model_mismatch(self):
        collection = _Collection(metadata={"embedding_model": "different-model"})
        with patch.object(rag_engine, "embed_texts") as embed:
            result = rag_engine.retrieve_context(
                {"chol": 250}, client=_Client(collection)
            )
        self.assertIsNone(result)
        embed.assert_not_called()

    def test_retrieve_context_logs_chroma_failures(self):
        collection = _Collection()
        collection.query = lambda **_kwargs: (_ for _ in ()).throw(RuntimeError("query failed"))
        with patch.object(rag_engine, "embed_texts", return_value=[[0.1, 0.2]]), \
             self.assertLogs("rag_engine", level="WARNING"):
            result = rag_engine.retrieve_context(
                {"chol": 250}, client=_Client(collection)
            )
        self.assertIsNone(result)

    def test_manifest_with_non_string_collection_falls_back_safely(self):
        with tempfile.TemporaryDirectory() as directory:
            manifest = Path(directory) / "active_collection.json"
            manifest.write_text(json.dumps({"collection": 42}), encoding="utf-8")
            with patch.object(rag_engine, "COLLECTION_MANIFEST", str(manifest)):
                self.assertEqual(rag_engine.active_collection_name(), rag_engine.COLLECTION_NAME)

    def test_package_import_uses_the_same_router_module(self):
        package_rag = importlib.import_module("src.rag_engine")
        package_router = importlib.import_module("src.ai_router")
        self.assertIs(package_rag.ai_router, package_router)


class RecommendationSafetyTests(unittest.TestCase):
    def test_rag_recommendation_omits_pii_and_rejects_unsafe_output(self):
        values = {
            "age": 55, "chol": 230, "nama": "Budi",
            "email": "budi@example.test", "record_id": "record-1",
        }
        with patch.object(rag_engine, "retrieve_context", return_value="Konteks aman."), \
             patch.object(ai_router, "chat", return_value="Minum aspirin setiap hari.") as chat, \
             patch.object(ai_router, "_gemini_generate", return_value=None):
            result = rag_engine.get_rag_recommendation(values, 42.0)
        self.assertIsNone(result)
        prompt = chat.call_args.args[0]
        for value in ("Budi", "budi@example.test", "record-1"):
            self.assertNotIn(value, prompt)

    def test_rag_recommendation_returns_guarded_gemini_fallback(self):
        expected = (
            "Mulai jalan ringan, jaga pola makan, dan konsultasikan hasil skrining "
            "dengan dokter. Ini edukasi, bukan diagnosis medis."
        )
        with patch.object(rag_engine, "retrieve_context", return_value="Konteks aman."), \
             patch.object(ai_router, "chat", return_value=None), \
             patch.object(ai_router, "_gemini_generate", return_value=expected):
            result = rag_engine.get_rag_recommendation({"age": 55, "chol": 230}, 42.0)
        self.assertEqual(result, expected)


if __name__ == "__main__":
    unittest.main()
