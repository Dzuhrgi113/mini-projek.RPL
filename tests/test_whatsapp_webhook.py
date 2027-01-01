import http.client
import json
import os
import sys
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from fastapi import Request
from fastapi.testclient import TestClient
from starlette.background import BackgroundTasks

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))
import whatsapp_notifier
import wa_webhook


class WebhookProtectionTests(unittest.TestCase):
    def setUp(self):
        self.env = patch.dict(os.environ, {
            "WA_WEBHOOK_ENABLED": "true",
            "WA_WEBHOOK_HOST": "127.0.0.1",
            "WA_WEBHOOK_PORT": "0",
            "WA_WEBHOOK_PATH": "/test-hook",
            "WA_WEBHOOK_TOKEN": "test-token",
        }, clear=False)
        self.env.start()
        whatsapp_notifier._WEBHOOK.update(
            server=None, thread=None, error="", host="", port=0)
        status = whatsapp_notifier.mulai_webhook_server()
        self.assertTrue(status["aktif"])
        self.host = whatsapp_notifier._WEBHOOK["host"]
        self.port = whatsapp_notifier._WEBHOOK["port"]

    def tearDown(self):
        server = whatsapp_notifier._WEBHOOK.get("server")
        if server:
            server.shutdown()
            server.server_close()
        whatsapp_notifier._WEBHOOK.update(
            server=None, thread=None, error="", host="", port=0)
        self.env.stop()

    def _post(self, payload, headers=None, send_body=True):
        connection = http.client.HTTPConnection(self.host, self.port, timeout=5)
        body = payload if isinstance(payload, bytes) else json.dumps(payload).encode()
        request_headers = {"Content-Type": "application/json"}
        request_headers.update(headers or {})
        request_headers["Content-Length"] = str(len(body))
        if send_body:
            connection.request(
                "POST", "/test-hook?token=test-token", body=body,
                headers=request_headers)
        else:
            connection.putrequest("POST", "/test-hook?token=test-token")
            for key, value in request_headers.items():
                connection.putheader(key, value)
            connection.endheaders()
        response = connection.getresponse()
        result = response.status
        response.read()
        connection.close()
        return result

    def test_oversized_body_is_rejected_before_processing(self):
        self.assertEqual(self._post(b"x" * (10 * 1024 + 1), send_body=False), 413)

    def test_valid_payload_is_accepted_and_sanitized(self):
        called = threading.Event()
        captured = {}

        def fake_process(sender, message, name, inboxid):
            captured.update(sender=sender, message=message, name=name, inboxid=inboxid)
            called.set()

        with patch.object(whatsapp_notifier, "proses_balasan", side_effect=fake_process):
            status = self._post({
                "sender": "6281234567890",
                "message": "  halo\u0000 ",
                "name": "Budi\n",
                "inboxid": "123",
            })
            self.assertEqual(status, 200)
            self.assertTrue(called.wait(2))
        self.assertEqual(captured["message"], "halo")
        self.assertEqual(captured["name"], "Budi")


class FonnteWebhookTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.env = patch.dict(os.environ, {
            "FONNTE_WEBHOOK_TOKEN": "",
            "WA_WEBHOOK_TOKEN": "",
            "GEMINI_API_KEY": "",
        }, clear=False)
        self.env.start()

    def tearDown(self):
        self.env.stop()

    def _request(self, body: bytes, content_type: str = "application/json") -> Request:
        async def receive():
            return {"type": "http.request", "body": body, "more_body": False}

        scope = {
            "type": "http",
            "asgi": {"version": "3.0"},
            "http_version": "1.1",
            "method": "POST",
            "scheme": "http",
            "path": "/webhook/fonnte",
            "raw_path": b"/webhook/fonnte",
            "query_string": b"",
            "root_path": "",
            "headers": [(b"content-type", content_type.encode())],
            "client": ("test", 12345),
            "server": ("test", 80),
        }
        return Request(scope, receive)

    async def test_json_payload_is_acknowledged_before_background_processing(self):
        tasks = BackgroundTasks()
        processor = Mock()
        payload = {
            "sender": "0812-3456-7890",
            "message": "Halo, saya ingin bertanya",
            "name": "Budi",
            "inboxid": "inbox-json-1",
        }
        with patch.object(wa_webhook.db_store, "owner_id_by_wa", return_value="patient@example.test") as owner, \
             patch.object(wa_webhook.db_store, "has_wa_chat_inbound", return_value=False), \
             patch.object(wa_webhook.db_store, "save_wa_chat_log", return_value=17) as save_log, \
             patch.object(wa_webhook, "_process_message", processor):
            result = await wa_webhook.fonnte_webhook(
                self._request(json.dumps(payload).encode()), tasks)

        self.assertEqual(result, {"accepted": True, "queued": True})
        owner.assert_called_once_with("6281234567890")
        save_log.assert_called_once_with(
            "patient@example.test", "6281234567890", "inbound",
            "Halo, saya ingin bertanya", "received", "inbox-json-1")
        processor.assert_not_called()
        self.assertEqual(len(tasks.tasks), 1)

        await tasks()
        processor.assert_called_once_with(
            "patient@example.test", "6281234567890",
            "Halo, saya ingin bertanya", "Budi", "inbox-json-1")

    async def test_form_payload_is_supported_and_normalized(self):
        tasks = BackgroundTasks()
        processor = Mock()
        body = b"sender=%2B6281234567890&message=Halo+form&inboxid=inbox-form-1"
        with patch.object(wa_webhook.db_store, "owner_id_by_wa", return_value="patient@example.test") as owner, \
             patch.object(wa_webhook.db_store, "has_wa_chat_inbound", return_value=False), \
             patch.object(wa_webhook.db_store, "save_wa_chat_log", return_value=18), \
             patch.object(wa_webhook, "_process_message", processor):
            result = await wa_webhook.fonnte_webhook(
                self._request(body, "application/x-www-form-urlencoded"), tasks)

        self.assertEqual(result, {"accepted": True, "queued": True})
        owner.assert_called_once_with("6281234567890")
        await tasks()
        processor.assert_called_once_with(
            "patient@example.test", "6281234567890",
            "Halo form", "", "inbox-form-1")

    async def test_duplicate_inboxid_is_not_processed_twice(self):
        tasks = BackgroundTasks()
        processor = Mock()
        payload = {"sender": "6281234567890", "message": "Halo", "inboxid": "duplicate-1"}
        with patch.object(wa_webhook.db_store, "owner_id_by_wa", return_value="patient@example.test"), \
             patch.object(wa_webhook.db_store, "has_wa_chat_inbound", return_value=True), \
             patch.object(wa_webhook.db_store, "save_wa_chat_log") as save_log, \
             patch.object(wa_webhook, "_process_message", processor):
            result = await wa_webhook.fonnte_webhook(
                self._request(json.dumps(payload).encode()), tasks)

        self.assertEqual(result, {"accepted": True, "duplicate": True})
        self.assertEqual(tasks.tasks, [])
        save_log.assert_not_called()
        processor.assert_not_called()

    def test_health_endpoint_reports_webhook_status(self):
        with patch.object(wa_webhook.whatsapp_notifier, "is_configured", return_value=True):
            response = TestClient(wa_webhook.app).get("/health")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["status"], "ok")
        self.assertTrue(response.json()["webhook"])
        self.assertTrue(response.json()["fonnte_configured"])

    def test_gemini_prompt_contains_screening_history_and_rag_context(self):
        fake_model = Mock()
        fake_model.generate_content.return_value = SimpleNamespace(text="Jawaban aman")
        fake_rag = Mock()
        fake_rag.is_rag_available.return_value = True
        fake_rag.retrieve_context.return_value = "Konteks RAG uji"
        profile = {
            "nama": "Budi", "usia": 58, "risiko": 41.0,
            "nilai": {
                "trestbps": 130, "chol": 220, "thalach": 140,
                "label_model": "positif", "threshold_prediksi": 0.4138,
                "model_version": "test-model",
            },
        }
        with patch.dict(os.environ, {"GEMINI_API_KEY": "test-key"}), \
             patch("google.generativeai.configure") as configure, \
             patch("google.generativeai.GenerativeModel", return_value=fake_model), \
             patch.object(wa_webhook, "rag_engine", fake_rag):
            answer = wa_webhook._gemini_reply(
                "Apa yang harus saya lakukan?", profile, "Pasien: Halo\nChatbot: Selamat pagi")

        self.assertEqual(answer, "Jawaban aman")
        configure.assert_called_once_with(api_key="test-key")
        prompt = fake_model.generate_content.call_args.args[0]
        self.assertIn('"nama": "Budi"', prompt)
        self.assertIn('"label_model": "positif"', prompt)
        self.assertIn('"threshold_prediksi": 0.4138', prompt)
        self.assertIn('"model_version": "test-model"', prompt)
        self.assertIn("Pasien: Halo", prompt)
        self.assertIn("Konteks RAG uji", prompt)
        self.assertIn("Apa yang harus saya lakukan?", prompt)
        fake_rag.retrieve_context.assert_called_once_with(
            profile["nilai"], n_results=3)


if __name__ == "__main__":
    unittest.main()
