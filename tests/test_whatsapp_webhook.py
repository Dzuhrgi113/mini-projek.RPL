import http.client
import json
import os
import sys
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import whatsapp_notifier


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

    def _post(self, payload, headers=None):
        connection = http.client.HTTPConnection(self.host, self.port, timeout=5)
        body = payload if isinstance(payload, bytes) else json.dumps(payload).encode()
        request_headers = {"Content-Type": "application/json"}
        request_headers.update(headers or {})
        request_headers["Content-Length"] = str(len(body))
        connection.request(
            "POST", "/test-hook?token=test-token", body=body,
            headers=request_headers)
        response = connection.getresponse()
        result = response.status
        response.read()
        connection.close()
        return result

    def test_oversized_body_is_rejected_before_processing(self):
        self.assertEqual(self._post(b"x" * (10 * 1024 + 1)), 413)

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


if __name__ == "__main__":
    unittest.main()
