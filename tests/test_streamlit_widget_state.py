import json
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import httpx
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

import ai_router
import ai_safety
import auth_manager
import db_store
import rag_engine


class ConsentWidgetStateTests(unittest.TestCase):
    def test_guest_form_renders_whatsapp_consent_without_widget_state_error(self):
        app_path = Path(__file__).resolve().parents[1] / "app.py"
        app = AppTest.from_file(str(app_path), default_timeout=45).run()
        guest_button = next(
            button for button in app.button if "Mode Tamu" in button.label
        )

        app = guest_button.click().run()

        self.assertFalse(app.exception)
        consent = next(
            checkbox for checkbox in app.checkbox
            if checkbox.key == "wa_delivery_consent"
        )
        self.assertFalse(consent.value)


def _by_label(elements, label):
    return next(element for element in elements if element.label == label)


class RegistrationFlowTests(unittest.TestCase):
    def test_registration_redirects_to_login_without_creating_a_session(self):
        app_path = ROOT / "app.py"
        app = AppTest.from_file(str(app_path), default_timeout=45)
        app.session_state["auth_mode"] = "register"
        app.session_state["logged_in"] = True
        registered = {"id": "new-patient", "email": "new@example.test", "name": "Pasien Baru"}

        with patch.object(auth_manager, "init_users_db"), \
             patch.object(db_store, "init_db"), \
             patch.object(auth_manager, "register_user", return_value=(registered, None)) as register:
            app.run()
            self.assertFalse(app.exception)
            _by_label(app.text_input, "Nama Lengkap").set_value("Pasien Baru")
            _by_label(app.text_input, "Alamat Email").set_value("new@example.test")
            _by_label(app.text_input, "Kata Sandi").set_value("rahasia123")
            _by_label(app.text_input, "Ulangi Sandi").set_value("rahasia123")
            _by_label(app.form_submit_button, "Daftar Akun Baru").click().run()

        self.assertFalse(app.exception)
        register.assert_called_once_with("Pasien Baru", "new@example.test", "rahasia123")
        self.assertEqual(app.session_state["auth_mode"], "login")
        self.assertFalse(app.session_state["logged_in"])
        self.assertIsNone(app.session_state.get("user"))
        self.assertTrue(any(
            "Akun berhasil dibuat" in alert.value for alert in app.success))

class WhatsAppChatbotPageTests(unittest.TestCase):
    def test_refresh_preserves_login_sidebar_and_patient_number_filter(self):
        app_path = ROOT / "app.py"
        app = AppTest.from_file(str(app_path), default_timeout=45)
        user = {
            "id": "patient-1",
            "email": "patient@example.test",
            "name": "Pasien Aktif",
            "picture": "",
        }
        app.session_state["user"] = user
        app.session_state["active_page"] = "Chatbot WhatsApp"
        app.session_state["page"] = "input"
        app.session_state["screening_step"] = "input"
        response = SimpleNamespace(status_code=200, json=lambda: {"status": "ok"})
        logs = [
            {"id": 2, "direction": "outbound", "message": "Jawaban chatbot",
             "status": "sent", "created_at": "2026-11-27T10:00:00"},
            {"id": 1, "direction": "inbound", "message": "Pesan pasien",
             "status": "received", "created_at": "2026-11-27T09:59:00"},
        ]

        with patch.object(auth_manager, "init_users_db"), \
             patch.object(db_store, "init_db"), \
             patch.object(db_store, "load_riwayat", return_value=[{"no_wa": "+6281234567890"}]) as load_history, \
             patch.object(httpx, "get", return_value=response), \
             patch.object(db_store, "load_wa_chat_logs", return_value=logs) as load_logs:
            app.run()
            self.assertFalse(app.exception)
            load_history.assert_called_with("patient@example.test", limit=1)
            load_logs.assert_called_with(
                "patient@example.test", "6281234567890", limit=100)
            self.assertTrue(any(
                "Webhook WhatsApp: Aktif" in alert.value for alert in app.success))
            self.assertTrue(any(
                "Pesan pasien" in element.value for element in app.markdown))

            app.button(key="refresh_wa_chat").click().run()

        self.assertFalse(app.exception)
        self.assertEqual(load_logs.call_count, 2)
        load_history.assert_any_call("patient@example.test", limit=1)
        self.assertEqual(app.session_state["user"], user)
        self.assertEqual(app.session_state["active_page"], "Chatbot WhatsApp")
        self.assertEqual(app.session_state["page"], "input")
        self.assertEqual(app.button(key="side_chatbot").label, "Chatbot WhatsApp")


class HistoryDashboardTests(unittest.TestCase):
    def test_history_filter_survives_database_module_failure(self):
        app_path = ROOT / "app.py"
        app = AppTest.from_file(str(app_path), default_timeout=45)
        app.session_state["user"] = {
            "id": "patient-history", "email": "history@example.test",
            "name": "Pasien Riwayat", "picture": "",
        }
        app.session_state["active_page"] = "Riwayat Pasien"
        app.session_state["page"] = "input"
        app.session_state["screening_step"] = "input"
        app.session_state["riwayat"] = [{
            "id": "JTG-TEST", "nama": "Pasien Riwayat",
            "tanggal": "08 Des 2026, 10:00", "usia": 50,
            "risiko": 42.0, "kategori": "Skor skrining awal model: sedang",
            "status": "Terkirim", "dt": __import__("datetime").datetime.now(),
            "whatsapp_status": "pending", "no_wa": "",
        }]

        with patch.object(auth_manager, "init_users_db"), \
             patch.object(db_store, "init_db", side_effect=RuntimeError("db down")):
            app.run()
            self.assertFalse(app.exception)
            _by_label(app.selectbox, "Filter & Urutkan").set_value(
                "Notifikasi WhatsApp").run()

        self.assertFalse(app.exception)


class ScreeningStageTests(unittest.TestCase):
    def test_successful_screening_replaces_input_stage_with_ai_output(self):
        app_path = ROOT / "app.py"
        app = AppTest.from_file(str(app_path), default_timeout=45)
        app.session_state["user"] = {
            "id": "guest", "email": "tamu@klinik.id", "name": "Tamu", "picture": ""}
        app.session_state["active_page"] = "Dashboard"
        app.session_state["page"] = "input"
        app.session_state["screening_step"] = "input"
        app.session_state["pasien_kontak"] = {
            "nama": "Tamu", "no_wa": "0812-3456-7890"}

        with patch.object(auth_manager, "init_users_db"), \
             patch.object(db_store, "init_db"), \
             patch.object(ai_router, "is_configured", return_value=False), \
             patch.object(rag_engine, "is_rag_available", return_value=False), \
             patch("google.generativeai.GenerativeModel") as model_class:
            model_class.return_value.generate_content.return_value = SimpleNamespace(
                text=ai_safety.safe_static_recommendation())
            app.run()
            self.assertFalse(app.exception)
            app.checkbox(key="processing_consent").check().run()
            self.assertFalse(app.exception)
            predict = next(
                button for button in app.button
                if "Proses Analisis" in button.label)
            predict.click().run()

        self.assertFalse(app.exception)
        self.assertEqual(app.session_state["page"], "output")
        self.assertEqual(app.session_state["screening_step"], "result")
        self.assertFalse(any(
            widget.label == "Nama Pasien" for widget in app.text_input))
        self.assertFalse(any(
            widget.label == "Usia" for widget in app.number_input))
        markdown_values = [element.value for element in app.markdown]
        self.assertTrue(any(
            "Skor Skrining Awal Model" in value for value in markdown_values))
        self.assertFalse(any(
            "Your Heart Statistic" in value for value in markdown_values))
        metrics = json.loads((ROOT / "models" / "metrics.json").read_text(encoding="utf-8"))
        captions = [caption.value for caption in app.caption]
        self.assertTrue(any(
            metrics["model_version"] in caption
            and "threshold klasifikasi" in caption
            and "label skrining" in caption
            for caption in captions))
        latest = app.session_state["riwayat"][-1]
        self.assertIn(latest["label_model"], ("positif", "negatif"))
        self.assertEqual(latest["threshold_prediksi"], metrics["recommended_threshold"])
        self.assertEqual(latest["model_version"], metrics["model_version"])


if __name__ == "__main__":
    unittest.main()
