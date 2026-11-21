import unittest
from pathlib import Path

from streamlit.testing.v1 import AppTest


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


if __name__ == "__main__":
    unittest.main()
