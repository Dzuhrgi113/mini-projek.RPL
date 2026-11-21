import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from ai_safety import is_safe_patient_text, safe_static_recommendation
import ai_router


class PatientTextGuardrailTests(unittest.TestCase):
    def test_rejects_named_medication_and_prescription(self):
        self.assertFalse(is_safe_patient_text("Minum aspirin setiap hari."))

    def test_rejects_certain_diagnosis(self):
        self.assertFalse(is_safe_patient_text("Anda pasti menderita penyakit ini."))

    def test_accepts_general_lifestyle_education(self):
        self.assertTrue(is_safe_patient_text("Diskusikan hasil ini dengan dokter."))

    def test_static_fallback_is_nonempty_and_safe(self):
        fallback = safe_static_recommendation()
        self.assertTrue(fallback)
        self.assertTrue(is_safe_patient_text(fallback))

    def test_router_failure_uses_deterministic_safe_fallback(self):
        with patch.object(ai_router, "chat", return_value=None):
            result = ai_router.safe_lifestyle_recommendation(
                {"age": 55, "chol": 230, "trestbps": 140}, 42.0
            )
        self.assertEqual(result, safe_static_recommendation())


if __name__ == "__main__":
    unittest.main()
