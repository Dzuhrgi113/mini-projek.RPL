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

    def test_patient_safe_lifestyle_text_requires_educational_disclaimer(self):
        self.assertIsNone(
            ai_router.patient_safe_lifestyle_text(
                "Diskusikan hasil ini dengan dokter dan jaga pola makan."
            )
        )
        self.assertIsNotNone(
            ai_router.patient_safe_lifestyle_text(
                "Jaga pola makan dan lakukan aktivitas ringan secara bertahap. "
                "Diskusikan hasil skrining dengan dokter. Ini edukasi, bukan diagnosis medis."
            )
        )

    def test_static_fallback_is_nonempty_and_safe(self):
        fallback = safe_static_recommendation()
        self.assertTrue(fallback)
        self.assertTrue(is_safe_patient_text(fallback))

    def test_router_failure_uses_deterministic_safe_fallback(self):
        with patch.object(ai_router, "chat", return_value=None), \
             patch.object(ai_router, "_gemini_generate", return_value=None):
            result = ai_router.safe_lifestyle_recommendation(
                {"age": 55, "chol": 230, "trestbps": 140}, 42.0
            )
        self.assertEqual(result, safe_static_recommendation())

    def test_gemini_fallback_is_used_when_router_is_unavailable(self):
        expected = (
            "Jalan ringan secara bertahap, pilih makanan rendah garam, dan konsultasikan "
            "hasil ini dengan dokter. Ini edukasi, bukan diagnosis medis."
        )
        with patch.object(ai_router, "chat", return_value=None), \
             patch.object(ai_router, "_gemini_generate", return_value=expected):
            result = ai_router.safe_lifestyle_recommendation(
                {"age": 55, "chol": 230, "trestbps": 140}, 42.0
            )
        self.assertEqual(result, expected)

    def test_unsafe_router_output_falls_back_to_safe_gemini_output(self):
        expected = (
            "Pilih makanan rendah garam, mulai aktivitas ringan secara bertahap, dan "
            "konsultasikan hasil skrining dengan dokter. Ini edukasi, bukan diagnosis medis."
        )
        with patch.object(ai_router, "chat", return_value="Minum aspirin setiap hari."), \
             patch.object(ai_router, "_gemini_generate", return_value=expected) as gemini:
            result = ai_router.safe_lifestyle_recommendation(
                {"age": 55, "chol": 230}, 42.0
            )
        self.assertEqual(result, expected)
        gemini.assert_called_once()

    def test_safe_router_output_does_not_call_gemini(self):
        expected = (
            "Jalan ringan secara bertahap, jaga pola makan, dan konsultasikan hasil ini "
            "dengan dokter. Ini edukasi, bukan diagnosis medis."
        )
        with patch.object(ai_router, "chat", return_value=expected), \
             patch.object(ai_router, "_gemini_generate") as gemini:
            result = ai_router.safe_lifestyle_recommendation(
                {"age": 55, "chol": 230}, 42.0
            )
        self.assertEqual(result, expected)
        gemini.assert_not_called()

    def test_incomplete_lifestyle_response_uses_static_fallback(self):
        with patch.object(ai_router, "chat", return_value="Berikut adalah panduan kesehatan jantung."), \
             patch.object(ai_router, "_gemini_generate", return_value=None):
            result = ai_router.safe_lifestyle_recommendation(
                {"age": 55, "chol": 230}, 42.0
            )
        self.assertEqual(result, safe_static_recommendation())

    def test_patient_safe_text_masks_direct_output_identifiers(self):
        result = ai_router.patient_safe_text(
            "Hubungi budi@example.test atau 081234567890 untuk konsultasi."
        )
        self.assertNotIn("budi@example.test", result)
        self.assertNotIn("081234567890", result)

    def test_clinical_payload_preserves_validator_approved_labels(self):
        payload = ai_router._clinical_payload({
            "cp": "non-anginal", "restecg": "st-t abnormality",
            "thal": "reversable defect",
        })
        self.assertEqual(payload, {
            "cp": "non-anginal", "restecg": "st-t abnormality",
            "thal": "reversable defect",
        })

    def test_analyze_lab_prompt_omits_nonclinical_fields(self):
        with patch.object(ai_router, "chat", return_value=None) as chat:
            ai_router.analyze_lab({
                "age": 55, "chol": 230, "nama": "Budi",
                "email": "budi@example.test", "record_id": "record-1",
            }, 42.0)
        prompt = chat.call_args.args[0]
        for value in ("Budi", "budi@example.test", "record-1"):
            self.assertNotIn(value, prompt)
        self.assertIn("SKOR SKRINING AWAL MODEL", prompt)
        self.assertNotIn("PROBABILITAS RISIKO ML", prompt)

    def test_whatsapp_response_rejects_unsafe_model_output(self):
        with patch.object(ai_router, "chat", return_value="Minum aspirin setiap hari."):
            result = ai_router.jawab_konsultasi_wa("Apa yang harus saya lakukan?")
        self.assertIsNone(result)


if __name__ == "__main__":
    unittest.main()
