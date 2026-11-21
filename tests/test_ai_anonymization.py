import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import ai_router


class AIAnonymizationTests(unittest.TestCase):
    def test_masks_personal_identifiers_and_known_name(self):
        text = "Budi, hubungi saya di budi@example.test atau 081234567890, NIK 1234567890123456."
        result = ai_router._anonymize_text(text, "Budi")
        self.assertNotIn("budi@example.test", result)
        self.assertNotIn("081234567890", result)
        self.assertNotIn("1234567890123456", result)
        self.assertNotIn("Budi", result)

    def test_patient_context_omits_direct_identifiers(self):
        context = ai_router._konteks_pasien({
            "id": "record-1", "nama": "Budi", "no_wa": "081234567890",
            "email": "budi@example.test", "tanggal": "today", "usia": 50,
            "nilai": {"trestbps": 120, "chol": 190},
        })
        for value in ("Budi", "081234567890", "budi@example.test", "record-1", "today"):
            self.assertNotIn(value, context)


if __name__ == "__main__":
    unittest.main()
