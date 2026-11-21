"""Tests for the shared clinical validation boundary."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import validators


VALID = {
    "age": 55, "sex": "Male", "cp": "asymptomatic", "trestbps": 130,
    "chol": 220, "fbs": False, "thalach": 140, "exang": False,
    "restecg": "normal", "slope": "flat", "oldpeak": 0.0, "ca": 0,
    "thal": "normal",
}


class ClinicalValidationTests(unittest.TestCase):
    def test_normal_values_are_accepted(self):
        self.assertEqual(validators.validate_patient_data(VALID), [])

    def test_physically_implausible_values_stop_inference(self):
        values = dict(VALID, age=17, trestbps=251, chol=99, thalach=221)
        errors = validators.validate_patient_data(values)
        self.assertGreaterEqual(len(errors), 4)

    def test_ocr_boolean_strings_are_normalized_without_filling_fields(self):
        normalized = validators.coerce_ocr_values({"fbs": "ya", "exang": "tidak"})
        self.assertEqual(normalized, {"fbs": True, "exang": False})
        self.assertTrue(validators.validate_extracted_data(normalized))


if __name__ == "__main__":
    unittest.main()
