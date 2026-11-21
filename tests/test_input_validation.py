import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from input_validation import validate_extracted_data, validate_patient_data


VALID = {
    "age": 55, "sex": "Female", "cp": "non-anginal", "trestbps": 120,
    "chol": 190, "fbs": False, "thalach": 150, "exang": False,
    "oldpeak": 0.5, "ca": 0, "restecg": "normal", "slope": "flat",
    "thal": "normal",
}


class PatientInputValidationTests(unittest.TestCase):
    def test_valid_complete_record_is_accepted(self):
        self.assertEqual(validate_patient_data(VALID), [])

    def test_out_of_range_value_is_rejected(self):
        data = {**VALID, "trestbps": 900}
        self.assertTrue(any("trestbps" in error for error in validate_patient_data(data)))

    def test_missing_ocr_value_is_not_silently_filled(self):
        data = {**VALID, "chol": None}
        self.assertTrue(any("chol" in error for error in validate_extracted_data(data)))

    def test_invalid_category_and_boolean_are_rejected(self):
        data = {**VALID, "cp": "unknown", "fbs": "false"}
        errors = validate_patient_data(data)
        self.assertTrue(any("cp" in error for error in errors))
        self.assertTrue(any("fbs" in error for error in errors))


if __name__ == "__main__":
    unittest.main()
