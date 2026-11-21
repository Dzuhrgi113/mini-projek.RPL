import os
import sys
import unittest

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))

from preprocessing import (  # noqa: E402
    ALL_FEATURES,
    build_training_frame,
    load_raw,
    make_preprocessor,
    prepare_input,
)


class PrepareInputTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        raw = load_raw(os.path.join(ROOT, "data", "heart_disease.csv"))
        cls.frame = build_training_frame(raw)
        cls.preprocessor = make_preprocessor().fit(cls.frame[ALL_FEATURES])

    def test_inference_preserves_training_category_labels(self):
        row = self.frame.iloc[100]
        patient = {feature: row[feature] for feature in ALL_FEATURES}

        prepared = prepare_input(patient)

        np.testing.assert_array_equal(
            self.preprocessor.transform(prepared),
            self.preprocessor.transform(self.frame[ALL_FEATURES].iloc[[100]]),
        )

    def test_boolean_fields_parse_string_values_explicitly(self):
        row = self.frame.iloc[100]
        patient = {feature: row[feature] for feature in ALL_FEATURES}
        cases = (("false", 0), ("true", 1), ("0", 0), ("1", 1))

        for value, expected in cases:
            with self.subTest(value=value):
                prepared = prepare_input({**patient, "fbs": value, "exang": value})
                self.assertEqual(prepared.loc[0, "fbs"], expected)
                self.assertEqual(prepared.loc[0, "exang"], expected)

    def test_unrecognized_boolean_values_become_missing(self):
        row = self.frame.iloc[100]
        patient = {feature: row[feature] for feature in ALL_FEATURES}

        prepared = prepare_input({**patient, "fbs": "unknown"})

        self.assertTrue(np.isnan(prepared.loc[0, "fbs"]))


if __name__ == "__main__":
    unittest.main()
