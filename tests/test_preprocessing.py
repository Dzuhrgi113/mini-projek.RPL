import hashlib
import json
import os
import sys
import unittest

import joblib
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))

from preprocessing import (  # noqa: E402
    ALL_FEATURES,
    build_training_frame,
    drop_clinical_duplicates,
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

    def test_lowercase_string_booleans_match_typed_booleans(self):
        raw = load_raw(os.path.join(ROOT, "data", "heart_disease.csv")).head(25).copy()
        expected = build_training_frame(raw)
        for col in ("fbs", "exang"):
            raw[col] = raw[col].map({True: "true", False: "false"})

        actual = build_training_frame(raw)

        np.testing.assert_array_equal(
            actual[["fbs", "exang"]].to_numpy(),
            expected[["fbs", "exang"]].to_numpy(),
        )

    def test_exact_clinical_duplicates_ignore_source_identifiers(self):
        raw = load_raw(os.path.join(ROOT, "data", "heart_disease.csv"))
        duplicate = raw.iloc[list(range(len(raw))) + [0]].copy()
        duplicate.iloc[-1, duplicate.columns.get_loc("id")] += 1
        duplicate.iloc[-1, duplicate.columns.get_loc("dataset")] = "Duplicate source"

        cleaned = drop_clinical_duplicates(duplicate)

        self.assertEqual(len(cleaned), len(drop_clinical_duplicates(raw)))
        self.assertEqual(int(cleaned["id"].iloc[0]), int(raw["id"].iloc[0]))

    def test_unrecognized_boolean_values_become_missing(self):
        row = self.frame.iloc[100]
        patient = {feature: row[feature] for feature in ALL_FEATURES}

        prepared = prepare_input({**patient, "fbs": "unknown"})

        self.assertTrue(np.isnan(prepared.loc[0, "fbs"]))

    def test_blank_categorical_values_are_missing_and_imputed(self):
        raw = load_raw(os.path.join(ROOT, "data", "heart_disease.csv"))
        frame = build_training_frame(raw)
        for col in ("restecg", "slope", "thal"):
            self.assertFalse((frame[col] == "").any())
            self.assertTrue(frame[col].isna().any())

        prepared = prepare_input({"slope": "   ", "thal": "", "restecg": "normal"})
        self.assertTrue(np.isnan(prepared.loc[0, "slope"]))
        self.assertTrue(np.isnan(prepared.loc[0, "thal"]))


class ModelArtifactTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model_path = os.path.join(ROOT, "models", "best_model.pkl")
        cls.metrics_path = os.path.join(ROOT, "models", "metrics.json")
        cls.dataset_path = os.path.join(ROOT, "data", "heart_disease.csv")
        cls.model = joblib.load(cls.model_path)
        with open(cls.metrics_path, encoding="utf-8") as file:
            cls.metrics = json.load(file)

    @staticmethod
    def _sha256(path):
        digest = hashlib.sha256()
        with open(path, "rb") as file:
            for chunk in iter(lambda: file.read(1024 * 1024), b""):
                digest.update(chunk)
        return digest.hexdigest()

    def test_artifact_and_dataset_hashes_match_metrics(self):
        self.assertEqual(self._sha256(self.model_path), self.metrics["artifact_sha256"])
        self.assertEqual(self._sha256(self.dataset_path), self.metrics["dataset_sha256"])

    def test_model_metadata_matches_metrics_and_feature_schema(self):
        metadata = self.model.training_metadata_
        self.assertEqual(metadata["model_version"], self.metrics["model_version"])
        self.assertEqual(metadata["input_features"], ALL_FEATURES)
        self.assertEqual(list(self.model.feature_names_in_), ALL_FEATURES)
        self.assertEqual(self.metrics["feature_schema"]["input"], ALL_FEATURES)
        self.assertAlmostEqual(
            float(metadata["recommended_threshold"]),
            float(self.metrics["recommended_threshold"]),
            places=4,
        )

    def test_sample_prediction_is_finite_and_threshold_is_valid(self):
        raw = load_raw(self.dataset_path)
        frame = build_training_frame(raw)
        patient = {feature: frame.iloc[0][feature] for feature in ALL_FEATURES}

        probability = float(self.model.predict_proba(prepare_input(patient))[0, 1])

        self.assertTrue(np.isfinite(probability))
        self.assertGreaterEqual(probability, 0.0)
        self.assertLessEqual(probability, 1.0)
        self.assertGreater(float(self.metrics["recommended_threshold"]), 0.0)
        self.assertLess(float(self.metrics["recommended_threshold"]), 1.0)


if __name__ == "__main__":
    unittest.main()
