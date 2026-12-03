"""Unit tests for the healthcare readmission risk pipeline."""

from __future__ import annotations

from pathlib import Path
import unittest

import joblib
import pandas as pd

from src.clinical_pipeline import run_clinical_pipeline


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_CSV = PROJECT_ROOT / "data" / "raw" / "hospital_readmissions_raw.csv"
CLEANED_CSV = PROJECT_ROOT / "data" / "processed" / "hospital_readmissions_cleaned.csv"
MODEL_PATH = PROJECT_ROOT / "models" / "best_readmission_model.joblib"
METRICS_JSON = PROJECT_ROOT / "reports" / "clinical_metrics.json"
THRESHOLD_CSV = PROJECT_ROOT / "data" / "processed" / "threshold_sensitivity.csv"
PREDS_CSV = PROJECT_ROOT / "data" / "processed" / "test_predictions.csv"


class TestClinicalPipeline(unittest.TestCase):
    """Verify deduplication, clinical model performance, and inference."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.summary = run_clinical_pipeline(
            raw_csv=RAW_CSV,
            cleaned_csv=CLEANED_CSV,
            model_path=MODEL_PATH,
            metrics_json=METRICS_JSON,
            threshold_csv=THRESHOLD_CSV,
            predictions_csv=PREDS_CSV,
        )

    def test_duplicates_removed(self) -> None:
        cleaned = pd.read_csv(CLEANED_CSV)
        self.assertEqual(cleaned["encounter_id"].duplicated().sum(), 0)

    def test_roc_auc_threshold(self) -> None:
        best = self.summary["best_model"]
        self.assertGreaterEqual(self.summary["models"][best]["test_roc_auc"], 0.72)

    def test_saved_model_inference(self) -> None:
        model = joblib.load(MODEL_PATH)
        cleaned = pd.read_csv(CLEANED_CSV).head(10)
        probs = model.predict_proba(cleaned)[:, 1]
        self.assertEqual(len(probs), 10)
        self.assertTrue(((probs >= 0.0) & (probs <= 1.0)).all())


if __name__ == "__main__":
    unittest.main()
