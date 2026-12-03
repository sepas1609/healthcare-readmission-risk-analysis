"""Clinical data cleaning, feature engineering, modeling, and ROC/AUC threshold evaluation."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


NUMERIC_FEATURES = [
    "patient_age",
    "length_of_stay_days",
    "num_prior_admissions_12m",
    "num_medications",
    "num_lab_procedures",
    "bmi",
    "systolic_bp",
    "hba1c_pct",
    "clinical_complexity_score",
]

CATEGORICAL_FEATURES = [
    "gender",
    "primary_diagnosis",
    "discharge_disposition",
    "age_group",
    "glycemic_risk",
]

TARGET_COL = "readmitted_30d"


def clean_and_engineer_clinical_data(raw_df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Deduplicate encounters, parse dates, and engineer clinical risk features."""
    raw_rows = int(len(raw_df))
    df = raw_df.drop_duplicates().drop_duplicates(subset=["encounter_id"], keep="first").copy()
    duplicates_removed = raw_rows - int(len(df))

    df["admission_date"] = pd.to_datetime(df["admission_date"], errors="coerce")
    df = df.dropna(subset=["admission_date"]).copy()

    # Clinical feature engineering
    df["clinical_complexity_score"] = (
        df["num_prior_admissions_12m"] * 2.0
        + df["length_of_stay_days"] * 0.4
        + df["num_medications"] * 0.25
    ).round(2)

    df["age_group"] = pd.cut(
        df["patient_age"],
        bins=[17, 44, 59, 74, 120],
        labels=["18-44", "45-59", "60-74", "75+"],
    ).astype(str)

    # Glycemic risk bucket (impute missing HbA1c temporarily for bucketing only after median check, or mark Unknown)
    df["glycemic_risk"] = np.where(
        df["hba1c_pct"].isna(),
        "Unknown",
        np.where(
            df["hba1c_pct"] >= 6.5,
            "Diabetic (>=6.5%)",
            np.where(df["hba1c_pct"] >= 5.7, "Prediabetic (5.7-6.4%)", "Normal (<5.7%)"),
        ),
    )

    audit = {
        "raw_rows": raw_rows,
        "duplicates_removed": duplicates_removed,
        "clean_rows": int(len(df)),
        "readmission_rate_pct": round(float(df[TARGET_COL].mean() * 100), 2),
    }
    return df, audit


def compute_threshold_metrics(y_true: np.ndarray, y_prob: np.ndarray, threshold: float) -> dict[str, Any]:
    """Compute TP, TN, FP, FN, Sensitivity (TPR), Specificity (TNR), FPR, Precision, Accuracy, F1."""
    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    tpr = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    tnr = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    fpr = 1.0 - tnr
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    acc = (tp + tn) / (tp + tn + fp + fn)
    f1 = (2 * prec * tpr / (prec + tpr)) if (prec + tpr) > 0 else 0.0

    return {
        "threshold": round(float(threshold), 2),
        "tp": int(tp),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "sensitivity_tpr": round(float(tpr), 4),
        "specificity_tnr": round(float(tnr), 4),
        "fpr_1_minus_specificity": round(float(fpr), 4),
        "precision": round(float(prec), 4),
        "accuracy": round(float(acc), 4),
        "f1_score": round(float(f1), 4),
    }


def build_preprocessor() -> ColumnTransformer:
    """Build leak-free ColumnTransformer for clinical numeric and categorical features."""
    num_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    cat_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", num_pipe, NUMERIC_FEATURES),
            ("cat", cat_pipe, CATEGORICAL_FEATURES),
        ]
    )


def run_clinical_pipeline(
    raw_csv: str | Path,
    cleaned_csv: str | Path,
    model_path: str | Path,
    metrics_json: str | Path,
    threshold_csv: str | Path,
    predictions_csv: str | Path,
) -> dict[str, Any]:
    """Run end-to-end clinical cleaning, modeling, and evaluation."""
    raw_df = pd.read_csv(raw_csv)
    df, audit = clean_and_engineer_clinical_data(raw_df)

    cleaned_out = Path(cleaned_csv)
    cleaned_out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(cleaned_out, index=False)

    X = df[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
    y = df[TARGET_COL].astype(int)

    X_train, X_test, y_train, y_test, id_train, id_test = train_test_split(
        X, y, df["encounter_id"], test_size=0.2, stratify=y, random_state=42
    )

    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
        "Random Forest": RandomForestClassifier(
            n_estimators=250, max_depth=10, min_samples_leaf=4, random_state=42, n_jobs=-1
        ),
        "Gradient Boosting": GradientBoostingClassifier(
            n_estimators=180, learning_rate=0.05, max_depth=3, random_state=42
        ),
    }

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    results: dict[str, Any] = {}
    fitted: dict[str, Pipeline] = {}
    probs_map: dict[str, np.ndarray] = {}

    for name, est in models.items():
        pipe = Pipeline(steps=[("preprocessor", build_preprocessor()), ("model", est)])
        cv_auc = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="roc_auc", n_jobs=-1)
        pipe.fit(X_train, y_train)
        y_pred = pipe.predict(X_test)
        y_prob = pipe.predict_proba(X_test)[:, 1]

        tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()
        spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0

        results[name] = {
            "cv_roc_auc_mean": round(float(cv_auc.mean()), 4),
            "cv_roc_auc_std": round(float(cv_auc.std()), 4),
            "test_accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
            "test_precision": round(float(precision_score(y_test, y_pred)), 4),
            "test_recall_sensitivity": round(float(recall_score(y_test, y_pred)), 4),
            "test_specificity": round(float(spec), 4),
            "test_f1": round(float(f1_score(y_test, y_pred)), 4),
            "test_roc_auc": round(float(roc_auc_score(y_test, y_prob)), 4),
            "test_pr_auc": round(float(average_precision_score(y_test, y_prob)), 4),
            "confusion_matrix": [[int(tn), int(fp)], [int(fn), int(tp)]],
        }
        fitted[name] = pipe
        probs_map[name] = y_prob

    best_name = max(results, key=lambda m: results[m]["cv_roc_auc_mean"])
    best_pipe = fitted[best_name]

    model_out = Path(model_path)
    model_out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_pipe, model_out)

    # Threshold sweep on best model
    thresholds = [0.20, 0.30, 0.40, 0.50, 0.60, 0.70]
    threshold_rows = [compute_threshold_metrics(y_test.values, probs_map[best_name], t) for t in thresholds]
    thresh_out = Path(threshold_csv)
    thresh_out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(threshold_rows).to_csv(thresh_out, index=False)

    # Save test predictions
    pred_df = pd.DataFrame(
        {
            "encounter_id": id_test.values,
            "actual_readmitted": y_test.values,
            "predicted_readmitted": best_pipe.predict(X_test),
            "readmission_probability": np.round(probs_map[best_name], 4),
        }
    )
    for name, p in probs_map.items():
        pred_df[f"prob_{name.lower().replace(' ', '_')}"] = np.round(p, 4)

    pred_out = Path(predictions_csv)
    pred_out.parent.mkdir(parents=True, exist_ok=True)
    pred_df.to_csv(pred_out, index=False)

    summary = {
        "audit": audit,
        "split": {"train_rows": int(len(X_train)), "test_rows": int(len(X_test))},
        "best_model": best_name,
        "models": results,
        "threshold_analysis": threshold_rows,
    }
    metrics_out = Path(metrics_json)
    metrics_out.parent.mkdir(parents=True, exist_ok=True)
    metrics_out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    report = run_clinical_pipeline(
        raw_csv=root / "data" / "raw" / "hospital_readmissions_raw.csv",
        cleaned_csv=root / "data" / "processed" / "hospital_readmissions_cleaned.csv",
        model_path=root / "models" / "best_readmission_model.joblib",
        metrics_json=root / "reports" / "clinical_metrics.json",
        threshold_csv=root / "data" / "processed" / "threshold_sensitivity.csv",
        predictions_csv=root / "data" / "processed" / "test_predictions.csv",
    )
    print("Audit:", report["audit"])
    print("Best model:", report["best_model"])
    print("Metrics:", json.dumps(report["models"], indent=2))
