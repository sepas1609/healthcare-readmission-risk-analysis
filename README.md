# Real-World Healthcare Data Project — 30-Day Hospital Readmission Risk

An end-to-end **Healthcare Domain** data science project analyzing **1,825** raw hospital encounter records to clean clinical data, engineer domain-specific risk features, uncover readmission drivers, train predictive models, and evaluate **Confusion Matrix, Sensitivity (TPR), Specificity (TNR), and ROC-AUC** tradeoffs across clinical decision thresholds.

---

## Domain Problem & Objectives

Hospital 30-day readmissions are a critical healthcare quality and cost metric. This project builds a reproducible clinical analytics pipeline to:
1. **Clean Clinical Encounter Data**: Remove duplicate encounters, parse admission dates, handle missing lab/vital values (`bmi`, `hba1c_pct`), and engineer clinical features (`clinical_complexity_score`, `age_group`, `glycemic_risk`).
2. **Explore Clinical Risk Drivers**: Analyze readmission patterns across primary diagnoses (`Heart Failure`, `Renal Disease`, `COPD`, `Diabetes`, `Pneumonia`, `Orthopedic`), patient age groups, and prior 12-month admissions.
3. **Predict Readmission Risk**: Compare **Logistic Regression**, **Random Forest**, and **Gradient Boosting** using 5-fold Stratified Cross-Validation and a held-out 20% test split (`n = 360`).
4. **Calibrate Clinical Decision Thresholds**: Evaluate Sensitivity (catching true high-risk patients) vs. Specificity (avoiding false alarms) from threshold `0.20` to `0.70`.

---

## Repository Structure

```text
healthcare-readmission-risk-analysis/
├── data/
│   ├── raw/
│   │   └── hospital_readmissions_raw.csv         # Raw clinical encounters (1,825 rows)
│   └── processed/
│       ├── hospital_readmissions_cleaned.csv     # Deduplicated & enriched encounters (1,800 rows)
│       ├── threshold_sensitivity.csv             # TP/TN/FP/FN, TPR, TNR, FPR across thresholds
│       └── test_predictions.csv                  # Held-out test probabilities (360 rows)
├── models/
│   └── best_readmission_model.joblib             # Serialized best scikit-learn Pipeline
├── notebooks/
│   └── 01_healthcare_readmission_analysis.ipynb  # Interactive clinical analysis walkthrough
├── reports/
│   ├── clinical_metrics.json                     # Audit, CV, test & threshold metrics
│   └── figures/                                  # Generated charts (PNG)
│       ├── 01_clinical_risk_drivers.png
│       ├── 02_clinical_correlations.png
│       ├── 03_model_comparison_and_roc.png
│       └── 04_confusion_and_thresholds.png
├── scripts/
│   ├── generate_clinical_data.py                 # Reproducible clinical dataset generator
│   └── build_notebook.py                         # Programmatic notebook generator
├── src/
│   ├── __init__.py
│   ├── clinical_pipeline.py                      # Cleaning, feature engineering, modeling & ROC
│   └── visualize.py                              # Clinical EDA & ROC/threshold charts
├── tests/
│   └── test_clinical_pipeline.py                 # Unit tests for pipeline & model inference
├── .gitignore
├── requirements.txt
└── README.md
```

---

## Model Performance Summary

Clean dataset: **1,800** unique encounters (**1,440** train / **360** test, **31.72%** 30-day readmission rate).

| Model | 5-Fold CV ROC-AUC | Test Accuracy | Test Precision | Sensitivity (TPR) | Specificity (TNR) | Test F1 | Test ROC-AUC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Logistic Regression** *(Selected)* | **0.7579 ± 0.0309** | **0.7361** | **0.6418** | **0.3772** | **0.9024** | **0.4751** | **0.7547** |
| **Random Forest** | 0.7384 ± 0.0434 | 0.7222 | 0.6400 | 0.2807 | 0.9268 | 0.3902 | 0.7417 |
| **Gradient Boosting** | 0.7344 ± 0.0425 | 0.7056 | 0.5690 | 0.2895 | 0.8984 | 0.3837 | 0.7239 |

### Clinical Threshold Sensitivity (`Logistic Regression`, Test Set n = 360)

| Threshold | TP | TN | FP | FN | Sensitivity (TPR) | Specificity (TNR) | FPR (`1 - TNR`) | Precision | F1 Score |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **0.20** | 95 | 123 | 123 | 19 | 0.8333 | 0.5000 | 0.5000 | 0.4358 | 0.5723 |
| **0.30** | 79 | 170 | 76 | 35 | 0.6930 | 0.6911 | 0.3089 | 0.5097 | 0.5874 |
| **0.40** | 59 | 199 | 47 | 55 | 0.5175 | 0.8089 | 0.1911 | 0.5566 | 0.5364 |
| **0.50** | 43 | 222 | 24 | 71 | 0.3772 | 0.9024 | 0.0976 | 0.6418 | 0.4751 |
| **0.60** | 26 | 233 | 13 | 88 | 0.2281 | 0.9472 | 0.0528 | 0.6667 | 0.3399 |
| **0.70** | 17 | 241 | 5 | 97 | 0.1491 | 0.9797 | 0.0203 | 0.7727 | 0.2500 |

> **Clinical Takeaway**: In hospital readmission screening, lowering the threshold from `0.50` to `0.30` improves **Sensitivity** from `37.7%` to `69.3%` (catching 36 additional at-risk patients) while maintaining `69.1%` **Specificity**.

---

## Visualizations

| Clinical Risk Drivers | Clinical Feature Correlations |
| :---: | :---: |
| ![Clinical Risk Drivers](reports/figures/01_clinical_risk_drivers.png) | ![Clinical Correlations](reports/figures/02_clinical_correlations.png) |

| Model Comparison & ROC Curves | Confusion Matrix & Threshold Tradeoff |
| :---: | :---: |
| ![Model Comparison and ROC](reports/figures/03_model_comparison_and_roc.png) | ![Confusion and Thresholds](reports/figures/04_confusion_and_thresholds.png) |

---

## Quickstart

```bash
# 1. Create and activate a virtual environment
python3 -m venv .venv
source .venv/bin/activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run clinical cleaning, modeling, and ROC evaluation
python src/clinical_pipeline.py

# 4. Generate visualizations
python src/visualize.py

# 5. Run unit tests
python -m unittest discover -s tests -v
```
