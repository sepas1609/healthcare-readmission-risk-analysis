"""Build the Jupyter notebook for healthcare readmission risk analysis."""

from __future__ import annotations

from pathlib import Path
import nbformat as nbf


def build_notebook() -> nbf.NotebookNode:
    nb = nbf.v4.new_notebook()
    nb["cells"] = [
        nbf.v4.new_markdown_cell(
            "# Real-World Healthcare Data Project — 30-Day Hospital Readmission Risk\n\n"
            "End-to-end clinical data cleaning, feature engineering, domain EDA, predictive modeling, "
            "and Confusion Matrix / ROC-AUC threshold evaluation."
        ),
        nbf.v4.new_code_cell(
            "from pathlib import Path\n"
            "import pandas as pd\n"
            "from src.clinical_pipeline import run_clinical_pipeline\n\n"
            "PROJECT_ROOT = Path.cwd().parent if Path.cwd().name == 'notebooks' else Path.cwd()\n"
            "RAW_CSV = PROJECT_ROOT / 'data' / 'raw' / 'hospital_readmissions_raw.csv'\n"
            "raw_df = pd.read_csv(RAW_CSV)\n"
            "print(f'Raw shape: {raw_df.shape}')\n"
            "raw_df.head()"
        ),
        nbf.v4.new_code_cell(
            "summary = run_clinical_pipeline(\n"
            "    raw_csv=RAW_CSV,\n"
            "    cleaned_csv=PROJECT_ROOT / 'data' / 'processed' / 'hospital_readmissions_cleaned.csv',\n"
            "    model_path=PROJECT_ROOT / 'models' / 'best_readmission_model.joblib',\n"
            "    metrics_json=PROJECT_ROOT / 'reports' / 'clinical_metrics.json',\n"
            "    threshold_csv=PROJECT_ROOT / 'data' / 'processed' / 'threshold_sensitivity.csv',\n"
            "    predictions_csv=PROJECT_ROOT / 'data' / 'processed' / 'test_predictions.csv',\n"
            ")\n"
            "print('Best model:', summary['best_model'])\n"
            "pd.DataFrame(summary['models']).T[['cv_roc_auc_mean', 'test_accuracy', 'test_recall_sensitivity', 'test_specificity', 'test_roc_auc']]"
        ),
        nbf.v4.new_code_cell(
            "pd.DataFrame(summary['threshold_analysis'])"
        ),
    ]
    nb["metadata"] = {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.14"},
    }
    return nb


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    out_path = root / "notebooks" / "01_healthcare_readmission_analysis.ipynb"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    nbf.write(build_notebook(), out_path)
    print(f"Created notebook: {out_path}")
