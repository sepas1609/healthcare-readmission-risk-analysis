"""Generate clinical EDA and model evaluation visualizations."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import roc_curve


sns.set_theme(style="whitegrid", context="notebook", palette="muted")
plt.rcParams.update(
    {
        "figure.dpi": 150,
        "savefig.dpi": 200,
        "savefig.bbox": "tight",
        "axes.titlesize": 13,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
    }
)


def plot_clinical_risk_drivers(df: pd.DataFrame, out_dir: Path) -> Path:
    """Plot 30-day readmission rate by primary diagnosis, age group, and prior admissions."""
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))

    diag_df = (
        df.groupby("primary_diagnosis", as_index=False)["readmitted_30d"]
        .mean()
        .sort_values("readmitted_30d", ascending=True)
    )
    diag_df["rate_pct"] = diag_df["readmitted_30d"] * 100
    bars = axes[0].barh(diag_df["primary_diagnosis"], diag_df["rate_pct"], color="#457B9D")
    axes[0].set_title("Readmission Rate by Diagnosis")
    axes[0].set_xlabel("30-Day Readmission Rate (%)")
    for bar, val in zip(bars, diag_df["rate_pct"]):
        axes[0].text(val + 0.6, bar.get_y() + bar.get_height() / 2, f"{val:.1f}%", va="center", fontsize=9)
    axes[0].set_xlim(0, diag_df["rate_pct"].max() * 1.18)

    age_order = ["18-44", "45-59", "60-74", "75+"]
    age_df = (
        df.groupby("age_group", as_index=False)["readmitted_30d"]
        .mean()
        .set_index("age_group")
        .reindex(age_order)
        .reset_index()
    )
    age_df["rate_pct"] = age_df["readmitted_30d"] * 100
    sns.barplot(data=age_df, x="age_group", y="rate_pct", hue="age_group", palette="crest", legend=False, ax=axes[1])
    axes[1].set_title("Readmission Rate by Age Group")
    axes[1].set_xlabel("Patient Age Group")
    axes[1].set_ylabel("30-Day Readmission Rate (%)")
    for idx, row in age_df.reset_index(drop=True).iterrows():
        axes[1].text(idx, row["rate_pct"] + 0.8, f"{row['rate_pct']:.1f}%", ha="center", fontsize=9)
    axes[1].set_ylim(0, age_df["rate_pct"].max() * 1.18)

    prior_df = df.copy()
    prior_df["prior_bucket"] = np.where(prior_df["num_prior_admissions_12m"] >= 3, "3+", prior_df["num_prior_admissions_12m"].astype(str))
    p_order = ["0", "1", "2", "3+"]
    p_summary = (
        prior_df.groupby("prior_bucket", as_index=False)["readmitted_30d"]
        .mean()
        .set_index("prior_bucket")
        .reindex(p_order)
        .reset_index()
    )
    p_summary["rate_pct"] = p_summary["readmitted_30d"] * 100
    sns.barplot(data=p_summary, x="prior_bucket", y="rate_pct", hue="prior_bucket", palette="flare", legend=False, ax=axes[2])
    axes[2].set_title("Readmission Rate by Prior Admissions (12m)")
    axes[2].set_xlabel("Prior Admissions in Last 12 Months")
    axes[2].set_ylabel("30-Day Readmission Rate (%)")
    for idx, row in p_summary.reset_index(drop=True).iterrows():
        axes[2].text(idx, row["rate_pct"] + 1.0, f"{row['rate_pct']:.1f}%", ha="center", fontsize=9)
    axes[2].set_ylim(0, p_summary["rate_pct"].max() * 1.18)

    fig.suptitle("Clinical Risk Drivers of 30-Day Hospital Readmission", fontsize=15, fontweight="bold", y=1.03)
    out_path = out_dir / "01_clinical_risk_drivers.png"
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def plot_clinical_correlations(df: pd.DataFrame, out_dir: Path) -> Path:
    """Plot correlation heatmap of clinical numeric measurements."""
    cols = [
        "patient_age",
        "length_of_stay_days",
        "num_prior_admissions_12m",
        "num_medications",
        "num_lab_procedures",
        "bmi",
        "systolic_bp",
        "hba1c_pct",
        "clinical_complexity_score",
        "readmitted_30d",
    ]
    corr = df[cols].corr()
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0, square=True, linewidths=0.5, ax=ax)
    ax.set_title("Clinical Feature Correlation Matrix")

    out_path = out_dir / "02_clinical_correlations.png"
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def plot_model_comparison_and_roc(pred_df: pd.DataFrame, metrics: dict, out_dir: Path) -> Path:
    """Plot model metric comparison and overlaid ROC curves."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2))

    rows = []
    for name, vals in metrics["models"].items():
        rows.append({"Model": name, "Metric": "Accuracy", "Score": vals["test_accuracy"]})
        rows.append({"Model": name, "Metric": "Sensitivity", "Score": vals["test_recall_sensitivity"]})
        rows.append({"Model": name, "Metric": "Specificity", "Score": vals["test_specificity"]})
        rows.append({"Model": name, "Metric": "ROC-AUC", "Score": vals["test_roc_auc"]})
    comp_df = pd.DataFrame(rows)

    sns.barplot(data=comp_df, x="Model", y="Score", hue="Metric", palette="Set2", ax=axes[0])
    axes[0].set_ylim(0.3, 1.05)
    axes[0].set_title("Test Set Performance Comparison")
    axes[0].set_xlabel("")
    axes[0].legend(loc="lower right")

    y_true = pred_df["actual_readmitted"].values
    for name, vals in metrics["models"].items():
        col = f"prob_{name.lower().replace(' ', '_')}"
        fpr, tpr, _ = roc_curve(y_true, pred_df[col].values)
        axes[1].plot(fpr, tpr, linewidth=2.1, label=f"{name} (AUC = {vals['test_roc_auc']:.3f})")
    axes[1].plot([0, 1], [0, 1], linestyle="--", color="gray", linewidth=1.2, label="Random (AUC = 0.50)")
    axes[1].set_title("ROC Curves: Sensitivity vs. 1 - Specificity")
    axes[1].set_xlabel("False Positive Rate (1 - Specificity)")
    axes[1].set_ylabel("True Positive Rate (Sensitivity)")
    axes[1].legend(loc="lower right")

    fig.suptitle("Readmission Risk Model Evaluation", fontsize=15, fontweight="bold", y=1.02)
    out_path = out_dir / "03_model_comparison_and_roc.png"
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def plot_confusion_and_thresholds(metrics: dict, threshold_df: pd.DataFrame, out_dir: Path) -> Path:
    """Plot best model confusion matrix and Sensitivity/Specificity threshold tradeoff."""
    best_name = metrics["best_model"]
    cm = np.array(metrics["models"][best_name]["confusion_matrix"])

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        cbar=False,
        xticklabels=["Not Readmitted (0)", "Readmitted (1)"],
        yticklabels=["Not Readmitted (0)", "Readmitted (1)"],
        annot_kws={"size": 12, "weight": "bold"},
        ax=axes[0],
    )
    axes[0].set_title(f"Confusion Matrix — {best_name} (t=0.50)")
    axes[0].set_xlabel("Predicted")
    axes[0].set_ylabel("Actual")

    axes[1].plot(threshold_df["threshold"], threshold_df["sensitivity_tpr"], marker="o", linewidth=2.2, label="Sensitivity (TPR)", color="#E76F51")
    axes[1].plot(threshold_df["threshold"], threshold_df["specificity_tnr"], marker="s", linewidth=2.2, label="Specificity (TNR)", color="#2A9D8F")
    axes[1].plot(threshold_df["threshold"], threshold_df["f1_score"], marker="^", linestyle="--", linewidth=2.0, label="F1 Score", color="#1D3557")
    axes[1].set_title("Clinical Threshold Tradeoff (Sensitivity vs. Specificity)")
    axes[1].set_xlabel("Decision Threshold")
    axes[1].set_ylabel("Score")
    axes[1].set_ylim(0, 1.05)
    axes[1].legend()

    fig.suptitle("Confusion Matrix & Decision Threshold Analysis", fontsize=15, fontweight="bold", y=1.02)
    out_path = out_dir / "04_confusion_and_thresholds.png"
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def generate_all_visualizations(
    cleaned_csv: str | Path,
    predictions_csv: str | Path,
    metrics_json: str | Path,
    threshold_csv: str | Path,
    figures_dir: str | Path,
) -> list[Path]:
    """Generate and save all clinical EDA and model evaluation figures."""
    df = pd.read_csv(cleaned_csv)
    pred_df = pd.read_csv(predictions_csv)
    metrics = json.loads(Path(metrics_json).read_text(encoding="utf-8"))
    threshold_df = pd.read_csv(threshold_csv)

    out_dir = Path(figures_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    return [
        plot_clinical_risk_drivers(df, out_dir),
        plot_clinical_correlations(df, out_dir),
        plot_model_comparison_and_roc(pred_df, metrics, out_dir),
        plot_confusion_and_thresholds(metrics, threshold_df, out_dir),
    ]


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    paths = generate_all_visualizations(
        cleaned_csv=root / "data" / "processed" / "hospital_readmissions_cleaned.csv",
        predictions_csv=root / "data" / "processed" / "test_predictions.csv",
        metrics_json=root / "reports" / "clinical_metrics.json",
        threshold_csv=root / "data" / "processed" / "threshold_sensitivity.csv",
        figures_dir=root / "reports" / "figures",
    )
    for p in paths:
        print(f"Saved: {p}")
