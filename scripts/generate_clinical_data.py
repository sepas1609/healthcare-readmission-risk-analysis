"""Generate a realistic clinical hospital readmission dataset."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd


SEED = 42


def generate_clinical_dataset(n_samples: int = 1800, seed: int = SEED) -> pd.DataFrame:
    """Generate synthetic patient encounter records with realistic 30-day readmission signals."""
    rng = np.random.default_rng(seed)

    encounter_id = [f"ENC-{30001 + i}" for i in range(n_samples)]
    start = pd.Timestamp("2024-01-01")
    day_offsets = rng.integers(0, 730, size=n_samples)
    admission_date = [(start + pd.Timedelta(days=int(d))).strftime("%Y-%m-%d") for d in day_offsets]

    patient_age = np.clip(rng.normal(61, 15, size=n_samples), 18, 92).round().astype(int)
    gender = rng.choice(["Female", "Male"], size=n_samples, p=[0.51, 0.49])
    primary_diagnosis = rng.choice(
        ["Heart Failure", "Diabetes", "COPD", "Pneumonia", "Renal Disease", "Orthopedic"],
        size=n_samples,
        p=[0.24, 0.22, 0.18, 0.15, 0.11, 0.10],
    )
    discharge_disposition = rng.choice(
        ["Home", "Home Health", "Rehab Facility"],
        size=n_samples,
        p=[0.56, 0.27, 0.17],
    )

    length_of_stay_days = np.clip(rng.poisson(lam=4.8, size=n_samples) + 1, 1, 21)
    num_prior_admissions_12m = rng.poisson(lam=0.95, size=n_samples)
    num_medications = np.clip(rng.normal(11, 4.5, size=n_samples), 1, 30).round().astype(int)
    num_lab_procedures = np.clip(rng.normal(38, 14, size=n_samples), 5, 95).round().astype(int)

    bmi = np.round(np.clip(rng.normal(28.8, 5.6, size=n_samples), 16.5, 48.0), 1)
    systolic_bp = np.clip(rng.normal(134, 18, size=n_samples), 92, 195).round().astype(int)
    hba1c_pct = np.round(
        np.clip(
            np.where(primary_diagnosis == "Diabetes", rng.normal(7.9, 1.3, n_samples), rng.normal(5.9, 0.8, n_samples)),
            4.5,
            13.0,
        ),
        1,
    )

    # Underlying clinical risk log-odds for 30-day readmission
    logit = (
        -2.55
        + 0.032 * (patient_age - 60.0)
        + 0.78 * num_prior_admissions_12m
        + 0.16 * (length_of_stay_days - 4.5)
        + 0.065 * (num_medications - 10.0)
        + 0.36 * (hba1c_pct - 6.2)
        + 0.85 * (primary_diagnosis == "Heart Failure")
        + 0.75 * (primary_diagnosis == "Renal Disease")
        + 0.45 * (primary_diagnosis == "COPD")
        - 0.65 * (primary_diagnosis == "Orthopedic")
        + 0.55 * (discharge_disposition == "Rehab Facility")
        + 0.25 * (discharge_disposition == "Home Health")
        + rng.normal(0, 0.25, size=n_samples)
    )
    prob = 1.0 / (1.0 + np.exp(-logit))
    readmitted_30d = (rng.random(n_samples) < prob).astype(int)

    df = pd.DataFrame(
        {
            "encounter_id": encounter_id,
            "admission_date": admission_date,
            "patient_age": patient_age,
            "gender": gender,
            "primary_diagnosis": primary_diagnosis,
            "discharge_disposition": discharge_disposition,
            "length_of_stay_days": length_of_stay_days,
            "num_prior_admissions_12m": num_prior_admissions_12m,
            "num_medications": num_medications,
            "num_lab_procedures": num_lab_procedures,
            "bmi": bmi,
            "systolic_bp": systolic_bp,
            "hba1c_pct": hba1c_pct,
            "readmitted_30d": readmitted_30d,
        }
    )

    # Inject realistic clinical missingness & 25 duplicate rows
    miss_bmi = rng.choice(n_samples, size=int(0.03 * n_samples), replace=False)
    miss_hba1c = rng.choice(n_samples, size=int(0.04 * n_samples), replace=False)
    df.loc[miss_bmi, "bmi"] = np.nan
    df.loc[miss_hba1c, "hba1c_pct"] = np.nan

    dup_idx = rng.choice(n_samples, size=25, replace=False)
    df = pd.concat([df, df.iloc[dup_idx]], ignore_index=True)
    return df


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    out_path = root / "data" / "raw" / "hospital_readmissions_raw.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df = generate_clinical_dataset()
    df.to_csv(out_path, index=False)
    print(f"Generated clinical dataset: {out_path} ({len(df)} rows, readmission rate: {df['readmitted_30d'].mean():.2%})")


if __name__ == "__main__":
    main()
