
# ============================================================
# 09. Create 10-Fold Patient-Level Cross-Validation
# Purpose:
#   - Create 10-fold stratified group CV on development data
#   - Keep all encounters from one patient in one fold
#   - Preserve independent test data separately
# ============================================================

from pathlib import Path
import numpy as np
import pandas as pd

from sklearn.model_selection import StratifiedGroupKFold

PROJECT_DIR = Path("/mmfs1/scratch/geumbi.lee/diabetes_xai")

DEV_PATH = PROJECT_DIR / "results" / "development_data.csv"
OUTPUT_ASSIGNMENTS = (
    PROJECT_DIR / "results" / "09_cv_fold_assignments.csv"
)
OUTPUT_SUMMARY = (
    PROJECT_DIR / "results" / "09_cv_fold_summary.csv"
)

TARGET = "target_30d"
GROUP = "patient_nbr"
N_SPLITS = 10
SEED = 42

# ------------------------------------------------------------
# Load development data only
# ------------------------------------------------------------

df = pd.read_csv(DEV_PATH, low_memory=False)

required = [TARGET, GROUP, "encounter_id"]
missing = [col for col in required if col not in df.columns]

if missing:
    raise ValueError(f"Missing required columns: {missing}")

if df[GROUP].isna().any():
    raise ValueError("Missing patient_nbr values detected.")

if df[TARGET].isna().any():
    raise ValueError("Missing target values detected.")

y = df[TARGET].astype(int).to_numpy()
groups = df[GROUP].to_numpy()

if len(np.unique(y)) != 2:
    raise ValueError("The target must contain both classes.")

if pd.Series(groups).nunique() < N_SPLITS:
    raise ValueError("Not enough unique patients for 10-fold CV.")

# ------------------------------------------------------------
# Generate patient-level stratified 10-fold assignments
# ------------------------------------------------------------

cv = StratifiedGroupKFold(
    n_splits=N_SPLITS,
    shuffle=True,
    random_state=SEED
)

fold_assignment = np.full(len(df), -1, dtype=int)
summary = []

print("=" * 70)
print("PATIENT-LEVEL 10-FOLD CROSS-VALIDATION")
print("=" * 70)
print(f"Development records: {len(df):,}")
print(f"Unique patients: {df[GROUP].nunique():,}")
print(f"Positive records: {(y == 1).sum():,}")
print(f"Negative records: {(y == 0).sum():,}")
print(f"Number of folds: {N_SPLITS}")
print(f"Random seed: {SEED}")

for fold, (train_idx, val_idx) in enumerate(
    cv.split(df, y, groups),
    start=1
):
    fold_assignment[val_idx] = fold

    train_df = df.iloc[train_idx]
    val_df = df.iloc[val_idx]

    train_patients = set(train_df[GROUP])
    val_patients = set(val_df[GROUP])
    overlap = train_patients.intersection(val_patients)

    if overlap:
        raise ValueError(
            f"Patient overlap in fold {fold}: {len(overlap)}"
        )

    train_positive = int(train_df[TARGET].sum())
    val_positive = int(val_df[TARGET].sum())

    summary.append({
        "Fold": fold,
        "Train_Records": len(train_df),
        "Validation_Records": len(val_df),
        "Train_Patients": train_df[GROUP].nunique(),
        "Validation_Patients": val_df[GROUP].nunique(),
        "Train_Positive": train_positive,
        "Train_Negative": len(train_df) - train_positive,
        "Validation_Positive": val_positive,
        "Validation_Negative": len(val_df) - val_positive,
        "Train_Positive_Rate": train_positive / len(train_df),
        "Validation_Positive_Rate": val_positive / len(val_df),
        "Patient_Overlap": len(overlap)
    })

    print(f"\nFOLD {fold}")
    print(f"  Training records: {len(train_df):,}")
    print(f"  Validation records: {len(val_df):,}")
    print(f"  Training patients: {train_df[GROUP].nunique():,}")
    print(f"  Validation patients: {val_df[GROUP].nunique():,}")
    print(f"  Training positive rate: {train_positive / len(train_df):.4f}")
    print(f"  Validation positive rate: {val_positive / len(val_df):.4f}")
    print(f"  Patient overlap: {len(overlap)}")

# ------------------------------------------------------------
# Validate complete fold assignment
# ------------------------------------------------------------

if np.any(fold_assignment == -1):
    raise ValueError("Some records were not assigned to a fold.")

if set(np.unique(fold_assignment)) != set(range(1, N_SPLITS + 1)):
    raise ValueError("Unexpected fold numbers.")

assignment_df = pd.DataFrame({
    "encounter_id": df["encounter_id"].to_numpy(),
    "patient_nbr": df[GROUP].to_numpy(),
    "fold": fold_assignment
})

# Each patient must belong to exactly one fold
patient_fold_counts = (
    assignment_df.groupby("patient_nbr")["fold"].nunique()
)

if (patient_fold_counts != 1).any():
    raise ValueError("A patient was assigned to multiple folds.")

summary_df = pd.DataFrame(summary)

# All records must appear exactly once as validation records
if summary_df["Validation_Records"].sum() != len(df):
    raise ValueError("Validation fold sizes do not sum to development size.")

assignment_df.to_csv(OUTPUT_ASSIGNMENTS, index=False)
summary_df.to_csv(OUTPUT_SUMMARY, index=False)

print("\n" + "=" * 70)
print("10-FOLD SUMMARY")
print("=" * 70)
print(summary_df.to_string(index=False))

print(f"\nSaved assignments: {OUTPUT_ASSIGNMENTS}")
print(f"Saved summary: {OUTPUT_SUMMARY}")
print("\nAll 10-fold patient-level validation checks passed.")
