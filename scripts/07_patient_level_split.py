
# ============================================================
# 07. Patient-Level Train/Test Split
# Purpose:
#   - Split encounters by patient, not by individual row
#   - Preserve approximate class stratification
#   - Prevent patient-level data leakage
#   - Save development and independent test datasets
# ============================================================

from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.model_selection import StratifiedGroupKFold

# ------------------------------------------------------------
# 1. Configuration
# ------------------------------------------------------------

PROJECT_DIR = Path("/mmfs1/scratch/geumbi.lee/diabetes_xai")

INPUT_PATH = PROJECT_DIR / "results" / "cohort_99340.csv"

DEV_PATH = PROJECT_DIR / "results" / "development_data.csv"
TEST_PATH = PROJECT_DIR / "results" / "independent_test_data.csv"

TARGET_COLUMN = "target_30d"
GROUP_COLUMN = "patient_nbr"

RANDOM_STATE = 42
N_SPLITS = 5

# ------------------------------------------------------------
# 2. Load finalized cohort
# ------------------------------------------------------------

if not INPUT_PATH.exists():
    raise FileNotFoundError(f"Input file not found: {INPUT_PATH}")

df = pd.read_csv(INPUT_PATH, low_memory=False)

print("=" * 65)
print("PATIENT-LEVEL TRAIN/TEST SPLIT")
print("=" * 65)

print(f"Total encounters: {len(df):,}")
print(f"Unique patients: {df[GROUP_COLUMN].nunique():,}")

# ------------------------------------------------------------
# 3. Prepare grouping and stratification variables
# ------------------------------------------------------------

X = df.drop(columns=[TARGET_COLUMN])
y = df[TARGET_COLUMN].astype(int)
groups = df[GROUP_COLUMN]

# ------------------------------------------------------------
# 4. Create patient-level split
# ------------------------------------------------------------

splitter = StratifiedGroupKFold(
    n_splits=N_SPLITS,
    shuffle=True,
    random_state=RANDOM_STATE
)

# Use the first fold as the independent test set.
dev_idx, test_idx = next(
    splitter.split(X, y, groups=groups)
)

development_df = df.iloc[dev_idx].copy().reset_index(drop=True)
test_df = df.iloc[test_idx].copy().reset_index(drop=True)

# ------------------------------------------------------------
# 5. Validate patient-level separation
# ------------------------------------------------------------

dev_patients = set(development_df[GROUP_COLUMN])
test_patients = set(test_df[GROUP_COLUMN])

overlap = dev_patients.intersection(test_patients)

assert len(overlap) == 0, (
    "Patient leakage detected between development and test sets."
)

assert len(development_df) + len(test_df) == len(df)

assert development_df[TARGET_COLUMN].nunique() == 2
assert test_df[TARGET_COLUMN].nunique() == 2

# ------------------------------------------------------------
# 6. Summarize split
# ------------------------------------------------------------

summary = pd.DataFrame([
    {
        "Dataset": "Development",
        "Encounters": len(development_df),
        "Unique Patients": development_df[GROUP_COLUMN].nunique(),
        "Positive Cases": int(development_df[TARGET_COLUMN].sum()),
        "Positive Rate (%)": development_df[TARGET_COLUMN].mean() * 100
    },
    {
        "Dataset": "Independent Test",
        "Encounters": len(test_df),
        "Unique Patients": test_df[GROUP_COLUMN].nunique(),
        "Positive Cases": int(test_df[TARGET_COLUMN].sum()),
        "Positive Rate (%)": test_df[TARGET_COLUMN].mean() * 100
    }
])

summary["Positive Rate (%)"] = summary["Positive Rate (%)"].round(2)

print("\nDataset split summary")
print(summary.to_string(index=False))

print("\nSplit proportions")
print(f"Development: {len(development_df) / len(df):.4f}")
print(f"Test: {len(test_df) / len(df):.4f}")

print("\nPatient leakage check")
print(f"Overlapping patients: {len(overlap)}")

# ------------------------------------------------------------
# 7. Save datasets
# ------------------------------------------------------------

development_df.to_csv(DEV_PATH, index=False)
test_df.to_csv(TEST_PATH, index=False)

print("\nSaved files")
print(f"Development: {DEV_PATH}")
print(f"Independent test: {TEST_PATH}")

print("\nPatient-level split completed successfully.")
