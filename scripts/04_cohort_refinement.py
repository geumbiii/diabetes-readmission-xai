from pathlib import Path
import pandas as pd

# ============================================================
# 04. Cohort Refinement and Missing Value Audit
# Purpose:
#   - Reproduce explicitly reported exclusion criteria
#   - Audit missing and inconsistent mandatory information
#   - Compare candidate cohort sizes with Afridi et al. (2026)
#   - Do not arbitrarily remove records
# ============================================================

PROJECT_DIR = Path("/mmfs1/scratch/geumbi.lee/diabetes_xai")
DATA_PATH = PROJECT_DIR / "data" / "diabetic_data.csv"

EXCLUDED_DISCHARGE_CODES = [11, 13, 14, 19, 20, 21]

# Load original dataset
df = pd.read_csv(
    DATA_PATH,
    na_values=["?"],
    keep_default_na=False,
    low_memory=False
)

print("=" * 70)
print("COHORT REFINEMENT AND MISSING VALUE AUDIT")
print("=" * 70)

print(f"\nOriginal records: {len(df):,}")
print(f"Original unique patients: {df['patient_nbr'].nunique():,}")

# ------------------------------------------------------------
# Step 1. Exclude death and hospice-related discharge records
# ------------------------------------------------------------

discharge_code = pd.to_numeric(
    df["discharge_disposition_id"],
    errors="coerce"
)

df_step1 = df[
    ~discharge_code.isin(EXCLUDED_DISCHARGE_CODES)
].copy()

print("\n[Step 1] Death and hospice-related exclusions")
print(f"Removed: {len(df) - len(df_step1):,}")
print(f"Remaining: {len(df_step1):,}")

# ------------------------------------------------------------
# Step 2. Exclude invalid or unknown gender records
# ------------------------------------------------------------

valid_gender = ["Male", "Female"]

df_step2 = df_step1[
    df_step1["gender"].isin(valid_gender)
].copy()

print("\n[Step 2] Invalid or unknown gender exclusions")
print(f"Removed: {len(df_step1) - len(df_step2):,}")
print(f"Remaining: {len(df_step2):,}")

# ------------------------------------------------------------
# Step 3. Exclude duplicate encounter IDs
# ------------------------------------------------------------

df_step3 = df_step2.drop_duplicates(
    subset=["encounter_id"],
    keep="first"
).copy()

print("\n[Step 3] Duplicate encounter exclusions")
print(f"Removed: {len(df_step2) - len(df_step3):,}")
print(f"Remaining: {len(df_step3):,}")

# ------------------------------------------------------------
# Step 4. Missing value audit
# ------------------------------------------------------------

print("\n[Step 4] Missing value audit")

missing_summary = pd.DataFrame({
    "Missing_Count": df_step3.isna().sum(),
    "Missing_Rate_Percent": (
        df_step3.isna().mean() * 100
    ).round(2)
})

print("\nMissing values by variable:")
print(
    missing_summary.sort_values(
        "Missing_Count",
        ascending=False
    ).to_string()
)

# ------------------------------------------------------------
# Step 5. Audit the 18 predictors reported by Afridi et al.
# ------------------------------------------------------------

afridi_features = [
    "discharge_disposition_id",
    "admission_type_id",
    "admission_source_id",
    "number_inpatient",
    "number_outpatient",
    "number_emergency",
    "max_glu_serum",
    "A1Cresult",
    "num_lab_procedures",
    "num_procedures",
    "num_medications",
    "number_diagnoses",
    "age",
    "gender",
    "time_in_hospital",
    "insulin",
    "diabetesMed",
    "change"
]

print("\n[Step 5] Missing values in the 18 Afridi predictors")

feature_missing = (
    df_step3[afridi_features]
    .isna()
    .sum()
    .sort_values(ascending=False)
)

print(feature_missing.to_string())

rows_missing_features = (
    df_step3[afridi_features]
    .isna()
    .any(axis=1)
)

print(
    "\nRecords with at least one missing Afridi predictor:",
    int(rows_missing_features.sum())
)

# ------------------------------------------------------------
# Step 6. Audit missing values across all columns
# ------------------------------------------------------------

rows_missing_any = df_step3.isna().any(axis=1)

print("\n[Step 6] Missing values across all original columns")

print(
    "Records with at least one missing value:",
    int(rows_missing_any.sum())
)

print(
    "Records with no missing values:",
    int((~rows_missing_any).sum())
)

# ------------------------------------------------------------
# Step 7. Candidate cohort comparison
# ------------------------------------------------------------

print("\n[Step 7] Cohort comparison")

print(f"After explicit exclusions: {len(df_step3):,}")
print("Afridi final cohort: 75,081")
print(
    "Remaining difference:",
    len(df_step3) - 75081
)

print("\nUnique patients after explicit exclusions:")
print(df_step3["patient_nbr"].nunique())

# ------------------------------------------------------------
# Step 8. Save audit outputs
# ------------------------------------------------------------

RESULT_DIR = PROJECT_DIR / "results"
RESULT_DIR.mkdir(parents=True, exist_ok=True)

missing_summary.to_csv(
    RESULT_DIR / "04_missing_value_summary.csv"
)

feature_missing.to_csv(
    RESULT_DIR / "04_afridi_feature_missing.csv"
)

print("\nAudit files saved in results/")
print("\nCOHORT REFINEMENT AUDIT COMPLETED")
