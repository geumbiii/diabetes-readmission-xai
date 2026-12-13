
# ============================================================
# 06. Finalize Study Cohort
# Purpose:
#   - Apply reproducible cohort exclusion criteria
#   - Define binary 30-day readmission target
#   - Preserve original variables for later preprocessing
#   - Save the finalized cohort
# ============================================================

from pathlib import Path
import pandas as pd

# ------------------------------------------------------------
# 1. Paths and settings
# ------------------------------------------------------------

PROJECT_DIR = Path("/mmfs1/scratch/geumbi.lee/diabetes_xai")
DATA_PATH = PROJECT_DIR / "data" / "diabetic_data.csv"
OUTPUT_PATH = PROJECT_DIR / "results" / "cohort_99340.csv"

TARGET_COLUMN = "readmitted"
GROUP_COLUMN = "patient_nbr"
ENCOUNTER_COLUMN = "encounter_id"

EXCLUDED_DISCHARGE_CODES = [11, 13, 14, 19, 20, 21]
VALID_GENDERS = ["Female", "Male"]

# ------------------------------------------------------------
# 2. Load original dataset
# ------------------------------------------------------------

if not DATA_PATH.exists():
    raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")

df = pd.read_csv(
    DATA_PATH,
    na_values=["?"],
    keep_default_na=False,
    low_memory=False
)

original_count = len(df)

print("=" * 65)
print("FINAL COHORT CONSTRUCTION")
print("=" * 65)
print(f"Original records: {original_count:,}")

# ------------------------------------------------------------
# 3. Exclude death and hospice-related discharge records
# ------------------------------------------------------------

discharge_code = pd.to_numeric(
    df["discharge_disposition_id"],
    errors="coerce"
)

before = len(df)

df = df[
    ~discharge_code.isin(EXCLUDED_DISCHARGE_CODES)
].copy()

discharge_excluded = before - len(df)

print("\n[1] Discharge exclusion")
print(f"Excluded records: {discharge_excluded:,}")
print(f"Remaining records: {len(df):,}")

# ------------------------------------------------------------
# 4. Exclude unknown/invalid gender
# ------------------------------------------------------------

before = len(df)

df = df[
    df["gender"].isin(VALID_GENDERS)
].copy()

gender_excluded = before - len(df)

print("\n[2] Gender exclusion")
print(f"Excluded records: {gender_excluded:,}")
print(f"Remaining records: {len(df):,}")

# ------------------------------------------------------------
# 5. Check and remove duplicate encounters
# ------------------------------------------------------------

duplicate_count = int(
    df[ENCOUNTER_COLUMN].duplicated().sum()
)

print("\n[3] Duplicate encounter check")
print(f"Duplicate encounter records: {duplicate_count:,}")

if duplicate_count > 0:
    df = df.drop_duplicates(
        subset=ENCOUNTER_COLUMN,
        keep="first"
    ).copy()

print(f"Remaining records: {len(df):,}")

# ------------------------------------------------------------
# 6. Define binary target
# ------------------------------------------------------------

if not set(df[TARGET_COLUMN].dropna().unique()).issubset(
    {"<30", ">30", "NO"}
):
    raise ValueError("Unexpected readmission label detected.")

df["target_30d"] = (
    df[TARGET_COLUMN] == "<30"
).astype(int)

# ------------------------------------------------------------
# 7. Validate cohort
# ------------------------------------------------------------

assert df[ENCOUNTER_COLUMN].is_unique
assert df[GROUP_COLUMN].notna().all()
assert df["target_30d"].isin([0, 1]).all()
assert set(df["gender"].unique()).issubset(set(VALID_GENDERS))

df = df.reset_index(drop=True)

# ------------------------------------------------------------
# 8. Save finalized cohort
# ------------------------------------------------------------

OUTPUT_PATH.parent.mkdir(
    parents=True,
    exist_ok=True
)

df.to_csv(OUTPUT_PATH, index=False)

# ------------------------------------------------------------
# 9. Report final cohort statistics
# ------------------------------------------------------------

target_counts = (
    df["target_30d"]
    .value_counts()
    .reindex([0, 1], fill_value=0)
)

target_summary = pd.DataFrame({
    "Count": target_counts,
    "Percentage (%)": (
        target_counts / len(df) * 100
    ).round(2)
})

target_summary.index = [
    "Not readmitted within 30 days (0)",
    "Readmitted within 30 days (1)"
]

print("\n" + "=" * 65)
print("FINAL COHORT SUMMARY")
print("=" * 65)

print(f"Original records: {original_count:,}")
print(f"Discharge exclusions: {discharge_excluded:,}")
print(f"Gender exclusions: {gender_excluded:,}")
print(f"Duplicate encounters removed: {duplicate_count:,}")
print(f"Final records: {len(df):,}")
print(f"Unique patients: {df[GROUP_COLUMN].nunique():,}")
print(f"Number of columns: {df.shape[1]:,}")

print("\nTarget distribution")
print(target_summary)

print("\nMissing values in final cohort")
missing = df.isnull().sum()
print(missing[missing > 0].sort_values(ascending=False))

print("\nValidation")
print(f"Unique encounter IDs: {df[ENCOUNTER_COLUMN].is_unique}")
print(f"Unique patients: {df[GROUP_COLUMN].nunique():,}")
print(f"Target prevalence: {df['target_30d'].mean():.4f}")

print(f"\nSaved to: {OUTPUT_PATH}")
print("\nCohort construction completed successfully.")
