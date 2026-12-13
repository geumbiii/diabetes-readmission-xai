from pathlib import Path
import pandas as pd

# ============================================================
# 03. Cohort Quality Check
# ============================================================

PROJECT_DIR = Path("/mmfs1/scratch/geumbi.lee/diabetes_xai")
DATA_PATH = PROJECT_DIR / "data" / "diabetic_data.csv"

EXCLUDED_DISCHARGE_CODES = [11, 13, 14, 19, 20, 21]

# Load dataset
df = pd.read_csv(
    DATA_PATH,
    na_values=["?"],
    keep_default_na=False,
    low_memory=False
)

# Apply the same discharge exclusion criteria
discharge_code = pd.to_numeric(
    df["discharge_disposition_id"],
    errors="coerce"
)

df = df[
    ~discharge_code.isin(EXCLUDED_DISCHARGE_CODES)
].copy()

print("=" * 60)
print("COHORT QUALITY CHECK")
print("=" * 60)

# 1. Duplicate encounter records
print("\n[1] Duplicate encounter records")

print(
    "Duplicate encounter_id:",
    df["encounter_id"].duplicated().sum()
)

print(
    "Duplicate patient_nbr:",
    df["patient_nbr"].duplicated().sum()
)

# 2. Patient-level encounter frequency
print("\n[2] Encounters per patient")

encounters_per_patient = (
    df.groupby("patient_nbr")
    .size()
)

print(
    "Patients with one encounter:",
    (encounters_per_patient == 1).sum()
)

print(
    "Patients with multiple encounters:",
    (encounters_per_patient > 1).sum()
)

print(
    "Maximum encounters per patient:",
    encounters_per_patient.max()
)

print("\nEncounter frequency distribution:")

frequency_distribution = (
    encounters_per_patient.value_counts()
    .sort_index()
    .head(20)
)

print(frequency_distribution.to_string())

# 3. Gender values
print("\n[3] Gender distribution")

print(df["gender"].value_counts(dropna=False).to_string())

# 4. Invalid or missing gender values
print("\n[4] Gender quality")

print(
    "Missing gender:",
    df["gender"].isna().sum()
)

print(
    "Unknown/invalid gender:",
    (~df["gender"].isin(["Male", "Female"])).sum()
)

# 5. Diagnosis values
print("\n[5] Diagnosis quality")

for column in ["diag_1", "diag_2", "diag_3"]:
    print(f"{column} missing values: {df[column].isna().sum()}")

# 6. Encounter ID uniqueness
print("\n[6] Encounter ID uniqueness")

print(
    "Total records:",
    len(df)
)

print(
    "Unique encounter IDs:",
    df["encounter_id"].nunique()
)

print("\nCOHORT QUALITY CHECK COMPLETED")
