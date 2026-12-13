from pathlib import Path
import pandas as pd

# ============================================================
# 02. Define Target and Study Population
# ============================================================

PROJECT_DIR = Path("/mmfs1/scratch/geumbi.lee/diabetes_xai")
DATA_PATH = PROJECT_DIR / "data" / "diabetic_data.csv"

TARGET_COLUMN = "readmitted"
GROUP_COLUMN = "patient_nbr"

# Load original dataset
df = pd.read_csv(
    DATA_PATH,
    na_values=["?"],
    keep_default_na=False,
    low_memory=False
)

print("=" * 60)
print("STUDY POPULATION DEFINITION")
print("=" * 60)

# Original dataset information
print(f"Original records: {len(df):,}")
print(f"Original unique patients: {df[GROUP_COLUMN].nunique():,}")

# Convert discharge disposition to numeric
discharge_code = pd.to_numeric(
    df["discharge_disposition_id"],
    errors="coerce"
)

# Exclude death and hospice-related discharge records
EXCLUDED_DISCHARGE_CODES = [11, 13, 14, 19, 20, 21]

before_count = len(df)

df = df[
    ~discharge_code.isin(EXCLUDED_DISCHARGE_CODES)
].copy()

excluded_count = before_count - len(df)

# Create binary target
# 1 = readmitted within 30 days
# 0 = not readmitted within 30 days
df["target_30d"] = (
    df[TARGET_COLUMN] == "<30"
).astype(int)

# Reset index
df = df.reset_index(drop=True)

print("\nSTUDY POPULATION")
print(f"Excluded records: {excluded_count:,}")
print(f"Remaining records: {len(df):,}")
print(f"Remaining unique patients: {df[GROUP_COLUMN].nunique():,}")

print("\nOriginal readmission labels after exclusion:")
print(df[TARGET_COLUMN].value_counts().to_string())

print("\nBinary target distribution:")

target_summary = pd.DataFrame({
    "Count": df["target_30d"].value_counts().sort_index(),
    "Percentage (%)": (
        df["target_30d"].value_counts(normalize=True).sort_index() * 100
    ).round(2)
})

target_summary.index = [
    "Not readmitted within 30 days (0)",
    "Readmitted within 30 days (1)"
]

print(target_summary.to_string())

print(
    "\nPositive class prevalence: "
    f"{df['target_30d'].mean():.4f}"
)

print("\nCOHORT DEFINITION COMPLETED")
