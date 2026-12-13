from pathlib import Path
import pandas as pd

# Project directory
PROJECT_DIR = Path("/mmfs1/scratch/geumbi.lee/diabetes_xai")

# Dataset path
DATA_PATH = PROJECT_DIR / "data" / "diabetic_data.csv"

# Load dataset
df = pd.read_csv(
    DATA_PATH,
    na_values=["?"],
    keep_default_na=False
)

print("=" * 60)
print("DATASET OVERVIEW")
print("=" * 60)

print(f"Rows: {df.shape[0]:,}")
print(f"Columns: {df.shape[1]:,}")

if "patient_nbr" in df.columns:
    print(f"Unique patients: {df['patient_nbr'].nunique():,}")

print("\nColumn names:")
print(df.columns.tolist())

print("\nData types:")
print(df.dtypes.to_string())

print("\nMissing values:")
missing = pd.DataFrame({
    "Missing_Count": df.isnull().sum(),
    "Missing_Rate_Percent": (
        df.isnull().mean() * 100
    ).round(2)
})

print(
    missing.sort_values(
        "Missing_Rate_Percent",
        ascending=False
    ).to_string()
)

if "readmitted" in df.columns:
    print("\nOriginal readmission distribution:")
    print(df["readmitted"].value_counts(dropna=False).to_string())

    print("\nReadmission percentages:")
    print(
        (df["readmitted"].value_counts(normalize=True) * 100)
        .round(2)
        .to_string()
    )

print("\nDATA AUDIT COMPLETED")
