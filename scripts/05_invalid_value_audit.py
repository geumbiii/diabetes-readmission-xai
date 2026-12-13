
from pathlib import Path
import pandas as pd
import numpy as np

# ============================================================
# 05. Invalid Value and Mandatory Information Audit
# ============================================================

PROJECT_DIR = Path("/mmfs1/scratch/geumbi.lee/diabetes_xai")
DATA_PATH = PROJECT_DIR / "data" / "diabetic_data.csv"
RESULT_DIR = PROJECT_DIR / "results"

RESULT_DIR.mkdir(parents=True, exist_ok=True)

EXCLUDED_DISCHARGE_CODES = [11, 13, 14, 19, 20, 21]

df = pd.read_csv(
    DATA_PATH,
    na_values=["?"],
    keep_default_na=False,
    low_memory=False
)

# Apply previously confirmed exclusions
discharge_code = pd.to_numeric(
    df["discharge_disposition_id"],
    errors="coerce"
)

df = df[
    ~discharge_code.isin(EXCLUDED_DISCHARGE_CODES)
].copy()

df = df[df["gender"].isin(["Male", "Female"])].copy()
df = df.drop_duplicates(subset=["encounter_id"]).copy()

print("=" * 70)
print("INVALID VALUE AUDIT")
print("=" * 70)
print(f"Audit population: {len(df):,}")

# ------------------------------------------------------------
# 1. Categorical value distributions
# ------------------------------------------------------------

categorical_columns = [
    "race",
    "gender",
    "age",
    "admission_type_id",
    "discharge_disposition_id",
    "admission_source_id",
    "max_glu_serum",
    "A1Cresult",
    "insulin",
    "change",
    "diabetesMed",
    "diag_1",
    "diag_2",
    "diag_3"
]

category_results = []

print("\n[1] Categorical value distributions")

for col in categorical_columns:
    print(f"\n--- {col} ---")

    counts = df[col].value_counts(dropna=False)

    print(counts.head(30).to_string())

    for value, count in counts.items():
        category_results.append({
            "Variable": col,
            "Value": str(value),
            "Count": int(count),
            "Percentage": round(count / len(df) * 100, 4)
        })

category_df = pd.DataFrame(category_results)

category_df.to_csv(
    RESULT_DIR / "05_category_distributions.csv",
    index=False
)

# ------------------------------------------------------------
# 2. Numeric variable range audit
# ------------------------------------------------------------

numeric_columns = [
    "time_in_hospital",
    "num_lab_procedures",
    "num_procedures",
    "num_medications",
    "number_outpatient",
    "number_emergency",
    "number_inpatient",
    "number_diagnoses",
    "encounter_id",
    "patient_nbr"
]

numeric_results = []

print("\n[2] Numeric range audit")

for col in numeric_columns:
    values = pd.to_numeric(df[col], errors="coerce")

    result = {
        "Variable": col,
        "Missing": int(values.isna().sum()),
        "Minimum": values.min(),
        "Maximum": values.max(),
        "Mean": values.mean(),
        "Median": values.median(),
        "Negative_Count": int((values < 0).sum())
    }

    numeric_results.append(result)

    print(f"\n{col}")
    print(pd.Series(result).to_string())

numeric_df = pd.DataFrame(numeric_results)

numeric_df.to_csv(
    RESULT_DIR / "05_numeric_range_audit.csv",
    index=False
)

# ------------------------------------------------------------
# 3. Missing and unusual diagnosis values
# ------------------------------------------------------------

print("\n[3] Diagnosis value audit")

diagnosis_results = []

for col in ["diag_1", "diag_2", "diag_3"]:
    values = df[col]

    missing_count = int(values.isna().sum())

    empty_count = int(
        values.astype(str).str.strip().eq("").sum()
    )

    unique_count = int(values.nunique(dropna=True))

    print(f"\n{col}")
    print("Missing:", missing_count)
    print("Empty strings:", empty_count)
    print("Unique values:", unique_count)

    diagnosis_results.append({
        "Variable": col,
        "Missing": missing_count,
        "Empty_Strings": empty_count,
        "Unique_Values": unique_count
    })

diagnosis_df = pd.DataFrame(diagnosis_results)

diagnosis_df.to_csv(
    RESULT_DIR / "05_diagnosis_audit.csv",
    index=False
)

# ------------------------------------------------------------
# 4. Potential record-level quality flags
# ------------------------------------------------------------

print("\n[4] Potential record-level quality flags")

flags = pd.DataFrame(index=df.index)

# Missing diagnosis information
for col in ["diag_1", "diag_2", "diag_3"]:
    flags[f"missing_{col}"] = df[col].isna()

# Negative values in count-related variables
count_columns = [
    "time_in_hospital",
    "num_lab_procedures",
    "num_procedures",
    "num_medications",
    "number_outpatient",
    "number_emergency",
    "number_inpatient",
    "number_diagnoses"
]

for col in count_columns:
    values = pd.to_numeric(df[col], errors="coerce")
    flags[f"negative_{col}"] = values < 0

flags["any_quality_flag"] = flags.any(axis=1)

print("\nFlag counts:")
print(flags.sum().to_string())

print(
    "\nRecords with at least one quality flag:",
    int(flags["any_quality_flag"].sum())
)

print(
    "Records without quality flags:",
    int((~flags["any_quality_flag"]).sum())
)

flag_summary = flags.sum().to_frame("Record_Count")

flag_summary.to_csv(
    RESULT_DIR / "05_quality_flag_summary.csv"
)

# ------------------------------------------------------------
# 5. Combined missingness patterns
# ------------------------------------------------------------

print("\n[5] Missingness patterns")

missing_columns = [
    "race",
    "weight",
    "medical_specialty",
    "payer_code",
    "diag_1",
    "diag_2",
    "diag_3"
]

missing_pattern = df[missing_columns].isna()

pattern_summary = (
    missing_pattern
    .value_counts()
    .reset_index(name="Record_Count")
)

pattern_summary.to_csv(
    RESULT_DIR / "05_missingness_patterns.csv",
    index=False
)

print(
    pattern_summary.head(20).to_string(index=False)
)

# ------------------------------------------------------------
# 6. Final summary
# ------------------------------------------------------------

print("\n[6] Final audit summary")

print(f"Audit records: {len(df):,}")
print(
    "Records with missing diagnosis:",
    int(df[["diag_1", "diag_2", "diag_3"]].isna().any(axis=1).sum())
)
print(
    "Records with any quality flag:",
    int(flags["any_quality_flag"].sum())
)

print("\nOutput files saved:")
for path in sorted(RESULT_DIR.glob("05_*.csv")):
    print(path.name)

print("\nINVALID VALUE AUDIT COMPLETED")
