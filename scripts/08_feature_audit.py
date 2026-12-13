
# ============================================================
# 08. Feature Selection and Feature Type Audit
# Purpose:
#   - Define the 18 predictors reported in Afridi et al. (2026)
#   - Separate categorical and numerical predictors
#   - Exclude identifiers and target leakage variables
#   - Audit feature availability and missing values
#   - Save the feature manifest for later preprocessing
# ============================================================

from pathlib import Path

import pandas as pd
from pandas.api.types import is_numeric_dtype

# ------------------------------------------------------------
# 1. Paths and configuration
# ------------------------------------------------------------

PROJECT_DIR = Path("/mmfs1/scratch/geumbi.lee/diabetes_xai")
DEV_PATH = PROJECT_DIR / "results" / "development_data.csv"
TEST_PATH = PROJECT_DIR / "results" / "independent_test_data.csv"

OUTPUT_PATH = PROJECT_DIR / "results" / "08_feature_manifest.csv"
AUDIT_PATH = PROJECT_DIR / "results" / "08_feature_audit.csv"

TARGET_COLUMN = "target_30d"
GROUP_COLUMN = "patient_nbr"
IDENTIFIER_COLUMNS = ["encounter_id", "patient_nbr"]

# ------------------------------------------------------------
# 2. Define the 18 predictors reported in the paper
# ------------------------------------------------------------

FEATURES = [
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

# Treat integer-coded IDs and clinically categorical variables
# as categorical, not continuous numerical measurements.
CATEGORICAL_FEATURES = [
    "discharge_disposition_id",
    "admission_type_id",
    "admission_source_id",
    "max_glu_serum",
    "A1Cresult",
    "age",
    "gender",
    "insulin",
    "diabetesMed",
    "change"
]

NUMERICAL_FEATURES = [
    "number_inpatient",
    "number_outpatient",
    "number_emergency",
    "num_lab_procedures",
    "num_procedures",
    "num_medications",
    "number_diagnoses",
    "time_in_hospital"
]

# ------------------------------------------------------------
# 3. Load development and independent test datasets
# ------------------------------------------------------------

for path in [DEV_PATH, TEST_PATH]:
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")

dev_df = pd.read_csv(DEV_PATH, low_memory=False)
test_df = pd.read_csv(TEST_PATH, low_memory=False)

print("=" * 70)
print("FEATURE SELECTION AND TYPE AUDIT")
print("=" * 70)

print(f"Development records: {len(dev_df):,}")
print(f"Independent test records: {len(test_df):,}")

# ------------------------------------------------------------
# 4. Validate feature definitions
# ------------------------------------------------------------

assert len(FEATURES) == 18
assert len(set(FEATURES)) == 18

assert set(CATEGORICAL_FEATURES).isdisjoint(
    set(NUMERICAL_FEATURES)
)

assert set(CATEGORICAL_FEATURES).union(
    set(NUMERICAL_FEATURES)
) == set(FEATURES)

required_columns = set(
    FEATURES + [TARGET_COLUMN, GROUP_COLUMN, "encounter_id"]
)

for dataset_name, dataset in [
    ("Development", dev_df),
    ("Independent Test", test_df)
]:
    missing_columns = required_columns - set(dataset.columns)

    if missing_columns:
        raise ValueError(
            f"{dataset_name} is missing columns: "
            f"{sorted(missing_columns)}"
        )

print("\nFeature definition validation: PASSED")
print(f"Total predictors: {len(FEATURES)}")
print(f"Categorical predictors: {len(CATEGORICAL_FEATURES)}")
print(f"Numerical predictors: {len(NUMERICAL_FEATURES)}")

# ------------------------------------------------------------
# 5. Audit feature data types and missing values
# ------------------------------------------------------------

audit_rows = []

for feature in FEATURES:
    if feature in CATEGORICAL_FEATURES:
        feature_type = "Categorical"
    else:
        feature_type = "Numerical"

    row = {
        "Feature": feature,
        "Feature_Type": feature_type,
        "Stored_Data_Type": str(dev_df[feature].dtype),
        "Development_Missing": int(dev_df[feature].isna().sum()),
        "Development_Missing_Rate_Pct": (
            dev_df[feature].isna().mean() * 100
        ),
        "Test_Missing": int(test_df[feature].isna().sum()),
        "Test_Missing_Rate_Pct": (
            test_df[feature].isna().mean() * 100
        ),
        "Development_Unique_Values": int(
            dev_df[feature].nunique(dropna=True)
        )
    }

    if feature_type == "Numerical":
        if not is_numeric_dtype(dev_df[feature]):
            raise TypeError(
                f"Numerical feature {feature} is not numeric."
            )

        row["Development_Min"] = dev_df[feature].min()
        row["Development_Max"] = dev_df[feature].max()
    else:
        row["Development_Min"] = None
        row["Development_Max"] = None

    audit_rows.append(row)

audit_df = pd.DataFrame(audit_rows)

# ------------------------------------------------------------
# 6. Check leakage and patient grouping columns
# ------------------------------------------------------------

assert TARGET_COLUMN not in FEATURES
assert GROUP_COLUMN not in FEATURES
assert "encounter_id" not in FEATURES

print("\nLeakage checks: PASSED")
print(f"Target excluded from predictors: {TARGET_COLUMN}")
print(f"Patient grouping column: {GROUP_COLUMN}")
print(f"Encounter identifier excluded: encounter_id")

# ------------------------------------------------------------
# 7. Create and save feature manifest
# ------------------------------------------------------------

manifest_df = pd.DataFrame({
    "Feature": FEATURES,
    "Feature_Type": [
        "Categorical" if f in CATEGORICAL_FEATURES else "Numerical"
        for f in FEATURES
    ],
    "Use_As_Predictor": True
})

manifest_df.to_csv(OUTPUT_PATH, index=False)
audit_df.to_csv(AUDIT_PATH, index=False)

# ------------------------------------------------------------
# 8. Display results
# ------------------------------------------------------------

print("\nFeature manifest")
print(manifest_df.to_string(index=False))

print("\nFeature missingness and data type audit")
print(
    audit_df[
        [
            "Feature",
            "Feature_Type",
            "Stored_Data_Type",
            "Development_Missing",
            "Development_Missing_Rate_Pct",
            "Test_Missing",
            "Test_Missing_Rate_Pct"
        ]
    ].round(2).to_string(index=False)
)

print("\nSaved files")
print(f"Feature manifest: {OUTPUT_PATH}")
print(f"Feature audit: {AUDIT_PATH}")

print("\nFeature audit completed successfully.")
