
# ============================================================
# 10. Patient-Level 10-Fold Preprocessing
#
# Purpose:
#   1. Load development data and 10-fold assignments.
#   2. Fit preprocessing separately within each training fold.
#   3. Transform the corresponding validation fold.
#   4. Check patient-level leakage and data quality.
#   5. Save fold-level preprocessing audit results.
#
# Preprocessing:
#   Numerical:
#       - Median imputation
#       - StandardScaler
#
#   Categorical:
#       - Constant imputation ("Missing")
#       - OrdinalEncoder
#
# Important:
#   - No SMOTENC or oversampling is applied.
#   - Validation data is never used to fit preprocessing.
# ============================================================

import os
import warnings

import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OrdinalEncoder

warnings.filterwarnings("ignore")

# ------------------------------------------------------------
# 1. Reproducibility
# ------------------------------------------------------------

SEED = 42
np.random.seed(SEED)

# ------------------------------------------------------------
# 2. Paths
# ------------------------------------------------------------

BASE_DIR = "/mmfs1/scratch/geumbi.lee/diabetes_xai"

DEV_PATH = os.path.join(
    BASE_DIR, "results", "development_data.csv"
)

FOLD_PATH = os.path.join(
    BASE_DIR, "results", "09_cv_fold_assignments.csv"
)

RESULT_DIR = os.path.join(BASE_DIR, "results")
os.makedirs(RESULT_DIR, exist_ok=True)

OUTPUT_FOLD = os.path.join(
    RESULT_DIR, "10_preprocessing_audit.csv"
)

OUTPUT_SUMMARY = os.path.join(
    RESULT_DIR, "10_preprocessing_summary.csv"
)

# ------------------------------------------------------------
# 3. Feature definitions
# ------------------------------------------------------------

NUMERIC_FEATURES = [
    "number_inpatient",
    "number_outpatient",
    "number_emergency",
    "num_lab_procedures",
    "num_procedures",
    "num_medications",
    "number_diagnoses",
    "time_in_hospital"
]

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

FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

TARGET_COLUMN = "target_30d"
GROUP_COLUMN = "patient_nbr"
ID_COLUMN = "encounter_id"
FOLD_COLUMN = "fold"

# ------------------------------------------------------------
# 4. Check input files
# ------------------------------------------------------------

print("=" * 70)
print("PATIENT-LEVEL 10-FOLD PREPROCESSING")
print("=" * 70)

for path in [DEV_PATH, FOLD_PATH]:
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Required input file not found: {path}"
        )

# ------------------------------------------------------------
# 5. Load data
# ------------------------------------------------------------

df = pd.read_csv(DEV_PATH, low_memory=False)
fold_df = pd.read_csv(FOLD_PATH, low_memory=False)

print(f"Development records: {len(df):,}")
print(f"Fold assignment records: {len(fold_df):,}")

# ------------------------------------------------------------
# 6. Validate columns
# ------------------------------------------------------------

required_data_columns = (
    FEATURES
    + [TARGET_COLUMN, GROUP_COLUMN, ID_COLUMN]
)

missing_data_columns = [
    col for col in required_data_columns
    if col not in df.columns
]

if missing_data_columns:
    raise ValueError(
        f"Missing development columns: {missing_data_columns}"
    )

required_fold_columns = [
    ID_COLUMN,
    GROUP_COLUMN,
    FOLD_COLUMN
]

missing_fold_columns = [
    col for col in required_fold_columns
    if col not in fold_df.columns
]

if missing_fold_columns:
    raise ValueError(
        f"Missing fold assignment columns: {missing_fold_columns}"
    )

# ------------------------------------------------------------
# 7. Validate identifiers
# ------------------------------------------------------------

if df[ID_COLUMN].duplicated().any():
    raise ValueError(
        "Duplicate encounter_id found in development data."
    )

if fold_df[ID_COLUMN].duplicated().any():
    raise ValueError(
        "Duplicate encounter_id found in fold assignments."
    )

if df[GROUP_COLUMN].isna().any():
    raise ValueError(
        "Missing patient_nbr found in development data."
    )

if fold_df[GROUP_COLUMN].isna().any():
    raise ValueError(
        "Missing patient_nbr found in fold assignments."
    )

# ------------------------------------------------------------
# 8. Merge fold assignments
# ------------------------------------------------------------

df = df.merge(
    fold_df[
        [ID_COLUMN, GROUP_COLUMN, FOLD_COLUMN]
    ],
    on=[ID_COLUMN, GROUP_COLUMN],
    how="left",
    validate="one_to_one",
    suffixes=("", "_assignment")
)

if df[FOLD_COLUMN].isna().any():
    raise ValueError(
        "Some development records have no fold assignment."
    )

df[FOLD_COLUMN] = df[FOLD_COLUMN].astype(int)

expected_folds = set(range(1, 11))
actual_folds = set(df[FOLD_COLUMN].unique())

if actual_folds != expected_folds:
    raise ValueError(
        f"Expected folds {expected_folds}, found {actual_folds}"
    )

# ------------------------------------------------------------
# 9. Validate target
# ------------------------------------------------------------

if df[TARGET_COLUMN].isna().any():
    raise ValueError("Missing target values found.")

if not set(df[TARGET_COLUMN].unique()).issubset({0, 1}):
    raise ValueError(
        "Target must contain only binary values 0 and 1."
    )

print(f"Unique patients: {df[GROUP_COLUMN].nunique():,}")
print(f"Number of folds: {df[FOLD_COLUMN].nunique()}")

# ------------------------------------------------------------
# 10. Define preprocessing pipelines
# ------------------------------------------------------------

numeric_pipeline = Pipeline(
    steps=[
        (
            "imputer",
            SimpleImputer(strategy="median")
        ),
        (
            "scaler",
            StandardScaler()
        )
    ]
)

categorical_pipeline = Pipeline(
    steps=[
        (
            "imputer",
            SimpleImputer(
                strategy="constant",
                fill_value="Missing"
            )
        ),
        (
            "encoder",
            OrdinalEncoder(
                handle_unknown="use_encoded_value",
                unknown_value=-1
            )
        )
    ]
)

# ------------------------------------------------------------
# 11. Run preprocessing for each fold
# ------------------------------------------------------------

fold_results = []

for fold_number in range(1, 11):

    print("\n" + "=" * 70)
    print(f"FOLD {fold_number}")
    print("=" * 70)

    train_df = df[
        df[FOLD_COLUMN] != fold_number
    ].copy()

    val_df = df[
        df[FOLD_COLUMN] == fold_number
    ].copy()

    X_train = train_df[FEATURES].copy()
    X_val = val_df[FEATURES].copy()

    y_train = train_df[TARGET_COLUMN].astype(int)
    y_val = val_df[TARGET_COLUMN].astype(int)

    # --------------------------------------------------------
    # 11.1 Patient-level leakage check
    # --------------------------------------------------------

    train_patients = set(train_df[GROUP_COLUMN])
    val_patients = set(val_df[GROUP_COLUMN])

    patient_overlap = len(
        train_patients.intersection(val_patients)
    )

    if patient_overlap != 0:
        raise ValueError(
            f"Patient leakage detected in fold {fold_number}: "
            f"{patient_overlap} overlapping patients."
        )

    # --------------------------------------------------------
    # 11.2 Create a fresh preprocessor for this fold
    # --------------------------------------------------------

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "numeric",
                numeric_pipeline,
                NUMERIC_FEATURES
            ),
            (
                "categorical",
                categorical_pipeline,
                CATEGORICAL_FEATURES
            )
        ],
        remainder="drop"
    )

    # --------------------------------------------------------
    # 11.3 Fit only on training data
    # --------------------------------------------------------

    X_train_processed = preprocessor.fit_transform(X_train)

    # Validation data is transformed using training-fitted rules.
    X_val_processed = preprocessor.transform(X_val)

    X_train_processed = np.asarray(
        X_train_processed,
        dtype=np.float64
    )

    X_val_processed = np.asarray(
        X_val_processed,
        dtype=np.float64
    )

    # --------------------------------------------------------
    # 11.4 Data quality checks
    # --------------------------------------------------------

    train_missing = int(
        np.isnan(X_train_processed).sum()
    )

    val_missing = int(
        np.isnan(X_val_processed).sum()
    )

    train_infinite = int(
        np.isinf(X_train_processed).sum()
    )

    val_infinite = int(
        np.isinf(X_val_processed).sum()
    )

    if train_missing or val_missing:
        raise ValueError(
            f"Missing processed values in fold {fold_number}."
        )

    if train_infinite or val_infinite:
        raise ValueError(
            f"Infinite processed values in fold {fold_number}."
        )

    if X_train_processed.shape[1] != len(FEATURES):
        raise ValueError(
            f"Unexpected training feature count in fold {fold_number}."
        )

    if X_val_processed.shape[1] != len(FEATURES):
        raise ValueError(
            f"Unexpected validation feature count in fold {fold_number}."
        )

    # --------------------------------------------------------
    # 11.5 Count unseen validation categories
    # --------------------------------------------------------

    categorical_imputer = (
        preprocessor
        .named_transformers_["categorical"]
        .named_steps["imputer"]
    )

    categorical_encoder = (
        preprocessor
        .named_transformers_["categorical"]
        .named_steps["encoder"]
    )

    X_val_cat_imputed = categorical_imputer.transform(
        X_val[CATEGORICAL_FEATURES]
    )

    X_val_cat_encoded = categorical_encoder.transform(
        X_val_cat_imputed
    )

    unseen_categories = int(
        (X_val_cat_encoded == -1).sum()
    )

    # --------------------------------------------------------
    # 11.6 Record fold results
    # --------------------------------------------------------

    result = {
        "Fold": fold_number,
        "Train_Records": len(train_df),
        "Validation_Records": len(val_df),
        "Train_Patients": len(train_patients),
        "Validation_Patients": len(val_patients),
        "Train_Positive": int(y_train.sum()),
        "Train_Negative": int((y_train == 0).sum()),
        "Validation_Positive": int(y_val.sum()),
        "Validation_Negative": int((y_val == 0).sum()),
        "Train_Positive_Rate": float(y_train.mean()),
        "Validation_Positive_Rate": float(y_val.mean()),
        "Patient_Overlap": patient_overlap,
        "Feature_Count": X_train_processed.shape[1],
        "Train_Missing_After": train_missing,
        "Validation_Missing_After": val_missing,
        "Train_Infinite_After": train_infinite,
        "Validation_Infinite_After": val_infinite,
        "Unseen_Validation_Categories": unseen_categories
    }

    fold_results.append(result)

    print(f"Training records: {len(train_df):,}")
    print(f"Validation records: {len(val_df):,}")
    print(f"Training patients: {len(train_patients):,}")
    print(f"Validation patients: {len(val_patients):,}")
    print(f"Training positive rate: {y_train.mean():.4f}")
    print(f"Validation positive rate: {y_val.mean():.4f}")
    print(f"Patient overlap: {patient_overlap}")
    print(f"Processed feature count: {X_train_processed.shape[1]}")
    print(f"Training missing values: {train_missing}")
    print(f"Validation missing values: {val_missing}")
    print(f"Unseen validation categories: {unseen_categories}")

# ------------------------------------------------------------
# 12. Save fold-level audit
# ------------------------------------------------------------

fold_results_df = pd.DataFrame(fold_results)

fold_results_df.to_csv(
    OUTPUT_FOLD,
    index=False
)

# ------------------------------------------------------------
# 13. Save overall summary
# ------------------------------------------------------------

summary = pd.DataFrame({
    "Metric": [
        "Number of folds",
        "Total development records",
        "Unique development patients",
        "Total training-validation checks",
        "Total patient overlap",
        "Total training missing after preprocessing",
        "Total validation missing after preprocessing",
        "Total training infinite values",
        "Total validation infinite values",
        "Total unseen validation categories",
        "Number of features"
    ],
    "Value": [
        len(fold_results_df),
        len(df),
        df[GROUP_COLUMN].nunique(),
        len(fold_results_df),
        fold_results_df["Patient_Overlap"].sum(),
        fold_results_df["Train_Missing_After"].sum(),
        fold_results_df["Validation_Missing_After"].sum(),
        fold_results_df["Train_Infinite_After"].sum(),
        fold_results_df["Validation_Infinite_After"].sum(),
        fold_results_df["Unseen_Validation_Categories"].sum(),
        len(FEATURES)
    ]
})

summary.to_csv(
    OUTPUT_SUMMARY,
    index=False
)

# ------------------------------------------------------------
# 14. Final validation
# ------------------------------------------------------------

assert len(fold_results_df) == 10
assert fold_results_df["Patient_Overlap"].sum() == 0
assert fold_results_df["Train_Missing_After"].sum() == 0
assert fold_results_df["Validation_Missing_After"].sum() == 0
assert fold_results_df["Train_Infinite_After"].sum() == 0
assert fold_results_df["Validation_Infinite_After"].sum() == 0
assert (fold_results_df["Feature_Count"] == len(FEATURES)).all()

print("\n" + "=" * 70)
print("10-FOLD PREPROCESSING SUMMARY")
print("=" * 70)

print(fold_results_df.to_string(index=False))

print("\nOVERALL SUMMARY")
print(summary.to_string(index=False))

print("\nSaved:")
print(OUTPUT_FOLD)
print(OUTPUT_SUMMARY)

print("\nAll 10-fold preprocessing checks passed.")
