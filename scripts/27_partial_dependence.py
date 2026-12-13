# ============================================================
# Experiment 27: Partial Dependence Plot (PDP) Analysis
# ============================================================

import os
import json
import gc
import warnings

import numpy as np
import pandas as pd
import joblib
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")

# ------------------------------------------------------------
# 1. Configuration
# ------------------------------------------------------------

SEED = 42
N_FOLDS = 10
PDP_SAMPLE_SIZE = 5000
N_NUMERIC_GRID_POINTS = 20
MIN_CATEGORY_COUNT = 30

ROOT_DIR = "/mmfs1/scratch/geumbi.lee/diabetes_xai"
RESULT_DIR = os.path.join(ROOT_DIR, "results")

MODEL_DIR = os.path.join(RESULT_DIR, "models")

DEVELOPMENT_PATH = os.path.join(
    RESULT_DIR, "development_data.csv"
)

TEST_PATH = os.path.join(
    RESULT_DIR, "independent_test_data.csv"
)

REFERENCE_PATH = os.path.join(
    RESULT_DIR, "21_independent_test_predictions.csv"
)

OUTPUT_DIR = os.path.join(
    RESULT_DIR, "27_partial_dependence"
)

FIGURE_DIR = os.path.join(
    OUTPUT_DIR, "figures"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(FIGURE_DIR, exist_ok=True)

TARGET = "target_30d"
ID_COLUMN = "encounter_id"

NUMERIC_FEATURES = [
    "number_inpatient",
    "number_diagnoses",
    "time_in_hospital"
]

CATEGORICAL_FEATURES = [
    "discharge_disposition_id"
]

SELECTED_FEATURES = (
    NUMERIC_FEATURES + CATEGORICAL_FEATURES
)

ALL_FEATURES = [
    "number_inpatient",
    "number_outpatient",
    "number_emergency",
    "num_lab_procedures",
    "num_procedures",
    "num_medications",
    "number_diagnoses",
    "time_in_hospital",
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

# ------------------------------------------------------------
# 2. Utility functions
# ------------------------------------------------------------

def load_csv(path):

    if not os.path.exists(path):
        raise FileNotFoundError(path)

    return pd.read_csv(
        path,
        na_values=["?"],
        keep_default_na=False
    )


def validate_columns(df, required, label):

    missing = [
        column for column in required
        if column not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing columns in {label}: {missing}"
        )


def make_numeric_grid(series, n_points=20):

    values = pd.to_numeric(
        series,
        errors="coerce"
    ).replace(
        [np.inf, -np.inf],
        np.nan
    ).dropna()

    observed_values = np.sort(
        values.unique()
    )

    if len(observed_values) == 0:
        raise ValueError(
            "No valid observed values for numeric PDP."
        )

    if len(observed_values) <= n_points:
        return observed_values.astype(float)

    quantiles = np.linspace(
        0.05,
        0.95,
        n_points
    )

    targets = np.quantile(
        values.to_numpy(),
        quantiles
    )

    selected = []

    for target_value in targets:

        nearest_index = np.abs(
            observed_values - target_value
        ).argmin()

        selected.append(
            observed_values[nearest_index]
        )

    return np.unique(
        np.asarray(selected, dtype=float)
    )


def format_category(value):

    if isinstance(value, (float, np.floating)):
        if float(value).is_integer():
            return str(int(value))

    return str(value)


# ------------------------------------------------------------
# 3. Load datasets
# ------------------------------------------------------------

print("=" * 75)
print("EXPERIMENT 27: PARTIAL DEPENDENCE ANALYSIS")
print("=" * 75)

development_df = load_csv(DEVELOPMENT_PATH)
test_df = load_csv(TEST_PATH)

validate_columns(
    development_df,
    ALL_FEATURES + [TARGET],
    "development data"
)

validate_columns(
    test_df,
    ALL_FEATURES + [TARGET, ID_COLUMN],
    "independent test data"
)

print("\nLoaded datasets")
print("Development shape:", development_df.shape)
print("Independent test shape:", test_df.shape)

if development_df[ID_COLUMN].duplicated().any():
    raise ValueError(
        "Duplicate encounter_id in development data."
    )

if test_df[ID_COLUMN].duplicated().any():
    raise ValueError(
        "Duplicate encounter_id in independent test data."
    )

# ------------------------------------------------------------
# 4. Validate independent test predictions
# ------------------------------------------------------------

print("\n" + "=" * 75)
print("VALIDATING EXPERIMENT 21 PREDICTIONS")
print("=" * 75)

reference_df = load_csv(REFERENCE_PATH)

validate_columns(
    reference_df,
    [
        ID_COLUMN,
        TARGET,
        "Method",
        "Model",
        "Predicted_Probability"
    ],
    "Experiment 21 reference predictions"
)

reference_df = reference_df[
    (reference_df["Method"] == "Baseline")
    & (reference_df["Model"] == "XGBoost")
].copy()

if reference_df.empty:
    raise ValueError(
        "Baseline XGBoost predictions not found "
        "in Experiment 21 reference file."
    )

if reference_df[ID_COLUMN].duplicated().any():
    raise ValueError(
        "Duplicate encounter_id in reference predictions."
    )

if len(reference_df) != len(test_df):
    raise ValueError(
        "Reference prediction count does not match "
        "independent test data."
    )

# Align by encounter_id, never by assumed row order.
aligned_reference = test_df[
    [ID_COLUMN, TARGET]
].merge(
    reference_df[
        [ID_COLUMN, TARGET, "Predicted_Probability"]
    ],
    on=ID_COLUMN,
    how="left",
    validate="one_to_one",
    suffixes=("_test", "_reference"),
    indicator=True
)

if not (aligned_reference["_merge"] == "both").all():
    raise ValueError(
        "Some independent test encounters are missing "
        "from Experiment 21 reference predictions."
    )

if not np.array_equal(
    aligned_reference[f"{TARGET}_test"].to_numpy(),
    aligned_reference[f"{TARGET}_reference"].to_numpy()
):
    raise ValueError(
        "Target mismatch between test data and reference predictions."
    )

reference_probabilities = pd.to_numeric(
    aligned_reference["Predicted_Probability"],
    errors="raise"
).to_numpy(dtype=np.float64)

if not np.isfinite(reference_probabilities).all():
    raise ValueError(
        "Non-finite values in reference predictions."
    )

# ------------------------------------------------------------
# 5. Load 10 XGBoost models and preprocessors
# ------------------------------------------------------------

print("\n" + "=" * 75)
print("LOADING 10 XGBOOST FOLD MODELS")
print("=" * 75)

fold_models = {}
fold_preprocessors = {}

for fold in range(1, N_FOLDS + 1):

    model_path = os.path.join(
        MODEL_DIR,
        f"fold_{fold}_xgb.joblib"
    )

    preprocessor_path = os.path.join(
        MODEL_DIR,
        f"fold_{fold}_xgb_preprocessor.joblib"
    )

    if not os.path.exists(model_path):
        raise FileNotFoundError(model_path)

    if not os.path.exists(preprocessor_path):
        raise FileNotFoundError(preprocessor_path)

    model = joblib.load(model_path)
    preprocessor = joblib.load(preprocessor_path)

    if not hasattr(model, "predict_proba"):
        raise TypeError(
            f"Fold {fold} model does not support predict_proba."
        )

    if model.n_features_in_ <= 0:
        raise ValueError(
            f"Invalid model input dimension in fold {fold}."
        )

    fold_models[fold] = model
    fold_preprocessors[fold] = preprocessor

    print(
        f"Fold {fold}: "
        f"{model.n_features_in_} model input features loaded."
    )

# ------------------------------------------------------------
# 6. Reproduce Experiment 21 ensemble predictions
# ------------------------------------------------------------

print("\nReproducing independent test predictions...")

X_test_raw = test_df[ALL_FEATURES].copy()

fold_test_probabilities = []

for fold in range(1, N_FOLDS + 1):

    preprocessor = fold_preprocessors[fold]
    model = fold_models[fold]

    X_transformed = np.asarray(
        preprocessor.transform(X_test_raw),
        dtype=np.float32
    )

    if X_transformed.shape[1] != model.n_features_in_:
        raise ValueError(
            f"Input dimension mismatch in fold {fold}: "
            f"{X_transformed.shape[1]} vs "
            f"{model.n_features_in_}"
        )

    probabilities = model.predict_proba(
        X_transformed
    )[:, 1]

    if not np.isfinite(probabilities).all():
        raise ValueError(
            f"Non-finite predictions in fold {fold}."
        )

    fold_test_probabilities.append(
        probabilities
    )

    print(
        f"Fold {fold}: mean probability = "
        f"{probabilities.mean():.8f}"
    )

    del X_transformed
    gc.collect()

test_probabilities = np.mean(
    np.vstack(fold_test_probabilities),
    axis=0
)

# Reorder the reference values to the exact test_df order.
reference_aligned = aligned_reference[
    "Predicted_Probability"
].to_numpy(dtype=np.float64)

max_difference = float(
    np.max(
        np.abs(
            test_probabilities - reference_aligned
        )
    )
)

mean_difference = float(
    np.mean(
        np.abs(
            test_probabilities - reference_aligned
        )
    )
)

print("\nPrediction validation")
print("Maximum absolute difference:", max_difference)
print("Mean absolute difference:", mean_difference)

if not np.allclose(
    test_probabilities,
    reference_aligned,
    atol=1e-5,
    rtol=0
):
    raise ValueError(
        "PREDICTION VALIDATION FAILED. "
        "Experiment 21 predictions do not match."
    )

print(
    "PASS: Predictions match Experiment 21 "
    "within atol=1e-5, rtol=0."
)

# ------------------------------------------------------------
# 7. Prepare PDP reference sample
# ------------------------------------------------------------

print("\n" + "=" * 75)
print("PREPARING PDP REFERENCE SAMPLE")
print("=" * 75)

# PDP is averaged over development data.
# Independent test data is reserved for prediction validation.
sample_size = min(
    PDP_SAMPLE_SIZE,
    len(development_df)
)

pdp_sample = development_df.sample(
    n=sample_size,
    random_state=SEED
).reset_index(drop=True)

X_background = pd.DataFrame(
    pd.DataFrame(
        pdp_sample[ALL_FEATURES]
    )
)

print("PDP reference records:", len(X_background))
print("Reference source: development_data.csv")
print("Independent test used for PDP averaging: False")

# ------------------------------------------------------------
# 8. PDP prediction function
# ------------------------------------------------------------

def ensemble_mean_probability(raw_dataframe):

    fold_predictions = []

    for fold in range(1, N_FOLDS + 1):

        model = fold_models[fold]
        preprocessor = fold_preprocessors[fold]

        transformed = preprocessor.transform(
            raw_dataframe[ALL_FEATURES]
        )

        transformed = np.asarray(
            transformed,
            dtype=np.float32
        )

        if transformed.shape[1] != model.n_features_in_:
            raise ValueError(
                f"PDP input dimension mismatch in fold {fold}."
            )

        probabilities = model.predict_proba(
            transformed
        )[:, 1]

        if not np.isfinite(probabilities).all():
            raise ValueError(
                f"Non-finite PDP predictions in fold {fold}."
            )

        fold_predictions.append(
            probabilities
        )

        del transformed

    ensemble_predictions = np.mean(
        np.vstack(fold_predictions),
        axis=0
    )

    return ensemble_predictions


# ------------------------------------------------------------
# 9. Calculate numeric PDP
# ------------------------------------------------------------

print("\n" + "=" * 75)
print("CALCULATING NUMERIC PDP")
print("=" * 75)

pdp_rows = []

numeric_grid_info = {}

for feature in NUMERIC_FEATURES:

    print(f"\nFeature: {feature}")

    grid_values = make_numeric_grid(
        X_background[feature],
        n_points=N_NUMERIC_GRID_POINTS
    )

    numeric_grid_info[feature] = [
        float(value) for value in grid_values
    ]

    for grid_index, grid_value in enumerate(grid_values):

        modified_data = X_background.copy()

        modified_data[feature] = grid_value

        probabilities = ensemble_mean_probability(
            modified_data
        )

        mean_probability = float(
            np.mean(probabilities)
        )

        pdp_rows.append({
            "Feature": feature,
            "Feature_Type": "Numeric",
            "Feature_Value": float(grid_value),
            "Category_Label": "",
            "Mean_Predicted_Probability": mean_probability,
            "Reference_Sample_Size": len(modified_data),
            "Grid_Index": grid_index
        })

        print(
            f"  {feature}={grid_value}: "
            f"PDP={mean_probability:.6f}"
        )

        del modified_data
        del probabilities
        gc.collect()

# ------------------------------------------------------------
# 10. Calculate categorical PDP
# ------------------------------------------------------------

print("\n" + "=" * 75)
print("CALCULATING CATEGORICAL PDP")
print("=" * 75)

categorical_grid_info = {}

for feature in CATEGORICAL_FEATURES:

    print(f"\nFeature: {feature}")

    category_counts = (
        development_df[feature]
        .value_counts(dropna=False)
    )

    common_categories = category_counts[
        category_counts >= MIN_CATEGORY_COUNT
    ].index.tolist()

    if not common_categories:
        raise ValueError(
            f"No categories meet minimum count for {feature}."
        )

    categorical_grid_info[feature] = []

    for grid_index, category_value in enumerate(
        common_categories
    ):

        modified_data = X_background.copy()

        modified_data[feature] = category_value

        probabilities = ensemble_mean_probability(
            modified_data
        )

        mean_probability = float(
            np.mean(probabilities)
        )

        category_label = format_category(
            category_value
        )

        categorical_grid_info[feature].append(
            category_label
        )

        pdp_rows.append({
            "Feature": feature,
            "Feature_Type": "Categorical",
            "Feature_Value": category_value,
            "Category_Label": category_label,
            "Mean_Predicted_Probability": mean_probability,
            "Reference_Sample_Size": len(modified_data),
            "Grid_Index": grid_index,
            "Development_Category_Count": int(
                category_counts.loc[category_value]
            )
        })

        print(
            f"  {feature}={category_label}: "
            f"count={category_counts.loc[category_value]}, "
            f"PDP={mean_probability:.6f}"
        )

        del modified_data
        del probabilities
        gc.collect()

# ------------------------------------------------------------
# 11. Save PDP results
# ------------------------------------------------------------

pdp_df = pd.DataFrame(pdp_rows)

pdp_csv_path = os.path.join(
    OUTPUT_DIR,
    "27_pdp_values.csv"
)

pdp_df.to_csv(
    pdp_csv_path,
    index=False
)

print("\nSaved:", pdp_csv_path)

# ------------------------------------------------------------
# 12. Numeric PDP plots
# ------------------------------------------------------------

print("\nGenerating numeric PDP figures...")

for feature in NUMERIC_FEATURES:

    plot_df = pdp_df[
        pdp_df["Feature"] == feature
    ].sort_values("Feature_Value")

    plt.figure(figsize=(9, 6))

    plt.plot(
        plot_df["Feature_Value"],
        plot_df["Mean_Predicted_Probability"],
        marker="o",
        linewidth=2
    )

    plt.xlabel(feature, fontsize=11)
    plt.ylabel(
        "Average predicted probability",
        fontsize=11
    )

    plt.title(
        f"Partial Dependence Plot: {feature}",
        fontsize=14,
        fontweight="bold"
    )

    plt.ylim(bottom=0)

    plt.grid(
        True,
        linestyle="--",
        alpha=0.4
    )

    plt.tight_layout()

    figure_path = os.path.join(
        FIGURE_DIR,
        f"27_pdp_{feature}.png"
    )

    plt.savefig(
        figure_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print("Saved:", figure_path)

# ------------------------------------------------------------
# 13. Categorical PDP plot
# ------------------------------------------------------------

print("\nGenerating categorical PDP figures...")

for feature in CATEGORICAL_FEATURES:

    plot_df = pdp_df[
        pdp_df["Feature"] == feature
    ].copy()

    plot_df = plot_df.sort_values(
        "Grid_Index"
    )

    plt.figure(figsize=(10, 6))

    plt.bar(
        plot_df["Category_Label"],
        plot_df["Mean_Predicted_Probability"]
    )

    plt.xlabel(
        feature,
        fontsize=11
    )

    plt.ylabel(
        "Average predicted probability",
        fontsize=11
    )

    plt.title(
        f"Partial Dependence Plot: {feature}",
        fontsize=14,
        fontweight="bold"
    )

    plt.xticks(rotation=45)

    plt.ylim(bottom=0)

    plt.grid(
        axis="y",
        linestyle="--",
        alpha=0.4
    )

    plt.tight_layout()

    figure_path = os.path.join(
        FIGURE_DIR,
        f"27_pdp_{feature}.png"
    )

    plt.savefig(
        figure_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print("Saved:", figure_path)

# ------------------------------------------------------------
# 14. Save configuration and validation audit
# ------------------------------------------------------------

config = {
    "experiment": "27_Partial_Dependence_Analysis",
    "model": "Baseline XGBoost",
    "folds": N_FOLDS,
    "prediction_method": (
        "Arithmetic mean of predicted probabilities "
        "from 10 fold-specific XGBoost models."
    ),
    "pdp_method": (
        "Brute-force partial dependence using the "
        "mean predicted probability of the 10-fold ensemble."
    ),
    "pdp_reference_data": "development_data.csv",
    "pdp_reference_sample_size": int(len(X_background)),
    "independent_test_data": "independent_test_data.csv",
    "independent_test_used_for_pdp_averaging": False,
    "independent_test_used_for_model_training": False,
    "independent_test_used_for_threshold_tuning": False,
    "prediction_validation": {
        "reference_file": "21_independent_test_predictions.csv",
        "reference_method": "Baseline",
        "reference_model": "XGBoost",
        "alignment_key": ID_COLUMN,
        "tolerance_atol": 1e-5,
        "tolerance_rtol": 0,
        "max_absolute_difference": max_difference,
        "mean_absolute_difference": mean_difference,
        "passed": True
    },
    "numeric_features": NUMERIC_FEATURES,
    "numeric_grid_method": (
        "Observed development values nearest to "
        "equally spaced 5th-95th percentile targets."
    ),
    "numeric_grid_values": numeric_grid_info,
    "categorical_features": CATEGORICAL_FEATURES,
    "categorical_minimum_development_count": MIN_CATEGORY_COUNT,
    "categorical_grid_values": categorical_grid_info,
    "random_seed": SEED
}

config_path = os.path.join(
    OUTPUT_DIR,
    "27_pdp_config.json"
)

with open(config_path, "w") as file:
    json.dump(
        config,
        file,
        indent=4
    )

# ------------------------------------------------------------
# 15. Final summary
# ------------------------------------------------------------

print("\n" + "=" * 75)
print("EXPERIMENT 27 SUMMARY")
print("=" * 75)

print("Model: Baseline XGBoost 10-Fold Ensemble")
print("PDP reference records:", len(X_background))
print("Independent test records:", len(test_df))
print("Prediction validation: PASS")
print("Maximum prediction difference:", max_difference)

print("\nPDP values")
print(
    pdp_df[
        [
            "Feature",
            "Feature_Value",
            "Category_Label",
            "Mean_Predicted_Probability"
        ]
    ].to_string(index=False)
)

print("\nGenerated files")
print(pdp_csv_path)
print(config_path)

print("\nFigures")
for filename in sorted(os.listdir(FIGURE_DIR)):
    print(
        os.path.join(FIGURE_DIR, filename)
    )

print("\nEXPERIMENT 27 COMPLETED.")

# ------------------------------------------------------------
# 16. Cleanup
# ------------------------------------------------------------

del fold_models
del fold_preprocessors
del fold_test_probabilities
del X_test_raw
del X_background

gc.collect()
