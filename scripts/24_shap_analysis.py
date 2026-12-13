# ============================================================
# Experiment 24. SHAP Analysis
# ============================================================

import os
import json
import gc
import warnings

import joblib
import numpy as np
import pandas as pd
import shap

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")


# ------------------------------------------------------------
# 1. Reproducibility
# ------------------------------------------------------------

SEED = 42
np.random.seed(SEED)


# ------------------------------------------------------------
# 2. Paths and configuration
# ------------------------------------------------------------

BASE_DIR = "/mmfs1/scratch/geumbi.lee/diabetes_xai"

TEST_PATH = os.path.join(
    BASE_DIR,
    "results/independent_test_data.csv"
)

MODEL_DIR = os.path.join(
    BASE_DIR,
    "results/models"
)

OUTPUT_DIR = os.path.join(
    BASE_DIR,
    "results/24_shap"
)

FIGURE_DIR = os.path.join(
    OUTPUT_DIR,
    "figures"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(FIGURE_DIR, exist_ok=True)

N_FOLDS = 10

# Original 18 predictors
FEATURES = [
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

TARGET = "target_30d"


# ------------------------------------------------------------
# 3. Load independent test data
# ------------------------------------------------------------

print("=" * 70)
print("EXPERIMENT 24: SHAP ANALYSIS")
print("=" * 70)

print("SHAP version:", shap.__version__)
print("NumPy version:", np.__version__)

test_df = pd.read_csv(TEST_PATH)

required_columns = FEATURES + [TARGET]

missing_columns = [
    col for col in required_columns
    if col not in test_df.columns
]

if missing_columns:
    raise ValueError(
        f"Missing columns in independent test data: "
        f"{missing_columns}"
    )

X_test = test_df[FEATURES].copy()
y_test = test_df[TARGET].astype(int).to_numpy()

N_TEST = len(X_test)

print("\nIndependent test data")
print("-" * 50)
print("Shape:", X_test.shape)
print("Positive cases:", int(y_test.sum()))
print("Negative cases:", int((y_test == 0).sum()))
print(
    "Positive prevalence:",
    round(float(y_test.mean()), 4)
)


# ------------------------------------------------------------
# 4. Load all fold models and preprocessors
# ------------------------------------------------------------

fold_models = {}
fold_boosters = {}
fold_preprocessors = {}
fold_feature_names = {}

all_feature_names = set()

print("\nLoading fold models and preprocessors")
print("-" * 50)

for fold in range(1, N_FOLDS + 1):

    model_path = os.path.join(
        MODEL_DIR,
        f"fold_{fold}_xgb.joblib"
    )

    prep_path = os.path.join(
        MODEL_DIR,
        f"fold_{fold}_xgb_preprocessor.joblib"
    )

    if not os.path.exists(model_path):
        raise FileNotFoundError(model_path)

    if not os.path.exists(prep_path):
        raise FileNotFoundError(prep_path)

    model = joblib.load(model_path)
    preprocessor = joblib.load(prep_path)

    names = list(
        preprocessor.get_feature_names_out()
    )

    if len(names) != model.n_features_in_:
        raise ValueError(
            f"Feature count mismatch in fold {fold}: "
            f"preprocessor={len(names)}, "
            f"model={model.n_features_in_}"
        )

    # --------------------------------------------------------
    # Sanitize XGBoost Booster feature names
    # --------------------------------------------------------
    # XGBoost feature names cannot contain:
    # [, ] or <
    #
    # The original transformed feature names may contain
    # these characters.
    #
    # Only Booster metadata is changed.
    # The trained tree structure and learned parameters
    # remain unchanged.
    #
    # IMPORTANT:
    # Do NOT assign to model.feature_names_in_.
    # It is a read-only property in XGBClassifier.
    # --------------------------------------------------------

    booster = model.get_booster()

    safe_feature_names = [
        f"f{i}" for i in range(model.n_features_in_)
    ]

    booster.feature_names = safe_feature_names

    fold_models[fold] = model
    fold_boosters[fold] = booster
    fold_preprocessors[fold] = preprocessor
    fold_feature_names[fold] = names

    all_feature_names.update(names)

    print(
        f"Fold {fold}: "
        f"{len(names)} transformed features loaded"
    )

    print(
        "  Booster feature names sanitized:",
        len(booster.feature_names)
    )


# ------------------------------------------------------------
# 5. Create union of transformed features
# ------------------------------------------------------------

union_features = sorted(all_feature_names)

N_FEATURES = len(union_features)

feature_to_index = {
    name: idx
    for idx, name in enumerate(union_features)
}

print("\nFeature alignment audit")
print("-" * 50)

print("Union feature count:", N_FEATURES)

for fold in range(1, N_FOLDS + 1):

    missing_from_fold = sorted(
        set(union_features)
        - set(fold_feature_names[fold])
    )

    print(
        f"Fold {fold}: "
        f"{len(fold_feature_names[fold])} features, "
        f"{len(missing_from_fold)} absent union features"
    )


# ------------------------------------------------------------
# 6. Calculate and align fold-specific SHAP values
# ------------------------------------------------------------

print("\nCalculating SHAP values")
print("-" * 50)

shap_sum = np.zeros(
    (N_TEST, N_FEATURES),
    dtype=np.float64
)

prediction_sum = np.zeros(
    N_TEST,
    dtype=np.float64
)

for fold in range(1, N_FOLDS + 1):

    print(
        f"\nProcessing Fold {fold}/{N_FOLDS}"
    )

    model = fold_models[fold]
    booster = fold_boosters[fold]
    preprocessor = fold_preprocessors[fold]
    names = fold_feature_names[fold]

    # --------------------------------------------------------
    # Transform independent test data
    # --------------------------------------------------------

    X_transformed = preprocessor.transform(
        X_test
    )

    X_transformed = np.asarray(
        X_transformed,
        dtype=np.float32
    )

    if X_transformed.shape[1] != len(names):
        raise ValueError(
            f"Transformed feature mismatch in fold {fold}: "
            f"matrix={X_transformed.shape[1]}, "
            f"names={len(names)}"
        )

    if X_transformed.shape[1] != model.n_features_in_:
        raise ValueError(
            f"Model input mismatch in fold {fold}"
        )

    # --------------------------------------------------------
    # SHAP TreeExplainer
    # --------------------------------------------------------
    # Pass the sanitized Booster directly instead of the
    # sklearn XGBClassifier wrapper.
    # --------------------------------------------------------

    explainer = shap.TreeExplainer(
        booster
    )

    fold_shap_values = explainer.shap_values(
        X_transformed,
        check_additivity=False
    )

    fold_shap_values = np.asarray(
        fold_shap_values
    )

    # Handle binary-class output if returned as 3D
    if fold_shap_values.ndim == 3:

        if fold_shap_values.shape[-1] == 2:
            fold_shap_values = fold_shap_values[:, :, 1]

        elif fold_shap_values.shape[0] == 2:
            fold_shap_values = fold_shap_values[1]

        else:
            raise ValueError(
                f"Unexpected SHAP output shape in fold {fold}: "
                f"{fold_shap_values.shape}"
            )

    expected_shape = (
        N_TEST,
        len(names)
    )

    if fold_shap_values.shape != expected_shape:
        raise ValueError(
            f"Unexpected SHAP shape in fold {fold}: "
            f"{fold_shap_values.shape}; "
            f"expected {expected_shape}"
        )

    # --------------------------------------------------------
    # Align fold-specific SHAP values to union features
    # --------------------------------------------------------

    aligned_shap = np.zeros(
        (N_TEST, N_FEATURES),
        dtype=np.float64
    )

    for local_idx, feature_name in enumerate(names):

        global_idx = feature_to_index[
            feature_name
        ]

        aligned_shap[:, global_idx] = (
            fold_shap_values[:, local_idx]
        )

    shap_sum += aligned_shap

    # --------------------------------------------------------
    # Fold-level predicted probabilities
    # --------------------------------------------------------

    fold_probabilities = model.predict_proba(
        X_transformed
    )[:, 1]

    prediction_sum += fold_probabilities

    print(
        f"Fold {fold}: "
        f"SHAP shape = {fold_shap_values.shape}"
    )

    print(
        f"Fold {fold}: "
        f"Mean predicted probability = "
        f"{fold_probabilities.mean():.6f}"
    )

    # Release temporary memory
    del explainer
    del fold_shap_values
    del aligned_shap
    del X_transformed
    del fold_probabilities

    gc.collect()


# ------------------------------------------------------------
# 7. Average SHAP values and ensemble probabilities
# ------------------------------------------------------------

mean_shap_values = shap_sum / N_FOLDS

ensemble_probabilities = (
    prediction_sum / N_FOLDS
)

print("\nSHAP averaging completed.")

print(
    "Mean SHAP matrix shape:",
    mean_shap_values.shape
)

print(
    "Ensemble probability shape:",
    ensemble_probabilities.shape
)


# ------------------------------------------------------------
# 8. Save encoded feature-level SHAP values
# ------------------------------------------------------------

print("\nSaving encoded SHAP values")

encoded_shap_df = pd.DataFrame(
    mean_shap_values,
    columns=union_features
)

encoded_shap_df.insert(
    0,
    "target_30d",
    y_test
)

encoded_shap_df.insert(
    0,
    "ensemble_probability",
    ensemble_probabilities
)

encoded_shap_path = os.path.join(
    OUTPUT_DIR,
    "24_mean_shap_values_encoded.csv"
)

encoded_shap_df.to_csv(
    encoded_shap_path,
    index=False
)

print("Saved:", encoded_shap_path)


# ------------------------------------------------------------
# 9. Map encoded features to original variables
# ------------------------------------------------------------

def get_original_feature(encoded_name):

    if encoded_name.startswith("numeric__"):

        original_name = encoded_name.replace(
            "numeric__",
            "",
            1
        )

        if original_name in FEATURES:
            return original_name

    if encoded_name.startswith("categorical__"):

        remaining = encoded_name.replace(
            "categorical__",
            "",
            1
        )

        # Match the original variable prefix
        for feature in FEATURES:

            prefix = feature + "_"

            if remaining.startswith(prefix):
                return feature

    raise ValueError(
        f"Cannot map transformed feature: "
        f"{encoded_name}"
    )


original_feature_map = {
    name: get_original_feature(name)
    for name in union_features
}


# ------------------------------------------------------------
# 10. Aggregate SHAP values by original feature
# ------------------------------------------------------------

print("\nAggregating one-hot features")
print("-" * 50)

grouped_shap = np.zeros(
    (N_TEST, len(FEATURES)),
    dtype=np.float64
)

for j, original_feature in enumerate(FEATURES):

    encoded_columns = [
        name
        for name in union_features
        if original_feature_map[name] == original_feature
    ]

    if not encoded_columns:
        raise ValueError(
            f"No encoded features found for "
            f"{original_feature}"
        )

    column_indices = [
        feature_to_index[name]
        for name in encoded_columns
    ]

    # Sum signed SHAP contributions within each original variable
    grouped_shap[:, j] = mean_shap_values[
        :, column_indices
    ].sum(axis=1)

    print(
        f"{original_feature}: "
        f"{len(encoded_columns)} encoded columns"
    )


# ------------------------------------------------------------
# 11. Calculate global feature importance
# ------------------------------------------------------------

global_importance = []

for j, original_feature in enumerate(FEATURES):

    values = grouped_shap[:, j]

    global_importance.append({

        "Feature": original_feature,

        "Mean_Abs_Grouped_SHAP": float(
            np.mean(np.abs(values))
        ),

        "Mean_Grouped_SHAP": float(
            np.mean(values)
        ),

        "Positive_SHAP_Rate": float(
            np.mean(values > 0)
        ),

        "Negative_SHAP_Rate": float(
            np.mean(values < 0)
        )
    })

global_importance_df = pd.DataFrame(
    global_importance
).sort_values(
    "Mean_Abs_Grouped_SHAP",
    ascending=False
).reset_index(drop=True)

global_importance_df.insert(
    0,
    "Rank",
    np.arange(1, len(FEATURES) + 1)
)

global_importance_path = os.path.join(
    OUTPUT_DIR,
    "24_shap_global_importance_18_features.csv"
)

global_importance_df.to_csv(
    global_importance_path,
    index=False
)

print(
    "Saved:",
    global_importance_path
)


# ------------------------------------------------------------
# 12. Save grouped local SHAP values
# ------------------------------------------------------------

grouped_shap_df = pd.DataFrame(
    grouped_shap,
    columns=FEATURES
)

grouped_shap_df.insert(
    0,
    "target_30d",
    y_test
)

grouped_shap_df.insert(
    0,
    "ensemble_probability",
    ensemble_probabilities
)

grouped_local_path = os.path.join(
    OUTPUT_DIR,
    "24_shap_grouped_local_values.csv"
)

grouped_shap_df.to_csv(
    grouped_local_path,
    index=False
)

print(
    "Saved:",
    grouped_local_path
)


# ------------------------------------------------------------
# 13. Global SHAP bar plot (18 original features)
# ------------------------------------------------------------

print("\nGenerating global SHAP plot")

plot_df = global_importance_df.sort_values(
    "Mean_Abs_Grouped_SHAP",
    ascending=True
)

plt.figure(figsize=(11, 8))

plt.barh(
    plot_df["Feature"],
    plot_df["Mean_Abs_Grouped_SHAP"]
)

plt.xlabel(
    "Mean Absolute Grouped SHAP Value"
)

plt.ylabel(
    "Original Feature"
)

plt.title(
    "SHAP Global Feature Importance\n"
    "Baseline XGBoost 10-Fold Models"
)

plt.tight_layout()

global_plot_path = os.path.join(
    FIGURE_DIR,
    "24_shap_global_importance.png"
)

plt.savefig(
    global_plot_path,
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print("Saved:", global_plot_path)


# ------------------------------------------------------------
# 14. SHAP summary plot (encoded features)
#
# The plot uses the first fold's transformed feature matrix.
# SHAP values are fold-averaged and aligned to the same
# feature columns. Features absent from fold 1 are not
# displayed in this plot.
# ------------------------------------------------------------

print("\nGenerating encoded SHAP summary plot")

reference_names = fold_feature_names[1]

reference_indices = [
    feature_to_index[name]
    for name in reference_names
]

X_reference = fold_preprocessors[1].transform(
    X_test
)

X_reference = np.asarray(
    X_reference,
    dtype=np.float32
)

X_reference_df = pd.DataFrame(
    X_reference,
    columns=reference_names
)

reference_shap = mean_shap_values[
    :, reference_indices
]

plt.figure()

shap.summary_plot(
    reference_shap,
    X_reference_df,
    feature_names=reference_names,
    show=False,
    max_display=20
)

plt.tight_layout()

encoded_summary_path = os.path.join(
    FIGURE_DIR,
    "24_shap_summary_encoded_top20.png"
)

plt.savefig(
    encoded_summary_path,
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print("Saved:", encoded_summary_path)


# ------------------------------------------------------------
# 15. Grouped local SHAP summary plot
# ------------------------------------------------------------

print("\nGenerating grouped SHAP summary plot")

plt.figure()

shap.summary_plot(
    grouped_shap,
    X_test,
    feature_names=FEATURES,
    show=False,
    max_display=18
)

plt.tight_layout()

grouped_summary_path = os.path.join(
    FIGURE_DIR,
    "24_shap_summary_original_18_features.png"
)

plt.savefig(
    grouped_summary_path,
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print("Saved:", grouped_summary_path)


# ------------------------------------------------------------
# 16. Save experiment configuration and audit
# ------------------------------------------------------------

config = {

    "experiment": "24_SHAP_Analysis",

    "model": "Baseline XGBoost",

    "folds": N_FOLDS,

    "test_encounters": N_TEST,

    "test_positive_cases": int(y_test.sum()),

    "test_negative_cases": int(
        (y_test == 0).sum()
    ),

    "union_encoded_features": N_FEATURES,

    "original_features": len(FEATURES),

    "shap_output": "raw_margin_log_odds",

    "fold_shap_aggregation": "arithmetic_mean",

    "missing_fold_features": "zero_alignment",

    "global_importance_method": (
        "mean_absolute_grouped_signed_shap"
    ),

    "booster_feature_names_sanitized": True,

    "booster_feature_name_format": "f0, f1, f2, ...",

    "independent_test_used_for_training": False,

    "independent_test_used_for_threshold_tuning": False,

    "shap_version": shap.__version__,

    "numpy_version": np.__version__
}

config_path = os.path.join(
    OUTPUT_DIR,
    "24_shap_config.json"
)

with open(config_path, "w") as f:

    json.dump(
        config,
        f,
        indent=4
    )

print("Saved:", config_path)


# ------------------------------------------------------------
# 17. Final results
# ------------------------------------------------------------

print("\n" + "=" * 70)
print("TOP 18 ORIGINAL FEATURES")
print("=" * 70)

print(
    global_importance_df.round(6).to_string(
        index=False
    )
)

print("\nEnsemble probability summary")

print(
    pd.Series(
        ensemble_probabilities
    ).describe()
)

print("\nGenerated files")
print("-" * 50)

print(encoded_shap_path)
print(global_importance_path)
print(grouped_local_path)
print(config_path)

print("\nFigures")
print("-" * 50)

for filename in sorted(os.listdir(FIGURE_DIR)):

    print(
        os.path.join(FIGURE_DIR, filename)
    )

print("\nEXPERIMENT 24 COMPLETED.")
