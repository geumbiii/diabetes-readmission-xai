
# ============================================================
# Experiment 26: LIME Analysis
# ============================================================

import os
import json
import gc
import warnings

import joblib
import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from lime.lime_tabular import LimeTabularExplainer

warnings.filterwarnings("ignore")


# ------------------------------------------------------------
# 1. Configuration
# ------------------------------------------------------------

SEED = 42
np.random.seed(SEED)

BASE_DIR = "/mmfs1/scratch/geumbi.lee/diabetes_xai"

RESULT_DIR = os.path.join(BASE_DIR, "results")
MODEL_DIR = os.path.join(RESULT_DIR, "models")

DEVELOPMENT_PATH = os.path.join(
    RESULT_DIR, "development_data.csv"
)

TEST_PATH = os.path.join(
    RESULT_DIR, "independent_test_data.csv"
)

THRESHOLD_PATH = os.path.join(
    RESULT_DIR, "14_selected_thresholds.json"
)

OUTPUT_DIR = os.path.join(
    RESULT_DIR, "26_lime"
)

FIGURE_DIR = os.path.join(
    OUTPUT_DIR, "figures"
)

HTML_DIR = os.path.join(
    OUTPUT_DIR, "individual_explanations"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(FIGURE_DIR, exist_ok=True)
os.makedirs(HTML_DIR, exist_ok=True)

N_FOLDS = 10
N_GLOBAL_EXPLANATIONS = 50
N_SAMPLES = 2000
N_FEATURES_TO_SHOW = 18

TARGET = "target_30d"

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

MISSING_CATEGORY = "__LIME_MISSING__"


# ------------------------------------------------------------
# 2. Load datasets
# ------------------------------------------------------------

print("=" * 70)
print("EXPERIMENT 26: LIME ANALYSIS")
print("=" * 70)

print("\nLoading datasets")

# Exactly the same CSV parsing options as Experiment 21.

development_df = pd.read_csv(
    DEVELOPMENT_PATH,
    na_values=["?"],
    keep_default_na=False
)

test_df = pd.read_csv(
    TEST_PATH,
    na_values=["?"],
    keep_default_na=False
)

required_columns = FEATURES + [TARGET, "encounter_id"]

for name, df in [
    ("Development", development_df),
    ("Independent test", test_df)
]:

    missing = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing:
        raise ValueError(
            f"{name} data is missing columns: {missing}"
        )

X_development = development_df[FEATURES].copy()
X_test = test_df[FEATURES].copy()

y_test = (
    pd.to_numeric(
        test_df[TARGET],
        errors="raise"
    )
    .astype(int)
    .to_numpy()
)

if not set(np.unique(y_test)).issubset({0, 1}):
    raise ValueError("Target must contain only 0 and 1.")

if len(np.unique(y_test)) != 2:
    raise ValueError(
        "Independent test data must contain both target classes."
    )

if test_df["encounter_id"].duplicated().any():
    raise ValueError(
        "Duplicate encounter_id values in test data."
    )

print("Development records:", len(X_development))
print("Independent test records:", len(X_test))
print("Positive cases:", int(y_test.sum()))
print("Positive prevalence:", round(y_test.mean(), 4))


# ------------------------------------------------------------
# 3. Load threshold
# ------------------------------------------------------------

with open(THRESHOLD_PATH, "r") as f:
    threshold_config = json.load(f)

THRESHOLD = float(
    threshold_config["final_development_thresholds"]["XGBoost"]
)

if not 0 < THRESHOLD < 1:
    raise ValueError("Invalid XGBoost threshold.")

print("\nDevelopment-selected threshold:", THRESHOLD)


# ------------------------------------------------------------
# 4. Encode categorical features for LIME
# ------------------------------------------------------------

def category_key(value):

    if pd.isna(value):
        return ("__MISSING__",)

    if isinstance(value, np.generic):
        value = value.item()

    return (
        type(value).__name__,
        repr(value)
    )


def category_display(value):

    if value is None:
        return MISSING_CATEGORY

    return str(value)


category_values = {}
category_to_code = {}
code_to_category = {}

for feature in CATEGORICAL_FEATURES:

    development_values = (
        X_development[feature]
        .dropna()
        .drop_duplicates()
        .tolist()
    )

    test_values = (
        X_test[feature]
        .dropna()
        .drop_duplicates()
        .tolist()
    )

    categories = []
    seen_keys = set()

    for value in development_values + test_values:

        key = category_key(value)

        if key not in seen_keys:
            categories.append(value)
            seen_keys.add(key)

    categories.append(None)

    category_values[feature] = categories

    category_to_code[feature] = {
        category_key(value): idx
        for idx, value in enumerate(categories)
    }

    code_to_category[feature] = {
        idx: value
        for idx, value in enumerate(categories)
    }


def encode_dataframe(df):

    encoded = np.zeros(
        (len(df), len(FEATURES)),
        dtype=np.float64
    )

    for j, feature in enumerate(FEATURES):

        if feature in NUMERIC_FEATURES:

            values = pd.to_numeric(
                df[feature],
                errors="raise"
            ).to_numpy(dtype=float)

            if not np.isfinite(values).all():
                raise ValueError(
                    f"Non-finite numeric values in {feature}."
                )

            encoded[:, j] = values

        else:

            mapping = category_to_code[feature]

            codes = []

            for value in df[feature].tolist():

                key = category_key(value)

                if key not in mapping:
                    raise ValueError(
                        f"Unknown category in {feature}: {value!r}"
                    )

                codes.append(mapping[key])

            encoded[:, j] = np.asarray(
                codes,
                dtype=float
            )

    return encoded


def decode_matrix(matrix):

    matrix = np.asarray(matrix)

    if matrix.ndim != 2:
        raise ValueError("Expected a 2D LIME input matrix.")

    if matrix.shape[1] != len(FEATURES):
        raise ValueError("Unexpected number of input features.")

    decoded = pd.DataFrame(
        index=np.arange(matrix.shape[0]),
        columns=FEATURES
    )

    for j, feature in enumerate(FEATURES):

        if feature in NUMERIC_FEATURES:

            decoded[feature] = matrix[:, j].astype(float)

        else:

            reverse_mapping = code_to_category[feature]

            values = []

            for value in matrix[:, j]:

                code = int(
                    np.clip(
                        np.rint(value),
                        0,
                        len(reverse_mapping) - 1
                    )
                )

                category = reverse_mapping[code]

                if category is None:
                    values.append(np.nan)
                else:
                    values.append(category)

            decoded[feature] = values

    return decoded


X_development_encoded = encode_dataframe(
    X_development
)

X_test_encoded = encode_dataframe(
    X_test
)

categorical_indices = [
    FEATURES.index(feature)
    for feature in CATEGORICAL_FEATURES
]

categorical_names = {
    FEATURES.index(feature): [
        category_display(value)
        for value in category_values[feature]
    ]
    for feature in CATEGORICAL_FEATURES
}

print("\nLIME encoding completed.")
print("Development shape:", X_development_encoded.shape)
print("Test shape:", X_test_encoded.shape)


# ------------------------------------------------------------
# 5. Load 10 fold-specific models and preprocessors
# ------------------------------------------------------------

print("\nLoading fold models and preprocessors")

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
            f"Fold {fold} does not support predict_proba."
        )

    fold_models[fold] = model
    fold_preprocessors[fold] = preprocessor

    print(
        f"Fold {fold}: input features = "
        f"{model.n_features_in_}"
    )


# ------------------------------------------------------------
# 6. Ensemble prediction function
# ------------------------------------------------------------

prediction_call_count = 0


def predict_ensemble_proba(encoded_matrix):

    global prediction_call_count

    raw_df = decode_matrix(encoded_matrix)

    fold_probabilities = []

    for fold in range(1, N_FOLDS + 1):

        preprocessor = fold_preprocessors[fold]
        model = fold_models[fold]

        X_transformed = preprocessor.transform(
            raw_df
        )

        X_transformed = np.asarray(
            X_transformed,
            dtype=np.float32
        )

        if X_transformed.shape[1] != model.n_features_in_:
            raise ValueError(
                f"Feature mismatch in fold {fold}: "
                f"{X_transformed.shape[1]} vs "
                f"{model.n_features_in_}"
            )

        probabilities = model.predict_proba(
            X_transformed
        )[:, 1]

        fold_probabilities.append(probabilities)

    ensemble_probabilities = np.mean(
        np.vstack(fold_probabilities),
        axis=0
    )

    prediction_call_count += 1

    return np.column_stack([
        1.0 - ensemble_probabilities,
        ensemble_probabilities
    ])


# ------------------------------------------------------------
# 7. Validate against Experiment 21
# ------------------------------------------------------------

print("\nValidating predictions against Experiment 21")

reference_path = os.path.join(
    RESULT_DIR,
    "21_independent_test_predictions.csv"
)

reference_df = pd.read_csv(reference_path)

reference_xgb = reference_df[
    (reference_df["Method"] == "Baseline")
    & (reference_df["Model"] == "XGBoost")
].copy()

if len(reference_xgb) != len(X_test):
    raise ValueError(
        "Experiment 21 prediction count does not match test data."
    )

if reference_xgb["encounter_id"].duplicated().any():
    raise ValueError(
        "Duplicate encounter IDs in Experiment 21 predictions."
    )

reference_lookup = reference_xgb.set_index(
    "encounter_id"
)["Predicted_Probability"]

validation_reference = (
    test_df["encounter_id"]
    .map(reference_lookup)
    .to_numpy(dtype=float)
)

if not np.isfinite(validation_reference).all():
    raise ValueError(
        "Some test encounter IDs could not be matched."
    )

print("Predicting all independent test records...")

test_probabilities = predict_ensemble_proba(
    X_test_encoded
)[:, 1]

max_prediction_difference = float(
    np.max(
        np.abs(
            test_probabilities - validation_reference
        )
    )
)

mean_prediction_difference = float(
    np.mean(
        np.abs(
            test_probabilities - validation_reference
        )
    )
)

print(
    "Maximum prediction difference:",
    max_prediction_difference
)

print(
    "Mean prediction difference:",
    mean_prediction_difference
)

if not np.allclose(
    test_probabilities,
    validation_reference,
    atol=1e-5,
    rtol=0
):
    raise ValueError(
        "Prediction validation failed. "
        "LIME analysis stopped."
    )

print("Prediction validation passed.")


# ------------------------------------------------------------
# 8. Initialize LIME background data
# ------------------------------------------------------------

print("\nInitializing LIME Tabular Explainer")

rng = np.random.default_rng(SEED)

background_size = min(
    5000,
    len(X_development_encoded)
)

background_indices = rng.choice(
    len(X_development_encoded),
    size=background_size,
    replace=False
)

background_data = X_development_encoded[
    background_indices
].copy()


# ------------------------------------------------------------
# 8A. Identify categories missing from actual background
# ------------------------------------------------------------

synthetic_rows = []

print("\nChecking categorical values missing from LIME background")

for feature in CATEGORICAL_FEATURES:

    feature_index = FEATURES.index(feature)

    # IMPORTANT:
    # Compare test categories against the ACTUAL sampled
    # LIME background, not the full development dataset.

    background_codes = set(
        np.unique(
            background_data[:, feature_index]
        ).astype(int).tolist()
    )

    test_codes = set(
        np.unique(
            X_test_encoded[:, feature_index]
        ).astype(int).tolist()
    )

    missing_codes = sorted(
        test_codes - background_codes
    )

    if missing_codes:

        print(
            f"{feature}: "
            f"{len(missing_codes)} category/categories "
            f"missing from background"
        )

    for code in missing_codes:

        # Use an original development background row as
        # the base for the synthetic support row.

        synthetic_row = background_data[
            len(synthetic_rows) % len(background_data)
        ].copy()

        # Change only the target categorical feature.

        synthetic_row[feature_index] = code

        synthetic_rows.append(
            synthetic_row
        )

        original_value = code_to_category[feature][code]

        print(
            f"  Added LIME support category: "
            f"{feature} = {original_value!r}"
        )


# Append all synthetic support rows.

if synthetic_rows:

    synthetic_rows = np.asarray(
        synthetic_rows,
        dtype=np.float64
    )

    background_data = np.vstack([
        background_data,
        synthetic_rows
    ])

    print(
        "\nSynthetic categorical support rows:",
        len(synthetic_rows)
    )

else:

    synthetic_rows = np.empty(
        (0, len(FEATURES)),
        dtype=np.float64
    )

    print("\nNo additional support rows were required.")


print(
    "Final LIME background size:",
    len(background_data)
)


# ------------------------------------------------------------
# 8B. Verify categorical values are represented
# ------------------------------------------------------------

print("\nVerifying LIME background categories")

for feature in CATEGORICAL_FEATURES:

    feature_index = FEATURES.index(feature)

    background_codes = set(
        np.unique(
            background_data[:, feature_index]
        ).astype(int).tolist()
    )

    test_codes = set(
        np.unique(
            X_test_encoded[:, feature_index]
        ).astype(int).tolist()
    )

    missing_codes = test_codes - background_codes

    if missing_codes:
        raise ValueError(
            f"LIME background still lacks categories "
            f"for {feature}: {missing_codes}"
        )

    print(
        f"{feature}: all test categories represented."
    )


# ------------------------------------------------------------
# 8C. Create explainer
# ------------------------------------------------------------

explainer = LimeTabularExplainer(
    training_data=background_data,
    feature_names=FEATURES,
    categorical_features=categorical_indices,
    categorical_names=categorical_names,
    class_names=[
        "No readmission",
        "Readmission"
    ],
    mode="classification",
    discretize_continuous=True,
    feature_selection="none",
    random_state=SEED
)

print("LIME explainer initialized.")


# ------------------------------------------------------------
# 9. Generate test predictions and classifications
# ------------------------------------------------------------

print("\nPreparing independent test predictions")

test_predictions = (
    test_probabilities >= THRESHOLD
).astype(int)

prediction_df = pd.DataFrame({
    "encounter_id": test_df["encounter_id"].to_numpy(),
    "target_30d": y_test,
    "predicted_probability": test_probabilities,
    "selected_threshold": THRESHOLD,
    "predicted_class": test_predictions
})

prediction_df["case_type"] = np.select(
    [
        (y_test == 1) & (test_predictions == 1),
        (y_test == 0) & (test_predictions == 0),
        (y_test == 0) & (test_predictions == 1),
        (y_test == 1) & (test_predictions == 0)
    ],
    ["TP", "TN", "FP", "FN"],
    default="Unknown"
)

prediction_path = os.path.join(
    OUTPUT_DIR,
    "26_test_predictions.csv"
)

prediction_df.to_csv(
    prediction_path,
    index=False
)

print("\nPrediction distribution")

print(
    prediction_df["case_type"]
    .value_counts()
    .to_string()
)


# ------------------------------------------------------------
# 10. Select global explanation sample
# ------------------------------------------------------------

global_size = min(
    N_GLOBAL_EXPLANATIONS,
    len(X_test)
)

global_indices = rng.choice(
    len(X_test),
    size=global_size,
    replace=False
)

global_indices = sorted(
    global_indices.tolist()
)

print(
    f"\nGlobal explanation sample: {len(global_indices)}"
)


# ------------------------------------------------------------
# 11. Generate local explanations
# ------------------------------------------------------------

global_rows = []
local_rows = []


def explain_instance(
    row_index,
    explanation_type,
    case_type
):

    instance = X_test_encoded[row_index]

    explanation = explainer.explain_instance(
        data_row=instance,
        predict_fn=predict_ensemble_proba,
        labels=(1,),
        num_features=N_FEATURES_TO_SHOW,
        num_samples=N_SAMPLES
    )

    local_weights = explanation.as_map()[1]

    probability = float(
        test_probabilities[row_index]
    )

    record = {
        "encounter_id": test_df.iloc[row_index]["encounter_id"],
        "Explanation_Type": explanation_type,
        "Case_Type": case_type,
        "Actual_Target": int(y_test[row_index]),
        "Predicted_Probability": probability,
        "Predicted_Class": int(test_predictions[row_index]),
        "Threshold": THRESHOLD,
        "LIME_Intercept": float(explanation.intercept[1]),
        "LIME_Local_R2": float(explanation.score),
        "Number_of_Samples": N_SAMPLES
    }

    for feature_index, weight in local_weights:

        local_rows.append({
            **record,
            "Feature": FEATURES[feature_index],
            "Feature_Index": int(feature_index),
            "LIME_Weight": float(weight)
        })

    return explanation, record


# ------------------------------------------------------------
# 11A. Global sample explanations
# ------------------------------------------------------------

for count, row_index in enumerate(
    global_indices,
    start=1
):

    case_type = prediction_df.iloc[
        row_index
    ]["case_type"]

    encounter_id = test_df.iloc[
        row_index
    ]["encounter_id"]

    print(
        f"Global explanation {count}/{len(global_indices)} "
        f"| {case_type} "
        f"| encounter_id={encounter_id}",
        flush=True
    )

    explanation, record = explain_instance(
        row_index,
        "Global_sample",
        case_type
    )

    for feature_index, weight in explanation.as_map()[1]:

        global_rows.append({
            "encounter_id": record["encounter_id"],
            "Case_Type": case_type,
            "Feature": FEATURES[feature_index],
            "Feature_Index": int(feature_index),
            "LIME_Weight": float(weight),
            "Absolute_LIME_Weight": abs(float(weight)),
            "Local_R2": record["LIME_Local_R2"]
        })

    del explanation
    gc.collect()


# ------------------------------------------------------------
# 11B. Select representative TP/TN/FP/FN cases
# ------------------------------------------------------------

representative_indices = {}

for case_type in ["TP", "TN", "FP", "FN"]:

    candidates = prediction_df[
        prediction_df["case_type"] == case_type
    ]

    if candidates.empty:

        print(f"No {case_type} cases. Skipping.")
        continue

    if case_type in ["TP", "FP"]:

        selected_index = candidates[
            "predicted_probability"
        ].idxmax()

    else:

        selected_index = candidates[
            "predicted_probability"
        ].idxmin()

    representative_indices[case_type] = int(
        selected_index
    )


# ------------------------------------------------------------
# 11C. Representative individual explanations
# ------------------------------------------------------------

print("\nGenerating representative explanations")

representative_summary = []

for case_type, row_index in representative_indices.items():

    encounter_id = test_df.iloc[
        row_index
    ]["encounter_id"]

    print(
        f"Explaining {case_type}: "
        f"encounter_id={encounter_id}",
        flush=True
    )

    explanation, record = explain_instance(
        row_index,
        "Representative_case",
        case_type
    )

    representative_summary.append(record)

    html_path = os.path.join(
        HTML_DIR,
        f"26_lime_{case_type}_encounter_{encounter_id}.html"
    )

    with open(
        html_path,
        "w",
        encoding="utf-8"
    ) as f:

        f.write(explanation.as_html())

    local_plot = explanation.as_pyplot_figure(
        label=1
    )

    local_plot.set_size_inches(11, 8)

    local_plot.suptitle(
        f"LIME Explanation - {case_type}\n"
        f"Encounter ID: {encounter_id}",
        fontsize=13
    )

    plt.tight_layout()

    figure_path = os.path.join(
        FIGURE_DIR,
        f"26_lime_{case_type}_encounter_{encounter_id}.png"
    )

    local_plot.savefig(
        figure_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(local_plot)

    del explanation
    gc.collect()


# ------------------------------------------------------------
# 12. Aggregate global LIME importance
# ------------------------------------------------------------

print("\nAggregating global LIME importance")

global_df = pd.DataFrame(global_rows)

if global_df.empty:
    raise ValueError(
        "No global LIME explanations were generated."
    )

global_importance = (
    global_df
    .groupby("Feature")
    .agg(
        Mean_Abs_LIME_Weight=(
            "Absolute_LIME_Weight", "mean"
        ),
        Mean_LIME_Weight=(
            "LIME_Weight", "mean"
        ),
        Positive_Weight_Rate=(
            "LIME_Weight",
            lambda x: float(np.mean(x > 0))
        ),
        Negative_Weight_Rate=(
            "LIME_Weight",
            lambda x: float(np.mean(x < 0))
        ),
        Explanation_Count=(
            "encounter_id", "nunique"
        )
    )
    .reindex(FEATURES)
)

global_importance.index.name = "Feature"

global_importance = global_importance.reset_index()

global_importance = (
    global_importance
    .sort_values(
        "Mean_Abs_LIME_Weight",
        ascending=False
    )
    .reset_index(drop=True)
)

global_importance.insert(
    0,
    "Rank",
    np.arange(1, len(global_importance) + 1)
)

global_importance_path = os.path.join(
    OUTPUT_DIR,
    "26_lime_global_importance_18_features.csv"
)

global_importance.to_csv(
    global_importance_path,
    index=False
)


# ------------------------------------------------------------
# 13. Save local explanation weights
# ------------------------------------------------------------

local_df = pd.DataFrame(local_rows)

local_weights_path = os.path.join(
    OUTPUT_DIR,
    "26_lime_local_explanation_weights.csv"
)

local_df.to_csv(
    local_weights_path,
    index=False
)


# ------------------------------------------------------------
# 14. Save representative case summary
# ------------------------------------------------------------

representative_df = pd.DataFrame(
    representative_summary
)

representative_path = os.path.join(
    OUTPUT_DIR,
    "26_lime_representative_cases.csv"
)

representative_df.to_csv(
    representative_path,
    index=False
)


# ------------------------------------------------------------
# 15. Global importance plot
# ------------------------------------------------------------

plot_df = global_importance.sort_values(
    "Mean_Abs_LIME_Weight",
    ascending=True
)

plt.figure(figsize=(11, 8))

plt.barh(
    plot_df["Feature"],
    plot_df["Mean_Abs_LIME_Weight"]
)

plt.xlabel("Mean Absolute LIME Weight")
plt.ylabel("Original Feature")

plt.title(
    "LIME Global Feature Importance\n"
    "Baseline XGBoost 10-Fold Probability Ensemble"
)

plt.tight_layout()

global_plot_path = os.path.join(
    FIGURE_DIR,
    "26_lime_global_importance.png"
)

plt.savefig(
    global_plot_path,
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# ------------------------------------------------------------
# 16. Save configuration
# ------------------------------------------------------------

config = {

    "experiment": "26_LIME_Analysis",

    "model": "Baseline XGBoost",

    "prediction_method": (
        "Arithmetic mean of predicted probabilities "
        "from 10 fold-specific XGBoost models."
    ),

    "folds": N_FOLDS,

    "original_features": FEATURES,

    "numeric_features": NUMERIC_FEATURES,

    "categorical_features": CATEGORICAL_FEATURES,

    "development_records": int(len(X_development)),

    "independent_test_records": int(len(X_test)),

    "background_sample_size": int(background_size),

    "final_background_size": int(len(background_data)),

    "synthetic_categorical_support_rows": int(
        len(synthetic_rows)
    ),

    "global_explanation_sample_size": int(
        len(global_indices)
    ),

    "local_representative_cases": {
        key: int(
            test_df.iloc[index]["encounter_id"]
        )
        for key, index in representative_indices.items()
    },

    "lime_num_samples": N_SAMPLES,

    "lime_num_features": N_FEATURES_TO_SHOW,

    "threshold": THRESHOLD,

    "threshold_source": (
        "14_selected_thresholds.json - "
        "final_development_thresholds - XGBoost"
    ),

    "threshold_used_for_lime_prediction": False,

    "threshold_used_only_for_case_grouping": True,

    "background_data": "development_data.csv",

    "explanation_data": "independent_test_data.csv",

    "independent_test_used_for_model_training": False,

    "independent_test_used_for_threshold_tuning": False,

    "prediction_validation_max_difference": (
        max_prediction_difference
    ),

    "prediction_validation_mean_difference": (
        mean_prediction_difference
    ),

    "prediction_validation_tolerance": 1e-5,

    "csv_read_options": {
        "na_values": ["?"],
        "keep_default_na": False
    },

    "categorical_encoding": (
        "Integer encoding for LIME with original "
        "categorical values restored before model prediction."
    ),

    "test_category_handling": (
        "Categories present in the independent test set "
        "but absent from the sampled LIME background are "
        "supported by synthetic background rows. "
        "These rows are used only for LIME categorical "
        "perturbation support."
    ),

    "global_importance_method": (
        "Mean absolute local LIME weight across sampled "
        "independent test explanations."
    ),

    "local_explanation_target": (
        "Class 1 - 30-day readmission"
    ),

    "random_seed": SEED
}

config_path = os.path.join(
    OUTPUT_DIR,
    "26_lime_config.json"
)

with open(config_path, "w") as f:

    json.dump(
        config,
        f,
        indent=4
    )


# ------------------------------------------------------------
# 17. Final summary
# ------------------------------------------------------------

print("\n" + "=" * 70)
print("EXPERIMENT 26: LIME ANALYSIS COMPLETED")
print("=" * 70)

print("\nTop 18 original features")

print(
    global_importance.round(6).to_string(
        index=False
    )
)

print("\nRepresentative cases")

if not representative_df.empty:

    print(
        representative_df[
            [
                "Case_Type",
                "encounter_id",
                "Actual_Target",
                "Predicted_Probability",
                "LIME_Local_R2"
            ]
        ]
        .round(4)
        .to_string(index=False)
    )

print("\nSaved files")

for path in [
    prediction_path,
    global_importance_path,
    local_weights_path,
    representative_path,
    config_path,
    global_plot_path
]:

    print(path)

print("\nIndividual HTML explanations:")

for filename in sorted(os.listdir(HTML_DIR)):

    print(
        os.path.join(HTML_DIR, filename)
    )

print("\nFigures:")

for filename in sorted(os.listdir(FIGURE_DIR)):

    print(
        os.path.join(FIGURE_DIR, filename)
    )

print("\nEXPERIMENT 26 COMPLETED.")
