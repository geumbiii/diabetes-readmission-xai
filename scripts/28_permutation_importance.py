
# ============================================================
# Experiment 28: Permutation Feature Importance
# Baseline XGBoost 10-Fold Ensemble
# ============================================================

import os
import json
import warnings
import gc

import numpy as np
import pandas as pd
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    brier_score_loss
)

warnings.filterwarnings("ignore")

# ------------------------------------------------------------
# 1. Configuration
# ------------------------------------------------------------

SEED = 42
N_FOLDS = 10
N_REPEATS = 10

ROOT_DIR = "/mmfs1/scratch/geumbi.lee/diabetes_xai"
RESULT_DIR = os.path.join(ROOT_DIR, "results")
MODEL_DIR = os.path.join(RESULT_DIR, "models")

TEST_PATH = os.path.join(
    RESULT_DIR, "independent_test_data.csv"
)

REFERENCE_PATH = os.path.join(
    RESULT_DIR, "21_independent_test_predictions.csv"
)

THRESHOLD_PATH = os.path.join(
    RESULT_DIR, "14_selected_thresholds.json"
)

OUTPUT_DIR = os.path.join(
    RESULT_DIR, "28_permutation_importance"
)

FIGURE_DIR = os.path.join(OUTPUT_DIR, "figures")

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

TARGET = "target_30d"
ID_COLUMN = "encounter_id"

os.makedirs(FIGURE_DIR, exist_ok=True)


# ------------------------------------------------------------
# 2. Data loading
# ------------------------------------------------------------

def load_data():

    print("\nLoading independent test data...", flush=True)

    if not os.path.exists(TEST_PATH):
        raise FileNotFoundError(TEST_PATH)

    if not os.path.exists(REFERENCE_PATH):
        raise FileNotFoundError(REFERENCE_PATH)

    test_df = pd.read_csv(
        TEST_PATH,
        na_values=["?"],
        keep_default_na=False
    )

    required_columns = (
        FEATURES + [TARGET, ID_COLUMN]
    )

    missing = set(required_columns) - set(test_df.columns)

    if missing:
        raise ValueError(
            f"Missing test columns: {sorted(missing)}"
        )

    if test_df[ID_COLUMN].duplicated().any():
        raise ValueError(
            "Duplicate encounter_id in independent test data."
        )

    X_test = test_df[FEATURES].copy()

    y_test = pd.to_numeric(
        test_df[TARGET],
        errors="raise"
    ).to_numpy(dtype=int)

    if not set(np.unique(y_test)).issubset({0, 1}):
        raise ValueError("Target must contain only 0 and 1.")

    if len(np.unique(y_test)) != 2:
        raise ValueError(
            "Both target classes must be present."
        )

    print("Test records:", f"{len(test_df):,}")
    print("Positive records:", f"{y_test.sum():,}")
    print("Positive prevalence:", round(y_test.mean(), 4))

    return test_df, X_test, y_test


# ------------------------------------------------------------
# 3. Load development-selected threshold
# ------------------------------------------------------------

def load_threshold():

    if not os.path.exists(THRESHOLD_PATH):
        raise FileNotFoundError(THRESHOLD_PATH)

    with open(THRESHOLD_PATH, "r") as f:
        config = json.load(f)

    thresholds = config["final_development_thresholds"]

    if "XGBoost" not in thresholds:
        raise KeyError(
            "XGBoost threshold missing from threshold file."
        )

    threshold = float(thresholds["XGBoost"])

    if not 0 < threshold < 1:
        raise ValueError(
            f"Invalid threshold: {threshold}"
        )

    return threshold


# ------------------------------------------------------------
# 4. Load 10-fold ensemble
# ------------------------------------------------------------

def load_models():

    models = []

    print("\nLoading 10-fold XGBoost models...", flush=True)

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

        models.append({
            "fold": fold,
            "model": model,
            "preprocessor": preprocessor
        })

        print(f"  Loaded fold {fold}", flush=True)

    return models


# ------------------------------------------------------------
# 5. Ensemble prediction
# ------------------------------------------------------------

def predict_ensemble(X_raw, models):

    fold_probabilities = []

    for item in models:

        preprocessor = item["preprocessor"]
        model = item["model"]

        X_transformed = np.asarray(
            preprocessor.transform(X_raw),
            dtype=np.float32
        )

        probabilities = model.predict_proba(
            X_transformed
        )[:, 1]

        if not np.isfinite(probabilities).all():
            raise ValueError(
                f"Non-finite predictions in fold {item['fold']}"
            )

        fold_probabilities.append(probabilities)

    ensemble_probabilities = np.mean(
        np.vstack(fold_probabilities),
        axis=0
    )

    if (
        np.min(ensemble_probabilities) < 0
        or np.max(ensemble_probabilities) > 1
    ):
        raise ValueError(
            "Ensemble probabilities outside [0, 1]."
        )

    return ensemble_probabilities


# ------------------------------------------------------------
# 6. Validate against Experiment 21
# ------------------------------------------------------------

def validate_predictions(test_df, probabilities):

    print("\nPrediction validation", flush=True)

    reference_df = pd.read_csv(REFERENCE_PATH)

    required = [
        ID_COLUMN,
        TARGET,
        "Method",
        "Model",
        "Predicted_Probability"
    ]

    missing = set(required) - set(reference_df.columns)

    if missing:
        raise ValueError(
            f"Missing reference columns: {sorted(missing)}"
        )

    reference_df = reference_df[
        (reference_df["Method"] == "Baseline")
        & (reference_df["Model"] == "XGBoost")
    ].copy()

    if reference_df.empty:
        raise ValueError(
            "Experiment 21 Baseline XGBoost reference not found."
        )

    if reference_df[ID_COLUMN].duplicated().any():
        raise ValueError(
            "Duplicate encounter_id in reference predictions."
        )

    aligned = test_df[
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

    if not (aligned["_merge"] == "both").all():
        raise ValueError(
            "Some test encounter IDs are missing from reference."
        )

    if not np.array_equal(
        aligned[f"{TARGET}_test"].to_numpy(),
        aligned[f"{TARGET}_reference"].to_numpy()
    ):
        raise ValueError(
            "Target mismatch between test and reference data."
        )

    reference_probabilities = aligned[
        "Predicted_Probability"
    ].to_numpy(dtype=float)

    if not np.isfinite(reference_probabilities).all():
        raise ValueError(
            "Non-finite reference predictions."
        )

    differences = np.abs(
        probabilities - reference_probabilities
    )

    max_difference = float(np.max(differences))
    mean_difference = float(np.mean(differences))

    passed = np.allclose(
        probabilities,
        reference_probabilities,
        atol=1e-5,
        rtol=0
    )

    print("Maximum absolute difference:", max_difference)
    print("Mean absolute difference:", mean_difference)
    print("Prediction validation:", "PASS" if passed else "FAIL")

    if not passed:
        raise ValueError(
            "Experiment 21 prediction validation failed."
        )

    return {
        "reference_file": "21_independent_test_predictions.csv",
        "reference_method": "Baseline",
        "reference_model": "XGBoost",
        "alignment_key": ID_COLUMN,
        "tolerance_atol": 1e-5,
        "tolerance_rtol": 0,
        "max_absolute_difference": max_difference,
        "mean_absolute_difference": mean_difference,
        "passed": True
    }


# ------------------------------------------------------------
# 7. Evaluation metrics
# ------------------------------------------------------------

def calculate_metrics(y_true, probabilities, threshold):

    predictions = (
        probabilities >= threshold
    ).astype(int)

    return {
        "Accuracy": float(
            accuracy_score(y_true, predictions)
        ),
        "Precision": float(
            precision_score(
                y_true, predictions,
                zero_division=0
            )
        ),
        "Recall": float(
            recall_score(
                y_true, predictions,
                zero_division=0
            )
        ),
        "F1": float(
            f1_score(
                y_true, predictions,
                zero_division=0
            )
        ),
        "ROC_AUC": float(
            roc_auc_score(y_true, probabilities)
        ),
        "PR_AUC": float(
            average_precision_score(y_true, probabilities)
        ),
        "Brier_Score": float(
            brier_score_loss(y_true, probabilities)
        )
    }


# ------------------------------------------------------------
# 8. Permutation Feature Importance
# ------------------------------------------------------------

def run_permutation_importance(
    X_test,
    y_test,
    baseline_probabilities,
    threshold,
    models
):

    baseline_metrics = calculate_metrics(
        y_test,
        baseline_probabilities,
        threshold
    )

    print("\nBaseline metrics", flush=True)

    for metric, value in baseline_metrics.items():
        print(f"  {metric}: {value:.6f}", flush=True)

    results = []

    rng = np.random.default_rng(SEED)

    total = len(FEATURES) * N_REPEATS
    current = 0

    for feature in FEATURES:

        print(
            f"\nPermuting feature: {feature}",
            flush=True
        )

        for repeat in range(1, N_REPEATS + 1):

            current += 1

            X_permuted = X_test.copy()

            permutation_indices = rng.permutation(
                len(X_permuted)
            )

            original_values = (
                X_permuted[feature].to_numpy(copy=True)
            )

            X_permuted[feature] = (
                original_values[permutation_indices]
            )

            permuted_probabilities = predict_ensemble(
                X_permuted,
                models
            )

            permuted_metrics = calculate_metrics(
                y_test,
                permuted_probabilities,
                threshold
            )

            row = {
                "Feature": feature,
                "Repeat": repeat,
                "Baseline_PR_AUC": baseline_metrics["PR_AUC"],
                "Permuted_PR_AUC": permuted_metrics["PR_AUC"],
                "PR_AUC_Drop": (
                    baseline_metrics["PR_AUC"]
                    - permuted_metrics["PR_AUC"]
                ),
                "Baseline_ROC_AUC": baseline_metrics["ROC_AUC"],
                "Permuted_ROC_AUC": permuted_metrics["ROC_AUC"],
                "ROC_AUC_Drop": (
                    baseline_metrics["ROC_AUC"]
                    - permuted_metrics["ROC_AUC"]
                ),
                "Baseline_Brier_Score": baseline_metrics["Brier_Score"],
                "Permuted_Brier_Score": permuted_metrics["Brier_Score"],
                "Brier_Score_Increase": (
                    permuted_metrics["Brier_Score"]
                    - baseline_metrics["Brier_Score"]
                )
            }

            for metric in [
                "Accuracy",
                "Precision",
                "Recall",
                "F1"
            ]:

                row[f"Baseline_{metric}"] = (
                    baseline_metrics[metric]
                )

                row[f"Permuted_{metric}"] = (
                    permuted_metrics[metric]
                )

                row[f"{metric}_Drop"] = (
                    baseline_metrics[metric]
                    - permuted_metrics[metric]
                )

            results.append(row)

            print(
                f"  Repeat {repeat}/{N_REPEATS} | "
                f"PR-AUC drop: {row['PR_AUC_Drop']:.6f} | "
                f"Progress: {current}/{total}",
                flush=True
            )

            del X_permuted
            del permuted_probabilities
            gc.collect()

    return baseline_metrics, pd.DataFrame(results)


# ------------------------------------------------------------
# 9. Summarize importance
# ------------------------------------------------------------

def summarize_importance(results_df):

    summary = (
        results_df
        .groupby("Feature")
        .agg(
            Mean_PR_AUC_Drop=("PR_AUC_Drop", "mean"),
            Std_PR_AUC_Drop=("PR_AUC_Drop", "std"),
            Mean_ROC_AUC_Drop=("ROC_AUC_Drop", "mean"),
            Std_ROC_AUC_Drop=("ROC_AUC_Drop", "std"),
            Mean_Brier_Score_Increase=(
                "Brier_Score_Increase", "mean"
            ),
            Std_Brier_Score_Increase=(
                "Brier_Score_Increase", "std"
            ),
            Mean_Accuracy_Drop=("Accuracy_Drop", "mean"),
            Mean_Precision_Drop=("Precision_Drop", "mean"),
            Mean_Recall_Drop=("Recall_Drop", "mean"),
            Mean_F1_Drop=("F1_Drop", "mean")
        )
        .reset_index()
    )

    summary = summary.sort_values(
        "Mean_PR_AUC_Drop",
        ascending=False
    ).reset_index(drop=True)

    summary.insert(
        0,
        "Importance_Rank",
        np.arange(1, len(summary) + 1)
    )

    return summary


# ------------------------------------------------------------
# 10. Plot feature importance
# ------------------------------------------------------------

def plot_importance(summary):

    plot_df = summary.sort_values(
        "Mean_PR_AUC_Drop",
        ascending=True
    )

    plt.figure(figsize=(10, 8))

    plt.barh(
        plot_df["Feature"],
        plot_df["Mean_PR_AUC_Drop"],
        xerr=plot_df["Std_PR_AUC_Drop"],
        capsize=3
    )

    plt.axvline(
        x=0,
        linestyle="--",
        linewidth=1
    )

    plt.xlabel("Mean Decrease in PR-AUC")
    plt.ylabel("Feature")

    plt.title(
        "Permutation Feature Importance\n"
        "Baseline XGBoost 10-Fold Ensemble"
    )

    plt.tight_layout()

    figure_path = os.path.join(
        FIGURE_DIR,
        "28_permutation_importance_pr_auc.png"
    )

    plt.savefig(
        figure_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print("\nFigure saved:", figure_path)


# ------------------------------------------------------------
# 11. Main
# ------------------------------------------------------------

def main():

    print("=" * 65)
    print("EXPERIMENT 28: PERMUTATION FEATURE IMPORTANCE")
    print("=" * 65)

    print("Folds:", N_FOLDS)
    print("Repeats per feature:", N_REPEATS)
    print("Features:", len(FEATURES))

    test_df, X_test, y_test = load_data()

    threshold = load_threshold()

    print(
        "\nDevelopment-selected threshold:",
        f"{threshold:.8f}"
    )

    models = load_models()

    print("\nCalculating original ensemble predictions...")

    baseline_probabilities = predict_ensemble(
        X_test,
        models
    )

    validation = validate_predictions(
        test_df,
        baseline_probabilities
    )

    baseline_metrics, results_df = (
        run_permutation_importance(
            X_test,
            y_test,
            baseline_probabilities,
            threshold,
            models
        )
    )

    summary = summarize_importance(results_df)

    # Save detailed results
    detail_path = os.path.join(
        OUTPUT_DIR,
        "28_permutation_importance_detailed.csv"
    )

    results_df.to_csv(
        detail_path,
        index=False
    )

    # Save summary
    summary_path = os.path.join(
        OUTPUT_DIR,
        "28_permutation_importance_summary.csv"
    )

    summary.to_csv(
        summary_path,
        index=False
    )

    # Save baseline metrics
    baseline_path = os.path.join(
        OUTPUT_DIR,
        "28_baseline_metrics.json"
    )

    with open(baseline_path, "w") as f:
        json.dump(
            baseline_metrics,
            f,
            indent=4
        )

    # Save configuration
    config = {
        "experiment": "28_Permutation_Feature_Importance",
        "model": "Baseline XGBoost",
        "folds": N_FOLDS,
        "prediction_method": (
            "Arithmetic mean of predicted probabilities "
            "from 10 fold-specific XGBoost models."
        ),
        "evaluation_data": "independent_test_data.csv",
        "feature_count": len(FEATURES),
        "features": FEATURES,
        "permutations_per_feature": N_REPEATS,
        "random_seed": SEED,
        "primary_importance_metric": "PR_AUC_Drop",
        "secondary_metrics": [
            "ROC_AUC_Drop",
            "Brier_Score_Increase",
            "Accuracy_Drop",
            "Precision_Drop",
            "Recall_Drop",
            "F1_Drop"
        ],
        "threshold": threshold,
        "threshold_source": "14_selected_thresholds.json",
        "baseline_metrics": baseline_metrics,
        "prediction_validation": validation,
        "interpretation": (
            "Positive PR-AUC drop indicates that permutation "
            "reduced model performance. Negative values indicate "
            "that performance improved after permutation."
        ),
        "caveats": [
            "Permutation importance measures model reliance, "
            "not causal effects.",
            "Correlated features may share or mask importance.",
            "Importance estimates are based on the independent "
            "test set and are intended for post-hoc explanation, "
            "not feature selection or model tuning."
        ]
    }

    config_path = os.path.join(
        OUTPUT_DIR,
        "28_permutation_importance_config.json"
    )

    with open(config_path, "w") as f:
        json.dump(
            config,
            f,
            indent=4
        )

    plot_importance(summary)

    print("\n" + "=" * 65)
    print("TOP 10 FEATURES BY PR-AUC DROP")
    print("=" * 65)

    print(
        summary[
            [
                "Importance_Rank",
                "Feature",
                "Mean_PR_AUC_Drop",
                "Std_PR_AUC_Drop"
            ]
        ].head(10).to_string(index=False)
    )

    print("\nOutput files:")
    print(detail_path)
    print(summary_path)
    print(baseline_path)
    print(config_path)

    print("\nEXPERIMENT 28 COMPLETED.")


if __name__ == "__main__":
    main()
