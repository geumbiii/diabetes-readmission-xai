
# ============================================================
# 14. OOF-Based Threshold Optimization
# ============================================================

import os
import json
import numpy as np
import pandas as pd

from sklearn.metrics import (
    precision_recall_curve,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    brier_score_loss
)

# ------------------------------------------------------------
# 1. Configuration
# ------------------------------------------------------------

OOF_PATH = "results/11_oof_predictions.csv"
METRICS_PATH = "results/11_cv_metrics_by_fold.csv"

OUTPUT_DIR = "results"

os.makedirs(OUTPUT_DIR, exist_ok=True)

TARGET_COLUMN = "target_30d"
FOLD_COLUMN = "fold"

MODEL_COLUMNS = {
    "Logistic Regression": "LR_Probability",
    "Random Forest": "RF_Probability",
    "ANN": "ANN_Probability",
    "XGBoost": "XGB_Probability",
    "Hybrid CNN-LSTM": "CNN_LSTM_Probability"
}

DEFAULT_THRESHOLD = 0.50


# ------------------------------------------------------------
# 2. Load and validate OOF data
# ------------------------------------------------------------

if not os.path.exists(OOF_PATH):
    raise FileNotFoundError(OOF_PATH)

if not os.path.exists(METRICS_PATH):
    raise FileNotFoundError(METRICS_PATH)

oof = pd.read_csv(OOF_PATH)
fold_metrics = pd.read_csv(METRICS_PATH)

if oof.empty:
    raise ValueError("OOF prediction file is empty.")

if fold_metrics.empty:
    raise ValueError("Fold metrics file is empty.")

required_columns = [
    "encounter_id",
    "patient_nbr",
    FOLD_COLUMN,
    TARGET_COLUMN,
    *MODEL_COLUMNS.values()
]

missing = [
    col for col in required_columns
    if col not in oof.columns
]

if missing:
    raise ValueError(f"Missing columns: {missing}")

if oof.duplicated("encounter_id").any():
    raise ValueError("Duplicate encounter_id values detected.")

if oof[TARGET_COLUMN].isna().any():
    raise ValueError("Missing target values detected.")

if not set(oof[TARGET_COLUMN].unique()).issubset({0, 1}):
    raise ValueError("Target must contain only 0 and 1.")

if oof[FOLD_COLUMN].nunique() != 10:
    raise RuntimeError(
        "All 10 folds must be completed before threshold optimization."
    )

if fold_metrics["Fold"].nunique() != 10:
    raise RuntimeError(
        "Fold metrics do not contain all 10 folds."
    )

for model_name, column in MODEL_COLUMNS.items():

    oof[column] = pd.to_numeric(
        oof[column],
        errors="coerce"
    )

    if oof[column].isna().any():
        raise ValueError(
            f"Missing or invalid probabilities: {column}"
        )

    if not oof[column].between(0, 1).all():
        raise ValueError(
            f"Probabilities outside [0, 1]: {column}"
        )

print("=" * 65)
print("OOF DATA VALIDATION")
print("=" * 65)

print(f"Records: {len(oof):,}")
print(f"Unique patients: {oof['patient_nbr'].nunique():,}")
print(f"Folds: {oof[FOLD_COLUMN].nunique()}")
print(
    "Positive prevalence:",
    round(oof[TARGET_COLUMN].mean(), 4)
)


# ------------------------------------------------------------
# 3. Evaluation function
# ------------------------------------------------------------

def calculate_metrics(y_true, probabilities, threshold):

    predictions = (
        np.asarray(probabilities) >= threshold
    ).astype(int)

    y_true = np.asarray(y_true).astype(int)

    return {
        "Accuracy": accuracy_score(
            y_true, predictions
        ),
        "Precision": precision_score(
            y_true, predictions,
            zero_division=0
        ),
        "Recall": recall_score(
            y_true, predictions,
            zero_division=0
        ),
        "F1": f1_score(
            y_true, predictions,
            zero_division=0
        ),
        "ROC_AUC": roc_auc_score(
            y_true, probabilities
        ),
        "PR_AUC": average_precision_score(
            y_true, probabilities
        ),
        "Brier_Score": brier_score_loss(
            y_true, probabilities
        )
    }


# ------------------------------------------------------------
# 4. Optimize thresholds
# ------------------------------------------------------------

y_true = oof[TARGET_COLUMN].to_numpy()

threshold_results = []
threshold_config = {}

for model_name, probability_column in MODEL_COLUMNS.items():

    print(f"\nOptimizing: {model_name}")

    probabilities = oof[
        probability_column
    ].to_numpy()

    precisions, recalls, thresholds = (
        precision_recall_curve(
            y_true,
            probabilities
        )
    )

    if len(thresholds) == 0:
        raise ValueError(
            f"No candidate thresholds for {model_name}"
        )

    # precision and recall contain one extra element.
    f1_scores = (
        2 * precisions[:-1] * recalls[:-1]
        / (
            precisions[:-1]
            + recalls[:-1]
            + 1e-12
        )
    )

    best_index = int(np.argmax(f1_scores))
    best_threshold = float(thresholds[best_index])

    threshold_config[model_name] = best_threshold

    # Default threshold evaluation
    default_metrics = calculate_metrics(
        y_true,
        probabilities,
        DEFAULT_THRESHOLD
    )

    # Optimized threshold evaluation
    optimized_metrics = calculate_metrics(
        y_true,
        probabilities,
        best_threshold
    )

    threshold_results.append({
        "Model": model_name,
        "Default_Threshold": DEFAULT_THRESHOLD,
        "Optimized_Threshold": best_threshold,
        "Default_F1": default_metrics["F1"],
        "Optimized_F1": optimized_metrics["F1"],
        "Optimized_Precision": optimized_metrics["Precision"],
        "Optimized_Recall": optimized_metrics["Recall"],
        "Optimized_Accuracy": optimized_metrics["Accuracy"],
        "ROC_AUC": optimized_metrics["ROC_AUC"],
        "PR_AUC": optimized_metrics["PR_AUC"],
        "Brier_Score": optimized_metrics["Brier_Score"]
    })

threshold_df = pd.DataFrame(threshold_results)


# ------------------------------------------------------------
# 5. Save fold-specific diagnostic results
# ------------------------------------------------------------

fold_results = []

for fold in sorted(oof[FOLD_COLUMN].unique()):

    fold_data = oof[
        oof[FOLD_COLUMN] == fold
    ]

    y_fold = fold_data[TARGET_COLUMN].to_numpy()

    for model_name, probability_column in MODEL_COLUMNS.items():

        probabilities = fold_data[
            probability_column
        ].to_numpy()

        threshold = threshold_config[model_name]

        metrics = calculate_metrics(
            y_fold,
            probabilities,
            threshold
        )

        fold_results.append({
            "Fold": int(fold),
            "Model": model_name,
            "Threshold": threshold,
            **metrics
        })

fold_results_df = pd.DataFrame(fold_results)


# ------------------------------------------------------------
# 6. Save outputs
# ------------------------------------------------------------

threshold_df.to_csv(
    f"{OUTPUT_DIR}/14_threshold_optimization.csv",
    index=False
)

fold_results_df.to_csv(
    f"{OUTPUT_DIR}/14_threshold_metrics_by_fold.csv",
    index=False
)

with open(
    f"{OUTPUT_DIR}/14_selected_thresholds.json",
    "w"
) as f:

    json.dump(
        {
            "selection_method": "Maximum F1 on development OOF predictions",
            "default_threshold": DEFAULT_THRESHOLD,
            "thresholds": threshold_config,
            "independent_test_used": False
        },
        f,
        indent=4
    )


# ------------------------------------------------------------
# 7. Display results
# ------------------------------------------------------------

print("\n" + "=" * 65)
print("THRESHOLD OPTIMIZATION RESULTS")
print("=" * 65)

print(
    threshold_df
    .round(4)
    .to_string(index=False)
)

print("\nFold-level diagnostic metrics")
print(
    fold_results_df
    .groupby("Model")[
        ["Precision", "Recall", "F1"]
    ]
    .agg(["mean", "std"])
    .round(4)
)

print("\nSaved files:")

print(" - results/14_threshold_optimization.csv")
print(" - results/14_threshold_metrics_by_fold.csv")
print(" - results/14_selected_thresholds.json")

print("\nStep 14 preparation completed.")
