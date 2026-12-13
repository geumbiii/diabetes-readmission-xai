# ============================================================
# 19. SMOTE Validation-based Threshold Optimization
# ============================================================

import os
import json
import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    brier_score_loss,
    precision_recall_curve,
)

RESULTS_DIR = "results"
INPUT_PATH = os.path.join(
    RESULTS_DIR, "18_smote_oof_predictions.csv"
)

MODEL_COLUMNS = {
    "Logistic Regression": "LR_Probability",
    "Random Forest": "RF_Probability",
    "ANN": "ANN_Probability",
    "XGBoost": "XGB_Probability",
    "Hybrid CNN-LSTM": "CNN_LSTM_Probability",
}


def find_column(df, candidates, description):
    for col in candidates:
        if col in df.columns:
            return col
    raise KeyError(
        f"Cannot find {description}. "
        f"Available columns: {df.columns.tolist()}"
    )


def optimize_threshold(y_true, probabilities):
    precision, recall, thresholds = precision_recall_curve(
        y_true, probabilities
    )

    if len(thresholds) == 0:
        return 0.5, 0.0

    f1_values = (
        2 * precision[:-1] * recall[:-1]
        / (precision[:-1] + recall[:-1] + 1e-12)
    )

    best_idx = int(np.nanargmax(f1_values))

    return (
        float(thresholds[best_idx]),
        float(f1_values[best_idx])
    )


def calculate_metrics(y_true, probabilities, threshold):
    predictions = (probabilities >= threshold).astype(int)

    return {
        "Accuracy": accuracy_score(y_true, predictions),
        "Precision": precision_score(
            y_true, predictions, zero_division=0
        ),
        "Recall": recall_score(
            y_true, predictions, zero_division=0
        ),
        "F1": f1_score(
            y_true, predictions, zero_division=0
        ),
        "ROC_AUC": roc_auc_score(y_true, probabilities),
        "PR_AUC": average_precision_score(
            y_true, probabilities
        ),
        "Brier_Score": brier_score_loss(
            y_true, probabilities
        ),
    }


# ------------------------------------------------------------
# Load OOF predictions
# ------------------------------------------------------------

if not os.path.exists(INPUT_PATH):
    raise FileNotFoundError(INPUT_PATH)

df = pd.read_csv(INPUT_PATH)

target_col = find_column(
    df, ["target_30d", "Target", "target", "y_true"], "target"
)

fold_col = find_column(
    df, ["fold", "Fold", "fold_id", "Fold_ID"], "fold"
)

df[target_col] = df[target_col].astype(int)
df[fold_col] = df[fold_col].astype(int)

if not set(df[target_col].unique()).issubset({0, 1}):
    raise ValueError("Target must contain only 0 and 1.")

for model, col in MODEL_COLUMNS.items():
    if col not in df.columns:
        raise KeyError(f"Missing column: {col}")

    df[col] = pd.to_numeric(df[col], errors="raise")

    if df[col].isna().any():
        raise ValueError(f"Missing predictions in {col}")

    if not df[col].between(0, 1).all():
        raise ValueError(f"Invalid probabilities in {col}")

folds = sorted(df[fold_col].unique())

print("=" * 65)
print("EXPERIMENT 19 — SMOTE THRESHOLD OPTIMIZATION")
print("=" * 65)
print(f"Records: {len(df):,}")
print(f"Folds: {folds}")
print(f"Positive prevalence: {df[target_col].mean():.4f}")
print("Independent test data: NOT USED")


# ------------------------------------------------------------
# Cross-fitted threshold optimization
# ------------------------------------------------------------

threshold_rows = []
fold_metric_rows = []
crossfit_parts = []
full_dev_thresholds = {}

for model_name, probability_col in MODEL_COLUMNS.items():

    print(f"\nProcessing {model_name}")

    model_predictions = df[
        [target_col, fold_col, probability_col]
    ].copy()

    model_predictions["Model"] = model_name
    model_predictions["Selected_Threshold"] = np.nan
    model_predictions["Prediction"] = 0

    for heldout_fold in folds:

        train_mask = df[fold_col] != heldout_fold
        test_mask = df[fold_col] == heldout_fold

        y_train = df.loc[train_mask, target_col].to_numpy()
        p_train = df.loc[
            train_mask, probability_col
        ].to_numpy()

        y_test = df.loc[test_mask, target_col].to_numpy()
        p_test = df.loc[
            test_mask, probability_col
        ].to_numpy()

        threshold, selection_f1 = optimize_threshold(
            y_train, p_train
        )

        predictions = (p_test >= threshold).astype(int)

        model_predictions.loc[
            test_mask, "Selected_Threshold"
        ] = threshold

        model_predictions.loc[
            test_mask, "Prediction"
        ] = predictions

        metrics = calculate_metrics(
            y_test, p_test, threshold
        )

        fold_metric_rows.append({
            "Model": model_name,
            "Fold": int(heldout_fold),
            "Selected_Threshold": threshold,
            "Threshold_Selection_F1": selection_f1,
            "N": len(y_test),
            "Positive_Count": int(y_test.sum()),
            **metrics
        })

        threshold_rows.append({
            "Model": model_name,
            "Heldout_Fold": int(heldout_fold),
            "Best_Threshold": threshold,
            "Threshold_Selection_F1": selection_f1
        })

    crossfit_parts.append(model_predictions)

    # Final development-wide threshold.
    # This threshold can later be applied to independent test predictions.
    full_threshold, full_f1 = optimize_threshold(
        df[target_col].to_numpy(),
        df[probability_col].to_numpy()
    )

    full_dev_thresholds[model_name] = full_threshold

    print(
        f"Full development threshold: {full_threshold:.4f} "
        f"(OOF F1: {full_f1:.4f})"
    )


# ------------------------------------------------------------
# Overall cross-fitted metrics
# ------------------------------------------------------------

crossfit_df = pd.concat(
    crossfit_parts, ignore_index=True
)

threshold_df = pd.DataFrame(threshold_rows)
fold_metrics_df = pd.DataFrame(fold_metric_rows)

overall_rows = []

for model_name, probability_col in MODEL_COLUMNS.items():

    model_data = crossfit_df[
        crossfit_df["Model"] == model_name
    ]

    y_true = model_data[target_col].to_numpy()
    probabilities = model_data[probability_col].to_numpy()
    predictions = model_data["Prediction"].to_numpy()

    overall_rows.append({
        "Model": model_name,
        "Accuracy": accuracy_score(y_true, predictions),
        "Precision": precision_score(
            y_true, predictions, zero_division=0
        ),
        "Recall": recall_score(
            y_true, predictions, zero_division=0
        ),
        "F1": f1_score(
            y_true, predictions, zero_division=0
        ),
        "ROC_AUC": roc_auc_score(y_true, probabilities),
        "PR_AUC": average_precision_score(
            y_true, probabilities
        ),
        "Brier_Score": brier_score_loss(
            y_true, probabilities
        ),
        "N": len(y_true),
        "Positive_Count": int(y_true.sum())
    })

overall_df = pd.DataFrame(overall_rows).sort_values(
    "F1", ascending=False
).reset_index(drop=True)


# ------------------------------------------------------------
# Save outputs
# ------------------------------------------------------------

outputs = {
    "19_smote_threshold_optimization.csv": threshold_df,
    "19_smote_cross_fitted_predictions.csv": crossfit_df,
    "19_smote_threshold_metrics_by_fold.csv": fold_metrics_df,
    "19_smote_threshold_overall_metrics.csv": overall_df,
}

for filename, output_df in outputs.items():
    output_df.to_csv(
        os.path.join(RESULTS_DIR, filename),
        index=False
    )

with open(
    os.path.join(
        RESULTS_DIR, "19_smote_selected_thresholds.json"
    ),
    "w"
) as f:
    json.dump({
        "experiment": "SMOTE",
        "method": "Cross-fitted F1 maximization",
        "full_development_thresholds": full_dev_thresholds,
        "independent_test_used": False,
        "note": (
            "F1-optimal thresholds are not clinically validated."
        )
    }, f, indent=4)


# ------------------------------------------------------------
# Display results
# ------------------------------------------------------------

print("\n" + "=" * 65)
print("CROSS-FITTED OVERALL METRICS")
print("=" * 65)
print(overall_df.round(4).to_string(index=False))

print("\nFULL DEVELOPMENT THRESHOLDS")
for model, threshold in full_dev_thresholds.items():
    print(f"{model}: {threshold:.4f}")

print("\nSaved files:")
for filename in outputs:
    print(os.path.join(RESULTS_DIR, filename))

print(
    os.path.join(
        RESULTS_DIR, "19_smote_selected_thresholds.json"
    )
)

print("\nIndependent test data was not used.")
print("Experiment 19 completed.")
