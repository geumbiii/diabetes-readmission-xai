# ============================================================
# 17. Class-Weighted Cross-Fitted Threshold Optimization
# ============================================================

import os
import json
import warnings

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
    precision_recall_curve
)

warnings.filterwarnings("ignore")

SEED = 42
N_FOLDS = 10
DEFAULT_THRESHOLD = 0.5

INPUT_PATH = (
    "results/16_class_weighted_oof_predictions.csv"
)

OUTPUT_THRESHOLD = (
    "results/17_class_weighted_threshold_optimization.csv"
)

OUTPUT_CROSSFIT = (
    "results/17_class_weighted_cross_fitted_predictions.csv"
)

OUTPUT_OVERALL = (
    "results/17_class_weighted_threshold_overall_metrics.csv"
)

OUTPUT_FOLD = (
    "results/17_class_weighted_threshold_metrics_by_fold.csv"
)

OUTPUT_JSON = (
    "results/17_class_weighted_selected_thresholds.json"
)

os.makedirs("results", exist_ok=True)

MODEL_COLUMNS = {
    "Logistic Regression": "LR_Probability",
    "Random Forest": "RF_Probability",
    "ANN": "ANN_Probability",
    "XGBoost": "XGB_Probability",
    "Hybrid CNN-LSTM": "CNN_LSTM_Probability"
}


# ------------------------------------------------------------
# 1. Load OOF predictions
# ------------------------------------------------------------

if not os.path.exists(INPUT_PATH):
    raise FileNotFoundError(INPUT_PATH)

df = pd.read_csv(INPUT_PATH)

required_columns = [
    "encounter_id",
    "patient_nbr",
    "fold",
    "target_30d",
    *MODEL_COLUMNS.values()
]

missing_columns = [
    c for c in required_columns if c not in df.columns
]

if missing_columns:
    raise ValueError(
        f"Missing required columns: {missing_columns}"
    )

df["fold"] = df["fold"].astype(int)
df["target_30d"] = df["target_30d"].astype(int)

if df["target_30d"].nunique() != 2:
    raise ValueError("Target must contain both classes.")

if df[required_columns].isnull().any().any():
    raise ValueError("Missing values found in required columns.")

if not set(df["fold"].unique()).issubset(
    set(range(1, N_FOLDS + 1))
):
    raise ValueError("Unexpected fold values.")

for col in MODEL_COLUMNS.values():
    if not np.isfinite(df[col]).all():
        raise ValueError(f"Non-finite probabilities in {col}")

    if ((df[col] < 0) | (df[col] > 1)).any():
        raise ValueError(f"Invalid probabilities in {col}")


print("=" * 75)
print("CLASS-WEIGHTED THRESHOLD OPTIMIZATION")
print("=" * 75)

print(f"Records: {len(df):,}")
print(f"Unique patients: {df['patient_nbr'].nunique():,}")
print(f"Folds: {df['fold'].nunique()}")
print(
    f"Positive prevalence: {df['target_30d'].mean():.4f}"
)


# ------------------------------------------------------------
# 2. Threshold selection function
# ------------------------------------------------------------

def find_best_threshold(y_true, probabilities):

    precisions, recalls, thresholds = (
        precision_recall_curve(
            y_true,
            probabilities
        )
    )

    if len(thresholds) == 0:
        return DEFAULT_THRESHOLD

    f1_values = (
        2 * precisions[:-1] * recalls[:-1]
        / (
            precisions[:-1]
            + recalls[:-1]
            + 1e-12
        )
    )

    best_index = int(np.argmax(f1_values))

    return float(thresholds[best_index])


# ------------------------------------------------------------
# 3. Evaluation function
# ------------------------------------------------------------

def calculate_metrics(
    y_true,
    probabilities,
    threshold
):

    predictions = (
        probabilities >= threshold
    ).astype(int)

    return {
        "Accuracy": accuracy_score(
            y_true, predictions
        ),
        "Precision": precision_score(
            y_true,
            predictions,
            zero_division=0
        ),
        "Recall": recall_score(
            y_true,
            predictions,
            zero_division=0
        ),
        "F1": f1_score(
            y_true,
            predictions,
            zero_division=0
        ),
        "ROC_AUC": roc_auc_score(
            y_true,
            probabilities
        ),
        "PR_AUC": average_precision_score(
            y_true,
            probabilities
        ),
        "Brier_Score": brier_score_loss(
            y_true,
            probabilities
        )
    }


# ------------------------------------------------------------
# 4. Cross-fitted threshold optimization
# ------------------------------------------------------------

crossfit_records = []
fold_metric_records = []
threshold_records = []

for model_name, probability_column in MODEL_COLUMNS.items():

    print(f"\nProcessing: {model_name}")

    for heldout_fold in range(1, N_FOLDS + 1):

        train_mask = (
            df["fold"] != heldout_fold
        )

        test_mask = (
            df["fold"] == heldout_fold
        )

        train_data = df.loc[train_mask]
        test_data = df.loc[test_mask]

        y_train = train_data["target_30d"].to_numpy()
        y_test = test_data["target_30d"].to_numpy()

        train_probabilities = (
            train_data[probability_column].to_numpy()
        )

        test_probabilities = (
            test_data[probability_column].to_numpy()
        )

        # Select threshold using only the other 9 folds
        selected_threshold = find_best_threshold(
            y_train,
            train_probabilities
        )

        # Default threshold evaluation
        default_metrics = calculate_metrics(
            y_test,
            test_probabilities,
            DEFAULT_THRESHOLD
        )

        # Optimized threshold evaluation
        optimized_metrics = calculate_metrics(
            y_test,
            test_probabilities,
            selected_threshold
        )

        threshold_records.append({
            "Model": model_name,
            "Heldout_Fold": heldout_fold,
            "Selected_Threshold": selected_threshold,
            "Training_Records": len(train_data),
            "Validation_Records": len(test_data)
        })

        fold_metric_records.append({
            "Model": model_name,
            "Fold": heldout_fold,
            "Threshold": DEFAULT_THRESHOLD,
            **default_metrics
        })

        fold_metric_records.append({
            "Model": model_name,
            "Fold": heldout_fold,
            "Threshold": selected_threshold,
            **optimized_metrics
        })

        for row_index, row in test_data.iterrows():

            probability = float(
                row[probability_column]
            )

            prediction = int(
                probability >= selected_threshold
            )

            crossfit_records.append({
                "encounter_id": row["encounter_id"],
                "patient_nbr": row["patient_nbr"],
                "fold": heldout_fold,
                "target_30d": int(row["target_30d"]),
                "Model": model_name,
                "Probability": probability,
                "Selected_Threshold": selected_threshold,
                "Prediction": prediction
            })

        print(
            f"  Fold {heldout_fold:02d}: "
            f"Threshold={selected_threshold:.4f}, "
            f"F1={optimized_metrics['F1']:.4f}, "
            f"Recall={optimized_metrics['Recall']:.4f}"
        )


# ------------------------------------------------------------
# 5. Save cross-fitted predictions
# ------------------------------------------------------------

crossfit_df = pd.DataFrame(crossfit_records)

crossfit_df.to_csv(
    OUTPUT_CROSSFIT,
    index=False
)

print("\nCross-fitted predictions saved.")


# ------------------------------------------------------------
# 6. Overall metrics
# ------------------------------------------------------------

overall_records = []

for model_name in MODEL_COLUMNS:

    model_predictions = crossfit_df[
        crossfit_df["Model"] == model_name
    ]

    y_true = model_predictions["target_30d"].to_numpy()
    probabilities = model_predictions["Probability"].to_numpy()
    predictions = model_predictions["Prediction"].to_numpy()

    optimized_metrics = {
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

    # Evaluate the same OOF probabilities at threshold 0.5
    default_metrics = calculate_metrics(
        y_true,
        probabilities,
        DEFAULT_THRESHOLD
    )

    overall_records.append({
        "Model": model_name,
        "Threshold_Type": "Default",
        "Threshold": DEFAULT_THRESHOLD,
        **default_metrics
    })

    overall_records.append({
        "Model": model_name,
        "Threshold_Type": "Cross-Fitted Optimized",
        "Threshold": np.nan,
        **optimized_metrics
    })


overall_df = pd.DataFrame(overall_records)

overall_df.to_csv(
    OUTPUT_OVERALL,
    index=False
)


# ------------------------------------------------------------
# 7. Final thresholds using all development OOF rows
# ------------------------------------------------------------

final_thresholds = {}

for model_name, probability_column in MODEL_COLUMNS.items():

    threshold = find_best_threshold(
        df["target_30d"].to_numpy(),
        df[probability_column].to_numpy()
    )

    final_thresholds[model_name] = threshold

threshold_df = pd.DataFrame([
    {
        "Model": model_name,
        "Selected_Threshold": threshold
    }
    for model_name, threshold in final_thresholds.items()
])

threshold_df.to_csv(
    OUTPUT_THRESHOLD,
    index=False
)

with open(OUTPUT_JSON, "w") as f:
    json.dump(
        final_thresholds,
        f,
        indent=4
    )


# ------------------------------------------------------------
# 8. Fold-level metric summary
# ------------------------------------------------------------

fold_df = pd.DataFrame(fold_metric_records)

fold_df.to_csv(
    OUTPUT_FOLD,
    index=False
)


# ------------------------------------------------------------
# 9. Display results
# ------------------------------------------------------------

print("\n" + "=" * 75)
print("OVERALL METRICS")
print("=" * 75)

print(
    overall_df.round(4).to_string(index=False)
)

print("\n" + "=" * 75)
print("FINAL THRESHOLDS FROM ALL DEVELOPMENT OOF DATA")
print("=" * 75)

print(
    threshold_df.round(4).to_string(index=False)
)

print("\n" + "=" * 75)
print("CROSS-FITTED FOLD METRIC SUMMARY")
print("=" * 75)

optimized_fold_df = fold_df[
    fold_df["Threshold"] != DEFAULT_THRESHOLD
]

fold_summary = (
    optimized_fold_df
    .groupby("Model")
    .agg({
        "Accuracy": ["mean", "std"],
        "Precision": ["mean", "std"],
        "Recall": ["mean", "std"],
        "F1": ["mean", "std"]
    })
)

print(fold_summary.round(4))

print("\nSaved files:")
for path in [
    OUTPUT_THRESHOLD,
    OUTPUT_CROSSFIT,
    OUTPUT_OVERALL,
    OUTPUT_FOLD,
    OUTPUT_JSON
]:
    print(os.path.abspath(path))

print("\nIndependent test data was not used.")
print("CLASS-WEIGHTED THRESHOLD OPTIMIZATION COMPLETED.")
