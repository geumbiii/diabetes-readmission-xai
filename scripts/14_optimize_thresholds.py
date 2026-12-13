# ============================================================
# 14. Cross-Fitted Threshold Optimization
# ============================================================

import json
import warnings
from pathlib import Path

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

warnings.filterwarnings("ignore")


# ------------------------------------------------------------
# 1. Configuration
# ------------------------------------------------------------

ROOT_DIR = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT_DIR / "results"

OOF_PATH = RESULTS_DIR / "11_oof_predictions.csv"
METRICS_PATH = RESULTS_DIR / "11_cv_metrics_by_fold.csv"

TARGET_COLUMN = "target_30d"
OOF_FOLD_COLUMN = "fold"
METRIC_FOLD_COLUMN = "Fold"

MODEL_COLUMNS = {
    "Logistic Regression": "LR_Probability",
    "Random Forest": "RF_Probability",
    "ANN": "ANN_Probability",
    "XGBoost": "XGB_Probability",
    "Hybrid CNN-LSTM": "CNN_LSTM_Probability"
}

MODEL_NAMES = list(MODEL_COLUMNS.keys())

DEFAULT_THRESHOLD = 0.50
EXPECTED_FOLDS = 10

THRESHOLD_RESULTS_PATH = (
    RESULTS_DIR / "14_threshold_optimization.csv"
)

CROSSFITTED_PREDICTIONS_PATH = (
    RESULTS_DIR / "14_cross_fitted_threshold_predictions.csv"
)

OVERALL_METRICS_PATH = (
    RESULTS_DIR / "14_threshold_overall_metrics.csv"
)

FOLD_METRICS_PATH = (
    RESULTS_DIR / "14_threshold_metrics_by_fold.csv"
)

CONFIG_PATH = (
    RESULTS_DIR / "14_selected_thresholds.json"
)


# ------------------------------------------------------------
# 2. Load data
# ------------------------------------------------------------

print("=" * 70)
print("14. CROSS-FITTED THRESHOLD OPTIMIZATION")
print("=" * 70)

if not OOF_PATH.exists():
    raise FileNotFoundError(
        f"OOF file not found: {OOF_PATH}"
    )

if not METRICS_PATH.exists():
    raise FileNotFoundError(
        f"Fold metrics file not found: {METRICS_PATH}"
    )

oof = pd.read_csv(OOF_PATH)
fold_metrics = pd.read_csv(METRICS_PATH)

print(f"OOF records: {len(oof):,}")
print(f"Fold metric records: {len(fold_metrics):,}")


# ------------------------------------------------------------
# 3. Validate input data
# ------------------------------------------------------------

required_oof_columns = [
    "encounter_id",
    "patient_nbr",
    OOF_FOLD_COLUMN,
    TARGET_COLUMN,
    *MODEL_COLUMNS.values()
]

missing_oof = [
    column for column in required_oof_columns
    if column not in oof.columns
]

if missing_oof:
    raise ValueError(
        f"Missing OOF columns: {missing_oof}\n"
        f"Available columns: {oof.columns.tolist()}"
    )

required_metric_columns = [
    METRIC_FOLD_COLUMN,
    "Model",
    "PR_AUC"
]

missing_metrics = [
    column for column in required_metric_columns
    if column not in fold_metrics.columns
]

if missing_metrics:
    raise ValueError(
        f"Missing fold metric columns: {missing_metrics}\n"
        f"Available columns: {fold_metrics.columns.tolist()}"
    )

if oof.empty or fold_metrics.empty:
    raise ValueError("Input files must not be empty.")

if oof["encounter_id"].duplicated().any():
    raise ValueError("Duplicate encounter_id values detected.")

if oof["patient_nbr"].isna().any():
    raise ValueError("Missing patient_nbr values detected.")

if oof[TARGET_COLUMN].isna().any():
    raise ValueError("Missing target values detected.")

oof[OOF_FOLD_COLUMN] = pd.to_numeric(
    oof[OOF_FOLD_COLUMN],
    errors="raise"
).astype(int)

fold_metrics[METRIC_FOLD_COLUMN] = pd.to_numeric(
    fold_metrics[METRIC_FOLD_COLUMN],
    errors="raise"
).astype(int)

oof[TARGET_COLUMN] = pd.to_numeric(
    oof[TARGET_COLUMN],
    errors="raise"
).astype(int)

if not set(oof[TARGET_COLUMN].unique()).issubset({0, 1}):
    raise ValueError("Target must contain only 0 and 1.")

for model_name, probability_column in MODEL_COLUMNS.items():

    oof[probability_column] = pd.to_numeric(
        oof[probability_column],
        errors="coerce"
    )

    if oof[probability_column].isna().any():
        raise ValueError(
            f"Missing or invalid probabilities: {probability_column}"
        )

    if not oof[probability_column].between(0, 1).all():
        raise ValueError(
            f"Probabilities outside [0, 1]: {probability_column}"
        )

fold_metrics["PR_AUC"] = pd.to_numeric(
    fold_metrics["PR_AUC"],
    errors="coerce"
)

if fold_metrics["PR_AUC"].isna().any():
    raise ValueError("Missing or invalid PR_AUC values.")

if fold_metrics.duplicated(
    subset=[METRIC_FOLD_COLUMN, "Model"]
).any():
    raise ValueError("Duplicate Fold/Model combinations detected.")

fold_ids = sorted(
    oof[OOF_FOLD_COLUMN].unique().tolist()
)

metric_fold_ids = sorted(
    fold_metrics[METRIC_FOLD_COLUMN].unique().tolist()
)

if len(fold_ids) != EXPECTED_FOLDS:
    raise ValueError(
        f"Expected {EXPECTED_FOLDS} folds, found {len(fold_ids)}."
    )

if fold_ids != metric_fold_ids:
    raise ValueError(
        "Fold IDs differ between OOF predictions and fold metrics."
    )

expected_metric_rows = EXPECTED_FOLDS * len(MODEL_NAMES)

if len(fold_metrics) != expected_metric_rows:
    raise ValueError(
        f"Expected {expected_metric_rows} Fold/Model rows, "
        f"found {len(fold_metrics)}."
    )

for fold_id in fold_ids:

    models_in_fold = set(
        fold_metrics.loc[
            fold_metrics[METRIC_FOLD_COLUMN] == fold_id,
            "Model"
        ]
    )

    if models_in_fold != set(MODEL_NAMES):
        raise ValueError(
            f"Model list mismatch in fold {fold_id}."
        )

print("\nInput validation completed.")
print(f"Records: {len(oof):,}")
print(f"Unique patients: {oof['patient_nbr'].nunique():,}")
print(f"Folds: {len(fold_ids)}")
print(
    f"Positive prevalence: {oof[TARGET_COLUMN].mean():.4f}"
)


# ------------------------------------------------------------
# 4. Threshold selection function
# ------------------------------------------------------------

def find_best_f1_threshold(y_true, probabilities):
    """
    Select the threshold that maximizes F1.

    This function is applied only to the threshold-training
    portion of the development OOF predictions.
    """

    y_true = np.asarray(y_true).astype(int)
    probabilities = np.asarray(probabilities).astype(float)

    if len(np.unique(y_true)) < 2:
        raise ValueError(
            "Threshold selection data must contain both classes."
        )

    precisions, recalls, thresholds = precision_recall_curve(
        y_true,
        probabilities
    )

    if len(thresholds) == 0:
        raise ValueError("No candidate thresholds available.")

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
    best_f1 = float(f1_scores[best_index])

    return best_threshold, best_f1


# ------------------------------------------------------------
# 5. Evaluation function
# ------------------------------------------------------------

def calculate_metrics(
    y_true,
    probabilities,
    threshold=DEFAULT_THRESHOLD
):

    y_true = np.asarray(y_true).astype(int)
    probabilities = np.asarray(probabilities).astype(float)

    predictions = (
        probabilities >= threshold
    ).astype(int)

    metrics = {
        "Accuracy": accuracy_score(
            y_true,
            predictions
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
        "PR_AUC": average_precision_score(
            y_true,
            probabilities
        ),
        "Brier_Score": brier_score_loss(
            y_true,
            probabilities
        )
    }

    if len(np.unique(y_true)) == 2:
        metrics["ROC_AUC"] = roc_auc_score(
            y_true,
            probabilities
        )
    else:
        metrics["ROC_AUC"] = np.nan

    return metrics


# ------------------------------------------------------------
# 6. Cross-fitted threshold optimization
# ------------------------------------------------------------

cross_fitted_rows = []
fold_result_rows = []
fold_threshold_details = []

for heldout_fold in fold_ids:

    print("\n" + "-" * 70)
    print(f"Processing held-out Fold {heldout_fold}")
    print("-" * 70)

    training_data = oof[
        oof[OOF_FOLD_COLUMN] != heldout_fold
    ].copy()

    heldout_data = oof[
        oof[OOF_FOLD_COLUMN] == heldout_fold
    ].copy()

    if training_data.empty or heldout_data.empty:
        raise ValueError(
            f"Empty training or held-out data for fold {heldout_fold}."
        )

    y_train = training_data[TARGET_COLUMN].to_numpy()
    y_test = heldout_data[TARGET_COLUMN].to_numpy()

    print(f"Threshold-training records: {len(training_data):,}")
    print(f"Held-out records: {len(heldout_data):,}")

    for model_name, probability_column in MODEL_COLUMNS.items():

        train_probabilities = training_data[
            probability_column
        ].to_numpy()

        test_probabilities = heldout_data[
            probability_column
        ].to_numpy()

        best_threshold, training_best_f1 = (
            find_best_f1_threshold(
                y_train,
                train_probabilities
            )
        )

        default_metrics = calculate_metrics(
            y_test,
            test_probabilities,
            DEFAULT_THRESHOLD
        )

        optimized_metrics = calculate_metrics(
            y_test,
            test_probabilities,
            best_threshold
        )

        print(
            f"{model_name}: "
            f"threshold={best_threshold:.4f}, "
            f"held-out F1={optimized_metrics['F1']:.4f}"
        )

        fold_result_rows.append({
            "Fold": int(heldout_fold),
            "Model": model_name,
            "Default_Threshold": DEFAULT_THRESHOLD,
            "Selected_Threshold": best_threshold,
            "Training_Best_F1": training_best_f1,
            "Default_F1": default_metrics["F1"],
            "Optimized_F1": optimized_metrics["F1"],
            "Optimized_Precision": optimized_metrics["Precision"],
            "Optimized_Recall": optimized_metrics["Recall"],
            "Optimized_Accuracy": optimized_metrics["Accuracy"],
            "ROC_AUC": optimized_metrics["ROC_AUC"],
            "PR_AUC": optimized_metrics["PR_AUC"],
            "Brier_Score": optimized_metrics["Brier_Score"]
        })

        for row_idx, (_, row) in enumerate(
            heldout_data.iterrows()
        ):

            cross_fitted_rows.append({
                "encounter_id": row["encounter_id"],
                "patient_nbr": row["patient_nbr"],
                "fold": int(heldout_fold),
                TARGET_COLUMN: int(y_test[row_idx]),
                "Model": model_name,
                "Probability": float(
                    test_probabilities[row_idx]
                ),
                "Default_Threshold": DEFAULT_THRESHOLD,
                "Cross_Fitted_Threshold": best_threshold,
                "Default_Prediction": int(
                    test_probabilities[row_idx] >= DEFAULT_THRESHOLD
                ),
                "Cross_Fitted_Prediction": int(
                    test_probabilities[row_idx] >= best_threshold
                )
            })

        fold_threshold_details.append({
            "Heldout_Fold": int(heldout_fold),
            "Model": model_name,
            "Training_Folds": [
                int(fold)
                for fold in fold_ids
                if fold != heldout_fold
            ],
            "Threshold": best_threshold,
            "Training_Best_F1": training_best_f1,
            "Heldout_F1": optimized_metrics["F1"]
        })


# ------------------------------------------------------------
# 7. Aggregate cross-fitted predictions
# ------------------------------------------------------------

cross_fitted_df = pd.DataFrame(cross_fitted_rows)

expected_prediction_rows = len(oof) * len(MODEL_NAMES)

if len(cross_fitted_df) != expected_prediction_rows:
    raise ValueError(
        f"Expected {expected_prediction_rows} cross-fitted rows, "
        f"found {len(cross_fitted_df)}."
    )

if cross_fitted_df.duplicated(
    subset=["encounter_id", "Model"]
).any():
    raise ValueError(
        "Duplicate encounter_id/Model combinations in predictions."
    )

overall_rows = []

for model_name in MODEL_NAMES:

    model_predictions = cross_fitted_df[
        cross_fitted_df["Model"] == model_name
    ].copy()

    y_true = model_predictions[TARGET_COLUMN].to_numpy()
    probabilities = model_predictions["Probability"].to_numpy()

    default_metrics = calculate_metrics(
        y_true,
        probabilities,
        DEFAULT_THRESHOLD
    )

    optimized_predictions = (
        probabilities
        >= model_predictions["Cross_Fitted_Threshold"].to_numpy()
    ).astype(int)

    optimized_metrics = {
        "Accuracy": accuracy_score(
            y_true,
            optimized_predictions
        ),
        "Precision": precision_score(
            y_true,
            optimized_predictions,
            zero_division=0
        ),
        "Recall": recall_score(
            y_true,
            optimized_predictions,
            zero_division=0
        ),
        "F1": f1_score(
            y_true,
            optimized_predictions,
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

    overall_rows.append({
        "Model": model_name,
        "Evaluation": "Default threshold",
        "Threshold": DEFAULT_THRESHOLD,
        **default_metrics
    })

    overall_rows.append({
        "Model": model_name,
        "Evaluation": "Cross-fitted optimized threshold",
        "Threshold": np.nan,
        **optimized_metrics
    })

overall_metrics_df = pd.DataFrame(overall_rows)


# ------------------------------------------------------------
# 8. Final development thresholds using all OOF data
# ------------------------------------------------------------
final_thresholds = {}
final_threshold_rows = []

y_all = oof[TARGET_COLUMN].to_numpy()

for model_name, probability_column in MODEL_COLUMNS.items():

    probabilities = oof[
        probability_column
    ].to_numpy()

    final_threshold, development_best_f1 = (
        find_best_f1_threshold(
            y_all,
            probabilities
        )
    )

    final_thresholds[model_name] = final_threshold

    default_metrics = calculate_metrics(
        y_all,
        probabilities,
        DEFAULT_THRESHOLD
    )

    optimized_metrics = calculate_metrics(
        y_all,
        probabilities,
        final_threshold
    )

    final_threshold_rows.append({
        "Model": model_name,
        "Default_Threshold": DEFAULT_THRESHOLD,
        "Final_Development_Threshold": final_threshold,
        "Development_Best_F1": development_best_f1,
        "Default_F1": default_metrics["F1"],
        "Development_Optimized_F1": optimized_metrics["F1"],
        "Development_Optimized_Precision": optimized_metrics["Precision"],
        "Development_Optimized_Recall": optimized_metrics["Recall"],
        "Development_Optimized_Accuracy": optimized_metrics["Accuracy"],
        "ROC_AUC": optimized_metrics["ROC_AUC"],
        "PR_AUC": optimized_metrics["PR_AUC"],
        "Brier_Score": optimized_metrics["Brier_Score"]
    })

final_threshold_df = pd.DataFrame(final_threshold_rows)


# ------------------------------------------------------------
# 9. Save outputs
# ------------------------------------------------------------

cross_fitted_df.to_csv(
    CROSSFITTED_PREDICTIONS_PATH,
    index=False
)

overall_metrics_df.to_csv(
    OVERALL_METRICS_PATH,
    index=False
)

pd.DataFrame(fold_result_rows).to_csv(
    FOLD_METRICS_PATH,
    index=False
)

final_threshold_df.to_csv(
    THRESHOLD_RESULTS_PATH,
    index=False
)

config = {
    "threshold_selection_metric": "F1",
    "threshold_selection_method": (
        "Maximum F1 using precision_recall_curve."
    ),
    "cross_fitted_method": (
        "For each held-out fold, thresholds were selected "
        "using the other 9 folds and evaluated on the held-out fold."
    ),
    "default_threshold": DEFAULT_THRESHOLD,
    "final_development_thresholds": final_thresholds,
    "final_threshold_note": (
        "Final thresholds were selected using all development OOF "
        "predictions. They are intended for subsequent independent "
        "test evaluation and must not be reported as unbiased "
        "development performance estimates."
    ),
    "independent_test_used": False,
    "independent_test_evaluation_completed": False,
    "fold_threshold_details": fold_threshold_details
}

with open(CONFIG_PATH, "w") as file:
    json.dump(
        config,
        file,
        indent=4
    )


# ------------------------------------------------------------
# 10. Display results
# ------------------------------------------------------------

print("\n" + "=" * 70)
print("CROSS-FITTED THRESHOLD OVERALL METRICS")
print("=" * 70)

print(
    overall_metrics_df
    .round(4)
    .to_string(index=False)
)

print("\n" + "=" * 70)
print("FINAL DEVELOPMENT THRESHOLD RESULTS")
print("=" * 70)

print(
    final_threshold_df
    .round(4)
    .to_string(index=False)
)

print("\n" + "=" * 70)
print("CROSS-FITTED FOLD METRICS")
print("=" * 70)

fold_results_df = pd.DataFrame(fold_result_rows)

print(
    fold_results_df[
        [
            "Fold",
            "Model",
            "Selected_Threshold",
            "Default_F1",
            "Optimized_F1",
            "Optimized_Precision",
            "Optimized_Recall"
        ]
    ]
    .round(4)
    .to_string(index=False)
)

print("\nSaved files:")

for path in [
    THRESHOLD_RESULTS_PATH,
    CROSSFITTED_PREDICTIONS_PATH,
    OVERALL_METRICS_PATH,
    FOLD_METRICS_PATH,
    CONFIG_PATH
]:
    print(f"  {path}")

print("\nIndependent test data was not used.")
print("Cross-fitted threshold optimization completed.")
