# ============================================================
# 13. Cross-Fitted Ensemble Construction and Evaluation
# ============================================================

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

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

ROOT_DIR = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT_DIR / "results"

OOF_PATH = RESULTS_DIR / "11_oof_predictions.csv"
FOLD_METRICS_PATH = RESULTS_DIR / "11_cv_metrics_by_fold.csv"

TOP_K = 3
DEFAULT_THRESHOLD = 0.50

OOF_FOLD_COLUMN = "fold"
TARGET_COLUMN = "target_30d"

METRIC_FOLD_COLUMN = "Fold"

MODEL_COLUMNS = {
    "Logistic Regression": "LR_Probability",
    "Random Forest": "RF_Probability",
    "ANN": "ANN_Probability",
    "XGBoost": "XGB_Probability",
    "Hybrid CNN-LSTM": "CNN_LSTM_Probability"
}

MODEL_NAMES = list(MODEL_COLUMNS.keys())

RANKING_PATH = RESULTS_DIR / "13_model_ranking.csv"
PREDICTIONS_PATH = RESULTS_DIR / "13_oof_ensemble_predictions.csv"
OVERALL_METRICS_PATH = RESULTS_DIR / "13_ensemble_overall_metrics.csv"
FOLD_METRICS_OUTPUT_PATH = RESULTS_DIR / "13_ensemble_metrics_by_fold.csv"
CONFIG_PATH = RESULTS_DIR / "13_ensemble_config.json"


# ------------------------------------------------------------
# 2. Load data
# ------------------------------------------------------------

print("=" * 70)
print("13. CROSS-FITTED ENSEMBLE CONSTRUCTION")
print("=" * 70)

if not OOF_PATH.exists():
    raise FileNotFoundError(
        f"OOF prediction file not found: {OOF_PATH}"
    )

if not FOLD_METRICS_PATH.exists():
    raise FileNotFoundError(
        f"Fold metrics file not found: {FOLD_METRICS_PATH}"
    )

oof_df = pd.read_csv(OOF_PATH)
fold_metrics_df = pd.read_csv(FOLD_METRICS_PATH)

print(f"OOF records: {len(oof_df):,}")
print(f"Fold metric records: {len(fold_metrics_df):,}")


# ------------------------------------------------------------
# 3. Validate input data
# ------------------------------------------------------------

required_oof_columns = [
    OOF_FOLD_COLUMN,
    TARGET_COLUMN,
    *MODEL_COLUMNS.values()
]

missing_oof = [
    column
    for column in required_oof_columns
    if column not in oof_df.columns
]

if missing_oof:
    raise ValueError(
        f"Missing OOF columns: {missing_oof}\n"
        f"Available columns: {oof_df.columns.tolist()}"
    )

required_metric_columns = [
    METRIC_FOLD_COLUMN,
    "Model",
    "PR_AUC",
    "ROC_AUC"
]

missing_metric = [
    column
    for column in required_metric_columns
    if column not in fold_metrics_df.columns
]

if missing_metric:
    raise ValueError(
        f"Missing fold metric columns: {missing_metric}\n"
        f"Available columns: {fold_metrics_df.columns.tolist()}"
    )

if oof_df.empty or fold_metrics_df.empty:
    raise ValueError("Input files must not be empty.")

oof_df[OOF_FOLD_COLUMN] = pd.to_numeric(
    oof_df[OOF_FOLD_COLUMN],
    errors="raise"
).astype(int)

fold_metrics_df[METRIC_FOLD_COLUMN] = pd.to_numeric(
    fold_metrics_df[METRIC_FOLD_COLUMN],
    errors="raise"
).astype(int)

oof_df[TARGET_COLUMN] = pd.to_numeric(
    oof_df[TARGET_COLUMN],
    errors="raise"
).astype(int)

if not set(oof_df[TARGET_COLUMN].unique()).issubset({0, 1}):
    raise ValueError(
        "Target must contain only binary values 0 and 1."
    )

for model_name, probability_column in MODEL_COLUMNS.items():

    oof_df[probability_column] = pd.to_numeric(
        oof_df[probability_column],
        errors="coerce"
    )

    if oof_df[probability_column].isna().any():
        raise ValueError(
            f"Missing or invalid probabilities: {probability_column}"
        )

    if not oof_df[probability_column].between(0, 1).all():
        raise ValueError(
            f"Probabilities outside [0, 1]: {probability_column}"
        )

for column in ["PR_AUC", "ROC_AUC"]:
    fold_metrics_df[column] = pd.to_numeric(
        fold_metrics_df[column],
        errors="coerce"
    )

    if fold_metrics_df[column].isna().any():
        raise ValueError(
            f"Missing or invalid values in fold metric column: {column}"
        )

if fold_metrics_df.duplicated(
    subset=[METRIC_FOLD_COLUMN, "Model"]
).any():
    raise ValueError(
        "Duplicate Fold/Model combinations found."
    )

fold_ids = sorted(
    oof_df[OOF_FOLD_COLUMN].unique().tolist()
)

metric_fold_ids = sorted(
    fold_metrics_df[METRIC_FOLD_COLUMN].unique().tolist()
)

if len(fold_ids) != 10:
    raise ValueError(
        f"Expected 10 folds, but found {len(fold_ids)}: {fold_ids}"
    )

if fold_ids != metric_fold_ids:
    raise ValueError(
        "Fold IDs differ between OOF predictions and fold metrics."
    )

expected_metric_rows = len(fold_ids) * len(MODEL_NAMES)

if len(fold_metrics_df) != expected_metric_rows:
    raise ValueError(
        f"Expected {expected_metric_rows} Fold/Model rows, "
        f"but found {len(fold_metrics_df)}."
    )

for fold_id in fold_ids:

    models_in_fold = set(
        fold_metrics_df.loc[
            fold_metrics_df[METRIC_FOLD_COLUMN] == fold_id,
            "Model"
        ]
    )

    if models_in_fold != set(MODEL_NAMES):
        raise ValueError(
            f"Model list mismatch in fold {fold_id}."
        )

if "encounter_id" in oof_df.columns:
    if oof_df["encounter_id"].duplicated().any():
        raise ValueError(
            "Duplicate encounter_id values found in OOF predictions."
        )

print("\nInput validation completed.")
print(f"OOF records: {len(oof_df):,}")
print(f"Unique patients: {oof_df['patient_nbr'].nunique():,}"
      if "patient_nbr" in oof_df.columns else
      "Unique patient count: not available")
print(f"Number of folds: {len(fold_ids)}")
print(f"Number of models: {len(MODEL_NAMES)}")
print(
    f"Positive prevalence: "
    f"{oof_df[TARGET_COLUMN].mean():.4f}"
)


# ------------------------------------------------------------
# 4. Evaluation function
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
# 5. Model selection and ensemble weights
# ------------------------------------------------------------

def select_ensemble_models(
    training_metrics,
    top_k=TOP_K
):
    """
    Select top models using mean PR-AUC from training folds only.

    Weights are proportional to the selected models' mean PR-AUC.
    These weights are heuristic rather than optimized coefficients.
    """

    mean_scores = (
        training_metrics
        .groupby("Model")["PR_AUC"]
        .mean()
        .reindex(MODEL_NAMES)
        .dropna()
        .sort_values(ascending=False)
    )

    if len(mean_scores) < top_k:
        raise ValueError(
            f"Only {len(mean_scores)} models available; "
            f"{top_k} required."
        )

    selected_scores = mean_scores.head(top_k)

    selected_models = selected_scores.index.tolist()

    raw_weights = selected_scores.to_numpy(dtype=float)

    raw_weights = np.clip(raw_weights, 0, None)

    if raw_weights.sum() == 0:
        weights = np.repeat(
            1.0 / len(selected_models),
            len(selected_models)
        )
    else:
        weights = raw_weights / raw_weights.sum()

    return selected_models, weights, mean_scores


# ------------------------------------------------------------
# 6. Cross-fitted ensemble evaluation
# ------------------------------------------------------------

cross_fitted_rows = []
fold_result_rows = []
fold_selection_details = []

for heldout_fold in fold_ids:

    print("\n" + "-" * 70)
    print(f"Evaluating held-out Fold {heldout_fold}")
    print("-" * 70)

    training_metrics = fold_metrics_df[
        fold_metrics_df[METRIC_FOLD_COLUMN] != heldout_fold
    ].copy()

    selected_models, weights, training_scores = (
        select_ensemble_models(
            training_metrics,
            top_k=TOP_K
        )
    )

    print("Selected models and weights:")

    for model_name, weight in zip(
        selected_models,
        weights
    ):
        print(f"  {model_name}: {weight:.4f}")

    heldout_df = oof_df[
        oof_df[OOF_FOLD_COLUMN] == heldout_fold
    ].copy()

    if heldout_df.empty:
        raise ValueError(
            f"No OOF records found for fold {heldout_fold}."
        )

    y_true = heldout_df[TARGET_COLUMN].to_numpy()

    selected_probability_columns = [
        MODEL_COLUMNS[model_name]
        for model_name in selected_models
    ]

    selected_probabilities = heldout_df[
        selected_probability_columns
    ].to_numpy(dtype=float)

    equal_probabilities = selected_probabilities.mean(axis=1)

    weighted_probabilities = np.average(
        selected_probabilities,
        axis=1,
        weights=weights
    )

    for row_idx, (_, row) in enumerate(heldout_df.iterrows()):

        prediction_record = {
            "fold": int(heldout_fold),
            TARGET_COLUMN: int(y_true[row_idx]),
            "Equal_Soft_Voting": float(
                equal_probabilities[row_idx]
            ),
            "Weighted_Soft_Voting": float(
                weighted_probabilities[row_idx]
            ),
            "Selected_Models": " | ".join(selected_models),
            "Selected_Weights": json.dumps({
                model_name: float(weight)
                for model_name, weight in zip(
                    selected_models,
                    weights
                )
            })
        }

        for identifier in ["encounter_id", "patient_nbr"]:
            if identifier in heldout_df.columns:
                prediction_record[identifier] = row[identifier]

        cross_fitted_rows.append(prediction_record)

    for ensemble_name, probabilities in [
        ("Equal Soft Voting", equal_probabilities),
        ("Weighted Soft Voting", weighted_probabilities)
    ]:

        metrics = calculate_metrics(
            y_true,
            probabilities,
            threshold=DEFAULT_THRESHOLD
        )

        fold_result_rows.append({
            "Fold": int(heldout_fold),
            "Ensemble": ensemble_name,
            "Threshold": DEFAULT_THRESHOLD,
            "Selected_Models": " | ".join(selected_models),
            **metrics
        })

    fold_selection_details.append({
        "Heldout_Fold": int(heldout_fold),
        "Training_Folds": [
            int(fold)
            for fold in fold_ids
            if fold != heldout_fold
        ],
        "Selected_Models": selected_models,
        "Weights": {
            model_name: float(weight)
            for model_name, weight in zip(
                selected_models,
                weights
            )
        }
    })


# ------------------------------------------------------------
# 7. Aggregate cross-fitted predictions
# ------------------------------------------------------------

cross_fitted_df = pd.DataFrame(cross_fitted_rows)

if len(cross_fitted_df) != len(oof_df):
    raise ValueError(
        "Cross-fitted prediction count does not match OOF record count."
    )

if cross_fitted_df["encounter_id"].duplicated().any() \
        if "encounter_id" in cross_fitted_df.columns else False:
    raise ValueError(
        "Duplicate encounter IDs found in cross-fitted predictions."
    )

overall_rows = []

y_all = cross_fitted_df[TARGET_COLUMN].to_numpy()

for ensemble_name, probability_column in [
    ("Equal Soft Voting", "Equal_Soft_Voting"),
    ("Weighted Soft Voting", "Weighted_Soft_Voting")
]:

    probabilities = cross_fitted_df[
        probability_column
    ].to_numpy()

    metrics = calculate_metrics(
        y_all,
        probabilities,
        threshold=DEFAULT_THRESHOLD
    )

    overall_rows.append({
        "Ensemble": ensemble_name,
        "Threshold": DEFAULT_THRESHOLD,
        **metrics
    })

overall_metrics_df = pd.DataFrame(overall_rows)

fold_metrics_output_df = pd.DataFrame(
    fold_result_rows
)


# ------------------------------------------------------------
# 8. Final development-based model ranking
# ------------------------------------------------------------
final_mean_pr_auc = (
    fold_metrics_df
    .groupby("Model")["PR_AUC"]
    .mean()
    .reindex(MODEL_NAMES)
    .dropna()
    .sort_values(ascending=False)
)

final_mean_roc_auc = (
    fold_metrics_df
    .groupby("Model")["ROC_AUC"]
    .mean()
    .reindex(MODEL_NAMES)
)

final_ranking_df = pd.DataFrame({
    "Model": final_mean_pr_auc.index,
    "PR_AUC_mean": final_mean_pr_auc.values
}).reset_index(drop=True)

final_ranking_df["PR_AUC_Rank"] = (
    final_ranking_df["PR_AUC_mean"]
    .rank(method="min", ascending=False)
    .astype(int)
)

final_ranking_df["ROC_AUC_mean"] = (
    final_ranking_df["Model"].map(final_mean_roc_auc)
)

final_ranking_df["ROC_AUC_Rank"] = (
    final_ranking_df["ROC_AUC_mean"]
    .rank(method="min", ascending=False)
    .astype(int)
)

final_ranking_df = final_ranking_df.sort_values(
    ["PR_AUC_Rank", "ROC_AUC_Rank"]
).reset_index(drop=True)


# ------------------------------------------------------------
# 9. Final development ensemble configuration
# ------------------------------------------------------------

# Use all 10 folds to select models for the future independent test.
final_selected_models, final_weights, _ = (
    select_ensemble_models(
        fold_metrics_df,
        top_k=TOP_K
    )
)

final_configuration = {
    "selection_metric": "Mean 10-fold PR-AUC",
    "ensemble_methods": [
        "Equal Soft Voting",
        "PR-AUC-weighted Soft Voting"
    ],
    "top_k": TOP_K,
    "selected_models": final_selected_models,
    "weights": {
        model_name: float(weight)
        for model_name, weight in zip(
            final_selected_models,
            final_weights
        )
    },
    "default_threshold": DEFAULT_THRESHOLD,
    "cross_fitted_evaluation": True,
    "cross_fitted_selection_method": (
        "For each held-out fold, model selection and weights "
        "were calculated using the other 9 folds only."
    ),
    "weight_method": (
        "Weights proportional to mean PR-AUC across training folds. "
        "These are heuristic weights, not optimized coefficients."
    ),
    "independent_test_used": False,
    "independent_test_evaluation_completed": False,
    "note": (
        "This configuration uses all 10 development folds. "
        "It is intended for a later independent-test evaluation."
    )
}


# ------------------------------------------------------------
# 10. Save outputs
# ------------------------------------------------------------

cross_fitted_df.to_csv(
    PREDICTIONS_PATH,
    index=False
)

overall_metrics_df.to_csv(
    OVERALL_METRICS_PATH,
    index=False
)

fold_metrics_output_df.to_csv(
    FOLD_METRICS_OUTPUT_PATH,
    index=False
)

final_ranking_df.to_csv(
    RANKING_PATH,
    index=False
)

with open(CONFIG_PATH, "w") as file:
    json.dump(
        {
            "final_development_configuration": final_configuration,
            "cross_fitted_fold_selections": fold_selection_details
        },
        file,
        indent=4
    )


# ------------------------------------------------------------
# 11. Display results
# ------------------------------------------------------------

print("\n" + "=" * 70)
print("FINAL DEVELOPMENT MODEL RANKING")
print("=" * 70)

print(
    final_ranking_df
    .round(4)
    .to_string(index=False)
)

print("\n" + "=" * 70)
print("CROSS-FITTED ENSEMBLE OVERALL METRICS")
print("=" * 70)

print(
    overall_metrics_df
    .round(4)
    .to_string(index=False)
)

print("\n" + "=" * 70)
print("CROSS-FITTED ENSEMBLE METRICS BY FOLD")
print("=" * 70)

print(
    fold_metrics_output_df
    .round(4)
    .to_string(index=False)
)

print("\n" + "=" * 70)
print("FINAL DEVELOPMENT ENSEMBLE CONFIGURATION")
print("=" * 70)

print(f"Selected models: {final_selected_models}")

for model_name, weight in zip(
    final_selected_models,
    final_weights
):
    print(f"{model_name}: {weight:.4f}")

print("\nSaved files:")

for path in [
    RANKING_PATH,
    PREDICTIONS_PATH,
    OVERALL_METRICS_PATH,
    FOLD_METRICS_OUTPUT_PATH,
    CONFIG_PATH
]:
    print(f"  {path}")

print("\nIndependent test data was not used.")
print("Cross-fitted ensemble evaluation completed.")
