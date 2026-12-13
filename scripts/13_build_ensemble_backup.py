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
THRESHOLD = 0.5

MODEL_NAMES = [
    "Logistic Regression",
    "Random Forest",
    "ANN",
    "XGBoost",
    "Hybrid CNN-LSTM"
]

# Expected OOF columns
FOLD_COLUMN = "Fold"
TARGET_COLUMN = "y_true"

# Output files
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
    raise FileNotFoundError(f"Missing file: {OOF_PATH}")

if not FOLD_METRICS_PATH.exists():
    raise FileNotFoundError(f"Missing file: {FOLD_METRICS_PATH}")

oof_df = pd.read_csv(OOF_PATH)
fold_metrics_df = pd.read_csv(FOLD_METRICS_PATH)

print(f"OOF records: {len(oof_df):,}")
print(f"Fold metric records: {len(fold_metrics_df):,}")


# ------------------------------------------------------------
# 3. Validate input data
# ------------------------------------------------------------

required_oof_columns = [
    FOLD_COLUMN,
    TARGET_COLUMN
] + MODEL_NAMES

missing_oof = [
    col for col in required_oof_columns
    if col not in oof_df.columns
]

if missing_oof:
    raise ValueError(
        f"Missing OOF columns: {missing_oof}\n"
        f"Available columns: {oof_df.columns.tolist()}"
    )

required_metric_columns = [
    FOLD_COLUMN,
    "Model",
    "PR_AUC"
]

missing_metric = [
    col for col in required_metric_columns
    if col not in fold_metrics_df.columns
]

if missing_metric:
    raise ValueError(
        f"Missing fold metric columns: {missing_metric}\n"
        f"Available columns: {fold_metrics_df.columns.tolist()}"
    )

# Convert fold IDs to integers
oof_df[FOLD_COLUMN] = pd.to_numeric(
    oof_df[FOLD_COLUMN],
    errors="raise"
).astype(int)

fold_metrics_df[FOLD_COLUMN] = pd.to_numeric(
    fold_metrics_df[FOLD_COLUMN],
    errors="raise"
).astype(int)

# Validate target
oof_df[TARGET_COLUMN] = pd.to_numeric(
    oof_df[TARGET_COLUMN],
    errors="raise"
).astype(int)

if not set(oof_df[TARGET_COLUMN].unique()).issubset({0, 1}):
    raise ValueError("Target must contain only binary values 0 and 1.")

# Validate probabilities
for model_name in MODEL_NAMES:
    oof_df[model_name] = pd.to_numeric(
        oof_df[model_name],
        errors="raise"
    )

    if oof_df[model_name].isna().any():
        raise ValueError(
            f"Missing probabilities found for {model_name}."
        )

    if not oof_df[model_name].between(0, 1).all():
        raise ValueError(
            f"Probabilities outside [0, 1] for {model_name}."
        )

# Validate fold-level PR-AUC
fold_metrics_df["PR_AUC"] = pd.to_numeric(
    fold_metrics_df["PR_AUC"],
    errors="raise"
)

if fold_metrics_df["PR_AUC"].isna().any():
    raise ValueError("Missing PR_AUC values found.")

# Validate unique fold/model combinations
if fold_metrics_df.duplicated(
    subset=[FOLD_COLUMN, "Model"]
).any():
    raise ValueError(
        "Duplicate Fold/Model combinations found in fold metrics."
    )

fold_ids = sorted(oof_df[FOLD_COLUMN].unique().tolist())

if len(fold_ids) != 10:
    raise ValueError(
        f"Expected 10 folds, but found {len(fold_ids)}: {fold_ids}"
    )

metric_fold_ids = sorted(
    fold_metrics_df[FOLD_COLUMN].unique().tolist()
)

if fold_ids != metric_fold_ids:
    raise ValueError(
        "Fold IDs differ between OOF predictions and fold metrics."
    )

expected_metric_rows = len(fold_ids) * len(MODEL_NAMES)

if len(fold_metrics_df) != expected_metric_rows:
    raise ValueError(
        f"Expected {expected_metric_rows} fold/model metric rows, "
        f"but found {len(fold_metrics_df)}."
    )

for fold_id in fold_ids:
    models_in_fold = set(
        fold_metrics_df.loc[
            fold_metrics_df[FOLD_COLUMN] == fold_id,
            "Model"
        ]
    )

    if models_in_fold != set(MODEL_NAMES):
        raise ValueError(
            f"Model list mismatch in fold {fold_id}."
        )

print("\nInput validation completed.")
print(f"Number of folds: {len(fold_ids)}")
print(f"Number of models: {len(MODEL_NAMES)}")


# ------------------------------------------------------------
# 4. Metric calculation
# ------------------------------------------------------------

def calculate_metrics(y_true, probabilities, threshold=0.5):

    y_true = np.asarray(y_true).astype(int)
    probabilities = np.asarray(probabilities).astype(float)

    predictions = (
        probabilities >= threshold
    ).astype(int)

    metrics = {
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
# 5. Helper: select top models and calculate weights
# ------------------------------------------------------------

def select_ensemble_models(training_metrics, top_k=3):

    mean_scores = (
        training_metrics
        .groupby("Model")["PR_AUC"]
        .mean()
        .sort_values(ascending=False)
    )

    selected_models = mean_scores.head(top_k)

    selected_names = selected_models.index.tolist()

    raw_weights = selected_models.values.astype(float)

    # PR-AUC values are used as heuristic weights.
    # They are not calibrated probabilities.
    raw_weights = np.clip(raw_weights, 0, None)

    if raw_weights.sum() <= 0:
        weights = np.repeat(
            1.0 / len(selected_names),
            len(selected_names)
        )
    else:
        weights = raw_weights / raw_weights.sum()

    return selected_names, weights, mean_scores


# ------------------------------------------------------------
# 6. Cross-fitted ensemble evaluation
# ------------------------------------------------------------

cross_fitted_rows = []
fold_result_rows = []
fold_selection_details = []

for heldout_fold in fold_ids:

    print("\n" + "-" * 70)
    print(f"Processing held-out Fold {heldout_fold}")
    print("-" * 70)

    # Select models using only the other 9 folds
    training_metrics = fold_metrics_df[
        fold_metrics_df[FOLD_COLUMN] != heldout_fold
    ].copy()

    selected_models, weights, mean_scores = (
        select_ensemble_models(
            training_metrics,
            top_k=TOP_K
        )
    )

    print("Selected models:")
    for model_name, weight in zip(selected_models, weights):
        print(f"  {model_name}: weight={weight:.4f}")

    # Held-out fold predictions
    heldout_df = oof_df[
        oof_df[FOLD_COLUMN] == heldout_fold
    ].copy()

    y_true = heldout_df[TARGET_COLUMN].to_numpy()

    selected_probabilities = heldout_df[
        selected_models
    ].to_numpy()

    # Equal soft voting
    equal_probabilities = selected_probabilities.mean(axis=1)

    # PR-AUC-weighted soft voting
    weighted_probabilities = np.average(
        selected_probabilities,
        axis=1,
        weights=weights
    )

    # Save row-level cross-fitted predictions
    for row_idx, (_, row) in enumerate(heldout_df.iterrows()):

        cross_fitted_rows.append({
            FOLD_COLUMN: heldout_fold,
            TARGET_COLUMN: int(y_true[row_idx]),
            "Equal_Soft_Voting": float(
                equal_probabilities[row_idx]
            ),
            "Weighted_Soft_Voting": float(
                weighted_probabilities[row_idx]
            ),
            "Selected_Models": " | ".join(selected_models),
            "Selected_Weights": json.dumps(
                {
                    model: float(weight)
                    for model, weight in zip(
                        selected_models,
                        weights
                    )
                }
            )
        })

    # Evaluate held-out fold
    for ensemble_name, probabilities in [
        ("Equal Soft Voting", equal_probabilities),
        ("Weighted Soft Voting", weighted_probabilities)
    ]:

        metrics = calculate_metrics(
            y_true,
            probabilities,
            threshold=THRESHOLD
        )

        fold_result_rows.append({
            FOLD_COLUMN: heldout_fold,
            "Ensemble": ensemble_name,
            "Threshold": THRESHOLD,
            **metrics
        })

    fold_selection_details.append({
        "Heldout_Fold": int(heldout_fold),
        "Training_Folds": [
            int(f) for f in fold_ids
            if f != heldout_fold
        ],
        "Selected_Models": selected_models,
        "Weights": {
            model: float(weight)
            for model, weight in zip(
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
        "Cross-fitted prediction count does not match OOF records."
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
        threshold=THRESHOLD
    )

    overall_rows.append({
        "Ensemble": ensemble_name,
        "Threshold": THRESHOLD,
        **metrics
    })

overall_metrics_df = pd.DataFrame(overall_rows)

fold_metrics_output_df = pd.DataFrame(
    fold_result_rows
)


# ------------------------------------------------------------
# 8. Final development-based model ranking
# ------------------------------------------------------------

# This ranking uses all 10 folds.
# It is used only to define the final ensemble configuration
# for a future independent test evaluation.

final_mean_scores = (
    fold_metrics_df
    .groupby("Model")["PR_AUC"]
    .mean()
    .sort_values(ascending=False)
)

final_ranking_df = pd.DataFrame({
    "Model": final_mean_scores.index,
    "PR_AUC_mean": final_mean_scores.values
}).reset_index(drop=True)

final_ranking_df["PR_AUC_Rank"] = (
    final_ranking_df["PR_AUC_mean"]
    .rank(method="min", ascending=False)
    .astype(int)
)

# Add ROC-AUC ranking for reference
roc_ranking = (
    fold_metrics_df
    .groupby("Model")["ROC_AUC"]
    .mean()
    .sort_values(ascending=False)
)

final_ranking_df["ROC_AUC_mean"] = (
    final_ranking_df["Model"].map(roc_ranking)
)

final_ranking_df["ROC_AUC_Rank"] = (
    final_ranking_df["ROC_AUC_mean"]
    .rank(method="min", ascending=False)
    .astype(int)
)

final_ranking_df = final_ranking_df.sort_values(
    "PR_AUC_Rank"
).reset_index(drop=True)


# ------------------------------------------------------------
# 9. Final ensemble configuration for future test evaluation
# ------------------------------------------------------------

final_selected_models, final_weights, _ = (
    select_ensemble_models(
        fold_metrics_df,
        top_k=TOP_K
    )
)

final_configuration = {
    "selection_metric": "Mean 10-fold PR-AUC",
    "ensemble_method": "PR-AUC-weighted soft voting",
    "top_k": TOP_K,
    "selected_models": final_selected_models,
    "weights": {
        model: float(weight)
        for model, weight in zip(
            final_selected_models,
            final_weights
        )
    },
    "default_threshold": THRESHOLD,
    "cross_fitted_evaluation": True,
    "cross_fitted_selection_method": (
        "For each held-out fold, model selection and weights "
        "were calculated using the other 9 folds only."
    ),
    "independent_test_used": False,
    "independent_test_evaluation_completed": False,
    "note": (
        "The final configuration uses all development folds. "
        "Evaluate it on independent test data only after the "
        "complete prediction pipeline is implemented."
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

with open(CONFIG_PATH, "w") as f:
    json.dump(
        {
            "final_development_configuration": final_configuration,
            "cross_fitted_fold_selections": fold_selection_details
        },
        f,
        indent=4
    )


# ------------------------------------------------------------
# 11. Display results
# ------------------------------------------------------------

print("\n" + "=" * 70)
print("FINAL DEVELOPMENT MODEL RANKING")
print("=" * 70)

print(final_ranking_df.round(4).to_string(index=False))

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

for model, weight in zip(
    final_selected_models,
    final_weights
):
    print(f"{model}: {weight:.4f}")

print("\nSaved files:")
print(f"  {RANKING_PATH}")
print(f"  {PREDICTIONS_PATH}")
print(f"  {OVERALL_METRICS_PATH}")
print(f"  {FOLD_METRICS_OUTPUT_PATH}")
print(f"  {CONFIG_PATH}")

print("\nIndependent test data was not used.")
print("Cross-fitted ensemble evaluation completed.")
