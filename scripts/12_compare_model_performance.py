
# ============================================================
# 12. Model Performance Comparison
#
# Purpose:
#   - Compare five models across 10-fold CV
#   - Summarize mean and standard deviation
#   - Rank models by ROC-AUC and PR-AUC
#   - Generate publication-ready comparison plots
#
# Input:
#   results/11_cv_metrics_by_fold.csv
#   results/11_cv_metrics_summary.csv
#
# Output:
#   results/12_model_performance_comparison.csv
#   results/12_model_ranking.csv
#   results/12_model_performance.png
# ============================================================

import os
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

warnings.filterwarnings("ignore")

# ------------------------------------------------------------
# 1. Paths
# ------------------------------------------------------------

BASE_DIR = "/mmfs1/scratch/geumbi.lee/diabetes_xai"
RESULT_DIR = os.path.join(BASE_DIR, "results")

FOLD_METRICS_PATH = os.path.join(
    RESULT_DIR, "11_cv_metrics_by_fold.csv"
)

SUMMARY_PATH = os.path.join(
    RESULT_DIR, "11_cv_metrics_summary.csv"
)

OUTPUT_PATH = os.path.join(
    RESULT_DIR, "12_model_performance_comparison.csv"
)

RANKING_PATH = os.path.join(
    RESULT_DIR, "12_model_ranking.csv"
)

PLOT_PATH = os.path.join(
    RESULT_DIR, "12_model_performance.png"
)

# ------------------------------------------------------------
# 2. Check inputs
# ------------------------------------------------------------

if not os.path.exists(FOLD_METRICS_PATH):
    raise FileNotFoundError(
        "11-fold metrics file not found. "
        "Wait until Stage 11 finishes."
    )

if not os.path.exists(SUMMARY_PATH):
    raise FileNotFoundError(
        "11-fold summary file not found. "
        "Wait until Stage 11 finishes."
    )

fold_df = pd.read_csv(FOLD_METRICS_PATH)
summary_df = pd.read_csv(SUMMARY_PATH)

required_columns = [
    "Fold",
    "Model",
    "Accuracy",
    "Precision",
    "Recall",
    "F1",
    "ROC_AUC",
    "PR_AUC",
    "Brier_Score",
    "Training_Time_sec"
]

missing_columns = [
    col for col in required_columns
    if col not in fold_df.columns
]

if missing_columns:
    raise ValueError(
        f"Missing columns: {missing_columns}"
    )

# ------------------------------------------------------------
# 3. Validate fold-level results
# ------------------------------------------------------------

print("=" * 70)
print("MODEL PERFORMANCE COMPARISON")
print("=" * 70)

print(f"Number of records: {len(fold_df)}")
print(f"Number of folds: {fold_df['Fold'].nunique()}")
print(f"Models: {fold_df['Model'].unique().tolist()}")

expected_models = 5
expected_folds = 10

if fold_df["Model"].nunique() != expected_models:
    print("WARNING: Expected five models.")

if fold_df["Fold"].nunique() != expected_folds:
    print("WARNING: Expected ten folds.")

expected_rows = expected_models * expected_folds

if len(fold_df) != expected_rows:
    print(
        f"WARNING: Expected {expected_rows} rows, "
        f"but found {len(fold_df)}."
    )

# ------------------------------------------------------------
# 4. Calculate mean and standard deviation
# ------------------------------------------------------------

metric_columns = [
    "Accuracy",
    "Precision",
    "Recall",
    "F1",
    "ROC_AUC",
    "PR_AUC",
    "Brier_Score",
    "Training_Time_sec"
]

comparison_df = (
    fold_df
    .groupby("Model")[metric_columns]
    .agg(["mean", "std"])
)

comparison_df.columns = [
    f"{metric}_{stat}"
    for metric, stat in comparison_df.columns
]

comparison_df = comparison_df.reset_index()

comparison_df.to_csv(
    OUTPUT_PATH,
    index=False
)

print("\nMean and standard deviation:")
print(comparison_df.round(4).to_string(index=False))

# ------------------------------------------------------------
# 5. Model ranking
# ------------------------------------------------------------

ranking_df = comparison_df[
    ["Model", "ROC_AUC_mean", "PR_AUC_mean", "F1_mean"]
].copy()

# Higher ROC-AUC and PR-AUC are better.
ranking_df["ROC_AUC_Rank"] = (
    ranking_df["ROC_AUC_mean"]
    .rank(ascending=False, method="min")
    .astype(int)
)

ranking_df["PR_AUC_Rank"] = (
    ranking_df["PR_AUC_mean"]
    .rank(ascending=False, method="min")
    .astype(int)
)

ranking_df["F1_Rank"] = (
    ranking_df["F1_mean"]
    .rank(ascending=False, method="min")
    .astype(int)
)

ranking_df = ranking_df.sort_values(
    ["ROC_AUC_Rank", "PR_AUC_Rank", "F1_Rank"]
)

ranking_df.to_csv(
    RANKING_PATH,
    index=False
)

print("\nModel ranking:")
print(ranking_df.round(4).to_string(index=False))

# ------------------------------------------------------------
# 6. Performance visualization
# ------------------------------------------------------------

plot_metrics = [
    "Accuracy",
    "Precision",
    "Recall",
    "F1",
    "ROC_AUC",
    "PR_AUC"
]

plot_df = fold_df.melt(
    id_vars=["Fold", "Model"],
    value_vars=plot_metrics,
    var_name="Metric",
    value_name="Score"
)

plt.figure(figsize=(16, 9))

sns.boxplot(
    data=plot_df,
    x="Metric",
    y="Score",
    hue="Model"
)

plt.title(
    "Model Performance Across 10-Fold Cross-Validation",
    fontsize=15
)

plt.ylabel("Performance Score")
plt.xlabel("Evaluation Metric")
plt.xticks(rotation=20)
plt.legend(
    title="Model",
    bbox_to_anchor=(1.02, 1),
    loc="upper left"
)

plt.tight_layout()
plt.savefig(
    PLOT_PATH,
    dpi=300,
    bbox_inches="tight"
)
plt.close()

# ------------------------------------------------------------
# 7. Final report
# ------------------------------------------------------------

print("\nSaved files:")
print(OUTPUT_PATH)
print(RANKING_PATH)
print(PLOT_PATH)

print("\nStage 12 comparison completed.")
print("Independent test data was not used.")
