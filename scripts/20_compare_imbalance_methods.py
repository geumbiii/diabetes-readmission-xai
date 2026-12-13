# ============================================================
# Experiment 20
# ============================================================

import os
import json
import warnings
import pandas as pd
import numpy as np
from IPython.display import display

warnings.filterwarnings("ignore")

BASE_DIR = "/mmfs1/scratch/geumbi.lee/diabetes_xai"
RESULTS_DIR = os.path.join(BASE_DIR, "results")

METRICS = [
    "Accuracy", "Precision", "Recall", "F1",
    "ROC_AUC", "PR_AUC", "Brier_Score"
]

MODEL_ALIASES = {
    "LR": "Logistic Regression",
    "Logistic Regression": "Logistic Regression",
    "RF": "Random Forest",
    "Random Forest": "Random Forest",
    "ANN": "ANN",
    "XGB": "XGBoost",
    "XGBoost": "XGBoost",
    "CNN_LSTM": "Hybrid CNN-LSTM",
    "CNN-LSTM": "Hybrid CNN-LSTM",
    "Hybrid CNN-LSTM": "Hybrid CNN-LSTM"
}

EXPECTED_MODELS = {
    "Logistic Regression",
    "Random Forest",
    "ANN",
    "XGBoost",
    "Hybrid CNN-LSTM"
}

METHOD_CONFIG = {
    "Baseline": {
        "default_file": "12_model_performance_comparison.csv",
        "optimized_file": "14_threshold_overall_metrics.csv",
        "optimized_filter_column": "Evaluation",
        "optimized_filter_value": "Cross-fitted optimized threshold"
    },
    "Class Weight": {
        "default_file": "16_class_weighted_metrics_summary.csv",
        "optimized_file": "17_class_weighted_threshold_overall_metrics.csv",
        "optimized_filter_column": "Threshold_Type",
        "optimized_filter_value": "Cross-Fitted Optimized"
    },
    "SMOTE": {
        "default_file": "18_smote_metrics_summary.csv",
        "optimized_file": "19_smote_threshold_overall_metrics.csv",
        "optimized_filter_column": None,
        "optimized_filter_value": None
    }
}


def find_column(df, candidates, required=True):
    normalized = {
        str(col).strip().lower().replace(" ", "_"): col
        for col in df.columns
    }

    for candidate in candidates:
        key = candidate.lower().replace(" ", "_")
        if key in normalized:
            return normalized[key]

    if required:
        raise KeyError(
            f"Could not find {candidates}. "
            f"Available columns: {df.columns.tolist()}"
        )

    return None


def normalize_model_name(name):
    name = str(name).strip()
    return MODEL_ALIASES.get(name, name)


def load_metrics(filename, method_name, threshold_type,
                 filter_column=None, filter_value=None):

    path = os.path.join(RESULTS_DIR, filename)

    if not os.path.exists(path):
        raise FileNotFoundError(path)

    df = pd.read_csv(path)

    # Filter optimized rows only.
    if filter_column is not None:
        col = find_column(df, [filter_column])

        df = df[
            df[col].astype(str).str.strip() == filter_value
        ].copy()

    if df.empty:
        raise ValueError(
            f"No rows found in {filename} "
            f"for filter {filter_column}={filter_value}"
        )

    model_col = find_column(df, ["Model"])

    output = pd.DataFrame()

    # Explicitly assign one value per row.
    output["Method"] = [str(method_name).strip()] * len(df)
    output["Threshold_Type"] = [str(threshold_type).strip()] * len(df)
    output["Model"] = df[model_col].map(normalize_model_name).values

    for metric in METRICS:
        col = find_column(
            df,
            [
                metric,
                metric + "_mean",
                metric.lower(),
                metric.lower() + "_mean"
            ],
            required=False
        )

        if col is None:
            raise KeyError(
                f"{metric} not found in {filename}. "
                f"Available columns: {df.columns.tolist()}"
            )

        output[metric] = pd.to_numeric(
            df[col], errors="coerce"
        ).values

    if output["Method"].isna().any():
        raise ValueError(f"Method assignment failed: {method_name}")

    if output["Threshold_Type"].isna().any():
        raise ValueError(
            f"Threshold assignment failed: {threshold_type}"
        )

    return output


# ============================================================
# 1. LOAD RESULTS
# ============================================================

all_results = []

for method_name, config in METHOD_CONFIG.items():

    print(f"\nLoading {method_name}...")

    default_df = load_metrics(
        filename=config["default_file"],
        method_name=method_name,
        threshold_type="Default (0.5)"
    )

    optimized_df = load_metrics(
        filename=config["optimized_file"],
        method_name=method_name,
        threshold_type="Cross-fitted optimized",
        filter_column=config["optimized_filter_column"],
        filter_value=config["optimized_filter_value"]
    )

    all_results.extend([default_df, optimized_df])


comparison_df = pd.concat(all_results, ignore_index=True)


# ============================================================
# 2. VALIDATE
# ============================================================

EXPECTED_METHODS = set(METHOD_CONFIG.keys())

EXPECTED_THRESHOLDS = {
    "Default (0.5)",
    "Cross-fitted optimized"
}

print("\nActual methods:",
      comparison_df["Method"].unique().tolist())

print("Actual threshold types:",
      comparison_df["Threshold_Type"].unique().tolist())

if comparison_df["Method"].isna().any():
    raise ValueError("Method contains missing values.")

if comparison_df["Threshold_Type"].isna().any():
    raise ValueError("Threshold_Type contains missing values.")

if set(comparison_df["Method"].unique()) != EXPECTED_METHODS:
    raise ValueError("Unexpected method names.")

if set(comparison_df["Threshold_Type"].unique()) != EXPECTED_THRESHOLDS:
    raise ValueError("Unexpected threshold types.")

if set(comparison_df["Model"].unique()) != EXPECTED_MODELS:
    raise ValueError(
        f"Unexpected models: {comparison_df['Model'].unique().tolist()}"
    )

duplicate_counts = comparison_df.groupby(
    ["Method", "Threshold_Type", "Model"]
).size()

if not (duplicate_counts == 1).all():
    raise ValueError(
        "Duplicate or missing combinations:\n"
        f"{duplicate_counts}"
    )

if len(comparison_df) != 30:
    raise ValueError(
        f"Expected 30 rows, found {len(comparison_df)}"
    )

comparison_df = comparison_df.sort_values(
    ["Threshold_Type", "Model", "Method"]
).reset_index(drop=True)


# ============================================================
# 3. SAVE COMPLETE COMPARISON
# ============================================================

complete_path = os.path.join(
    RESULTS_DIR, "20_imbalance_complete_comparison.csv"
)

comparison_df.to_csv(complete_path, index=False)


# ============================================================
# 4. BEST METHOD BY MODEL AND METRIC
# ============================================================

ranking_rows = []

for threshold_type in [
    "Default (0.5)",
    "Cross-fitted optimized"
]:

    subset = comparison_df[
        comparison_df["Threshold_Type"] == threshold_type
    ]

    for model in sorted(EXPECTED_MODELS):

        model_df = subset[subset["Model"] == model]

        for metric in METRICS:

            ascending = metric == "Brier_Score"

            best = model_df.sort_values(
                metric, ascending=ascending
            ).iloc[0]

            ranking_rows.append({
                "Threshold_Type": threshold_type,
                "Model": model,
                "Metric": metric,
                "Best_Method": best["Method"],
                "Best_Value": best[metric]
            })

ranking_df = pd.DataFrame(ranking_rows)

ranking_path = os.path.join(
    RESULTS_DIR, "20_imbalance_best_methods.csv"
)

ranking_df.to_csv(ranking_path, index=False)


# ============================================================
# 5. THRESHOLD OPTIMIZATION IMPACT
# ============================================================

change_rows = []

for method in sorted(EXPECTED_METHODS):

    default = comparison_df[
        (comparison_df["Method"] == method)
        & (comparison_df["Threshold_Type"] == "Default (0.5)")
    ]

    optimized = comparison_df[
        (comparison_df["Method"] == method)
        & (comparison_df["Threshold_Type"] == "Cross-fitted optimized")
    ]

    merged = default.merge(
        optimized,
        on="Model",
        suffixes=("_default", "_optimized"),
        validate="one_to_one"
    )

    for _, row in merged.iterrows():

        record = {
            "Method": method,
            "Model": row["Model"]
        }

        for metric in METRICS:
            record[metric + "_Change"] = (
                row[metric + "_optimized"]
                - row[metric + "_default"]
            )

        change_rows.append(record)

change_df = pd.DataFrame(change_rows)

change_path = os.path.join(
    RESULTS_DIR, "20_threshold_optimization_changes.csv"
)

change_df.to_csv(change_path, index=False)


# ============================================================
# 6. DISPLAY RESULTS
# ============================================================

pd.set_option("display.max_columns", None)
pd.set_option("display.width", 200)

print("\n" + "=" * 90)
print("EXPERIMENT 20: INTEGRATED IMBALANCE COMPARISON")
print("=" * 90)

print("\n1. DEFAULT THRESHOLD (0.5)")

display(
    comparison_df[
        comparison_df["Threshold_Type"] == "Default (0.5)"
    ].sort_values(["Model", "F1"], ascending=[True, False]).round(4)
)

print("\n2. CROSS-FITTED OPTIMIZED THRESHOLD")

display(
    comparison_df[
        comparison_df["Threshold_Type"] == "Cross-fitted optimized"
    ].sort_values(["Model", "F1"], ascending=[True, False]).round(4)
)

print("\n3. BEST METHOD BY MODEL AND METRIC")

display(
    ranking_df.sort_values(
        ["Threshold_Type", "Model", "Metric"]
    ).round(4)
)

print("\n4. IMPACT OF THRESHOLD OPTIMIZATION")

display(
    change_df.sort_values(["Method", "Model"]).round(4)
)


# ============================================================
# 7. SAVE CONFIGURATION
# ============================================================

metadata = {
    "experiment": 20,
    "description": (
        "Integrated comparison of Baseline, Class Weight, "
        "and SMOTE using default and cross-fitted optimized thresholds."
    ),
    "methods": sorted(EXPECTED_METHODS),
    "models": sorted(EXPECTED_MODELS),
    "threshold_types": sorted(EXPECTED_THRESHOLDS),
    "expected_rows": 30,
    "independent_test_used": False,
    "input_files": METHOD_CONFIG,
    "output_files": [
        "20_imbalance_complete_comparison.csv",
        "20_imbalance_best_methods.csv",
        "20_threshold_optimization_changes.csv",
        "20_imbalance_comparison_config.json"
    ]
}

metadata_path = os.path.join(
    RESULTS_DIR, "20_imbalance_comparison_config.json"
)

with open(metadata_path, "w") as f:
    json.dump(metadata, f, indent=4)


# ============================================================
# 8. FINAL SUMMARY
# ============================================================

print("\n" + "=" * 90)
print("SAVED FILES")
print("=" * 90)

print(complete_path)
print(ranking_path)
print(change_path)
print(metadata_path)

print(f"\nTotal comparison rows: {len(comparison_df)}")
print("Expected rows: 30")
print("Independent test data: NOT USED")
print("\nEXPERIMENT 20 COMPLETED.")
