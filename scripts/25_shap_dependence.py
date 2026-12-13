# ============================================================
# Experiment 25. SHAP Dependence Plot Analysis
# ============================================================

import os
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

warnings.filterwarnings("ignore")

# ------------------------------------------------------------
# 1. Configuration
# ------------------------------------------------------------

SEED = 42

PROJECT_ROOT = "/mmfs1/scratch/geumbi.lee/diabetes_xai"

TEST_PATH = os.path.join(
    PROJECT_ROOT,
    "results",
    "independent_test_data.csv"
)

SHAP_PATH = os.path.join(
    PROJECT_ROOT,
    "results",
    "24_shap",
    "24_shap_grouped_local_values.csv"
)

OUTPUT_DIR = os.path.join(
    PROJECT_ROOT,
    "results",
    "25_shap_dependence"
)

FIGURE_DIR = os.path.join(
    OUTPUT_DIR,
    "figures"
)

os.makedirs(FIGURE_DIR, exist_ok=True)

TARGET = "target_30d"

SELECTED_FEATURES = [
    "number_inpatient",
    "discharge_disposition_id",
    "number_diagnoses",
    "time_in_hospital"
]

sns.set_theme(style="whitegrid")

# ------------------------------------------------------------
# 2. Load data
# ------------------------------------------------------------

print("=" * 70)
print("EXPERIMENT 25: SHAP DEPENDENCE ANALYSIS")
print("=" * 70)

if not os.path.exists(TEST_PATH):
    raise FileNotFoundError(TEST_PATH)

if not os.path.exists(SHAP_PATH):
    raise FileNotFoundError(SHAP_PATH)

test_df = pd.read_csv(TEST_PATH)
shap_df = pd.read_csv(SHAP_PATH)

print("\nLoaded datasets")
print(f"Independent test shape: {test_df.shape}")
print(f"Grouped SHAP shape: {shap_df.shape}")

# ------------------------------------------------------------
# 3. Validate row alignment and columns
# ------------------------------------------------------------

if len(test_df) != len(shap_df):
    raise ValueError(
        "Row count mismatch between independent test data "
        "and grouped SHAP values."
    )

required_columns = SELECTED_FEATURES + [TARGET]

missing_test = [
    col for col in required_columns
    if col not in test_df.columns
]

missing_shap = [
    col for col in SELECTED_FEATURES
    if col not in shap_df.columns
]

if missing_test:
    raise ValueError(
        f"Missing columns in test data: {missing_test}"
    )

if missing_shap:
    raise ValueError(
        f"Missing columns in SHAP data: {missing_shap}"
    )

# Verify target alignment when available
if TARGET in shap_df.columns:
    if not np.array_equal(
        test_df[TARGET].to_numpy(),
        shap_df[TARGET].to_numpy()
    ):
        raise ValueError(
            "Target alignment mismatch between test and SHAP data."
        )

print("\nRow alignment verified.")

# ------------------------------------------------------------
# 4. Prepare selected feature data
# ------------------------------------------------------------

analysis_df = pd.DataFrame()

for feature in SELECTED_FEATURES:
    analysis_df[feature] = pd.to_numeric(
        test_df[feature],
        errors="coerce"
    )

    analysis_df[f"{feature}_SHAP"] = pd.to_numeric(
        shap_df[feature],
        errors="coerce"
    )

analysis_df[TARGET] = test_df[TARGET].to_numpy()

analysis_df = analysis_df.replace(
    [np.inf, -np.inf],
    np.nan
)

analysis_df = analysis_df.dropna(
    subset=SELECTED_FEATURES + [
        f"{feature}_SHAP"
        for feature in SELECTED_FEATURES
    ]
).reset_index(drop=True)

print(f"Analysis records: {len(analysis_df):,}")

# Save analysis data
analysis_csv = os.path.join(
    OUTPUT_DIR,
    "25_shap_dependence_data.csv"
)

analysis_df.to_csv(
    analysis_csv,
    index=False
)

# ------------------------------------------------------------
# 5. Numeric feature dependence plots
# ------------------------------------------------------------

NUMERIC_FEATURES = [
    "number_inpatient",
    "number_diagnoses",
    "time_in_hospital"
]

print("\nGenerating numeric dependence plots...")

for feature in NUMERIC_FEATURES:

    shap_column = f"{feature}_SHAP"

    plt.figure(figsize=(9, 6))

    sns.scatterplot(
        data=analysis_df,
        x=feature,
        y=shap_column,
        hue=TARGET,
        palette={
            0: "#4C78A8",
            1: "#E45756"
        },
        alpha=0.35,
        s=22,
        edgecolor=None
    )

    plt.axhline(
        y=0,
        color="black",
        linestyle="--",
        linewidth=1
    )

    plt.title(
        f"SHAP Dependence Plot: {feature}",
        fontsize=14,
        fontweight="bold"
    )

    plt.xlabel(feature)
    plt.ylabel("Grouped SHAP value (raw margin)")

    plt.legend(
        title="30-day readmission",
        labels=[
            "Not readmitted",
            "Readmitted"
        ]
    )

    plt.tight_layout()

    output_path = os.path.join(
        FIGURE_DIR,
        f"25_dependence_{feature}.png"
    )

    plt.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print(output_path)

# ------------------------------------------------------------
# 6. Categorical feature analysis
# ------------------------------------------------------------

feature = "discharge_disposition_id"
shap_column = f"{feature}_SHAP"

print("\nGenerating categorical dependence plots...")

# Remove extremely rare categories from the main visualization.
# Their values remain available in the saved analysis CSV.
category_counts = analysis_df[feature].value_counts()

MIN_CATEGORY_COUNT = 30

common_categories = category_counts[
    category_counts >= MIN_CATEGORY_COUNT
].index

categorical_df = analysis_df[
    analysis_df[feature].isin(common_categories)
].copy()

categorical_df[feature] = (
    categorical_df[feature].astype(str)
)

# Category-level SHAP summary
category_summary = (
    categorical_df
    .groupby(feature)[shap_column]
    .agg(
        Count="count",
        Mean_SHAP="mean",
        Median_SHAP="median",
        Mean_Abs_SHAP=lambda x: np.abs(x).mean()
    )
    .reset_index()
    .sort_values("Mean_Abs_SHAP", ascending=False)
)

category_summary_path = os.path.join(
    OUTPUT_DIR,
    "25_discharge_disposition_shap_summary.csv"
)

category_summary.to_csv(
    category_summary_path,
    index=False
)

# Boxplot
plt.figure(figsize=(13, 7))

category_order = category_summary[
    feature
].tolist()

sns.boxplot(
    data=categorical_df,
    x=feature,
    y=shap_column,
    order=category_order,
    color="#72B7B2",
    showfliers=False
)

plt.axhline(
    y=0,
    color="black",
    linestyle="--",
    linewidth=1
)

plt.title(
    "SHAP Distribution by Discharge Disposition",
    fontsize=14,
    fontweight="bold"
)

plt.xlabel("Discharge disposition ID")
plt.ylabel("Grouped SHAP value (raw margin)")

plt.xticks(rotation=45)

plt.tight_layout()

output_path = os.path.join(
    FIGURE_DIR,
    "25_dependence_discharge_disposition_id.png"
)

plt.savefig(
    output_path,
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print(output_path)

# ------------------------------------------------------------
# 7. Feature-level descriptive statistics
# ------------------------------------------------------------

summary_rows = []

for feature in SELECTED_FEATURES:

    shap_column = f"{feature}_SHAP"

    summary_rows.append({
        "Feature": feature,
        "Mean_SHAP": analysis_df[shap_column].mean(),
        "Mean_Abs_SHAP": analysis_df[shap_column].abs().mean(),
        "Median_SHAP": analysis_df[shap_column].median(),
        "Positive_SHAP_Rate": (
            analysis_df[shap_column] > 0
        ).mean(),
        "Negative_SHAP_Rate": (
            analysis_df[shap_column] < 0
        ).mean()
    })

summary_df = pd.DataFrame(summary_rows)

summary_path = os.path.join(
    OUTPUT_DIR,
    "25_shap_dependence_summary.csv"
)

summary_df.to_csv(
    summary_path,
    index=False
)

print("\nFeature-level summary")
print(summary_df.round(5).to_string(index=False))

# ------------------------------------------------------------
# 8. Final output
# ------------------------------------------------------------

print("\n" + "=" * 70)
print("EXPERIMENT 25 COMPLETED.")
print("=" * 70)

print("\nOutput directory:")
print(OUTPUT_DIR)

print("\nFigures:")
for filename in sorted(os.listdir(FIGURE_DIR)):
    print(os.path.join(FIGURE_DIR, filename))

print("\nCSV files:")
print(analysis_csv)
print(category_summary_path)
print(summary_path)
