# ============================================================
# Experiment 23: Paired Patient-Cluster Bootstrap Comparison
# ============================================================

import os
import numpy as np
import pandas as pd

from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    f1_score
)

# ------------------------------------------------------------
# 1. Configuration
# ------------------------------------------------------------

SEED = 42
N_BOOTSTRAPS = 1000
CI_LEVEL = 0.95

ROOT = "/mmfs1/scratch/geumbi.lee/diabetes_xai"
RES = os.path.join(ROOT, "results")

PRED_PATH = os.path.join(
    RES, "21_independent_test_predictions.csv"
)

TEST_PATH = os.path.join(
    RES, "independent_test_data.csv"
)

METRICS_PATH = os.path.join(
    RES, "21_independent_test_metrics.csv"
)

OUTPUT_PATH = os.path.join(
    RES, "23_paired_bootstrap_comparison.csv"
)

rng = np.random.default_rng(SEED)

REFERENCE_METHOD = "Baseline"
REFERENCE_MODEL = "XGBoost"

# ------------------------------------------------------------
# 2. Load files
# ------------------------------------------------------------

print("=" * 70)
print("EXPERIMENT 23: PAIRED BOOTSTRAP COMPARISON")
print("=" * 70)

pred = pd.read_csv(PRED_PATH)
test = pd.read_csv(TEST_PATH)
metrics = pd.read_csv(METRICS_PATH)

# Confirm patient-level test data
required_test = {
    "encounter_id",
    "patient_nbr",
    "target_30d"
}

if not required_test.issubset(test.columns):
    raise ValueError(
        f"Missing test columns: {required_test - set(test.columns)}"
    )

# Confirm prediction data
required_pred = {
    "encounter_id",
    "target_30d",
    "Method",
    "Model",
    "Predicted_Probability"
}

if not required_pred.issubset(pred.columns):
    raise ValueError(
        f"Missing prediction columns: {required_pred - set(pred.columns)}"
    )

if pred.duplicated(
    ["encounter_id", "Method", "Model"]
).any():
    raise ValueError("Duplicate encounter/model predictions detected.")

# ------------------------------------------------------------
# 3. Attach patient IDs
# ------------------------------------------------------------

patient_lookup = test[
    ["encounter_id", "patient_nbr"]
].copy()

pred = pred.merge(
    patient_lookup,
    on="encounter_id",
    how="left",
    validate="many_to_one"
)

if pred["patient_nbr"].isna().any():
    raise ValueError("Missing patient IDs after merge.")

# ------------------------------------------------------------
# 4. Verify identical test encounters across models
# ------------------------------------------------------------

model_keys = list(
    pred[["Method", "Model"]]
    .drop_duplicates()
    .itertuples(index=False, name=None)
)

expected_models = 15

if len(model_keys) != expected_models:
    raise ValueError(
        f"Expected 15 model groups, found {len(model_keys)}."
    )

reference_encounters = set(
    pred[
        (pred["Method"] == REFERENCE_METHOD)
        & (pred["Model"] == REFERENCE_MODEL)
    ]["encounter_id"]
)

for method, model in model_keys:

    group_encounters = set(
        pred[
            (pred["Method"] == method)
            & (pred["Model"] == model)
        ]["encounter_id"]
    )

    if group_encounters != reference_encounters:
        raise ValueError(
            f"Encounter mismatch: {method} — {model}"
        )

print("Model groups:", len(model_keys))
print("Common test encounters:", len(reference_encounters))
print("Unique test patients:", test["patient_nbr"].nunique())

# ------------------------------------------------------------
# 5. Build aligned prediction matrix
# ------------------------------------------------------------

base = (
    test[
        ["encounter_id", "patient_nbr", "target_30d"]
    ]
    .sort_values("encounter_id")
    .reset_index(drop=True)
)

probability_columns = {}

for method, model in model_keys:

    group = pred[
        (pred["Method"] == method)
        & (pred["Model"] == model)
    ][["encounter_id", "Predicted_Probability"]]

    group = group.rename(
        columns={
            "Predicted_Probability": f"{method}|||{model}"
        }
    )

    base = base.merge(
        group,
        on="encounter_id",
        how="left",
        validate="one_to_one"
    )

    probability_columns[(method, model)] = (
        f"{method}|||{model}"
    )

for column in probability_columns.values():

    if base[column].isna().any():
        raise ValueError(
            f"Missing probabilities in {column}"
        )

# ------------------------------------------------------------
# 6. Load development-selected thresholds
# ------------------------------------------------------------

selected_thresholds = metrics[
    metrics["Threshold_Type"] == "Development-selected"
].copy()

threshold_lookup = {}

for _, row in selected_thresholds.iterrows():

    key = (row["Method"], row["Model"])

    threshold_lookup[key] = float(row["Threshold"])

if len(threshold_lookup) != 15:
    raise ValueError(
        f"Expected 15 selected thresholds, found {len(threshold_lookup)}."
    )

print("\nDevelopment-selected thresholds loaded.")

# ------------------------------------------------------------
# 7. Prepare patient clusters
# ------------------------------------------------------------

y = base["target_30d"].to_numpy(dtype=int)
patient_ids = base["patient_nbr"].to_numpy()

unique_patients = np.unique(patient_ids)

patient_rows = {
    patient: np.flatnonzero(patient_ids == patient)
    for patient in unique_patients
}

probabilities = {
    key: base[column].to_numpy(dtype=float)
    for key, column in probability_columns.items()
}

if len(np.unique(y)) != 2:
    raise ValueError("Both target classes are required.")

# ------------------------------------------------------------
# 8. Metric function
# ------------------------------------------------------------

def calculate_model_metrics(y_true, prob, threshold):

    predicted = (prob >= threshold).astype(int)

    return {
        "ROC_AUC": roc_auc_score(y_true, prob),
        "PR_AUC": average_precision_score(y_true, prob),
        "F1": f1_score(
            y_true,
            predicted,
            zero_division=0
        )
    }


# ------------------------------------------------------------
# 9. Point estimates
# ------------------------------------------------------------

reference_key = (
    REFERENCE_METHOD,
    REFERENCE_MODEL
)

reference_threshold = threshold_lookup[reference_key]

reference_point = calculate_model_metrics(
    y,
    probabilities[reference_key],
    reference_threshold
)

print("\nReference model:")
print(reference_key)
print(reference_point)

comparison_keys = [
    key for key in model_keys
    if key != reference_key
]

# ------------------------------------------------------------
# 10. Paired patient-cluster bootstrap
# ------------------------------------------------------------

bootstrap_differences = {
    key: {
        metric: []
        for metric in ["ROC_AUC", "PR_AUC", "F1"]
    }
    for key in comparison_keys
}

valid_replicates = 0

print("\nStarting paired bootstrap...")

for b in range(N_BOOTSTRAPS):

    # Sample patients with replacement.
    sampled_patients = rng.choice(
        unique_patients,
        size=len(unique_patients),
        replace=True
    )

    # Keep all encounters for every selected patient.
    sampled_indices = np.concatenate([
        patient_rows[patient]
        for patient in sampled_patients
    ])

    y_b = y[sampled_indices]

    if len(np.unique(y_b)) < 2:
        continue

    reference_prob_b = probabilities[
        reference_key
    ][sampled_indices]

    reference_metrics_b = calculate_model_metrics(
        y_b,
        reference_prob_b,
        reference_threshold
    )

    for key in comparison_keys:

        comparison_prob_b = probabilities[key][sampled_indices]

        comparison_metrics_b = calculate_model_metrics(
            y_b,
            comparison_prob_b,
            threshold_lookup[key]
        )

        for metric in ["ROC_AUC", "PR_AUC", "F1"]:

            difference = (
                reference_metrics_b[metric]
                - comparison_metrics_b[metric]
            )

            bootstrap_differences[key][metric].append(
                difference
            )

    valid_replicates += 1

    if (b + 1) % 100 == 0:
        print(
            f"Completed {b + 1}/{N_BOOTSTRAPS}",
            flush=True
        )

print("Valid bootstrap replicates:", valid_replicates)

# ------------------------------------------------------------
# 11. Calculate paired differences and confidence intervals
# ------------------------------------------------------------

alpha = 1.0 - CI_LEVEL
results = []

for key in comparison_keys:

    comparison_point = calculate_model_metrics(
        y,
        probabilities[key],
        threshold_lookup[key]
    )

    for metric in ["ROC_AUC", "PR_AUC", "F1"]:

        point_difference = (
            reference_point[metric]
            - comparison_point[metric]
        )

        values = np.asarray(
            bootstrap_differences[key][metric]
        )

        if len(values) < 100:
            raise ValueError(
                f"Insufficient valid bootstrap samples for {key}, {metric}"
            )

        lower, upper = np.quantile(
            values,
            [alpha / 2, 1 - alpha / 2]
        )

        # Two-sided bootstrap sign-based p-value approximation.
        p_value = min(
            1.0,
            2.0 * min(
                (np.sum(values <= 0) + 1) / (len(values) + 1),
                (np.sum(values >= 0) + 1) / (len(values) + 1)
            )
        )

        results.append({
            "Reference_Model": "Baseline XGBoost",
            "Comparison_Method": key[0],
            "Comparison_Model": key[1],
            "Metric": metric,
            "Reference_Score": reference_point[metric],
            "Comparison_Score": comparison_point[metric],
            "Difference_Reference_Minus_Comparison": point_difference,
            "CI_Lower": lower,
            "CI_Upper": upper,
            "Bootstrap_p_value_approx": p_value,
            "Valid_Bootstrap_Replicates": valid_replicates
        })

# ------------------------------------------------------------
# 12. Save results
# ------------------------------------------------------------

results_df = pd.DataFrame(results)

results_df["CI_Excludes_Zero"] = (
    (results_df["CI_Lower"] > 0)
    | (results_df["CI_Upper"] < 0)
)

results_df.to_csv(
    OUTPUT_PATH,
    index=False
)

print("\n" + "=" * 70)
print("EXPERIMENT 23 COMPLETED")
print("=" * 70)

print("\nResults:")
print(
    results_df[
        [
            "Comparison_Method",
            "Comparison_Model",
            "Metric",
            "Difference_Reference_Minus_Comparison",
            "CI_Lower",
            "CI_Upper",
            "Bootstrap_p_value_approx",
            "CI_Excludes_Zero"
        ]
    ].round(5).to_string(index=False)
)

print("\nSaved:", OUTPUT_PATH)

print(
    "\nPositive difference means Baseline XGBoost "
    "has the higher metric."
)

print(
    "\nA 95% confidence interval excluding zero "
    "indicates evidence of a difference at the "
    "approximate 5% level."
)

print(
    "\nP-values are bootstrap sign-based approximations "
    "and are not adjusted for multiple comparisons."
)

