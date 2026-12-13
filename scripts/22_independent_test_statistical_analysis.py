# ============================================================
# Experiment 22: Independent Test Statistical Analysis
# ============================================================

import os
import json
import warnings

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    precision_recall_curve
)
from sklearn.calibration import calibration_curve

warnings.filterwarnings("ignore")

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

DEV_PATH = os.path.join(
    RES, "development_data.csv"
)

OUTPUT_CI = os.path.join(
    RES, "22_bootstrap_confidence_intervals.csv"
)

OUTPUT_CM = os.path.join(
    RES, "22_confusion_matrices.csv"
)

OUTPUT_AUDIT = os.path.join(
    RES, "22_patient_overlap_audit.json"
)

FIG_DIR = os.path.join(
    RES, "figures_22"
)

os.makedirs(FIG_DIR, exist_ok=True)

rng = np.random.default_rng(SEED)

# ------------------------------------------------------------
# 2. Load data
# ------------------------------------------------------------

print("=" * 65)
print("EXPERIMENT 22: STATISTICAL ANALYSIS")
print("=" * 65)

pred = pd.read_csv(PRED_PATH)
test = pd.read_csv(TEST_PATH)
development = pd.read_csv(DEV_PATH)

required_pred = {
    "encounter_id",
    "target_30d",
    "Method",
    "Model",
    "Predicted_Probability"
}

required_test = {
    "encounter_id",
    "patient_nbr",
    "target_30d"
}

if not required_pred.issubset(pred.columns):
    raise ValueError(
        f"Prediction file missing: {required_pred - set(pred.columns)}"
    )

if not required_test.issubset(test.columns):
    raise ValueError(
        f"Test file missing: {required_test - set(test.columns)}"
    )

if "patient_nbr" not in development.columns:
    raise ValueError(
        "development_data.csv must contain patient_nbr."
    )

if test["encounter_id"].duplicated().any():
    raise ValueError("Duplicate encounter_id in test data.")

if pred.duplicated(
    ["encounter_id", "Method", "Model"]
).any():
    raise ValueError("Duplicate model prediction rows.")

# Attach patient IDs to predictions.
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
    raise ValueError(
        "Some predictions could not be matched to patient_nbr."
    )

# Verify target agreement.
target_lookup = test[
    ["encounter_id", "target_30d"]
].rename(columns={"target_30d": "test_target"})

pred = pred.merge(
    target_lookup,
    on="encounter_id",
    how="left",
    validate="many_to_one"
)

if not (
    pred["target_30d"].to_numpy()
    == pred["test_target"].to_numpy()
).all():
    raise ValueError("Prediction targets do not match test targets.")

pred.drop(columns=["test_target"], inplace=True)

print("Prediction rows:", len(pred))
print("Test encounters:", len(test))
print("Unique test patients:", test["patient_nbr"].nunique())

# ------------------------------------------------------------
# 3. Patient-level overlap audit
# ------------------------------------------------------------

dev_patients = set(
    development["patient_nbr"].dropna().unique()
)

test_patients = set(
    test["patient_nbr"].dropna().unique()
)

overlap = dev_patients.intersection(test_patients)

audit = {
    "development_unique_patients": len(dev_patients),
    "independent_test_unique_patients": len(test_patients),
    "overlapping_patients": len(overlap),
    "patient_overlap_detected": len(overlap) > 0,
    "independent_test_used_for_training": False,
    "independent_test_used_for_threshold_tuning": False
}

with open(OUTPUT_AUDIT, "w") as f:
    json.dump(audit, f, indent=2)

print("\nPATIENT OVERLAP AUDIT")
print(json.dumps(audit, indent=2))

if overlap:
    raise ValueError(
        "Patient overlap detected between development and test data. "
        "Investigate before interpreting independent test results."
    )

# ------------------------------------------------------------
# 4. Metric calculation
# ------------------------------------------------------------

def calculate_metrics(y, p, threshold):

    y = np.asarray(y).astype(int)
    p = np.asarray(p).astype(float)

    labels = (p >= threshold).astype(int)

    return {
        "Accuracy": accuracy_score(y, labels),
        "Precision": precision_score(
            y, labels, zero_division=0
        ),
        "Recall": recall_score(
            y, labels, zero_division=0
        ),
        "F1": f1_score(
            y, labels, zero_division=0
        ),
        "ROC_AUC": roc_auc_score(y, p),
        "PR_AUC": average_precision_score(y, p),
        "Brier_Score": brier_score_loss(y, p)
    }


# ------------------------------------------------------------
# 5. Patient-cluster bootstrap
# ------------------------------------------------------------

def cluster_bootstrap(y, p, patient_ids, threshold):

    y = np.asarray(y).astype(int)
    p = np.asarray(p).astype(float)
    patient_ids = np.asarray(patient_ids)

    unique_patients = np.unique(patient_ids)

    patient_rows = {
        patient: np.flatnonzero(patient_ids == patient)
        for patient in unique_patients
    }

    point_estimates = calculate_metrics(
        y, p, threshold
    )

    bootstrap_values = {
        metric: []
        for metric in point_estimates
    }

    valid_replicates = 0

    for b in range(N_BOOTSTRAPS):

        sampled_patients = rng.choice(
            unique_patients,
            size=len(unique_patients),
            replace=True
        )

        # Repeatedly sampled patients contribute all their
        # encounters each time they are selected.
        sampled_indices = np.concatenate([
            patient_rows[patient]
            for patient in sampled_patients
        ])

        y_b = y[sampled_indices]
        p_b = p[sampled_indices]

        if len(np.unique(y_b)) < 2:
            continue

        metrics_b = calculate_metrics(
            y_b,
            p_b,
            threshold
        )

        for metric, value in metrics_b.items():
            bootstrap_values[metric].append(value)

        valid_replicates += 1

    alpha = 1.0 - CI_LEVEL

    rows = []

    for metric, estimate in point_estimates.items():

        values = np.asarray(
            bootstrap_values[metric]
        )

        if len(values) < 100:
            lower = np.nan
            upper = np.nan
        else:
            lower, upper = np.quantile(
                values,
                [alpha / 2, 1 - alpha / 2]
            )

        rows.append({
            "Metric": metric,
            "Estimate": estimate,
            "CI_Lower": lower,
            "CI_Upper": upper,
            "Valid_Bootstrap_Replicates": valid_replicates
        })

    return rows


# ------------------------------------------------------------
# 6. Analyze each model
# ------------------------------------------------------------

ci_rows = []
cm_rows = []

group_columns = ["Method", "Model"]

for (method, model), group in pred.groupby(
    group_columns,
    sort=True
):

    print(
        f"\nAnalyzing {method} — {model}",
        flush=True
    )

    group = group.sort_values("encounter_id")

    y = group["target_30d"].to_numpy(dtype=int)

    p = group[
        "Predicted_Probability"
    ].to_numpy(dtype=float)

    patients = group["patient_nbr"].to_numpy()

    if len(np.unique(y)) != 2:
        raise ValueError(
            f"Both target classes required: {method}, {model}"
        )

    if not np.isfinite(p).all():
        raise ValueError(
            f"Non-finite predictions: {method}, {model}"
        )

    if np.min(p) < 0 or np.max(p) > 1:
        raise ValueError(
            f"Invalid probability range: {method}, {model}"
        )

    # Thresholds from Experiment 21.
    threshold_rows = group

    # Each model has two threshold settings in the
    # Experiment 21 metrics file.
    original_metrics = pd.read_csv(
        os.path.join(RES, "21_independent_test_metrics.csv")
    )

    selected = original_metrics[
        (original_metrics["Method"] == method)
        & (original_metrics["Model"] == model)
    ]

    for _, threshold_record in selected.iterrows():

        threshold_type = threshold_record["Threshold_Type"]
        threshold = float(threshold_record["Threshold"])

        bootstrap_rows = cluster_bootstrap(
            y,
            p,
            patients,
            threshold
        )

        for row in bootstrap_rows:

            ci_rows.append({
                "Method": method,
                "Model": model,
                "Threshold_Type": threshold_type,
                "Threshold": threshold,
                **row
            })

        # Confusion matrix
        labels = (p >= threshold).astype(int)

        tn, fp, fn, tp = confusion_matrix(
            y,
            labels,
            labels=[0, 1]
        ).ravel()

        cm_rows.append({
            "Method": method,
            "Model": model,
            "Threshold_Type": threshold_type,
            "Threshold": threshold,
            "TN": int(tn),
            "FP": int(fp),
            "FN": int(fn),
            "TP": int(tp)
        })

# ------------------------------------------------------------
# 7. Save tables
# ------------------------------------------------------------

ci_df = pd.DataFrame(ci_rows)
cm_df = pd.DataFrame(cm_rows)

ci_df.to_csv(OUTPUT_CI, index=False)
cm_df.to_csv(OUTPUT_CM, index=False)

print("\nSaved:")
print(OUTPUT_CI)
print(OUTPUT_CM)
print(OUTPUT_AUDIT)

# ------------------------------------------------------------
# 8. Precision-Recall curves
# ------------------------------------------------------------

for method in pred["Method"].unique():

    plt.figure(figsize=(8, 6))

    subset = pred[pred["Method"] == method]

    for model in subset["Model"].unique():

        group = subset[subset["Model"] == model]

        y = group["target_30d"].to_numpy(dtype=int)
        p = group["Predicted_Probability"].to_numpy(dtype=float)

        precision, recall, _ = precision_recall_curve(y, p)

        ap = average_precision_score(y, p)

        plt.plot(
            recall,
            precision,
            label=f"{model} (AP={ap:.3f})"
        )

    prevalence = test["target_30d"].mean()

    plt.axhline(
        prevalence,
        linestyle="--",
        label=f"Positive prevalence={prevalence:.3f}"
    )

    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title(f"Independent Test Precision-Recall Curve — {method}")
    plt.legend(fontsize=8)
    plt.grid(alpha=0.25)
    plt.tight_layout()

    path = os.path.join(
        FIG_DIR,
        f"22_precision_recall_{method.lower().replace(' ', '_')}.png"
    )

    plt.savefig(path, dpi=300)
    plt.close()

# ------------------------------------------------------------
# 9. Calibration curves
# ------------------------------------------------------------

for method in pred["Method"].unique():

    plt.figure(figsize=(8, 6))

    subset = pred[pred["Method"] == method]

    for model in subset["Model"].unique():

        group = subset[subset["Model"] == model]

        y = group["target_30d"].to_numpy(dtype=int)
        p = group["Predicted_Probability"].to_numpy(dtype=float)

        fraction_positive, mean_predicted = calibration_curve(
            y,
            p,
            n_bins=10,
            strategy="quantile"
        )

        plt.plot(
            mean_predicted,
            fraction_positive,
            marker="o",
            label=model
        )

    plt.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        label="Perfect calibration"
    )

    plt.xlabel("Mean predicted probability")
    plt.ylabel("Observed positive fraction")
    plt.title(f"Independent Test Calibration — {method}")
    plt.legend(fontsize=8)
    plt.grid(alpha=0.25)
    plt.tight_layout()

    path = os.path.join(
        FIG_DIR,
        f"22_calibration_{method.lower().replace(' ', '_')}.png"
    )

    plt.savefig(path, dpi=300)
    plt.close()

# ------------------------------------------------------------
# 10. Final summary
# ------------------------------------------------------------

print("\n" + "=" * 65)
print("EXPERIMENT 22 COMPLETED")
print("=" * 65)

print("\nBootstrap CI summary:")
print(
    ci_df[
        (ci_df["Threshold_Type"] == "Development-selected")
        & (ci_df["Metric"].isin([
            "ROC_AUC",
            "PR_AUC",
            "Brier_Score",
            "Precision",
            "Recall",
            "F1"
        ]))
    ][[
        "Method",
        "Model",
        "Metric",
        "Estimate",
        "CI_Lower",
        "CI_Upper"
    ]]
    .round(4)
    .to_string(index=False)
)

print("\nConfusion matrices:")
print(cm_df.to_string(index=False))

print("\nFigures saved to:", FIG_DIR)
print("Independent test data was not used for model or threshold tuning.")
