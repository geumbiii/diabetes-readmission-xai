
from pathlib import Path
import json
import warnings

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# ============================================================
# EXPERIMENT 29: INTEGRATED XAI COMPARISON
# ============================================================

ROOT = Path("/mmfs1/scratch/geumbi.lee/diabetes_xai")
RESULTS = ROOT / "results"

INPUTS = {
    "shap": RESULTS / "24_shap/24_shap_global_importance_18_features.csv",
    "lime": RESULTS / "26_lime/26_lime_global_importance_18_features.csv",
    "pfi": RESULTS / "28_permutation_importance/28_permutation_importance_summary.csv",
    "pdp": RESULTS / "27_partial_dependence/27_pdp_values.csv",
}

OUT = RESULTS / "29_integrated_xai"
FIGURES = OUT / "figures"

EXPECTED_FEATURE_COUNT = 18
LOW_CATEGORY_COUNT_WARNING = 100

SHAP_FEATURE = "Mean_Abs_Grouped_SHAP"
LIME_FEATURE = "Mean_Abs_LIME_Weight"
PFI_FEATURE = "Mean_PR_AUC_Drop"


def load_inputs():
    for name, path in INPUTS.items():
        if not path.exists():
            raise FileNotFoundError(f"Missing input file: {path}")

    shap = pd.read_csv(INPUTS["shap"])
    lime = pd.read_csv(INPUTS["lime"])
    pfi = pd.read_csv(INPUTS["pfi"])
    pdp = pd.read_csv(INPUTS["pdp"])

    required = {
        "shap": {"Feature", "Rank", SHAP_FEATURE},
        "lime": {"Feature", "Rank", LIME_FEATURE},
        "pfi": {"Feature", "Importance_Rank", PFI_FEATURE},
        "pdp": {
            "Feature",
            "Feature_Type",
            "Feature_Value",
            "Mean_Predicted_Probability",
            "Reference_Sample_Size",
        },
    }

    frames = {
        "shap": shap,
        "lime": lime,
        "pfi": pfi,
        "pdp": pdp,
    }

    for name, df in frames.items():
        missing = required[name] - set(df.columns)
        if missing:
            raise ValueError(
                f"{name}: missing columns {sorted(missing)}"
            )

    return shap, lime, pfi, pdp


def build_importance_comparison(shap, lime, pfi):
    shap = shap[
        ["Feature", "Rank", SHAP_FEATURE]
    ].copy()

    shap = shap.rename(columns={
        "Rank": "SHAP_Rank",
        SHAP_FEATURE: "Mean_Abs_SHAP",
    })

    lime = lime[
        ["Feature", "Rank", LIME_FEATURE]
    ].copy()

    lime = lime.rename(columns={
        "Rank": "LIME_Rank",
        LIME_FEATURE: "Mean_Abs_LIME",
    })

    pfi = pfi[
        ["Feature", "Importance_Rank", PFI_FEATURE]
    ].copy()

    pfi = pfi.rename(columns={
        "Importance_Rank": "PFI_Rank",
        PFI_FEATURE: "Mean_PR_AUC_Drop",
    })

    for name, df in [
        ("SHAP", shap),
        ("LIME", lime),
        ("PFI", pfi),
    ]:
        if df["Feature"].duplicated().any():
            raise ValueError(
                f"{name}: duplicate feature names detected"
            )

    merged = shap.merge(
        lime,
        on="Feature",
        how="outer",
        validate="one_to_one",
    )

    merged = merged.merge(
        pfi,
        on="Feature",
        how="outer",
        validate="one_to_one",
    )

    if len(merged) != EXPECTED_FEATURE_COUNT:
        raise ValueError(
            f"Expected {EXPECTED_FEATURE_COUNT} features, "
            f"found {len(merged)}"
        )

    rank_columns = [
        "SHAP_Rank",
        "LIME_Rank",
        "PFI_Rank",
    ]

    if merged[rank_columns].isna().any().any():
        raise ValueError("Missing feature ranks detected")

    for col in rank_columns:
        merged[col] = pd.to_numeric(
            merged[col],
            errors="raise",
        )

    merged["Mean_Rank"] = merged[rank_columns].mean(axis=1)
    merged["Median_Rank"] = merged[rank_columns].median(axis=1)
    merged["Rank_Std"] = merged[rank_columns].std(
        axis=1,
        ddof=0,
    )
    merged["Best_Rank"] = merged[rank_columns].min(axis=1)
    merged["Worst_Rank"] = merged[rank_columns].max(axis=1)
    merged["Rank_Range"] = (
        merged["Worst_Rank"] - merged["Best_Rank"]
    )

    merged["Top_3_Method_Count"] = (
        merged[rank_columns].le(3).sum(axis=1)
    )

    merged["Top_5_Method_Count"] = (
        merged[rank_columns].le(5).sum(axis=1)
    )

    def agreement_label(row):
        count = row["Top_3_Method_Count"]

        if count == 3:
            return "Consistently Top 3"
        elif count == 2:
            return "Top 3 in Two Methods"
        elif count == 1:
            return "Top 3 in One Method"

        return "Not Top 3"

    merged["Agreement"] = merged.apply(
        agreement_label,
        axis=1,
    )

    merged = merged.sort_values(
        ["Mean_Rank", "Worst_Rank", "Feature"]
    ).reset_index(drop=True)

    merged.insert(
        0,
        "Consensus_Rank",
        np.arange(1, len(merged) + 1),
    )

    return merged


def build_pdp_interpretation(pdp):
    records = []

    for feature, group in pdp.groupby(
        "Feature",
        sort=False,
    ):
        group = group.copy()

        group["Mean_Predicted_Probability"] = pd.to_numeric(
            group["Mean_Predicted_Probability"],
            errors="raise",
        )

        probabilities = group[
            "Mean_Predicted_Probability"
        ].to_numpy()

        feature_type = str(
            group.iloc[0]["Feature_Type"]
        ).lower()

        min_idx = int(np.argmin(probabilities))
        max_idx = int(np.argmax(probabilities))

        min_row = group.iloc[min_idx]
        max_row = group.iloc[max_idx]

        record = {
            "Feature": feature,
            "Feature_Type": group.iloc[0]["Feature_Type"],
            "Grid_Points": len(group),
            "Minimum_Predicted_Probability": float(
                probabilities.min()
            ),
            "Maximum_Predicted_Probability": float(
                probabilities.max()
            ),
            "Probability_Range": float(
                probabilities.max() - probabilities.min()
            ),
            "Reference_Sample_Size": int(
                group["Reference_Sample_Size"].iloc[0]
            ),
        }

        if feature_type == "numeric":
            group = group.sort_values("Feature_Value")

            first_row = group.iloc[0]
            last_row = group.iloc[-1]

            first_probability = float(
                first_row["Mean_Predicted_Probability"]
            )

            last_probability = float(
                last_row["Mean_Predicted_Probability"]
            )

            record.update({
                "First_Grid_Value": first_row["Feature_Value"],
                "Last_Grid_Value": last_row["Feature_Value"],
                "First_Predicted_Probability": first_probability,
                "Last_Predicted_Probability": last_probability,
                "Endpoint_Probability_Change": (
                    last_probability - first_probability
                ),
                "Minimum_Category_Count": np.nan,
                "Low_Support_Category_Count": 0,
                "Minimum_Probability_Category": np.nan,
                "Maximum_Probability_Category": np.nan,
                "Interpretation_Note": (
                    "Numeric PDP: endpoint change compares the first "
                    "and last grid values. PDP describes average model "
                    "predictions, not causal effects."
                ),
            })

        elif feature_type == "categorical":
            counts = pd.to_numeric(
                group["Development_Category_Count"],
                errors="coerce",
            )

            min_category = (
                min_row["Category_Label"]
                if pd.notna(min_row["Category_Label"])
                else min_row["Feature_Value"]
            )

            max_category = (
                max_row["Category_Label"]
                if pd.notna(max_row["Category_Label"])
                else max_row["Feature_Value"]
            )

            record.update({
                "First_Grid_Value": np.nan,
                "Last_Grid_Value": np.nan,
                "First_Predicted_Probability": np.nan,
                "Last_Predicted_Probability": np.nan,

                # Categorical codes have no meaningful endpoint order.
                "Endpoint_Probability_Change": np.nan,

                "Minimum_Category_Count": (
                    float(counts.min())
                    if counts.notna().any()
                    else np.nan
                ),

                "Low_Support_Category_Count": int(
                    (counts < LOW_CATEGORY_COUNT_WARNING).sum()
                ),

                "Minimum_Probability_Category": str(
                    min_category
                ),

                "Maximum_Probability_Category": str(
                    max_category
                ),

                "Interpretation_Note": (
                    "Categorical PDP: probability range compares "
                    "the highest and lowest category predictions. "
                    "Category codes are nominal labels, not an "
                    "ordinal scale. Low-frequency categories "
                    "require cautious interpretation."
                ),
            })

        else:
            raise ValueError(
                f"Unknown feature type for {feature}: {feature_type}"
            )

        records.append(record)

    return pd.DataFrame(records)


def build_consensus_summary(comparison):
    records = []

    records.append({
        "Summary_Item": "Total_Features",
        "Value": len(comparison),
        "Interpretation": (
            "Number of features compared across SHAP, LIME, and PFI."
        ),
    })

    records.append({
        "Summary_Item": "Features_Top3_In_All_Methods",
        "Value": int(
            (comparison["Top_3_Method_Count"] == 3).sum()
        ),
        "Interpretation": (
            "Features ranked in the top three by all three methods."
        ),
    })

    records.append({
        "Summary_Item": "Features_Top5_In_All_Methods",
        "Value": int(
            (comparison["Top_5_Method_Count"] == 3).sum()
        ),
        "Interpretation": (
            "Features ranked in the top five by all three methods."
        ),
    })

    for _, row in comparison.iterrows():
        records.append({
            "Summary_Item": f"Feature_{row['Feature']}",
            "Value": int(row["Consensus_Rank"]),
            "Interpretation": (
                f"Mean rank={row['Mean_Rank']:.2f}; "
                f"SHAP={int(row['SHAP_Rank'])}, "
                f"LIME={int(row['LIME_Rank'])}, "
                f"PFI={int(row['PFI_Rank'])}; "
                f"{row['Agreement']}."
            ),
        })

    return pd.DataFrame(records)


def plot_rank_comparison(comparison):
    plot_df = comparison.head(12).copy()

    fig, ax = plt.subplots(figsize=(12, 8))

    methods = [
        ("SHAP_Rank", "SHAP"),
        ("LIME_Rank", "LIME"),
        ("PFI_Rank", "PFI"),
    ]

    y = np.arange(len(plot_df))

    for column, label in methods:
        ax.plot(
            plot_df[column],
            y,
            marker="o",
            linewidth=1.8,
            label=label,
        )

    ax.set_yticks(y)
    ax.set_yticklabels(plot_df["Feature"])
    ax.invert_yaxis()
    ax.invert_xaxis()

    ax.set_xlabel("Importance Rank (1 = Most Important)")
    ax.set_title("Integrated XAI Feature Rank Comparison")
    ax.grid(axis="x", alpha=0.3)
    ax.legend()

    fig.tight_layout()

    fig.savefig(
        FIGURES / "29_xai_rank_comparison.png",
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)


def plot_numeric_pdp(pdp):
    numeric = pdp[
        pdp["Feature_Type"].str.lower() == "numeric"
    ].copy()

    features = numeric["Feature"].drop_duplicates().tolist()

    if not features:
        warnings.warn("No numeric PDP features found")
        return

    fig, axes = plt.subplots(
        len(features),
        1,
        figsize=(9, 3.2 * len(features)),
        squeeze=False,
    )

    for ax, feature in zip(axes[:, 0], features):
        group = numeric[
            numeric["Feature"] == feature
        ].sort_values("Feature_Value")

        ax.plot(
            group["Feature_Value"],
            group["Mean_Predicted_Probability"],
            marker="o",
            linewidth=1.8,
        )

        ax.set_title(feature)
        ax.set_xlabel("Feature Value")
        ax.set_ylabel("Mean Predicted Probability")
        ax.grid(alpha=0.3)

    fig.suptitle(
        "Partial Dependence Patterns — Numeric Features",
        y=1.002,
    )

    fig.tight_layout()

    fig.savefig(
        FIGURES / "29_pdp_numeric_patterns.png",
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)


def plot_categorical_pdp(pdp):
    categorical = pdp[
        pdp["Feature_Type"].str.lower() == "categorical"
    ].copy()

    if categorical.empty:
        warnings.warn("No categorical PDP features found")
        return

    for feature, group in categorical.groupby(
        "Feature",
        sort=False,
    ):
        group = group.copy()

        group["Category_Label"] = group[
            "Category_Label"
        ].fillna(group["Feature_Value"].astype(str))

        labels = group["Category_Label"].astype(str)
        values = group["Mean_Predicted_Probability"]

        fig, ax = plt.subplots(figsize=(11, 5))

        bars = ax.bar(labels, values)

        counts = pd.to_numeric(
            group["Development_Category_Count"],
            errors="coerce",
        )

        for bar, count in zip(bars, counts):
            if pd.notna(count):
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    bar.get_height(),
                    f"n={int(count)}",
                    ha="center",
                    va="bottom",
                    fontsize=7,
                    rotation=45,
                )

        ax.set_title(
            f"PDP: {feature} — Categories Are Nominal"
        )

        ax.set_xlabel("Category")
        ax.set_ylabel("Mean Predicted Probability")
        ax.tick_params(axis="x", rotation=45)
        ax.grid(axis="y", alpha=0.3)

        fig.tight_layout()

        safe_name = feature.replace("/", "_")

        fig.savefig(
            FIGURES / f"29_pdp_categorical_{safe_name}.png",
            dpi=300,
            bbox_inches="tight",
        )

        plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print("EXPERIMENT 29: INTEGRATED XAI COMPARISON")
    print("=" * 70)

    shap, lime, pfi, pdp = load_inputs()

    print("\n[1] Input files loaded")
    print(f"SHAP: {len(shap)} features")
    print(f"LIME: {len(lime)} features")
    print(f"PFI:  {len(pfi)} features")
    print(f"PDP:  {len(pdp)} grid rows")

    comparison = build_importance_comparison(
        shap,
        lime,
        pfi,
    )

    pdp_summary = build_pdp_interpretation(pdp)

    consensus = build_consensus_summary(comparison)

    comparison.to_csv(
        OUT / "29_integrated_xai_comparison.csv",
        index=False,
    )

    pdp.to_csv(
        OUT / "29_pdp_interpretation.csv",
        index=False,
    )

    pdp_summary.to_csv(
        OUT / "29_pdp_feature_summary.csv",
        index=False,
    )

    consensus.to_csv(
        OUT / "29_xai_consensus_summary.csv",
        index=False,
    )

    print("\n[2] CSV outputs saved")

    plot_rank_comparison(comparison)
    plot_numeric_pdp(pdp)
    plot_categorical_pdp(pdp)

    print("[3] Figures saved")

    config = {
        "experiment": 29,
        "name": "Integrated XAI Comparison",
        "methods": ["SHAP", "LIME", "PFI", "PDP"],
        "importance_comparison_methods": [
            "SHAP",
            "LIME",
            "PFI",
        ],
        "features_compared": len(comparison),
        "pdp_grid_rows": len(pdp),
        "pdp_reference_sample_size": (
            int(pdp["Reference_Sample_Size"].iloc[0])
            if pd.notna(
                pdp["Reference_Sample_Size"].iloc[0]
            )
            else None
        ),
        "rank_aggregation": (
            "Arithmetic mean of SHAP, LIME, and PFI ranks. "
            "Lower mean rank indicates greater consensus importance."
        ),
        "pdp_interpretation": (
            "PDP is analyzed separately because it provides prediction "
            "patterns rather than a directly comparable feature-importance rank."
        ),
        "categorical_warning": (
            "Categorical codes are nominal labels, not ordinal values. "
            "Categorical endpoint probability change is not calculated."
        ),
        "low_support_category_threshold": LOW_CATEGORY_COUNT_WARNING,
        "input_files": {
            name: str(path.relative_to(ROOT))
            for name, path in INPUTS.items()
        },
        "causal_warning": (
            "All explanation methods describe model behavior "
            "and do not establish causal effects."
        ),
        "independent_test_reused": False,
        "model_retrained": False,
    }

    with open(
        OUT / "29_integrated_xai_config.json",
        "w",
    ) as f:
        json.dump(config, f, indent=4)

    print("\n[4] Consensus ranking")

    print(
        comparison[
            [
                "Consensus_Rank",
                "Feature",
                "SHAP_Rank",
                "LIME_Rank",
                "PFI_Rank",
                "Mean_Rank",
                "Agreement",
            ]
        ].to_string(index=False)
    )

    print("\n[5] PDP summary")

    print(
        pdp_summary[
            [
                "Feature",
                "Feature_Type",
                "Endpoint_Probability_Change",
                "Probability_Range",
                "Minimum_Probability_Category",
                "Maximum_Probability_Category",
                "Low_Support_Category_Count",
            ]
        ].to_string(index=False)
    )

    categorical_rows = pdp_summary[
        pdp_summary["Feature_Type"].str.lower() == "categorical"
    ]

    if not categorical_rows.empty:
        if categorical_rows[
            "Endpoint_Probability_Change"
        ].notna().any():
            raise AssertionError(
                "Categorical endpoint change must be NaN"
            )

    print("\n" + "=" * 70)
    print("EXPERIMENT 29 COMPLETED.")
    print(f"Output directory: {OUT}")
    print("=" * 70)


if __name__ == "__main__":
    main()
