
# ============================================================
# 15. Explainable AI Analysis
# SHAP + LIME + Permutation Feature Importance
# ============================================================

import os
import gc
import json
import argparse
import warnings

import numpy as np
import pandas as pd
import joblib
import torch
import torch.nn as nn

import shap

from lime.lime_tabular import LimeTabularExplainer

from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OrdinalEncoder
from sklearn.compose import ColumnTransformer
from sklearn.metrics import average_precision_score

warnings.filterwarnings("ignore")

# ------------------------------------------------------------
# 1. Configuration
# ------------------------------------------------------------

SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)

BASE_DIR = "/mmfs1/scratch/geumbi.lee/diabetes_xai"

RESULT_DIR = os.path.join(BASE_DIR, "results")
MODEL_DIR = os.path.join(RESULT_DIR, "models")
XAI_DIR = os.path.join(RESULT_DIR, "15_xai")

os.makedirs(XAI_DIR, exist_ok=True)

DEV_PATH = os.path.join(
    RESULT_DIR, "development_data.csv"
)

FOLD_PATH = os.path.join(
    RESULT_DIR, "09_cv_fold_assignments.csv"
)

TARGET_COLUMN = "target_30d"
GROUP_COLUMN = "patient_nbr"
ID_COLUMN = "encounter_id"
FOLD_COLUMN = "fold"

NUMERIC_FEATURES = [
    "number_inpatient",
    "number_outpatient",
    "number_emergency",
    "num_lab_procedures",
    "num_procedures",
    "num_medications",
    "number_diagnoses",
    "time_in_hospital"
]

CATEGORICAL_FEATURES = [
    "discharge_disposition_id",
    "admission_type_id",
    "admission_source_id",
    "max_glu_serum",
    "A1Cresult",
    "age",
    "gender",
    "insulin",
    "diabetesMed",
    "change"
]

FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

CNN_FEATURE_ORDER = [
    "age",
    "gender",
    "admission_type_id",
    "admission_source_id",
    "discharge_disposition_id",
    "time_in_hospital",
    "number_inpatient",
    "number_outpatient",
    "number_emergency",
    "num_lab_procedures",
    "num_procedures",
    "number_diagnoses",
    "num_medications",
    "max_glu_serum",
    "A1Cresult",
    "insulin",
    "diabetesMed",
    "change"
]

MODEL_NAMES = [
    "Logistic Regression",
    "Random Forest",
    "ANN",
    "XGBoost",
    "Hybrid CNN-LSTM"
]

MODEL_FILES = {
    "Logistic Regression": "lr",
    "Random Forest": "rf",
    "ANN": "ann",
    "XGBoost": "xgb",
    "Hybrid CNN-LSTM": "cnn_lstm"
}

DEVICE = torch.device("cpu")

# Smoke-test settings
BACKGROUND_SIZE = 20
SHAP_SAMPLE_SIZE = 30
LIME_SAMPLE_SIZE = 20
LIME_NUM_FEATURES = 18
PFI_REPEATS = 3

# Increase these values for a more extensive analysis.
# Keep the initial test small to estimate runtime.

# ------------------------------------------------------------
# 2. Neural network architectures
# Must match script 11
# ------------------------------------------------------------

class ANN(nn.Module):

    def __init__(self, input_dim):

        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(0.30),

            nn.Linear(128, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(0.30),

            nn.Linear(64, 32),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.Dropout(0.30),

            nn.Linear(32, 1)
        )

    def forward(self, x):
        return self.network(x)


class HybridCNNLSTM(nn.Module):

    def __init__(self, input_features):

        super().__init__()

        self.conv = nn.Conv1d(
            in_channels=1,
            out_channels=64,
            kernel_size=3,
            padding=1
        )

        self.relu = nn.ReLU()
        self.pool = nn.MaxPool1d(kernel_size=2)
        self.dropout = nn.Dropout(0.30)

        self.lstm = nn.LSTM(
            input_size=64,
            hidden_size=64,
            batch_first=True
        )

        self.fc1 = nn.Linear(64, 32)
        self.fc2 = nn.Linear(32, 1)

    def forward(self, x):

        x = x.unsqueeze(1)
        x = self.relu(self.conv(x))
        x = self.pool(x)
        x = self.dropout(x)
        x = x.transpose(1, 2)

        _, (hidden, _) = self.lstm(x)

        x = hidden[-1]
        x = self.relu(self.fc1(x))

        return self.fc2(x)


# ------------------------------------------------------------
# 3. Data loading
# ------------------------------------------------------------

def load_data():

    df = pd.read_csv(
        DEV_PATH,
        low_memory=False
    )

    fold_df = pd.read_csv(FOLD_PATH)

    required = FEATURES + [
        TARGET_COLUMN,
        GROUP_COLUMN,
        ID_COLUMN
    ]

    missing = [
        col for col in required
        if col not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing development columns: {missing}"
        )

    df = df.merge(
        fold_df[
            [ID_COLUMN, GROUP_COLUMN, FOLD_COLUMN]
        ],
        on=[ID_COLUMN, GROUP_COLUMN],
        how="left",
        validate="one_to_one"
    )

    if df[FOLD_COLUMN].isna().any():
        raise ValueError("Missing fold assignments.")

    df[FOLD_COLUMN] = df[FOLD_COLUMN].astype(int)
    df[TARGET_COLUMN] = df[TARGET_COLUMN].astype(int)

    return df


# ------------------------------------------------------------
# 4. Prediction wrappers
# ------------------------------------------------------------

def predict_neural(model, X, batch_size=512):

    model.eval()

    X = np.asarray(
        X,
        dtype=np.float32
    )

    predictions = []

    with torch.no_grad():

        for start in range(0, len(X), batch_size):

            xb = torch.tensor(
                X[start:start + batch_size],
                dtype=torch.float32
            ).to(DEVICE)

            logits = model(xb)
            probs = torch.sigmoid(logits)

            predictions.extend(
                probs.cpu().numpy().ravel()
            )

    return np.asarray(predictions)


def load_neural_model(model_name, fold_number, input_dim):

    path = os.path.join(
        MODEL_DIR,
        f"fold_{fold_number}_{MODEL_FILES[model_name]}.pt"
    )

    if not os.path.exists(path):
        raise FileNotFoundError(path)

    checkpoint = torch.load(
        path,
        map_location=DEVICE,
        weights_only=False
    )

    if model_name == "ANN":

        model = ANN(input_dim)

        state_dict = (
            checkpoint["model_state_dict"]
            if isinstance(checkpoint, dict)
            and "model_state_dict" in checkpoint
            else checkpoint
        )

    else:

        model = HybridCNNLSTM(input_dim)

        state_dict = (
            checkpoint["model_state_dict"]
            if isinstance(checkpoint, dict)
            and "model_state_dict" in checkpoint
            else checkpoint
        )

    model.load_state_dict(state_dict)
    model.to(DEVICE)
    model.eval()

    return model


# ------------------------------------------------------------
# 5. Load fold-specific model and preprocessors
# ------------------------------------------------------------

def load_fold_model(model_name, fold_number):

    prefix = f"fold_{fold_number}_"

    ordinal_path = os.path.join(
        MODEL_DIR,
        prefix + "ordinal_preprocessor.joblib"
    )

    xgb_path = os.path.join(
        MODEL_DIR,
        prefix + "xgb_preprocessor.joblib"
    )

    ordinal_preprocessor = joblib.load(ordinal_path)

    xgb_preprocessor = (
        joblib.load(xgb_path)
        if os.path.exists(xgb_path)
        else None
    )

    if model_name in [
        "Logistic Regression",
        "Random Forest"
    ]:

        model_path = os.path.join(
            MODEL_DIR,
            prefix + MODEL_FILES[model_name] + ".joblib"
        )

        model = joblib.load(model_path)

        def predict_fn(raw_X):

            X = pd.DataFrame(
                raw_X,
                columns=FEATURES
            )

            transformed = ordinal_preprocessor.transform(X)

            return model.predict_proba(
                np.asarray(transformed, dtype=np.float32)
            )[:, 1]

        return model, predict_fn, ordinal_preprocessor

    elif model_name == "XGBoost":

        model_path = os.path.join(
            MODEL_DIR,
            prefix + "xgb.joblib"
        )

        model = joblib.load(model_path)

        def predict_fn(raw_X):

            X = pd.DataFrame(
                raw_X,
                columns=FEATURES
            )

            transformed = xgb_preprocessor.transform(X)

            return model.predict_proba(
                np.asarray(transformed, dtype=np.float32)
            )[:, 1]

        return model, predict_fn, xgb_preprocessor

    elif model_name == "ANN":

        model = load_neural_model(
            model_name,
            fold_number,
            len(FEATURES)
        )

        def predict_fn(raw_X):

            X = pd.DataFrame(
                raw_X,
                columns=FEATURES
            )

            transformed = ordinal_preprocessor.transform(X)

            return predict_neural(
                model,
                transformed
            )

        return model, predict_fn, ordinal_preprocessor

    elif model_name == "Hybrid CNN-LSTM":

        model = load_neural_model(
            model_name,
            fold_number,
            len(CNN_FEATURE_ORDER)
        )

        cnn_indices = [
            FEATURES.index(feature)
            for feature in CNN_FEATURE_ORDER
        ]

        def predict_fn(raw_X):

            X = pd.DataFrame(
                raw_X,
                columns=FEATURES
            )

            transformed = ordinal_preprocessor.transform(X)

            transformed = np.asarray(
                transformed,
                dtype=np.float32
            )

            transformed = transformed[:, cnn_indices]

            return predict_neural(
                model,
                transformed
            )

        return model, predict_fn, ordinal_preprocessor

    raise ValueError(model_name)


# ------------------------------------------------------------
# 6. SHAP analysis
# Model-agnostic permutation SHAP
# ------------------------------------------------------------

def run_shap_analysis(
    predict_fn,
    background,
    X_explain,
    feature_names
):

    masker = shap.maskers.Independent(
        background,
        max_samples=len(background)
    )

    explainer = shap.Explainer(
        predict_fn,
        masker,
        algorithm="permutation",
        feature_names=feature_names
    )

    max_evals = 2 * len(feature_names) + 1

    explanation = explainer(
        X_explain,
        max_evals=max_evals
    )

    values = np.asarray(
        explanation.values
    )

    if values.ndim == 3:
        values = values[:, :, 0]

    importance = np.mean(
        np.abs(values),
        axis=0
    )

    return pd.DataFrame({
        "Feature": feature_names,
        "SHAP_Importance": importance
    }).sort_values(
        "SHAP_Importance",
        ascending=False
    )


# ------------------------------------------------------------
# 7. LIME analysis
# ------------------------------------------------------------

def run_lime_analysis(
    predict_fn,
    X_train_raw,
    X_explain,
    feature_names
):

    # LIME requires a numeric matrix.
    # The raw categorical values are represented using stable
    # numeric codes for perturbation and explanation.

    combined = pd.concat(
        [
            X_train_raw[feature_names],
            X_explain[feature_names]
        ],
        ignore_index=True
    )

    encoded = pd.DataFrame(index=combined.index)

    for feature in feature_names:

        if feature in CATEGORICAL_FEATURES:

            values = combined[feature].astype(str)

            categories = sorted(values.unique())

            mapping = {
                value: index
                for index, value in enumerate(categories)
            }

            encoded[feature] = values.map(mapping)

        else:

            encoded[feature] = pd.to_numeric(
                combined[feature],
                errors="coerce"
            )

    encoded = encoded.replace(
        [np.inf, -np.inf],
        np.nan
    )

    encoded = encoded.fillna(
        encoded.median()
    )

    train_encoded = encoded.iloc[
        :len(X_train_raw)
    ].to_numpy(dtype=float)

    explain_encoded = encoded.iloc[
        len(X_train_raw):
    ].to_numpy(dtype=float)

    categorical_indices = [
        feature_names.index(feature)
        for feature in CATEGORICAL_FEATURES
    ]

    categorical_names = {}

    for idx in categorical_indices:
        categorical_names[idx] = [
            str(x)
            for x in sorted(
                np.unique(train_encoded[:, idx])
            )
        ]

    explainer = LimeTabularExplainer(
        training_data=train_encoded,
        feature_names=feature_names,
        categorical_features=categorical_indices,
        categorical_names=categorical_names,
        class_names=["Not readmitted", "Readmitted"],
        mode="classification",
        discretize_continuous=True,
        random_state=SEED
    )

    importance_values = np.zeros(
        len(feature_names),
        dtype=float
    )

    count = min(
        LIME_SAMPLE_SIZE,
        len(explain_encoded)
    )

    for i in range(count):

        explanation = explainer.explain_instance(
            explain_encoded[i],
            lambda z: np.column_stack([
                1 - predict_fn(
                    decode_lime_input(
                        z,
                        train_encoded,
                        X_train_raw,
                        feature_names
                    )
                ),
                predict_fn(
                    decode_lime_input(
                        z,
                        train_encoded,
                        X_train_raw,
                        feature_names
                    )
                )
            ]),
            num_features=LIME_NUM_FEATURES,
            labels=(1,)
        )

        for feature_index, weight in explanation.as_map()[1]:
            importance_values[feature_index] += abs(weight)

    importance_values /= max(count, 1)

    return pd.DataFrame({
        "Feature": feature_names,
        "LIME_Importance": importance_values
    }).sort_values(
        "LIME_Importance",
        ascending=False
    )


def decode_lime_input(
    encoded_values,
    train_encoded,
    X_train_raw,
    feature_names
):

    decoded = pd.DataFrame(
        columns=feature_names,
        index=range(len(encoded_values))
    )

    for j, feature in enumerate(feature_names):

        if feature in CATEGORICAL_FEATURES:

            source_codes = train_encoded[:, j]

            source_values = (
                X_train_raw[feature]
                .astype(str)
                .to_numpy()
            )

            code_to_value = {}

            for code, value in zip(
                source_codes,
                source_values
            ):
                code_to_value[int(code)] = value

            decoded[feature] = [
                code_to_value.get(
                    int(round(value)),
                    "Missing"
                )
                for value in encoded_values[:, j]
            ]

        else:

            decoded[feature] = encoded_values[:, j]

    return decoded


# ------------------------------------------------------------
# 8. Permutation Feature Importance
# Average Precision scoring
# ------------------------------------------------------------

def run_permutation_importance(
    predict_fn,
    X_val,
    y_val,
    feature_names
):

    baseline = average_precision_score(
        y_val,
        predict_fn(X_val[feature_names])
    )

    rows = []

    rng = np.random.default_rng(SEED)

    for feature in feature_names:

        drops = []

        for repeat in range(PFI_REPEATS):

            permuted = X_val[
                feature_names
            ].copy()

            permuted[feature] = rng.permutation(
                permuted[feature].to_numpy()
            )

            score = average_precision_score(
                y_val,
                predict_fn(permuted)
            )

            drops.append(
                baseline - score
            )

        rows.append({
            "Feature": feature,
            "PFI_Mean": float(np.mean(drops)),
            "PFI_Std": float(np.std(drops))
        })

    return pd.DataFrame(rows).sort_values(
        "PFI_Mean",
        ascending=False
    )


# ------------------------------------------------------------
# 9. Run one fold and one model
# ------------------------------------------------------------

def analyze_model(
    df,
    fold_number,
    model_name
):

    print(
        f"\nFold {fold_number} | {model_name}"
    )

    train_df = df[
        df[FOLD_COLUMN] != fold_number
    ].copy()

    val_df = df[
        df[FOLD_COLUMN] == fold_number
    ].copy()

    overlap = set(
        train_df[GROUP_COLUMN]
    ).intersection(
        set(val_df[GROUP_COLUMN])
    )

    if overlap:
        raise ValueError(
            f"Patient leakage in Fold {fold_number}"
        )

    X_train = train_df[FEATURES].copy()
    X_val = val_df[FEATURES].copy()

    y_val = val_df[
        TARGET_COLUMN
    ].to_numpy(dtype=int)

    if len(np.unique(y_val)) < 2:
        raise ValueError(
            f"Fold {fold_number} validation target has one class."
        )

    # Sample validation data for SHAP and LIME
    sample_size = min(
        SHAP_SAMPLE_SIZE,
        len(X_val)
    )

    X_explain = X_val.sample(
        n=sample_size,
        random_state=SEED
    ).reset_index(drop=True)

    background_size = min(
        BACKGROUND_SIZE,
        len(X_train)
    )

    X_background = X_train.sample(
        n=background_size,
        random_state=SEED
    ).reset_index(drop=True)

    model, predict_fn, preprocessor = load_fold_model(
        model_name,
        fold_number
    )

    # Validate prediction output
    test_probs = predict_fn(
        X_explain.iloc[:5]
    )

    if not np.isfinite(test_probs).all():
        raise ValueError(
            f"Invalid predictions: {model_name}, Fold {fold_number}"
        )

    # SHAP
    print("  Running SHAP...")

    shap_df = run_shap_analysis(
        predict_fn,
        X_background.to_numpy(),
        X_explain.to_numpy(),
        FEATURES
    )

    shap_df["Fold"] = fold_number
    shap_df["Model"] = model_name

    # LIME
    print("  Running LIME...")

    lime_df = run_lime_analysis(
        predict_fn,
        X_train,
        X_explain,
        FEATURES
    )

    lime_df["Fold"] = fold_number
    lime_df["Model"] = model_name

    # PFI uses the complete validation fold
    print("  Running PFI...")

    pfi_df = run_permutation_importance(
        predict_fn,
        X_val,
        y_val,
        FEATURES
    )

    pfi_df["Fold"] = fold_number
    pfi_df["Model"] = model_name

    # Save individual outputs
    prefix = (
        f"fold_{fold_number}_"
        f"{MODEL_FILES[model_name]}"
    )

    shap_df.to_csv(
        os.path.join(
            XAI_DIR,
            prefix + "_shap.csv"
        ),
        index=False
    )

    lime_df.to_csv(
        os.path.join(
            XAI_DIR,
            prefix + "_lime.csv"
        ),
        index=False
    )

    pfi_df.to_csv(
        os.path.join(
            XAI_DIR,
            prefix + "_pfi.csv"
        ),
        index=False
    )

    print("  Completed.")

    del model
    del predict_fn
    del preprocessor

    gc.collect()

    return shap_df, lime_df, pfi_df


# ------------------------------------------------------------
# 10. Main
# ------------------------------------------------------------

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--all-folds",
        action="store_true",
        help="Analyze all 10 folds."
    )

    parser.add_argument(
        "--fold",
        type=int,
        default=1,
        help="Analyze one specific fold."
    )

    args = parser.parse_args()

    folds = (
        list(range(1, 11))
        if args.all_folds
        else [args.fold]
    )

    if any(fold < 1 or fold > 10 for fold in folds):
        raise ValueError("Fold must be between 1 and 10.")

    print("=" * 70)
    print("XAI ANALYSIS")
    print("=" * 70)

    df = load_data()

    available_folds = sorted(
        df[FOLD_COLUMN].unique()
    )

    if not set(folds).issubset(set(available_folds)):
        raise ValueError("Requested fold is not available.")

    shap_results = []
    lime_results = []
    pfi_results = []

    for fold_number in folds:

        for model_name in MODEL_NAMES:

            outputs = analyze_model(
                df,
                fold_number,
                model_name
            )

            shap_results.append(outputs[0])
            lime_results.append(outputs[1])
            pfi_results.append(outputs[2])

    shap_all = pd.concat(
        shap_results,
        ignore_index=True
    )

    lime_all = pd.concat(
        lime_results,
        ignore_index=True
    )

    pfi_all = pd.concat(
        pfi_results,
        ignore_index=True
    )

    shap_all.to_csv(
        os.path.join(
            XAI_DIR,
            "15_shap_all.csv"
        ),
        index=False
    )

    lime_all.to_csv(
        os.path.join(
            XAI_DIR,
            "15_lime_all.csv"
        ),
        index=False
    )

    pfi_all.to_csv(
        os.path.join(
            XAI_DIR,
            "15_pfi_all.csv"
        ),
        index=False
    )

    # Aggregate mean importance by model and feature
    shap_summary = (
        shap_all
        .groupby(
            ["Model", "Feature"],
            as_index=False
        )["SHAP_Importance"]
        .mean()
    )

    lime_summary = (
        lime_all
        .groupby(
            ["Model", "Feature"],
            as_index=False
        )["LIME_Importance"]
        .mean()
    )

    pfi_summary = (
        pfi_all
        .groupby(
            ["Model", "Feature"],
            as_index=False
        )["PFI_Mean"]
        .mean()
    )

    shap_summary.to_csv(
        os.path.join(
            XAI_DIR,
            "15_shap_summary.csv"
        ),
        index=False
    )

    lime_summary.to_csv(
        os.path.join(
            XAI_DIR,
            "15_lime_summary.csv"
        ),
        index=False
    )

    pfi_summary.to_csv(
        os.path.join(
            XAI_DIR,
            "15_pfi_summary.csv"
        ),
        index=False
    )

    print("\nXAI analysis completed.")
    print("Output directory:", XAI_DIR)


if __name__ == "__main__":
    main()
