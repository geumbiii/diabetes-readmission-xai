# ============================================================
# Experiment 21: Independent Test Evaluation
# ============================================================

import os
import json
import warnings
import gc

import numpy as np
import pandas as pd
import joblib
import torch
import torch.nn as nn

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

SEED = 42
N_FOLDS = 10

ROOT_DIR = "/mmfs1/scratch/geumbi.lee/diabetes_xai"
RESULT_DIR = os.path.join(ROOT_DIR, "results")
TEST_PATH = os.path.join(RESULT_DIR, "independent_test_data.csv")

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

METHOD_DIRS = {
    "Baseline": "models",
    "Class Weight": "models_class_weighted",
    "SMOTE": "models_smote"
}

THRESHOLD_FILES = {
    "Baseline": "14_selected_thresholds.json",
    "Class Weight": "17_class_weighted_selected_thresholds.json",
    "SMOTE": "19_smote_selected_thresholds.json"
}

MODEL_NAMES = [
    "Logistic Regression",
    "Random Forest",
    "ANN",
    "XGBoost",
    "Hybrid CNN-LSTM"
]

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

# ------------------------------------------------------------
# 2. Neural network architectures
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

    def __init__(self):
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
# 3. Load development-selected thresholds
# ------------------------------------------------------------

def load_thresholds():

    thresholds = {}

    for method, filename in THRESHOLD_FILES.items():

        path = os.path.join(RESULT_DIR, filename)

        if not os.path.exists(path):
            raise FileNotFoundError(
                f"Threshold file not found: {path}"
            )

        with open(path, "r") as f:
            config = json.load(f)

        if method == "Baseline":
            values = config["final_development_thresholds"]

        elif method == "Class Weight":
            values = config

        elif method == "SMOTE":
            values = config["full_development_thresholds"]

        thresholds[method] = values

        missing = set(MODEL_NAMES) - set(values.keys())

        if missing:
            raise ValueError(
                f"Missing thresholds for {method}: {missing}"
            )

    return thresholds


# ------------------------------------------------------------
# 4. Model prediction functions
# ------------------------------------------------------------

def predict_torch(model, X):

    model.eval()

    X_tensor = torch.tensor(
        np.asarray(X, dtype=np.float32),
        dtype=torch.float32
    ).to(DEVICE)

    with torch.no_grad():
        logits = model(X_tensor).reshape(-1)
        probabilities = torch.sigmoid(logits)

    return probabilities.cpu().numpy()


def load_torch_checkpoint(path):

    try:
        checkpoint = torch.load(
            path,
            map_location=DEVICE,
            weights_only=True
        )
    except TypeError:
        checkpoint = torch.load(
            path,
            map_location=DEVICE
        )

    return checkpoint


# ------------------------------------------------------------
# 5. Fold ensemble prediction
# ------------------------------------------------------------

def predict_one_fold(method, fold, model_name, X_raw):

    model_dir = os.path.join(
        RESULT_DIR,
        METHOD_DIRS[method]
    )

    ordinal_path = os.path.join(
        model_dir,
        f"fold_{fold}_ordinal_preprocessor.joblib"
    )

    xgb_preprocessor_path = os.path.join(
        model_dir,
        f"fold_{fold}_xgb_preprocessor.joblib"
    )

    # --------------------------------------------------------
    # Logistic Regression / Random Forest
    # --------------------------------------------------------

    if model_name in [
        "Logistic Regression",
        "Random Forest"
    ]:

        preprocessor = joblib.load(ordinal_path)

        X = np.asarray(
            preprocessor.transform(X_raw),
            dtype=np.float32
        )

        suffix = (
            "lr" if model_name == "Logistic Regression"
            else "rf"
        )

        model_path = os.path.join(
            model_dir,
            f"fold_{fold}_{suffix}.joblib"
        )

        model = joblib.load(model_path)

        return model.predict_proba(X)[:, 1]

    # --------------------------------------------------------
    # ANN
    # --------------------------------------------------------

    if model_name == "ANN":

        preprocessor = joblib.load(ordinal_path)

        X = np.asarray(
            preprocessor.transform(X_raw),
            dtype=np.float32
        )

        model_path = os.path.join(
            model_dir,
            f"fold_{fold}_ann.pt"
        )

        checkpoint = load_torch_checkpoint(model_path)

        model = ANN(checkpoint["input_dim"]).to(DEVICE)

        model.load_state_dict(
            checkpoint["model_state_dict"]
        )

        probabilities = predict_torch(model, X)

        del model, checkpoint, preprocessor
        gc.collect()

        return probabilities

    # --------------------------------------------------------
    # XGBoost
    # --------------------------------------------------------

    if model_name == "XGBoost":

        preprocessor = joblib.load(xgb_preprocessor_path)

        X = np.asarray(
            preprocessor.transform(X_raw),
            dtype=np.float32
        )

        model_path = os.path.join(
            model_dir,
            f"fold_{fold}_xgb.joblib"
        )

        model = joblib.load(model_path)

        return model.predict_proba(X)[:, 1]

    # --------------------------------------------------------
    # Hybrid CNN-LSTM
    # --------------------------------------------------------

    if model_name == "Hybrid CNN-LSTM":

        preprocessor = joblib.load(ordinal_path)

        X = np.asarray(
            preprocessor.transform(X_raw),
            dtype=np.float32
        )

        cnn_indices = [
            FEATURES.index(feature)
            for feature in CNN_FEATURE_ORDER
        ]

        X_cnn = X[:, cnn_indices]

        model_path = os.path.join(
            model_dir,
            f"fold_{fold}_cnn_lstm.pt"
        )

        checkpoint = load_torch_checkpoint(model_path)

        model = HybridCNNLSTM().to(DEVICE)

        model.load_state_dict(
            checkpoint["model_state_dict"]
        )

        probabilities = predict_torch(model, X_cnn)

        del model, checkpoint, preprocessor
        gc.collect()

        return probabilities

    raise ValueError(f"Unknown model: {model_name}")


def predict_fold_ensemble(method, model_name, X_raw):

    fold_probabilities = []

    for fold in range(1, N_FOLDS + 1):

        print(
            f"  {method} | {model_name} | Fold {fold}/{N_FOLDS}",
            flush=True
        )

        probabilities = predict_one_fold(
            method,
            fold,
            model_name,
            X_raw
        )

        fold_probabilities.append(probabilities)

    fold_probabilities = np.vstack(fold_probabilities)

    # Average probabilities from the 10 fold models
    ensemble_probabilities = np.mean(
        fold_probabilities,
        axis=0
    )

    return ensemble_probabilities


# ------------------------------------------------------------
# 6. Evaluation metrics
# ------------------------------------------------------------

def calculate_metrics(y_true, probabilities, threshold):

    predictions = (
        probabilities >= threshold
    ).astype(int)

    return {
        "Threshold": threshold,
        "Accuracy": accuracy_score(
            y_true, predictions
        ),
        "Precision": precision_score(
            y_true, predictions,
            zero_division=0
        ),
        "Recall": recall_score(
            y_true, predictions,
            zero_division=0
        ),
        "F1": f1_score(
            y_true, predictions,
            zero_division=0
        ),
        "ROC_AUC": roc_auc_score(
            y_true, probabilities
        ),
        "PR_AUC": average_precision_score(
            y_true, probabilities
        ),
        "Brier_Score": brier_score_loss(
            y_true, probabilities
        )
    }


# ------------------------------------------------------------
# 7. Main evaluation
# ------------------------------------------------------------

def main():

    print("=" * 65)
    print("EXPERIMENT 21: INDEPENDENT TEST EVALUATION")
    print("=" * 65)

    print("Device:", DEVICE)

    if not os.path.exists(TEST_PATH):
        raise FileNotFoundError(TEST_PATH)

    test_df = pd.read_csv(
        TEST_PATH,
        na_values=["?"],
        keep_default_na=False
    )

    required_columns = FEATURES + ["target_30d"]

    missing_columns = (
        set(required_columns) - set(test_df.columns)
    )

    if missing_columns:
        raise ValueError(
            f"Missing test columns: {missing_columns}"
        )

    X_test = test_df[FEATURES].copy()

    y_test = (
        pd.to_numeric(
            test_df["target_30d"],
            errors="raise"
        )
        .astype(int)
        .to_numpy()
    )

    if not set(np.unique(y_test)).issubset({0, 1}):
        raise ValueError("Test target must contain only 0 and 1.")

    if len(np.unique(y_test)) != 2:
        raise ValueError(
            "Independent test data must contain both target classes."
        )

    print("\nIndependent test overview")
    print("Records:", f"{len(test_df):,}")
    print("Positive records:", f"{y_test.sum():,}")
    print("Positive prevalence:", round(y_test.mean(), 4))

    thresholds = load_thresholds()

    results = []
    prediction_rows = []

    for method in METHOD_DIRS:

        print("\n" + "=" * 65)
        print("METHOD:", method)
        print("=" * 65)

        for model_name in MODEL_NAMES:

            print("\nEvaluating:", model_name, flush=True)

            probabilities = predict_fold_ensemble(
                method,
                model_name,
                X_test
            )

            if (
                len(probabilities) != len(y_test)
                or not np.isfinite(probabilities).all()
            ):
                raise ValueError(
                    f"Invalid predictions: {method} / {model_name}"
                )

            if (
                np.min(probabilities) < 0
                or np.max(probabilities) > 1
            ):
                raise ValueError(
                    f"Probabilities outside [0, 1]: {method} / {model_name}"
                )

            selected_threshold = float(
                thresholds[method][model_name]
            )

            threshold_settings = [
                ("Default (0.5)", 0.5),
                ("Development-selected", selected_threshold)
            ]

            for threshold_name, threshold in threshold_settings:

                metrics = calculate_metrics(
                    y_test,
                    probabilities,
                    threshold
                )

                results.append({
                    "Method": method,
                    "Model": model_name,
                    "Threshold_Type": threshold_name,
                    **metrics
                })

            prediction_rows.append(
                pd.DataFrame({
                    "encounter_id": test_df["encounter_id"],
                    "target_30d": y_test,
                    "Method": method,
                    "Model": model_name,
                    "Predicted_Probability": probabilities
                })
            )

            print(
                f"  Development threshold: {selected_threshold:.6f}",
                flush=True
            )

            del probabilities
            gc.collect()

    # --------------------------------------------------------
    # 8. Save results
    # --------------------------------------------------------

    results_df = pd.DataFrame(results)

    results_df = results_df.sort_values(
        ["Method", "Model", "Threshold_Type"]
    ).reset_index(drop=True)

    metrics_path = os.path.join(
        RESULT_DIR,
        "21_independent_test_metrics.csv"
    )

    results_df.to_csv(
        metrics_path,
        index=False
    )

    predictions_df = pd.concat(
        prediction_rows,
        ignore_index=True
    )

    predictions_path = os.path.join(
        RESULT_DIR,
        "21_independent_test_predictions.csv"
    )

    predictions_df.to_csv(
        predictions_path,
        index=False
    )

    config = {
        "experiment": "21_independent_test_evaluation",
        "methods": list(METHOD_DIRS.keys()),
        "models": MODEL_NAMES,
        "n_folds": N_FOLDS,
        "prediction_method": (
            "Mean predicted probability across 10 fold models."
        ),
        "thresholds": thresholds,
        "default_threshold": 0.5,
        "threshold_selection_data": "Development OOF predictions only",
        "independent_test_used_for_threshold_selection": False,
        "independent_test_used_for_model_training": False,
        "test_records": int(len(test_df)),
        "test_positive_records": int(y_test.sum()),
        "test_positive_prevalence": float(y_test.mean()),
        "device": str(DEVICE)
    }

    config_path = os.path.join(
        RESULT_DIR,
        "21_independent_test_config.json"
    )

    with open(config_path, "w") as f:
        json.dump(config, f, indent=2)

    # --------------------------------------------------------
    # 9. Display summary
    # --------------------------------------------------------

    print("\n" + "=" * 65)
    print("INDEPENDENT TEST RESULTS")
    print("=" * 65)

    display_columns = [
        "Method",
        "Model",
        "Threshold_Type",
        "Threshold",
        "Accuracy",
        "Precision",
        "Recall",
        "F1",
        "ROC_AUC",
        "PR_AUC",
        "Brier_Score"
    ]

    print(
        results_df[display_columns]
        .round(4)
        .to_string(index=False)
    )

    print("\nSaved files:")
    print(metrics_path)
    print(predictions_path)
    print(config_path)

    print("\nEXPERIMENT 21 COMPLETED.")
    print("Independent test data was not used for training or threshold tuning.")


if __name__ == "__main__":
    main()
