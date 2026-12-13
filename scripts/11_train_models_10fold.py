
# ============================================================
# 11. Model Training with Patient-Level 10-Fold Cross-Validation
#
# Models:
#   1. Logistic Regression
#   2. Random Forest
#   3. ANN
#   4. XGBoost
#   5. Hybrid CNN-LSTM
#
# Important:
#   - Development data only
#   - Independent test data is NOT loaded
#   - Patient-level 10-fold CV
#   - No SMOTENC / oversampling
#   - Preprocessing is fitted only on each training fold
#   - OOF predictions are saved for later comparison and ensemble
# ============================================================

import os
import gc
import json
import random
import warnings
import time

import numpy as np
import pandas as pd
import joblib

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OrdinalEncoder, OneHotEncoder

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    brier_score_loss
)

from xgboost import XGBClassifier

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

warnings.filterwarnings("ignore")


# ------------------------------------------------------------
# 1. Reproducibility and configuration
# ------------------------------------------------------------

SEED = 42

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

torch.set_num_threads(2)

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

N_FOLDS = 10
EPOCHS = 100
BATCH_SIZE = 512
LEARNING_RATE = 0.001

print("=" * 75)
print("MODEL TRAINING: PATIENT-LEVEL 10-FOLD CROSS-VALIDATION")
print("=" * 75)
print("Device:", DEVICE)
print("PyTorch:", torch.__version__)


# ------------------------------------------------------------
# 2. Paths
# ------------------------------------------------------------

BASE_DIR = "/mmfs1/scratch/geumbi.lee/diabetes_xai"

DEV_PATH = os.path.join(
    BASE_DIR, "results", "development_data.csv"
)

FOLD_PATH = os.path.join(
    BASE_DIR, "results", "09_cv_fold_assignments.csv"
)

RESULT_DIR = os.path.join(BASE_DIR, "results")
MODEL_DIR = os.path.join(RESULT_DIR, "models")

os.makedirs(MODEL_DIR, exist_ok=True)

METRICS_PATH = os.path.join(
    RESULT_DIR, "11_cv_metrics_by_fold.csv"
)

SUMMARY_PATH = os.path.join(
    RESULT_DIR, "11_cv_metrics_summary.csv"
)

OOF_PATH = os.path.join(
    RESULT_DIR, "11_oof_predictions.csv"
)

CONFIG_PATH = os.path.join(
    RESULT_DIR, "11_training_config.json"
)


# ------------------------------------------------------------
# 3. Feature definitions
# ------------------------------------------------------------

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

# The order below is used only for the CNN-LSTM input.
# It follows broad clinical domains, not temporal sequences.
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

FEATURES = (
    NUMERIC_FEATURES + CATEGORICAL_FEATURES
)

TARGET_COLUMN = "target_30d"
GROUP_COLUMN = "patient_nbr"
ID_COLUMN = "encounter_id"
FOLD_COLUMN = "fold"

MODEL_NAMES = [
    "Logistic Regression",
    "Random Forest",
    "ANN",
    "XGBoost",
    "Hybrid CNN-LSTM"
]

# Explicit implementation settings.
# Values not reported in the paper are experiment settings,
# not claims of exact reproduction.

CONFIG = {
    "seed": SEED,
    "n_folds": N_FOLDS,
    "threshold": 0.5,
    "oversampling": False,
    "epochs": EPOCHS,
    "batch_size": BATCH_SIZE,
    "learning_rate": LEARNING_RATE,
    "device": str(DEVICE),
    "logistic_regression": {
        "penalty": "l2",
        "C": 1.0,
        "max_iter": 2000
    },
    "random_forest": {
        "n_estimators": 300,
        "random_state": SEED
    },
    "xgboost": {
        "n_estimators": 100,
        "max_depth": 5,
        "learning_rate": 0.05,
        "subsample": 0.80,
        "objective": "binary:logistic"
    },
    "ann": {
        "hidden_layers": [128, 64, 32],
        "activation": "ReLU",
        "batch_normalization": True,
        "dropout": 0.30
    },
    "hybrid_cnn_lstm": {
        "conv_filters": 64,
        "kernel_size": 3,
        "lstm_hidden_size": 64,
        "dropout": 0.30
    }
}

with open(CONFIG_PATH, "w") as f:
    json.dump(CONFIG, f, indent=4)


# ------------------------------------------------------------
# 4. Load development data and fold assignments
# ------------------------------------------------------------

for path in [DEV_PATH, FOLD_PATH]:
    if not os.path.exists(path):
        raise FileNotFoundError(path)

df = pd.read_csv(DEV_PATH, low_memory=False)
fold_df = pd.read_csv(FOLD_PATH)

required = FEATURES + [
    TARGET_COLUMN, GROUP_COLUMN, ID_COLUMN
]

missing = [c for c in required if c not in df.columns]

if missing:
    raise ValueError(f"Missing columns: {missing}")

if df[ID_COLUMN].duplicated().any():
    raise ValueError("Duplicate encounter_id in development data.")

df = df.merge(
    fold_df[[ID_COLUMN, GROUP_COLUMN, FOLD_COLUMN]],
    on=[ID_COLUMN, GROUP_COLUMN],
    how="left",
    validate="one_to_one"
)

if df[FOLD_COLUMN].isna().any():
    raise ValueError("Missing fold assignments.")

df[FOLD_COLUMN] = df[FOLD_COLUMN].astype(int)
df[TARGET_COLUMN] = df[TARGET_COLUMN].astype(int)

if set(df[FOLD_COLUMN].unique()) != set(range(1, 11)):
    raise ValueError("Expected fold values 1 through 10.")

if not set(df[TARGET_COLUMN].unique()).issubset({0, 1}):
    raise ValueError("Target must be binary 0/1.")

print("\nDevelopment records:", f"{len(df):,}")
print("Unique patients:", f"{df[GROUP_COLUMN].nunique():,}")
print("Positive records:", f"{df[TARGET_COLUMN].sum():,}")
print("Positive rate:", round(df[TARGET_COLUMN].mean(), 4))


# ------------------------------------------------------------
# 5. Preprocessing pipelines
# ------------------------------------------------------------

def make_ordinal_preprocessor():

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    categorical_pipeline = Pipeline([
        (
            "imputer",
            SimpleImputer(
                strategy="constant",
                fill_value="Missing"
            )
        ),
        (
            "encoder",
            OrdinalEncoder(
                handle_unknown="use_encoded_value",
                unknown_value=-1
            )
        )
    ])

    return ColumnTransformer([
        ("numeric", numeric_pipeline, NUMERIC_FEATURES),
        ("categorical", categorical_pipeline, CATEGORICAL_FEATURES)
    ])


def make_xgb_preprocessor():

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median"))
    ])

    categorical_pipeline = Pipeline([
        (
            "imputer",
            SimpleImputer(
                strategy="constant",
                fill_value="Missing"
            )
        ),
        (
            "encoder",
            OneHotEncoder(
                handle_unknown="ignore",
                sparse_output=False
            )
        )
    ])

    return ColumnTransformer([
        ("numeric", numeric_pipeline, NUMERIC_FEATURES),
        ("categorical", categorical_pipeline, CATEGORICAL_FEATURES)
    ])


# ------------------------------------------------------------
# 6. ANN architecture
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


# ------------------------------------------------------------
# 7. Hybrid CNN-LSTM architecture
# ------------------------------------------------------------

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

        # [batch, features] -> [batch, 1, features]
        x = x.unsqueeze(1)

        x = self.relu(self.conv(x))
        x = self.pool(x)
        x = self.dropout(x)

        # [batch, channels, sequence] -> [batch, sequence, channels]
        x = x.transpose(1, 2)

        _, (hidden, _) = self.lstm(x)

        x = hidden[-1]
        x = self.relu(self.fc1(x))

        return self.fc2(x)


# ------------------------------------------------------------
# 8. Neural network training and prediction
# ------------------------------------------------------------

def train_neural_model(model, X_train, y_train):

    model = model.to(DEVICE)

    X_tensor = torch.tensor(
        np.asarray(X_train, dtype=np.float32),
        dtype=torch.float32
    )

    y_tensor = torch.tensor(
        np.asarray(y_train, dtype=np.float32).reshape(-1, 1),
        dtype=torch.float32
    )

    loader = DataLoader(
        TensorDataset(X_tensor, y_tensor),
        batch_size=BATCH_SIZE,
        shuffle=True,
        drop_last=True
    )

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE
    )

    criterion = nn.BCEWithLogitsLoss()

    model.train()

    for epoch in range(EPOCHS):

        epoch_loss = 0.0

        for xb, yb in loader:

            xb = xb.to(DEVICE)
            yb = yb.to(DEVICE)

            optimizer.zero_grad()

            logits = model(xb)
            loss = criterion(logits, yb)

            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()

        if (epoch + 1) % 20 == 0:
            print(
                f"    Epoch {epoch + 1}/{EPOCHS} "
                f"Loss: {epoch_loss / max(len(loader), 1):.5f}"
            )

    return model


def predict_neural_model(model, X):

    model.eval()

    X_tensor = torch.tensor(
        np.asarray(X, dtype=np.float32),
        dtype=torch.float32
    )

    loader = DataLoader(
        TensorDataset(X_tensor),
        batch_size=BATCH_SIZE,
        shuffle=False
    )

    predictions = []

    with torch.no_grad():

        for (xb,) in loader:

            xb = xb.to(DEVICE)

            logits = model(xb)
            probabilities = torch.sigmoid(logits)

            predictions.extend(
                probabilities.cpu().numpy().ravel()
            )

    return np.asarray(predictions)


# ------------------------------------------------------------
# 9. Evaluation metrics
# ------------------------------------------------------------

def calculate_metrics(y_true, probabilities):

    predictions = (
        probabilities >= 0.5
    ).astype(int)

    return {
        "Accuracy": accuracy_score(y_true, predictions),
        "Precision": precision_score(
            y_true, predictions, zero_division=0
        ),
        "Recall": recall_score(
            y_true, predictions, zero_division=0
        ),
        "F1": f1_score(
            y_true, predictions, zero_division=0
        ),
        "ROC_AUC": roc_auc_score(y_true, probabilities),
        "PR_AUC": average_precision_score(
            y_true, probabilities
        ),
        "Brier_Score": brier_score_loss(
            y_true, probabilities
        )
    }


# ------------------------------------------------------------
# 10. Prepare result containers
# ------------------------------------------------------------

fold_metrics = []
oof_frames = []

# ------------------------------------------------------------
# 11. Main 10-fold training loop
# ------------------------------------------------------------

for fold_number in range(1, N_FOLDS + 1):

    print("\n" + "=" * 75)
    print(f"FOLD {fold_number}/{N_FOLDS}")
    print("=" * 75)

    fold_start = time.time()

    train_df = df[
        df[FOLD_COLUMN] != fold_number
    ].copy()

    val_df = df[
        df[FOLD_COLUMN] == fold_number
    ].copy()

    train_patients = set(train_df[GROUP_COLUMN])
    val_patients = set(val_df[GROUP_COLUMN])

    overlap = train_patients.intersection(val_patients)

    if overlap:
        raise ValueError(
            f"Patient leakage in fold {fold_number}"
        )

    X_train_raw = train_df[FEATURES].copy()
    X_val_raw = val_df[FEATURES].copy()

    y_train = train_df[TARGET_COLUMN].to_numpy()
    y_val = val_df[TARGET_COLUMN].to_numpy()

    fold_oof = val_df[
        [ID_COLUMN, GROUP_COLUMN, FOLD_COLUMN, TARGET_COLUMN]
    ].copy()

    print("Training records:", f"{len(train_df):,}")
    print("Validation records:", f"{len(val_df):,}")
    print("Patient overlap:", len(overlap))

    # --------------------------------------------------------
    # 11.1 Ordinal preprocessing for LR, RF and neural models
    # --------------------------------------------------------

    ordinal_preprocessor = make_ordinal_preprocessor()

    X_train_ord = np.asarray(
        ordinal_preprocessor.fit_transform(X_train_raw),
        dtype=np.float32
    )

    X_val_ord = np.asarray(
        ordinal_preprocessor.transform(X_val_raw),
        dtype=np.float32
    )

    if not np.isfinite(X_train_ord).all():
        raise ValueError("Invalid training values.")

    if not np.isfinite(X_val_ord).all():
        raise ValueError("Invalid validation values.")

    joblib.dump(
        ordinal_preprocessor,
        os.path.join(
            MODEL_DIR,
            f"fold_{fold_number}_ordinal_preprocessor.joblib"
        )
    )

    # --------------------------------------------------------
    # 11.2 Logistic Regression
    # --------------------------------------------------------

    print("\nTraining Logistic Regression...")

    model_start = time.time()

    lr = LogisticRegression(
        penalty="l2",
        C=1.0,
        solver="lbfgs",
        max_iter=2000,
        random_state=SEED,
        n_jobs=2
    )

    lr.fit(X_train_ord, y_train)

    lr_probs = lr.predict_proba(X_val_ord)[:, 1]

    joblib.dump(
        lr,
        os.path.join(MODEL_DIR, f"fold_{fold_number}_lr.joblib")
    )

    metrics = calculate_metrics(y_val, lr_probs)

    fold_metrics.append({
        "Fold": fold_number,
        "Model": "Logistic Regression",
        **metrics,
        "Training_Time_sec": time.time() - model_start
    })

    fold_oof["LR_Probability"] = lr_probs

    # --------------------------------------------------------
    # 11.3 Random Forest
    # --------------------------------------------------------

    print("\nTraining Random Forest...")

    model_start = time.time()

    rf = RandomForestClassifier(
        n_estimators=300,
        random_state=SEED,
        n_jobs=2
    )

    rf.fit(X_train_ord, y_train)

    rf_probs = rf.predict_proba(X_val_ord)[:, 1]

    joblib.dump(
        rf,
        os.path.join(MODEL_DIR, f"fold_{fold_number}_rf.joblib")
    )

    metrics = calculate_metrics(y_val, rf_probs)

    fold_metrics.append({
        "Fold": fold_number,
        "Model": "Random Forest",
        **metrics,
        "Training_Time_sec": time.time() - model_start
    })

    fold_oof["RF_Probability"] = rf_probs

    # --------------------------------------------------------
    # 11.4 ANN
    # --------------------------------------------------------

    print("\nTraining ANN...")

    model_start = time.time()

    ann = ANN(X_train_ord.shape[1])

    ann = train_neural_model(
        ann, X_train_ord, y_train
    )

    ann_probs = predict_neural_model(
        ann, X_val_ord
    )

    torch.save(
        {
            "model_state_dict": ann.cpu().state_dict(),
            "input_dim": X_train_ord.shape[1]
        },
        os.path.join(MODEL_DIR, f"fold_{fold_number}_ann.pt")
    )

    metrics = calculate_metrics(y_val, ann_probs)

    fold_metrics.append({
        "Fold": fold_number,
        "Model": "ANN",
        **metrics,
        "Training_Time_sec": time.time() - model_start
    })

    fold_oof["ANN_Probability"] = ann_probs

    del ann
    gc.collect()

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # --------------------------------------------------------
    # 11.5 XGBoost
    # --------------------------------------------------------

    print("\nTraining XGBoost...")

    model_start = time.time()

    xgb_preprocessor = make_xgb_preprocessor()

    X_train_xgb = np.asarray(
        xgb_preprocessor.fit_transform(X_train_raw),
        dtype=np.float32
    )

    X_val_xgb = np.asarray(
        xgb_preprocessor.transform(X_val_raw),
        dtype=np.float32
    )

    xgb = XGBClassifier(
        n_estimators=100,
        max_depth=5,
        learning_rate=0.05,
        subsample=0.80,
        objective="binary:logistic",
        eval_metric="aucpr",
        random_state=SEED,
        n_jobs=2,
        tree_method="hist"
    )

    xgb.fit(X_train_xgb, y_train)

    xgb_probs = xgb.predict_proba(X_val_xgb)[:, 1]

    joblib.dump(
        xgb_preprocessor,
        os.path.join(
            MODEL_DIR,
            f"fold_{fold_number}_xgb_preprocessor.joblib"
        )
    )

    joblib.dump(
        xgb,
        os.path.join(MODEL_DIR, f"fold_{fold_number}_xgb.joblib")
    )

    metrics = calculate_metrics(y_val, xgb_probs)

    fold_metrics.append({
        "Fold": fold_number,
        "Model": "XGBoost",
        **metrics,
        "Training_Time_sec": time.time() - model_start
    })

    fold_oof["XGB_Probability"] = xgb_probs

    del xgb, xgb_preprocessor
    del X_train_xgb, X_val_xgb
    gc.collect()

    # --------------------------------------------------------
    # 11.6 Hybrid CNN-LSTM
    # --------------------------------------------------------

    print("\nTraining Hybrid CNN-LSTM...")

    model_start = time.time()

    cnn_indices = [
        FEATURES.index(feature)
        for feature in CNN_FEATURE_ORDER
    ]

    X_train_cnn = X_train_ord[:, cnn_indices]
    X_val_cnn = X_val_ord[:, cnn_indices]

    cnn_lstm = HybridCNNLSTM(
        input_features=len(CNN_FEATURE_ORDER)
    )

    cnn_lstm = train_neural_model(
        cnn_lstm, X_train_cnn, y_train
    )

    cnn_probs = predict_neural_model(
        cnn_lstm, X_val_cnn
    )

    torch.save(
        {
            "model_state_dict": cnn_lstm.cpu().state_dict(),
            "input_features": len(CNN_FEATURE_ORDER),
            "feature_order": CNN_FEATURE_ORDER
        },
        os.path.join(
            MODEL_DIR,
            f"fold_{fold_number}_cnn_lstm.pt"
        )
    )

    metrics = calculate_metrics(y_val, cnn_probs)

    fold_metrics.append({
        "Fold": fold_number,
        "Model": "Hybrid CNN-LSTM",
        **metrics,
        "Training_Time_sec": time.time() - model_start
    })

    fold_oof["CNN_LSTM_Probability"] = cnn_probs

    del cnn_lstm, X_train_cnn, X_val_cnn
    del X_train_ord, X_val_ord
    gc.collect()

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # --------------------------------------------------------
    # 11.7 Save fold OOF predictions
    # --------------------------------------------------------

    oof_frames.append(fold_oof)

    pd.concat(oof_frames, ignore_index=True).to_csv(
        OOF_PATH,
        index=False
    )

    pd.DataFrame(fold_metrics).to_csv(
        METRICS_PATH,
        index=False
    )

    print(
        f"\nFold {fold_number} completed in "
        f"{(time.time() - fold_start) / 60:.2f} minutes."
    )


# ------------------------------------------------------------
# 12. Final CV metrics
# ------------------------------------------------------------

metrics_df = pd.DataFrame(fold_metrics)

metrics_df.to_csv(
    METRICS_PATH,
    index=False
)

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

summary_df = (
    metrics_df
    .groupby("Model")[metric_columns]
    .agg(["mean", "std"])
)

summary_df.columns = [
    f"{metric}_{stat}"
    for metric, stat in summary_df.columns
]

summary_df = summary_df.reset_index()

summary_df.to_csv(
    SUMMARY_PATH,
    index=False
)

print("\n" + "=" * 75)
print("11-FOLD MODEL TRAINING COMPLETED")
print("=" * 75)

print("\nFold-level metrics:")
print(metrics_df.groupby("Model")[metric_columns].mean().round(4))

print("\nSummary:")
print(summary_df.round(4))

print("\nSaved files:")
print(METRICS_PATH)
print(SUMMARY_PATH)
print(OOF_PATH)
print(MODEL_DIR)

print("\nIndependent test data was not used.")
