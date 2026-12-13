# ============================================================
# 16. Class-Weighted Model Training
#     Patient-Level 10-Fold Cross-Validation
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
from sklearn.preprocessing import (
    StandardScaler,
    OrdinalEncoder,
    OneHotEncoder
)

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
print("CLASS-WEIGHTED MODEL TRAINING")
print("PATIENT-LEVEL 10-FOLD CROSS-VALIDATION")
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

RESULT_DIR = os.path.join(
    BASE_DIR, "results"
)

MODEL_DIR = os.path.join(
    RESULT_DIR, "models_class_weighted"
)

os.makedirs(MODEL_DIR, exist_ok=True)

METRICS_PATH = os.path.join(
    RESULT_DIR, "16_class_weighted_metrics_by_fold.csv"
)

SUMMARY_PATH = os.path.join(
    RESULT_DIR, "16_class_weighted_metrics_summary.csv"
)

OOF_PATH = os.path.join(
    RESULT_DIR, "16_class_weighted_oof_predictions.csv"
)

CONFIG_PATH = os.path.join(
    RESULT_DIR, "16_class_weighted_config.json"
)

WEIGHT_PATH = os.path.join(
    RESULT_DIR, "16_class_weights_by_fold.csv"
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

CONFIG = {
    "experiment": "Class-Weighted",
    "seed": SEED,
    "n_folds": N_FOLDS,
    "threshold": 0.5,
    "oversampling": False,
    "class_weighting": True,
    "epochs": EPOCHS,
    "batch_size": BATCH_SIZE,
    "learning_rate": LEARNING_RATE,
    "device": str(DEVICE),
    "class_weight_method": {
        "Logistic Regression": "balanced",
        "Random Forest": "balanced",
        "ANN": "negative_count / positive_count",
        "XGBoost": "negative_count / positive_count",
        "Hybrid CNN-LSTM": "negative_count / positive_count"
    },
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

df = pd.read_csv(
    DEV_PATH,
    low_memory=False
)

fold_df = pd.read_csv(
    FOLD_PATH,
    low_memory=False
)

required = FEATURES + [
    TARGET_COLUMN,
    GROUP_COLUMN,
    ID_COLUMN
]

missing = [
    column for column in required
    if column not in df.columns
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

if set(df[FOLD_COLUMN].unique()) != set(range(1, 11)):
    raise ValueError("Expected fold values 1 through 10.")

if not set(df[TARGET_COLUMN].unique()).issubset({0, 1}):
    raise ValueError("Target must be binary 0/1.")

if df[ID_COLUMN].duplicated().any():
    raise ValueError("Duplicate encounter_id detected.")

if df[GROUP_COLUMN].isna().any():
    raise ValueError("Missing patient_nbr detected.")

patient_fold_counts = (
    df.groupby(GROUP_COLUMN)[FOLD_COLUMN].nunique()
)

if (patient_fold_counts > 1).any():
    raise ValueError("Patient appears in multiple folds.")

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
# 6. Calculate class weights from training labels only
# ------------------------------------------------------------

def calculate_positive_weight(y):

    y = np.asarray(y).astype(int)

    positive_count = int(np.sum(y == 1))
    negative_count = int(np.sum(y == 0))

    if positive_count == 0 or negative_count == 0:
        raise ValueError(
            "Both positive and negative classes are required."
        )

    return negative_count / positive_count


# ------------------------------------------------------------
# 7. ANN architecture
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
# 8. Hybrid CNN-LSTM architecture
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
# 9. Neural network training
# ------------------------------------------------------------

def train_neural_model(
    model,
    X_train,
    y_train,
    positive_weight
):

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

    pos_weight_tensor = torch.tensor(
        [positive_weight],
        dtype=torch.float32,
        device=DEVICE
    )

    criterion = nn.BCEWithLogitsLoss(
        pos_weight=pos_weight_tensor
    )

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


# ------------------------------------------------------------
# 10. Neural network prediction
# ------------------------------------------------------------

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
# 11. Evaluation metrics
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
        "Brier_Score": brier_score_loss(y_true, probabilities)
    }


# ------------------------------------------------------------
# 12. Result containers
# ------------------------------------------------------------

fold_metrics = []
oof_frames = []
weight_records = []


# ------------------------------------------------------------
# 13. Main 10-fold training loop
# ------------------------------------------------------------

for fold_number in range(1, N_FOLDS + 1):

    print("\n" + "=" * 75)
    print(f"CLASS-WEIGHTED FOLD {fold_number}/{N_FOLDS}")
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

    positive_count = int(np.sum(y_train == 1))
    negative_count = int(np.sum(y_train == 0))

    positive_weight = calculate_positive_weight(y_train)

    fold_oof = val_df[
        [ID_COLUMN, GROUP_COLUMN, FOLD_COLUMN, TARGET_COLUMN]
    ].copy()

    print("Training records:", f"{len(train_df):,}")
    print("Validation records:", f"{len(val_df):,}")
    print("Training positive:", f"{positive_count:,}")
    print("Training negative:", f"{negative_count:,}")
    print("Positive weight:", round(positive_weight, 4))
    print("Patient overlap:", len(overlap))

    weight_records.append({
        "Fold": fold_number,
        "Training_Records": len(train_df),
        "Positive_Count": positive_count,
        "Negative_Count": negative_count,
        "Positive_Rate": float(np.mean(y_train)),
        "Positive_Weight": positive_weight
    })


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


    print("\nTraining Logistic Regression...")

    model_start = time.time()

    lr = LogisticRegression(
        penalty="l2",
        C=1.0,
        solver="lbfgs",
        max_iter=2000,
        random_state=SEED,
        n_jobs=2,
        class_weight="balanced"
    )

    lr.fit(X_train_ord, y_train)

    lr_probs = lr.predict_proba(X_val_ord)[:, 1]

    joblib.dump(
        lr,
        os.path.join(
            MODEL_DIR,
            f"fold_{fold_number}_lr.joblib"
        )
    )

    metrics = calculate_metrics(y_val, lr_probs)

    fold_metrics.append({
        "Fold": fold_number,
        "Model": "Logistic Regression",
        **metrics,
        "Training_Time_sec": time.time() - model_start
    })

    fold_oof["LR_Probability"] = lr_probs


    print("\nTraining Random Forest...")

    model_start = time.time()

    rf = RandomForestClassifier(
        n_estimators=300,
        random_state=SEED,
        n_jobs=2,
        class_weight="balanced"
    )

    rf.fit(X_train_ord, y_train)

    rf_probs = rf.predict_proba(X_val_ord)[:, 1]

    joblib.dump(
        rf,
        os.path.join(
            MODEL_DIR,
            f"fold_{fold_number}_rf.joblib"
        )
    )

    metrics = calculate_metrics(y_val, rf_probs)

    fold_metrics.append({
        "Fold": fold_number,
        "Model": "Random Forest",
        **metrics,
        "Training_Time_sec": time.time() - model_start
    })

    fold_oof["RF_Probability"] = rf_probs


    print("\nTraining ANN...")

    model_start = time.time()

    ann = ANN(X_train_ord.shape[1])

    ann = train_neural_model(
        ann,
        X_train_ord,
        y_train,
        positive_weight
    )

    ann_probs = predict_neural_model(
        ann,
        X_val_ord
    )

    torch.save(
        {
            "model_state_dict": ann.cpu().state_dict(),
            "input_dim": X_train_ord.shape[1],
            "positive_weight": positive_weight
        },
        os.path.join(
            MODEL_DIR,
            f"fold_{fold_number}_ann.pt"
        )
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
        tree_method="hist",
        scale_pos_weight=positive_weight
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
        os.path.join(
            MODEL_DIR,
            f"fold_{fold_number}_xgb.joblib"
        )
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
        cnn_lstm,
        X_train_cnn,
        y_train,
        positive_weight
    )

    cnn_probs = predict_neural_model(
        cnn_lstm,
        X_val_cnn
    )

    torch.save(
        {
            "model_state_dict": cnn_lstm.cpu().state_dict(),
            "input_features": len(CNN_FEATURE_ORDER),
            "feature_order": CNN_FEATURE_ORDER,
            "positive_weight": positive_weight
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


    oof_frames.append(fold_oof)

    pd.concat(
        oof_frames,
        ignore_index=True
    ).to_csv(
        OOF_PATH,
        index=False
    )

    pd.DataFrame(fold_metrics).to_csv(
        METRICS_PATH,
        index=False
    )

    pd.DataFrame(weight_records).to_csv(
        WEIGHT_PATH,
        index=False
    )

    print(
        f"\nFold {fold_number} completed in "
        f"{(time.time() - fold_start) / 60:.2f} minutes."
    )


# ------------------------------------------------------------
# 14. Save final summary
# ------------------------------------------------------------

metrics_df = pd.DataFrame(fold_metrics)

summary_df = (
    metrics_df
    .groupby("Model")
    .agg({
        "Accuracy": ["mean", "std"],
        "Precision": ["mean", "std"],
        "Recall": ["mean", "std"],
        "F1": ["mean", "std"],
        "ROC_AUC": ["mean", "std"],
        "PR_AUC": ["mean", "std"],
        "Brier_Score": ["mean", "std"],
        "Training_Time_sec": ["mean", "std"]
    })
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


# ------------------------------------------------------------
# 15. Final validation
# ------------------------------------------------------------

expected_rows = N_FOLDS * len(MODEL_NAMES)

if len(metrics_df) != expected_rows:
    raise ValueError(
        f"Expected {expected_rows} metric rows, "
        f"found {len(metrics_df)}."
    )

oof_df = pd.read_csv(OOF_PATH)

if len(oof_df) != len(df):
    raise ValueError(
        f"Expected {len(df)} OOF records, "
        f"found {len(oof_df)}."
    )

if oof_df[ID_COLUMN].duplicated().any():
    raise ValueError("Duplicate OOF encounter IDs.")

if oof_df[list([
    "LR_Probability",
    "RF_Probability",
    "ANN_Probability",
    "XGB_Probability",
    "CNN_LSTM_Probability"
])].isna().any().any():
    raise ValueError("Missing OOF probabilities.")

if not oof_df[
    [
        "LR_Probability",
        "RF_Probability",
        "ANN_Probability",
        "XGB_Probability",
        "CNN_LSTM_Probability"
    ]
].apply(
    lambda column: column.between(0, 1).all()
).all():
    raise ValueError("Invalid OOF probabilities.")

print("\n" + "=" * 75)
print("CLASS-WEIGHTED TRAINING COMPLETED")
print("=" * 75)

print("\nCross-validation summary:")
print(summary_df.round(4).to_string(index=False))

print("\nSaved files:")
for path in [
    METRICS_PATH,
    SUMMARY_PATH,
    OOF_PATH,
    CONFIG_PATH,
    WEIGHT_PATH
]:
    print(path)

print("\nModel directory:")
print(MODEL_DIR)

print("\nIndependent test data was not used.")
