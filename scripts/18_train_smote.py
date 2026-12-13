# Experiment 18: SMOTE + patient-level 10-fold CV
# Development data only. SMOTE is applied to transformed TRAINING folds only.
# Limitation: ordinary SMOTE interpolates encoded categorical columns and may
# create fractional ordinal/one-hot values. SMOTENC is intentionally not used.

import os, gc, json, random, warnings, time
import numpy as np
import pandas as pd
import joblib
from imblearn.over_sampling import SMOTE
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OrdinalEncoder, OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, average_precision_score, brier_score_loss)
from xgboost import XGBClassifier
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

warnings.filterwarnings("ignore")
SEED, N_FOLDS, EPOCHS, BATCH_SIZE, LEARNING_RATE = 42, 10, 100, 512, 0.001
K_NEIGHBORS = 5
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
if torch.cuda.is_available(): torch.cuda.manual_seed_all(SEED)
torch.set_num_threads(2)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

BASE = "/mmfs1/scratch/geumbi.lee/diabetes_xai"
DEV = f"{BASE}/results/development_data.csv"
FOLDS = f"{BASE}/results/09_cv_fold_assignments.csv"
RES = f"{BASE}/results"
MODEL_DIR = f"{RES}/models_smote"
os.makedirs(MODEL_DIR, exist_ok=True)
METRICS_PATH = f"{RES}/18_smote_metrics_by_fold.csv"
SUMMARY_PATH = f"{RES}/18_smote_metrics_summary.csv"
OOF_PATH = f"{RES}/18_smote_oof_predictions.csv"
AUDIT_PATH = f"{RES}/18_smote_sampling_audit.csv"
CONFIG_PATH = f"{RES}/18_smote_config.json"

NUMERIC = ["number_inpatient","number_outpatient","number_emergency",
           "num_lab_procedures","num_procedures","num_medications",
           "number_diagnoses","time_in_hospital"]
CATEGORICAL = ["discharge_disposition_id","admission_type_id",
               "admission_source_id","max_glu_serum","A1Cresult","age",
               "gender","insulin","diabetesMed","change"]
FEATURES = NUMERIC + CATEGORICAL
CNN_ORDER = ["age","gender","admission_type_id","admission_source_id",
 "discharge_disposition_id","time_in_hospital","number_inpatient",
 "number_outpatient","number_emergency","num_lab_procedures",
 "num_procedures","number_diagnoses","num_medications","max_glu_serum",
 "A1Cresult","insulin","diabetesMed","change"]
TARGET, GROUP, ID, FOLD = "target_30d","patient_nbr","encounter_id","fold"
MODEL_NAMES = ["Logistic Regression","Random Forest","ANN","XGBoost","Hybrid CNN-LSTM"]

config = {
 "experiment":"SMOTE","seed":SEED,"n_folds":N_FOLDS,"threshold":0.5,
 "oversampling":True,"method":"SMOTE","k_neighbors":K_NEIGHBORS,
 "sampling_strategy":"auto","validation_oversampling":False,
 "independent_test_used":False,"device":str(DEVICE),
 "categorical_limitation":"Standard SMOTE interpolates encoded categorical columns and may create fractional values; SMOTENC is not used.",
 "epochs":EPOCHS,"batch_size":BATCH_SIZE,"learning_rate":LEARNING_RATE
}
with open(CONFIG_PATH,"w") as f: json.dump(config,f,indent=2)

def ordinal_preprocessor():
    num = Pipeline([("imputer",SimpleImputer(strategy="median")),
                    ("scaler",StandardScaler())])
    cat = Pipeline([("imputer",SimpleImputer(strategy="constant",fill_value="Missing")),
                    ("encoder",OrdinalEncoder(handle_unknown="use_encoded_value",unknown_value=-1))])
    return ColumnTransformer([("numeric",num,NUMERIC),("categorical",cat,CATEGORICAL)])

def xgb_preprocessor():
    num = Pipeline([("imputer",SimpleImputer(strategy="median"))])
    cat = Pipeline([("imputer",SimpleImputer(strategy="constant",fill_value="Missing")),
                    ("encoder",OneHotEncoder(handle_unknown="ignore",sparse_output=False))])
    return ColumnTransformer([("numeric",num,NUMERIC),("categorical",cat,CATEGORICAL)])

class ANN(nn.Module):
    def __init__(self,n):
        super().__init__()
        self.network=nn.Sequential(
            nn.Linear(n,128),nn.BatchNorm1d(128),nn.ReLU(),nn.Dropout(.30),
            nn.Linear(128,64),nn.BatchNorm1d(64),nn.ReLU(),nn.Dropout(.30),
            nn.Linear(64,32),nn.BatchNorm1d(32),nn.ReLU(),nn.Dropout(.30),
            nn.Linear(32,1))
    def forward(self,x): return self.network(x)

class HybridCNNLSTM(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv=nn.Conv1d(1,64,kernel_size=3,padding=1)
        self.relu=nn.ReLU(); self.pool=nn.MaxPool1d(2); self.dropout=nn.Dropout(.30)
        self.lstm=nn.LSTM(64,64,batch_first=True)
        self.fc1=nn.Linear(64,32); self.fc2=nn.Linear(32,1)
    def forward(self,x):
        x=x.unsqueeze(1); x=self.dropout(self.pool(self.relu(self.conv(x))))
        x=x.transpose(1,2); _,(h,_)=self.lstm(x)
        return self.fc2(self.relu(self.fc1(h[-1])))

def train_nn(model,X,y):
    model=model.to(DEVICE)
    xt=torch.tensor(np.asarray(X,dtype=np.float32),dtype=torch.float32)
    yt=torch.tensor(np.asarray(y,dtype=np.float32).reshape(-1,1),dtype=torch.float32)
    loader=DataLoader(TensorDataset(xt,yt),batch_size=BATCH_SIZE,shuffle=True,drop_last=True)
    opt=torch.optim.Adam(model.parameters(),lr=LEARNING_RATE)
    loss_fn=nn.BCEWithLogitsLoss(); model.train()
    for epoch in range(EPOCHS):
        total=0.0
        for xb,yb in loader:
            xb,yb=xb.to(DEVICE),yb.to(DEVICE); opt.zero_grad()
            loss=loss_fn(model(xb),yb); loss.backward(); opt.step(); total+=loss.item()
        if (epoch+1)%20==0:
            print(f"    Epoch {epoch+1}/{EPOCHS} Loss: {total/max(len(loader),1):.5f}",flush=True)
    return model

def predict_nn(model,X):
    model.eval()
    xt=torch.tensor(np.asarray(X,dtype=np.float32),dtype=torch.float32)
    loader=DataLoader(TensorDataset(xt),batch_size=BATCH_SIZE,shuffle=False)
    out=[]
    with torch.no_grad():
        for (xb,) in loader: out.extend(torch.sigmoid(model(xb.to(DEVICE))).cpu().numpy().ravel())
    return np.asarray(out)

def metrics(y,p):
    pred=(p>=.5).astype(int)
    return {"Accuracy":accuracy_score(y,pred),
      "Precision":precision_score(y,pred,zero_division=0),
      "Recall":recall_score(y,pred,zero_division=0),
      "F1":f1_score(y,pred,zero_division=0),
      "ROC_AUC":roc_auc_score(y,p),
      "PR_AUC":average_precision_score(y,p),
      "Brier_Score":brier_score_loss(y,p)}

def resample(X,y,fold,representation):
    counts=pd.Series(y).value_counts().to_dict()
    if min(counts.values()) <= K_NEIGHBORS:
        raise ValueError(f"Fold {fold}: insufficient minority samples for SMOTE: {counts}")
    sampler=SMOTE(sampling_strategy="auto",random_state=SEED,k_neighbors=K_NEIGHBORS)
    xr,yr=sampler.fit_resample(X,y)
    after=pd.Series(yr).value_counts().to_dict()
    print(f"{representation} SMOTE counts before={counts}, after={after}",flush=True)
    audit={"Fold":fold,"Representation":representation,
      "Train_Records_Before":len(y),"Train_Records_After":len(yr),
      "Negative_Before":counts.get(0,0),"Positive_Before":counts.get(1,0),
      "Negative_After":after.get(0,0),"Positive_After":after.get(1,0)}
    return np.asarray(xr,dtype=np.float32),np.asarray(yr,dtype=int),audit

print("="*72,flush=True)
print("EXPERIMENT 18: SMOTE + PATIENT-LEVEL 10-FOLD CV",flush=True)
print("Device:",DEVICE,"SMOTE version:",__import__("imblearn").__version__,flush=True)
df=pd.read_csv(DEV,low_memory=False); fold_df=pd.read_csv(FOLDS,low_memory=False)
needed=FEATURES+[TARGET,GROUP,ID]
missing=[c for c in needed if c not in df.columns]
if missing: raise ValueError(f"Missing columns: {missing}")
if df[ID].duplicated().any(): raise ValueError("Duplicate encounter_id.")
if fold_df[ID].duplicated().any(): raise ValueError("Duplicate fold assignment encounter_id.")
df=df.merge(fold_df[[ID,GROUP,FOLD]],on=[ID,GROUP],how="left",validate="one_to_one")
if df[FOLD].isna().any(): raise ValueError("Missing fold assignments.")
df[FOLD]=df[FOLD].astype(int); df[TARGET]=df[TARGET].astype(int)
if set(df[FOLD].unique())!=set(range(1,11)): raise ValueError("Expected folds 1..10.")
if not set(df[TARGET].unique()).issubset({0,1}): raise ValueError("Target must be binary.")
if df[GROUP].isna().any(): raise ValueError("Missing patient IDs.")
print("Development records:",len(df),"Unique patients:",df[GROUP].nunique(),
      "Positive rate:",round(df[TARGET].mean(),4),flush=True)

fold_metrics=[]; oof=[]; audit_rows=[]
for fold in range(1,11):
    print("\n"+"="*72+f"\nFOLD {fold}/10\n"+"="*72,flush=True)
    t0=time.time()
    tr=df[df[FOLD]!=fold].copy(); va=df[df[FOLD]==fold].copy()
    overlap=set(tr[GROUP]).intersection(set(va[GROUP]))
    if overlap: raise ValueError(f"Patient leakage in fold {fold}: {len(overlap)}")
    xr=tr[FEATURES].copy(); xv=va[FEATURES].copy()
    y=tr[TARGET].to_numpy(dtype=int); yv=va[TARGET].to_numpy(dtype=int)
    pred=va[[ID,GROUP,FOLD,TARGET]].copy()
    print("Train:",len(tr),"Validation:",len(va),"Positive train:",int(y.sum()),
          "Patient overlap:",len(overlap),flush=True)

    prep=ordinal_preprocessor()
    xt=np.asarray(prep.fit_transform(xr),dtype=np.float32)
    xval=np.asarray(prep.transform(xv),dtype=np.float32)
    if not np.isfinite(xt).all() or not np.isfinite(xval).all():
        raise ValueError(f"Non-finite ordinal data in fold {fold}")
    joblib.dump(prep,f"{MODEL_DIR}/fold_{fold}_ordinal_preprocessor.joblib")
    xts,ys,a=resample(xt,y,fold,"Ordinal"); audit_rows.append(a)

    t=time.time()
    lr=LogisticRegression(penalty="l2",C=1.0,solver="lbfgs",max_iter=2000,random_state=SEED,n_jobs=2)
    lr.fit(xts,ys); p=lr.predict_proba(xval)[:,1]
    joblib.dump(lr,f"{MODEL_DIR}/fold_{fold}_lr.joblib")
    fold_metrics.append({"Fold":fold,"Model":"Logistic Regression",**metrics(yv,p),"Training_Time_sec":time.time()-t})
    pred["LR_Probability"]=p

    t=time.time()
    rf=RandomForestClassifier(n_estimators=300,random_state=SEED,n_jobs=2)
    rf.fit(xts,ys); p=rf.predict_proba(xval)[:,1]
    joblib.dump(rf,f"{MODEL_DIR}/fold_{fold}_rf.joblib")
    fold_metrics.append({"Fold":fold,"Model":"Random Forest",**metrics(yv,p),"Training_Time_sec":time.time()-t})
    pred["RF_Probability"]=p

    t=time.time()
    ann=train_nn(ANN(xts.shape[1]),xts,ys); p=predict_nn(ann,xval)
    torch.save({"model_state_dict":ann.cpu().state_dict(),"input_dim":xts.shape[1]},
               f"{MODEL_DIR}/fold_{fold}_ann.pt")
    fold_metrics.append({"Fold":fold,"Model":"ANN",**metrics(yv,p),"Training_Time_sec":time.time()-t})
    pred["ANN_Probability"]=p
    del ann; gc.collect()
    if torch.cuda.is_available(): torch.cuda.empty_cache()

    t=time.time()
    xp=xgb_preprocessor()
    xxt=np.asarray(xp.fit_transform(xr),dtype=np.float32)
    xxv=np.asarray(xp.transform(xv),dtype=np.float32)
    xxs,xys,ax=resample(xxt,y,fold,"OneHot"); audit_rows.append(ax)
    xgb=XGBClassifier(n_estimators=100,max_depth=5,learning_rate=.05,subsample=.80,
        objective="binary:logistic",eval_metric="aucpr",random_state=SEED,n_jobs=2,tree_method="hist")
    xgb.fit(xxs,xys); p=xgb.predict_proba(xxv)[:,1]
    joblib.dump(xp,f"{MODEL_DIR}/fold_{fold}_xgb_preprocessor.joblib")
    joblib.dump(xgb,f"{MODEL_DIR}/fold_{fold}_xgb.joblib")
    fold_metrics.append({"Fold":fold,"Model":"XGBoost",**metrics(yv,p),"Training_Time_sec":time.time()-t})
    pred["XGB_Probability"]=p
    del xp,xgb,xxt,xxv,xxs,xys; gc.collect()

    t=time.time()
    idx=[FEATURES.index(f) for f in CNN_ORDER]
    xcnn=xts[:,idx]; vcnn=xval[:,idx]
    cnn=train_nn(HybridCNNLSTM(),xcnn,ys); p=predict_nn(cnn,vcnn)
    torch.save({"model_state_dict":cnn.cpu().state_dict(),
       "input_features":len(CNN_ORDER),"feature_order":CNN_ORDER},
       f"{MODEL_DIR}/fold_{fold}_cnn_lstm.pt")
    fold_metrics.append({"Fold":fold,"Model":"Hybrid CNN-LSTM",**metrics(yv,p),"Training_Time_sec":time.time()-t})
    pred["CNN_LSTM_Probability"]=p

    oof.append(pred)
    pd.concat(oof,ignore_index=True).to_csv(OOF_PATH,index=False)
    pd.DataFrame(fold_metrics).to_csv(METRICS_PATH,index=False)
    pd.DataFrame(audit_rows).to_csv(AUDIT_PATH,index=False)
    print(f"Fold {fold} completed in {(time.time()-t0)/60:.2f} minutes.",flush=True)
    del cnn,xt,xval,xts,ys,xcnn,vcnn
    gc.collect()
    if torch.cuda.is_available(): torch.cuda.empty_cache()

m=pd.DataFrame(fold_metrics)
m.to_csv(METRICS_PATH,index=False)
cols=["Accuracy","Precision","Recall","F1","ROC_AUC","PR_AUC","Brier_Score","Training_Time_sec"]
s=m.groupby("Model")[cols].agg(["mean","std"])
s.columns=[f"{a}_{b}" for a,b in s.columns]
s.reset_index().to_csv(SUMMARY_PATH,index=False)
pd.DataFrame(audit_rows).to_csv(AUDIT_PATH,index=False)
if len(m)!=50: raise RuntimeError(f"Expected 50 model-fold rows, got {len(m)}")
all_oof=pd.concat(oof,ignore_index=True)
if len(all_oof)!=len(df): raise RuntimeError("OOF rows do not match development records.")
if (pd.DataFrame(audit_rows).get("Patient_Overlap",pd.Series([0]))!=0).any():
    raise RuntimeError("Patient overlap detected.")
print("\nEXPERIMENT 18 COMPLETED",flush=True)
print(m.groupby("Model")[cols].mean().round(4),flush=True)
print("\nSummary:",flush=True); print(s.reset_index().round(4),flush=True)
print("\nSaved:",METRICS_PATH,SUMMARY_PATH,OOF_PATH,AUDIT_PATH,CONFIG_PATH,MODEL_DIR,flush=True)
print("Independent test data was not used. Validation folds were not oversampled.",flush=True)
print("Caution: ordinary SMOTE can generate fractional encoded categorical values.",flush=True)
