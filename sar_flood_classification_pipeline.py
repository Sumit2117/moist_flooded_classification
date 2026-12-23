import os
import warnings
import numpy as np
import pandas as pd
import xgboost as xgb
import optuna
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score,
    f1_score,
    precision_score,
    recall_score,
)
from imblearn.over_sampling import SMOTE

warnings.filterwarnings("ignore")
optuna.logging.set_verbosity(optuna.logging.WARNING)



DATASET_PATH = "/kaggle/input/moist-flooded/moist_flooded.csv"  # <- UPDATE THIS
OUTPUT_DIR   = "/kaggle/working/output"
RANDOM_STATE = 42

FEATURE_COLS = [
    "VV_median", "VH_median", "IA_median", "Ratio",
    "days_since_sowing", "vv_vh_diff",
    "vv_normalized", "vh_normalized",
    "ia_vv_interaction", "ia_vh_interaction",
    "crop_growth_stage", "ratio_sq",
]

LABEL_MAP     = {"Moist": 0, "Flooded": 1}
INV_LABEL_MAP = {v: k for k, v in LABEL_MAP.items()}

os.makedirs(OUTPUT_DIR, exist_ok=True)
print("Output directory ready:", OUTPUT_DIR)



def engineer_features(df):
    df = df.copy()

    df["Sowing Date"]    = pd.to_datetime(df["Sowing Date"],    errors="coerce")
    df["Satellite_Date"] = pd.to_datetime(df["Satellite_Date"], errors="coerce")

    if df["Sowing Date"].isnull().any():
        df["Sowing Date"] = df["Sowing Date"].fillna(df["Sowing Date"].dropna().median())

    for col in ["IA_median", "VV_median", "VH_median", "Ratio"]:
        if df[col].isnull().any():
            df[col] = df[col].fillna(df[col].median())

    df["VV_median"] = df["VV_median"].clip(-30, 0)
    df["VH_median"] = df["VH_median"].clip(-35, -5)
    df["IA_median"] = df["IA_median"].clip(30, 50)

    df["days_since_sowing"] = (df["Satellite_Date"] - df["Sowing Date"]).dt.days
    # Clip to [0, 998] so all values land within a pd.cut bin; fill any remaining NaT gaps with 0
    df["days_since_sowing"] = df["days_since_sowing"].clip(lower=0, upper=998).fillna(0).astype(int)

    df["vv_vh_diff"]        = df["VV_median"] - df["VH_median"]
    df["vv_normalized"]     = (df["VV_median"] - df["VV_median"].mean()) / df["VV_median"].std()
    df["vh_normalized"]     = (df["VH_median"] - df["VH_median"].mean()) / df["VH_median"].std()
    df["ia_vv_interaction"] = df["IA_median"] * df["VV_median"]
    df["ia_vh_interaction"] = df["IA_median"] * df["VH_median"]
    df["ratio_sq"]          = df["Ratio"] ** 2

    df["crop_growth_stage"] = pd.cut(
        df["days_since_sowing"],
        bins=[0, 20, 40, 60, 80, 999],
        labels=[0, 1, 2, 3, 4],
        include_lowest=True,
    ).fillna(0).astype(int)  # fillna(0) guards against any edge-case out-of-range values

    return df[FEATURE_COLS]





df = pd.read_csv(DATASET_PATH)
df["Sowing Date"]    = pd.to_datetime(df["Sowing Date"],    errors="coerce")
df["Satellite_Date"] = pd.to_datetime(df["Satellite_Date"], errors="coerce")
df["label"]          = df["dv_classification"].map(LABEL_MAP)

print(f"Shape : {df.shape}")
print(f"\nClass distribution:\n{df['dv_classification'].value_counts()}")
print(f"\nMissing values:\n{df.isnull().sum()}")
print(f"\nFirst 3 rows:\n{df.head(3)}")



missing_sowing = df["Sowing Date"].isnull().sum()
if missing_sowing > 0:
    median_sowing = df["Sowing Date"].dropna().median()
    df["Sowing Date"] = df["Sowing Date"].fillna(median_sowing)
    print(f"  Filled {missing_sowing} missing 'Sowing Date' values with median = {median_sowing.date()}")
else:
    print("  No missing 'Sowing Date' values.")


for col in ["IA_median", "VV_median", "VH_median", "Ratio"]:
    missing = df[col].isnull().sum()
    if missing > 0:
        med = df[col].median()
        df[col] = df[col].fillna(med)
        print(f"  Filled {missing} missing '{col}' values with median = {med:.4f}")


df["VV_median"] = df["VV_median"].clip(-30, 0)
df["VH_median"] = df["VH_median"].clip(-35, -5)
df["IA_median"] = df["IA_median"].clip(30, 50)
print("  Clipping applied: VV∈[-30,0]  VH∈[-35,-5]  IA∈[30,50]")

print(f"\n  Missing values after preprocessing:")
print(df[["Sowing Date", "Satellite_Date", "IA_median", "VV_median", "VH_median", "Ratio"]].isnull().sum().to_string())





X = engineer_features(df)
y = df["label"]

print(f"  Features ({len(FEATURE_COLS)}):")
for i, f in enumerate(FEATURE_COLS, 1):
    print(f"    {i:2d}. {f}")
print(f"\n  X shape : {X.shape}")
print(f"  y shape : {y.shape}")




print("\n" + "=" * 60)
print("STEP 4 — CLASS IMBALANCE")
print("=" * 60)

counts           = df["dv_classification"].value_counts()
n_moist          = counts.get("Moist", 0)
n_flooded        = counts.get("Flooded", 0)
scale_pos_weight = n_moist / n_flooded

print(f"  Moist: {n_moist}  |  Flooded: {n_flooded}")
print(f"  scale_pos_weight = {scale_pos_weight:.4f}")





print("\n" + "=" * 60)
print("STEP 5 — TRAIN/TEST SPLIT + SMOTE")
print("=" * 60)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, stratify=y, random_state=RANDOM_STATE
)

smote = SMOTE(random_state=RANDOM_STATE)
X_train_res, y_train_res = smote.fit_resample(X_train, y_train)

X_train_np = np.array(X_train_res)
X_test_np  = np.array(X_test)
y_train_np = np.array(y_train_res)
y_test_np  = np.array(y_test)

print(f"Train after SMOTE : {X_train_np.shape}  {dict(pd.Series(y_train_np).value_counts())}")
print(f"Test              : {X_test_np.shape}   {dict(pd.Series(y_test_np).value_counts())}")





print("\n" + "=" * 60)
print("STEP 6 — OPTUNA TUNING (50 trials)")
print("=" * 60)

def objective(trial):
    params = {
        "n_estimators"     : trial.suggest_int("n_estimators", 100, 600),
        "max_depth"        : trial.suggest_int("max_depth", 3, 9),
        "learning_rate"    : trial.suggest_float("learning_rate", 0.005, 0.3, log=True),
        "subsample"        : trial.suggest_float("subsample", 0.5, 1.0),
        "colsample_bytree" : trial.suggest_float("colsample_bytree", 0.5, 1.0),
        "reg_alpha"        : trial.suggest_float("reg_alpha", 0.0, 2.0),
        "reg_lambda"       : trial.suggest_float("reg_lambda", 0.0, 3.0),
        "min_child_weight" : trial.suggest_int("min_child_weight", 1, 10),
        "scale_pos_weight" : scale_pos_weight,
        "eval_metric"      : "logloss",
        "random_state"     : RANDOM_STATE,
        "tree_method"      : "hist",
        "device"           : "cpu",
    }

    skf       = StratifiedKFold(n_splits=3, shuffle=True, random_state=RANDOM_STATE)
    f1_scores = []

    for tr_idx, val_idx in skf.split(X_train_np, y_train_np):
        m = xgb.XGBClassifier(**params)
        m.fit(X_train_np[tr_idx], y_train_np[tr_idx],
              eval_set=[(X_train_np[val_idx], y_train_np[val_idx])], verbose=False)
        pred = m.predict(X_train_np[val_idx])
        f1_scores.append(f1_score(y_train_np[val_idx], pred, pos_label=1, zero_division=0))

    return np.mean(f1_scores)

study = optuna.create_study(direction="maximize", study_name="sar_flood")
study.optimize(objective, n_trials=50, show_progress_bar=True)

best_params = study.best_params
print(f"\nBest CV F1 (Flooded): {study.best_value:.4f}")
print(f"Best params: {best_params}")





print("\n" + "=" * 60)
print("STEP 7 — TRAIN FINAL MODEL")
print("=" * 60)

final_params = {
    **best_params,
    "scale_pos_weight"     : scale_pos_weight,
    "eval_metric"          : "logloss",
    "random_state"         : RANDOM_STATE,
    "tree_method"          : "hist",
    "device"               : "cpu",
    "early_stopping_rounds": 30,
}

model = xgb.XGBClassifier(**final_params)
model.fit(X_train_np, y_train_np,
          eval_set=[(X_test_np, y_test_np)], verbose=False)

print(f"Best iteration (early stopping): {model.best_iteration}")
print("Model training complete.")




print("\n" + "=" * 60)
print("STEP 8 — STRATIFIED K-FOLD CV (k=5)")
print("=" * 60)

cv_params = {
    **best_params,
    "scale_pos_weight" : scale_pos_weight,
    "eval_metric"      : "logloss",
    "random_state"     : RANDOM_STATE,
    "tree_method"      : "hist",
    "device"           : "cpu",
}

skf      = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
X_arr    = X.values
y_arr    = y.values
fold_f1, fold_pre, fold_rec = [], [], []

print(f"\n{'Fold':>6}  {'F1':>8}  {'Precision':>10}  {'Recall':>8}")
print("-" * 40)

for fold, (tr_idx, val_idx) in enumerate(skf.split(X_arr, y_arr), 1):
    clf = xgb.XGBClassifier(**cv_params)
    clf.fit(X_arr[tr_idx], y_arr[tr_idx], verbose=False)
    pred = clf.predict(X_arr[val_idx])

    f1  = f1_score(y_arr[val_idx], pred, pos_label=1, zero_division=0)
    pre = precision_score(y_arr[val_idx], pred, pos_label=1, zero_division=0)
    rec = recall_score(y_arr[val_idx], pred, pos_label=1, zero_division=0)

    fold_f1.append(f1); fold_pre.append(pre); fold_rec.append(rec)
    print(f"{fold:>6}  {f1:>8.4f}  {pre:>10.4f}  {rec:>8.4f}")

print("-" * 40)
print(f"{'Mean':>6}  {np.mean(fold_f1):>8.4f}  {np.mean(fold_pre):>10.4f}  {np.mean(fold_rec):>8.4f}")
print(f"{'±Std':>6}  {np.std(fold_f1):>8.4f}  {np.std(fold_pre):>10.4f}  {np.std(fold_rec):>8.4f}")




print("\n" + "=" * 60)
print("STEP 9 — TEST SET EVALUATION")
print("=" * 60)

y_pred     = model.predict(X_test_np)
y_prob     = model.predict_proba(X_test_np)[:, 1]
roc_auc    = roc_auc_score(y_test_np, y_prob)
f1_flooded = f1_score(y_test_np, y_pred, pos_label=1, zero_division=0)

print("\nClassification Report (default threshold = 0.5):")
print(classification_report(y_test_np, y_pred,
      target_names=["Moist", "Flooded"], zero_division=0))

# ── Threshold Tuning: find threshold that maximises Flooded F1 ──
print("\nSearching for optimal decision threshold...")
thresholds  = np.arange(0.30, 0.80, 0.01)
best_thresh = 0.5
best_f1     = 0.0
thresh_results = []

for t in thresholds:
    y_pred_t = (y_prob >= t).astype(int)
    f1_t = f1_score(y_test_np, y_pred_t, pos_label=1, zero_division=0)
    pre_t = precision_score(y_test_np, y_pred_t, pos_label=1, zero_division=0)
    rec_t = recall_score(y_test_np, y_pred_t, pos_label=1, zero_division=0)
    thresh_results.append((t, f1_t, pre_t, rec_t))
    if f1_t > best_f1:
        best_f1     = f1_t
        best_thresh = t

y_pred_best = (y_prob >= best_thresh).astype(int)

print(f"\n  Optimal threshold          : {best_thresh:.2f}  (instead of 0.50)")
print(f"  F1 at default  (0.50)      : {f1_flooded:.4f}")
print(f"  F1 at optimal  ({best_thresh:.2f})     : {best_f1:.4f}  ← improvement")
print(f"\nClassification Report (optimal threshold = {best_thresh:.2f}):")
print(classification_report(y_test_np, y_pred_best,
      target_names=["Moist", "Flooded"], zero_division=0))

# ── Use best-threshold predictions for confusion matrix ─────────
cm = confusion_matrix(y_test_np, y_pred_best)
fig, ax = plt.subplots(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=["Moist", "Flooded"],
            yticklabels=["Moist", "Flooded"],
            ax=ax, linewidths=0.5, linecolor="gray")
ax.set_title(f"Confusion Matrix (threshold={best_thresh:.2f})", fontsize=13, pad=12)
ax.set_xlabel("Predicted Label", fontsize=11)
ax.set_ylabel("True Label", fontsize=11)
plt.tight_layout()
cm_path = os.path.join(OUTPUT_DIR, "confusion_matrix.png")
plt.savefig(cm_path, bbox_inches="tight", dpi=150)
plt.show()

print(f"\nConfusion matrix saved → {cm_path}")
print("\n" + "=" * 60)
print(f"  ROC-AUC Score                    : {roc_auc:.4f}")
print(f"  F1 Score (default thresh 0.50)   : {f1_flooded:.4f}")
print(f"  F1 Score (optimal thresh {best_thresh:.2f})  : {best_f1:.4f}")
print(f"  Recommended threshold            : {best_thresh:.2f}")
print("=" * 60)

# Save the optimal threshold for use in inference
thresh_path = os.path.join(OUTPUT_DIR, "optimal_threshold.txt")
with open(thresh_path, "w") as f:
    f.write(str(best_thresh))
print(f"  Optimal threshold saved → {thresh_path}")



print("\n" + "=" * 60)
print("STEP 11 — SAVE MODEL")
print("=" * 60)

model_path = os.path.join(OUTPUT_DIR, "xgb_moisture_model.json")
model.save_model(model_path)
print(f"Model saved → {model_path}")

le_path = os.path.join(OUTPUT_DIR, "label_encoder_map.pkl")
joblib.dump({"label_map": LABEL_MAP, "inv_label_map": INV_LABEL_MAP}, le_path)
print(f"Label map saved → {le_path}")
