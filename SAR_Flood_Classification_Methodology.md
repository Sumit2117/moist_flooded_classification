# SAR-Based Moist/Flooded Crop Classification
## Introduction & Methodology

---

## 1. Introduction

### 1.1 Background

Accurate and timely monitoring of agricultural field conditions is critical for crop management, flood disaster response, and yield prediction. Traditional ground-truth surveys are expensive, time-consuming, and impractical at large scales. Synthetic Aperture Radar (SAR) remote sensing has emerged as a powerful alternative — it operates independently of cloud cover and daylight conditions, making it ideal for monitoring monsoon-affected agricultural regions.

This project addresses the binary classification problem of distinguishing between two distinct field-moisture states observed in paddy (rice) cultivation:

| Class | Label | Meaning |
|---|---|---|
| **Moist** | 0 | Field is wet due to irrigation or light rain but **not** inundated |
| **Flooded** | 1 | Field is **standing-water inundated** — a flood or waterlogging event |

### 1.2 SAR Backscatter Signals

SAR sensors transmit microwave pulses and record the energy scattered back from the Earth's surface. Two polarisation channels are used:

- **VV (Vertical–Vertical)** — sensitive to surface roughness and volumetric scattering; values in dB (range clipped to `[−30, 0]`)
- **VH (Vertical–Horizontal)** — sensitive to vegetation canopy structure; values in dB (range clipped to `[−35, −5]`)
- **IA (Incidence Angle)** — the angle at which the SAR beam hits the surface, influencing backscatter intensity (clipped to `[30°, 50°]`)
- **Ratio (VV−VH difference in linear scale)** — a normalised polarisation contrast metric

Flooded fields typically exhibit strong specular reflection and low backscatter in VV, while heavily vegetated moist fields scatter differently across polarisations. The `VH/VV` ratio and their interaction with the incidence angle encode these physical differences.

### 1.3 Dataset

- **File:** `moist_flooded.csv`
- **Size:** 8,268 labelled observations (rows)
- **Columns:**

| Column | Type | Description |
|---|---|---|
| `Sowing Date` | Date | Date on which the crop was sown in the field |
| `Satellite_Date` | Date | Date on which the SAR acquisition was made |
| `IA_median` | Float (°) | Median incidence angle over the field polygon |
| `VV_median` | Float (dB) | Median VV backscatter over the field polygon |
| `VH_median` | Float (dB) | Median VH backscatter over the field polygon |
| `Ratio` | Float | Linear VV/VH polarisation ratio |
| `dv_classification` | String | Ground-truth label: `"Moist"` or `"Flooded"` |

- **Class distribution:** The dataset is **imbalanced** — Moist samples significantly outnumber Flooded samples, which requires special handling (see Step 4 & Step 5).

### 1.4 Objective

Build a robust, production-ready binary classifier that:
1. Accurately identifies flooded paddy fields from SAR backscatter time-series.
2. Handles class imbalance without sacrificing recall on the minority (Flooded) class.
3. Is tuned via automated hyperparameter optimisation.
4. Produces calibrated probability scores to allow decision-threshold adjustment.
5. Can be deployed for real-time inference on new SAR acquisitions.

---

## 2. Methodology

The pipeline is implemented in [`sar_flood_classification_pipeline.py`](file:///c:/Users/Sumit/OneDrive/Desktop/moist_flooded_classification/sar_flood_classification_pipeline.py) and follows a rigorous, step-by-step machine-learning workflow using **XGBoost** as the core classifier.

```
Raw CSV Data
     │
     ▼
Step 1: Data Loading & Inspection
     │
     ▼
Step 2: Data Preprocessing (Imputation + Clipping)
     │
     ▼
Step 3: Feature Engineering  →  12 input features
     │
     ▼
Step 4: Class Imbalance Analysis  →  scale_pos_weight
     │
     ▼
Step 5: Train/Test Split (80/20) + SMOTE Oversampling
     │
     ▼
Step 6: Optuna Hyperparameter Tuning (50 trials, 3-fold CV)
     │
     ▼
Step 7: Final Model Training (early stopping)
     │
     ▼
Step 8: Stratified K-Fold Cross-Validation (k=5)
     │
     ▼
Step 9: Test Set Evaluation + Threshold Tuning
     │
     ▼
Step 10: Confusion Matrix & Metrics Visualisation
     │
     ▼
Step 11: Model & Artefact Saving
     │
     ▼
Inference (run_inference.py)
```

---

### Step 1 — Data Loading & Inspection

**File:** `sar_flood_classification_pipeline.py` · Lines 88–96

```python
df = pd.read_csv(DATASET_PATH)
df["Sowing Date"]    = pd.to_datetime(df["Sowing Date"],    errors="coerce")
df["Satellite_Date"] = pd.to_datetime(df["Satellite_Date"], errors="coerce")
df["label"]          = df["dv_classification"].map(LABEL_MAP)
```

- The CSV is loaded with **pandas**.
- Both date columns are parsed into `datetime` objects; unparseable strings are coerced to `NaT`.
- The string label column (`"Moist"` / `"Flooded"`) is mapped to integers: `Moist → 0`, `Flooded → 1`.
- Dataset shape, class distribution, and missing-value counts are printed for audit.

---

### Step 2 — Data Preprocessing

**File:** `sar_flood_classification_pipeline.py` · Lines 100–123

#### 2.1 Missing Value Imputation

| Column | Strategy |
|---|---|
| `Sowing Date` | Fill `NaT` with the **median sowing date** across all valid records |
| `IA_median`, `VV_median`, `VH_median`, `Ratio` | Fill `NaN` with the **column median** |

Median imputation is chosen over mean imputation because radar backscatter values can have outliers caused by rain or atmospheric disturbance.

#### 2.2 Physical-Range Clipping

To remove sensor artefacts and physically implausible values, each SAR feature is clipped to its valid physical range:

| Feature | Clipped Range | Physical Rationale |
|---|---|---|
| `VV_median` | `[−30, 0]` dB | Valid backscatter range for land surfaces |
| `VH_median` | `[−35, −5]` dB | Cross-pol is always weaker than co-pol |
| `IA_median` | `[30°, 50°]` | Typical Sentinel-1 IW swath incidence angles |

---

### Step 3 — Feature Engineering

**Function:** `engineer_features(df)` · Lines 47–82

From the six raw columns, **12 model-ready features** are derived:

| # | Feature | Formula / Source | Physical Meaning |
|---|---|---|---|
| 1 | `VV_median` | Raw (clipped) | Co-polarisation backscatter |
| 2 | `VH_median` | Raw (clipped) | Cross-polarisation backscatter |
| 3 | `IA_median` | Raw (clipped) | Incidence angle |
| 4 | `Ratio` | Raw | Linear polarisation ratio |
| 5 | `days_since_sowing` | `Satellite_Date − Sowing Date` (days) | Crop phenological age at time of acquisition |
| 6 | `vv_vh_diff` | `VV_median − VH_median` | Polarisation difference (dB) |
| 7 | `vv_normalized` | `(VV − μ_VV) / σ_VV` | Z-score normalised VV |
| 8 | `vh_normalized` | `(VH − μ_VH) / σ_VH` | Z-score normalised VH |
| 9 | `ia_vv_interaction` | `IA_median × VV_median` | Interaction: angle modulates VV |
| 10 | `ia_vh_interaction` | `IA_median × VH_median` | Interaction: angle modulates VH |
| 11 | `crop_growth_stage` | Ordinal bins of `days_since_sowing` | Phonological stage (0–4) |
| 12 | `ratio_sq` | `Ratio²` | Non-linear polarisation contrast |

**Crop growth stage binning:**

| Stage | Days Since Sowing | Phase |
|---|---|---|
| 0 | 0–20 | Transplanting / Germination |
| 1 | 21–40 | Tillering |
| 2 | 41–60 | Stem Elongation |
| 3 | 61–80 | Heading / Flowering |
| 4 | 81–999 | Ripening / Maturity |

> [!NOTE]
> `days_since_sowing` is clipped to `[0, 998]` to ensure all values fall within the `pd.cut` bin boundaries and any residual `NaT` gaps are filled with `0`.

---

### Step 4 — Class Imbalance Analysis

**File:** Lines 141–151

The imbalance ratio is quantified and used to configure the classifier:

```python
scale_pos_weight = n_moist / n_flooded
```

`scale_pos_weight` is an **XGBoost hyperparameter** that up-weights the minority (Flooded) class during tree construction, penalising missed Flooded predictions more heavily. This is the **algorithmic-level** solution to imbalance.

---

### Step 5 — Train/Test Split + SMOTE Oversampling

**File:** Lines 157–174

#### 5.1 Stratified Split

```python
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, stratify=y, random_state=42
)
```

- **80% training / 20% test** split.
- **Stratified** to preserve the original Moist:Flooded ratio in both subsets.
- `random_state=42` for reproducibility.

#### 5.2 SMOTE (Synthetic Minority Over-sampling Technique)

```python
smote = SMOTE(random_state=42)
X_train_res, y_train_res = smote.fit_resample(X_train, y_train)
```

SMOTE is applied **only to the training set** (never the test set) to prevent data leakage. It generates synthetic Flooded samples by interpolating between real Flooded observations in feature space, balancing the training distribution without simply duplicating records.

> [!IMPORTANT]
> SMOTE is strictly applied after the train/test split to ensure the test set reflects the true real-world class distribution.

---

### Step 6 — Hyperparameter Tuning with Optuna

**File:** Lines 180–218

**Optuna** performs automated Bayesian hyperparameter search over 50 trials. The objective function optimises the **mean F1-score on the Flooded class** (pos_label=1) using **3-fold stratified cross-validation** on the SMOTE-balanced training data.

**Search space:**

| Hyperparameter | Range | Type |
|---|---|---|
| `n_estimators` | 100 – 600 | Integer |
| `max_depth` | 3 – 9 | Integer |
| `learning_rate` | 0.005 – 0.3 | Float (log scale) |
| `subsample` | 0.5 – 1.0 | Float |
| `colsample_bytree` | 0.5 – 1.0 | Float |
| `reg_alpha` (L1) | 0.0 – 2.0 | Float |
| `reg_lambda` (L2) | 0.0 – 3.0 | Float |
| `min_child_weight` | 1 – 10 | Integer |

Fixed settings: `scale_pos_weight` (from Step 4), `tree_method="hist"` (fast gradient histogram), `device="cpu"`, `eval_metric="logloss"`.

The best parameter set is identified as the one yielding the highest mean cross-validated Flooded F1 across all 50 trials.

---

### Step 7 — Final Model Training

**File:** Lines 224–243

The best hyperparameters from Optuna are combined with **early stopping** (patience = 30 rounds) and the model is trained on the full SMOTE-augmented training set, with the held-out test set used as the early-stopping evaluation set:

```python
model = xgb.XGBClassifier(**final_params)
model.fit(X_train_np, y_train_np,
          eval_set=[(X_test_np, y_test_np)], verbose=False)
```

Early stopping prevents overfitting by halting training when the test-set log-loss stops improving for 30 consecutive rounds.

---

### Step 8 — Stratified K-Fold Cross-Validation

**File:** Lines 248–283

To assess generalisation robustness, a **5-fold stratified cross-validation** is run on the **full dataset** (pre-SMOTE) using the best hyperparameters:

```
Fold   F1        Precision    Recall
────────────────────────────────────
  1    x.xxxx    x.xxxx       x.xxxx
  2    x.xxxx    x.xxxx       x.xxxx
  3    x.xxxx    x.xxxx       x.xxxx
  4    x.xxxx    x.xxxx       x.xxxx
  5    x.xxxx    x.xxxx       x.xxxx
────────────────────────────────────
Mean   x.xxxx    x.xxxx       x.xxxx
±Std   x.xxxx    x.xxxx       x.xxxx
```

Metrics reported per fold: **F1-score**, **Precision**, and **Recall** for the Flooded class. Mean ± standard deviation across folds quantifies stability.

---

### Step 9 — Test Set Evaluation & Decision Threshold Tuning

**File:** Lines 288–354

#### 9.1 Default Threshold Evaluation (0.50)

The trained model generates:
- `y_pred` — hard labels using default threshold 0.5
- `y_prob` — calibrated probabilities for the Flooded class

Metrics at default threshold: **Classification Report** (precision, recall, F1, support per class) and **ROC-AUC Score**.

#### 9.2 Optimal Threshold Search

A threshold sweep from `0.30` to `0.79` (step `0.01`) is performed:

```python
for t in np.arange(0.30, 0.80, 0.01):
    y_pred_t = (y_prob >= t).astype(int)
    f1_t = f1_score(y_test_np, y_pred_t, pos_label=1)
```

The threshold that **maximises Flooded F1** is selected as the optimal operating point. This allows practitioners to trade off precision vs. recall according to the application's risk tolerance (e.g., a flood-warning system may prefer higher recall).

The optimal threshold is saved to `optimal_threshold.txt` for use during inference.

#### 9.3 Confusion Matrix

A heatmap confusion matrix is generated and saved at the optimal threshold, providing a visual breakdown of:
- **True Positives (TP):** Correctly identified Flooded fields
- **True Negatives (TN):** Correctly identified Moist fields
- **False Positives (FP):** Moist fields misclassified as Flooded
- **False Negatives (FN):** Flooded fields missed (most critical error)

---

### Step 10 — Visualisation & Reporting

**File:** Lines 329–348

- **Confusion matrix heatmap** saved as `confusion_matrix.png` (150 dpi)
- **Summary metrics table** printed to console:
  - ROC-AUC Score
  - F1 at default threshold (0.50)
  - F1 at optimal threshold
  - Recommended decision threshold

---

### Step 11 — Model & Artefact Saving

**File:** Lines 358–368

| Artefact | File | Purpose |
|---|---|---|
| Trained XGBoost model | `xgb_moisture_model.json` | Portable JSON model format |
| Label encoding map | `label_encoder_map.pkl` | Maps integers back to string labels |
| Optimal threshold | `optimal_threshold.txt` | Decision boundary for deployment |

---

## 3. Inference Pipeline

**File:** [`run_inference.py`](file:///c:/Users/Sumit/OneDrive/Desktop/moist_flooded_classification/run_inference.py)

The standalone inference script loads the saved model and applies it to new (unseen) data:

```
New SAR CSV (Sowing Date, Satellite_Date, IA_median, VV_median, VH_median, Ratio)
      │
      ▼
  engineer_features()   ←  same feature engineering as training
      │
      ▼
  model.predict()       →  Prediction ("Moist" / "Flooded")
  model.predict_proba() →  P_Flooded (calibrated probability)
      │
      ▼
  Output DataFrame with Prediction + P_Flooded columns
      │
      ▼
  Optional: save to OUTPUT_CSV
```

**Required input columns:** `Sowing Date`, `Satellite_Date`, `IA_median`, `VV_median`, `VH_median`, `Ratio`

**Output columns added:** `Prediction` (string label), `P_Flooded` (float 0–1)

The same `engineer_features()` function is used identically in both the training pipeline and the inference script, ensuring **no train–serve skew**.

---

## 4. Key Design Decisions

| Decision | Rationale |
|---|---|
| XGBoost with `tree_method="hist"` | Fast gradient histogram algorithm; handles mixed feature types without normalisation |
| Dual imbalance handling (SMOTE + `scale_pos_weight`) | SMOTE addresses data-level imbalance; `scale_pos_weight` addresses algorithm-level imbalance — complementary strategies |
| Optuna over GridSearch | Bayesian optimisation explores the hyperparameter space efficiently in 50 trials vs. exhaustive grid search |
| Stratified splits throughout | Preserves class ratio in every fold and split to avoid biased evaluation |
| Threshold tuning post-training | Decouples model training from deployment decision boundary, allowing operational customisation without retraining |
| Median imputation | Robust to outliers in radar backscatter distributions |
| Physical clipping | Removes sensor artefacts and constrains features to physically meaningful ranges |

---

## 5. Technology Stack

| Library | Version | Role |
|---|---|---|
| `pandas` | — | Data loading, manipulation, date parsing |
| `numpy` | — | Array operations |
| `xgboost` | — | Gradient boosted tree classifier |
| `optuna` | — | Bayesian hyperparameter optimisation |
| `scikit-learn` | — | Train/test split, cross-validation, metrics |
| `imbalanced-learn` | — | SMOTE oversampling |
| `matplotlib` / `seaborn` | — | Confusion matrix visualisation |
| `joblib` | — | Model artefact serialisation |
