# Moist or flooded? Classifying paddy fields with SAR

This project uses XGBoost to classify a field on a satellite observation date as **Moist** (wet soil) or **Flooded** (standing water). It takes field-level synthetic aperture radar (SAR) measurements and crop dates as CSV input. The trained model and label map are included, so you can run predictions immediately.

## Run the built-in example

From the repository root, use a Python 3.12 virtual environment with the following packages.

```sh
python -m pip install numpy pandas joblib scikit-learn xgboost==3.2.0
python -X utf8 run_inference.py
```

Keep `xgb_moisture_model.json` and `label_encoder_map.pkl` beside [run_inference.py](run_inference.py). The script prints predictions for two built-in observations.

## Predict from a CSV

The 19 observations in [test_classification.csv](test_classification.csv) use day-first dates. Run this Python example from the repository root to parse them explicitly and save the results.

```python
import pandas as pd
from run_inference import load_model, predict

data = pd.read_csv("test_classification.csv")
for column in ["Sowing Date", "Satellite_Date"]:
    data[column] = pd.to_datetime(data[column], format="%d-%m-%Y")

model, labels = load_model()
results = predict(data, model, labels)
results.to_csv("predictions.csv", index=False)
print(results[["Satellite_Date", "Prediction", "P_Flooded"]])
```

For your own CSV, use these exact headers. If you use ISO dates, change the format above to `%Y-%m-%d`. You can also set `INPUT_CSV` and `OUTPUT_CSV` in the script for files with ISO dates.

| Column | Value |
| --- | --- |
| `Sowing Date` | Date the crop was sown |
| `Satellite_Date` | Date of the radar observation |
| `IA_median` | Median incidence angle in degrees |
| `VV_median` | Median VV backscatter in dB |
| `VH_median` | Median VH backscatter in dB |
| `Ratio` | Numeric polarization ratio supplied with the observation |

The output keeps the original columns and adds `Prediction` and `P_Flooded`, the model's probability for the Flooded class rounded to four decimals. The script normalizes VV and VH within each input batch, so a row's prediction can change when you group it with different observations.

## Retrain locally

[moist_flooded.csv](moist_flooded.csv) contains 8,267 labeled observations. The target column, `dv_classification`, has 5,932 Moist and 2,335 Flooded rows.

1. Install the extra training packages with `python -m pip install imbalanced-learn optuna matplotlib seaborn`.
2. Replace the Kaggle paths in [sar_flood_classification_pipeline.py](sar_flood_classification_pipeline.py) with `DATASET_PATH = "moist_flooded.csv"` and `OUTPUT_DIR = "output"`.
3. Run `python -X utf8 sar_flood_classification_pipeline.py` from the repository root.

The pipeline builds 12 features, splits the data 80/20, applies SMOTE to the training set and runs 50 Optuna trials to optimize Flooded F1. It reports five-fold cross-validation scores and writes the model, label map, confusion matrix and suggested threshold to `output/`.

To use the retrained model, point `MODEL_PATH` and `LABEL_MAP_PATH` in the inference script to the new files. Inference uses the classifier's default decision rule and does not read `optimal_threshold.txt`. The training script uses the test split for early stopping and threshold selection, so evaluate on separate data before relying on the reported scores.

See the [methodology](SAR_Flood_Classification_Methodology.md) for details on radar measurements, feature engineering and model selection.
