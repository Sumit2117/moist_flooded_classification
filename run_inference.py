import os
import sys
import numpy as np
import pandas as pd
import joblib
import xgboost as xgb


INPUT_CSV = None

OUTPUT_CSV = None

SCRIPT_DIR     = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH     = os.path.join(SCRIPT_DIR, "xgb_moisture_model.json")
LABEL_MAP_PATH = os.path.join(SCRIPT_DIR, "label_encoder_map.pkl")


FEATURE_COLS = [
    "VV_median", "VH_median", "IA_median", "Ratio",
    "days_since_sowing", "vv_vh_diff",
    "vv_normalized", "vh_normalized",
    "ia_vv_interaction", "ia_vh_interaction",
    "crop_growth_stage", "ratio_sq",
]



def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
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
    ).fillna(0).astype(int)

    return df[FEATURE_COLS]




def load_model():
    if not os.path.exists(MODEL_PATH):
        print(f"\n[ERROR] Model file not found: {MODEL_PATH}")
        print("  → Make sure 'xgb_moisture_model.json' is in the same folder as this script.")
        sys.exit(1)

    if not os.path.exists(LABEL_MAP_PATH):
        print(f"\n[ERROR] Label map file not found: {LABEL_MAP_PATH}")
        print("  → Make sure 'label_encoder_map.pkl' is in the same folder as this script.")
        sys.exit(1)


    model = xgb.XGBClassifier()
    model.load_model(MODEL_PATH)

    label_map_data = joblib.load(LABEL_MAP_PATH)
    inv_label_map  = label_map_data["inv_label_map"]

    print(f"[OK] Model loaded from    : {MODEL_PATH}")
    print(f"[OK] Label map loaded from: {LABEL_MAP_PATH}")
    return model, inv_label_map




def predict(df_raw: pd.DataFrame, model, inv_label_map: dict) -> pd.DataFrame:
    """
    Run inference on raw input data.

    Required columns in df_raw:
        'Sowing Date', 'Satellite_Date',
        'IA_median', 'VV_median', 'VH_median', 'Ratio'
    """
    X          = engineer_features(df_raw)
    preds_int  = model.predict(X.values)
    preds_prob = model.predict_proba(X.values)[:, 1]
    preds_str  = [inv_label_map[v] for v in preds_int]

    result = df_raw.copy().reset_index(drop=True)
    result["Prediction"] = preds_str
    result["P_Flooded"]  = preds_prob.round(4)
    return result


if __name__ == "__main__":

    print("=" * 60)
    print("  SAR Flood Classification — Local Inference")
    print("=" * 60)

    # Load model
    model, inv_label_map = load_model()

    # Load input data
    if INPUT_CSV:
        if not os.path.exists(INPUT_CSV):
            print(f"\n[ERROR] Input CSV not found: {INPUT_CSV}")
            sys.exit(1)
        df_raw = pd.read_csv(INPUT_CSV)
        print(f"\n[OK] Input loaded from: {INPUT_CSV}  ({len(df_raw)} rows)")
    else:
        print("\n[INFO] No INPUT_CSV set — using built-in sample data (3 rows)")
        df_raw = pd.DataFrame({
            "Sowing Date"    : ["2022-05-15","2022-05-15"],
            "Satellite_Date" : ["2022-06-06","2022-09-12"],
            "IA_median"      : [35.5,31.09],
            "VV_median"      : [-10.38,-9.72],
            "VH_median"      : [-18.3,-14.35],
            "Ratio"          : [7.99,4.85],
        })

    results = predict(df_raw, model, inv_label_map)


    print("\n" + "=" * 60)
    print("  PREDICTIONS")
    print("=" * 60)
    display_cols = ["Sowing Date", "Satellite_Date", "VV_median",
                    "VH_median", "IA_median", "Ratio", "Prediction", "P_Flooded"]
    
    
    display_cols = [c for c in display_cols if c in results.columns]
    print(results[display_cols].to_string(index=True))
    print("=" * 60)
    print(f"\n  Total rows predicted : {len(results)}")
    print(f"  Flooded              : {(results['Prediction'] == 'Flooded').sum()}")
    print(f"  Moist                : {(results['Prediction'] == 'Moist').sum()}")


    if OUTPUT_CSV:
        results.to_csv(OUTPUT_CSV, index=False)
        print(f"\n[OK] Predictions saved to: {OUTPUT_CSV}")

    print("\nDone.")
