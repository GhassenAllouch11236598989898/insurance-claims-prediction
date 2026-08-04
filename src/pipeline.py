import os
import sys
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, accuracy_score, f1_score, roc_auc_score

# Set UTF-8 encoding for standard output on Windows
if sys.stdout.encoding.lower() != 'utf-8':
    sys.stdout.reconfigure(encoding='utf-8')

# Ensure src is in import path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src import config
from src.data_preprocessing import load_raw_data, clean_data
from src.feature_engineering import engineer_features
from src.models import (
    oversample_with_ratio,
    get_candidate_models,
    evaluate_models,
    optimize_threshold
)

def run_pipeline():
    """
    Run end-to-end Machine Learning Pipeline for Insurance Claims Prediction.
    """
    print("=" * 60)
    print("[+] STARTING INSURANCE CLAIMS ML PIPELINE")
    print("=" * 60)

    # 1. Load Raw Data
    print("\n[1/6] Loading raw dataset from:", config.DATA_PATH)
    train_df, test_df = load_raw_data(config.DATA_PATH)
    print(f"   Train raw shape: {train_df.shape} | Test raw shape: {test_df.shape}")

    # 2. Preprocess & Clean Data
    print("\n[2/6] Cleaning data (imputation, IQR outlier treatment, discretization)...")
    train_clean, test_clean = clean_data(train_df, test_df)

    # 3. Feature Engineering
    print("\n[3/6] Engineering features (geographic clustering, encodings)...")
    train_feat, test_feat = engineer_features(train_clean, test_clean)

    # Ensure selected features are present
    avail_features = [f for f in config.SELECTED_FEATURES if f in train_feat.columns]
    print(f"   Selected features ({len(avail_features)}): {avail_features}")

    X = train_feat[avail_features].values
    y = train_feat["claim"].values
    X_test = test_feat[avail_features].values

    # 4. Train / Validation Split & Scaling
    print("\n[4/6] Splitting train/val (70/30 stratified) & standardizing...")
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=config.TEST_SIZE, random_state=config.RANDOM_STATE, stratify=y
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)
    X_test_scaled = scaler.transform(X_test)

    # Apply smart oversampling
    X_train_over, y_train_over = oversample_with_ratio(
        X_train_scaled, y_train, ratio=config.OVERSAMPLE_RATIO, random_state=config.RANDOM_STATE
    )
    print(f"   Train set balanced: Class 0 = {(y_train_over==0).sum()}, Class 1 = {(y_train_over==1).sum()}")

    # 5. Model Candidate Comparison
    print("\n[5/6] Training & comparing candidate models...")
    candidate_models = get_candidate_models(random_state=config.RANDOM_STATE)
    summary_df = evaluate_models(candidate_models, X_train_over, y_train_over, X_val_scaled, y_val)
    
    print("\n" + summary_df.to_string(index=False))

    # Best model selection
    best_model_name = summary_df.iloc[0]["Model"]
    print(f"\n[*] Best candidate model selected: {best_model_name}")

    best_model = candidate_models[best_model_name]
    best_thr, best_f1 = optimize_threshold(best_model, X_val_scaled, y_val)
    print(f"   Optimal decision threshold: {best_thr:.2f} (Val F1: {best_f1:.4f})")

    # 6. Production Model Training & Inference
    print("\n[6/6] Fitting final model on full dataset & generating predictions...")
    X_full_scaled = scaler.fit_transform(X)
    X_full_over, y_full_over = oversample_with_ratio(
        X_full_scaled, y, ratio=config.OVERSAMPLE_RATIO, random_state=config.RANDOM_STATE
    )

    best_model.fit(X_full_over, y_full_over)
    test_proba = best_model.predict_proba(X_test_scaled)[:, 1]
    test_preds = (test_proba >= best_thr).astype(int)

    # Save output predictions
    os.makedirs(config.OUTPUTS_DIR, exist_ok=True)
    out_df = test_clean.copy()
    out_df["claim_probability"] = test_proba
    out_df["claim_prediction"] = test_preds

    output_file = os.path.join(config.OUTPUTS_DIR, "predictions_insurance_claims.csv")
    out_df.to_csv(output_file, index=False)
    print(f"[+] Predictions successfully exported to: {output_file}")

    print("\n" + "=" * 60)
    print("[+] PIPELINE EXECUTION COMPLETED SUCCESSFULLY!")
    print("=" * 60)

    return summary_df, best_model_name, best_thr

if __name__ == "__main__":
    run_pipeline()
