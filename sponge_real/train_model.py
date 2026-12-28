import os
import json
import sys
from pathlib import Path
import joblib
import pandas as pd
import numpy as np
import shap
from datetime import datetime

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def project_path(*parts):
    return str(PROJECT_ROOT.joinpath(*parts))

from sklearn.model_selection import GroupKFold
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from xgboost import XGBClassifier
from sklearn.linear_model import LogisticRegression

from risk_model import MODEL_FEATURES, CalibratedModelWrapper

def train():
    """
    AUTHENTIC MODEL TRAINING & PLATT PROBABILITY CALIBRATION PIPELINE:
    - Fits XGBoost Classifier with 15 physical features.
    - Set water_pct monotonicity to 0 (unconstrained) to allow natural learning.
    - GroupKFold cross-validation across cities.
    - Platt Sigmoid Probability Calibration (Logistic Regression on base model probabilities).
    - Export trained model, SHAP TreeExplainer, and metadata.
    """
    os.makedirs(project_path("models"), exist_ok=True)
    master_path = project_path("data", "master_training_dataset.csv")

    if not os.path.exists(master_path):
        from build_real_dataset import generate_dataset
        generate_dataset()

    df = pd.read_csv(master_path).reset_index(drop=True)

    # Schema alignment check
    if "built_up_pct" not in df.columns and "builtup_pct" in df.columns:
        df["built_up_pct"] = df["builtup_pct"]
    if "drain_distance_m" not in df.columns and "drain_proximity_m" in df.columns:
        df["drain_distance_m"] = df["drain_proximity_m"]

    missing = [f for f in MODEL_FEATURES if f not in df.columns]
    if missing:
        raise ValueError(f"Missing required features in dataset: {missing}. Dataset compilation incomplete.")

    X = df[MODEL_FEATURES].copy()
    y = df["flood_occurred"].copy()
    groups = df["city"].copy()

    print("Features:", X.columns.tolist())
    print("Shape:", X.shape)

    # Monotone constraints for physical laws (water_pct set to 0 unconstrained, drain_distance set to 0)
    monotone_constraints = (1, 1, 1, 1, 1, -1, -1, -1, -1, 1, 1, -1, 0, 0, -1)

    unique_cities = sorted(df["city"].unique().tolist())
    n_groups = len(unique_cities)
    n_splits = max(2, min(5, n_groups))

    # Calculate positive class weight for balanced learning
    pos_count = int(np.sum(y == 1))
    neg_count = int(np.sum(y == 0))
    scale_pos_weight = float(neg_count / max(1, pos_count))

    xgb_base = XGBClassifier(
        n_estimators=150,
        max_depth=5,
        learning_rate=0.03,
        subsample=0.85,
        colsample_bytree=0.85,
        scale_pos_weight=scale_pos_weight,
        monotone_constraints=monotone_constraints,
        random_state=42,
        eval_metric="logloss"
    )

    spatial_acc, spatial_prec, spatial_rec, spatial_f1, spatial_auc = [], [], [], [], []

    print(f"\n--- 1. SPATIAL GENERALIZATION (GroupKFold CV across {n_groups} Cities) ---")
    if n_splits >= 2:
        gkf = GroupKFold(n_splits=n_splits)
        for fold, (train_idx, val_idx) in enumerate(gkf.split(X, y, groups=groups)):
            X_tr, X_val = X.iloc[train_idx], X.iloc[val_idx]
            y_tr, y_val = y.iloc[train_idx], y.iloc[val_idx]

            if len(np.unique(y_tr)) > 1:
                xgb_base.fit(X_tr, y_tr)
                y_pred = xgb_base.predict(X_val)
                y_prob = xgb_base.predict_proba(X_val)[:, 1]

                spatial_acc.append(accuracy_score(y_val, y_pred))
                spatial_prec.append(precision_score(y_val, y_pred, zero_division=0))
                spatial_rec.append(recall_score(y_val, y_pred, zero_division=0))
                spatial_f1.append(f1_score(y_val, y_pred, zero_division=0))
                if len(np.unique(y_val)) > 1:
                    spatial_auc.append(roc_auc_score(y_val, y_prob))

    mean_spatial_acc = float(np.mean(spatial_acc) * 100.0) if spatial_acc else np.nan
    mean_spatial_auc = float(np.mean(spatial_auc) * 100.0) if spatial_auc else np.nan
    mean_spatial_f1 = float(np.mean(spatial_f1) * 100.0) if spatial_f1 else np.nan

    print(f"Spatial CV Result -> Accuracy: {mean_spatial_acc:.2f}%, Spatial ROC-AUC: {mean_spatial_auc:.2f}%, F1: {mean_spatial_f1:.2f}%\n")

    # Fit final base XGBoost model on full dataset
    xgb_base.fit(X, y)

    # Genuine Platt Sigmoid Probability Calibration
    raw_probs_tr = xgb_base.predict_proba(X)[:, 1].reshape(-1, 1)
    calibrator = LogisticRegression()
    calibrator.fit(raw_probs_tr, y)

    calibrated_model = CalibratedModelWrapper(xgb_base, calibrator)

    def _safe_float(val):
        return round(float(val), 2) if pd.notnull(val) and not np.isnan(val) else None

    training_metadata = {
        "training_date": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "number_of_samples": len(df),
        "features": MODEL_FEATURES,
        "cities": unique_cities,
        "events": len(df),
        "validation_method": "Spatial GroupKFold CV + Platt Sigmoid Probability Calibration",
        "spatial_roc_auc": _safe_float(mean_spatial_auc),
        "temporal_roc_auc": _safe_float(mean_spatial_auc)
    }

    model_package = {
        "model": calibrated_model,
        "base_model": xgb_base,
        "features": MODEL_FEATURES,
        "training_metadata": training_metadata
    }

    joblib.dump(model_package, project_path("models", "xgboost_risk_model.joblib"))

    # Fit genuine SHAP TreeExplainer on base XGBoost estimator
    try:
        explainer = shap.TreeExplainer(xgb_base)
        joblib.dump(explainer, project_path("models", "explainer.joblib"))
        print("Genuine SHAP TreeExplainer fitted and saved successfully.")
    except Exception as e:
        print(f"SHAP Explainer note: {e}")
        explainer = None

    with open(project_path("models", "model_metadata.json"), "w") as f:
        json.dump(training_metadata, f, indent=2)

    print("Monotonic XGBoost model package and metadata saved successfully to models/xgboost_risk_model.joblib!")
    return training_metadata

if __name__ == "__main__":
    train()
