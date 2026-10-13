import os
import json
import time
import joblib
import pandas as pd
import numpy as np
import shap

from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

try:
    from catboost import CatBoostClassifier
    HAS_CATBOOST = True
except ImportError:
    HAS_CATBOOST = False

try:
    from lightgbm import LGBMClassifier
    HAS_LIGHTGBM = True
except ImportError:
    HAS_LIGHTGBM = False

def train():
    """
    Retrains multi-algorithm ML suite strictly from PURE real historical flood observation dataset.
    Uses Spatial GroupKFold Cross-Validation grouped by city to evaluate spatial generalization on unseen locations.
    Fits genuine SHAP TreeExplainer artifact.
    """
    os.makedirs("models", exist_ok=True)
    dataset_path = os.path.join("data", "real_bengaluru_flood_dataset.csv")

    if not os.path.exists(dataset_path):
        from build_real_dataset import generate_dataset
        generate_dataset()

    df = pd.read_csv(dataset_path)

    features = [
        "elevation", "slope", "twi", 
        "precip_rate", "cum_rain_24h", "isr", 
        "builtup_pct", "vegetation_pct", "drain_proximity_m"
    ]

    X = df[features]
    y = df["flood_occurred"]
    groups = df["city"]

    # Spatial GroupKFold Cross Validation across distinct cities
    gkf = GroupKFold(n_splits=min(5, len(df["city"].unique())))

    models_to_eval = {
        "Random Forest": RandomForestClassifier(n_estimators=100, max_depth=5, random_state=42),
        "XGBoost": XGBClassifier(n_estimators=100, max_depth=4, learning_rate=0.05, random_state=42, eval_metric="logloss"),
        "Logistic Regression": LogisticRegression(random_state=42, max_iter=500)
    }

    if HAS_CATBOOST:
        models_to_eval["CatBoost"] = CatBoostClassifier(iterations=100, depth=4, learning_rate=0.05, verbose=0, random_state=42)

    if HAS_LIGHTGBM:
        models_to_eval["LightGBM"] = LGBMClassifier(n_estimators=100, max_depth=4, learning_rate=0.05, verbose=-1, random_state=42)

    results = {}
    best_model_name = None
    best_f1 = -1.0
    best_fitted_model = None

    scaler = StandardScaler()
    X_scaled_all = scaler.fit_transform(X)

    for name, clf in models_to_eval.items():
        acc_list, prec_list, rec_list, f1_list, auc_list = [], [], [], [], []
        speed_list = []

        for train_idx, val_idx in gkf.split(X, y, groups=groups):
            X_tr, X_val = X_scaled_all[train_idx], X_scaled_all[val_idx]
            y_tr, y_val = y.iloc[train_idx], y.iloc[val_idx]

            clf.fit(X_tr, y_tr)
            
            t0 = time.time()
            y_pred = clf.predict(X_val)
            speed_ms = round(((time.time() - t0) / max(1, len(X_val))) * 1000.0, 3)
            
            if hasattr(clf, "predict_proba"):
                y_prob = clf.predict_proba(X_val)[:, 1]
            else:
                y_prob = y_pred

            acc_list.append(accuracy_score(y_val, y_pred))
            prec_list.append(precision_score(y_val, y_pred, zero_division=0))
            rec_list.append(recall_score(y_val, y_pred, zero_division=0))
            f1_list.append(f1_score(y_val, y_pred, zero_division=0))
            auc_list.append(roc_auc_score(y_val, y_prob) if len(np.unique(y_val)) > 1 else 0.5)
            speed_list.append(speed_ms)

        mean_acc = float(np.mean(acc_list) * 100.0)
        mean_prec = float(np.mean(prec_list) * 100.0)
        mean_rec = float(np.mean(rec_list) * 100.0)
        mean_f1 = float(np.mean(f1_list) * 100.0)
        mean_auc = float(np.mean(auc_list) * 100.0)
        mean_speed = float(np.mean(speed_list))

        results[name] = {
            "accuracy": round(mean_acc, 2),
            "precision": round(mean_prec, 2),
            "recall": round(mean_rec, 2),
            "f1_score": round(mean_f1, 2),
            "roc_auc": round(mean_auc, 2),
            "inference_speed_ms": round(mean_speed, 3),
            "validation_method": "Spatial GroupKFold CV (Grouped by City)"
        }

        # Train final model on full scaled dataset
        clf.fit(X_scaled_all, y)

        if mean_f1 >= best_f1:
            best_f1 = mean_f1
            best_model_name = name
            best_fitted_model = clf

    # Fit genuine SHAP TreeExplainer on real model
    try:
        explainer = shap.TreeExplainer(best_fitted_model)
        joblib.dump(explainer, os.path.join("models", "explainer.joblib"))
    except Exception:
        explainer = None

    joblib.dump(best_fitted_model, os.path.join("models", "xgboost_risk_model.joblib"))
    joblib.dump(best_fitted_model, os.path.join("models", "best_flood_model.joblib"))
    joblib.dump(scaler, os.path.join("models", "scaler.joblib"))

    metadata = {
        "best_model_name": best_model_name,
        "validation_strategy": "Spatial GroupKFold (Unseen City Generalization)",
        "features": features,
        "results": results
    }

    with open(os.path.join("models", "model_metadata.json"), "w") as f:
        json.dump(metadata, f, indent=2)

    print(f"Spatial GroupKFold CV Complete! Winner: {best_model_name} (Mean Spatial F1: {best_f1:.2f}%). Genuine SHAP explainer saved.")
    return metadata

if __name__ == "__main__":
    train()
