import os
import json
import joblib
import pandas as pd
import numpy as np
import shap
from datetime import datetime

from sklearn.model_selection import GroupKFold, StratifiedKFold
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score, brier_score_loss
)
from sklearn.calibration import calibration_curve
from xgboost import XGBClassifier
from sklearn.linear_model import LogisticRegression

from risk_model import MODEL_FEATURES, CalibratedModelWrapper

def compute_ece(y_true, y_prob, n_bins=10):
    """
    Computes Expected Calibration Error (ECE) across probability bins.
    ECE = sum_{b=1}^B (N_b / N) * |acc(b) - conf(b)|
    """
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    binids = np.digitize(y_prob, bins) - 1
    ece = 0.0
    n_total = len(y_true)
    for i in range(n_bins):
        mask = binids == i
        n_bin = int(np.sum(mask))
        if n_bin > 0:
            bin_acc = float(np.mean(y_true[mask]))
            bin_conf = float(np.mean(y_prob[mask]))
            ece += (n_bin / n_total) * abs(bin_acc - bin_conf)
    return float(ece)

def train():
    """
    AUTHENTIC MODEL TRAINING & DUAL VALIDATION PIPELINE:
    1. Pre-training Dataset Sanity & Spatio-Temporal Audit:
       - Reports unique cities, class distribution, and city-by-label crosstab.
    2. Spatial Generalization via GroupKFold:
       - Evaluates out-of-city generalization across geographic groups.
       - Validates class counts per fold: records explicit reasons when a fold lacks both classes.
       - Reports NaN for ROC-AUC on single-class validation folds (zero arbitrary 0.5 placeholders).
    3. Genuine Temporal Holdout Validation:
       - Evaluates forward-in-time forecasting (trains on historical dates < cutoff, tests on later dates >= cutoff).
       - Checks for adequate class representation across the split.
       - Strictly reports 'temporal validation unavailable' if genuine temporal criteria fail (no random row split fallback).
    4. Platt Sigmoid Probability Calibration on full dataset.
    5. Exports model package, metadata, and SHAP TreeExplainer.
    """
    os.makedirs("models", exist_ok=True)
    master_path = os.path.join("data", "master_training_dataset.csv")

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

    # --------------------------------------------------------------------------
    # STEP 1: PRE-TRAINING DATASET SANITY & SPATIO-TEMPORAL AUDIT
    # --------------------------------------------------------------------------
    print("\n=======================================================")
    print("      DATASET SANITY & SPATIO-TEMPORAL AUDIT")
    print("=======================================================")
    n_cities = df["city"].nunique()
    print(f"Total Observations: {len(df)}")
    print(f"Unique Cities ({n_cities}):", sorted(df["city"].unique().tolist()))
    print("\nOverall Label Distribution (flood_occurred):")
    print(df["flood_occurred"].value_counts().to_string())
    print("  flood_occurred == 1: Confirmed ground-truth observed flood/inundation event.")
    print("  flood_occurred == 0: Baseline dry/unflooded control record.")
    print("\nCity vs Flood Label Crosstab:")
    crosstab_df = pd.crosstab(df["city"], df["flood_occurred"])
    print(crosstab_df.to_string())
    print("\nMODEL_FEATURES Verification:")
    print(f"  Total features ({len(MODEL_FEATURES)}): {MODEL_FEATURES}")
    print("=======================================================\n")

    X = df[MODEL_FEATURES].copy()
    y = df["flood_occurred"].copy()
    groups = df["city"].copy()

    # --------------------------------------------------------------------------
    # FEATURE CONSTRAINTS SPECIFICATION & PHYSICAL DEFICIENCY AUDIT
    # --------------------------------------------------------------------------
    # Monotonic constraints impose directional regularisation during XGBoost tree splitting.
    # CRITICAL SCIENTIFIC NOTE:
    # Monotonic constraints do NOT guarantee or prove that the model obeys all
    # civil-engineering, hydraulic, or hydrodynamic laws. They are regularisation priors
    # that prevent unphysical inversions (e.g. more rain predicting less flood risk),
    # but must only be applied where physical relationships are unambiguously uniform.
    # Features with non-monotonic or regionally variable mechanisms (such as absolute
    # elevation across coastal vs plateau cities, slope in channelized valleys, and
    # drainage density subject to municipal placement bias) MUST remain unconstrained (0).
    FEATURE_CONSTRAINTS = {
        "rainfall_1h": (1, "Short-term cloudburst intensity drives infiltration excess (Hortonian overland flow)."),
        "rainfall_6h": (1, "Medium-term storm accumulation saturates urban micro-catchments and culverts."),
        "rainfall_24h": (1, "Daily storm volume exceeds primary stormwater drainage conveyance capacity."),
        "rainfall_48h": (1, "Multi-day accumulation raises antecedent soil moisture and regional groundwater levels."),
        "rainfall_72h": (1, "Prolonged rainfall drives sustained riverine and backwater inundation."),
        "elevation": (0, "UNCONSTRAINED: Absolute elevation AMSL varies across regions (Bengaluru plateau ~920m vs Chennai coastal ~10m). A universal negative constraint would falsely treat all upland cities as immune."),
        "relative_elevation": (-1, "Local topographic depression: low points relative to the surrounding city collect surface runoff."),
        "elevation_percentile": (-1, "Normalized intra-city topographic rank: bottom percentiles represent low-lying retention basins."),
        "slope": (0, "UNCONSTRAINED: Flat ground causes ponding, but steep valleys channel flash runoff and deposit run-on at slope bases."),
        "twi": (1, "Topographic Wetness Index ln(a/tan beta): higher specific catchment and flatter slope dictate higher runoff accumulation tendency."),
        "built_up_pct": (1, "Urban impervious surfaces (asphalt/concrete) impede infiltration and increase runoff coefficient."),
        "vegetation_pct": (-1, "Vegetated cover provides canopy interception, root percolation, and soil absorption, attenuating surface runoff."),
        "water_pct": (0, "UNCONSTRAINED: Permanent water bodies and wetlands exhibit non-monotonic boundary and storage dynamics."),
        "drain_distance_m": (0, "UNCONSTRAINED: Overloaded storm drains overflow during peak events, causing severe flooding in immediate proximity, creating a non-monotonic relationship."),
        "drain_density": (0, "UNCONSTRAINED: Drains are preferentially built in flood-prone areas (endogeneity bias); drain presence does not guarantee conveyance capacity.")
    }

    # Step 1 & 2: Verify that constraint tuple has exactly 15 entries matching MODEL_FEATURES in exact order
    assert len(FEATURE_CONSTRAINTS) == len(MODEL_FEATURES), f"Constraint count ({len(FEATURE_CONSTRAINTS)}) must match MODEL_FEATURES ({len(MODEL_FEATURES)})"
    for feat in MODEL_FEATURES:
        assert feat in FEATURE_CONSTRAINTS, f"Feature {feat} missing from FEATURE_CONSTRAINTS"

    monotone_constraints = tuple(FEATURE_CONSTRAINTS[feat][0] for feat in MODEL_FEATURES)
    assert len(monotone_constraints) == 15, f"Constraint tuple must have exactly 15 entries, found {len(monotone_constraints)}"

    print("Monotonic Feature Constraints Configuration:")
    for feat, (direction, reason) in FEATURE_CONSTRAINTS.items():
        symbol = "+1 (Increasing Risk)" if direction == 1 else ("-1 (Decreasing Risk)" if direction == -1 else " 0 (Unconstrained)")
        print(f"  {feat:<22}: {symbol:<22} | {reason}")
    print()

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

    # --------------------------------------------------------------------------
    # STEP 2, 3, 4: SPATIAL GENERALIZATION (GroupKFold with explicit diagnostics)
    # --------------------------------------------------------------------------
    print(f"--- 1. SPATIAL VALIDATION: GroupKFold CV ({n_splits} Folds across {n_groups} Cities) ---")
    gkf = GroupKFold(n_splits=n_splits)

    spatial_acc = []
    spatial_prec = []
    spatial_rec = []
    spatial_f1 = []
    spatial_auc = []  # Contains float or np.nan
    spatial_pr_auc = []
    spatial_brier = []
    fold_diagnostics = []

    for fold, (train_idx, val_idx) in enumerate(gkf.split(X, y, groups=groups)):
        X_tr, X_val = X.iloc[train_idx], X.iloc[val_idx]
        y_tr, y_val = y.iloc[train_idx], y.iloc[val_idx]
        val_cities = df.iloc[val_idx]["city"].unique().tolist()

        n_val_total = len(y_val)
        val_classes = np.unique(y_val)
        val_counts = y_val.value_counts().to_dict()

        # Step 2 & 3: Check whether fold has enough observations and both classes
        if len(np.unique(y_tr)) < 2:
            reason = f"Training set lacks both classes (only class {y_tr.iloc[0]} present). Fold skipped."
            print(f"Fold {fold + 1} [SKIPPED]: {reason}")
            fold_diagnostics.append({
                "fold": fold + 1,
                "held_out_cities": val_cities,
                "status": "SKIPPED_TRAINING_SINGLE_CLASS",
                "reason": reason,
                "roc_auc": np.nan
            })
            continue

        # Fit fold model
        xgb_base.fit(X_tr, y_tr)
        y_pred = xgb_base.predict(X_val)
        y_prob = xgb_base.predict_proba(X_val)[:, 1]

        acc = float(accuracy_score(y_val, y_pred))
        prec = float(precision_score(y_val, y_pred, zero_division=0))
        rec = float(recall_score(y_val, y_pred, zero_division=0))
        f1 = float(f1_score(y_val, y_pred, zero_division=0))

        # Step 4 & 5: ROC-AUC, PR-AUC, and Brier Score evaluation
        brier = float(brier_score_loss(y_val, y_prob))
        if len(val_classes) > 1:
            auc = float(roc_auc_score(y_val, y_prob))
            pr_auc = float(average_precision_score(y_val, y_prob))
            status = "VALID_BOTH_CLASSES"
            reason = "Both classes present in validation fold."
        else:
            auc = np.nan  # Explicitly NaN, zero placeholder 0.5 substitution
            pr_auc = np.nan
            status = f"SINGLE_CLASS_VALIDATION (class {val_classes[0]} only)"
            reason = f"Validation fold contains only class {val_classes[0]}; ROC-AUC and PR-AUC are undefined."

        spatial_acc.append(acc)
        spatial_prec.append(prec)
        spatial_rec.append(rec)
        spatial_f1.append(f1)
        spatial_auc.append(auc)
        spatial_pr_auc.append(pr_auc)
        spatial_brier.append(brier)

        fold_record = {
            "fold": fold + 1,
            "held_out_cities": val_cities,
            "validation_samples": n_val_total,
            "validation_counts": val_counts,
            "accuracy": round(acc * 100.0, 2),
            "precision": round(prec * 100.0, 2),
            "recall": round(rec * 100.0, 2),
            "f1": round(f1 * 100.0, 2),
            "roc_auc": round(auc * 100.0, 2) if not np.isnan(auc) else None,
            "pr_auc": round(pr_auc * 100.0, 2) if not np.isnan(pr_auc) else None,
            "brier_score": round(brier, 4),
            "status": status,
            "note": reason
        }
        fold_diagnostics.append(fold_record)

        auc_str = f"{auc * 100.0:.2f}%" if not np.isnan(auc) else "NaN (single-class)"
        pr_str = f"{pr_auc * 100.0:.2f}%" if not np.isnan(pr_auc) else "NaN"
        print(f"  Fold {fold + 1} (Held-out: {val_cities}): N={n_val_total}, Acc={acc*100.0:.2f}%, F1={f1*100.0:.2f}%, ROC-AUC={auc_str}, PR-AUC={pr_str}, Brier={brier:.4f} [{status}]")

    # Aggregate spatial metrics
    valid_auc_folds = [a for a in spatial_auc if not np.isnan(a)]
    valid_pr_folds = [p for p in spatial_pr_auc if not np.isnan(p)]
    mean_spatial_acc = float(np.mean(spatial_acc) * 100.0) if spatial_acc else None
    mean_spatial_f1 = float(np.mean(spatial_f1) * 100.0) if spatial_f1 else None
    mean_spatial_auc = float(np.mean(valid_auc_folds) * 100.0) if valid_auc_folds else None
    mean_spatial_pr_auc = float(np.mean(valid_pr_folds) * 100.0) if valid_pr_folds else None
    mean_spatial_brier = float(np.mean(spatial_brier)) if spatial_brier else None

    print(f"\nSpatial Validation Summary:")
    print(f"  Total Folds Evaluated : {len(spatial_acc)} of {n_splits}")
    print(f"  Folds with Valid AUC  : {len(valid_auc_folds)} of {len(spatial_acc)} ({len(spatial_acc) - len(valid_auc_folds)} folds had NaN due to single-class validation)")
    print(f"  Mean Spatial Accuracy : {mean_spatial_acc:.2f}%" if mean_spatial_acc is not None else "  Mean Spatial Accuracy : N/A")
    print(f"  Mean Spatial F1 Score : {mean_spatial_f1:.2f}%" if mean_spatial_f1 is not None else "  Mean Spatial F1 Score : N/A")
    print(f"  Mean Spatial ROC-AUC  : {mean_spatial_auc:.2f}% (averaged across {len(valid_auc_folds)} valid folds, non-substituting)" if mean_spatial_auc is not None else "  Mean Spatial ROC-AUC  : Undefined (no fold with both classes)")
    print(f"  Mean Spatial PR-AUC   : {mean_spatial_pr_auc:.2f}% (averaged across {len(valid_pr_folds)} valid folds)" if mean_spatial_pr_auc is not None else "  Mean Spatial PR-AUC   : Undefined")
    print(f"  Mean Spatial Brier    : {mean_spatial_brier:.4f}" if mean_spatial_brier is not None else "  Mean Spatial Brier    : N/A")
    print()

    # --------------------------------------------------------------------------
    # STEP 5, 6, 7: STRICT TEMPORAL HOLDOUT VALIDATION (NO RANDOM FALLBACK)
    # --------------------------------------------------------------------------
    print("--- 2. TEMPORAL HOLDOUT VALIDATION ---")
    temporal_metrics = None

    if "event_date" not in df.columns:
        raise ValueError("A valid temporal holdout cannot be created: 'event_date' column is missing from dataset.")

    df_temp = df.copy()
    df_temp["event_date_dt"] = df_temp["event_date"].astype(str)

    if (df_temp["event_date_dt"].str.strip() == "").all():
        raise ValueError("A valid temporal holdout cannot be created: all 'event_date' entries are empty or invalid.")

    # Check for duplicate observations of the same event
    if "location_id" in df_temp.columns:
        n_dups = int(df_temp.duplicated(subset=["city", "location_id", "event_date"]).sum())
        if n_dups > 0:
            print(f"[DATA INTEGRITY ALERT] Found {n_dups} duplicate records for same (city, location_id, event_date). De-duplicating for temporal evaluation...", flush=True)
            df_temp = df_temp.drop_duplicates(subset=["city", "location_id", "event_date"]).reset_index(drop=True)
        else:
            print("  Event Uniqueness Audit: 0 duplicate observations detected across (city, location_id, event_date).")

    # Fixed chronological cutoff date (2022-01-01) separating multi-year storm regimes
    cutoff_date = "2022-01-01"
    train_mask = df_temp["event_date_dt"] < cutoff_date
    test_mask = df_temp["event_date_dt"] >= cutoff_date

    # Strict Validation: do not fall back to 75/25 row split
    if not train_mask.any() or not test_mask.any():
        raise ValueError(
            "A valid temporal holdout cannot be created with the available event dates: "
            f"train_mask has {train_mask.sum()} samples, test_mask has {test_mask.sum()} samples."
        )

    train_temporal = df_temp[train_mask]
    test_temporal = df_temp[test_mask]

    n_tr_temp, n_te_temp = len(train_temporal), len(test_temporal)
    tr_counts = train_temporal["flood_occurred"].value_counts().to_dict()
    te_counts = test_temporal["flood_occurred"].value_counts().to_dict()

    print(f"Chronological Cutoff Date: {cutoff_date}")
    print(f"  Historical Training Period (< {cutoff_date}) : {n_tr_temp} records | Class distribution: {tr_counts}")
    print(f"  Forward Test Period        (>= {cutoff_date}): {n_te_temp} records | Class distribution: {te_counts}")

    # Verify: Training subset must contain both classes
    if len(tr_counts) < 2 or min(tr_counts.values()) < 1:
        raise ValueError(
            f"Temporal training subset is unsuitable: only contains class {list(tr_counts.keys())[0]}. "
            "Both positive and negative classes are required."
        )

    # Verify: Test subset is non-empty
    if n_te_temp == 0:
        raise ValueError("Temporal test subset is empty. A valid temporal holdout cannot be created.")

    X_temp_tr = train_temporal[MODEL_FEATURES]
    y_temp_tr = train_temporal["flood_occurred"]
    X_temp_te = test_temporal[MODEL_FEATURES]
    y_temp_te = test_temporal["flood_occurred"]

    scale_pos_temp = float(np.sum(y_temp_tr == 0) / max(1, np.sum(y_temp_tr == 1)))
    xgb_temp = XGBClassifier(
        n_estimators=150,
        max_depth=5,
        learning_rate=0.03,
        scale_pos_weight=scale_pos_temp,
        monotone_constraints=monotone_constraints,
        random_state=42,
        eval_metric="logloss"
    )
    xgb_temp.fit(X_temp_tr, y_temp_tr)

    # --------------------------------------------------------------------------
    # STEP 6, 7 & 8: CALIBRATION AUDIT & INDEPENDENT VALIDATION FITTING
    # --------------------------------------------------------------------------
    # Predict_proba is NOT proof of calibrated real-world probability.
    # To calibrate properly without in-sample leakage:
    # 1. Generate out-of-fold predictions on historical training partition (< 2022-01-01)
    # 2. Fit Platt calibrator (LogisticRegression) on out-of-fold training predictions only
    # 3. Evaluate both raw and calibrated probabilities on the separate prospective test set (>= 2022-01-01)
    skf_temp = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    oof_temp_probs = np.zeros(len(X_temp_tr))
    for tr_k, val_k in skf_temp.split(X_temp_tr, y_temp_tr):
        xgb_fold_temp = XGBClassifier(
            n_estimators=150, max_depth=5, learning_rate=0.03,
            scale_pos_weight=scale_pos_temp,
            monotone_constraints=monotone_constraints,
            random_state=42, eval_metric="logloss"
        )
        xgb_fold_temp.fit(X_temp_tr.iloc[tr_k], y_temp_tr.iloc[tr_k])
        oof_temp_probs[val_k] = xgb_fold_temp.predict_proba(X_temp_tr.iloc[val_k])[:, 1]

    temp_calibrator = LogisticRegression()
    temp_calibrator.fit(oof_temp_probs.reshape(-1, 1), y_temp_tr)

    # Evaluate on held-out test set
    y_temp_prob_raw = xgb_temp.predict_proba(X_temp_te)[:, 1]
    y_temp_prob_cal = temp_calibrator.predict_proba(y_temp_prob_raw.reshape(-1, 1))[:, 1]
    y_temp_pred_cal = (y_temp_prob_cal >= 0.5).astype(int)

    temp_acc = float(accuracy_score(y_temp_te, y_temp_pred_cal) * 100.0)
    temp_prec = float(precision_score(y_temp_te, y_temp_pred_cal, zero_division=0) * 100.0)
    temp_rec = float(recall_score(y_temp_te, y_temp_pred_cal, zero_division=0) * 100.0)
    temp_f1 = float(f1_score(y_temp_te, y_temp_pred_cal, zero_division=0) * 100.0)

    # Metrics on test set: raw vs calibrated
    if len(np.unique(y_temp_te)) > 1:
        temp_auc_raw = float(roc_auc_score(y_temp_te, y_temp_prob_raw) * 100.0)
        temp_pr_auc_raw = float(average_precision_score(y_temp_te, y_temp_prob_raw) * 100.0)
        temp_auc_cal = float(roc_auc_score(y_temp_te, y_temp_prob_cal) * 100.0)
        temp_pr_auc_cal = float(average_precision_score(y_temp_te, y_temp_prob_cal) * 100.0)
    else:
        temp_auc_raw = temp_pr_auc_raw = temp_auc_cal = temp_pr_auc_cal = np.nan

    temp_brier_raw = float(brier_score_loss(y_temp_te, y_temp_prob_raw))
    temp_ece_raw = float(compute_ece(y_temp_te.values, y_temp_prob_raw))

    temp_brier_cal = float(brier_score_loss(y_temp_te, y_temp_prob_cal))
    temp_ece_cal = float(compute_ece(y_temp_te.values, y_temp_prob_cal))

    # Reliability diagram table (Quantile Bins)
    prob_true_cal, prob_pred_cal = calibration_curve(y_temp_te, y_temp_prob_cal, n_bins=5, strategy='quantile')
    reliability_diagram = [
        {"bin": int(i + 1), "predicted_mean": round(float(pp), 4), "observed_rate": round(float(pt), 4)}
        for i, (pt, pp) in enumerate(zip(prob_true_cal, prob_pred_cal))
    ]

    print(f"\nTemporal Validation Results (Prospective Test Period >= {cutoff_date}):")
    print(f"  Accuracy                  : {temp_acc:.2f}%")
    print(f"  Precision                 : {temp_prec:.2f}%")
    print(f"  Recall                    : {temp_rec:.2f}%")
    print(f"  F1 Score                  : {temp_f1:.2f}%")
    print(f"  ROC-AUC (Calibrated)      : {temp_auc_cal:.2f}%" if not np.isnan(temp_auc_cal) else "  ROC-AUC                   : NaN")
    print(f"  PR-AUC  (Calibrated)      : {temp_pr_auc_cal:.2f}%" if not np.isnan(temp_pr_auc_cal) else "  PR-AUC                    : NaN")
    print(f"  Brier Score (Raw -> Cal)  : {temp_brier_raw:.4f} -> {temp_brier_cal:.4f}")
    print(f"  ECE         (Raw -> Cal)  : {temp_ece_raw:.4f} -> {temp_ece_cal:.4f}")
    print("\nReliability Diagram (Quantile Bins on Separate Test Set):")
    for row in reliability_diagram:
        print(f"  Bin {row['bin']}: Predicted Mean = {row['predicted_mean']:.3f} | Observed Flood Rate = {row['observed_rate']:.3f}")

    temporal_metrics = {
        "is_available": True,
        "cutoff_date": cutoff_date,
        "train_samples": n_tr_temp,
        "test_samples": n_te_temp,
        "train_class_counts": tr_counts,
        "test_class_counts": te_counts,
        "temporal_accuracy": round(temp_acc, 2),
        "temporal_precision": round(temp_prec, 2),
        "temporal_recall": round(temp_rec, 2),
        "temporal_f1": round(temp_f1, 2),
        "temporal_roc_auc": round(temp_auc_cal, 2) if not np.isnan(temp_auc_cal) else None,
        "temporal_pr_auc": round(temp_pr_auc_cal, 2) if not np.isnan(temp_pr_auc_cal) else None,
        "brier_score_raw": round(temp_brier_raw, 4),
        "brier_score_calibrated": round(temp_brier_cal, 4),
        "ece_raw": round(temp_ece_raw, 4),
        "ece_calibrated": round(temp_ece_cal, 4),
        "reliability_diagram": reliability_diagram
    }

    print("\n=======================================================\n")

    # --------------------------------------------------------------------------
    # FIT FINAL MODEL WITH OUT-OF-FOLD CALIBRATION ON FULL DATASET
    # --------------------------------------------------------------------------
    print("Fitting final production model with Cross-Validated Platt Probability Calibration on full dataset...")
    skf_full = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    oof_full_probs = np.zeros(len(X))
    for tr_f, val_f in skf_full.split(X, y):
        xgb_fold_f = XGBClassifier(
            n_estimators=150, max_depth=5, learning_rate=0.03,
            scale_pos_weight=scale_pos_weight,
            monotone_constraints=monotone_constraints,
            random_state=42, eval_metric="logloss"
        )
        xgb_fold_f.fit(X.iloc[tr_f], y.iloc[tr_f])
        oof_full_probs[val_f] = xgb_fold_f.predict_proba(X.iloc[val_f])[:, 1]

    calibrator = LogisticRegression()
    calibrator.fit(oof_full_probs.reshape(-1, 1), y)

    xgb_base.fit(X, y)
    calibrated_model = CalibratedModelWrapper(xgb_base, calibrator)

    training_metadata = {
        "training_date": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "number_of_samples": len(df),
        "features": MODEL_FEATURES,
        "feature_constraints": {
            feat: {
                "direction": direction,
                "scientific_justification": reason
            }
            for feat, (direction, reason) in FEATURE_CONSTRAINTS.items()
        },
        "scientific_caveat": (
            "Monotonic constraints enforce directional consistency for specific physical drivers "
            "(e.g. cumulative rainfall, urban imperviousness), but do not constitute proof of hydraulic "
            "or hydrodynamic equilibrium or strict compliance with civil-engineering hydrodynamic laws."
        ),
        "operational_status": "RESEARCH_AND_DECISION_SUPPORT_ONLY",
        "operational_disclaimer": (
            "Model outputs are estimated flood risk probabilities based on historical meteorology and terrain data. "
            "The model has NOT been certified for operational flood forecasting or life-safety warning."
        ),
        "calibration": {
            "method": "Out-of-Fold Platt Scaling (StratifiedKFold Logistic Regression)",
            "holdout_test_evaluation": {
                "brier_score_raw": temporal_metrics["brier_score_raw"],
                "brier_score_calibrated": temporal_metrics["brier_score_calibrated"],
                "ece_raw": temporal_metrics["ece_raw"],
                "ece_calibrated": temporal_metrics["ece_calibrated"],
                "pr_auc": temporal_metrics["temporal_pr_auc"],
                "reliability_diagram": temporal_metrics["reliability_diagram"]
            }
        },
        "cities": unique_cities,
        "class_distribution": {int(k): int(v) for k, v in df["flood_occurred"].value_counts().items()},
        "spatial_validation": {
            "method": "GroupKFold (held-out cities)",
            "total_folds": n_splits,
            "valid_auc_folds": len(valid_auc_folds),
            "mean_accuracy": round(mean_spatial_acc, 2) if mean_spatial_acc is not None else None,
            "mean_f1": round(mean_spatial_f1, 2) if mean_spatial_f1 is not None else None,
            "mean_roc_auc": round(mean_spatial_auc, 2) if mean_spatial_auc is not None else None,
            "mean_pr_auc": round(mean_spatial_pr_auc, 2) if mean_spatial_pr_auc is not None else None,
            "mean_brier_score": round(mean_spatial_brier, 4) if mean_spatial_brier is not None else None,
            "fold_diagnostics": fold_diagnostics
        },
        "temporal_validation": temporal_metrics
    }

    model_package = {
        "model": calibrated_model,
        "base_model": xgb_base,
        "features": MODEL_FEATURES,
        "training_metadata": training_metadata
    }

    joblib.dump(model_package, os.path.join("models", "xgboost_risk_model.joblib"))

    # Fit genuine SHAP TreeExplainer on base XGBoost estimator
    try:
        explainer = shap.TreeExplainer(xgb_base)
        joblib.dump(explainer, os.path.join("models", "explainer.joblib"))
        print("Genuine SHAP TreeExplainer fitted and saved successfully.")
    except Exception as e:
        print(f"SHAP Explainer note: {e}")
        explainer = None

    with open(os.path.join("models", "model_metadata.json"), "w") as f:
        json.dump(training_metadata, f, indent=2)

    print("Model package and validation diagnostics saved successfully to models/xgboost_risk_model.joblib and models/model_metadata.json!")
    return training_metadata

if __name__ == "__main__":
    import traceback
    try:
        train()
    except Exception as e:
        print("\n!!! TRAINING EXCEPTION CAUGHT !!!")
        traceback.print_exc()
        with open("training_error.log", "w") as f:
            f.write(traceback.format_exc())
