"""Scenario weighting, tree-ensemble residual models, and maritime casualty classifiers.

Provides three cross-validated modeling suites over observational NOAA and archival datasets:
  1. Top-3 physics scenario weighting and gradient-boosted/random-forest residual models
     over 6,004 NOAA GDP 24-hour ocean drifter legs (GroupKFold by drifter_id).
  2. Pre-loss historical shipwreck casualty-fate and reef-grounding classification over
     784 archival vessels (`clean_shipwrecks.csv`).
  3. NOAA S-57 navigation wreck hazard classification (`CATWRK`) over 4,332 charted wrecks
     (`multi_source_shipwrecks.csv`).
"""

import math
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    log_loss,
    r2_score,
    roc_auc_score,
)
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.multioutput import MultiOutputRegressor
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, PolynomialFeatures, StandardScaler
from sklearn.tree import DecisionTreeClassifier

from src.models.hybrid_pipeline import (
    DRIFT_CAT_COLS,
    DRIFT_HYBRID_EXTRA_NUM_COLS,
    DRIFT_ML_NUM_COLS,
)


def _make_preprocessor(num_cols: Sequence[str], cat_cols: Sequence[str]) -> ColumnTransformer:
    """Leak-free ColumnTransformer with median/mode imputation, StandardScaler, and dense OHE."""
    num_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    cat_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    return ColumnTransformer([
        ("num", num_pipe, list(num_cols)),
        ("cat", cat_pipe, list(cat_cols)),
    ])


def _drift_row(label: str, y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, Any]:
    err_km = np.hypot(y_true[:, 0] - y_pred[:, 0], y_true[:, 1] - y_pred[:, 1]) / 1000.0
    r2 = 0.5 * (float(r2_score(y_true[:, 0], y_pred[:, 0])) + float(r2_score(y_true[:, 1], y_pred[:, 1])))
    return {
        "model_variant": label,
        "mean_error_km": round(float(np.mean(err_km)), 3),
        "median_error_km": round(float(np.median(err_km)), 3),
        "p80_error_km": round(float(np.percentile(err_km, 80)), 3),
        "p95_error_km": round(float(np.percentile(err_km, 95)), 3),
        "rmse_km": round(float(math.sqrt(np.mean(err_km**2))), 3),
        "r2_mean": round(r2, 4),
    }


# =============================================================================
# Top-3 Physics Scenario Weighting & Tree-Ensemble Drift Residuals
# =============================================================================

SCENARIO_RANK_NUM_COLS = DRIFT_ML_NUM_COLS + [
    "phys_s1_dist_km",
    "phys_s2_dist_km",
    "phys_s3_dist_km",
    "phys_epistemic_spread_m",
]


def run_scenario_weighting_and_ensembles(
    baseline_df: pd.DataFrame,
    n_splits: int = 5,
    random_state: int = 42,
) -> Dict[str, Any]:
    """Train Top-3 physics scenario rankers and tree-ensemble drift residual models.

    Uses buoy-level holdout partitioning and GroupKFold(drifter_id) out-of-fold weights
    so training labels do not leak into scenario-weight features.
    """
    df = baseline_df.copy()
    # Ground-truth winning scenario per trajectory leg: argmin Euclidean error among S1, S2, S3
    e1 = np.hypot(df["true_dx_m"] - df["phys_s1_dx_m"], df["true_dy_m"] - df["phys_s1_dy_m"])
    e2 = np.hypot(df["true_dx_m"] - df["phys_s2_dx_m"], df["true_dy_m"] - df["phys_s2_dy_m"])
    e3 = np.hypot(df["true_dx_m"] - df["phys_s3_dx_m"], df["true_dy_m"] - df["phys_s3_dy_m"])
    err_stack = np.column_stack([e1, e2, e3])
    df["best_scenario"] = np.argmin(err_stack, axis=1)

    train_df = df[df["partition"] == "train"].reset_index(drop=True)
    test_df = df[df["partition"] == "test"].reset_index(drop=True)

    X_tr = train_df[SCENARIO_RANK_NUM_COLS + DRIFT_CAT_COLS]
    y_tr_cls = train_df["best_scenario"].to_numpy(dtype=int)
    X_te = test_df[SCENARIO_RANK_NUM_COLS + DRIFT_CAT_COLS]
    y_te_cls = test_df["best_scenario"].to_numpy(dtype=int)

    y_tr_reg = train_df[["true_dx_m", "true_dy_m"]].to_numpy(dtype=np.float64)
    y_te_reg = test_df[["true_dx_m", "true_dy_m"]].to_numpy(dtype=np.float64)

    # Stacked Top-3 scenario coordinate predictions: shape (N, 3, 2)
    s_tr = np.stack([
        train_df[["phys_s1_dx_m", "phys_s1_dy_m"]].to_numpy(dtype=np.float64),
        train_df[["phys_s2_dx_m", "phys_s2_dy_m"]].to_numpy(dtype=np.float64),
        train_df[["phys_s3_dx_m", "phys_s3_dy_m"]].to_numpy(dtype=np.float64),
    ], axis=1)
    s_te = np.stack([
        test_df[["phys_s1_dx_m", "phys_s1_dy_m"]].to_numpy(dtype=np.float64),
        test_df[["phys_s2_dx_m", "phys_s2_dy_m"]].to_numpy(dtype=np.float64),
        test_df[["phys_s3_dx_m", "phys_s3_dy_m"]].to_numpy(dtype=np.float64),
    ], axis=1)

    rankers: List[Tuple[str, Any]] = [
        ("K-Nearest Neighbors (k=15)", KNeighborsClassifier(n_neighbors=15, weights="distance")),
        ("Logistic Regression", LogisticRegression(max_iter=1000, C=1.0)),
        ("Decision Tree (depth=6)", DecisionTreeClassifier(max_depth=6, min_samples_leaf=20, random_state=random_state)),
        ("Random Forest", RandomForestClassifier(n_estimators=150, max_depth=10, min_samples_leaf=10, n_jobs=-1, random_state=random_state)),
        ("HistGradientBoosting", HistGradientBoostingClassifier(max_iter=150, max_depth=5, learning_rate=0.05, random_state=random_state)),
    ]

    # Select best scenario ranker strictly via inner GroupKFold OOF weighted drift error on TRAIN
    # (never using the holdout test set for model selection).
    groups_tr = train_df["drifter_id"].to_numpy()
    cv = GroupKFold(n_splits=min(n_splits, max(2, int(len(np.unique(groups_tr))))))

    ranker_rows: List[Dict[str, Any]] = []
    best_ranker_name = ""
    best_oof_err = float("inf")
    best_oof_weights = None
    best_te_weights = None

    for name, clf in rankers:
        pipe = Pipeline([
            ("prep", _make_preprocessor(SCENARIO_RANK_NUM_COLS, DRIFT_CAT_COLS)),
            ("clf", clone(clf)),
        ])
        oof_raw = cross_val_predict(pipe, X_tr, y_tr_cls, cv=cv, groups=groups_tr, method="predict_proba")
        pipe.fit(X_tr, y_tr_cls)
        classes_arr = pipe.named_steps["clf"].classes_

        oof_probs = np.zeros((len(X_tr), 3), dtype=np.float64)
        for ci, cls_id in enumerate(classes_arr):
            if ci < oof_raw.shape[1]:
                oof_probs[:, int(cls_id)] = oof_raw[:, ci]
        oof_probs = oof_probs / np.maximum(1e-12, oof_probs.sum(axis=1, keepdims=True))
        y_oof_w = np.einsum("ij,ijk->ik", oof_probs, s_tr)
        oof_err_km = float(np.mean(np.hypot(y_tr_reg[:, 0] - y_oof_w[:, 0], y_tr_reg[:, 1] - y_oof_w[:, 1])) / 1000.0)

        probs = pipe.predict_proba(X_te)
        full_probs = np.zeros((len(X_te), 3), dtype=np.float64)
        for ci, cls_id in enumerate(classes_arr):
            full_probs[:, int(cls_id)] = probs[:, ci]
        full_probs = full_probs / np.maximum(1e-12, full_probs.sum(axis=1, keepdims=True))

        pred_cls = np.argmax(full_probs, axis=1)
        y_weighted = np.einsum("ij,ijk->ik", full_probs, s_te)
        mean_err = float(np.mean(np.hypot(y_te_reg[:, 0] - y_weighted[:, 0], y_te_reg[:, 1] - y_weighted[:, 1])) / 1000.0)

        p_clip = np.clip(full_probs, 1e-6, 1.0)
        p_clip = p_clip / p_clip.sum(axis=1, keepdims=True)
        ranker_rows.append({
            "ranker_model": name,
            "oof_weighted_err_km": round(oof_err_km, 3),
            "accuracy": round(float(accuracy_score(y_te_cls, pred_cls)), 4),
            "macro_f1": round(float(f1_score(y_te_cls, pred_cls, average="macro", zero_division=0)), 4),
            "log_loss": round(float(log_loss(y_te_cls, p_clip, labels=[0, 1, 2])), 4),
            "weighted_drift_err_km": round(mean_err, 3),
        })
        if oof_err_km < best_oof_err:
            best_oof_err = oof_err_km
            best_ranker_name = name
            best_oof_weights = oof_probs
            best_te_weights = full_probs

    ranker_df = pd.DataFrame(ranker_rows)
    assert best_oof_weights is not None and best_te_weights is not None
    oof_weights = best_oof_weights

    y_tr_weighted = np.einsum("ij,ijk->ik", oof_weights, s_tr)
    y_te_weighted = np.einsum("ij,ijk->ik", best_te_weights, s_te)

    # Enriched feature matrix combining environmental covariates, Top-3 physics outputs, and scenario weights
    hyb_cols = DRIFT_ML_NUM_COLS + DRIFT_HYBRID_EXTRA_NUM_COLS
    X_tr_full = train_df[hyb_cols + DRIFT_CAT_COLS].copy()
    X_te_full = test_df[hyb_cols + DRIFT_CAT_COLS].copy()
    for k in range(3):
        X_tr_full[f"scenario_w{k + 1}"] = oof_weights[:, k]
        X_te_full[f"scenario_w{k + 1}"] = best_te_weights[:, k]
    full_num_cols = hyb_cols + ["scenario_w1", "scenario_w2", "scenario_w3"]

    r_tr_weighted = y_tr_reg - y_tr_weighted

    # Compare Polynomial Ridge, Random Forest, and HistGradientBoosting residuals over weighted baseline
    ridge_pipe = Pipeline([
        (
            "prep",
            ColumnTransformer([
                (
                    "num",
                    Pipeline([
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                        ("poly", PolynomialFeatures(degree=2, include_bias=False)),
                    ]),
                    full_num_cols,
                ),
                (
                    "cat",
                    Pipeline([
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                    ]),
                    DRIFT_CAT_COLS,
                ),
            ]),
        ),
        ("reg", Ridge(alpha=2000.0)),
    ])
    ridge_pipe.fit(X_tr_full, r_tr_weighted)
    pred_hybrid_ridge = y_te_weighted + ridge_pipe.predict(X_te_full)

    rf_pipe = Pipeline([
        ("prep", _make_preprocessor(full_num_cols, DRIFT_CAT_COLS)),
        (
            "reg",
            RandomForestRegressor(
                n_estimators=160,
                max_depth=12,
                min_samples_leaf=8,
                n_jobs=-1,
                random_state=random_state,
            ),
        ),
    ])
    rf_pipe.fit(X_tr_full, r_tr_weighted)
    pred_hybrid_rf = y_te_weighted + rf_pipe.predict(X_te_full)

    gbdt_pipe = Pipeline([
        ("prep", _make_preprocessor(full_num_cols, DRIFT_CAT_COLS)),
        (
            "reg",
            MultiOutputRegressor(
                HistGradientBoostingRegressor(
                    max_iter=200,
                    max_depth=5,
                    learning_rate=0.05,
                    l2_regularization=5.0,
                    random_state=random_state,
                )
            ),
        ),
    ])
    gbdt_pipe.fit(X_tr_full, r_tr_weighted)
    pred_hybrid_gbdt = y_te_weighted + gbdt_pipe.predict(X_te_full)

    # Holdout drift error progression on unseen test buoys
    progression_df = pd.DataFrame([
        _drift_row("Naive Zero-Drift LKP", y_te_reg, np.zeros_like(y_te_reg)),
        _drift_row("Physics Top-3 Equal Mean", y_te_reg, s_te.mean(axis=1)),
        _drift_row("Physics Single Best (S1 Persistence+Ekman/Stokes)", y_te_reg, s_te[:, 0, :]),
        _drift_row(f"Weighted Top-3 Physics ({best_ranker_name})", y_te_reg, y_te_weighted),
        _drift_row("Hybrid (Weighted Physics + Polynomial Ridge Residual)", y_te_reg, pred_hybrid_ridge),
        _drift_row("Hybrid (Weighted Physics + Random Forest Residual)", y_te_reg, pred_hybrid_rf),
        _drift_row("Hybrid (Weighted Physics + Gradient-Boosted Residual)", y_te_reg, pred_hybrid_gbdt),
    ])

    return {
        "scenario_win_distribution": train_df["best_scenario"].value_counts().sort_index().to_dict(),
        "ranker_comparison_df": ranker_df,
        "best_ranker_name": best_ranker_name,
        "progression_df": progression_df,
        "test_weights_mean": np.round(best_te_weights.mean(axis=0), 4).tolist(),
        "test_weights": best_te_weights,
        "y_test_reg": y_te_reg,
        "pred_hybrid_gbdt": pred_hybrid_gbdt,
    }


# =============================================================================
# Historical Shipwreck Casualty-Fate Classifier (784 Vessels)
# =============================================================================

def run_historical_fate_classification(
    wiki_df: pd.DataFrame,
    random_state: int = 42,
) -> Dict[str, Any]:
    """Compare classifiers predicting shipwreck casualty fate under two explicit feature regimes:

    1. Site-Context Casualty Regime (`multiclass_metrics_df`, `binary_reef_metrics_df`):
       Includes vessel architecture, voyage era/sub-basin, and site/corridor bathymetry
       (`etopo_depth_m`, `seafloor_slope_deg`, `dist_to_coast_km`, `ibtracs_site_max_wind_ms`)
       for interpreting charted or corridor-localized wreck records.
    2. Strictly Pre-Loss Vessel & Basin Regime (`pre_loss_multiclass_metrics_df`,
       `pre_loss_binary_reef_metrics_df`):
       Excludes all resting-site bathymetric and point-location predictors so missing-wreck
       prior fate probabilities depend solely on pre-loss vessel architecture, era, and basin.
    """
    df = wiki_df.copy()

    # Collapse sparse tail fates into 4 well-populated physical classes
    fate_map = {
        "grounded_reef": "grounded_reef",
        "foundered_deep": "foundered_deep",
        "combat_sunk": "combat_sunk",
        "fire_explosion": "fire_beached_survived",
        "beached_intentional": "fire_beached_survived",
        "survived_damaged": "fire_beached_survived",
        "submerged_port": "fire_beached_survived",
    }
    df["fate_4class"] = df["casualty_fate"].map(fate_map).fillna("fire_beached_survived")
    df["is_reef_grounding"] = (df["casualty_fate"] == "grounded_reef").astype(int)

    site_only_cols = {
        "etopo_depth_m",
        "seafloor_slope_deg",
        "dist_to_coast_km",
        "ibtracs_site_max_wind_ms",
    }
    num_cols = [
        "loss_year",
        "tonnage",
        "armament_guns",
        "mast_count",
        "etopo_depth_m",
        "seafloor_slope_deg",
        "dist_to_coast_km",
        "ibtracs_annual_storm_rate",
        "ibtracs_site_max_wind_ms",
    ]
    cat_cols = [
        "macro_archetype",
        "rig_type",
        "hull_material",
        "propulsion_type",
        "era",
        "nationality_group",
        "region_subbasin",
    ]
    num_cols = [c for c in num_cols if c in df.columns]
    cat_cols = [c for c in cat_cols if c in df.columns]
    pre_loss_num_cols = [c for c in num_cols if c not in site_only_cols]

    train_df = df[df["partition"] == "train"].reset_index(drop=True)
    test_df = df[df["partition"] == "test"].reset_index(drop=True)

    y_tr_4 = train_df["fate_4class"].to_numpy()
    y_te_4 = test_df["fate_4class"].to_numpy()
    y_tr_bin = train_df["is_reef_grounding"].to_numpy()
    y_te_bin = test_df["is_reef_grounding"].to_numpy()

    models: List[Tuple[str, Any]] = [
        ("K-Nearest Neighbors (k=11)", KNeighborsClassifier(n_neighbors=11, weights="distance")),
        ("Logistic Regression", LogisticRegression(max_iter=1000, class_weight="balanced")),
        ("Decision Tree (depth=6)", DecisionTreeClassifier(max_depth=6, min_samples_leaf=8, class_weight="balanced", random_state=random_state)),
        ("Random Forest", RandomForestClassifier(n_estimators=200, max_depth=10, min_samples_leaf=4, class_weight="balanced", n_jobs=-1, random_state=random_state)),
        ("HistGradientBoosting", HistGradientBoostingClassifier(max_iter=150, max_depth=5, learning_rate=0.05, class_weight="balanced", random_state=random_state)),
    ]

    classes_order = sorted(np.unique(y_tr_4).tolist())

    def _evaluate_regime(active_num_cols: List[str]) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], str, Any, Any]:
        X_tr_sub = train_df[active_num_cols + cat_cols]
        X_te_sub = test_df[active_num_cols + cat_cols]
        m_rows: List[Dict[str, Any]] = []
        b_rows: List[Dict[str, Any]] = []
        b_cm = None
        b_f1 = -1.0
        b_name = ""
        b_probs = None
        b_auc = -1.0

        for name, clf in models:
            pipe4 = Pipeline([("prep", _make_preprocessor(active_num_cols, cat_cols)), ("clf", clone(clf))])
            pipe4.fit(X_tr_sub, y_tr_4)
            p4 = pipe4.predict(X_te_sub)
            prob4 = pipe4.predict_proba(X_te_sub)
            f1_m = float(f1_score(y_te_4, p4, average="macro", zero_division=0))
            try:
                auc_ovr = float(
                    roc_auc_score(
                        y_te_4,
                        prob4,
                        multi_class="ovr",
                        average="macro",
                        labels=pipe4.named_steps["clf"].classes_,
                    )
                )
            except ValueError:
                auc_ovr = float("nan")

            m_rows.append({
                "classifier": name,
                "accuracy": round(float(accuracy_score(y_te_4, p4)), 4),
                "balanced_acc": round(float(balanced_accuracy_score(y_te_4, p4)), 4),
                "macro_f1": round(f1_m, 4),
                "roc_auc_ovr": round(auc_ovr, 4) if not math.isnan(auc_ovr) else None,
            })
            if f1_m > b_f1:
                b_f1 = f1_m
                b_name = name
                b_cm = confusion_matrix(y_te_4, p4, labels=classes_order)

            pipe_b = Pipeline([("prep", _make_preprocessor(active_num_cols, cat_cols)), ("clf", clone(clf))])
            pipe_b.fit(X_tr_sub, y_tr_bin)
            pb = pipe_b.predict(X_te_sub)
            prob_b = pipe_b.predict_proba(X_te_sub)[:, 1]
            try:
                auc_b = float(roc_auc_score(y_te_bin, prob_b))
            except ValueError:
                auc_b = 0.5
            b_rows.append({
                "classifier": name,
                "accuracy": round(float(accuracy_score(y_te_bin, pb)), 4),
                "f1_reef": round(float(f1_score(y_te_bin, pb, zero_division=0)), 4),
                "roc_auc": round(auc_b, 4),
            })
            if auc_b > b_auc:
                b_auc = auc_b
                b_probs = prob_b

        return m_rows, b_rows, b_name, b_cm, b_probs

    multi_rows, bin_rows, best_model_name, best_cm, best_bin_probs = _evaluate_regime(num_cols)
    pre_multi_rows, pre_bin_rows, best_pre_model_name, best_pre_cm, best_pre_bin_probs = _evaluate_regime(
        pre_loss_num_cols
    )

    return {
        "train_rows": len(train_df),
        "test_rows": len(test_df),
        "classes": classes_order,
        "multiclass_metrics_df": pd.DataFrame(multi_rows),
        "binary_reef_metrics_df": pd.DataFrame(bin_rows),
        "best_multiclass_model": best_model_name,
        "best_confusion_matrix": best_cm,
        "y_test_bin": y_te_bin,
        "best_bin_probs": best_bin_probs,
        "pre_loss_multiclass_metrics_df": pd.DataFrame(pre_multi_rows),
        "pre_loss_binary_reef_metrics_df": pd.DataFrame(pre_bin_rows),
        "best_pre_loss_multiclass_model": best_pre_model_name,
        "best_pre_loss_confusion_matrix": best_pre_cm,
        "best_pre_loss_bin_probs": best_pre_bin_probs,
        "site_context_features": num_cols + cat_cols,
        "pre_loss_features": pre_loss_num_cols + cat_cols,
    }


# =============================================================================
# NOAA S-57 Wreck Navigation Hazard Classifier (4,332 Charted Wrecks)
# =============================================================================

def run_noaa_hazard_classification(
    ms_df: pd.DataFrame,
    random_state: int = 42,
) -> Dict[str, Any]:
    """Classify NOAA S-57 wreck hazard class from ETOPO1 bathymetry and IBTrACS exposure."""
    df = ms_df[ms_df["noaa_wreck_category"].notna()].copy()
    cat_map = {
        "dangerous_wreck": "dangerous_wreck",
        "non_dangerous_wreck": "non_dangerous_wreck",
        "wreck_showing_hull": "visible_hull_or_masts",
        "wreck_showing_masts": "visible_hull_or_masts",
        "distributed_remains": "non_dangerous_wreck",
    }
    df["hazard_3class"] = df["noaa_wreck_category"].map(cat_map)
    df = df.dropna(subset=["hazard_3class"]).copy()

    # Purely physical seafloor/storm features (excluding raw lat/lon to prevent spatial memorization)
    num_cols = [
        "etopo_depth_m",
        "seafloor_slope_deg",
        "dist_to_coast_km",
        "ibtracs_storms_150km",
        "ibtracs_site_max_wind_ms",
    ]
    cat_cols = ["region_subbasin"]

    train_df = df[df["partition"] == "train"].reset_index(drop=True)
    test_df = df[df["partition"] == "test"].reset_index(drop=True)
    X_tr, y_tr = train_df[num_cols + cat_cols], train_df["hazard_3class"].to_numpy()
    X_te, y_te = test_df[num_cols + cat_cols], test_df["hazard_3class"].to_numpy()

    models: List[Tuple[str, Any]] = [
        ("K-Nearest Neighbors (k=15)", KNeighborsClassifier(n_neighbors=15, weights="distance")),
        ("Logistic Regression", LogisticRegression(max_iter=1000, class_weight="balanced")),
        ("Decision Tree (depth=7)", DecisionTreeClassifier(max_depth=7, min_samples_leaf=15, class_weight="balanced", random_state=random_state)),
        ("Random Forest", RandomForestClassifier(n_estimators=200, max_depth=12, min_samples_leaf=5, class_weight="balanced", n_jobs=-1, random_state=random_state)),
        ("HistGradientBoosting", HistGradientBoostingClassifier(max_iter=180, max_depth=6, learning_rate=0.05, class_weight="balanced", random_state=random_state)),
    ]

    rows: List[Dict[str, Any]] = []
    classes_order = sorted(np.unique(y_tr).tolist())
    best_cm = None
    best_f1 = -1.0
    best_name = ""

    for name, clf in models:
        pipe = Pipeline([("prep", _make_preprocessor(num_cols, cat_cols)), ("clf", clone(clf))])
        pipe.fit(X_tr, y_tr)
        pred = pipe.predict(X_te)
        prob = pipe.predict_proba(X_te)
        f1_m = float(f1_score(y_te, pred, average="macro", zero_division=0))
        try:
            auc_ovr = float(roc_auc_score(y_te, prob, multi_class="ovr", average="macro", labels=pipe.named_steps["clf"].classes_))
        except ValueError:
            auc_ovr = float("nan")
        rows.append({
            "classifier": name,
            "accuracy": round(float(accuracy_score(y_te, pred)), 4),
            "balanced_acc": round(float(balanced_accuracy_score(y_te, pred)), 4),
            "macro_f1": round(f1_m, 4),
            "roc_auc_ovr": round(auc_ovr, 4) if not math.isnan(auc_ovr) else None,
        })
        if f1_m > best_f1:
            best_f1 = f1_m
            best_name = name
            best_cm = confusion_matrix(y_te, pred, labels=classes_order)

    return {
        "train_rows": len(train_df),
        "test_rows": len(test_df),
        "classes": classes_order,
        "metrics_df": pd.DataFrame(rows),
        "best_model": best_name,
        "best_confusion_matrix": best_cm,
    }
