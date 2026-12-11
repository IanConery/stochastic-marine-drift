"""Hybrid physics-guided statistical modeling, clustering, and time-series pipeline.

Components:
  - Spatial corridor discovery (Haversine DBSCAN) and casualty regime clustering
    (StandardScaler -> PCA -> k-means) with centroid-distance feature engineering.
  - NOAA IBTrACS monthly cyclone time-series decomposition, ACF/PACF diagnostics,
    stationarity testing, and temporal-holdout ARMA/SARIMA forecasting.
  - Causal Top-3 physics drift baseline scenarios combining Ekman transport, Stokes
    wave drift, and Coriolis inertial rotation.
  - Regularized residual error modeling (ColumnTransformer, StandardScaler,
    PolynomialFeatures, Ridge, LASSO, HuberRegressor, GridSearchCV with GroupKFold/KFold)
    for ocean drift displacement and bathymetric depth residuals.
"""

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple
import warnings

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.cluster import DBSCAN, KMeans
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.linear_model import HuberRegressor, Lasso, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, silhouette_score
from sklearn.model_selection import GridSearchCV, GroupKFold, KFold
from sklearn.multioutput import MultiOutputRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, PolynomialFeatures, StandardScaler
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.tsa.stattools import acf, adfuller, pacf

from src.modules.current import (
    OceanCurrentGrid,
    compute_ekman_surface_velocity,
    coriolis_parameter,
)
from src.modules.data_loaders import DEFAULT_CURRENTS_PATH, load_ocean_currents, resolve_data_path
from src.modules.stokes import compute_stokes_drift_vector

EARTH_RADIUS_KM = 6371.0

# =============================================================================
# Spatial DBSCAN Corridors & PCA + k-means Casualty Regimes
# =============================================================================

REGIME_FEATURE_COLS: List[str] = [
    "log_effective_depth_m",
    "log_seafloor_slope_deg",
    "log_dist_to_coast_km",
    "ibtracs_annual_storm_rate",
    "ibtracs_site_max_wind_ms",
    "wreck_lat",
    "wreck_lon",
]


def prepare_wreck_regime_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create log-stabilized numeric features for PCA and k-means regime clustering."""
    out = df.copy()
    out["log_effective_depth_m"] = np.log1p(np.clip(out["effective_depth_m"].astype(float), 0.0, None))
    out["log_seafloor_slope_deg"] = np.log1p(np.clip(out["seafloor_slope_deg"].astype(float), 0.0, None))
    out["log_dist_to_coast_km"] = np.log1p(np.clip(out["dist_to_coast_km"].astype(float), 0.0, None))
    return out


def fit_spatial_corridors_dbscan(
    df: pd.DataFrame,
    eps_km: float = 35.0,
    min_samples: int = 15,
) -> Tuple[np.ndarray, pd.DataFrame]:
    """Discover natural shipwreck hazard corridors via Haversine DBSCAN (isolated wrecks = -1)."""
    coords_rad = np.radians(df[["wreck_lat", "wreck_lon"]].to_numpy(dtype=np.float64))
    eps_rad = eps_km / EARTH_RADIUS_KM
    db = DBSCAN(eps=eps_rad, min_samples=min_samples, metric="haversine", algorithm="ball_tree")
    labels = db.fit_predict(coords_rad)

    tmp = df.copy()
    tmp["dbscan_corridor"] = labels
    summaries: List[Dict[str, Any]] = []
    for cid, grp in tmp.groupby("dbscan_corridor"):
        dominant_sub = str(grp["region_subbasin"].mode().iloc[0]) if "region_subbasin" in grp else "Unknown"
        summaries.append({
            "corridor_id": int(cid),
            "label": "Isolated / Pelagic Noise" if int(cid) == -1 else f"Corridor {int(cid)} ({dominant_sub})",
            "wreck_count": int(len(grp)),
            "centroid_lat": round(float(grp["wreck_lat"].mean()), 3),
            "centroid_lon": round(float(grp["wreck_lon"].mean()), 3),
            "median_depth_m": round(float(grp["effective_depth_m"].median()), 1),
            "mean_storms_150km": round(float(grp["ibtracs_storms_150km"].mean()), 1),
            "dominant_subbasin": dominant_sub,
        })
    summary_df = pd.DataFrame(summaries).sort_values("wreck_count", ascending=False).reset_index(drop=True)
    return labels, summary_df


def evaluate_kmeans_k_range(
    X_pca: np.ndarray,
    k_values: Sequence[int] = (2, 3, 4, 5, 6, 7, 8),
    random_state: int = 42,
    silhouette_sample_size: int = 3000,
) -> pd.DataFrame:
    """Compute inertia and silhouette scores across candidate cluster counts k."""
    rows: List[Dict[str, Any]] = []
    sample_n = min(len(X_pca), silhouette_sample_size)
    for k in k_values:
        km = KMeans(n_clusters=int(k), n_init=15, random_state=random_state)
        labels = km.fit_predict(X_pca)
        sil = float(silhouette_score(X_pca, labels, sample_size=sample_n, random_state=random_state))
        rows.append({
            "k": int(k),
            "inertia": round(float(km.inertia_), 2),
            "silhouette": round(sil, 4),
        })
    return pd.DataFrame(rows)


def fit_casualty_regimes_pca_kmeans(
    df: pd.DataFrame,
    n_clusters: int = 5,
    feature_cols: Sequence[str] = REGIME_FEATURE_COLS,
    random_state: int = 42,
) -> Dict[str, Any]:
    """Fit StandardScaler -> PCA -> k-means casualty regimes strictly on train rows (when partition is present)
    and project all rows without test-partition leakage.
    """
    feat_df = prepare_wreck_regime_features(df)
    X_raw = feat_df[list(feature_cols)].to_numpy(dtype=np.float64)

    if "partition" in feat_df.columns and int((feat_df["partition"] == "train").sum()) >= max(n_clusters * 3, 10):
        fit_mask = (feat_df["partition"] == "train").to_numpy()
    else:
        fit_mask = np.ones(len(feat_df), dtype=bool)

    scaler = StandardScaler()
    scaler.fit(X_raw[fit_mask])
    X_scaled = scaler.transform(X_raw)

    pca_full = PCA(random_state=random_state)
    pca_full.fit(X_scaled[fit_mask])
    X_pca_full = pca_full.transform(X_scaled)
    cum_var = np.cumsum(pca_full.explained_variance_ratio_)
    n_comp_90 = int(np.searchsorted(cum_var, 0.90) + 1)
    n_comp = max(3, min(n_comp_90, X_scaled.shape[1]))
    X_pca = X_pca_full[:, :n_comp]

    k_diag = evaluate_kmeans_k_range(X_pca[fit_mask], random_state=random_state)
    km = KMeans(n_clusters=n_clusters, n_init=20, random_state=random_state)
    km.fit(X_pca[fit_mask])
    regime_labels = km.predict(X_pca)
    centroid_dists = km.transform(X_pca)

    # Sort cluster IDs by ascending median water depth on training partition for deterministic labeling
    tmp = feat_df.copy()
    tmp["_raw_cluster"] = regime_labels
    depth_medians = tmp.loc[fit_mask].groupby("_raw_cluster")["effective_depth_m"].median()
    for cid in range(n_clusters):
        if cid not in depth_medians.index:
            depth_medians.loc[cid] = float(tmp["effective_depth_m"].median())
    order = depth_medians.sort_values().index.tolist()
    remap = {int(old): new for new, old in enumerate(order)}
    ordered_labels = np.array([remap[int(c)] for c in regime_labels], dtype=int)
    ordered_dists = np.column_stack([centroid_dists[:, int(old)] for old in order])

    # Name each regime from its physical centroid profile
    tmp["regime_id"] = ordered_labels
    profile_rows: List[Dict[str, Any]] = []
    regime_names: Dict[int, str] = {}
    for rid, grp in tmp.groupby("regime_id"):
        med_d = float(grp["effective_depth_m"].median())
        med_coast = float(grp["dist_to_coast_km"].median())
        med_slope = float(grp["seafloor_slope_deg"].median())
        mean_storms = float(grp["ibtracs_storms_150km"].mean())
        mean_lat = float(grp["wreck_lat"].mean())
        mean_lon = float(grp["wreck_lon"].mean())

        if med_d >= 300.0:
            name = "Deep Pelagic & Continental Slope"
        elif med_coast >= 15.0 or med_d >= 35.0:
            name = "Offshore Continental Shelf & Pelagic"
        elif med_slope >= 0.5:
            name = "Steep Caribbean Island & Reef Drop-Off"
        elif mean_lat >= 30.0 and mean_storms >= 140.0:
            name = "Hurricane-Exposed Southeast US Coast"
        elif mean_lon <= -91.0:
            name = "Shallow Western Gulf Coastal Shelf"
        else:
            name = "Shallow Central Gulf & Florida Keys"
        # Disambiguate if two clusters ever share a label
        if name in regime_names.values():
            dom_sub = str(grp["region_subbasin"].mode().iloc[0]) if "region_subbasin" in grp else f"R{rid}"
            name = f"{name} ({dom_sub})"
        regime_names[int(rid)] = name

        profile_rows.append({
            "regime_id": int(rid),
            "regime_name": name,
            "count": int(len(grp)),
            "median_depth_m": round(med_d, 1),
            "median_slope_deg": round(med_slope, 3),
            "median_coast_km": round(med_coast, 1),
            "mean_storms_150km": round(mean_storms, 1),
            "mean_max_wind_ms": round(float(grp["ibtracs_site_max_wind_ms"].mean()), 1),
            "mean_lat": round(mean_lat, 2),
            "mean_lon": round(mean_lon, 2),
        })

    enriched = df.copy()
    enriched["regime_id"] = ordered_labels
    enriched["regime_name"] = [regime_names[int(r)] for r in ordered_labels]
    for c_i in range(min(3, X_pca_full.shape[1])):
        enriched[f"pca_{c_i + 1}"] = np.round(X_pca_full[:, c_i], 4)
    for r_i in range(n_clusters):
        enriched[f"dist_regime_{r_i}"] = np.round(ordered_dists[:, r_i], 4)

    loadings = pd.DataFrame(
        pca_full.components_[:n_comp].T,
        index=list(feature_cols),
        columns=[f"PC{i + 1}" for i in range(n_comp)],
    ).round(3)

    return {
        "enriched_df": enriched,
        "scaler": scaler,
        "pca": pca_full,
        "kmeans": km,
        "n_components_used": n_comp,
        "explained_variance_ratio": pca_full.explained_variance_ratio_.round(4).tolist(),
        "cumulative_variance": cum_var.round(4).tolist(),
        "pca_loadings": loadings,
        "k_diagnostics": k_diag,
        "regime_profiles": pd.DataFrame(profile_rows),
    }


# =============================================================================
# IBTrACS Monthly Cyclone Time-Series Forecasting
# =============================================================================

def run_ibtracs_time_series_forecast(
    monthly_df: pd.DataFrame,
    target_col: str = "ace_proxy",
    start_year: int = 1950,
    train_end_year: int = 2014,
    test_end_year: int = 2025,
) -> Dict[str, Any]:
    """Perform seasonal decomposition, ACF/PACF, ADF stationarity, and ARMA/SARIMAX holdout forecasting.

    Uses strict temporal train/test separation (zero future leakage) and log1p variance stabilization
    for heavy-tailed monthly cyclone energy/counts.
    """
    df = monthly_df.copy()
    df["date"] = pd.to_datetime(df["date"])
    df = df[(df["year"] >= start_year) & (df["year"] <= test_end_year)].sort_values("date").reset_index(drop=True)
    series_raw = pd.Series(df[target_col].to_numpy(dtype=np.float64), index=pd.DatetimeIndex(df["date"], freq="MS"))
    series_log = np.log1p(np.clip(series_raw, 0.0, None))

    # Strict temporal train/test split (decomposition fitted strictly on training window to prevent test leakage)
    train_mask = df["year"] <= train_end_year
    test_mask = df["year"] > train_end_year
    y_test_raw = series_raw[test_mask.to_numpy()]
    y_train_log = series_log[train_mask.to_numpy()]
    y_test_log = series_log[test_mask.to_numpy()]

    # Classical additive seasonal decomposition on training window only (period=12 months)
    decomp = seasonal_decompose(y_train_log, model="additive", period=12)

    # Training-only monthly seasonal profile (prevents test-period seasonal leakage)
    train_month_means = y_train_log.groupby(y_train_log.index.month).mean()
    train_deseason = y_train_log - y_train_log.index.month.map(train_month_means).to_numpy()
    test_seasonal_prior = y_test_log.index.month.map(train_month_means).to_numpy()

    # Stationarity (ADF) & autocorrelation diagnostics on deseasonalized training series
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        adf_stat, adf_pval, _, _, adf_crit, _ = adfuller(train_deseason.to_numpy(), autolag="AIC")
    acf_vals = acf(train_deseason.to_numpy(), nlags=36, fft=True)
    pacf_vals = pacf(train_deseason.to_numpy(), nlags=36, method="ywm")

    # 1. Baseline: Seasonal Naive (training monthly mean in log1p space -> inverted)
    pred_naive_log = test_seasonal_prior
    pred_naive_raw = np.expm1(np.clip(pred_naive_log, 0.0, None))

    # 2. Grid search ARMA(p, q) on deseasonalized training series by AIC
    best_aic = float("inf")
    best_order = (1, 0, 1)
    best_model_res = None
    order_grid: List[Dict[str, Any]] = []

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for p in range(0, 4):
            for q in range(0, 4):
                if p == 0 and q == 0:
                    continue
                try:
                    res = ARIMA(train_deseason, order=(p, 0, q)).fit()
                    order_grid.append({"p": p, "q": q, "aic": round(float(res.aic), 2), "bic": round(float(res.bic), 2)})
                    if res.aic < best_aic:
                        best_aic = float(res.aic)
                        best_order = (p, 0, q)
                        best_model_res = res
                except Exception:
                    continue

    # Rolling 1-step-ahead out-of-sample ARMA forecasts using fitted training parameters (filter/apply, no re-fitting on test!)
    assert best_model_res is not None
    test_deseason = y_test_log - test_seasonal_prior
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        # 1-step-ahead causal recursive prediction across test horizon using frozen train parameters
        full_deseason = pd.concat([train_deseason, test_deseason])
        applied = best_model_res.apply(full_deseason)
        pred_arma_deseason_1step = applied.fittedvalues.iloc[len(train_deseason) :].to_numpy()
        # Multi-step static forecast (pure horizon forecast without observing test shocks)
        pred_arma_deseason_static = best_model_res.forecast(steps=len(test_deseason)).to_numpy()

    pred_arma_1step_log = test_seasonal_prior + pred_arma_deseason_1step
    pred_arma_1step_raw = np.expm1(np.clip(pred_arma_1step_log, 0.0, None))
    pred_arma_static_log = test_seasonal_prior + pred_arma_deseason_static
    pred_arma_static_raw = np.expm1(np.clip(pred_arma_static_log, 0.0, None))

    # 3. Direct Seasonal ARMA (SARIMAX(1,0,1)(1,0,1,12))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sarima_res = ARIMA(y_train_log, order=(1, 0, 1), seasonal_order=(1, 0, 1, 12)).fit()
        sarima_applied = sarima_res.apply(pd.concat([y_train_log, y_test_log]))
        pred_sarima_1step_log = sarima_applied.fittedvalues.iloc[len(y_train_log) :].to_numpy()
        pred_sarima_1step_raw = np.expm1(np.clip(pred_sarima_1step_log, 0.0, None))

    def _eval_ts(name: str, p_log: np.ndarray, p_raw: np.ndarray) -> Dict[str, Any]:
        return {
            "model": name,
            "rmse_log1p": round(float(math.sqrt(mean_squared_error(y_test_log, p_log))), 4),
            "mae_log1p": round(float(mean_absolute_error(y_test_log, p_log)), 4),
            "r2_log1p": round(float(r2_score(y_test_log, p_log)), 4),
            "rmse_raw": round(float(math.sqrt(mean_squared_error(y_test_raw, p_raw))), 3),
            "mae_raw": round(float(mean_absolute_error(y_test_raw, p_raw)), 3),
        }

    metrics_df = pd.DataFrame([
        _eval_ts("Seasonal Climatology Baseline", pred_naive_log, pred_naive_raw),
        _eval_ts(f"Deseasonalized ARMA{best_order} (Static Horizon)", pred_arma_static_log, pred_arma_static_raw),
        _eval_ts(f"Deseasonalized ARMA{best_order} (1-Step Rolling)", pred_arma_1step_log, pred_arma_1step_raw),
        _eval_ts("SARIMA(1,0,1)(1,0,1,12) (1-Step Rolling)", pred_sarima_1step_log, pred_sarima_1step_raw),
    ])

    # Monthly empirical forcing priors from training split for physics parameterization
    train_sub = df[train_mask]
    monthly_priors = (
        train_sub.groupby("month", as_index=False)
        .agg(
            mean_storm_count=("storm_count", "mean"),
            mean_hurricane_count=("hurricane_count", "mean"),
            mean_ace_proxy=("ace_proxy", "mean"),
            p90_wind_ms=("max_wind_ms", lambda s: float(np.percentile(s, 90))),
        )
        .round(3)
    )

    forecast_df = pd.DataFrame({
        "date": y_test_raw.index,
        "actual_raw": y_test_raw.to_numpy(),
        "actual_log1p": y_test_log.to_numpy(),
        "seasonal_baseline_raw": pred_naive_raw,
        "arma_1step_raw": pred_arma_1step_raw,
        "sarima_1step_raw": pred_sarima_1step_raw,
        "seasonal_baseline_log1p": pred_naive_log,
        "arma_1step_log1p": pred_arma_1step_log,
        "sarima_1step_log1p": pred_sarima_1step_log,
    })

    return {
        "series_raw": series_raw,
        "series_log": series_log,
        "decomposition": decomp,
        "adf_stat": round(float(adf_stat), 4),
        "adf_pvalue": round(float(adf_pval), 6),
        "adf_critical_5pct": round(float(adf_crit["5%"]), 4),
        "acf": acf_vals,
        "pacf": pacf_vals,
        "best_arma_order": best_order,
        "best_arma_aic": round(best_aic, 2),
        "order_grid": pd.DataFrame(order_grid).sort_values("aic").reset_index(drop=True),
        "metrics_df": metrics_df,
        "forecast_df": forecast_df,
        "monthly_priors": monthly_priors,
    }


# =============================================================================
# Top-3 Physics Baseline Scenarios on NOAA GDP Drifters
# =============================================================================

def _basin_climatological_current(lat: float, lon: float) -> Tuple[float, float]:
    """Analytical Western Atlantic / Caribbean / Loop Current / Gulf Stream background velocity (m/s)."""
    # Florida Straits & Gulf Stream core
    if 23.5 <= lat <= 28.0 and -82.5 <= lon <= -79.0:
        return 0.35, 0.85
    if 28.0 < lat <= 35.0 and -81.0 <= lon <= -73.0:
        return 0.55, 0.65
    # Western & Central Caribbean Current (westward/northwestward flow toward Yucatan)
    if 10.0 <= lat <= 21.5 and -88.0 <= lon <= -62.0:
        return -0.35, 0.12
    # Gulf of Mexico Loop Current / westward drift
    if lat >= 21.5 and lon < -82.5:
        return -0.10, 0.08
    # Antilles Current / Subtropical Gyre return flow
    return -0.12, 0.06


def _simulate_single_drifter_top3(
    lat: float,
    lon: float,
    u0: float,
    v0: float,
    du_prev: float,
    dv_prev: float,
    is_undrogued: int,
    month: int,
    active_cyclone_wind_ms: float,
    duration_hours: float,
    current_grid: Optional[OceanCurrentGrid] = None,
) -> Dict[str, float]:
    """Run 3 distinct causal physical drift hypotheses over `duration_hours` (24h) using repo physics.

    Uses `coriolis_parameter` & `compute_ekman_surface_velocity` (current.py) plus
    `compute_stokes_drift_vector` (stokes.py) across 3 physical forcing hypotheses:
      1. s1 (Damped Persistence + Ekman/Stokes Surface Slip): Initial velocity with 48h decorrelation
         + trade-wind Ekman + wave Stokes drift (scaled by undrogued vs 15m drogued state).
      2. s2 (Climatological Basin Current + Ekman + Stokes): NOAA AOML 0.25-deg monthly surface
         velocity climatology (falling back to analytical Caribbean gyre when grid is absent)
         + Ekman & Stokes surface transport.
      3. s3 (Coriolis Inertial-Shear + Basin Relaxation): Ageostrophic velocity anomaly rotated
         clockwise under Northern Hemisphere Coriolis frequency f = 2*Omega*sin(lat) + damped
         antecedent 6h acceleration + storm perturbation if an IBTrACS cyclone is within 600 km.
    """
    dt_s = duration_hours * 3600.0
    n_steps = 8  # 3-hour integration substeps
    sub_dt = dt_s / n_steps

    # Seasonal Caribbean / W-Atlantic background trade wind (m/s, ENE trades below 26N, lighter westerlies north)
    if lat < 26.0:
        base_wind = 7.5 + 1.5 * math.cos(2.0 * math.pi * (month - 1) / 12.0)
        w_u, w_v = -0.92 * base_wind, -0.35 * base_wind
    else:
        base_wind = 6.0
        w_u, w_v = -0.35 * base_wind, 0.25 * base_wind

    if active_cyclone_wind_ms > 10.0:
        boost = min(20.0, 0.35 * active_cyclone_wind_ms)
        w_u *= 1.0 + boost / 10.0
        w_v *= 1.0 + boost / 10.0

    w_spd = math.hypot(w_u, w_v)
    w_dir_to_deg = (math.degrees(math.atan2(w_u, w_v)) + 360.0) % 360.0

    # Real Ekman surface velocity (Wu 1982 drag + 45 deg NH deflection) & Pierson-Moskowitz Stokes drift
    u_ek, v_ek = compute_ekman_surface_velocity(w_u, w_v, latitude_deg=lat)
    hs = max(0.1, min(8.0, 0.0246 * (w_spd**2)))
    tp = max(2.5, min(14.0, 0.785 * w_spd))
    u_stokes, v_stokes = compute_stokes_drift_vector(hs, tp, w_dir_to_deg, direction_convention="to")

    # Undrogued surface buoy feels stronger windage/Ekman/Stokes than 15m drogued buoy
    slip_scale = 0.50 if is_undrogued else 0.12
    u_wind_slip = slip_scale * (u_ek + u_stokes)
    v_wind_slip = slip_scale * (v_ek + v_stokes)

    # Scenario 1: Damped persistence (tau = 48h) + Ekman/Stokes surface slip
    tau_s = 48.0 * 3600.0
    decay_integral = tau_s * (1.0 - math.exp(-dt_s / tau_s))
    s1_dx = u0 * decay_integral + u_wind_slip * dt_s
    s1_dy = v0 * decay_integral + v_wind_slip * dt_s

    # Scenario 2: Climatological basin current (NOAA AOML grid or analytical fallback) + Ekman + Stokes
    cur_lat, cur_lon = lat, lon
    s2_dx, s2_dy = 0.0, 0.0
    for _ in range(n_steps):
        if current_grid is not None:
            u_c, v_c = current_grid.sample_velocity_bilinear(
                cur_lat,
                cur_lon,
                month=month,
                fallback=_basin_climatological_current(cur_lat, cur_lon),
            )
        else:
            u_c, v_c = _basin_climatological_current(cur_lat, cur_lon)
        step_dx = (u_c + u_wind_slip) * sub_dt
        step_dy = (v_c + v_wind_slip) * sub_dt
        s2_dx += step_dx
        s2_dy += step_dy
        cur_lat += step_dy / 111139.0
        cur_lon += step_dx / max(1000.0, 111139.0 * math.cos(math.radians(cur_lat)))

    # Scenario 3: Coriolis-rotated velocity persistence + damped antecedent 6h acceleration + Ekman/Stokes
    f_cor = coriolis_parameter(lat)
    s3_dx, s3_dy = 0.0, 0.0
    for step in range(n_steps):
        t_mid = (step + 0.5) * sub_dt
        damp = math.exp(-t_mid / (42.0 * 3600.0))
        # Subtle Coriolis inertial turning of ageostrophic fraction (~12% of f*t) clockwise in NH
        theta = 0.12 * f_cor * t_mid
        u_rot = damp * (u0 * math.cos(theta) + v0 * math.sin(theta))
        v_rot = damp * (-u0 * math.sin(theta) + v0 * math.cos(theta))
        shear_damp = math.exp(-t_mid / (10.0 * 3600.0))
        u_step = u_rot + 0.35 * shear_damp * du_prev + u_wind_slip
        v_step = v_rot + 0.35 * shear_damp * dv_prev + v_wind_slip
        s3_dx += u_step * sub_dt
        s3_dy += v_step * sub_dt

    # Equal-weight Top-3 physics ensemble mean & epistemic spread across the 3 scenarios
    dxs = (s1_dx, s2_dx, s3_dx)
    dys = (s1_dy, s2_dy, s3_dy)
    ens_dx = sum(dxs) / 3.0
    ens_dy = sum(dys) / 3.0
    spread_m = math.sqrt(float(np.var(dxs) + np.var(dys)))

    return {
        "phys_s1_dx_m": round(s1_dx, 2),
        "phys_s1_dy_m": round(s1_dy, 2),
        "phys_s2_dx_m": round(s2_dx, 2),
        "phys_s2_dy_m": round(s2_dy, 2),
        "phys_s3_dx_m": round(s3_dx, 2),
        "phys_s3_dy_m": round(s3_dy, 2),
        "phys_ens_dx_m": round(ens_dx, 2),
        "phys_ens_dy_m": round(ens_dy, 2),
        "phys_epistemic_spread_m": round(spread_m, 2),
        "phys_s1_dist_km": round(math.hypot(s1_dx, s1_dy) / 1000.0, 3),
        "phys_s2_dist_km": round(math.hypot(s2_dx, s2_dy) / 1000.0, 3),
        "phys_s3_dist_km": round(math.hypot(s3_dx, s3_dy) / 1000.0, 3),
    }


def run_physics_baseline_scenarios(
    drift_df: pd.DataFrame,
    current_grid: Optional[OceanCurrentGrid] = None,
    use_real_currents: bool = True,
) -> pd.DataFrame:
    """Run Top-3 causal physics baseline simulations across NOAA GDP 24h drift pairs."""
    resolved_grid = current_grid
    if resolved_grid is None and use_real_currents:
        curr_path = resolve_data_path(DEFAULT_CURRENTS_PATH)
        if curr_path.exists():
            resolved_grid = load_ocean_currents(curr_path)

    rows: List[Dict[str, float]] = []
    for rec in drift_df.itertuples(index=False):
        rows.append(
            _simulate_single_drifter_top3(
                lat=float(rec.start_lat),
                lon=float(rec.start_lon),
                u0=float(rec.start_u_ms),
                v0=float(rec.start_v_ms),
                du_prev=float(rec.prev_6h_du_ms),
                dv_prev=float(rec.prev_6h_dv_ms),
                is_undrogued=int(rec.is_undrogued),
                month=int(rec.month),
                active_cyclone_wind_ms=float(rec.active_cyclone_wind_ms),
                duration_hours=float(rec.duration_hours),
                current_grid=resolved_grid,
            )
        )
    phys_df = pd.DataFrame(rows, index=drift_df.index)
    out = pd.concat([drift_df.copy(), phys_df], axis=1)
    # Primary physics baseline = Scenario 1 (damped persistence + leeway/Stokes)
    out["phys_base_dx_m"] = out["phys_s1_dx_m"]
    out["phys_base_dy_m"] = out["phys_s1_dy_m"]
    out["resid_dx_m"] = out["true_dx_m"] - out["phys_base_dx_m"]
    out["resid_dy_m"] = out["true_dy_m"] - out["phys_base_dy_m"]
    return out


# =============================================================================
# Unified Residual Error Models & Ablation Evaluation
# =============================================================================

DRIFT_ML_NUM_COLS = [
    "start_lat",
    "start_lon",
    "start_u_ms",
    "start_v_ms",
    "start_speed_ms",
    "prev_6h_du_ms",
    "prev_6h_dv_ms",
    "start_sst_c",
    "season_sin",
    "season_cos",
    "is_undrogued",
    "etopo_depth_m",
    "seafloor_slope_deg",
    "dist_to_coast_km",
    "ibtracs_annual_storm_rate",
    "active_cyclone_600km",
    "active_cyclone_wind_ms",
]

DRIFT_HYBRID_EXTRA_NUM_COLS = [
    "phys_s1_dx_m",
    "phys_s1_dy_m",
    "phys_s2_dx_m",
    "phys_s2_dy_m",
    "phys_s3_dx_m",
    "phys_s3_dy_m",
    "phys_epistemic_spread_m",
]

DRIFT_CAT_COLS = ["region_subbasin"]


def _build_drift_preprocessor(num_cols: Sequence[str], cat_cols: Sequence[str], poly_degree: int = 2) -> ColumnTransformer:
    """Build leak-free ColumnTransformer with median imputation, StandardScaler, optional PolynomialFeatures & OHE."""
    num_steps: List[Tuple[str, Any]] = [
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ]
    if poly_degree > 1:
        num_steps.append(("poly", PolynomialFeatures(degree=poly_degree, include_bias=False)))
    cat_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    return ColumnTransformer([
        ("num", Pipeline(num_steps), list(num_cols)),
        ("cat", cat_pipe, list(cat_cols)),
    ])


def _drift_metrics_row(variant: str, y_true_m: np.ndarray, y_pred_m: np.ndarray) -> Dict[str, Any]:
    """Compute Euclidean position error (km), quantiles, RMSE, and R² on held-out trajectories."""
    err_m = np.hypot(y_true_m[:, 0] - y_pred_m[:, 0], y_true_m[:, 1] - y_pred_m[:, 1])
    err_km = err_m / 1000.0
    rmse_km = float(math.sqrt(np.mean(err_km**2)))
    r2_dx = float(r2_score(y_true_m[:, 0], y_pred_m[:, 0]))
    r2_dy = float(r2_score(y_true_m[:, 1], y_pred_m[:, 1]))
    return {
        "model_variant": variant,
        "mean_error_km": round(float(np.mean(err_km)), 3),
        "median_error_km": round(float(np.median(err_km)), 3),
        "p80_error_km": round(float(np.percentile(err_km, 80)), 3),
        "p95_error_km": round(float(np.percentile(err_km, 95)), 3),
        "rmse_km": round(rmse_km, 3),
        "r2_mean": round(0.5 * (r2_dx + r2_dy), 4),
    }


def run_drift_residual_ablation(
    baseline_df: pd.DataFrame,
    n_splits: int = 5,
) -> Dict[str, Any]:
    """Train and cross-validate drift residual models on unseen NOAA GDP drifters (GroupKFold by drifter_id).

    Returns the ablation table (Naive vs. Physics-Only vs. ML-Only vs. Hybrid Residual ML),
    selected GridSearchCV hyperparameters, and per-drifter holdout predictions.
    """
    train_df = baseline_df[baseline_df["partition"] == "train"].reset_index(drop=True)
    test_df = baseline_df[baseline_df["partition"] == "test"].reset_index(drop=True)

    y_train = train_df[["true_dx_m", "true_dy_m"]].to_numpy(dtype=np.float64)
    y_test = test_df[["true_dx_m", "true_dy_m"]].to_numpy(dtype=np.float64)

    phys_train = train_df[["phys_base_dx_m", "phys_base_dy_m"]].to_numpy(dtype=np.float64)
    phys_test = test_df[["phys_base_dx_m", "phys_base_dy_m"]].to_numpy(dtype=np.float64)
    r_train = y_train - phys_train

    groups_train = train_df["drifter_id"].to_numpy()
    n_groups = int(len(np.unique(groups_train)))
    cv = GroupKFold(n_splits=min(n_splits, max(2, n_groups)))

    # 1. Naive Baseline: zero drift (object stays at LKP)
    pred_naive = np.zeros_like(y_test)

    # 2. Pure Physics Baselines (Scenario 1, Scenario 2, Scenario 3, and Top-3 Equal-Weight Ensemble)
    pred_phys_s1 = test_df[["phys_s1_dx_m", "phys_s1_dy_m"]].to_numpy(dtype=np.float64)
    pred_phys_s2 = test_df[["phys_s2_dx_m", "phys_s2_dy_m"]].to_numpy(dtype=np.float64)
    pred_phys_s3 = test_df[["phys_s3_dx_m", "phys_s3_dy_m"]].to_numpy(dtype=np.float64)
    pred_phys_ens = test_df[["phys_ens_dx_m", "phys_ens_dy_m"]].to_numpy(dtype=np.float64)

    # 3. ML-Only (Direct Regularized Polynomial Ridge without physics baseline features)
    ml_pipe = Pipeline([
        ("prep", _build_drift_preprocessor(DRIFT_ML_NUM_COLS, DRIFT_CAT_COLS, poly_degree=2)),
        ("reg", Ridge()),
    ])
    ml_grid = GridSearchCV(
        ml_pipe,
        param_grid={
            "prep__num__poly__degree": [1, 2],
            "reg__alpha": [1.0, 10.0, 100.0, 500.0, 2000.0],
        },
        cv=cv,
        scoring="neg_root_mean_squared_error",
        n_jobs=-1,
    )
    ml_grid.fit(train_df[DRIFT_ML_NUM_COLS + DRIFT_CAT_COLS], y_train, groups=groups_train)
    pred_ml_only = ml_grid.predict(test_df[DRIFT_ML_NUM_COLS + DRIFT_CAT_COLS])

    # 4A. Hybrid Physics + Residual Ridge (Unified Feature Vector: env + spatial + ALL Top-3 physics outputs)
    hyb_cols = DRIFT_ML_NUM_COLS + DRIFT_HYBRID_EXTRA_NUM_COLS
    hyb_ridge_pipe = Pipeline([
        ("prep", _build_drift_preprocessor(hyb_cols, DRIFT_CAT_COLS, poly_degree=2)),
        ("reg", Ridge()),
    ])
    hyb_ridge_grid = GridSearchCV(
        hyb_ridge_pipe,
        param_grid={
            "prep__num__poly__degree": [1, 2],
            "reg__alpha": [1.0, 10.0, 100.0, 500.0, 2000.0, 5000.0],
        },
        cv=cv,
        scoring="neg_root_mean_squared_error",
        n_jobs=-1,
    )
    hyb_ridge_grid.fit(train_df[hyb_cols + DRIFT_CAT_COLS], r_train, groups=groups_train)
    pred_hyb_ridge = phys_test + hyb_ridge_grid.predict(test_df[hyb_cols + DRIFT_CAT_COLS])

    # 4B. Hybrid Physics + Residual LASSO (L1 feature sparsity)
    hyb_lasso_pipe = Pipeline([
        ("prep", _build_drift_preprocessor(hyb_cols, DRIFT_CAT_COLS, poly_degree=1)),
        ("reg", MultiOutputRegressor(Lasso(max_iter=20000))),
    ])
    hyb_lasso_grid = GridSearchCV(
        hyb_lasso_pipe,
        param_grid={"reg__estimator__alpha": [50.0, 150.0, 400.0, 1000.0]},
        cv=cv,
        scoring="neg_root_mean_squared_error",
        n_jobs=-1,
    )
    hyb_lasso_grid.fit(train_df[hyb_cols + DRIFT_CAT_COLS], r_train, groups=groups_train)
    pred_hyb_lasso = phys_test + hyb_lasso_grid.predict(test_df[hyb_cols + DRIFT_CAT_COLS])

    # 4C. Hybrid Physics + Residual Huber (Outlier-robust loss for cyclone/eddy anomalies)
    hyb_huber_pipe = Pipeline([
        ("prep", _build_drift_preprocessor(hyb_cols, DRIFT_CAT_COLS, poly_degree=1)),
        ("reg", MultiOutputRegressor(HuberRegressor(max_iter=500))),
    ])
    hyb_huber_grid = GridSearchCV(
        hyb_huber_pipe,
        param_grid={"reg__estimator__alpha": [1.0, 10.0, 100.0, 500.0]},
        cv=cv,
        scoring="neg_root_mean_squared_error",
        n_jobs=-1,
    )
    hyb_huber_grid.fit(train_df[hyb_cols + DRIFT_CAT_COLS], r_train, groups=groups_train)
    pred_hyb_huber = phys_test + hyb_huber_grid.predict(test_df[hyb_cols + DRIFT_CAT_COLS])

    ablation_df = pd.DataFrame([
        _drift_metrics_row("Naive Baseline (Zero-Drift LKP)", y_test, pred_naive),
        _drift_metrics_row("Physics-Only (Climatological Currents)", y_test, pred_phys_s2),
        _drift_metrics_row("Physics-Only (Coriolis Inertial)", y_test, pred_phys_s3),
        _drift_metrics_row("Physics-Only (Top-3 Equal Mean)", y_test, pred_phys_ens),
        _drift_metrics_row("Physics-Only (S1 Damped Persistence+Leeway)", y_test, pred_phys_s1),
        _drift_metrics_row("ML-Only (Direct Poly-Ridge, No Physics)", y_test, pred_ml_only),
        _drift_metrics_row("Hybrid (Physics + Residual LASSO)", y_test, pred_hyb_lasso),
        _drift_metrics_row("Hybrid (Physics + Residual Huber)", y_test, pred_hyb_huber),
        _drift_metrics_row("Hybrid (Physics + Residual Poly-Ridge)", y_test, pred_hyb_ridge),
    ])

    # Extract top LASSO non-zero feature weights for dx residual interpretability
    lasso_prep = hyb_lasso_grid.best_estimator_.named_steps["prep"]
    feat_names = lasso_prep.get_feature_names_out()
    coef_dx = hyb_lasso_grid.best_estimator_.named_steps["reg"].estimators_[0].coef_
    coef_dy = hyb_lasso_grid.best_estimator_.named_steps["reg"].estimators_[1].coef_
    lasso_imp = (
        pd.DataFrame({
            "feature": feat_names,
            "coef_dx_m": np.round(coef_dx, 2),
            "coef_dy_m": np.round(coef_dy, 2),
            "abs_magnitude": np.round(np.hypot(coef_dx, coef_dy), 2),
        })
        .sort_values("abs_magnitude", ascending=False)
        .reset_index(drop=True)
    )

    test_eval = test_df[["drifter_id", "region_subbasin", "is_undrogued", "active_cyclone_600km", "true_dx_m", "true_dy_m"]].copy()
    test_eval["err_phys_s1_km"] = np.hypot(y_test[:, 0] - pred_phys_s1[:, 0], y_test[:, 1] - pred_phys_s1[:, 1]) / 1000.0
    test_eval["err_ml_only_km"] = np.hypot(y_test[:, 0] - pred_ml_only[:, 0], y_test[:, 1] - pred_ml_only[:, 1]) / 1000.0
    test_eval["err_hybrid_ridge_km"] = np.hypot(y_test[:, 0] - pred_hyb_ridge[:, 0], y_test[:, 1] - pred_hyb_ridge[:, 1]) / 1000.0
    test_eval["err_hybrid_huber_km"] = np.hypot(y_test[:, 0] - pred_hyb_huber[:, 0], y_test[:, 1] - pred_hyb_huber[:, 1]) / 1000.0

    return {
        "ablation_df": ablation_df,
        "ml_only_best_params": ml_grid.best_params_,
        "hybrid_ridge_best_params": hyb_ridge_grid.best_params_,
        "hybrid_lasso_best_params": hyb_lasso_grid.best_params_,
        "hybrid_huber_best_params": hyb_huber_grid.best_params_,
        "lasso_feature_importance": lasso_imp,
        "test_predictions_df": test_eval,
        "train_rows": len(train_df),
        "test_rows": len(test_df),
        "train_drifters": int(train_df["drifter_id"].nunique()),
        "test_drifters": int(test_df["drifter_id"].nunique()),
    }


# =============================================================================
# Shipwreck Sounded-Depth Residual Model (1,102 Sounded Wrecks)
# =============================================================================

class RegimeClusterFeatureAdder(BaseEstimator, TransformerMixin):
    """Transformer fitting PCA and KMeans strictly inside CV folds on geophysical inputs only.

    Appends top PCA scores and continuous KMeans centroid distances computed solely from
    input geophysical features (excluding target variables) to prevent fold leakage.
    """

    def __init__(self, n_clusters: int = 5, n_pca: int = 3, random_state: int = 42):
        self.n_clusters = n_clusters
        self.n_pca = n_pca
        self.random_state = random_state

    def fit(self, X: np.ndarray, y: Optional[np.ndarray] = None) -> "RegimeClusterFeatureAdder":
        arr = np.asarray(X, dtype=np.float64)
        self.pca_ = PCA(n_components=min(self.n_pca, arr.shape[1]), random_state=self.random_state)
        z = self.pca_.fit_transform(arr)
        self.kmeans_ = KMeans(n_clusters=self.n_clusters, n_init=10, random_state=self.random_state)
        self.kmeans_.fit(z)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        arr = np.asarray(X, dtype=np.float64)
        z = self.pca_.transform(arr)
        dists = self.kmeans_.transform(z)
        return np.hstack([arr, z, dists])


def run_shipwreck_depth_residual_ablation(
    wrecks_df: pd.DataFrame,
    n_splits: int = 5,
) -> Dict[str, Any]:
    """Predict real hydrographically sounded wreck depth (log1p meters) via ETOPO1 residual ML.

    Uses strictly the directly sounded/archival subset (`reported_depth_m` not null). All scaling,
    PCA, and KMeans regime features are fit strictly inside CV folds using ONLY geophysical inputs
    (never `reported_depth_m` or `effective_depth_m`), eliminating target and fold leakage.
    """
    df = wrecks_df[wrecks_df["reported_depth_m"].notna()].copy()
    df["y_log"] = np.log1p(np.clip(df["reported_depth_m"].astype(float), 0.0, None))
    df["etopo_log"] = np.log1p(np.clip(df["etopo_depth_m"].astype(float), 0.0, None))
    df["log_slope"] = np.log1p(np.clip(df["seafloor_slope_deg"].astype(float), 0.0, None))
    df["log_coast_km"] = np.log1p(np.clip(df["dist_to_coast_km"].astype(float), 0.0, None))
    df["resid_log"] = df["y_log"] - df["etopo_log"]
    df["noaa_wreck_category"] = df["noaa_wreck_category"].fillna("unknown")

    train_df = df[df["partition"] == "train"].reset_index(drop=True)
    test_df = df[df["partition"] == "test"].reset_index(drop=True)

    y_train_log = train_df["y_log"].to_numpy(dtype=np.float64)
    y_test_log = test_df["y_log"].to_numpy(dtype=np.float64)
    y_test_m = test_df["reported_depth_m"].to_numpy(dtype=np.float64)
    etopo_test_log = test_df["etopo_log"].to_numpy(dtype=np.float64)
    r_train_log = train_df["resid_log"].to_numpy(dtype=np.float64)

    ml_only_num = [
        "wreck_lat",
        "wreck_lon",
        "log_slope",
        "log_coast_km",
        "ibtracs_annual_storm_rate",
        "ibtracs_site_max_wind_ms",
    ]
    hybrid_num = ["etopo_log"] + ml_only_num
    # Strictly geophysical & basin predictors (excluding `noaa_wreck_category`, which NOAA
    # assigns directly from sounded depth <= 20 m, preventing hydrographic target leakage).
    cat_cols = ["region_subbasin"]
    # Spatial block cross-validation (1-deg lat/lon cells) to prevent co-located harbor leakage
    spatial_blocks = (
        np.floor(train_df["wreck_lat"].to_numpy(dtype=np.float64)).astype(int) * 1000
        + np.floor(train_df["wreck_lon"].to_numpy(dtype=np.float64)).astype(int)
    )
    n_unique_blocks = int(len(np.unique(spatial_blocks)))
    if n_unique_blocks >= 2:
        cv = GroupKFold(n_splits=min(n_splits, n_unique_blocks))
        cv_fit_kwargs: Dict[str, Any] = {"groups": spatial_blocks}
    else:
        cv = KFold(n_splits=min(n_splits, max(2, len(train_df))), shuffle=True, random_state=42)
        cv_fit_kwargs = {}

    # 1. Naive Baseline
    pred_naive_log = np.full_like(y_test_log, float(np.median(y_train_log)))

    # 2. ETOPO1-Only Geophysical Baseline
    pred_etopo_log = etopo_test_log

    # 3. ML-Only (Direct Poly-Ridge without ETOPO1 baseline)
    ml_pipe = Pipeline([
        ("prep", _build_drift_preprocessor(ml_only_num, cat_cols, poly_degree=2)),
        ("reg", Ridge()),
    ])
    ml_grid = GridSearchCV(
        ml_pipe,
        param_grid={"prep__num__poly__degree": [1, 2], "reg__alpha": [0.1, 1.0, 10.0, 100.0, 500.0]},
        cv=cv,
        scoring="neg_root_mean_squared_error",
        n_jobs=-1,
    )
    ml_grid.fit(train_df[ml_only_num + cat_cols], y_train_log, **cv_fit_kwargs)
    pred_ml_log = ml_grid.predict(test_df[ml_only_num + cat_cols])

    # 4A. Hybrid ETOPO1 + In-Fold Regime PCA/KMeans + Residual Poly-Ridge
    hyb_num_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("regime", RegimeClusterFeatureAdder(n_clusters=5, n_pca=3, random_state=42)),
        ("poly", PolynomialFeatures(degree=2, include_bias=False)),
    ])
    cat_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    hyb_prep = ColumnTransformer([
        ("num", hyb_num_pipe, hybrid_num),
        ("cat", cat_pipe, cat_cols),
    ])
    hyb_ridge_pipe = Pipeline([("prep", hyb_prep), ("reg", Ridge())])
    hyb_ridge_grid = GridSearchCV(
        hyb_ridge_pipe,
        param_grid={"prep__num__poly__degree": [1, 2], "reg__alpha": [0.5, 2.0, 10.0, 50.0, 200.0]},
        cv=cv,
        scoring="neg_root_mean_squared_error",
        n_jobs=-1,
    )
    hyb_ridge_grid.fit(train_df[hybrid_num + cat_cols], r_train_log, **cv_fit_kwargs)
    pred_hyb_ridge_log = etopo_test_log + hyb_ridge_grid.predict(test_df[hybrid_num + cat_cols])

    # 4B. Hybrid ETOPO1 + Residual LASSO (L1 sparsity)
    hyb_lasso_prep = ColumnTransformer([
        (
            "num",
            Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                ("regime", RegimeClusterFeatureAdder(n_clusters=5, n_pca=3, random_state=42)),
            ]),
            hybrid_num,
        ),
        ("cat", cat_pipe, cat_cols),
    ])
    hyb_lasso_pipe = Pipeline([("prep", hyb_lasso_prep), ("reg", Lasso(max_iter=20000, tol=1e-3))])
    hyb_lasso_grid = GridSearchCV(
        hyb_lasso_pipe,
        param_grid={"reg__alpha": [0.001, 0.005, 0.02, 0.05, 0.1]},
        cv=cv,
        scoring="neg_root_mean_squared_error",
        n_jobs=-1,
    )
    hyb_lasso_grid.fit(train_df[hybrid_num + cat_cols], r_train_log, **cv_fit_kwargs)
    pred_hyb_lasso_log = etopo_test_log + hyb_lasso_grid.predict(test_df[hybrid_num + cat_cols])

    max_train_log = float(np.max(y_train_log))

    def _eval_depth(name: str, p_log: np.ndarray) -> Dict[str, Any]:
        p_log_clipped = np.clip(p_log, 0.0, max_train_log)
        p_m = np.expm1(p_log_clipped)
        return {
            "model_variant": name,
            "rmse_log1p": round(float(math.sqrt(mean_squared_error(y_test_log, p_log_clipped))), 4),
            "mae_log1p": round(float(mean_absolute_error(y_test_log, p_log_clipped)), 4),
            "r2_log1p": round(float(r2_score(y_test_log, p_log_clipped)), 4),
            "median_abs_err_m": round(float(np.median(np.abs(y_test_m - p_m))), 2),
            "mae_m": round(float(mean_absolute_error(y_test_m, p_m)), 2),
        }

    ablation_df = pd.DataFrame([
        _eval_depth("Naive Baseline (Train Median Depth)", pred_naive_log),
        _eval_depth("Geophysical Baseline (ETOPO1 Only)", pred_etopo_log),
        _eval_depth("ML-Only (Poly-Ridge without ETOPO1)", pred_ml_log),
        _eval_depth("Hybrid (ETOPO1 + Residual LASSO)", pred_hyb_lasso_log),
        _eval_depth("Hybrid (ETOPO1 + Residual Poly-Ridge)", pred_hyb_ridge_log),
    ])

    return {
        "ablation_df": ablation_df,
        "train_rows": len(train_df),
        "test_rows": len(test_df),
        "hybrid_ridge_best_params": hyb_ridge_grid.best_params_,
        "hybrid_lasso_best_params": hyb_lasso_grid.best_params_,
        "y_test_m": y_test_m,
        "pred_etopo_m": np.expm1(np.clip(pred_etopo_log, 0.0, max_train_log)),
        "pred_hybrid_m": np.expm1(np.clip(pred_hyb_ridge_log, 0.0, max_train_log)),
    }
