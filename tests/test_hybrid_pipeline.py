"""Unit and integration tests for spatial clustering, cyclone time-series, and residual ML pipelines."""

import numpy as np
import pandas as pd
import pytest

from src.models.hybrid_pipeline import (
    RegimeClusterFeatureAdder,
    fit_casualty_regimes_pca_kmeans,
    fit_spatial_corridors_dbscan,
    run_ibtracs_time_series_forecast,
    run_shipwreck_depth_residual_ablation,
    run_physics_baseline_scenarios,
    run_drift_residual_ablation,
)
from src.modules.data_loaders import resolve_data_path


def _make_synthetic_wrecks(n: int = 120, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    half = n // 2
    # Two clear spatial clusters + depth regimes
    lats = np.concatenate([rng.normal(24.5, 0.08, half), rng.normal(29.0, 0.08, n - half)])
    lons = np.concatenate([rng.normal(-81.5, 0.08, half), rng.normal(-90.0, 0.08, n - half)])
    etopo_d = np.concatenate([rng.uniform(3.0, 15.0, half), rng.uniform(40.0, 200.0, n - half)])
    rep_d = etopo_d * rng.uniform(0.85, 1.15, n)
    return pd.DataFrame({
        "wreck_lat": lats,
        "wreck_lon": lons,
        "etopo_depth_m": etopo_d,
        "reported_depth_m": rep_d,
        "effective_depth_m": rep_d,
        "seafloor_slope_deg": rng.uniform(0.02, 2.0, n),
        "dist_to_coast_km": np.concatenate([rng.uniform(1.0, 5.0, half), rng.uniform(20.0, 80.0, n - half)]),
        "ibtracs_storms_150km": rng.integers(40, 160, n),
        "ibtracs_annual_storm_rate": rng.uniform(0.25, 0.9, n),
        "ibtracs_site_max_wind_ms": rng.uniform(45.0, 75.0, n),
        "region_subbasin": ["Florida Straits & Keys"] * half + ["Gulf of Mexico"] * (n - half),
        "noaa_wreck_category": rng.choice(["dangerous_wreck", "non_dangerous_wreck"], size=n),
        "partition": ["train"] * int(n * 0.75) + ["test"] * (n - int(n * 0.75)),
    })


def test_dbscan_and_pca_kmeans_synthetic():
    """Verify Haversine DBSCAN finds two spatial corridors and PCA+k-means produces centroid features."""
    df = _make_synthetic_wrecks(120)
    labels, summary = fit_spatial_corridors_dbscan(df, eps_km=25.0, min_samples=10)
    assert len(labels) == 120
    assert (summary["corridor_id"] >= 0).sum() == 2

    reg = fit_casualty_regimes_pca_kmeans(df, n_clusters=3, random_state=42)
    enriched = reg["enriched_df"]
    assert "regime_id" in enriched.columns
    assert "pca_1" in enriched.columns
    assert "dist_regime_0" in enriched.columns
    assert len(reg["regime_profiles"]) == 3
    assert reg["cumulative_variance"][-1] == pytest.approx(1.0, abs=1e-3)


def test_ibtracs_forecast_synthetic():
    """Verify seasonal decomposition, ADF stationarity, and ARMA/SARIMA holdout metrics."""
    rng = np.random.default_rng(7)
    dates = pd.date_range("1980-01-01", "2020-12-01", freq="MS")
    months = dates.month.to_numpy()
    # Strong Aug-Oct seasonality + AR(1) anomaly
    seasonal = np.where((months >= 8) & (months <= 10), 20.0, np.where((months == 7) | (months == 11), 4.0, 0.1))
    eps = rng.normal(0.0, 0.4, len(dates))
    ar = np.zeros(len(dates))
    for i in range(1, len(dates)):
        ar[i] = 0.45 * ar[i - 1] + eps[i]
    ace = np.clip(seasonal * np.exp(ar), 0.0, None)
    monthly = pd.DataFrame({
        "date": dates.strftime("%Y-%m-%d"),
        "year": dates.year,
        "month": months,
        "ace_proxy": ace,
        "storm_count": (ace > 1.0).astype(int),
        "hurricane_count": (ace > 5.0).astype(int),
        "max_wind_ms": np.where(ace > 1.0, 35.0, 0.0),
    })

    res = run_ibtracs_time_series_forecast(
        monthly,
        target_col="ace_proxy",
        start_year=1980,
        train_end_year=2014,
        test_end_year=2020,
    )
    assert res["adf_pvalue"] < 0.05
    assert len(res["metrics_df"]) == 4
    assert len(res["forecast_df"]) == 72  # 6 years * 12 months
    assert len(res["monthly_priors"]) == 12


def test_physics_baseline_and_drift_ablation_synthetic():
    """Verify Top-3 physics scenarios and GroupKFold residual ablation maintain zero buoy overlap."""
    rng = np.random.default_rng(99)
    n = 160
    drifter_ids = [f"B{i // 10:02d}" for i in range(n)]  # 16 buoys, 10 legs each
    u0 = rng.normal(-0.25, 0.2, n)
    v0 = rng.normal(0.15, 0.2, n)
    # True 24h drift correlates strongly with initial velocity + systematic westward bias + noise
    dt = 24.0 * 3600.0
    true_dx = 0.85 * u0 * dt - 2500.0 + rng.normal(0.0, 1500.0, n)
    true_dy = 0.85 * v0 * dt + 1200.0 + rng.normal(0.0, 1500.0, n)

    gdp = pd.DataFrame({
        "drifter_id": drifter_ids,
        "month": rng.integers(1, 13, n),
        "season_sin": rng.uniform(-1, 1, n),
        "season_cos": rng.uniform(-1, 1, n),
        "duration_hours": np.full(n, 24.0),
        "is_undrogued": rng.integers(0, 2, n),
        "start_lat": rng.uniform(14.0, 28.0, n),
        "start_lon": rng.uniform(-88.0, -65.0, n),
        "start_u_ms": u0,
        "start_v_ms": v0,
        "start_speed_ms": np.hypot(u0, v0),
        "prev_6h_du_ms": rng.normal(0.0, 0.05, n),
        "prev_6h_dv_ms": rng.normal(0.0, 0.05, n),
        "start_sst_c": rng.uniform(24.0, 29.5, n),
        "etopo_depth_m": rng.uniform(200.0, 4000.0, n),
        "seafloor_slope_deg": rng.uniform(0.05, 1.5, n),
        "dist_to_coast_km": rng.uniform(20.0, 250.0, n),
        "ibtracs_annual_storm_rate": rng.uniform(0.3, 0.8, n),
        "active_cyclone_600km": np.zeros(n, dtype=int),
        "active_cyclone_wind_ms": np.zeros(n),
        "region_subbasin": rng.choice(["Western & Southern Caribbean", "Gulf of Mexico"], size=n),
        "true_dx_m": true_dx,
        "true_dy_m": true_dy,
        "partition": ["train" if int(d[1:]) < 12 else "test" for d in drifter_ids],
    })

    baseline = run_physics_baseline_scenarios(gdp)
    assert {"phys_s1_dx_m", "phys_s2_dx_m", "phys_s3_dx_m", "phys_epistemic_spread_m"}.issubset(baseline.columns)

    res = run_drift_residual_ablation(baseline, n_splits=4)
    abl = res["ablation_df"].set_index("model_variant")
    assert res["train_drifters"] == 12
    assert res["test_drifters"] == 4
    # Full Hybrid residual model must beat Naive zero-drift and improve over Physics-Only
    naive_err = abl.loc["Naive Baseline (Zero-Drift LKP)", "mean_error_km"]
    phys_err = abl.loc["Physics-Only (S1 Damped Persistence+Leeway)", "mean_error_km"]
    hyb_err = abl.loc["Hybrid (Physics + Residual Poly-Ridge)", "mean_error_km"]
    assert hyb_err < phys_err < naive_err


def test_regime_transformer_and_depth_ablation_synthetic():
    """Verify leak-free in-fold RegimeClusterFeatureAdder and shipwreck depth residual ablation."""
    X = np.random.default_rng(1).normal(size=(40, 6))
    tf = RegimeClusterFeatureAdder(n_clusters=3, n_pca=2, random_state=42)
    out = tf.fit_transform(X)
    assert out.shape == (40, 6 + 2 + 3)

    df = _make_synthetic_wrecks(120)
    res = run_shipwreck_depth_residual_ablation(df, n_splits=3)
    assert len(res["ablation_df"]) == 5
    assert res["train_rows"] == 90
    assert res["test_rows"] == 30


@pytest.mark.skipif(
    not (
        resolve_data_path("data/processed/gdp_drift_pairs.csv").exists()
        and resolve_data_path("data/processed/multi_source_shipwrecks.csv").exists()
    ),
    reason="Real processed datasets not built locally",
)
def test_real_gdp_pairs_integrity():
    """Verify downloaded NOAA GDP 24h drift pairs have zero buoy overlap across train/test splits."""
    gdp = pd.read_csv(resolve_data_path("data/processed/gdp_drift_pairs.csv"))
    assert len(gdp) > 5000
    train_ids = set(gdp.loc[gdp["partition"] == "train", "drifter_id"])
    test_ids = set(gdp.loc[gdp["partition"] == "test", "drifter_id"])
    assert len(train_ids & test_ids) == 0
    assert gdp[["start_lat", "start_lon", "true_dx_m", "true_dy_m", "etopo_depth_m"]].isna().sum().sum() == 0
