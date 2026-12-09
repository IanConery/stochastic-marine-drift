"""Unit and integration tests for real-bathymetry, real-IBTrACS bi-directional shipwreck search."""

from pathlib import Path
import numpy as np
import pytest

from src.models.bidirectional_search import (
    compute_kde_joint_closure,
    resolve_historical_cyclone,
    run_pinn_ode_reverse_check,
)
from src.models.forward_drift import EnvironmentalConditions
from src.models.validation import (
    EXPANDED_HISTORICAL_BENCHMARKS,
    MISSING_HISTORICAL_WRECKS,
    HistoricalBenchmarkRunner,
)
from src.modules.data_loaders import DEFAULT_ETOPO_PATH, DEFAULT_IBTRACS_PATH
from src.profiles.presets import SPANISH_GALLEON_1620


def test_kde_joint_closure_overlap_and_disjoint_honesty():
    """Verify KDE closure narrows search area on overlapping clouds and never fakes SAR when disjoint."""
    rng = np.random.default_rng(42)
    f_lat = rng.normal(24.50, 0.08, 120)
    f_lon = rng.normal(-82.25, 0.08, 120)
    b_lat = rng.normal(24.53, 0.07, 120)
    b_lon = rng.normal(-82.23, 0.07, 120)

    ov = compute_kde_joint_closure(f_lat, f_lon, b_lat, b_lon, true_lat=24.52, true_lon=-82.24)
    assert ov.has_overlap is True
    assert ov.area_95_km2 < ov.forward_area_95_km2
    assert ov.closure_sar_vs_forward_pct > 0.0
    assert ov.contained_in_95 is True

    # Completely disjoint backward cloud (>5 degrees away) must honestly report no overlap & 0% closure SAR
    dis = compute_kde_joint_closure(f_lat, f_lon, f_lat + 6.0, f_lon + 6.0)
    assert dis.has_overlap is False
    assert dis.closure_sar_vs_forward_pct == 0.0


def test_pinn_ode_reverse_check():
    """Verify continuous PINN-ODE reverse trajectory runs with finite NS & speed constraint losses."""
    env = EnvironmentalConditions(u10_wind_m_s=-10.0, v10_wind_m_s=12.0, wave_height_hs_m=5.0, wave_period_tp_s=9.0)
    diag = run_pinn_ode_reverse_check(
        profile=SPANISH_GALLEON_1620,
        start_lat=24.64,
        start_lon=-82.27,
        end_lat=24.53,
        end_lon=-82.25,
        duration_hours=3.0,
        env=env,
        steps=8,
        train_iters=6,
    )
    assert diag["loss_ns"] >= 0.0
    assert diag["loss_speed"] >= 0.0
    assert diag["max_reverse_speed_kt"] <= 8.0


@pytest.mark.skipif(
    not (Path(DEFAULT_ETOPO_PATH).exists() and Path(DEFAULT_IBTRACS_PATH).exists()),
    reason="Local NOAA ETOPO1 and IBTrACS datasets not downloaded",
)
def test_real_ibtracs_resolution_and_genuine_seafloor_termination():
    """Verify post-1851 targets load real IBTrACS cyclones and particles genuinely ground or founder."""
    storm, src = resolve_historical_cyclone(2015, 23.7928, -73.8778, loss_date_iso="2015-10-01 09:00")
    assert storm is not None
    assert "JOAQUIN" in src
    assert storm.v_max_m_s > 50.0

    runner = HistoricalBenchmarkRunner(num_particles=40, dt_seconds=300.0, use_real_etopo=True, use_real_ibtracs=True, run_pinn_check=False)

    # Shallow reef case must genuinely ground on real ETOPO1
    atocha_res = runner.run_case(EXPANDED_HISTORICAL_BENCHMARKS["atocha"], rng_seed=42)
    assert atocha_res.bidirectional is not None
    assert atocha_res.bidirectional.bathymetry_source_label == "noaa_etopo1"
    assert atocha_res.bidirectional.grounded_count > 0
    assert atocha_res.bidirectional.kde_closure is not None
    assert atocha_res.bidirectional.kde_closure.has_overlap is True

    # Deep abyssal case (SS El Faro) must genuinely founder and run 3D descent through >4000 m
    elfaro_res = runner.run_case(EXPANDED_HISTORICAL_BENCHMARKS["el_faro"], rng_seed=42)
    assert elfaro_res.bidirectional is not None
    assert "JOAQUIN" in elfaro_res.bidirectional.storm_source
    assert elfaro_res.bidirectional.foundered_count > 0
    assert elfaro_res.bidirectional.mean_predicted_depth_m > 4000.0


@pytest.mark.skipif(
    not (Path(DEFAULT_ETOPO_PATH).exists() and Path(DEFAULT_IBTRACS_PATH).exists()),
    reason="Local NOAA ETOPO1 and IBTrACS datasets not downloaded",
)
def test_expanded_cohort_and_missing_wrecks_end_to_end():
    """Verify expanded 10-wreck cohort KPIs and 3 missing-wreck search projections & GeoJSON export."""
    runner = HistoricalBenchmarkRunner(num_particles=40, dt_seconds=300.0, use_real_etopo=True, use_real_ibtracs=True, run_pinn_check=False)

    exp = runner.run_expanded(rng_seed=42, run_forensic_roundtrip=False)
    assert len(exp) == 10
    report = runner.generate_suite_report(exp)
    assert report["containment_rate_95_pct"] >= 90.0
    assert report["mean_search_area_reduction_pct"] >= 85.0
    assert report["mean_seafloor_termination_pct"] >= 70.0

    missing = runner.run_missing_wrecks(rng_seed=42)
    assert len(missing) == len(MISSING_HISTORICAL_WRECKS) == 3
    msq = missing["marine_sulphur_queen_1963"]
    assert msq.bidirectional is not None
    assert msq.bidirectional.kde_closure is not None
    assert msq.bidirectional.kde_closure.has_overlap is True
    assert msq.metrics.search_area_reduction_pct >= 80.0

    gj = runner.to_geojson(missing)
    assert gj["type"] == "FeatureCollection"
    ftypes = {f["properties"]["feature_type"] for f in gj["features"]}
    assert "search_contour_95_polygon" in ftypes
    assert "predicted_map_centroid" in ftypes
