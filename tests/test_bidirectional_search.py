"""Unit and integration tests for real-bathymetry, real-IBTrACS bi-directional shipwreck search."""

from pathlib import Path
import numpy as np
import pytest

from src.models.backtrack import ReverseLagrangianBacktracker
from src.models.bidirectional_search import (
    DEFAULT_FOUNDERING_MODEL_PATH,
    compute_kde_joint_closure,
    resolve_historical_cyclone,
    run_pinn_ode_reverse_check,
)
from src.models.drift_residual import DEFAULT_DRIFT_RESIDUAL_PATH, DriftResidualCorrector
from src.models.forward_drift import EnvironmentalConditions, ForwardDriftSimulator
from src.models.validation import (
    EXPANDED_HISTORICAL_BENCHMARKS,
    MISSING_HISTORICAL_WRECKS,
    HistoricalBenchmarkRunner,
)
from src.modules.current import OceanCurrentGrid
from src.modules.data_loaders import DEFAULT_CURRENTS_PATH, DEFAULT_ETOPO_PATH, DEFAULT_IBTRACS_PATH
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

    # Shallow reef case must genuinely ground on real ETOPO1 and use real NOAA AOML currents when present
    atocha_res = runner.run_case(EXPANDED_HISTORICAL_BENCHMARKS["atocha"], rng_seed=42)
    assert atocha_res.bidirectional is not None
    assert atocha_res.bidirectional.bathymetry_source_label in (
        "noaa_etopo1",
        "noaa_etopo2022_30s",
        "noaa_crm_3s+noaa_etopo1",
        "noaa_crm_3s+noaa_etopo2022_30s",
        "noaa_cudem_10m+noaa_etopo1",
        "noaa_cudem_10m+noaa_etopo2022_30s",
    )
    if Path(DEFAULT_CURRENTS_PATH).exists():
        assert atocha_res.bidirectional.current_source_label == "noaa_aoml_gdp_m09"
    if Path(DEFAULT_FOUNDERING_MODEL_PATH).exists():
        assert atocha_res.bidirectional.survival_model_label in ("empirical_logistic_survival", "cox_ph_survival")
    # Historical search disables pelagic GDP buoy residual by default (selectable explicitly for ablation)
    assert atocha_res.bidirectional.drift_residual_label == "none"
    if Path(DEFAULT_DRIFT_RESIDUAL_PATH).exists():
        runner_res = HistoricalBenchmarkRunner(
            num_particles=20, dt_seconds=300.0, use_real_etopo=True, use_real_ibtracs=True, use_drift_residual=True, run_pinn_check=False
        )
        atocha_with_res = runner_res.run_case(EXPANDED_HISTORICAL_BENCHMARKS["atocha"], rng_seed=42)
        assert atocha_with_res.bidirectional is not None
        assert atocha_with_res.bidirectional.drift_residual_label == "gdp_ridge"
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
    assert len(missing) == len(MISSING_HISTORICAL_WRECKS) == 12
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


def test_forward_drift_uses_spatially_varying_current_grid():
    """Verify ForwardDriftSimulator responds to a spatially varying OceanCurrentGrid."""
    lats = np.array([24.0, 25.0, 26.0])
    lons = np.array([-82.0, -81.0, -80.0])
    # Strong northward current (+1.5 m/s) in static 2D grid vs zero scalar current
    grid = OceanCurrentGrid(
        lats=lats,
        lons=lons,
        u_m_s=np.zeros((3, 3)),
        v_m_s=np.full((3, 3), 1.5),
    )
    env_scalar = EnvironmentalConditions(
        u10_wind_m_s=0.0, v10_wind_m_s=0.0, u_ocean_current_m_s=0.0, v_ocean_current_m_s=0.0,
        wave_height_hs_m=0.2, water_depth_m=500.0,
    )
    env_grid = EnvironmentalConditions(
        u10_wind_m_s=0.0, v10_wind_m_s=0.0, u_ocean_current_m_s=0.0, v_ocean_current_m_s=0.0,
        wave_height_hs_m=0.2, water_depth_m=500.0, current_source=grid,
    )
    sim_s = ForwardDriftSimulator(profile=SPANISH_GALLEON_1620, num_particles=10, dt_seconds=600.0, rng_seed=1)
    sim_g = ForwardDriftSimulator(profile=SPANISH_GALLEON_1620, num_particles=10, dt_seconds=600.0, rng_seed=1)
    res_s = sim_s.run(24.5, -81.0, total_hours=4.0, env=env_scalar)
    res_g = sim_g.run(24.5, -81.0, total_hours=4.0, env=env_grid)

    mean_lat_s = float(np.mean([p.lat for p in res_s.particles]))
    mean_lat_g = float(np.mean([p.lat for p in res_g.particles]))
    # 4 hours at 1.5 m/s ≈ 21.6 km ≈ +0.19 deg northward relative to zero-current baseline
    assert mean_lat_g - mean_lat_s > 0.15


def test_drift_residual_corrector_fit_serialization_and_symmetric_coupling(tmp_path: Path):
    """Verify DriftResidualCorrector trains cleanly, serializes via state dict, bounds corrections, and couples forward/backward."""
    import pandas as pd

    rng = np.random.default_rng(7)
    n = 120
    drifter_ids = [f"B{i // 10:02d}" for i in range(n)]
    dt_s = 24.0 * 3600.0
    s2_dx = rng.normal(12000.0, 5000.0, n)
    s2_dy = rng.normal(6000.0, 5000.0, n)
    # Inject a systematic +0.15 m/s eastward residual bias
    true_dx = s2_dx + 0.15 * dt_s + rng.normal(0.0, 1000.0, n)
    true_dy = s2_dy - 0.05 * dt_s + rng.normal(0.0, 1000.0, n)

    gdp = pd.DataFrame({
        "drifter_id": drifter_ids,
        "duration_hours": np.full(n, 24.0),
        "start_lat": rng.uniform(18.0, 28.0, n),
        "start_lon": rng.uniform(-88.0, -70.0, n),
        "season_sin": rng.uniform(-1.0, 1.0, n),
        "season_cos": rng.uniform(-1.0, 1.0, n),
        "is_undrogued": rng.integers(0, 2, n),
        "etopo_depth_m": rng.uniform(100.0, 3000.0, n),
        "seafloor_slope_deg": rng.uniform(0.05, 1.0, n),
        "dist_to_coast_km": rng.uniform(15.0, 200.0, n),
        "active_cyclone_wind_ms": np.zeros(n),
        "phys_s2_dx_m": s2_dx,
        "phys_s2_dy_m": s2_dy,
        "true_dx_m": true_dx,
        "true_dy_m": true_dy,
        "partition": ["train" if int(d[1:]) < 9 else "test" for d in drifter_ids],
    })

    model = DriftResidualCorrector(backend="ridge", max_correction_m_s=0.25).fit(gdp, n_splits=3)
    assert model.is_fitted
    assert model.metrics["holdout_corrected_mean_err_km"] < model.metrics["holdout_s2_mean_err_km"]

    out_pkl = tmp_path / "resid.pkl"
    model.save(out_pkl)
    reloaded = DriftResidualCorrector.load(out_pkl)
    du1, dv1 = model.predict_velocity_correction(24.5, -81.0, 9, 0.2, 0.1)
    du2, dv2 = reloaded.predict_velocity_correction(24.5, -81.0, 9, 0.2, 0.1)
    assert du1 == pytest.approx(du2, abs=1e-10)
    assert dv1 == pytest.approx(dv2, abs=1e-10)
    assert np.hypot(du1, dv1) <= 0.25 + 1e-9
    assert du1 > 0.05  # Learned positive eastward bias

    # Verify symmetric forward (+du) and backward (-du) effect
    env_no = EnvironmentalConditions(u10_wind_m_s=0.0, v10_wind_m_s=0.0, u_ocean_current_m_s=0.0, v_ocean_current_m_s=0.0, wave_height_hs_m=0.1, water_depth_m=500.0)
    env_yes = EnvironmentalConditions(u10_wind_m_s=0.0, v10_wind_m_s=0.0, u_ocean_current_m_s=0.0, v_ocean_current_m_s=0.0, wave_height_hs_m=0.1, water_depth_m=500.0, drift_residual_corrector=reloaded)

    fwd_no = ForwardDriftSimulator(profile=SPANISH_GALLEON_1620, num_particles=8, dt_seconds=600.0, rng_seed=5).run(24.5, -81.0, 6.0, env_no)
    fwd_yes = ForwardDriftSimulator(profile=SPANISH_GALLEON_1620, num_particles=8, dt_seconds=600.0, rng_seed=5).run(24.5, -81.0, 6.0, env_yes)
    assert float(np.mean([p.lon for p in fwd_yes.particles])) > float(np.mean([p.lon for p in fwd_no.particles]))

    bwd_no = ReverseLagrangianBacktracker(profile=SPANISH_GALLEON_1620, num_particles=8, dt_seconds=600.0, rng_seed=5).run(24.5, -81.0, 5.0, 6.0, env_no)
    bwd_yes = ReverseLagrangianBacktracker(profile=SPANISH_GALLEON_1620, num_particles=8, dt_seconds=600.0, rng_seed=5).run(24.5, -81.0, 5.0, 6.0, env_yes)
    assert float(np.mean([p.current_lon for p in bwd_yes.valid_particles])) < float(np.mean([p.current_lon for p in bwd_no.valid_particles]))
