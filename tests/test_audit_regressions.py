"""Regression unit tests covering physics, statistical, data-hygiene, and packaging audit fixes."""

import math
from pathlib import Path
import tempfile

import numpy as np
import pandas as pd
import pytest
from shapely.geometry import box
import torch

from scripts import build_notebooks, mine_paired_wrecks
from src.ingest.dossier import VesselDimensionsSpec, discover_dossiers, load_dossier
from src.ingest.schemas import VesselExtractionRecord
from src.models.backtrack import ReverseLagrangianBacktracker
from src.models.drift_residual import DriftResidualCorrector
from src.models.forward_drift import EnvironmentalConditions, ForwardDriftSimulator
from src.models.inverse_backtracker import InverseBacktrackModel, load_paired_found_wrecks
from src.models.neural_ode import PhysicsInformedNeuralODE
from src.models.post_depositional import PostDepositionalDispersalModel
from src.models.validation import (
    EXPANDED_HISTORICAL_BENCHMARKS,
    MISSING_HISTORICAL_WRECKS,
    HistoricalBenchmarkRunner,
)
from src.modules.coastline import CoastlineMask
from src.modules.data_loaders import REPO_ROOT, extract_site_storm_chronology
from src.modules.extreme_event import TropicalCyclone, blend_cyclone_and_ambient_wind
from src.modules.reanalysis import _parse_date_and_hour
from src.modules.tides import compute_tidal_epoch_hours, evaluate_tidal_state
from src.profiles.presets import SPANISH_GALLEON_1620
from src.profiles.vessel_class import RigType


def test_canonical_yaml_cases_reconciled_with_paired_wrecks():
    """All 10 benchmark + 12 missing YAML dossiers match validation registries and paired_found_wrecks."""
    bench_yamls = discover_dossiers(REPO_ROOT / "cases" / "benchmarks")
    missing_yamls = discover_dossiers(REPO_ROOT / "cases" / "missing")
    assert len(bench_yamls) == 10
    assert len(missing_yamls) == 12
    assert len(EXPANDED_HISTORICAL_BENCHMARKS) == 10
    assert len(MISSING_HISTORICAL_WRECKS) == 12

    pairs_by_id = {w.wreck_id: w for w in load_paired_found_wrecks()}
    el_faro_yaml = load_dossier(REPO_ROOT / "cases" / "benchmarks" / "ss_el_faro_2015.yaml")
    el_faro_val = EXPANDED_HISTORICAL_BENCHMARKS["el_faro"]
    el_faro_pair = pairs_by_id["ss_el_faro_2015"]
    assert el_faro_yaml.ground_truth is not None
    assert math.isclose(el_faro_yaml.ground_truth.lat, el_faro_val.ground_truth_lat, abs_tol=1e-4)
    assert math.isclose(el_faro_yaml.ground_truth.lat, el_faro_pair.resting_lat, abs_tol=1e-4)
    assert math.isclose(el_faro_yaml.ground_truth.lon, el_faro_pair.resting_lon, abs_tol=1e-4)

    # Calibration set of InverseBacktrackModel must strictly exclude curated_benchmark & blind_holdout
    cal_set = [
        w
        for w in pairs_by_id.values()
        if w.benchmark_role not in ("curated_benchmark", "blind_holdout")
    ]
    inv = InverseBacktrackModel().fit(list(pairs_by_id.values()))
    assert inv.metrics["calibration_wrecks"] == len(cal_set)


def test_mine_paired_wrecks_units_clerical_dates_and_no_distance_leakage():
    """Verify sounding unit conversions, clerical stamp rejection, and distance-independent drift priors."""
    assert math.isclose(mine_paired_wrecks._convert_sounding_to_meters(10.0, "Fathoms", 50.0), 18.288, abs_tol=0.05)
    assert math.isclose(mine_paired_wrecks._convert_sounding_to_meters(20.0, "Feet", 50.0), 6.096, abs_tol=0.05)
    assert math.isclose(mine_paired_wrecks._convert_sounding_to_meters(15.0, "Meters", 50.0), 15.0, abs_tol=0.05)

    # Clerical LNM / ENT / UPDATED stamps without casualty verbs must be ignored
    assert mine_paired_wrecks._extract_verified_casualty_date("BUOY DISCONTINUED 12/15/78 (ENT 5/10/79)", 1942) == (None, None)
    assert mine_paired_wrecks._extract_verified_casualty_date("TORPEDOED AND SUNK ON 5/14/42 BY U-BOAT", 1942) == (1942, "1942-05-14")
    assert mine_paired_wrecks._has_post_loss_survey("SURVEYED H06500/39", 1942) is None
    assert mine_paired_wrecks._has_post_loss_survey("WIRE DRAG F00149WD/55", 1942) is not None

    # Every SPS pair in paired_found_wrecks.json must have 0.0 h surface drift (never dist_km / 2.2)
    for w in load_paired_found_wrecks():
        if w.anchor_type == "sps":
            assert w.drift_hours_est == 0.0


def test_radial_cyclone_blending_and_translation_subtraction():
    """Holland vortex blends smoothly into ambient wind beyond 3..8 RMW and subtracts translation speed."""
    u_amb, v_amb = -6.0, -2.0
    u_cyc, v_cyc = -35.0, 20.0
    # Inside 3 * R_max -> pure cyclone wind
    assert blend_cyclone_and_ambient_wind(u_amb, v_amb, u_cyc, v_cyc, 90.0, 40.0) == (u_cyc, v_cyc)
    # Beyond 8 * R_max -> pure ambient wind
    assert blend_cyclone_and_ambient_wind(u_amb, v_amb, u_cyc, v_cyc, 360.0, 40.0) == (u_amb, v_amb)
    # Mid-transition (5.5 * R_max) -> 50/50 cosine blend
    um, vm = blend_cyclone_and_ambient_wind(u_amb, v_amb, u_cyc, v_cyc, 220.0, 40.0)
    assert math.isclose(um, 0.5 * (u_amb + u_cyc), abs_tol=1e-6)
    assert math.isclose(vm, 0.5 * (v_amb + v_cyc), abs_tol=1e-6)

    # Fast-moving cyclone should not exceed observed total v_max_m_s by full translation speed
    cyc = TropicalCyclone(
        "FastStorm", 1919, 24.5, -82.0, v_max_m_s=50.0, p_central_hpa=940.0, r_max_km=35.0,
        u_trans_m_s=-8.0, v_trans_m_s=4.0,
    )
    # Sample ring around RMW
    ring_spds = [
        math.hypot(*cyc.evaluate_at_point(24.5 + 0.315 * math.cos(a), -82.0 + 0.345 * math.sin(a))[:2])
        for a in np.linspace(0.0, 2.0 * math.pi, 24, endpoint=False)
    ]
    assert max(ring_spds) <= 53.5


def test_post_depositional_depth_limited_breaking_and_chronology_cutoff():
    """Shallow reef storm dispersal caps breaking waves and prevents multi-km overland jumps."""
    island = box(-82.248, 24.520, -82.240, 24.540)
    mask = CoastlineMask([island], source_label="cay_test")
    storm = TropicalCyclone("Cat4", 1919, 24.50, -82.25, v_max_m_s=58.0, p_central_hpa=928.0, r_max_km=30.0)

    model = PostDepositionalDispersalModel()
    site = model.simulate_storm_chronology(
        initial_touchdown_lat=24.529,
        initial_touchdown_lon=-82.251,
        water_depth_m=4.0,
        year_of_loss=1918,
        historical_storms=[storm],
        coastline_mask=mask,
    )
    assert site.cumulative_net_displacement_m <= 250.0
    assert not mask.is_land(site.scatter_centroid_lat, site.scatter_centroid_lon)

    # Chronology cutoff must exclude storms at or before loss_date_iso
    tracks = pd.DataFrame([
        {"sid": "S1", "season": 1919, "name": "EARLY", "iso_time": pd.Timestamp("1919-07-05 12:00", tz="UTC"),
         "lat": 24.5, "lon": -82.2, "wind_kt": 70.0, "wind_ms": 36.0, "pressure_hpa": 980.0, "rmw_km": 40.0},
        {"sid": "S2", "season": 1919, "name": "SINKING", "iso_time": pd.Timestamp("1919-09-10 06:00", tz="UTC"),
         "lat": 24.5, "lon": -82.2, "wind_kt": 110.0, "wind_ms": 56.6, "pressure_hpa": 930.0, "rmw_km": 30.0},
        {"sid": "S3", "season": 1926, "name": "POST", "iso_time": pd.Timestamp("1926-10-20 12:00", tz="UTC"),
         "lat": 24.6, "lon": -82.1, "wind_kt": 105.0, "wind_ms": 54.0, "pressure_hpa": 938.0, "rmw_km": 35.0},
    ])
    post_storms = extract_site_storm_chronology(
        tracks, lat=24.53, lon=-82.25, start_year=1919, after_iso_time="1919-09-10T18:00:00Z"
    )
    assert [s.storm_name for s in post_storms] == ["POST"]


def test_coastline_land_spawn_rejection_and_steep_island_blocking():
    """Particles must not spawn on vector land and must ground when crossing narrow steep islands."""
    narrow_island = box(-81.52, 24.40, -81.48, 24.60)
    mask = CoastlineMask([narrow_island], source_label="steep_cay")
    env = EnvironmentalConditions(
        u10_wind_m_s=20.0,  # Blowing straight East across narrow_island
        v10_wind_m_s=0.0,
        u_ocean_current_m_s=0.5,
        v_ocean_current_m_s=0.0,
        water_depth_m=250.0,  # Deep coarse bathymetry (> 80 m) on both sides
        coastline_mask=mask,
    )
    sim = ForwardDriftSimulator(profile=SPANISH_GALLEON_1620, num_particles=12, dt_seconds=600.0, rng_seed=5)
    # LKP placed inside the island edge: particles must resample onto water and never cross east of -81.48
    res = sim.run(lkp_lat=24.50, lkp_lon=-81.53, total_hours=4.0, env=env)
    for p in res.particles:
        assert p.lon <= -81.48 + 1e-4


def test_tidal_epoch_from_date_and_onshore_flood_azimuth():
    """Tidal phase varies by historical date and flood tide flows onshore on East-facing Atlantic shelves."""
    ep1 = compute_tidal_epoch_hours("1715-07-31 12:00")
    ep2 = compute_tidal_epoch_hours("1715-07-31 18:00")
    assert ep1 != 0.0
    assert math.isclose(ep2 - ep1, 6.0, abs_tol=1e-6)

    # Scan 12 hours along Florida East Coast (27.8N, -80.4W): flood current when d(eta)/dt > 0 must flow West (u_tide < 0)
    etas = [evaluate_tidal_state(27.8, -80.4, water_depth_m=10.0, epoch_hours=float(h)) for h in np.linspace(0, 12, 25)]
    rising_u = [etas[i][1] for i in range(1, len(etas) - 1) if etas[i + 1][0] - etas[i - 1][0] > 0.05]
    assert len(rising_u) > 0
    assert all(u < 0.0 for u in rising_u)


def test_pinn_ode_nonzero_dimensionless_physics_loss_and_leeway():
    """PINN-ODE includes wind leeway in baseline velocity and produces active non-zero physics loss."""
    pinn = PhysicsInformedNeuralODE(profile=SPANISH_GALLEON_1620, hidden_dim=16)
    u_wind_only = torch.tensor([[20.0, 0.0, 0.0, 0.0, 0.0, 0.0]], dtype=torch.float32)
    x0 = torch.zeros((1, 2), dtype=torch.float32)
    v_phys = pinn.vector_field.physics_baseline_velocity(u_wind_only, x0)
    # Eastward wind -> westward reverse leeway (< -0.4 m/s)
    assert float(v_phys[0, 0].item()) < -0.4

    t_span = torch.linspace(0.0, 3600.0, 6)
    target = torch.linspace(0.0, 1.0, 6).view(6, 1, 1) * torch.tensor([[[1200.0, 800.0]]])
    pred = pinn(x0, t_span, u_wind_only)
    losses = pinn.evaluate_losses(pred, target, t_span, u_wind_only)
    assert float(losses["loss_ns"].item()) > 1e-6
    hist = pinn.fit(x0, target, t_span, u_wind_only, epochs=8, lr=0.02)
    assert hist["loss_ns"][-1] > 1e-4


def test_reanalysis_utc_conversion_and_preset_validation():
    """Timezone-aware ISO timestamps convert to UTC and invalid preset names raise ValueError."""
    d_utc, h_utc = _parse_date_and_hour("2015-10-01T07:15:00-04:00")
    assert (str(d_utc), h_utc) == ("2015-10-01", 11)
    d2, h2 = _parse_date_and_hour("1919-09-10 17:40")
    assert (str(d2), h2) == ("1919-09-10", 18)

    with pytest.raises(ValueError, match="Unknown vessel preset"):
        VesselDimensionsSpec(preset_name="nonexistent_galleon_preset").to_vessel_profile("test")

    # VesselExtractionRecord preserves tonnage-scaled hull dimensions when draft_meters is overridden
    rec = VesselExtractionRecord(
        vessel_name="Large Galleon",
        mast_count=3,
        rig_type=RigType.SQUARE,
        is_modern=False,
        tonnage=1200.0,
        draft_meters=5.8,
    )
    prof = rec.to_vessel_profile()
    assert prof.draft_meters == 5.8
    assert prof.displacement_tonnes == pytest.approx(1200.0, rel=0.05)
    assert prof.length_m > 42.0


def test_downstream_intersection_stage_notebook_tabs_and_drift_residual():
    """Verify downstream surface clue intersection, zero TABs in generated notebooks, and DriftResidualCorrector."""
    env = EnvironmentalConditions(u10_wind_m_s=-10.0, v10_wind_m_s=0.0, u_ocean_current_m_s=-0.2, v_ocean_current_m_s=0.0, water_depth_m=200.0)
    fwd = ForwardDriftSimulator(SPANISH_GALLEON_1620, num_particles=15, rng_seed=1).run(24.5, -82.0, 4.0, env)
    # Downstream debris drifted 4h further west (~0.094 deg) from ~-82.094 to ~-82.185
    bwd = ReverseLagrangianBacktracker(SPANISH_GALLEON_1620, num_particles=15, rng_seed=2).run(
        seafloor_lat=24.5,
        seafloor_lon=-82.185,
        seafloor_depth_m=1.0,
        total_hours=4.0,
        env=env,
        seafloor_uncertainty_m=4000.0,
    )
    inter = bwd.compute_intersection(fwd, target_stage="downstream_to_wreck")
    assert inter.has_overlap is True

    # Generated notebooks must contain zero ASCII TAB (\t) corruption
    with tempfile.TemporaryDirectory() as td:
        p = Path(td)
        build_notebooks.build_nb01(p)
        build_notebooks.build_nb05(p)
        for nb_file in p.glob("*.ipynb"):
            assert "\t" not in nb_file.read_text(encoding="utf-8")

    # Missing-wreck suite report must report None (not 0.0%) for containment and centroid error
    runner = HistoricalBenchmarkRunner(
        num_particles=10, use_real_etopo=False, use_real_ibtracs=False,
        use_real_currents=False, use_survival_model=False, run_pinn_check=False,
    )
    m_target = MISSING_HISTORICAL_WRECKS["hms_atalanta_1880"]
    m_rep = runner.generate_suite_report({"hms_atalanta_1880": runner.run_case(m_target, rng_seed=3)})
    assert m_rep["containment_rate_95_pct"] is None
    assert m_rep["mean_centroid_error_km"] is None

    # DriftResidualCorrector synthetic fit & predict
    rng = np.random.default_rng(9)
    n = 40
    df_gdp = pd.DataFrame({
        "drifter_id": [f"B{i // 8:02d}" for i in range(n)],
        "start_lat": rng.uniform(18.0, 28.0, n),
        "start_lon": rng.uniform(-88.0, -70.0, n),
        "start_u_ms": rng.normal(0.1, 0.2, n),
        "start_v_ms": rng.normal(0.0, 0.2, n),
        "prev_6h_du_ms": rng.normal(0.0, 0.05, n),
        "prev_6h_dv_ms": rng.normal(0.0, 0.05, n),
        "month": rng.integers(1, 13, n),
        "season_sin": rng.uniform(-1.0, 1.0, n),
        "season_cos": rng.uniform(-1.0, 1.0, n),
        "is_undrogued": rng.integers(0, 2, n),
        "etopo_depth_m": rng.uniform(50.0, 2000.0, n),
        "seafloor_slope_deg": rng.uniform(0.05, 1.5, n),
        "dist_to_coast_km": rng.uniform(10.0, 150.0, n),
        "ibtracs_annual_storm_rate": rng.uniform(0.2, 0.8, n),
        "active_cyclone_600km": np.zeros(n, dtype=int),
        "active_cyclone_wind_ms": np.zeros(n),
        "duration_hours": np.full(n, 24.0),
        "true_dx_m": rng.normal(2000.0, 500.0, n),
        "true_dy_m": rng.normal(-1000.0, 500.0, n),
        "partition": ["train"] * 32 + ["test"] * 8,
    })
    corr = DriftResidualCorrector(backend="ridge").fit(df_gdp, current_grid=None, use_real_currents=False)
    du, dv = corr.predict_velocity_correction(24.0, -80.0, month=9, u_clim=0.3, v_clim=0.5, water_depth_m=300.0)
    assert math.isfinite(du) and math.isfinite(dv)
