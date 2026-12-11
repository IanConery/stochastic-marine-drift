"""Unit and integration tests for historical reanalysis, 10m vector coastlines, HYCOM 3D currents,
empirical observed-outcome foundering, and strictly blind holdout localization."""

import math
from pathlib import Path
import warnings

import numpy as np
import pandas as pd
import pytest

from src.models.foundering import DynamicFounderingModel
from src.models.inverse_backtracker import InverseBacktrackModel, load_paired_found_wrecks
from src.models.validation import HistoricalBenchmarkRunner
from src.modules.coastline import CoastlineMask, get_cached_coastline_mask
from src.modules.current import OceanCurrent3DGrid
from src.modules.data_loaders import DEFAULT_HYCOM_3D_PATH, load_hycom_3d_currents, resolve_data_path
from src.modules.reanalysis import (
    DEFAULT_REANALYSIS_CACHE_PATH,
    HistoricalReanalysisProvider,
    _derive_wind_sea_state,
    _wind_speed_dir_from_to_uv,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_reanalysis_wind_conversion_and_wave_scaling():
    """Verify meteorological direction-FROM conversion and wind-sea scaling."""
    # Wind FROM North (0 deg) blows South (u=0, v<0)
    u_n, v_n = _wind_speed_dir_from_to_uv(10.0, 0.0)
    assert math.isclose(u_n, 0.0, abs_tol=1e-6)
    assert math.isclose(v_n, -10.0, rel_tol=1e-6)

    # Wind FROM East (90 deg) blows West (u<0, v=0)
    u_e, v_e = _wind_speed_dir_from_to_uv(12.0, 90.0)
    assert math.isclose(u_e, -12.0, rel_tol=1e-6)
    assert math.isclose(v_e, 0.0, abs_tol=1e-6)

    hs_calm, tp_calm, _ = _derive_wind_sea_state(2.0, 0.0)
    hs_gale, tp_gale, wdir = _derive_wind_sea_state(20.0, 0.0)
    assert hs_gale > hs_calm * 4.0
    assert tp_gale > tp_calm
    assert math.isclose(wdir, 90.0, abs_tol=0.2)


@pytest.mark.skipif(
    not resolve_data_path(DEFAULT_REANALYSIS_CACHE_PATH).exists(),
    reason="Local historical reanalysis cache not populated",
)
def test_reanalysis_provider_offline_cache_lookup():
    """Offline HistoricalReanalysisProvider retrieves cached ERA5 (1940+) and 20CRv3 (1836-1939) snapshots."""
    prov = HistoricalReanalysisProvider(allow_network=False)
    snap_era5 = prov.get_forcing(24.55, -83.15, "1963-02-04")
    assert snap_era5 is not None
    assert snap_era5.source.startswith("era5_")
    assert snap_era5.wind_speed_m_s > 0.0

    snap_20cr = prov.get_forcing(31.45, -77.10, "1857-09-12")
    assert snap_20cr is not None
    assert snap_20cr.source.startswith("noaa_20crv3_")
    assert snap_20cr.wind_speed_m_s > 5.0


def test_ocean_current_3d_grid_trilinear_depth_shear():
    """Verify OceanCurrent3DGrid smoothly interpolates baroclinic vertical current shear."""
    depths = np.array([0.0, 100.0, 1000.0])
    lats = np.array([23.0, 24.0])
    lons = np.array([-75.0, -74.0])
    u = np.zeros((3, 2, 2))
    v = np.zeros((3, 2, 2))
    u[0, :, :] = 0.80   # Surface eastward flow
    u[1, :, :] = 0.20   # 100 m shear
    u[2, :, :] = -0.10  # 1,000 m deep counter-current

    grid3d = OceanCurrent3DGrid(depths_m=depths, lats=lats, lons=lons, u_m_s=u, v_m_s=v)
    u0, _ = grid3d.sample_velocity_at_depth(23.5, -74.5, 0.0)
    u50, _ = grid3d.sample_velocity_at_depth(23.5, -74.5, 50.0)
    u1000, _ = grid3d.sample_velocity_at_depth(23.5, -74.5, 1000.0)
    assert math.isclose(u0, 0.80, abs_tol=1e-6)
    assert math.isclose(u50, 0.50, abs_tol=1e-6)
    assert math.isclose(u1000, -0.10, abs_tol=1e-6)


@pytest.mark.skipif(
    not resolve_data_path(DEFAULT_HYCOM_3D_PATH).exists(),
    reason="HYCOM 3D currents NetCDF not cached locally",
)
def test_hycom_3d_currents_cached_vertical_profile():
    """Loaded HYCOM GLBy0.08 3D NetCDF resolves surface vs. abyssal current shear."""
    grid = load_hycom_3d_currents()
    assert grid.u_m_s.ndim == 3
    assert len(grid.depths_m) >= 8
    u0, v0 = grid.sample_velocity_at_depth(23.6, -73.9, 0.0)
    u4000, v4000 = grid.sample_velocity_at_depth(23.6, -73.9, 4000.0)
    assert math.isfinite(u0) and math.isfinite(v0)
    assert (u0, v0) != (u4000, v4000)


def test_coastline_mask_blocks_island_crossings():
    """Vector CoastlineMask identifies landmass points and segment crossings cleanly."""
    from shapely.geometry import box

    island = box(-82.5, 22.0, -81.5, 23.2)
    mask = CoastlineMask([island], source_label="unit_test_island")
    assert mask.is_land(22.5, -82.0) is True
    assert mask.is_land(24.0, -82.0) is False
    assert mask.segment_crosses_land(24.0, -82.0, 21.5, -82.0) is True
    assert mask.segment_crosses_land(24.0, -82.0, 24.0, -81.0) is False

    real_mask = get_cached_coastline_mask()
    if real_mask is not None:
        assert real_mask.is_land(23.1, -82.35) is True   # Cuba
        assert real_mask.is_land(24.0, -81.5) is False   # Florida Straits
        assert real_mask.segment_crosses_land(24.5, -81.8, 21.5, -81.8) is True


def test_empirical_foundering_model_no_synthetic_durations_or_warnings():
    """Empirical observed-outcome foundering model trains cleanly with zero ConvergenceWarnings."""
    rng = np.random.default_rng(7)
    n = 160
    hs = rng.uniform(1.0, 9.0, size=n)
    wind = hs * 3.8 + rng.normal(0.0, 2.0, size=n)
    freeboard = rng.uniform(1.5, 5.0, size=n)
    depth = rng.uniform(5.0, 500.0, size=n)
    stress = hs * 2.5 + wind * 0.8 + 10.0
    logits = 0.7 * (hs - 4.5) - 0.4 * (freeboard - 2.5)
    probs = 1.0 / (1.0 + np.exp(-logits))
    events = (rng.random(n) < probs).astype(int)

    df = pd.DataFrame({
        "vessel_subtype": ["3_mast_square"] * n,
        "macro_archetype": ["3_mast_square"] * n,
        "event_observed": events,
        "hs_mean_m": hs,
        "wind_speed_mean_ms": wind,
        "freeboard_m": freeboard,
        "cumulative_stress": stress,
        "water_depth_m": depth,
    })

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model = DynamicFounderingModel(shrinkage_kappa=3.0).fit_empirical_outcomes(df)

    conv_warns = [w for w in caught if "ConvergenceWarning" in w.category.__name__]
    assert conv_warns == []
    assert model.model_mode == "empirical_outcomes"

    p_calm = model.predict_instantaneous_hazard(
        hs_m=1.0, tp_s=5.0, wind_speed_ms=5.0, freeboard_m=4.0,
        cumulative_stress=10.0, vessel_subtype="3_mast_square", macro_archetype="3_mast_square",
    )
    p_storm = model.predict_instantaneous_hazard(
        hs_m=8.5, tp_s=11.0, wind_speed_ms=35.0, freeboard_m=2.0,
        cumulative_stress=75.0, vessel_subtype="3_mast_square", macro_archetype="3_mast_square",
    )
    assert 0.0 < p_calm < p_storm < 1.0


def test_paired_dataset_strict_blind_holdout_partition_and_smoke():
    """Paired dataset strictly withholds both blind_holdout and curated_benchmark wrecks from calibration."""
    pairs = load_paired_found_wrecks()
    assert len(pairs) >= 35
    blind = [p for p in pairs if p.benchmark_role == "blind_holdout"]
    benchmarks = [p for p in pairs if p.benchmark_role == "curated_benchmark"]
    assert len(blind) >= 8
    assert len(benchmarks) == 10

    model = InverseBacktrackModel().fit(pairs, exclude_blind_holdout=True, exclude_benchmarks=True)
    assert model.metrics["blind_holdout_n"] == len(blind)
    assert model.metrics["curated_benchmark_withheld_n"] == len(benchmarks)
    assert model.metrics["calibration_wrecks"] == len(pairs) - len(blind) - len(benchmarks)
    assert model.metrics["lkp_loocv_mean_err_km"] < model.metrics["lkp_naive_zero_mean_err_km"]
    assert model.metrics["modern_to_historical_err_km"] < model.metrics["modern_to_historical_naive_km"]

    # Fast smoke run of strictly blind benchmark runner (small particle count for unit speed)
    runner = HistoricalBenchmarkRunner(
        num_particles=20,
        use_real_etopo=False,
        use_real_ibtracs=False,
        use_real_currents=False,
        use_survival_model=False,
        run_pinn_check=False,
    )
    blind_res = runner.run_blind_paired_benchmark(rng_seed=11)
    assert len(blind_res) == len(blind)
    rep = runner.generate_suite_report(blind_res)
    assert rep["total_benchmark_cases"] == len(blind)
    assert rep["mean_search_area_reduction_pct"] > 40.0
