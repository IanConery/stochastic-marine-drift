"""Unit tests for universal hull windage geometry and the paired-wreck InverseBacktrackModel."""

import math
from pathlib import Path

import numpy as np

from src.models.forward_drift import EnvironmentalConditions
from src.models.inverse_backtracker import (
    InverseBacktrackModel,
    load_paired_found_wrecks,
)
from src.profiles.presets import (
    MODERN_CONTAINER_2015,
    SPANISH_GALLEON_1620,
    profile_from_physical_dimensions,
)
from src.profiles.vessel_class import RigType


def test_universal_hull_windage_geometry_and_scaling():
    """Verify A_above, A_below, windage_ratio, and physical leeway scaling across centuries."""
    tall_sail = profile_from_physical_dimensions(
        class_name="tall_galleon",
        length_m=45.0,
        beam_m=11.0,
        draft_m=4.5,
        freeboard_m=4.0,
        displacement_tonnes=700.0,
        superstructure_or_rig_height_m=30.0,
        rig_solidity=0.30,
        hull_material="wood",
        is_modern=False,
        mast_count=3,
        rig_type=RigType.SQUARE,
    )
    low_barge = profile_from_physical_dimensions(
        class_name="low_steel_barge",
        length_m=45.0,
        beam_m=11.0,
        draft_m=4.5,
        freeboard_m=1.2,
        displacement_tonnes=1500.0,
        superstructure_or_rig_height_m=1.0,
        rig_solidity=0.30,
        hull_material="steel",
        is_modern=True,
        mast_count=0,
        rig_type=RigType.UNMASTED_POWER,
    )

    assert tall_sail.above_water_windage_area_m2 > low_barge.above_water_windage_area_m2 * 3.0
    # Full-bodied modern steel barge (0.92 lateral block factor) exceeds fine-keeled wooden hull (0.78) at equal L x T
    assert low_barge.below_water_lateral_area_m2 > tall_sail.below_water_lateral_area_m2
    assert tall_sail.windage_ratio > low_barge.windage_ratio
    assert tall_sail.downwind_leeway_slope > low_barge.downwind_leeway_slope
    assert low_barge.terminal_descent_rate_m_s > tall_sail.terminal_descent_rate_m_s
    assert tall_sail.slenderness_ratio == round(45.0 / 11.0, 6) or math.isclose(tall_sail.slenderness_ratio, 45.0 / 11.0)
    assert SPANISH_GALLEON_1620.windage_ratio > 0.5
    assert MODERN_CONTAINER_2015.windage_ratio > 0.5


def test_paired_found_wrecks_dataset_integrity():
    """Verify paired found-wreck supervision dataset includes both SPS and LKP pairs with geometry."""
    pairs = load_paired_found_wrecks()
    assert len(pairs) >= 20

    sps = [p for p in pairs if p.anchor_type == "sps"]
    lkp = [p for p in pairs if p.anchor_type == "lkp"]
    assert len(sps) >= 10
    assert len(lkp) >= 8

    for p in pairs:
        assert p.profile.length_m > 5.0
        assert p.profile.displacement_tonnes > 5.0
        assert p.water_depth_m > 0.0
        # Anchor and resting place must never be silently identical copies
        assert (p.anchor_lat != p.resting_lat) or (p.anchor_lon != p.resting_lon)
        assert p.profile.above_water_windage_area_m2 > 0.0
        assert p.profile.below_water_lateral_area_m2 > 0.0


def test_inverse_backtracker_fit_loocv_and_modern_to_historical_transfer(tmp_path: Path):
    """Fitted InverseBacktrackModel must beat naive zero-drift in LOOCV and blind modern->historical transfer."""
    pairs = load_paired_found_wrecks()
    model = InverseBacktrackModel().fit(pairs)

    assert 0.005 <= model.k_windage <= 0.08
    assert 0.0 <= model.c_curr <= 1.5
    assert model.metrics["total_paired_wrecks"] == len(pairs)
    assert model.metrics["lkp_loocv_mean_err_km"] < model.metrics["lkp_naive_zero_mean_err_km"] * 0.75
    assert model.metrics["modern_to_historical_err_km"] < model.metrics["modern_to_historical_naive_km"] * 0.95

    # Save / load roundtrip
    pkl_path = tmp_path / "inverse_backtracker.pkl"
    model.save(pkl_path)
    loaded = InverseBacktrackModel.load(pkl_path)
    assert math.isclose(loaded.k_windage, model.k_windage)
    assert math.isclose(loaded.c_curr, model.c_curr)

    # Grid verification scoring must peak near the physically consistent downwind/downcurrent seafloor cell
    env = EnvironmentalConditions(
        u10_wind_m_s=12.0,
        v10_wind_m_s=0.0,
        u_ocean_current_m_s=0.4,
        v_ocean_current_m_s=0.0,
        water_depth_m=40.0,
    )
    lkp_lat, lkp_lon = 24.5, -82.0
    dx_rev, dy_rev = loaded.predict_reverse_offset_m(
        profile=SPANISH_GALLEON_1620,
        drift_hours=8.0,
        u_wind=12.0,
        v_wind=0.0,
        u_curr=0.4,
        v_curr=0.0,
        water_depth_m=40.0,
    )
    assert dx_rev < -3000.0  # Reverse displacement points west back toward LKP under eastward wind+current

    glats = np.linspace(24.3, 24.7, 25)
    glons = np.linspace(-82.2, -81.6, 25)
    scores = loaded.score_seafloor_grid(
        grid_lats=glats,
        grid_lons=glons,
        lkp_lat=lkp_lat,
        lkp_lon=lkp_lon,
        profile=SPANISH_GALLEON_1620,
        drift_hours=8.0,
        u_wind=12.0,
        v_wind=0.0,
        env=env,
        prior_std_m=5000.0,
    )
    assert scores.shape == (25, 25)
    assert np.all(np.isfinite(scores))
    best_i, best_j = np.unravel_index(int(np.argmax(scores)), scores.shape)
    # Peak consistency must lie east of LKP (downwind/downcurrent)
    assert glons[best_j] > lkp_lon
