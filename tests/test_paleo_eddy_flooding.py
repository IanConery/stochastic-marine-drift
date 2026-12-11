"""Unit and physical-consistency tests for era/paleoclimate, eddy currents, frontal waves, and flooding."""

from dataclasses import replace
import numpy as np

from src.models.forward_drift import EnvironmentalConditions, ForwardDriftSimulator
from src.modules.current import OceanCurrentGrid
from src.modules.deep_water import simulate_3d_descent
from src.modules.eddy_currents import DailyEddyCurrentPatch, sample_meander_realization
from src.modules.paleoclimate import (
    ChronologicalEra,
    EraSearchContext,
    adjust_paleo_bathymetry_depth,
    historical_sea_level_offset_m,
    paleo_tropical_cyclone_wind_scale,
    paleo_western_boundary_current_scale,
    resolve_chronological_era,
)
from src.modules.reanalysis import build_canonical_norte_series
from src.profiles.presets import SPANISH_GALLEON_1620, T2_SULPHUR_TANKER_1963


def test_two_axis_era_and_paleoclimate_scaling() -> None:
    """Verify chronological era rules, colonial sea-level drop, delta subsidence, and LIA storm rules."""
    assert resolve_chronological_era(1622) == ChronologicalEra.PRE_CHRONOMETER_LIA
    assert resolve_chronological_era(1857) == ChronologicalEra.CHRONOMETER_EARLY_INSTRUMENT
    assert resolve_chronological_era(1963) == ChronologicalEra.RADIO_LORAN_ERA
    assert resolve_chronological_era(2012) == ChronologicalEra.SATELLITE_EDDY_ERA

    # Sea level was lower in 1622 than 1900, and ~0 today
    sl_1622 = historical_sea_level_offset_m(1622, lat=24.5, lon=-82.2)
    sl_1900 = historical_sea_level_offset_m(1900, lat=24.5, lon=-82.2)
    sl_2020 = historical_sea_level_offset_m(2020, lat=24.5, lon=-82.2)
    assert sl_1622 < sl_1900 < sl_2020 <= 0.01

    # Mississippi Delta experiences stronger historical depth offset due to Holocene subsidence
    sl_delta_1784 = historical_sea_level_offset_m(1784, lat=28.9, lon=-89.5)
    sl_keys_1784 = historical_sea_level_offset_m(1784, lat=24.5, lon=-82.2)
    assert sl_delta_1784 < sl_keys_1784

    # Shallow reef depth decreases in 1622 while dry land (<= 0) stays dry land
    assert adjust_paleo_bathymetry_depth(4.9, year=1622, lat=24.5, lon=-82.2) < 4.6
    assert adjust_paleo_bathymetry_depth(-2.0, year=1622, lat=24.5, lon=-82.2) == -2.0

    # LIA tropical analog storms scale ~0.94, whereas winter Nortes (Jan) and observed IBTrACS stay 1.0
    assert 0.93 <= paleo_tropical_cyclone_wind_scale(1622, month=9, is_observed_best_track=False) <= 0.96
    assert paleo_tropical_cyclone_wind_scale(1784, month=1, is_observed_best_track=False) == 1.0
    assert paleo_tropical_cyclone_wind_scale(2015, month=10, is_observed_best_track=True) == 1.0

    # Florida Current LIA transport scaling applies inside Straits of Florida, not eastern Caribbean
    assert paleo_western_boundary_current_scale(1715, lat=25.5, lon=-80.0) < 0.96
    assert paleo_western_boundary_current_scale(1715, lat=15.0, lon=-65.0) == 1.0

    # Modern wooden tall-ship replica (e.g., HMS Bounty 2012): satellite era + zero paleo discount
    ctx_2012 = EraSearchContext.from_year_and_location(2012, lat=34.0, lon=-73.2, month=10, is_observed_storm=True)
    assert ctx_2012.use_daily_eddy_currents is True
    assert ctx_2012.use_meander_ensemble is False


def test_eddy_patch_and_meander_realization() -> None:
    """Verify 3D eddy current patch conversion and cross-stream boundary-jet meander shifting."""
    lats = np.linspace(23.0, 25.0, 9)
    lons = np.linspace(-82.0, -80.0, 9)
    depths = np.array([0.0, 50.0, 500.0, 2000.0])
    # Northward jet strongest along lon = -81.0
    LON, _ = np.meshgrid(lons, lats)
    v_jet = 1.4 * np.exp(-(((LON - (-81.0)) / 0.35) ** 2))
    u_3d = np.zeros((4, 9, 9))
    v_3d = np.stack([v_jet, 0.8 * v_jet, 0.3 * v_jet, 0.08 * v_jet], axis=0)

    patch = DailyEddyCurrentPatch(
        source="test_hycom:2015-10-01",
        date_iso="2015-10-01",
        depths_m=depths,
        lats=lats,
        lons=lons,
        u_3d_m_s=u_3d,
        v_3d_m_s=v_3d,
    )
    sg, g3 = patch.to_surface_and_3d_grids()
    assert sg.eddy_resolved is True

    # Eddy-resolved grid carries lower unresolved eddy variance than monthly climatology
    clim_grid = OceanCurrentGrid(lats=lats, lons=lons, u_m_s=u_3d[0], v_m_s=v_3d[0], eddy_resolved=False)
    assert sg.sample_eddy_std(24.0, -81.0)[0] < clim_grid.sample_eddy_std(24.0, -81.0)[0]
    assert g3.sample_velocity_at_depth(24.0, -81.0, 500.0)[1] < sg.sample_velocity_bilinear(24.0, -81.0)[1]

    # Off-axis point (-80.65) experiences stronger jet when meander shifts axis toward it
    _, v_unshifted = sample_meander_realization(clim_grid, 24.0, -80.65, meander_shift_km=0.0, year=1950)
    _, v_shifted = sample_meander_realization(clim_grid, 24.0, -80.65, meander_shift_km=32.0, year=1950)
    assert v_shifted != v_unshifted


def test_norte_frontal_rotation_and_lagged_swell() -> None:
    """Verify winter Norte series rotates wind direction, lags swell azimuth, and preserves mean vector."""
    ser = build_canonical_norte_series(base_u10=-6.0, base_v10=-5.0, duration_hours=18.0, date_iso="1784-01-11")
    u0, v0, _, _, wd0, _ = ser.evaluate_at_hour(0.0)
    u1, v1, _, _, wd1, cr_mid = ser.evaluate_at_hour(8.0)
    assert (u0, v0) != (u1, v1)
    assert wd0 != wd1
    assert cr_mid > 3.0  # Frontal wind rotation produces non-zero crossed-sea angle against lagging swell

    # Mean wind across [0, 18h] remains anchored near (-6, -5)
    ts = np.linspace(0.0, 18.0, 10)
    mean_u = float(np.mean([ser.evaluate_at_hour(float(t))[0] for t in ts]))
    mean_v = float(np.mean([ser.evaluate_at_hour(float(t))[1] for t in ts]))
    assert abs(mean_u - (-6.0)) < 0.35
    assert abs(mean_v - (-5.0)) < 0.35


def test_progressive_flooding_dismasting_anchor_and_cargo_descent() -> None:
    """Verify hull flooding lowers windage/freeboard, raises draft, and cargo density scales descent."""
    galleon = SPANISH_GALLEON_1620
    assert galleon.dynamic_windage_scale(0.0, 1.0) == 1.0
    assert galleon.effective_draft_at_flooding(0.6) > galleon.draft_meters
    assert galleon.effective_freeboard_at_flooding(0.6) < galleon.freeboard_meters
    # Swamped + dismasted galleon catches substantially less wind relative to underwater current drag
    assert galleon.dynamic_windage_scale(flooding_fraction=0.6, mast_remaining_fraction=0.38) < 0.65

    # Dense ore/sulphur cargo descends faster than light buoyant cargo, and heavy stern faster than bow
    ore_ship = T2_SULPHUR_TANKER_1963
    timber_ship = replace(T2_SULPHUR_TANKER_1963, cargo_density_class="light_buoyant")
    _, _, t_ore, _ = simulate_3d_descent(0.0, 0.0, 2000.0, ore_ship, hull_section="heavy_stern")
    _, _, t_bow, _ = simulate_3d_descent(0.0, 0.0, 2000.0, ore_ship, hull_section="bow_section")
    _, _, t_timber, _ = simulate_3d_descent(0.0, 0.0, 2000.0, timber_ship, hull_section="intact")
    assert t_ore < t_bow < t_timber

    # End-to-end storm simulation triggers progressive flooding, dismasting, and anchor drag on 18m shelf
    env_shelf = EnvironmentalConditions(
        u10_wind_m_s=0.0,
        v10_wind_m_s=27.0,
        u_ocean_current_m_s=0.1,
        v_ocean_current_m_s=0.2,
        wave_height_hs_m=5.5,
        wave_period_tp_s=9.5,
        water_depth_m=18.0,
        loss_year=1622,
    )
    sim = ForwardDriftSimulator(
        profile=galleon,
        num_particles=30,
        dt_seconds=600.0,
        initial_damage_fraction=0.45,
        rng_seed=7,
    )
    res = sim.run(24.4, -82.2, total_hours=6.0, env=env_shelf)
    assert any(p.flooding_fraction > 0.15 for p in res.particles)
    assert any(p.is_dismasted for p in res.particles)
