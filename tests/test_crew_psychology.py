"""Unit tests for the experimental human & captain decision sub-package (`src/psychology/`)."""

from __future__ import annotations

import math

from src.ingest.dossier import load_dossier
from src.models.forward_drift import EnvironmentalConditions, ForwardDriftSimulator
from src.models.validation import HistoricalBenchmarkRunner
from src.modules.data_loaders import REPO_ROOT
from src.profiles.presets import SPANISH_GALLEON_1620
from src.psychology import (
    CURATED_CAPTAIN_PERSONAS,
    NEUTRAL_CAPTAIN_PERSONA,
    CrewFatigueState,
    CrewPsychologyConfig,
    NavigatorBeliefState,
    is_roadstead_friendly,
    manual_pump_flooding_multiplier,
    resolve_captain_persona,
    resolve_flag_and_era_doctrine,
    step_crew_fatigue,
    step_navigator_belief,
)


def test_era_flag_doctrine_and_wartime_port_hostility():
    """Year x Flag x Service priors capture chronometer lag, wireless rescue jump, and wartime port masks."""
    # 1800 Royal Navy frigate adopts chronometers ahead of an 1800 coastal merchantman
    rn_1800 = resolve_flag_and_era_doctrine(1800, flag="british", service_type="naval_warship")
    merch_1800 = resolve_flag_and_era_doctrine(1800, flag="british", service_type="merchant_freighter")
    assert rn_1800.nav_current_awareness > merch_1800.nav_current_awareness
    assert rn_1800.crew_manpower_factor > merch_1800.crew_manpower_factor
    assert rn_1800.beaching_aversion > merch_1800.beaching_aversion

    # Pre-wireless (1715) vs post-wireless SOS (1919) vs modern USCG SAR (1976)
    d_1715 = resolve_flag_and_era_doctrine(1715, flag="spanish", service_type="treasure_convoy")
    d_1919 = resolve_flag_and_era_doctrine(1919, flag="spanish", service_type="passenger_liner")
    d_1976 = resolve_flag_and_era_doctrine(1976, flag="merchant_flag_of_convenience", service_type="merchant_freighter")
    assert d_1715.offshore_rescue_expectation < 0.10
    assert d_1919.offshore_rescue_expectation > 0.45
    assert d_1976.offshore_rescue_expectation > d_1919.offshore_rescue_expectation

    # Wartime hostile-port avoidance during War of Jenkins' Ear (1744)
    assert is_roadstead_friendly("havana", 1744, "spanish", "treasure_convoy") is True
    assert is_roadstead_friendly("havana", 1744, "british", "naval_warship") is False
    assert is_roadstead_friendly("port_royal", 1744, "spanish", "treasure_convoy") is False

    # Pirates avoid garrisoned customs fortresses in all years, favoring careening bays/roadsteads
    assert is_roadstead_friendly("havana", 1718, "pirate_privateer", "privateer_smuggler") is False
    assert is_roadstead_friendly("roatan", 1718, "pirate_privateer", "privateer_smuggler") is True


def test_fatigue_stamina_decay_and_phantom_position_belief():
    """Undermanned merchant crews exhaust pumps faster than naval crews; shoaling triggers coastal surprise."""
    rn_fat = CrewFatigueState()
    merch_fat = CrewFatigueState()
    for h in range(12):
        step_crew_fatigue(rn_fat, 1.0, wave_height_hs_m=6.5, wind_speed_ms=26.0, flooding_fraction=0.45, crew_manpower_factor=1.45, is_modern_powered=False, elapsed_hours=float(h))
        step_crew_fatigue(merch_fat, 1.0, wave_height_hs_m=6.5, wind_speed_ms=26.0, flooding_fraction=0.45, crew_manpower_factor=0.72, is_modern_powered=False, elapsed_hours=float(h))

    assert rn_fat.stamina > merch_fat.stamina
    assert manual_pump_flooding_multiplier(merch_fat.stamina, False, 0.5) > manual_pump_flooding_multiplier(rn_fat.stamina, False, 0.5)

    # Navigator belief accumulates unmeasured northward Gulf Stream set until < 28 m shoal surprise
    belief = NavigatorBeliefState()
    for _ in range(10):
        surprised = step_navigator_belief(
            belief=belief,
            true_lat=25.0,
            true_lon=-80.0,
            dt_seconds=3600.0,
            u_ocean_current_ms=0.2,
            v_ocean_current_ms=1.6,
            wind_speed_ms=22.0,
            nav_current_awareness=0.14,
            true_water_depth_m=150.0,
        )
        assert surprised is False
    # Navigator underestimates northward drift -> perceived latitude lags south of true latitude
    perc_lat, _ = belief.perceived_position(25.5, -80.0)
    assert perc_lat < 25.45

    # Sudden shoaling onto a 12 m outer reef triggers coastal surprise and collapses belief offset
    surprised_now = step_navigator_belief(
        belief=belief,
        true_lat=25.5,
        true_lon=-80.0,
        dt_seconds=600.0,
        u_ocean_current_ms=0.2,
        v_ocean_current_ms=1.6,
        wind_speed_ms=22.0,
        nav_current_awareness=0.14,
        true_water_depth_m=12.0,
    )
    assert surprised_now is True
    assert belief.coastal_surprise_triggered is True


def test_persona_neutral_identity_and_blackbeard_qar_compare_mode():
    """Neutral persona preserves doctrine baseline; Blackbeard QAR dossier runs 2-pass compare cleanly."""
    doc = resolve_flag_and_era_doctrine(1715, "spanish", "treasure_convoy")
    neutral_params = NEUTRAL_CAPTAIN_PERSONA.apply_to_doctrine(doc)
    assert math.isclose(neutral_params["heave_to_wind_threshold_ms"], doc.heave_to_wind_threshold_ms)

    bb = resolve_captain_persona("blackbeard_1718")
    assert bb == CURATED_CAPTAIN_PERSONAS["blackbeard_1718"]
    pirate_doc = resolve_flag_and_era_doctrine(1718, "pirate_privateer", "privateer_smuggler")
    bb_params = bb.apply_to_doctrine(pirate_doc)
    assert bb_params["beaching_aversion"] < pirate_doc.beaching_aversion

    # Off mode must be bit-for-bit identical to psychology_config=None
    env = EnvironmentalConditions(u10_wind_m_s=-15.0, v10_wind_m_s=10.0, water_depth_m=45.0)
    sim_none = ForwardDriftSimulator(profile=SPANISH_GALLEON_1620, num_particles=12, rng_seed=77)
    sim_off = ForwardDriftSimulator(
        profile=SPANISH_GALLEON_1620,
        num_particles=12,
        rng_seed=77,
        psychology_config=CrewPsychologyConfig.build(mode="off", year=1715),
    )
    r_none = sim_none.run(24.5, -81.5, total_hours=6.0, env=env)
    r_off = sim_off.run(24.5, -81.5, total_hours=6.0, env=env)
    assert [p.lat for p in r_none.particles] == [p.lat for p in r_off.particles]
    assert [p.lon for p in r_none.particles] == [p.lon for p in r_off.particles]

    # Queen Anne's Revenge (1718) YAML dossier validates and executes 2-pass CRN compare mode
    qar_dossier = load_dossier(REPO_ROOT / "cases/experimental/queen_annes_revenge_1718.yaml")
    qar_target = qar_dossier.to_historical_wreck_target()
    runner = HistoricalBenchmarkRunner(
        num_particles=30,
        use_real_etopo=False,
        use_real_ibtracs=False,
        use_real_currents=False,
        use_survival_model=False,
        run_pinn_check=False,
    )
    res = runner.run_case(qar_target, rng_seed=42)
    assert res.bidirectional is not None
    assert res.bidirectional.crew_psychology_mode == "compare"
    comp = res.bidirectional.psychology_comparison
    assert comp is not None
    assert "map_shift_km" in comp
    assert comp["psychology_summary"]["captain_name"] == "Edward Teach ('Blackbeard')"
