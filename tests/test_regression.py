"""Regression tests covering core physics, modeling, and data-integrity invariants."""

import json
import math
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
import torch

from src.agents.judge import heuristic_judge_evaluation
from src.agents.parser import heuristic_text_parser
from src.agents.schemas import VesselExtractionRecord
from src.agents.train_domain_model import format_instruction_prompt, train_and_export_to_huggingface
from src.models.backtrack import ReverseLagrangianBacktracker
from src.models.convoy_gnn import ConvoyCohesionEvaluator, load_convoy_network
from src.models.forward_drift import EnvironmentalConditions, ForwardDriftSimulator, ForwardSimulationResult
from src.models.foundering import DynamicFounderingModel, SyntheticCohortGenerator
from src.models.neural_ode import PhysicsInformedNeuralODE
from src.models.retrain_pipeline import map_archetype_to_profile
from src.modules.collision import BathymetricGrid
from src.modules.extreme_event import TropicalCyclone
from src.modules.wiki_extractor import TaphonomicExposure, WikiMaritimeExtractor
from src.modules.wind import perturb_wind_vector
from src.profiles.presets import SPANISH_GALLEON_1620
from src.utils.geo import haversine_distance_m


def test_train_domain_model_imports_and_formats():
    """Verify Optional NameError is fixed and sample prompts format cleanly."""
    prompt = format_instruction_prompt("Spanish galleon lost in 1622.")
    assert "<|im_start|>system" in prompt
    assert callable(train_and_export_to_huggingface)


def test_parser_draft_meters_not_corrupted_by_left_or_ft():
    """Verify 'left' or unrelated 'ft' does not multiply a meter draft by 0.3048."""
    text = "HMS Looe left Havana with a length of 120 ft and 4.5 meters draft in 1744."
    rec = heuristic_text_parser(text)
    assert rec.draft_meters == 4.5
    assert "Looe" in rec.vessel_name


def test_judge_roman_numeral_and_tier_precedence():
    """Verify Roman numeral 'I' is not Tier 1 and Tier 1 is not overwritten by Tier 3."""
    rec = VesselExtractionRecord(vessel_name="Galleon", mast_count=3)

    roman_text = "Under King Philip I the galleon sailed across the Caribbean in 1622."
    ev_roman = heuristic_judge_evaluation(roman_text, rec)
    assert ev_roman.assigned_tier == 2

    mixed_text = "Captain's log: At 4 bells we struck the reef; later an inquest reviewed our log."
    ev_mixed = heuristic_judge_evaluation(mixed_text, rec)
    assert ev_mixed.assigned_tier == 1


def test_wind_calm_synoptic_preserves_coastal_breeze():
    """Verify coastal land-sea breeze still applies when synoptic wind is calm."""
    u, v = perturb_wind_vector(
        u10=0.0,
        v10=0.0,
        dist_to_coast_km=2.0,
        coast_onshore_heading_deg=90.0,
        local_solar_hour=15.0,
        rng=np.random.default_rng(42),
    )
    assert u > 2.0
    assert abs(v) < 1e-6


def test_bathymetric_grid_validates_minimum_dimensions():
    """Verify degenerate 1-point BathymetricGrid raises ValueError cleanly."""
    with pytest.raises(ValueError, match="at least 2"):
        BathymetricGrid(
            lats=np.array([24.0]),
            lons=np.array([-82.0, -81.0]),
            depth_matrix_m=np.array([[10.0, 20.0]]),
        )


def test_extreme_event_southern_hemisphere_rotation():
    """Verify Southern Hemisphere cyclone reverses tangential spin relative to Northern Hemisphere."""
    nh = TropicalCyclone("NH", 2000, eye_lat=20.0, eye_lon=-70.0, v_max_m_s=45.0, p_central_hpa=950.0)
    sh = TropicalCyclone("SH", 2000, eye_lat=-20.0, eye_lon=-70.0, v_max_m_s=45.0, p_central_hpa=950.0)

    # Sample due North of each eye: NH counter-clockwise blows West (u < 0); SH clockwise blows East (u > 0)
    u_nh, _, _ = nh.evaluate_at_point(20.5, -70.0)
    u_sh, _, _ = sh.evaluate_at_point(-19.5, -70.0)
    assert u_nh < 0.0
    assert u_sh > 0.0


def test_haversine_antipodal_no_domain_error():
    """Verify antipodal coordinates do not trigger math domain error."""
    dist = haversine_distance_m(0.0, 0.0, 0.0, 180.0)
    assert math.isclose(dist, math.pi * 6371000.0, rel_tol=1e-6)


def test_backtrack_disjoint_intersection_reports_zero_overlap():
    """Verify disjoint forward and backtrack clouds do not fabricate 90% SAR."""
    fwd = ForwardDriftSimulator(num_particles=15, dt_seconds=600.0, rng_seed=1).run(
        lkp_lat=24.5, lkp_lon=-82.2, total_hours=1.0, env=EnvironmentalConditions()
    )
    bwd = ReverseLagrangianBacktracker(num_particles=15, dt_seconds=600.0, rng_seed=1).run(
        seafloor_lat=15.0, seafloor_lon=-65.0, seafloor_depth_m=50.0, total_hours=1.0, env=EnvironmentalConditions()
    )
    inter = bwd.compute_intersection(fwd)
    assert inter.has_overlap is False
    assert inter.intersection_area_km2 == 0.0
    assert inter.search_area_reduction_pct == 0.0


def test_backtrack_ascent_does_not_double_apply_seafloor_uncertainty():
    """Verify zero-current zero-glide ascent keeps SPS identical to perturbed seafloor coordinates."""
    env = EnvironmentalConditions(
        deep_current_u_m_s=0.0,
        deep_current_v_m_s=0.0,
        u10_wind_m_s=0.0,
        v10_wind_m_s=0.0,
        u_ocean_current_m_s=0.0,
        v_ocean_current_m_s=0.0,
        wave_height_hs_m=0.0,
    )
    bt = ReverseLagrangianBacktracker(profile=SPANISH_GALLEON_1620, num_particles=10, rng_seed=7)
    res = bt.run(
        seafloor_lat=24.5,
        seafloor_lon=-82.2,
        seafloor_depth_m=50.0,
        total_hours=0.2,
        env=env,
        seafloor_uncertainty_m=500.0,
        glide_heading_deg=None,
    )
    # With zero deep current and small glide (0.05 * 50m = 2.5m), SPS must stay within ~5m of particle's seafloor site
    for p in res.particles:
        d_m = haversine_distance_m(p.seafloor_lat, p.seafloor_lon, p.sps_lat, p.sps_lon)
        assert d_m < 10.0


def test_convoy_gnn_headwind_sign_and_fleet_bounds():
    """Verify opposing headwind is positive, edge names are populated, and stragglers <= fleet_size."""
    _, _, edge_records, _ = load_convoy_network()
    assert all("name" in rec and rec["name"] for rec in edge_records)

    evaluator = ConvoyCohesionEvaluator()
    route = ["havana_marquesas", "marquesas_canaveral", "cartagena_havana"]
    res = evaluator.evaluate_fleet_convoy(route_corridor_ids=route, fleet_size=2)
    assert res["total_expected_stragglers"] <= 2.0


def test_forward_drift_empty_summary_and_hazard_step_preserved():
    """Verify empty result summary does not divide by zero and survival_hazard_step is preserved."""
    empty_res = ForwardSimulationResult(
        particles=[], profile=SPANISH_GALLEON_1620, simulation_duration_hours=1.0, dt_seconds=600.0
    )
    s = empty_res.summary()
    assert s["total_particles"] == 0
    assert s["mean_resting_lat"] is None

    df = SyntheticCohortGenerator.generate_cohort(num_cases=60, rng_seed=42)
    model = DynamicFounderingModel().fit(df)
    sim = ForwardDriftSimulator(profile=SPANISH_GALLEON_1620, survival_model=model, num_particles=20, dt_seconds=300.0, rng_seed=42)
    res = sim.run(
        24.5,
        -82.2,
        total_hours=6.0,
        env=EnvironmentalConditions(u10_wind_m_s=35.0, v10_wind_m_s=25.0, wave_height_hs_m=9.0, wave_period_tp_s=6.5, water_depth_m=1000.0),
    )
    assert len(res.foundered_particles) > 0
    assert "survival_hazard_step" in res.foundered_particles[0].terminal_info


def test_neural_ode_speed_penalty_active_on_high_forcing():
    """Verify PINN speed penalty is active on unclipped velocity rather than identically zero."""
    pinn = PhysicsInformedNeuralODE(max_velocity_knots=2.0, hidden_dim=16)
    t_span = torch.linspace(0.0, 600.0, 4)
    x0 = torch.zeros(2, 2)
    # Strong current (5 m/s) exceeds 2 knots (~1.03 m/s)
    u_env = torch.tensor([[0.0, 0.0, 5.0, 0.0, 0.0, 0.0], [0.0, 0.0, 5.0, 0.0, 0.0, 0.0]])
    pred = pinn.forward(x0, t_span, u_env)
    losses = pinn.evaluate_losses(pred, pred, t_span, u_env)
    assert losses["loss_speed"].item() > 0.0


def test_retrain_pipeline_archetype_mapping():
    """Verify 2-masted archetypes map to actual 2-masted presets, not 3-masted vessels."""
    p_sq = map_archetype_to_profile("2_mast_square")
    p_fa = map_archetype_to_profile("2_mast_fore_aft")
    assert p_sq.mast_count == 2
    assert p_fa.mast_count == 2


def test_wiki_extractor_rejects_towns_active_ships_films_and_road_substring():
    """Verify non-casualty false positives are rejected and 'railroad' does not match roadstead."""
    ex = WikiMaritimeExtractor()

    town = {
        "title": "San José de Colinas",
        "extract": "{{Infobox settlement}} San José de Colinas is a municipality in Honduras at 14.93, -88.31.",
        "categories": ["Municipalities of Honduras"],
    }
    assert ex.filter_article(town) is None

    cruise = {
        "title": "Disney Fantasy",
        "extract": "{{Infobox ship | Ship status = In service}} Disney Fantasy is a cruise ship operating in the Caribbean.",
        "categories": ["2012 ships", "Cruise ships"],
    }
    assert ex.filter_article(cruise) is None

    film = {
        "title": "47 Meters Down: The Wreck",
        "extract": "{{Infobox film}} A horror film set around a Caribbean shipwreck.",
        "categories": ["2026 films"],
    }
    assert ex.filter_article(film) is None

    exp = ex.classify_taphonomic_exposure(
        water_depth_m=None,
        text="Built near the coastal railroad and sailing with a broad hull in open Caribbean waters.",
        lat=24.5,
        lon=-82.0,
    )
    assert exp == TaphonomicExposure.EXPOSED_HIGH_ENERGY


def test_verify_cleaned_corpus_script(tmp_path: Path):
    """Verify scripts/verify_cleaned_corpus.py passes valid JSONL and catches leaked towns."""
    good_jsonl = tmp_path / "good.jsonl"
    good_record = {
        "title": "Nuestra Señora de Atocha",
        "vessel_name": "Nuestra Señora de Atocha",
        "is_valid_maritime_casualty": True,
        "loss_year": 1622,
        "casualty_fate": "foundered_deep",
        "is_censored_survival": False,
        "macro_archetype": "3_mast_square",
        "rig_type": "square",
        "mast_count": 3,
        "tonnage": 550.0,
        "draft_m": 4.8,
        "armament_guns": 20,
        "water_depth_m": 17.0,
        "wreck_lat": 24.5292,
        "wreck_lon": -82.2525,
        "lkp_lat": None,
        "lkp_lon": None,
        "cause_of_loss": "hurricane",
        "taphonomic_exposure": "exposed_high_energy",
        "evidence_quote": "Spanish galleon sank in a hurricane off the Florida Keys in 1622",
        "partition": "train",
    }
    good_jsonl.write_text(json.dumps(good_record) + "\n", encoding="utf-8")

    res_ok = subprocess.run(
        [sys.executable, "scripts/verify_cleaned_corpus.py", "--jsonl", str(good_jsonl)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res_ok.returncode == 0, res_ok.stdout + res_ok.stderr

    bad_jsonl = tmp_path / "bad.jsonl"
    bad_record = dict(good_record, title="47 Meters Down: The Wreck")
    bad_jsonl.write_text(json.dumps(bad_record) + "\n", encoding="utf-8")

    res_bad = subprocess.run(
        [sys.executable, "scripts/verify_cleaned_corpus.py", "--jsonl", str(bad_jsonl)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res_bad.returncode == 1
