"""Unit tests for era-anisotropic navigation priors, tactical seamanship, 90m CRM bathymetry, negative surveys, and multi-hypothesis search."""

from pathlib import Path
import numpy as np

from src.ingest.dossier import (
    AlternativeHypothesisSpec,
    LKPSpec,
    NegativeSurveySpec,
    SourceCitationSpec,
    VesselDimensionsSpec,
    WreckCaseDossier,
)
from src.ingest.epistemic import build_era_anisotropic_prior
from src.models.bidirectional_search import (
    NegativeSurveyZone,
    compute_kde_joint_closure,
    get_cached_etopo_grid,
)
from src.models.forward_drift import EnvironmentalConditions, ForwardDriftSimulator
from src.models.validation import CaseBenchmarkResult, HistoricalBenchmarkRunner
from src.modules.coastal_bathymetry import CompositeBathymetricGrid, load_coastal_crm_tiles
from src.modules.roadstead_network import RoadsteadNode, compute_tactical_seamanship_velocity
from src.profiles.presets import BERMUDA_SLOOP_1710, SPANISH_GALLEON_1620
from src.utils.geo import lat_lon_to_meters_offsets
from src.utils.map_viewer import render_search_map_html


def test_pre_chronometer_anisotropic_prior_elongates_longitude() -> None:
    """Pre-1780 LKP priors must have wider east-west (longitude) variance than north-south (latitude)."""
    prior_1622 = build_era_anisotropic_prior(
        year=1622,
        credibility_tier=3,
        base_std_nmi=10.0,
        temporal_std_hours=6.0,
        anchor_type="lkp",
        east_bias_nmi=3.0,
    )
    assert prior_1622.effective_lon_std_nmi > 2.0 * prior_1622.effective_lat_std_nmi

    rng = np.random.default_rng(7)
    dx_list = []
    dy_list = []
    for _ in range(600):
        la, lo = prior_1622.sample_initial_position(24.5, -82.0, rng=rng)
        dx_m, dy_m = lat_lon_to_meters_offsets(la, lo, 24.5, -82.0)
        dx_list.append(dx_m)
        dy_list.append(dy_m)

    std_east_m = float(np.std(dx_list))
    std_north_m = float(np.std(dy_list))
    mean_east_m = float(np.mean(dx_list))
    assert std_east_m > 2.0 * std_north_m
    # Eastward dead-reckoning bias (~3 nmi = 5556 m) shifts sample mean eastward
    assert mean_east_m > 3500.0

    # Modern 1993+ LKP or exact SPS remains isotropic
    prior_2015 = build_era_anisotropic_prior(year=2015, credibility_tier=1, base_std_nmi=4.0)
    assert abs(prior_2015.effective_lon_std_nmi - prior_2015.effective_lat_std_nmi) < 1e-6


def test_tactical_seamanship_claws_off_lee_shore_and_seeks_roadstead() -> None:
    """Damaged vessels with steerage must claw off shoaling lee shores and divert toward downwind roadsteads."""
    # 1. Lee-shore clawing-off: wind blowing due East (+14 m/s) onto an eastern reef wall, with deeper water North
    def shoaling_east_deeper_north(la: float, lo: float) -> float:
        east_km = (lo - (-80.20)) * 100.0
        north_km = (la - 25.50) * 111.0
        if east_km >= 4.0:
            return 3.0  # Shallow 3 m reef 4-6 km downwind (East)
        return max(4.0, 22.0 + 1.5 * north_km)

    u_claw, v_claw = compute_tactical_seamanship_velocity(
        lat=25.50,
        lon=-80.20,
        u_wind=14.0,
        v_wind=0.0,
        profile=BERMUDA_SLOOP_1710,
        damage_fraction=0.20,
        depth_sampler=shoaling_east_deeper_north,
    )
    # Must steer North (toward deeper flank, v_claw > 0) and claw slightly windward (u_claw < 0)
    assert v_claw > 0.25
    assert u_claw < 0.0

    # 2. Downwind roadstead refuge seeking in open water (deep everywhere)
    shelter = (
        RoadsteadNode(
            node_id="test_haven",
            name="Test Hurricane Roadstead",
            node_type="roadstead",
            latitude=24.60,
            longitude=-82.80,
            significance="Protected anchorage",
            holding_quality="excellent",
        ),
    )
    # Vessel at (24.60, -82.45), wind blowing WSW (-12, -3) -> shelter lies ~35 km due West (within broad-reach arc)
    u_ref, v_ref = compute_tactical_seamanship_velocity(
        lat=24.60,
        lon=-82.45,
        u_wind=-12.0,
        v_wind=-3.0,
        profile=SPANISH_GALLEON_1620,
        damage_fraction=0.15,
        depth_sampler=lambda la, lo: 45.0,
        shelter_nodes=shelter,
    )
    assert u_ref < -0.15  # Steers westward toward the roadstead

    # Couple through ForwardDriftSimulator in gale conditions (16 m/s < 22.5 m/s heave-to limit)
    env = EnvironmentalConditions(
        u10_wind_m_s=15.0,
        v10_wind_m_s=0.0,
        u_ocean_current_m_s=0.0,
        v_ocean_current_m_s=0.0,
        wave_height_hs_m=3.0,
        wave_period_tp_s=7.5,
        bathymetry_source=shoaling_east_deeper_north,
    )
    sim_crew = ForwardDriftSimulator(
        profile=BERMUDA_SLOOP_1710, num_particles=20, enable_crew_behavior=True, rng_seed=11
    )
    sim_dead = ForwardDriftSimulator(
        profile=BERMUDA_SLOOP_1710, num_particles=20, enable_crew_behavior=False, rng_seed=11
    )
    res_crew = sim_crew.run(25.50, -80.20, total_hours=1.5, env=env)
    res_dead = sim_dead.run(25.50, -80.20, total_hours=1.5, env=env)
    assert np.mean([p.lat for p in res_crew.particles]) > np.mean([p.lat for p in res_dead.particles])


def test_coastal_crm_3s_composite_bathymetry() -> None:
    """Cached 3-arc-second (~90 m) NOAA CRM tiles must load and attach cleanly to the base ETOPO grid."""
    tiles = load_coastal_crm_tiles()
    assert len(tiles) >= 8
    grid = get_cached_etopo_grid()
    assert isinstance(grid, CompositeBathymetricGrid)
    # Marquesas / Atocha site lies inside marquesas_quicksands 3-arc-second tile
    assert grid.matching_tile_id(24.5292, -82.2525) == "marquesas_quicksands"
    d_marquesas = grid.sample_depth_bilinear(24.5292, -82.2525)
    assert 2.0 <= d_marquesas <= 25.0
    # Deep offshore Atlantic point outside coastal tiles falls back smoothly to 30s ETOPO 2022
    assert grid.matching_tile_id(23.50, -74.00) is None
    assert grid.sample_depth_bilinear(23.50, -74.00) > 1000.0


def test_negative_survey_bayesian_updating_shifts_posterior() -> None:
    """Prior negative-survey zones must attenuate covered density by (1 - P_detect) and shift the MAP peak."""
    rng = np.random.default_rng(123)
    # Bimodal candidate cloud: cluster A around (-82.30, 24.50) and cluster B around (-82.00, 24.50)
    lons = np.concatenate([rng.normal(-82.30, 0.015, 70), rng.normal(-82.00, 0.015, 55)])
    lats = np.concatenate([rng.normal(24.50, 0.015, 70), rng.normal(24.50, 0.015, 55)])

    base_kde = compute_kde_joint_closure(fwd_lats=lats, fwd_lons=lons, rng_seed=10)
    # Without negative survey, cluster A (70 pts) dominates MAP peak near -82.30
    assert abs(base_kde.map_centroid_lon - (-82.30)) < 0.04

    neg_zone = NegativeSurveyZone.from_bbox_or_polygon(
        survey_name="Cluster A High-Confidence Side-Scan Sweep",
        detection_probability=0.92,
        bbox_lon_lat=[-82.42, 24.38, -82.16, 24.62],
        year=2010,
    )
    upd_kde = compute_kde_joint_closure(
        fwd_lats=lats,
        fwd_lons=lons,
        negative_surveys=[neg_zone],
        rng_seed=10,
    )
    assert upd_kde.negative_surveys_applied == 1
    # After 92% negative survey over Cluster A, posterior MAP peak shifts to unsurveyed Cluster B (~-82.00)
    assert abs(upd_kde.map_centroid_lon - (-82.00)) < 0.04


def test_multi_hypothesis_dossier_and_map_export(tmp_path: Path) -> None:
    """Multi-hypothesis YAML dossiers with negative surveys must simulate mixture clouds and render cleanly to HTML."""
    dossier = WreckCaseDossier(
        case_id="multi_hyp_test_1715",
        vessel_name="Test 1715 Consort",
        year=1715,
        loss_date_iso="1715-07-31",
        is_missing_target=True,
        description="Multi-hypothesis test target.",
        source_citations=[
            SourceCitationSpec(citation="AGI Legajo 1715", credibility_tier=2, weight=1.0),
        ],
        primary_hypothesis_weight=0.60,
        alternative_hypotheses=[
            AlternativeHypothesisSpec(
                hypothesis_id="northern_drift_hyp",
                label="Northern Reef Straggler Fix",
                weight=0.40,
                lkp_lat=27.88,
                lkp_lon=-80.18,
                drift_duration_hours=4.0,
                source_citation="Secondary pilot deposition",
            )
        ],
        negative_surveys=[
            NegativeSurveySpec(
                survey_name="Inner Surf Magnetometer Box",
                year=1988,
                detection_probability=0.80,
                bbox_lon_lat=[-80.42, 27.74, -80.36, 27.80],
            )
        ],
        vessel=VesselDimensionsSpec(preset_name="spanish_galleon"),
        lkp=LKPSpec(lat=27.76, lon=-80.16, spatial_std_nmi=3.0, drift_duration_hours=4.0),
    )
    target = dossier.to_historical_wreck_target()
    assert len(target.alternative_hypotheses) == 1
    assert len(target.negative_surveys) == 1

    runner = HistoricalBenchmarkRunner(
        num_particles=30,
        dt_seconds=600.0,
        use_real_etopo=True,
        use_real_ibtracs=False,
        use_real_currents=False,
        use_survival_model=False,
        use_inverse_check=False,
        run_pinn_check=False,
    )
    res: CaseBenchmarkResult = runner.run_case(target, rng_seed=21)
    assert res.bidirectional is not None
    # Both 'primary' and 'northern_drift_hyp' particles must appear in the merged forward ensemble
    hyp_ids = {p.terminal_info.get("hypothesis_id") for p in res.bidirectional.forward_result.particles}
    assert "primary" in hyp_ids
    assert "northern_drift_hyp" in hyp_ids
    assert res.bidirectional.bathymetry_source_label.startswith("noaa_crm_3s+")

    html_out = render_search_map_html({"multi_hyp": res}, tmp_path / "multi_hyp_map.html")
    html_txt = html_out.read_text(encoding="utf-8")
    assert "Northern Reef Straggler Fix" in html_txt
    assert "Inner Surf Magnetometer Box" in html_txt
