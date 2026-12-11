"""Unit and integration tests for the Zero-LKP port-to-port voyage-intercept package (`src/voyage/`)."""

from pathlib import Path

import numpy as np
import pytest
from shapely.geometry import box

from src.modules.coastline import CoastlineMask
from src.modules.data_loaders import DEFAULT_IBTRACS_PATH, resolve_best_bathymetry_path, resolve_data_path
from src.profiles.presets import (
    ARCHETYPE_2_MAST_SQUARE,
    BERMUDA_SLOOP_1710,
    MODERN_CONTAINER_2015,
    SPANISH_GALLEON_1620,
)
from src.voyage.benchmarks import BLINDED_VOYAGE_BENCHMARKS, UNFOUND_VOYAGE_MYSTERIES
from src.voyage.routing import (
    VoyageSpec,
    clip_destination_to_basin,
    generate_voyage_ensemble,
    route_marine_leg,
    sailing_polar_factor,
)
from src.voyage.search import VoyageInterceptEngine, _build_filtered_wreck_tree, _query_wreck_density
from src.voyage.viewer import render_voyage_map_html


def test_sailing_polars_and_basin_clipping():
    """Square-riggers suffer upwind penalties relative to broad reaches; fore-and-aft points higher."""
    # Wind blowing West (-10, 0) comes FROM East (90 deg)
    sq_upwind = sailing_polar_factor(90.0, -10.0, 0.0, SPANISH_GALLEON_1620)
    sq_reach = sailing_polar_factor(200.0, -10.0, 0.0, SPANISH_GALLEON_1620)
    fa_upwind = sailing_polar_factor(90.0, -10.0, 0.0, BERMUDA_SLOOP_1710)
    mod_upwind = sailing_polar_factor(90.0, -10.0, 0.0, MODERN_CONTAINER_2015)

    assert sq_reach > sq_upwind * 2.0
    assert fa_upwind > sq_upwind
    assert mod_upwind == 1.0

    # Destination inside basin stays exact; New York clips cleanly onto northern basin edge
    la_in, lo_in = clip_destination_to_basin(23.14, -82.35, 18.47, -66.11)
    assert (la_in, lo_in) == (18.47, -66.11)
    la_out, lo_out = clip_destination_to_basin(23.14, -82.35, 40.68, -74.04)
    assert 34.0 <= la_out <= 35.8
    assert -85.0 <= lo_out <= -70.0


def test_marine_router_avoids_island_obstacle():
    """A* passage router navigates cleanly around vector landmass without crossing land."""
    island = box(-80.8, 22.5, -79.2, 24.5)
    mask = CoastlineMask([island], source_label="synthetic_island")

    pts = route_marine_leg(
        start_lat=23.5,
        start_lon=-82.0,
        end_lat=23.5,
        end_lon=-78.0,
        profile=SPANISH_GALLEON_1620,
        base_speed_knots=5.0,
        month=9,
        etopo_grid=None,
        current_grid=None,
        coast_mask=mask,
        grid_res_deg=0.25,
    )
    assert len(pts) >= 4
    for i in range(len(pts) - 1):
        assert not mask.is_land(pts[i][0], pts[i][1])
        assert not mask.segment_crosses_land(pts[i][0], pts[i][1], pts[i + 1][0], pts[i + 1][1])

    spec = VoyageSpec(
        case_id="island_bypass",
        vessel_name="Test Sloop",
        year=1718,
        departure_iso="1718-09-10 12:00",
        origin_name="West",
        origin_lat=23.5,
        origin_lon=-82.0,
        destination_name="East",
        destination_lat=23.5,
        destination_lon=-78.0,
        profile=BERMUDA_SLOOP_1710,
    )
    ens = generate_voyage_ensemble(spec, num_tracks=10, step_hours=6.0, coast_mask=mask, rng_seed=3)
    assert len(ens.tracks) == 10
    assert ens.corridor_length_km > 350.0


def test_voyage_intercept_engine_synthetic_storm_and_html_export(tmp_path: Path):
    """Engine localizes a synthetic storm collision along a passage and renders a standalone HTML atlas."""
    spec = VoyageSpec(
        case_id="synthetic_pirate_1718",
        vessel_name="Synthetic Pirate Brig",
        year=1718,
        departure_iso="1718-09-10 12:00",
        origin_name="Open Sea South",
        origin_lat=26.0,
        origin_lon=-72.0,
        destination_name="Open Sea North",
        destination_lat=31.0,
        destination_lon=-68.0,
        profile=ARCHETYPE_2_MAST_SQUARE,
        cruising_speed_knots=5.5,
        no_debris_found=True,
        coeval_storm_hints=[
            {"storm_name": "Test_Hurricane_1718", "eye_lat": 28.5, "eye_lon": -70.0, "v_max_m_s": 50.0, "r_max_km": 45.0}
        ],
        ground_truth_lat=28.5,
        ground_truth_lon=-70.0,
    )
    engine = VoyageInterceptEngine(
        num_tracks=30,
        step_hours=4.0,
        grid_size=45,
        use_real_etopo=False,
        use_real_ibtracs=False,
        use_real_currents=False,
        use_reanalysis=False,
        run_post_strike_drift=False,
    )
    res = engine.run_voyage(spec, rng_seed=7)

    assert res.hypotheses["storm"].weight > 0.6
    assert res.combined.sar_pct > 15.0
    assert res.hypotheses["storm"].area_95_km2 < res.hypotheses["structural"].area_95_km2
    assert res.combined.contained_in_95 is True
    assert res.combined.centroid_error_km is not None and res.combined.centroid_error_km < 160.0
    assert len(res.debris_detectability_profile) >= 4

    out_html = tmp_path / "voyage_atlas.html"
    render_voyage_map_html({spec.case_id: res}, out_html)
    html = out_html.read_text(encoding="utf-8")
    assert "Synthetic Pirate Brig" in html
    assert "H1: Storm Intercept" in html
    assert "H2: Reef / Wreck Traps" in html
    assert "H3: Structural + Neg Ev." in html


def test_anti_leakage_wreck_tree_excludes_blinded_target():
    """Filtered historical wreck density tree must exclude wrecks within exclude_radius_km of ground truth."""
    tree = _build_filtered_wreck_tree(exclude_lat=24.5292, exclude_lon=-82.2525, exclude_radius_km=25.0)
    if tree is None:
        pytest.skip("multi_source_shipwrecks.csv not present locally")
    # Query at excluded point with smaller radius (20 km) must see 0 wrecks
    dens = _query_wreck_density(tree, np.array([24.5292]), np.array([-82.2525]), radius_km=20.0)
    assert float(dens[0]) == 0.0


@pytest.mark.skipif(
    not (resolve_best_bathymetry_path().exists() and resolve_data_path(DEFAULT_IBTRACS_PATH).exists()),
    reason="Local NOAA ETOPO/IBTrACS datasets not downloaded",
)
def test_blinded_zero_lkp_real_ibtracs_intercept():
    """Blinded Zero-LKP test on SS El Faro (2015) detects Hurricane Joaquin and contains true wreck in 95% HPD."""
    assert len(BLINDED_VOYAGE_BENCHMARKS) >= 6
    assert len(UNFOUND_VOYAGE_MYSTERIES) >= 4
    engine = VoyageInterceptEngine(
        num_tracks=60,
        step_hours=3.0,
        grid_size=60,
        use_real_etopo=True,
        use_real_ibtracs=True,
        use_real_currents=True,
        use_reanalysis=False,
        run_post_strike_drift=True,
    )
    res = engine.run_voyage(BLINDED_VOYAGE_BENCHMARKS["ss_el_faro_2015"], rng_seed=42)
    assert any("JOAQUIN" in st["name"].upper() for st in res.active_storms)
    assert res.hypotheses["storm"].weight >= 0.80
    assert res.hypotheses["storm"].sar_pct >= 75.0
    assert res.combined.sar_pct >= 55.0
    assert res.combined.centroid_error_km is not None and res.combined.centroid_error_km < 60.0
    assert res.combined.contained_in_50 is True
    assert res.combined.contained_in_95 is True
