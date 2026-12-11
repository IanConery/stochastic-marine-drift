"""Unit and integration tests for scenario weighting, fate/hazard classifiers, and IBTrACS GNN."""

from pathlib import Path
import numpy as np
import pandas as pd
import pytest

from src.models.convoy_gnn import ConvoyCohesionEvaluator, train_convoy_gnn
from src.models.hybrid_pipeline import run_physics_baseline_scenarios
from src.models.classifiers import (
    run_historical_fate_classification,
    run_noaa_hazard_classification,
    run_scenario_weighting_and_ensembles,
)
from src.modules.data_loaders import resolve_data_path


def test_scenario_weighting_synthetic():
    """Verify scenario rankers produce valid probability simplex weights and reduce drift error."""
    rng = np.random.default_rng(12)
    n = 180
    drifter_ids = [f"D{i // 10:02d}" for i in range(n)]
    u0 = rng.normal(-0.25, 0.25, n)
    v0 = rng.normal(0.15, 0.25, n)
    dt = 24.0 * 3600.0
    true_dx = 0.85 * u0 * dt - 2200.0 + rng.normal(0.0, 1400.0, n)
    true_dy = 0.85 * v0 * dt + 1100.0 + rng.normal(0.0, 1400.0, n)

    gdp = pd.DataFrame({
        "drifter_id": drifter_ids,
        "month": rng.integers(1, 13, n),
        "season_sin": rng.uniform(-1, 1, n),
        "season_cos": rng.uniform(-1, 1, n),
        "duration_hours": np.full(n, 24.0),
        "is_undrogued": rng.integers(0, 2, n),
        "start_lat": rng.uniform(14.0, 28.0, n),
        "start_lon": rng.uniform(-88.0, -65.0, n),
        "start_u_ms": u0,
        "start_v_ms": v0,
        "start_speed_ms": np.hypot(u0, v0),
        "prev_6h_du_ms": rng.normal(0.0, 0.05, n),
        "prev_6h_dv_ms": rng.normal(0.0, 0.05, n),
        "start_sst_c": rng.uniform(24.0, 29.5, n),
        "etopo_depth_m": rng.uniform(200.0, 4000.0, n),
        "seafloor_slope_deg": rng.uniform(0.05, 1.5, n),
        "dist_to_coast_km": rng.uniform(20.0, 250.0, n),
        "ibtracs_annual_storm_rate": rng.uniform(0.3, 0.8, n),
        "active_cyclone_600km": np.zeros(n, dtype=int),
        "active_cyclone_wind_ms": np.zeros(n),
        "region_subbasin": rng.choice(["Western & Southern Caribbean", "Gulf of Mexico"], size=n),
        "true_dx_m": true_dx,
        "true_dy_m": true_dy,
        "partition": ["train" if int(d[1:]) < 14 else "test" for d in drifter_ids],
    })
    baseline = run_physics_baseline_scenarios(gdp)
    res = run_scenario_weighting_and_ensembles(baseline, n_splits=4)

    weights = res["test_weights"]
    assert weights.shape == (40, 3)
    assert np.allclose(weights.sum(axis=1), 1.0, atol=1e-6)
    assert len(res["ranker_comparison_df"]) == 5
    prog = res["progression_df"].set_index("model_variant")
    assert prog.loc["Hybrid (Weighted Physics + Gradient-Boosted Residual)", "mean_error_km"] < prog.loc["Naive Zero-Drift LKP", "mean_error_km"]


def test_fate_and_noaa_hazard_classifiers_synthetic():
    """Verify historical fate and NOAA S-57 hazard classifiers produce valid probabilities and metrics."""
    rng = np.random.default_rng(7)
    n = 160
    fates = rng.choice(["grounded_reef", "foundered_deep", "combat_sunk", "fire_explosion"], size=n)
    wiki = pd.DataFrame({
        "casualty_fate": fates,
        "loss_year": rng.integers(1700, 2020, n),
        "tonnage": rng.uniform(100, 8000, n),
        "armament_guns": rng.uniform(0, 60, n),
        "mast_count": rng.integers(0, 4, n),
        "etopo_depth_m": np.where(fates == "grounded_reef", rng.uniform(2, 15, n), rng.uniform(50, 2000, n)),
        "seafloor_slope_deg": rng.uniform(0.05, 2.0, n),
        "dist_to_coast_km": np.where(fates == "grounded_reef", rng.uniform(0.5, 5, n), rng.uniform(15, 200, n)),
        "ibtracs_annual_storm_rate": rng.uniform(0.2, 0.9, n),
        "ibtracs_site_max_wind_ms": rng.uniform(40, 75, n),
        "macro_archetype": rng.choice(["3_mast_square", "2_mast_fore_aft", "modern_unmasted"], size=n),
        "hull_material": rng.choice(["wood", "steel"], size=n),
        "propulsion_type": rng.choice(["sail", "steam", "motor"], size=n),
        "era": rng.choice(["colonial_sail", "steam_transition", "world_wars", "modern"], size=n),
        "nationality_group": rng.choice(["United States", "United Kingdom", "Spain"], size=n),
        "region_subbasin": rng.choice(["Gulf of Mexico", "Florida Straits & Keys"], size=n),
        "partition": ["train"] * 120 + ["test"] * 40,
    })
    fate_res = run_historical_fate_classification(wiki)
    assert len(fate_res["multiclass_metrics_df"]) == 5
    assert len(fate_res["binary_reef_metrics_df"]) == 5
    assert len(fate_res["pre_loss_multiclass_metrics_df"]) == 5
    assert len(fate_res["pre_loss_binary_reef_metrics_df"]) == 5
    assert "etopo_depth_m" not in fate_res["pre_loss_features"]
    assert fate_res["binary_reef_metrics_df"]["roc_auc"].max() > 0.70

    cats = rng.choice(["dangerous_wreck", "non_dangerous_wreck", "wreck_showing_hull"], size=n)
    ms = pd.DataFrame({
        "noaa_wreck_category": cats,
        "etopo_depth_m": np.where(cats == "wreck_showing_hull", rng.uniform(0, 3, n), rng.uniform(5, 80, n)),
        "seafloor_slope_deg": rng.uniform(0.02, 1.5, n),
        "dist_to_coast_km": rng.uniform(0.5, 60.0, n),
        "ibtracs_storms_150km": rng.integers(30, 160, n),
        "ibtracs_site_max_wind_ms": rng.uniform(45, 75, n),
        "wreck_lat": rng.uniform(18, 32, n),
        "wreck_lon": rng.uniform(-95, -75, n),
        "region_subbasin": rng.choice(["Gulf of Mexico", "Florida Straits & Keys"], size=n),
        "partition": ["train"] * 120 + ["test"] * 40,
    })
    haz_res = run_noaa_hazard_classification(ms)
    assert len(haz_res["metrics_df"]) == 5
    assert haz_res["best_confusion_matrix"].shape == (3, 3)


@pytest.mark.skipif(
    not resolve_data_path("data/raw/environmental/ibtracs.NA.list.v04r01.csv").exists(),
    reason="Local IBTrACS CSV not downloaded",
)
def test_convoy_gnn_real_ibtracs_out_of_sample_validation(tmp_path: Path):
    """Verify Convoy GNN trains on pre-2010 real IBTrACS storms and generalizes to post-2010 storms."""
    evaluator = ConvoyCohesionEvaluator()
    losses = train_convoy_gnn(
        evaluator,
        epochs=15,
        lr=0.015,
        save_path=str(tmp_path / "gnn.pt"),
        ibtracs_path=str(resolve_data_path("data/raw/environmental/ibtracs.NA.list.v04r01.csv")),
    )
    assert losses[-1] < losses[0]
    assert getattr(evaluator, "last_train_scenes", 0) >= 10
    assert getattr(evaluator, "last_val_scenes", 0) >= 4
    assert getattr(evaluator, "last_val_loss", 1.0) < 0.05
