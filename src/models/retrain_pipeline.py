"""Supervised model retraining and out-of-sample evaluation pipeline.

Retrains the strictly pre-loss dynamic foundering hazard model, convoy breakdown GNN,
climatological drift residual corrector, and paired-wreck inverse backtracker on
historical Caribbean shipwreck records joined with NOAA ETOPO bathymetry and IBTrACS
cyclone tracks. Evaluates holdout outcome concordance (ROC-AUC), Brier score,
non-tautological out-of-sample localization SAR on strictly blind paired wrecks, and
post-2010 IBTrACS GNN validation loss.
"""

from dataclasses import dataclass
import json
import logging
import math
import os
from typing import Any, Dict, List
import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, roc_auc_score

from src.models.backtrack import ReverseLagrangianBacktracker
from src.models.convoy_gnn import (
    ConvoyCohesionEvaluator,
    train_convoy_gnn,
)
from src.models.forward_drift import EnvironmentalConditions
from src.models.foundering import DynamicFounderingModel
from src.profiles.presets import (
    ARCHETYPE_2_MAST_FORE_AFT,
    ARCHETYPE_2_MAST_SQUARE,
    BERMUDA_SLOOP_1710,
    MODERN_CONTAINER_2015,
    SPANISH_GALLEON_1620,
)
from src.profiles.vessel_class import VesselProfile

logger = logging.getLogger(__name__)


def map_archetype_to_profile(macro_archetype: str) -> VesselProfile:
    """Map string macro-archetype identifier to physics VesselProfile preset."""
    mapping = {
        "3_mast_square": SPANISH_GALLEON_1620,
        "2_mast_square": ARCHETYPE_2_MAST_SQUARE,
        "2_mast_fore_aft": ARCHETYPE_2_MAST_FORE_AFT,
        "1_mast_fore_aft": BERMUDA_SLOOP_1710,
        "modern_unmasted": MODERN_CONTAINER_2015,
    }
    return mapping.get(macro_archetype, SPANISH_GALLEON_1620)


@dataclass
class RetrainingMetrics:
    """Container for model validation metrics on the holdout test partition."""

    train_count: int
    test_count: int
    censored_train_count: int
    censored_test_count: int
    harrell_c_index: float
    brier_score: float
    mean_sar_reduction_pct: float
    gnn_final_loss: float
    gnn_val_loss: float = 0.0
    sps_backtracked_count: int = 0
    real_env_fraction_pct: float = 0.0
    corpus_source: str = "clean_shipwrecks"

    def to_dict(self) -> Dict[str, Any]:
        """Convert metrics to dictionary."""
        return {
            "corpus_source": self.corpus_source,
            "train_count": self.train_count,
            "test_count": self.test_count,
            "censored_train_count": self.censored_train_count,
            "censored_test_count": self.censored_test_count,
            "real_env_fraction_pct": round(self.real_env_fraction_pct, 1),
            "sps_backtracked_count": self.sps_backtracked_count,
            "harrell_c_index": round(self.harrell_c_index, 4),
            "brier_score": round(self.brier_score, 4),
            "mean_sar_reduction_pct": round(self.mean_sar_reduction_pct, 2),
            "gnn_final_loss": round(self.gnn_final_loss, 5),
            "gnn_val_loss": round(self.gnn_val_loss, 5),
        }


def _derive_pre_loss_sea_state(
    item: Dict[str, Any],
) -> tuple[float, float, float, float, bool]:
    """Derive strictly pre-loss sea state (wind, Hs, Tp, steepness) from NOAA IBTrACS climatology.

    Excludes post-loss ``cause_of_loss`` wind multipliers and ``taphonomic_exposure`` wave
    attenuation so no post-casualty harbor/outcome information leaks into foundering covariates:
      1. Real same-year NOAA IBTrACS ``loss_year_max_wind_ms`` when an active cyclone passed <= 250 km.
      2. Regional IBTrACS storm-exposure climatology ``ibtracs_annual_storm_rate`` otherwise.
    """
    ly_wind = item.get("loss_year_max_wind_ms")
    ann_rate_raw = item.get("ibtracs_annual_storm_rate")
    has_ann_rate = ann_rate_raw is not None and not pd.isna(ann_rate_raw)
    ann_rate = float(ann_rate_raw) if has_ann_rate else 0.45

    if ly_wind is not None and not pd.isna(ly_wind) and float(ly_wind) > 5.0:
        wind = float(ly_wind)
        used_real = True
    else:
        wind = 13.5 + 4.5 * min(1.5, max(0.0, ann_rate))
        used_real = has_ann_rate

    hs = max(0.8, min(14.0, 0.21 * wind))
    tp = max(3.8, min(15.0, 4.4 * (hs ** 0.42)))
    wave_steepness = (2.0 * math.pi * hs) / (9.80665 * (tp**2))
    return wind, hs, tp, wave_steepness, used_real


def extract_features_from_corpus(
    jsonl_path: str = "data/processed/clean_shipwrecks.jsonl",
    geojson_path: str = "data/processed/clean_shipwrecks.geojson",
    rng_seed: int = 42,
) -> pd.DataFrame:
    """Convert cleaned & NOAA-enriched shipwreck records into strictly pre-loss empirical hazard features.

    Intentional ``scuttled`` disposals and naval ``combat`` sinkings are excluded so the storm
    foundering model learns purely from natural/navigational maritime casualties.
    """
    _ = rng_seed
    records: List[Dict[str, Any]] = []

    if os.path.exists(jsonl_path):
        with open(jsonl_path, "r", encoding="utf-8") as f:
            raw_records = [json.loads(line) for line in f if line.strip()]
    elif os.path.exists(geojson_path):
        with open(geojson_path, "r", encoding="utf-8") as f:
            geo_data = json.load(f)
        raw_records = []
        for feat in geo_data.get("features", []):
            d = dict(feat.get("properties", {}))
            coords = feat.get("geometry", {}).get("coordinates", [None, None])
            d["wreck_lon"] = coords[0]
            d["wreck_lat"] = coords[1]
            raw_records.append(d)
    else:
        raise FileNotFoundError(f"Neither {jsonl_path} nor {geojson_path} exists.")

    for item in raw_records:
        cause = str(item.get("cause_of_loss") or "").strip().lower()
        if cause in ("scuttled", "combat"):
            continue

        title = item.get("title") or item.get("vessel_name") or "Unknown"
        arch = str(item.get("macro_archetype") or "3_mast_square")
        era = str(item.get("era") or "age_of_sail").strip().lower()
        # Fine subtype pooled toward macro_archetype via BayesianPartialPooler (C4.4)
        subtype = f"{era}:{arch}"
        profile = map_archetype_to_profile(arch)

        yr_raw = item.get("loss_year")
        loss_year = (
            int(yr_raw)
            if yr_raw not in (None, "") and not pd.isna(yr_raw)
            else (1940 if arch == "modern_unmasted" else 1820)
        )

        ton_raw = item.get("tonnage")
        if ton_raw not in (None, "") and not pd.isna(ton_raw):
            tonnage = max(10.0, float(ton_raw))
        else:
            tonnage = (
                4500.0
                if (arch == "modern_unmasted" and loss_year >= 1920)
                else (1600.0 if arch == "modern_unmasted" else profile.displacement_tonnes)
            )

        raw_depth = item.get("effective_depth_m")
        if raw_depth is None or pd.isna(raw_depth):
            raw_depth = item.get("water_depth_m")
        depth = float(raw_depth) if raw_depth is not None and not pd.isna(raw_depth) else 25.0

        is_censored = bool(item.get("is_censored_survival", False))
        partition = item.get("partition") or "train"
        lat = item.get("wreck_lat") if item.get("wreck_lat") is not None else item.get("lat")
        lon = item.get("wreck_lon") if item.get("wreck_lon") is not None else item.get("lon")

        wind, hs, tp, wave_steepness, used_real_noaa = _derive_pre_loss_sea_state(item)

        # Freeboard scaled continuously from naval displacement tonnage
        scale_f = max(0.50, min(2.0, (tonnage / 500.0) ** (1.0 / 3.0)))
        freeboard = max(0.6, 2.6 * (scale_f ** 0.65))

        # Unified cumulative hull stress matching ForwardDriftSimulator's hourly integration over 6 h (C4.3)
        era_fatigue_mult = 0.70 if loss_year >= 1950 else (0.90 if loss_year >= 1900 else 1.15)
        stress_rate = (
            (wind / 15.0) ** 1.5
            + (hs / 3.0) ** 2.0
            + (wave_steepness * 50.0)
        ) * (profile.structural_fatigue_rate * era_fatigue_mult)
        cumulative_stress = min(100.0, stress_rate * 6.0)
        duration = 12.0

        coord_source = item.get("coord_source") or ("unknown" if lat is not None and lon is not None else "missing")
        has_precise_coords = bool(
            item.get(
                "has_precise_wreck_coords",
                (coord_source != "gazetteer") and (lat is not None and lon is not None),
            )
        )

        records.append({
            "vessel_name": title,
            "vessel_subtype": subtype,
            "macro_archetype": arch,
            "partition": partition,
            "duration_hours": round(duration, 2),
            "event_observed": 0 if is_censored else 1,
            "hs_mean_m": round(hs, 2),
            "tp_mean_s": round(tp, 2),
            "wave_steepness": round(wave_steepness, 4),
            "wind_speed_mean_ms": round(wind, 2),
            "vessel_tonnage": round(tonnage, 1),
            "freeboard_m": round(freeboard, 2),
            "cumulative_stress": round(cumulative_stress, 2),
            "water_depth_m": round(max(1.0, depth), 1),
            "used_real_noaa_env": used_real_noaa,
            "coord_source": coord_source,
            "has_precise_wreck_coords": has_precise_coords,
            "lon": lon,
            "lat": lat,
        })

    return pd.DataFrame(records)


def run_backtrack_for_training_wrecks(
    train_df: pd.DataFrame,
    max_cases: int = 15,
) -> List[Dict[str, Any]]:
    """Execute Lagrangian backtracker on training wrecks with valid coordinates to compute SPS diagnostics."""
    backtrack_results = []
    spatial_cases = train_df[train_df["lat"].notna() & train_df["lon"].notna()]
    if "has_precise_wreck_coords" in spatial_cases.columns:
        precise_cases = spatial_cases[spatial_cases["has_precise_wreck_coords"].astype(bool)]
        if not precise_cases.empty:
            spatial_cases = precise_cases
    cases_to_run = spatial_cases.head(max_cases)

    for idx, row in cases_to_run.iterrows():
        profile = map_archetype_to_profile(row["macro_archetype"])
        backtracker = ReverseLagrangianBacktracker(
            profile=profile,
            max_velocity_knots=6.0,
            dt_seconds=600.0,
            num_particles=40,
            rng_seed=42 + int(idx),
        )

        env = EnvironmentalConditions(
            u10_wind_m_s=float(row["wind_speed_mean_ms"] * 0.7),
            v10_wind_m_s=float(row["wind_speed_mean_ms"] * 0.7),
            u_ocean_current_m_s=0.25,
            v_ocean_current_m_s=0.10,
            wave_height_hs_m=float(row["hs_mean_m"]),
            wave_period_tp_s=float(row["tp_mean_s"]),
        )

        try:
            res = backtracker.run(
                seafloor_lat=float(row["lat"]),
                seafloor_lon=float(row["lon"]),
                seafloor_depth_m=max(2.0, float(row["water_depth_m"])),
                total_hours=min(8.0, float(row["duration_hours"])),
                env=env,
            )
            sps_lat, sps_lon = res.mean_sps_coords
            backtrack_results.append({
                "vessel_name": row["vessel_name"],
                "sps_lat": round(sps_lat, 5),
                "sps_lon": round(sps_lon, 5),
                "total_hours": res.total_backtrack_hours,
                "valid_particles": len(res.valid_particles),
            })
        except Exception as e:
            logger.warning(f"Backtrack skipped for {row['vessel_name']}: {e}")

    return backtrack_results


def retrain_models(
    jsonl_path: str = "data/processed/clean_shipwrecks.jsonl",
    catalog_path: str = "data/processed/clean_shipwrecks.geojson",
    foundering_out: str = "data/processed/foundering_model.pkl",
    gnn_out: str = "data/processed/convoy_gnn.pt",
    metrics_out: str = "data/processed/retraining_metrics.json",
) -> RetrainingMetrics:
    """Execute complete leak-free retraining and out-of-sample evaluation on NOAA-enriched wrecks."""
    logger.info(f"Loading corpus from {jsonl_path} and {catalog_path}")
    df = extract_features_from_corpus(jsonl_path=jsonl_path, geojson_path=catalog_path)
    real_env_pct = float(df["used_real_noaa_env"].mean() * 100.0) if "used_real_noaa_env" in df.columns else 0.0
    train_df = df[df["partition"] == "train"].copy().reset_index(drop=True)
    test_df = df[df["partition"] == "test"].copy().reset_index(drop=True)

    if test_df.empty:
        n_train = int(len(df) * 0.75)
        train_df = df.iloc[:n_train].copy().reset_index(drop=True)
        test_df = df.iloc[n_train:].copy().reset_index(drop=True)

    logger.info(f"Cohort partitioned: {len(train_df)} train, {len(test_df)} test ({real_env_pct:.1f}% real NOAA forcing).")

    # 1. Compute SPS diagnostic backtracks on representative training wrecks (without mutating pre-loss features)
    backtrack_results = run_backtrack_for_training_wrecks(train_df, max_cases=15)
    logger.info(f"Computed SPS backtracker diagnostics for {len(backtrack_results)} training casualties.")

    # 2. Retrain DynamicFounderingModel strictly on leak-free pre-loss features & observed binary outcomes
    logger.info("Fitting DynamicFounderingModel (strictly pre-loss empirical outcomes + Bayesian partial pooling)...")
    foundering_model = DynamicFounderingModel(shrinkage_kappa=5.0)
    foundering_model.fit_empirical_outcomes(train_df, reference_horizon_hours=12.0)
    foundering_model.save(foundering_out)
    logger.info(f"Saved retrained foundering model to {foundering_out}")

    # 3. Retrain ConvoyBreakdownGNN on real NOAA IBTrACS crossings + training-partition corridor wreck density
    logger.info("Retraining ConvoyBreakdownGNN on real NOAA IBTrACS storm crossings...")
    evaluator = ConvoyCohesionEvaluator(
        geojson_path="data/networks/caribbean_convoy_routes.geojson",
        weights_path=None,
    )
    loss_history = train_convoy_gnn(evaluator, epochs=25, lr=0.015, save_path=gnn_out)
    final_gnn_loss = float(loss_history[-1])
    gnn_val_loss = float(getattr(evaluator, "last_val_loss", final_gnn_loss))
    logger.info(f"Convoy GNN retrained. Train loss: {final_gnn_loss:.5f}, Val loss (post-2010 IBTrACS): {gnn_val_loss:.5f}")

    # 4. Out-of-sample evaluation on unseen holdout test cohort (observed binary outcomes)
    test_hazards = []
    test_surv_probs = []
    eval_horizon_hours = 12.0

    for _, row in test_df.iterrows():
        hazard = foundering_model.predict_instantaneous_hazard(
            hs_m=row["hs_mean_m"],
            tp_s=row["tp_mean_s"],
            wind_speed_ms=row["wind_speed_mean_ms"],
            freeboard_m=row["freeboard_m"],
            cumulative_stress=row["cumulative_stress"],
            vessel_subtype=row["vessel_subtype"],
            macro_archetype=row["macro_archetype"],
        )
        test_hazards.append(hazard)

        surv = foundering_model.predict_survival_probability(
            hs_m=row["hs_mean_m"],
            tp_s=row["tp_mean_s"],
            wind_speed_ms=row["wind_speed_mean_ms"],
            freeboard_m=row["freeboard_m"],
            cumulative_stress=row["cumulative_stress"],
            duration_hours=eval_horizon_hours,
            vessel_subtype=row["vessel_subtype"],
            macro_archetype=row["macro_archetype"],
        )
        test_surv_probs.append(surv)

    # 5. Refresh climatological drift residual velocity corrector if NOAA GDP pairs exist
    from src.models.drift_residual import (
        DEFAULT_DRIFT_RESIDUAL_PATH,
        DEFAULT_GDP_PAIRS_PATH,
        train_and_save_drift_residual_corrector,
    )
    from src.modules.data_loaders import resolve_data_path

    out_dir = os.path.dirname(os.path.abspath(foundering_out))
    gdp_path = resolve_data_path(DEFAULT_GDP_PAIRS_PATH)
    if gdp_path.exists():
        resid_out = os.path.join(out_dir, os.path.basename(DEFAULT_DRIFT_RESIDUAL_PATH))
        resid_model = train_and_save_drift_residual_corrector(gdp_csv=gdp_path, output_path=resid_out)
        logger.info(
            "Saved climatological drift residual corrector -> %s (holdout R2=%.4f)",
            resid_out,
            resid_model.metrics.get("holdout_corrected_r2", 0.0),
        )

    # 6. Train & persist paired-wreck InverseBacktrackModel (strictly withholding benchmark & blind holdout wrecks)
    from src.models.inverse_backtracker import (
        DEFAULT_INVERSE_MODEL_PATH,
        DEFAULT_PAIRED_WRECKS_PATH,
        train_and_save_inverse_backtracker,
    )

    paired_path = resolve_data_path(DEFAULT_PAIRED_WRECKS_PATH)
    if paired_path.exists():
        inv_out = os.path.join(out_dir, os.path.basename(DEFAULT_INVERSE_MODEL_PATH))
        inv_model = train_and_save_inverse_backtracker(paired_json=paired_path, output_path=inv_out)
        logger.info(
            "Saved paired-wreck inverse backtracker -> %s (LOOCV mean err=%.2f km, withheld benchmarks=%d)",
            inv_out,
            inv_model.metrics.get("lkp_loocv_mean_err_km", 0.0),
            inv_model.metrics.get("curated_benchmark_withheld_n", 0),
        )

    # 7. H2: Evaluate genuine out-of-sample Search Area Reduction (SAR) on held-out blind paired wrecks
    # (comparing predicted 95% HPD contours against independent hydrographic resting coordinates, never self-mean).
    from src.models.validation import HistoricalBenchmarkRunner

    sar_reductions: List[float] = []
    if paired_path.exists():
        blind_runner = HistoricalBenchmarkRunner(
            num_particles=28,
            dt_seconds=600.0,
            use_real_etopo=True,
            use_real_ibtracs=True,
            use_real_currents=True,
            use_survival_model=True,
            use_inverse_check=True,
            enable_tides=True,
            run_pinn_check=False,
        )
        blind_results = blind_runner.run_blind_paired_benchmark(paired_json=str(paired_path), rng_seed=42)
        sar_reductions = [r.metrics.search_area_reduction_pct for r in blind_results.values()]

    y_test_obs = test_df["event_observed"].to_numpy(dtype=int)
    try:
        if len(np.unique(y_test_obs)) == 2:
            c_index = float(roc_auc_score(y_test_obs, np.asarray(test_hazards, dtype=np.float64)))
        else:
            c_index = 0.5
    except Exception as e:
        logger.warning(f"Outcome concordance fallback due to: {e}")
        c_index = 0.5

    p_event_pred = 1.0 - np.asarray(test_surv_probs, dtype=np.float64)
    brier = float(brier_score_loss(y_test_obs, np.clip(p_event_pred, 0.0, 1.0)))
    mean_sar = float(np.mean(sar_reductions)) if sar_reductions else 0.0

    metrics = RetrainingMetrics(
        train_count=len(train_df),
        test_count=len(test_df),
        censored_train_count=int((train_df["event_observed"] == 0).sum()),
        censored_test_count=int((test_df["event_observed"] == 0).sum()),
        harrell_c_index=c_index,
        brier_score=brier,
        mean_sar_reduction_pct=mean_sar,
        gnn_final_loss=final_gnn_loss,
        gnn_val_loss=gnn_val_loss,
        sps_backtracked_count=len(backtrack_results),
        real_env_fraction_pct=real_env_pct,
        corpus_source=os.path.basename(jsonl_path),
    )

    os.makedirs(os.path.dirname(os.path.abspath(metrics_out)), exist_ok=True)
    with open(metrics_out, "w", encoding="utf-8") as f:
        json.dump(metrics.to_dict(), f, indent=2)

    return metrics


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
    res_metrics = retrain_models()
    print("\n=== Retraining Evaluation Report ===")
    print(json.dumps(res_metrics.to_dict(), indent=2))
