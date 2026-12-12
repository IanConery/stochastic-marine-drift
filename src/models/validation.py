"""Historical ground-truth validation suite and missing-shipwreck bi-directional search registry.

Integrates:
  - Canonical YAML case dossiers in `cases/benchmarks/*.yaml` and `cases/missing/<case_id>/dossier.yaml`
  - NOAA ETOPO 2022 30s / ETOPO1 bathymetry and 10m vector coastlines
  - NOAA IBTrACS v04r01 cyclone tracks (1851-2026) and ERA5 / 20CRv3 reanalysis winds
  - Bathymetric reef grounding (`GROUNDED_ON_REEF`) and deep-water foundering (`FOUNDERED` + 3D descent)
  - Coupled Forward ∩ Backward Bayesian KDE closure from independent downstream archival evidence
  - Continuous Physics-Informed Neural ODE (`PhysicsInformedNeuralODE`) reverse-path continuity checks
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import numpy as np

from src.ingest.schemas import EpistemicPrior
from src.models.bidirectional_search import (
    BiDirectionalSearchEngine,
    BiDirectionalSearchResult,
    DownstreamEvidence,
    NegativeSurveyZone,
    SearchHypothesis,
)
from src.models.post_depositional import PostDepositionalDispersalModel, PostDepositionalSiteState
from src.modules.data_loaders import REPO_ROOT
from src.modules.extreme_event import TropicalCyclone
from src.profiles.presets import (
    FLOATING_DEBRIS_PROFILE,
    IRON_MAIL_STEAMER_1867,
    SPANISH_PASSENGER_STEAMER_1919,
    STEAM_SIDEWHEELER_1857,
    T2_SULPHUR_TANKER_1963,
    USN_COLLIER_1918,
)
from src.profiles.vessel_class import VesselProfile
from src.utils.metrics import (
    BenchmarkMetrics,
    compute_centroid_error,
)

__all__ = [
    "ATOCHA_1622",
    "CaseBenchmarkResult",
    "EL_CAZADOR_1784",
    "EXPANDED_HISTORICAL_BENCHMARKS",
    "FLOATING_DEBRIS_PROFILE",
    "HISTORICAL_BENCHMARKS",
    "HMS_FOWEY_1748",
    "HMS_LOOE_1744",
    "HistoricalBenchmarkRunner",
    "HistoricalWreckTarget",
    "IRON_MAIL_STEAMER_1867",
    "MISSING_1715_FLEET_CONSORT",
    "MISSING_HISTORICAL_WRECKS",
    "MISSING_HMS_ATALANTA_1880",
    "MISSING_MARINE_SULPHUR_QUEEN_1963",
    "MISSING_SS_SYLVIA_L_OSSA_1976",
    "MISSING_USS_CYCLOPS_1918",
    "MISSING_USS_SEA_HAWK_1919",
    "RMS_RHONE_1867",
    "SANTA_MARGARITA_1622",
    "SPANISH_PASSENGER_STEAMER_1919",
    "SS_CENTRAL_AMERICA_1857",
    "SS_EL_FARO_2015",
    "SS_VALBANERA_1919",
    "STEAM_SIDEWHEELER_1857",
    "T2_SULPHUR_TANKER_1963",
    "URCA_DE_LIMA_1715",
    "USN_COLLIER_1918",
    "looe_bathymetry",
]


@dataclass(frozen=True)
class HistoricalWreckTarget:
    """Documented archival record for a confirmed historical loss or an undiscovered missing wreck."""

    name: str
    year: int
    profile: VesselProfile
    lkp_lat: float
    lkp_lon: float
    ground_truth_lat: Optional[float]
    ground_truth_lon: Optional[float]
    water_depth_m: float
    drift_duration_hours: float
    naive_uncertainty_radius_nmi: float
    historical_storm: Optional[TropicalCyclone]
    description: str
    u10_wind_m_s: float = -6.0
    v10_wind_m_s: float = 4.0
    u_ocean_current_m_s: float = 0.25
    v_ocean_current_m_s: float = 0.15
    wave_height_hs_m: float = 4.5
    wave_period_tp_s: float = 9.0
    deep_current_u_m_s: float = 0.08
    deep_current_v_m_s: float = -0.04
    bathymetry_source: Optional[Any] = None
    loss_date_iso: Optional[str] = None
    initial_damage_fraction: float = 0.0
    epistemic_prior: Optional[EpistemicPrior] = None
    downstream_evidence: Optional[DownstreamEvidence] = None
    is_missing_target: bool = False
    negative_surveys: Tuple[NegativeSurveyZone, ...] = ()
    alternative_hypotheses: Tuple[SearchHypothesis, ...] = ()
    primary_hypothesis_weight: float = 1.0
    source_citations: Tuple[Dict[str, Any], ...] = ()
    psychology_config: Optional[Any] = None


def looe_bathymetry(lat: float, lon: float) -> float:
    """Localized bathymetric reef shoaling fallback for Looe Key Sanctuary."""
    if lat <= 24.55 and lon <= -81.40:
        return 4.0
    return 60.0


# -------------------------------------------------------------------------
# Canonical YAML Registry Loading (cases/benchmarks/*.yaml & cases/missing/<case_id>/dossier.yaml)
# -------------------------------------------------------------------------

_BENCHMARK_YAML_MAP: Dict[str, str] = {
    "atocha": "atocha_1622.yaml",
    "santa_margarita": "santa_margarita_1622.yaml",
    "urca_de_lima": "urca_de_lima_1715.yaml",
    "hms_looe": "hms_looe_1744.yaml",
    "hms_fowey": "hms_fowey_1748.yaml",
    "el_cazador": "el_cazador_1784.yaml",
    "ss_central_america": "ss_central_america_1857.yaml",
    "rms_rhone": "rms_rhone_1867.yaml",
    "ss_valbanera": "ss_valbanera_1919.yaml",
    "el_faro": "ss_el_faro_2015.yaml",
}

_MISSING_YAML_MAP: Dict[str, str] = {
    "marine_sulphur_queen_1963": "marine_sulphur_queen_1963/dossier.yaml",
    "plate_fleet_1715_consort": "plate_fleet_1715_consort/dossier.yaml",
    "uss_cyclops_1918": "uss_cyclops_1918/dossier.yaml",
    "uss_sea_hawk_1919": "uss_sea_hawk_1919/dossier.yaml",
    "hms_atalanta_1880": "hms_atalanta_1880/dossier.yaml",
    "ss_sylvia_l_ossa_1976": "ss_sylvia_l_ossa_1976/dossier.yaml",
    "san_miguel_1551": "san_miguel_1551/dossier.yaml",
    "nuestra_senora_del_juncal_1631": "nuestra_senora_del_juncal_1631/dossier.yaml",
    "santisima_trinidad_1711": "santisima_trinidad_1711/dossier.yaml",
    "hms_persian_1813": "hms_persian_1813/dossier.yaml",
    "ss_cubadist_1920": "ss_cubadist_1920/dossier.yaml",
    "im_alone_1929": "im_alone_1929/dossier.yaml",
}


def _load_target_from_yaml(subdir: str, filename: str) -> HistoricalWreckTarget:
    """Load a canonical HistoricalWreckTarget directly from `cases/<subdir>/<filename>`."""
    from src.ingest.dossier import load_dossier

    yaml_path: Path = REPO_ROOT / "cases" / subdir / filename
    return load_dossier(yaml_path).to_historical_wreck_target()


EXPANDED_HISTORICAL_BENCHMARKS: Dict[str, HistoricalWreckTarget] = {
    key: _load_target_from_yaml("benchmarks", fname)
    for key, fname in _BENCHMARK_YAML_MAP.items()
}

ATOCHA_1622 = EXPANDED_HISTORICAL_BENCHMARKS["atocha"]
SANTA_MARGARITA_1622 = EXPANDED_HISTORICAL_BENCHMARKS["santa_margarita"]
URCA_DE_LIMA_1715 = EXPANDED_HISTORICAL_BENCHMARKS["urca_de_lima"]
HMS_LOOE_1744 = EXPANDED_HISTORICAL_BENCHMARKS["hms_looe"]
HMS_FOWEY_1748 = EXPANDED_HISTORICAL_BENCHMARKS["hms_fowey"]
EL_CAZADOR_1784 = EXPANDED_HISTORICAL_BENCHMARKS["el_cazador"]
SS_CENTRAL_AMERICA_1857 = EXPANDED_HISTORICAL_BENCHMARKS["ss_central_america"]
RMS_RHONE_1867 = EXPANDED_HISTORICAL_BENCHMARKS["rms_rhone"]
SS_VALBANERA_1919 = EXPANDED_HISTORICAL_BENCHMARKS["ss_valbanera"]
SS_EL_FARO_2015 = EXPANDED_HISTORICAL_BENCHMARKS["el_faro"]

HISTORICAL_BENCHMARKS: Dict[str, HistoricalWreckTarget] = {
    "atocha": ATOCHA_1622,
    "santa_margarita": SANTA_MARGARITA_1622,
    "hms_looe": HMS_LOOE_1744,
    "el_faro": SS_EL_FARO_2015,
}

MISSING_HISTORICAL_WRECKS: Dict[str, HistoricalWreckTarget] = {
    key: _load_target_from_yaml("missing", fname)
    for key, fname in _MISSING_YAML_MAP.items()
}

MISSING_MARINE_SULPHUR_QUEEN_1963 = MISSING_HISTORICAL_WRECKS["marine_sulphur_queen_1963"]
MISSING_1715_FLEET_CONSORT = MISSING_HISTORICAL_WRECKS["plate_fleet_1715_consort"]
MISSING_USS_CYCLOPS_1918 = MISSING_HISTORICAL_WRECKS["uss_cyclops_1918"]
MISSING_USS_SEA_HAWK_1919 = MISSING_HISTORICAL_WRECKS["uss_sea_hawk_1919"]
MISSING_HMS_ATALANTA_1880 = MISSING_HISTORICAL_WRECKS["hms_atalanta_1880"]
MISSING_SS_SYLVIA_L_OSSA_1976 = MISSING_HISTORICAL_WRECKS["ss_sylvia_l_ossa_1976"]


# -------------------------------------------------------------------------
# Result Container & Benchmark Runner
# -------------------------------------------------------------------------


@dataclass
class CaseBenchmarkResult:
    """Complete simulation trajectory history, metrics, bi-directional closure, and site formation."""

    target: HistoricalWreckTarget
    metrics: BenchmarkMetrics
    post_depositional_site: Optional[PostDepositionalSiteState]
    seafloor_lats: List[float]
    seafloor_lons: List[float]
    bidirectional: Optional[BiDirectionalSearchResult] = None

    def to_dict(self) -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            "target": {
                "name": self.target.name,
                "year": self.target.year,
                "water_depth_m": self.target.water_depth_m,
                "is_missing_target": self.target.is_missing_target,
                "ground_truth": (
                    {
                        "lat": round(self.target.ground_truth_lat, 5),
                        "lon": round(self.target.ground_truth_lon, 5),
                    }
                    if self.target.ground_truth_lat is not None and self.target.ground_truth_lon is not None
                    else None
                ),
            },
            "metrics": self.metrics.to_dict(),
            "post_depositional": (
                self.post_depositional_site.summary() if self.post_depositional_site else None
            ),
        }
        if self.bidirectional is not None:
            payload["bidirectional"] = self.bidirectional.summary_row()
        return payload


class HistoricalBenchmarkRunner:
    """Executes real-bathymetry, real-storm Forward ∩ Backward historical benchmarks & missing-wreck searches."""

    def __init__(
        self,
        num_particles: int = 50,
        dt_seconds: float = 300.0,
        use_real_etopo: bool = True,
        use_real_ibtracs: bool = True,
        use_real_currents: bool = True,
        use_survival_model: bool = True,
        use_drift_residual: bool = False,
        use_inverse_check: bool = True,
        enable_tides: bool = True,
        run_pinn_check: bool = True,
        crew_psychology_mode: Optional[str] = None,
    ) -> None:
        self.num_particles = num_particles
        self.dt_seconds = dt_seconds
        self.crew_psychology_mode = crew_psychology_mode
        self.engine = BiDirectionalSearchEngine(
            num_particles=num_particles,
            dt_seconds=dt_seconds,
            use_real_etopo=use_real_etopo,
            use_real_ibtracs=use_real_ibtracs,
            use_real_currents=use_real_currents,
            use_survival_model=use_survival_model,
            use_drift_residual=use_drift_residual,
            use_inverse_check=use_inverse_check,
            enable_tides=enable_tides,
            run_pinn_check=run_pinn_check,
        )

    def run_case(
        self,
        target: HistoricalWreckTarget,
        rng_seed: int = 42,
        run_forensic_roundtrip: bool = False,
    ) -> CaseBenchmarkResult:
        """Execute end-to-end Forward ∩ Backward simulation for a historical target or missing wreck."""
        bi_res = self.engine.run_search(
            case_name=target.name,
            year=target.year,
            profile=target.profile,
            lkp_lat=target.lkp_lat,
            lkp_lon=target.lkp_lon,
            drift_duration_hours=target.drift_duration_hours,
            naive_uncertainty_radius_nmi=target.naive_uncertainty_radius_nmi,
            water_depth_m=target.water_depth_m,
            u10_wind_m_s=target.u10_wind_m_s,
            v10_wind_m_s=target.v10_wind_m_s,
            u_ocean_current_m_s=target.u_ocean_current_m_s,
            v_ocean_current_m_s=target.v_ocean_current_m_s,
            wave_height_hs_m=target.wave_height_hs_m,
            wave_period_tp_s=target.wave_period_tp_s,
            deep_current_u_m_s=target.deep_current_u_m_s,
            deep_current_v_m_s=target.deep_current_v_m_s,
            initial_damage_fraction=target.initial_damage_fraction,
            prior=target.epistemic_prior,
            loss_date_iso=target.loss_date_iso,
            historical_storm=target.historical_storm,
            bathymetry_source=target.bathymetry_source,
            downstream_evidence=target.downstream_evidence,
            negative_surveys=target.negative_surveys,
            alternative_hypotheses=target.alternative_hypotheses,
            primary_hypothesis_weight=target.primary_hypothesis_weight,
            ground_truth_lat=target.ground_truth_lat,
            ground_truth_lon=target.ground_truth_lon,
            run_forensic_roundtrip=run_forensic_roundtrip,
            rng_seed=rng_seed,
            psychology_config=target.psychology_config,
            crew_psychology_mode=self.crew_psychology_mode,
        )

        # Use joint KDE posterior samples if bi-directional overlap succeeded; else forward terminal cloud
        if bi_res.kde_closure is not None and bi_res.kde_closure.has_overlap:
            seafloor_lats = bi_res.kde_closure.joint_sample_lats
            seafloor_lons = bi_res.kde_closure.joint_sample_lons
        else:
            term = [p for p in bi_res.forward_result.particles if p.is_terminal]
            use_p = term if len(term) >= 5 else bi_res.forward_result.particles
            seafloor_lats = [p.seafloor_lat if p.seafloor_lat is not None else p.lat for p in use_p]
            seafloor_lons = [p.seafloor_lon if p.seafloor_lon is not None else p.lon for p in use_p]

        c_lat = bi_res.final_map_lat
        c_lon = bi_res.final_map_lon
        area_95_km2 = bi_res.final_area_95_km2
        naive_area_km2 = bi_res.naive_search_area_km2
        sar_pct = bi_res.final_sar_pct

        # H1: Containment and search-area reduction come strictly from the identical 2D KDE HPD posterior
        if target.ground_truth_lat is not None and target.ground_truth_lon is not None:
            err_km, err_nmi = compute_centroid_error(c_lat, c_lon, target.ground_truth_lat, target.ground_truth_lon)
            in_50 = bool(bi_res.final_in_50)
            in_80 = bool(bi_res.final_in_80)
            in_95 = bool(bi_res.final_in_95)
            t_lat, t_lon = target.ground_truth_lat, target.ground_truth_lon
        else:
            err_km = err_nmi = 0.0
            in_50 = in_80 = in_95 = False
            t_lat, t_lon = c_lat, c_lon

        metrics = BenchmarkMetrics(
            case_name=target.name,
            target_lat=t_lat,
            target_lon=t_lon,
            map_centroid_lat=c_lat,
            map_centroid_lon=c_lon,
            centroid_error_km=err_km,
            centroid_error_nmi=err_nmi,
            contained_in_50_pct=in_50,
            contained_in_80_pct=in_80,
            contained_in_95_pct=in_95,
            naive_search_area_km2=naive_area_km2,
            model_search_area_95_km2=area_95_km2,
            search_area_reduction_pct=sar_pct,
        )

        # Post-depositional multi-century storm dispersal using strictly post-loss 1851-2026 IBTrACS storms
        from src.models.bidirectional_search import get_cached_ibtracs
        from src.modules.data_loaders import extract_site_storm_chronology

        post_model = PostDepositionalDispersalModel()
        storms_chrono: List[TropicalCyclone] = []
        tracks_df = get_cached_ibtracs()
        if tracks_df is not None and not tracks_df.empty:
            start_yr = max(target.year, 1851) if target.loss_date_iso else max(target.year + 1, 1851)
            after_ts = target.loss_date_iso if target.year >= 1851 else None
            ibtracs_chrono = extract_site_storm_chronology(
                tracks_df=tracks_df,
                lat=c_lat,
                lon=c_lon,
                start_year=start_yr,
                max_dist_km=150.0,
                min_wind_ms=33.0,
                after_iso_time=after_ts,
            )
            storms_chrono.extend(ibtracs_chrono)
        elif target.year < 1851 and target.historical_storm is not None:
            # Offline synthetic fallback only when IBTrACS catalog is unavailable
            storms_chrono.append(target.historical_storm)

        post_site = post_model.simulate_storm_chronology(
            initial_touchdown_lat=c_lat,
            initial_touchdown_lon=c_lon,
            water_depth_m=max(2.0, bi_res.mean_predicted_depth_m or target.water_depth_m),
            year_of_loss=target.year,
            historical_storms=storms_chrono,
        )

        return CaseBenchmarkResult(
            target=target,
            metrics=metrics,
            post_depositional_site=post_site,
            seafloor_lats=seafloor_lats,
            seafloor_lons=seafloor_lons,
            bidirectional=bi_res,
        )

    def run_all(self, rng_seed: int = 42) -> Dict[str, CaseBenchmarkResult]:
        """Execute the classic 4 curated historical benchmarks (backward-compatible API)."""
        return {k: self.run_case(t, rng_seed=rng_seed) for k, t in HISTORICAL_BENCHMARKS.items()}

    def run_expanded(
        self,
        rng_seed: int = 42,
        run_forensic_roundtrip: bool = True,
    ) -> Dict[str, CaseBenchmarkResult]:
        """Execute all 10 expanded Caribbean & Western Atlantic historical ground-truth benchmarks."""
        return {
            k: self.run_case(t, rng_seed=rng_seed, run_forensic_roundtrip=run_forensic_roundtrip)
            for k, t in EXPANDED_HISTORICAL_BENCHMARKS.items()
        }

    def run_missing_wrecks(self, rng_seed: int = 42) -> Dict[str, CaseBenchmarkResult]:
        """Execute forward + backward search narrowing on all 6 undiscovered historical shipwreck cases."""
        return {
            k: self.run_case(t, rng_seed=rng_seed, run_forensic_roundtrip=False)
            for k, t in MISSING_HISTORICAL_WRECKS.items()
        }

    def run_blind_paired_benchmark(
        self,
        paired_json: str = "data/paired_found_wrecks.json",
        rng_seed: int = 42,
    ) -> Dict[str, CaseBenchmarkResult]:
        """Execute a strictly blind, un-tuned out-of-sample localization benchmark on untouched found wrecks.

        Uses uniform non-tuned priors (Tier-2 spatial std = 4.0 nmi, naive radius = 20 nmi,
        drift duration = prior anchor duration, zero downstream debris clues) paired solely with real
        date-specific ERA5/20CRv3 winds, NOAA ETOPO 2022 30s bathymetry, 10m coastlines, AOML/HYCOM
        currents, and the inverse backtracker fitted strictly without the blind holdout or benchmark cases.
        """
        from src.models.inverse_backtracker import load_paired_found_wrecks
        from src.modules.reanalysis import _derive_wind_sea_state

        pairs = load_paired_found_wrecks(paired_json)
        blind = [w for w in pairs if w.benchmark_role == "blind_holdout"]
        results: Dict[str, CaseBenchmarkResult] = {}
        for idx, w in enumerate(blind):
            u10 = w.u10_wind_m_s if w.u10_wind_m_s is not None else -6.0
            v10 = w.v10_wind_m_s if w.v10_wind_m_s is not None else -1.5
            hs, tp, _ = _derive_wind_sea_state(u10, v10)
            drift_h = max(1.0, w.drift_hours_est) if w.anchor_type == "lkp" else 1.5
            target = HistoricalWreckTarget(
                name=w.vessel_name,
                year=w.year,
                loss_date_iso=w.loss_date_iso,
                profile=w.profile,
                lkp_lat=w.anchor_lat,
                lkp_lon=w.anchor_lon,
                ground_truth_lat=w.resting_lat,
                ground_truth_lon=w.resting_lon,
                water_depth_m=w.water_depth_m,
                drift_duration_hours=drift_h,
                naive_uncertainty_radius_nmi=20.0,
                historical_storm=None,
                description=w.anchor_source,
                u10_wind_m_s=u10,
                v10_wind_m_s=v10,
                wave_height_hs_m=hs,
                wave_period_tp_s=tp,
                initial_damage_fraction=0.50,
                epistemic_prior=EpistemicPrior(
                    source_credibility_tier=2,
                    provenance_type="hydrographic_paired_sinking_fix",
                    spatial_prior_std_nmi=4.0,
                ),
                downstream_evidence=None,
                is_missing_target=False,
            )
            results[w.wreck_id] = self.run_case(
                target, rng_seed=rng_seed + idx, run_forensic_roundtrip=False
            )
        return results

    def generate_suite_report(self, results: Dict[str, CaseBenchmarkResult]) -> Dict[str, Any]:
        """Generate aggregate benchmark validation report with seafloor termination & bi-directional SAR.

        Containment and centroid error averages are computed strictly over cases that have confirmed
        ground-truth seafloor coordinates; unfound search suites report ``None`` for ground-truth metrics
        rather than a misleading ``0.0%`` containment rate.
        """
        sar_values = [r.metrics.search_area_reduction_pct for r in results.values()]
        gt_results = [
            r for r in results.values()
            if r.target.ground_truth_lat is not None and r.target.ground_truth_lon is not None
        ]
        term_pcts = [
            r.bidirectional.terminal_fraction_pct for r in results.values() if r.bidirectional is not None
        ]

        if gt_results:
            n_gt = len(gt_results)
            in_95_rate: Optional[float] = round(
                (sum(1 for r in gt_results if r.metrics.contained_in_95_pct) / n_gt) * 100.0, 1
            )
            in_80_rate: Optional[float] = round(
                (sum(1 for r in gt_results if r.metrics.contained_in_80_pct) / n_gt) * 100.0, 1
            )
            in_50_rate: Optional[float] = round(
                (sum(1 for r in gt_results if r.metrics.contained_in_50_pct) / n_gt) * 100.0, 1
            )
            mean_err_km: Optional[float] = round(
                float(np.mean([r.metrics.centroid_error_km for r in gt_results])), 2
            )
        else:
            in_95_rate = None
            in_80_rate = None
            in_50_rate = None
            mean_err_km = None

        return {
            "total_benchmark_cases": len(results),
            "verified_ground_truth_cases": len(gt_results),
            "containment_rate_95_pct": in_95_rate,
            "containment_rate_80_pct": in_80_rate,
            "containment_rate_50_pct": in_50_rate,
            "mean_search_area_reduction_pct": round(float(np.mean(sar_values)), 1) if sar_values else 0.0,
            "min_search_area_reduction_pct": round(float(np.min(sar_values)), 1) if sar_values else 0.0,
            "mean_centroid_error_km": mean_err_km,
            "mean_seafloor_termination_pct": round(float(np.mean(term_pcts)), 1) if term_pcts else 0.0,
            "cases": {k: v.to_dict() for k, v in results.items()},
        }

    def to_geojson(self, results: Dict[str, CaseBenchmarkResult]) -> Dict[str, Any]:
        """Export ground truth, LKP, downstream evidence, HPD search polygons, and post-depositional layers."""
        features: List[Dict[str, Any]] = []

        for key, res in results.items():
            t = res.target
            m = res.metrics
            bi = res.bidirectional

            # 1. LKP origin point
            features.append({
                "type": "Feature",
                "geometry": {"type": "Point", "coordinates": [round(t.lkp_lon, 6), round(t.lkp_lat, 6)]},
                "properties": {
                    "case_key": key,
                    "wreck_name": t.name,
                    "year": t.year,
                    "feature_type": "archival_lkp_point",
                },
            })

            # 2. Ground Truth Wreck Point (for documented validation cases)
            if t.ground_truth_lat is not None and t.ground_truth_lon is not None:
                features.append({
                    "type": "Feature",
                    "geometry": {
                        "type": "Point",
                        "coordinates": [round(t.ground_truth_lon, 6), round(t.ground_truth_lat, 6)],
                    },
                    "properties": {
                        "case_key": key,
                        "wreck_name": t.name,
                        "year": t.year,
                        "feature_type": "archaeological_ground_truth_point",
                        "water_depth_m": t.water_depth_m,
                        "description": t.description,
                    },
                })

            # 3. Downstream Archival Evidence Point (if present)
            if t.downstream_evidence is not None:
                ev = t.downstream_evidence
                features.append({
                    "type": "Feature",
                    "geometry": {"type": "Point", "coordinates": [round(ev.lon, 6), round(ev.lat, 6)]},
                    "properties": {
                        "case_key": key,
                        "wreck_name": t.name,
                        "feature_type": "downstream_archival_evidence_point",
                        "hours_after_sink": ev.hours_after_sink,
                        "description": ev.description,
                    },
                })

            # 4. Predicted MAP Centroid Point
            features.append({
                "type": "Feature",
                "geometry": {
                    "type": "Point",
                    "coordinates": [round(m.map_centroid_lon, 6), round(m.map_centroid_lat, 6)],
                },
                "properties": {
                    "case_key": key,
                    "wreck_name": t.name,
                    "year": t.year,
                    "feature_type": "predicted_map_centroid",
                    "centroid_error_km": m.centroid_error_km,
                    "search_area_reduction_pct": m.search_area_reduction_pct,
                    "model_search_area_95_km2": m.model_search_area_95_km2,
                    "terminal_fraction_pct": round(bi.terminal_fraction_pct, 1) if bi else None,
                    "storm_source": bi.storm_source if bi else None,
                    "bathymetry_source": bi.bathymetry_source_label if bi else None,
                },
            })

            # 5. True Non-Rectangular 50%, 80%, and 95% HPD Search Contour Polygons
            # Note: Each item in `polygons` is already a list of rings `[exterior_ring, hole_ring, ...]`
            # (or legacy single ring `[[lon, lat], ...]`), normalized below for valid RFC 7946 GeoJSON.
            emitted_hpd = False
            if bi is not None and bi.kde_closure is not None:
                for lvl_label, area_val, polys in (
                    ("95", bi.kde_closure.area_95_km2, bi.kde_closure.contour_95_polygons),
                    ("80", bi.kde_closure.area_80_km2, bi.kde_closure.contour_80_polygons),
                    ("50", bi.kde_closure.area_50_km2, bi.kde_closure.contour_50_polygons),
                ):
                    if polys:
                        if lvl_label == "95":
                            emitted_hpd = True
                        norm_polys: List[List[List[List[float]]]] = []
                        for p_item in polys:
                            if p_item and isinstance(p_item[0][0], (int, float)):
                                norm_polys.append([p_item])  # single exterior ring
                            elif p_item:
                                norm_polys.append(p_item)  # [exterior_ring, hole1, ...]
                        if not norm_polys:
                            continue
                        geom = (
                            {"type": "Polygon", "coordinates": norm_polys[0]}
                            if len(norm_polys) == 1
                            else {"type": "MultiPolygon", "coordinates": norm_polys}
                        )
                        features.append({
                            "type": "Feature",
                            "geometry": geom,
                            "properties": {
                                "case_key": key,
                                "wreck_name": t.name,
                                "year": t.year,
                                "feature_type": f"search_contour_{lvl_label}_polygon",
                                "hpd_level": int(lvl_label),
                                "area_km2": area_val,
                                "area_95_km2": m.model_search_area_95_km2,
                                "search_area_reduction_pct": m.search_area_reduction_pct,
                            },
                        })
            if not emitted_hpd:
                if bi is not None and bi.kde_closure is not None:
                    la0, la1, lo0, lo1 = bi.kde_closure.contour_95_bbox
                else:
                    la0, la1 = float(np.percentile(res.seafloor_lats, 2.5)), float(np.percentile(res.seafloor_lats, 97.5))
                    lo0, lo1 = float(np.percentile(res.seafloor_lons, 2.5)), float(np.percentile(res.seafloor_lons, 97.5))
                features.append({
                    "type": "Feature",
                    "geometry": {
                        "type": "Polygon",
                        "coordinates": [[
                            [round(lo0, 6), round(la0, 6)],
                            [round(lo1, 6), round(la0, 6)],
                            [round(lo1, 6), round(la1, 6)],
                            [round(lo0, 6), round(la1, 6)],
                            [round(lo0, 6), round(la0, 6)],
                        ]],
                    },
                    "properties": {
                        "case_key": key,
                        "wreck_name": t.name,
                        "year": t.year,
                        "feature_type": "search_contour_95_polygon",
                        "hpd_level": 95,
                        "area_95_km2": m.model_search_area_95_km2,
                        "search_area_reduction_pct": m.search_area_reduction_pct,
                    },
                })

            # 6. Post-depositional site formation features
            if res.post_depositional_site is not None:
                post_gj = res.post_depositional_site.to_geojson()
                for f in post_gj["features"]:
                    f["properties"]["case_key"] = key
                    features.append(f)

        return {"type": "FeatureCollection", "features": features}
