"""Bi-directional Forward ∩ Backward historical shipwreck search & Bayesian spatial closure engine.

Couples:
  1. Forward Monte Carlo drift (`ForwardDriftSimulator`) over real NOAA ETOPO1 bathymetry and
     real NOAA IBTrACS / historical tropical cyclones (genuine reef grounding & 3D deep descent).
  2. Reverse Lagrangian backtracking (`ReverseLagrangianBacktracker`) from independent downstream
     archival evidence (floating debris, survivor lifeboat pick-up, wreckage sighting) — NEVER
     leaking seafloor ground truth into the search phase.
  3. Continuous Physics-Informed Neural ODE (`PhysicsInformedNeuralODE`) reverse path continuity
     check enforcing Navier-Stokes divergence and maximum vessel speed bounds.
  4. Bayesian 2D Gaussian KDE spatial closure: P_joint(x) ∝ P_forward(x) · P_backward(x),
     extracting calibrated 50%/80%/95% Highest Posterior Density (HPD) search contours and true
     Search Area Reduction (SAR %) for both historical validation and missing shipwreck search.
"""

from dataclasses import dataclass, field, replace
import math
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import contourpy
import numpy as np
from scipy.stats import gaussian_kde
import torch

from src.ingest.schemas import EpistemicPrior
from src.models.backtrack import (
    BacktrackSimulationResult,
    IntersectionResult,
    ReverseLagrangianBacktracker,
)
from src.models.drift_residual import DEFAULT_DRIFT_RESIDUAL_PATH, DriftResidualCorrector
from src.models.forward_drift import (
    EnvironmentalConditions,
    ForwardDriftSimulator,
    ForwardSimulationResult,
)
from src.models.foundering import DynamicFounderingModel
from src.models.inverse_backtracker import DEFAULT_INVERSE_MODEL_PATH, InverseBacktrackModel
from src.models.neural_ode import PhysicsInformedNeuralODE
from src.modules.coastal_bathymetry import CompositeBathymetricGrid, attach_coastal_crm_tiles
from src.modules.coastline import get_cached_coastline_mask
from src.modules.collision import BathymetricGrid
from src.modules.current import (
    OceanCurrent3DGrid,
    OceanCurrentGrid,
    compute_total_surface_drift_current,
)
from src.modules.data_loaders import (
    DEFAULT_CURRENTS_PATH,
    DEFAULT_ETOPO_PATH,
    DEFAULT_HYCOM_3D_PATH,
    DEFAULT_IBTRACS_PATH,
    build_ibtracs_storm_track,
    ibtracs_row_to_cyclone,
    load_etopo_bathymetry,
    load_hycom_3d_currents,
    load_ibtracs_tracks,
    load_ocean_currents,
    resolve_best_bathymetry_path,
    resolve_data_path,
)
from src.modules.deep_water import simulate_3d_descent
from src.modules.eddy_currents import HistoricalEddyCurrentProvider
from src.modules.extreme_event import (
    StormTrack,
    TropicalCyclone,
    blend_cyclone_and_ambient_wind,
    cyclone_eye_distance_and_rmw_km,
)
from src.modules.paleoclimate import EraSearchContext
from src.modules.reanalysis import (
    HistoricalReanalysisProvider,
    SubdailyWindWaveSeries,
    _compute_directional_swell_and_wind_sea,
    build_canonical_norte_series,
)
from src.modules.stokes import compute_depth_averaged_stokes_drift
from src.modules.tides import compute_tidal_epoch_hours
from src.modules.wind import wind_speed_and_direction
from src.profiles.vessel_class import VesselProfile
from src.utils.geo import (
    METERS_PER_DEGREE_LAT,
    haversine_distance_m,
    lat_lon_to_meters_offsets,
    meters_to_lat_lon_offsets,
)
from src.utils.metrics import (
    compute_centroid_error,
    compute_containment_status,
    compute_search_area_reduction,
)

# Module-level lazy cache keyed by resolved path so repeated runs avoid re-reading 55 MB IBTrACS CSV or ETOPO NetCDF
_ENV_CACHE: Dict[str, Any] = {}


def get_cached_etopo_grid(etopo_path: str | Path = DEFAULT_ETOPO_PATH) -> Optional[BathymetricGrid]:
    """Load and cache NOAA ETOPO bathymetry fused with 3-arc-second (~90 m) CRM coastal tiles when cached."""
    path = resolve_best_bathymetry_path(etopo_path)
    key = f"etopo:{path.resolve()}"
    if key in _ENV_CACHE:
        return _ENV_CACHE[key]
    if not path.exists():
        return None
    grid = attach_coastal_crm_tiles(load_etopo_bathymetry(path))
    _ENV_CACHE[key] = grid
    return grid


def get_cached_ibtracs(ibtracs_path: str | Path = DEFAULT_IBTRACS_PATH) -> Any:
    """Load and cache the real NOAA IBTrACS North Atlantic track table if present on disk."""
    path = resolve_data_path(ibtracs_path)
    key = f"ibtracs:{path.resolve()}"
    if key in _ENV_CACHE:
        return _ENV_CACHE[key]
    if not path.exists():
        return None
    tracks = load_ibtracs_tracks(path)
    _ENV_CACHE[key] = tracks
    return tracks


DEFAULT_FOUNDERING_MODEL_PATH = "data/processed/foundering_model.pkl"


def get_cached_current_grid(currents_path: str | Path = DEFAULT_CURRENTS_PATH) -> Optional[OceanCurrentGrid]:
    """Load and cache the NOAA AOML monthly surface current climatology grid if present on disk."""
    path = resolve_data_path(currents_path)
    key = f"currents:{path.resolve()}"
    if key in _ENV_CACHE:
        return _ENV_CACHE[key]
    if not path.exists():
        return None
    grid = load_ocean_currents(path)
    _ENV_CACHE[key] = grid
    return grid


def get_cached_hycom_3d_grid(hycom_path: str | Path = DEFAULT_HYCOM_3D_PATH) -> Optional[OceanCurrent3DGrid]:
    """Load and cache the HYCOM GLBy0.08 3D multi-depth current grid if present on disk."""
    path = resolve_data_path(hycom_path)
    key = f"hycom3d:{path.resolve()}"
    if key in _ENV_CACHE:
        return _ENV_CACHE[key]
    if not path.exists():
        return None
    grid = load_hycom_3d_currents(path)
    _ENV_CACHE[key] = grid
    return grid


def get_cached_survival_model(
    model_path: str | Path = DEFAULT_FOUNDERING_MODEL_PATH,
) -> Optional[DynamicFounderingModel]:
    """Load and cache the fitted CoxPH DynamicFounderingModel if present on disk."""
    path = resolve_data_path(model_path)
    key = f"survival:{path.resolve()}"
    if key in _ENV_CACHE:
        return _ENV_CACHE[key]
    if not path.exists():
        return None
    model = DynamicFounderingModel.load(str(path))
    _ENV_CACHE[key] = model
    return model


def get_cached_drift_residual_model(
    model_path: str | Path = DEFAULT_DRIFT_RESIDUAL_PATH,
) -> Optional[DriftResidualCorrector]:
    """Load and cache the fitted DriftResidualCorrector if present on disk."""
    path = resolve_data_path(model_path)
    key = f"drift_resid:{path.resolve()}"
    if key in _ENV_CACHE:
        return _ENV_CACHE[key]
    if not path.exists():
        return None
    model = DriftResidualCorrector.load(path)
    _ENV_CACHE[key] = model
    return model


def get_cached_inverse_backtracker(
    model_path: str | Path = DEFAULT_INVERSE_MODEL_PATH,
) -> Optional[InverseBacktrackModel]:
    """Load and cache the fitted paired-wreck InverseBacktrackModel if present on disk."""
    path = resolve_data_path(model_path)
    key = f"inv_bt:{path.resolve()}"
    if key in _ENV_CACHE:
        return _ENV_CACHE[key]
    if not path.exists():
        return None
    model = InverseBacktrackModel.load(path)
    _ENV_CACHE[key] = model
    return model


def get_cached_eddy_provider() -> HistoricalEddyCurrentProvider:
    """Return cached offline-first HistoricalEddyCurrentProvider."""
    key = "eddy_provider"
    if key not in _ENV_CACHE:
        _ENV_CACHE[key] = HistoricalEddyCurrentProvider(allow_network=False)
    return _ENV_CACHE[key]


def get_cached_reanalysis_provider() -> HistoricalReanalysisProvider:
    """Return cached offline-first HistoricalReanalysisProvider."""
    key = "reanalysis_provider"
    if key not in _ENV_CACHE:
        _ENV_CACHE[key] = HistoricalReanalysisProvider(allow_network=False)
    return _ENV_CACHE[key]


def _parse_month_from_iso(loss_date_iso: Optional[str]) -> Optional[int]:
    """Extract calendar month (1..12) from an ISO date string like '1857-09-12'."""
    if not loss_date_iso:
        return None
    parts = loss_date_iso.strip().split("-")
    if len(parts) >= 2:
        try:
            m = int(parts[1])
            if 1 <= m <= 12:
                return m
        except ValueError:
            return None
    return None


def resolve_historical_cyclone(
    year: int,
    ref_lat: float,
    ref_lon: float,
    loss_date_iso: Optional[str] = None,
    fallback_storm: Optional[Union[TropicalCyclone, StormTrack]] = None,
    max_dist_km: float = 400.0,
    ibtracs_path: str | Path = DEFAULT_IBTRACS_PATH,
) -> Tuple[Optional[Union[TropicalCyclone, StormTrack]], str]:
    """Resolve time-evolving NOAA IBTrACS StormTrack for post-1851 losses, else archival reconstruction.

    `loss_date_iso` may be a date ('YYYY-MM-DD') or exact synoptic timestamp ('YYYY-MM-DD HH:MM').
    """
    if year >= 1851:
        tracks = get_cached_ibtracs(ibtracs_path)
        if tracks is not None and not tracks.empty:
            sub = tracks[tracks["season"] == int(year)]
            if loss_date_iso and not sub.empty:
                ts_prefix = loss_date_iso.strip()
                matched_time = False
                if len(ts_prefix) >= 13:
                    exact_sub = sub[sub["iso_time"].dt.strftime("%Y-%m-%d %H:%M").str.startswith(ts_prefix[:13])]
                    if not exact_sub.empty:
                        sub = exact_sub
                        matched_time = True
                if not matched_time:
                    day_sub = sub[sub["iso_time"].dt.strftime("%Y-%m-%d") == ts_prefix[:10]]
                    if not day_sub.empty:
                        sub = day_sub
                        matched_time = True
                if not matched_time:
                    # Allow +/- 2 day window for archival date uncertainty, never another season
                    import pandas as pd
                    try:
                        target_ts = pd.Timestamp(ts_prefix[:10], tz="UTC")
                        dt_days = (sub["iso_time"] - target_ts).abs().dt.total_seconds() / 86400.0
                        sub = sub[dt_days <= 2.0]
                    except Exception:
                        sub = sub.iloc[0:0]
            if not sub.empty:
                dists = np.array(
                    [
                        haversine_distance_m(ref_lat, ref_lon, float(r.lat), float(r.lon)) / 1000.0
                        for r in sub.itertuples(index=False)
                    ],
                    dtype=np.float64,
                )
                valid_idx = np.where(dists <= max_dist_km)[0]
                if len(valid_idx) > 0:
                    if loss_date_iso:
                        best_i = int(valid_idx[int(np.argmin(dists[valid_idx]))])
                    else:
                        winds = sub.iloc[valid_idx]["wind_ms"].fillna(0.0).to_numpy()
                        best_i = int(valid_idx[int(np.argmax(winds))])
                    row = sub.iloc[best_i]
                    ref_ts = row["iso_time"]
                    if loss_date_iso and len(loss_date_iso.strip()) >= 13:
                        import pandas as pd
                        try:
                            ref_ts = pd.Timestamp(loss_date_iso.strip())
                        except Exception:
                            ref_ts = row["iso_time"]
                    track = build_ibtracs_storm_track(tracks, sid=str(row["sid"]), ref_time=ref_ts)
                    storm_obj: Union[TropicalCyclone, StormTrack] = track if track is not None else ibtracs_row_to_cyclone(row)
                    return storm_obj, f"noaa_ibtracs_track:{row['name']}_{str(ref_ts)[:13]}"

    if fallback_storm is not None:
        return fallback_storm, f"archival_reconstructed:{fallback_storm.storm_name}"
    return None, "none"


@dataclass(frozen=True)
class DownstreamEvidence:
    """Independent downstream archival evidence used to seed reverse-time backtracking (zero ground-truth leakage)."""

    description: str
    lat: float
    lon: float
    hours_after_sink: float
    uncertainty_m: float = 3500.0
    evidence_profile: Optional[VesselProfile] = None


@dataclass(frozen=True)
class NegativeSurveyZone:
    """Prior sonar/magnetometer survey polygon that yielded negative detection, with sensor P_detect."""

    survey_name: str
    detection_probability: float
    polygon_lon_lat: Tuple[Tuple[float, float], ...]
    year: Optional[int] = None
    notes: str = ""

    @classmethod
    def from_bbox_or_polygon(
        cls,
        survey_name: str,
        detection_probability: float = 0.80,
        bbox_lon_lat: Optional[Sequence[float]] = None,
        polygon_lon_lat: Optional[Sequence[Sequence[float]]] = None,
        year: Optional[int] = None,
        notes: str = "",
    ) -> "NegativeSurveyZone":
        """Construct a closed-ring NegativeSurveyZone from `[lon_min, lat_min, lon_max, lat_max]` or `[[lon, lat], ...]`."""
        p_det = min(0.99, max(0.01, float(detection_probability)))
        if polygon_lon_lat and len(polygon_lon_lat) >= 3:
            pts = [(float(pt[0]), float(pt[1])) for pt in polygon_lon_lat]
        elif bbox_lon_lat and len(bbox_lon_lat) == 4:
            lo0, la0, lo1, la1 = (float(v) for v in bbox_lon_lat)
            lo_min, lo_max = min(lo0, lo1), max(lo0, lo1)
            la_min, la_max = min(la0, la1), max(la0, la1)
            pts = [
                (lo_min, la_min),
                (lo_max, la_min),
                (lo_max, la_max),
                (lo_min, la_max),
            ]
        else:
            raise ValueError(f"NegativeSurveyZone '{survey_name}' requires polygon_lon_lat (>=3 pts) or bbox_lon_lat (4 vals).")
        if pts[0] != pts[-1]:
            pts.append(pts[0])
        return cls(
            survey_name=survey_name,
            detection_probability=p_det,
            polygon_lon_lat=tuple(pts),
            year=year,
            notes=notes,
        )

    def contains_grid(self, lon_mesh: np.ndarray, lat_mesh: np.ndarray) -> np.ndarray:
        """Vectorized ray-casting point-in-polygon mask over 2D `(LON, LAT)` meshgrids."""
        ring = self.polygon_lon_lat
        if len(ring) < 4:
            return np.zeros(lon_mesh.shape, dtype=bool)
        xs = np.asarray([p[0] for p in ring], dtype=np.float64)
        ys = np.asarray([p[1] for p in ring], dtype=np.float64)
        inside = np.zeros(lon_mesh.shape, dtype=bool)
        # Fast bounding-box prefilter
        in_bbox = (
            (lon_mesh >= float(xs.min()))
            & (lon_mesh <= float(xs.max()))
            & (lat_mesh >= float(ys.min()))
            & (lat_mesh <= float(ys.max()))
        )
        if not np.any(in_bbox):
            return inside
        qx = lon_mesh[in_bbox]
        qy = lat_mesh[in_bbox]
        sub_in = np.zeros(qx.shape, dtype=bool)
        for i in range(len(ring) - 1):
            x1, y1 = xs[i], ys[i]
            x2, y2 = xs[i + 1], ys[i + 1]
            cond = (y1 > qy) != (y2 > qy)
            if np.any(cond):
                dy = (y2 - y1) if abs(y2 - y1) > 1e-15 else 1e-15
                x_int = (x2 - x1) * (qy - y1) / dy + x1
                sub_in ^= cond & (qx < x_int)
        inside[in_bbox] = sub_in
        return inside


@dataclass(frozen=True)
class SearchHypothesis:
    """Weighted alternative archival LKP / weather / drift scenario for multi-hypothesis mixture search."""

    hypothesis_id: str
    label: str
    weight: float
    lkp_lat: float
    lkp_lon: float
    drift_duration_hours: Optional[float] = None
    prior: Optional[EpistemicPrior] = None
    u10_wind_m_s: Optional[float] = None
    v10_wind_m_s: Optional[float] = None
    source_citation: str = ""


@dataclass
class KDEClosureResult:
    """Calibrated 2D Gaussian KDE joint posterior P_joint(x) ∝ P_fwd(x) · P_bwd(x) and HPD search contours."""

    has_overlap: bool
    map_centroid_lat: float
    map_centroid_lon: float
    area_50_km2: float
    area_80_km2: float
    area_95_km2: float
    forward_area_95_km2: float
    backward_area_95_km2: float
    closure_sar_vs_forward_pct: float
    contour_95_bbox: Tuple[float, float, float, float]  # (lat_min, lat_max, lon_min, lon_max)
    joint_sample_lats: List[float] = field(default_factory=list)
    joint_sample_lons: List[float] = field(default_factory=list)
    # Optional validation fields populated when ground truth is scored post-hoc
    contained_in_50: Optional[bool] = None
    contained_in_80: Optional[bool] = None
    contained_in_95: Optional[bool] = None
    # Grid arrays for Notebook 05 contour plotting
    grid_lats: Optional[np.ndarray] = None
    grid_lons: Optional[np.ndarray] = None
    joint_density: Optional[np.ndarray] = None
    # True non-rectangular HPD contour polygons (each polygon is [exterior_ring, hole_ring, ...])
    contour_50_polygons: List[Any] = field(default_factory=list)
    contour_80_polygons: List[Any] = field(default_factory=list)
    contour_95_polygons: List[Any] = field(default_factory=list)
    bwd_seafloor_lats: List[float] = field(default_factory=list)
    bwd_seafloor_lons: List[float] = field(default_factory=list)
    inverse_check_applied: bool = False
    negative_surveys_applied: int = 0


@dataclass
class BiDirectionalSearchResult:
    """Complete output of coupled Forward + Backward + PINN-ODE + KDE Closure search run."""

    case_name: str
    year: int
    storm_source: str
    bathymetry_source_label: str
    forward_result: ForwardSimulationResult
    backward_result: Optional[BacktrackSimulationResult]
    box_intersection: Optional[IntersectionResult]
    kde_closure: Optional[KDEClosureResult]
    pinn_ode_diagnostics: Optional[Dict[str, float]]
    # Seafloor termination transparency (never silently masks non-sinking simulations)
    grounded_count: int
    foundered_count: int
    still_floating_count: int
    terminal_fraction_pct: float
    mean_predicted_depth_m: float
    # Search area & localization metrics
    naive_search_area_km2: float
    forward_area_95_km2: float
    forward_sar_pct: float
    final_area_95_km2: float
    final_sar_pct: float
    final_map_lat: float
    final_map_lon: float
    # Validation fields (None for genuinely missing / undiscovered wrecks)
    ground_truth_lat: Optional[float] = None
    ground_truth_lon: Optional[float] = None
    forward_centroid_error_km: Optional[float] = None
    final_centroid_error_km: Optional[float] = None
    forward_in_95: Optional[bool] = None
    final_in_50: Optional[bool] = None
    final_in_80: Optional[bool] = None
    final_in_95: Optional[bool] = None
    # Mode 2 forensic round-trip calibration (only run on known wrecks if requested)
    roundtrip_sps_lat: Optional[float] = None
    roundtrip_sps_lon: Optional[float] = None
    roundtrip_lkp_error_km: Optional[float] = None
    current_source_label: str = "scalar"
    survival_model_label: str = "structural_fatigue"
    drift_residual_label: str = "none"
    inverse_check_label: str = "none"
    crew_psychology_mode: str = "off"
    psychology_summary: Optional[Dict[str, Any]] = None
    psychology_comparison: Optional[Dict[str, Any]] = None

    def summary_row(self) -> Dict[str, Any]:
        """Return a flat tabular summary dict for DataFrames and JSON reports."""
        return {
            "case_name": self.case_name,
            "year": self.year,
            "storm_source": self.storm_source,
            "bathymetry": self.bathymetry_source_label,
            "currents": self.current_source_label,
            "survival_model": self.survival_model_label,
            "drift_residual": self.drift_residual_label,
            "inverse_check": self.inverse_check_label,
            "grounded_pct": round(100.0 * self.grounded_count / max(1, self.forward_result.total_count), 1),
            "foundered_pct": round(100.0 * self.foundered_count / max(1, self.forward_result.total_count), 1),
            "terminal_pct": round(self.terminal_fraction_pct, 1),
            "pred_depth_m": round(self.mean_predicted_depth_m, 1),
            "naive_area_km2": round(self.naive_search_area_km2, 1),
            "fwd_area_95_km2": round(self.forward_area_95_km2, 1),
            "fwd_sar_pct": round(self.forward_sar_pct, 2),
            "final_area_95_km2": round(self.final_area_95_km2, 1),
            "final_sar_pct": round(self.final_sar_pct, 2),
            "final_map_lat": round(self.final_map_lat, 5),
            "final_map_lon": round(self.final_map_lon, 5),
            "fwd_err_km": round(self.forward_centroid_error_km, 2) if self.forward_centroid_error_km is not None else None,
            "final_err_km": round(self.final_centroid_error_km, 2) if self.final_centroid_error_km is not None else None,
            "fwd_in_95": self.forward_in_95,
            "final_in_95": self.final_in_95,
            "final_in_80": self.final_in_80,
            "final_in_50": self.final_in_50,
            "pinn_loss_ns": self.pinn_ode_diagnostics.get("loss_ns") if self.pinn_ode_diagnostics else None,
            "roundtrip_lkp_err_km": round(self.roundtrip_lkp_error_km, 2) if self.roundtrip_lkp_error_km is not None else None,
            "crew_psychology_mode": self.crew_psychology_mode,
        }


def _safe_gaussian_kde(
    lons: np.ndarray,
    lats: np.ndarray,
    floor_std_deg: float = 0.035,
    bw_scale: float = 1.20,
) -> gaussian_kde:
    """Build a calibrated 2D Gaussian KDE incorporating bathymetric grid & archival uncertainty floor.

    When particles collapse onto a narrow 1-pixel ETOPO1 reef ridge, raw sample covariance becomes
    severely under-dispersed. Adding the physical measurement/grid covariance floor (~3.8 km,
    reflecting 1-arc-min ETOPO1 resolution + unmodeled mesoscale shear) ensures properly calibrated
    50%/80%/95% HPD containment contours.
    """
    pts = np.vstack([lons, lats])
    rng = np.random.default_rng(0)
    # Convolve particle cloud with physical grid/forcing floor variance via Gaussian jitter
    pts_cal = pts + rng.normal(0.0, floor_std_deg, size=pts.shape)
    try:
        kde = gaussian_kde(pts_cal)
        kde.set_bandwidth(kde.factor * bw_scale)
        return kde
    except np.linalg.LinAlgError:
        pts_cal = pts + rng.normal(0.0, floor_std_deg * 2.0, size=pts.shape)
        kde = gaussian_kde(pts_cal)
        kde.set_bandwidth(kde.factor * bw_scale)
        return kde


def _hpd_area_and_threshold(prob_grid: np.ndarray, cell_area_km2: float, level: float) -> Tuple[float, float]:
    """Compute Highest Posterior Density (HPD) threshold and cumulative area (km^2) for probability mass `level`."""
    flat = prob_grid.ravel()
    total = float(flat.sum())
    if total <= 0.0:
        return 0.0, 0.0
    norm = flat / total
    order = np.argsort(norm)[::-1]
    csum = np.cumsum(norm[order])
    k = int(np.searchsorted(csum, level)) + 1
    k = min(k, len(order))
    threshold = float(norm[order[k - 1]])
    return k * cell_area_km2, threshold


def extract_hpd_contour_polygons(
    grid_lons: np.ndarray,
    grid_lats: np.ndarray,
    prob_grid: np.ndarray,
    threshold: float,
) -> List[List[List[List[float]]]]:
    """Extract RFC 7946 GeoJSON polygon ring lists ``[exterior_ring, hole1, ...]`` for an HPD density threshold."""
    if threshold <= 0.0 or prob_grid.size == 0:
        return []
    norm = prob_grid / max(1e-30, float(prob_grid.sum()))
    # Pad grid by 1 zero cell on all sides so contours touching the bbox close cleanly
    dlon = float(grid_lons[1] - grid_lons[0]) if len(grid_lons) > 1 else 0.01
    dlat = float(grid_lats[1] - grid_lats[0]) if len(grid_lats) > 1 else 0.01
    pad_lons = np.concatenate([[grid_lons[0] - dlon], grid_lons, [grid_lons[-1] + dlon]])
    pad_lats = np.concatenate([[grid_lats[0] - dlat], grid_lats, [grid_lats[-1] + dlat]])
    pad_z = np.pad(norm, pad_width=1, mode="constant", constant_values=0.0)

    cg = contourpy.contour_generator(
        x=pad_lons,
        y=pad_lats,
        z=pad_z,
        fill_type=contourpy.FillType.OuterOffset,
    )
    filled = cg.filled(threshold, float(norm.max()) + 1.0)
    polygons: List[List[List[List[float]]]] = []
    if filled and len(filled) >= 2 and filled[0]:
        for poly_arr, offsets in zip(filled[0], filled[1], strict=True):
            poly_rings: List[List[List[float]]] = []
            for r_idx in range(len(offsets) - 1):
                ring_arr = poly_arr[int(offsets[r_idx]) : int(offsets[r_idx + 1])]
                if len(ring_arr) < 4:
                    continue
                stride = max(1, len(ring_arr) // 90)
                pts = [[round(float(x), 6), round(float(y), 6)] for x, y in ring_arr[::stride]]
                if pts[0] != pts[-1]:
                    pts.append(pts[0])
                if len(pts) >= 4:
                    poly_rings.append(pts)
            if poly_rings:
                polygons.append(poly_rings)
    return polygons


def compute_kde_joint_closure(
    fwd_lats: Sequence[float],
    fwd_lons: Sequence[float],
    bwd_lats: Optional[Sequence[float]] = None,
    bwd_lons: Optional[Sequence[float]] = None,
    true_lat: Optional[float] = None,
    true_lon: Optional[float] = None,
    grid_size: int = 75,
    n_samples: int = 200,
    rng_seed: int = 42,
    inverse_check_fn: Optional[Callable[[np.ndarray, np.ndarray], np.ndarray]] = None,
    inverse_check_weight: float = 0.35,
    negative_surveys: Optional[Sequence[NegativeSurveyZone]] = None,
) -> KDEClosureResult:
    """Compute Bayesian 2D KDE joint posterior P_joint(x) ∝ P_fwd(x) · P_check(x)^alpha · P_bwd(x)^gamma."""
    f_lat = np.asarray(fwd_lats, dtype=np.float64)
    f_lon = np.asarray(fwd_lons, dtype=np.float64)
    has_bwd = bwd_lats is not None and bwd_lons is not None and len(bwd_lats) >= 3
    if has_bwd:
        b_lat = np.asarray(bwd_lats, dtype=np.float64)
        b_lon = np.asarray(bwd_lons, dtype=np.float64)
        all_lat = np.concatenate([f_lat, b_lat])
        all_lon = np.concatenate([f_lon, b_lon])
    else:
        b_lat = f_lat
        b_lon = f_lon
        all_lat = f_lat
        all_lon = f_lon

    pad_lat = max(0.15, 0.22 * float(all_lat.max() - all_lat.min()))
    pad_lon = max(0.15, 0.22 * float(all_lon.max() - all_lon.min()))

    lat_grid = np.linspace(float(all_lat.min()) - pad_lat, float(all_lat.max()) + pad_lat, grid_size)
    lon_grid = np.linspace(float(all_lon.min()) - pad_lon, float(all_lon.max()) + pad_lon, grid_size)
    LON, LAT = np.meshgrid(lon_grid, lat_grid)
    eval_pts = np.vstack([LON.ravel(), LAT.ravel()])

    kde_f = _safe_gaussian_kde(f_lon, f_lat)
    p_f = kde_f(eval_pts).reshape(LAT.shape)
    p_f_norm = p_f / max(1e-30, float(p_f.sum()))

    ref_lat = float(np.mean(all_lat))
    dlat_km = abs(float(lat_grid[1] - lat_grid[0])) * (METERS_PER_DEGREE_LAT / 1000.0)
    dlon_km = abs(float(lon_grid[1] - lon_grid[0])) * (
        METERS_PER_DEGREE_LAT * max(0.05, math.cos(math.radians(ref_lat))) / 1000.0
    )
    cell_area_km2 = max(1e-6, dlat_km * dlon_km)
    fwd_area_95, _ = _hpd_area_and_threshold(p_f_norm, cell_area_km2, 0.95)

    p_cur = p_f_norm.copy()
    inv_applied = False
    if inverse_check_fn is not None and inverse_check_weight > 0.0:
        p_chk = inverse_check_fn(lat_grid, lon_grid)
        if p_chk is not None and p_chk.shape == p_cur.shape:
            p_chk_norm = np.maximum(p_chk, 1e-18)
            p_chk_norm = p_chk_norm / max(1e-30, float(p_chk_norm.sum()))
            # Only apply closed-loop check if overlap with forward cloud is non-trivial
            if float(np.sum(np.sqrt(p_cur * p_chk_norm))) >= 0.05:
                fused = p_cur * np.power(p_chk_norm, inverse_check_weight)
                fsum = float(fused.sum())
                if fsum > 1e-30:
                    p_cur = fused / fsum
                    inv_applied = True

    if has_bwd:
        kde_b = _safe_gaussian_kde(b_lon, b_lat)
        p_b = kde_b(eval_pts).reshape(LAT.shape)
        p_b_norm = p_b / max(1e-30, float(p_b.sum()))
        bwd_area_95, _ = _hpd_area_and_threshold(p_b_norm, cell_area_km2, 0.95)
        bhatt_coeff = float(np.sum(np.sqrt(p_cur * p_b_norm)))
        p_joint_raw = p_cur * np.power(np.maximum(p_b_norm, 1e-30), 0.45)
        joint_sum = float(p_joint_raw.sum())
        has_overlap = bhatt_coeff >= 0.02 and joint_sum > 1e-18
        p_joint = (p_joint_raw / joint_sum) if has_overlap else p_cur
    else:
        bwd_area_95 = 0.0
        has_overlap = inv_applied
        p_joint = p_cur

    neg_applied = 0
    if negative_surveys:
        p_surv = p_joint.copy()
        for surv in negative_surveys:
            mask_s = surv.contains_grid(LON, LAT)
            if np.any(mask_s):
                p_det = min(0.99, max(0.0, float(surv.detection_probability)))
                p_surv = p_surv * np.where(mask_s, 1.0 - p_det, 1.0)
                neg_applied += 1
        surv_sum = float(p_surv.sum())
        if neg_applied > 0 and surv_sum > 1e-30:
            p_joint = p_surv / surv_sum

    area_50, thr_50 = _hpd_area_and_threshold(p_joint, cell_area_km2, 0.50)
    area_80, thr_80 = _hpd_area_and_threshold(p_joint, cell_area_km2, 0.80)
    area_95, thr_95 = _hpd_area_and_threshold(p_joint, cell_area_km2, 0.95)

    polys_50 = extract_hpd_contour_polygons(lon_grid, lat_grid, p_joint, thr_50)
    polys_80 = extract_hpd_contour_polygons(lon_grid, lat_grid, p_joint, thr_80)
    polys_95 = extract_hpd_contour_polygons(lon_grid, lat_grid, p_joint, thr_95)

    max_idx = int(np.argmax(p_joint))
    map_r, map_c = np.unravel_index(max_idx, p_joint.shape)
    map_lat = float(LAT[map_r, map_c])
    map_lon = float(LON[map_r, map_c])

    mask_95 = p_joint >= thr_95
    if np.any(mask_95):
        bbox_95 = (
            float(LAT[mask_95].min()),
            float(LAT[mask_95].max()),
            float(LON[mask_95].min()),
            float(LON[mask_95].max()),
        )
    else:
        bbox_95 = (map_lat, map_lat, map_lon, map_lon)

    rng = np.random.default_rng(rng_seed)
    flat_probs = p_joint.ravel()
    chosen = rng.choice(len(flat_probs), size=n_samples, p=flat_probs / flat_probs.sum())
    sample_lats = LAT.ravel()[chosen].tolist()
    sample_lons = LON.ravel()[chosen].tolist()

    closure_sar_pct = (
        max(0.0, (1.0 - (area_95 / max(1e-6, fwd_area_95))) * 100.0) if (has_overlap or inv_applied) else 0.0
    )

    in_50 = in_80 = in_95 = None
    if true_lat is not None and true_lon is not None:
        if (
            lat_grid[0] <= true_lat <= lat_grid[-1]
            and lon_grid[0] <= true_lon <= lon_grid[-1]
        ):
            ri = int(np.argmin(np.abs(lat_grid - true_lat)))
            ci = int(np.argmin(np.abs(lon_grid - true_lon)))
            val = float(p_joint[ri, ci])
            in_50 = val >= thr_50
            in_80 = val >= thr_80
            in_95 = val >= thr_95
        else:
            in_50 = in_80 = in_95 = False

    return KDEClosureResult(
        has_overlap=has_overlap,
        map_centroid_lat=map_lat,
        map_centroid_lon=map_lon,
        area_50_km2=round(area_50, 2),
        area_80_km2=round(area_80, 2),
        area_95_km2=round(area_95, 2),
        forward_area_95_km2=round(fwd_area_95, 2),
        backward_area_95_km2=round(bwd_area_95, 2),
        closure_sar_vs_forward_pct=round(closure_sar_pct, 2),
        contour_95_bbox=bbox_95,
        joint_sample_lats=sample_lats,
        joint_sample_lons=sample_lons,
        contained_in_50=in_50,
        contained_in_80=in_80,
        contained_in_95=in_95,
        grid_lats=lat_grid,
        grid_lons=lon_grid,
        joint_density=p_joint,
        contour_50_polygons=polys_50,
        contour_80_polygons=polys_80,
        contour_95_polygons=polys_95,
        bwd_seafloor_lats=[float(v) for v in b_lat] if has_bwd else [],
        bwd_seafloor_lons=[float(v) for v in b_lon] if has_bwd else [],
        inverse_check_applied=inv_applied,
        negative_surveys_applied=neg_applied,
    )


def run_pinn_ode_reverse_check(
    profile: VesselProfile,
    start_lat: float,
    start_lon: float,
    end_lat: float,
    end_lon: float,
    duration_hours: float,
    env: EnvironmentalConditions,
    steps: int = 12,
    train_iters: int = 15,
) -> Dict[str, float]:
    """Fit a lightweight continuous PINN-ODE reverse trajectory enforcing div(V)=0 and V <= V_max."""
    torch.manual_seed(42)
    dx_m, dy_m = lat_lon_to_meters_offsets(end_lat, end_lon, start_lat, start_lon)

    pinn = PhysicsInformedNeuralODE(
        profile=profile,
        max_velocity_knots=max(6.0, 12.0 if profile.is_modern else 7.0),
        lambda_ns=0.1,
        lambda_speed=1.0,
        hidden_dim=32,
    )
    opt = torch.optim.Adam(pinn.parameters(), lr=0.02)

    t_span = torch.linspace(0.0, duration_hours * 3600.0, steps)
    x0 = torch.tensor([[0.0, 0.0]], dtype=torch.float32)
    mid_lat = 0.5 * (start_lat + end_lat)
    mid_lon = 0.5 * (start_lon + end_lon)
    t_mid_h = 0.5 * duration_hours

    if env.active_cyclone is not None:
        u_cyc, v_cyc, _ = env.sample_cyclone_wind(mid_lat, mid_lon, elapsed_hours=t_mid_h)
        cyc_spd = math.hypot(u_cyc, v_cyc)
        eye_mid = cyclone_eye_distance_and_rmw_km(
            env.active_cyclone, mid_lat, mid_lon, elapsed_hours=t_mid_h
        )
        if eye_mid is not None:
            u_wind_mid, v_wind_mid = blend_cyclone_and_ambient_wind(
                env.u10_wind_m_s, env.v10_wind_m_s, u_cyc, v_cyc, eye_mid[0], eye_mid[1]
            )
        else:
            u_wind_mid, v_wind_mid = env.u10_wind_m_s, env.v10_wind_m_s
    else:
        u_wind_mid, v_wind_mid = env.u10_wind_m_s, env.v10_wind_m_s
        cyc_spd = 0.0

    wspd_mid = math.hypot(u_wind_mid, v_wind_mid)
    hs_mid = env.wave_height_hs_m
    tp_mid = env.wave_period_tp_s
    if env.active_cyclone is not None and wspd_mid > 15.0:
        hs_mid = max(hs_mid, min(14.5, 0.22 * wspd_mid))
        tp_mid = max(tp_mid, min(15.0, 4.4 * (hs_mid**0.42)))

    u_curr_mid, v_curr_mid = env.sample_ocean_current(mid_lat, mid_lon)
    u_res_mid, v_res_mid = env.sample_residual_velocity(
        mid_lat,
        mid_lon,
        u_curr_mid,
        v_curr_mid,
        is_surface_exposed=1,
        active_cyclone_wind_ms=cyc_spd,
    )
    _, u_tide_mid, v_tide_mid = env.sample_tides(mid_lat, mid_lon, elapsed_hours=t_mid_h)
    u_surf_curr, v_surf_curr = compute_total_surface_drift_current(
        u_ocean_geostrophic=u_curr_mid + u_res_mid + u_tide_mid,
        v_ocean_geostrophic=v_curr_mid + v_res_mid + v_tide_mid,
        u10_wind=u_wind_mid,
        v10_wind=v_wind_mid,
        latitude_deg=mid_lat,
        include_ekman=True,
        current_includes_clim_ekman=env.current_includes_clim_ekman,
    )

    if env.active_cyclone is None and env.wave_direction_deg is not None:
        wdir_pinn = env.wave_direction_deg
    else:
        _, wdir_pinn = wind_speed_and_direction(u_wind_mid, v_wind_mid)
    u_stk_mid, v_stk_mid = compute_depth_averaged_stokes_drift(
        wave_height_m=hs_mid,
        peak_period_s=tp_mid,
        draft_m=profile.draft_meters,
        wave_direction_deg=wdir_pinn,
    )
    u_env = torch.tensor(
        [[
            u_wind_mid,
            v_wind_mid,
            u_surf_curr,
            v_surf_curr,
            u_stk_mid,
            v_stk_mid,
        ]],
        dtype=torch.float32,
    )

    # Linear interpolation target anchor in local meters (continuous regularization smooths it)
    fracs = torch.linspace(0.0, 1.0, steps).unsqueeze(1).unsqueeze(2)
    target_traj = fracs * torch.tensor([[[dx_m, dy_m]]], dtype=torch.float32)

    losses: Dict[str, torch.Tensor] = {}
    for _ in range(train_iters):
        opt.zero_grad()
        pred_traj = pinn(x0, t_span, u_env, method="rk4")
        losses = pinn.evaluate_losses(pred_traj, target_traj, t_span, u_env)
        losses["loss_total"].backward()
        opt.step()

    with torch.no_grad():
        final_traj = pinn(x0, t_span, u_env, method="rk4")
        step_disp = torch.norm(final_traj[1:] - final_traj[:-1], dim=-1)
        dt_s = float(t_span[1] - t_span[0])
        max_speed_ms = float((step_disp / max(1.0, dt_s)).max().item())
        endpoint_err_km = float(torch.norm(final_traj[-1, 0] - target_traj[-1, 0]).item() / 1000.0)

    return {
        "loss_ns": round(float(losses["loss_ns"].item()), 6),
        "loss_speed": round(float(losses["loss_speed"].item()), 6),
        "max_reverse_speed_kt": round(max_speed_ms * 1.94384, 2),
        "pinn_endpoint_err_km": round(endpoint_err_km, 2),
    }


class BiDirectionalSearchEngine:
    """Orchestrates real-bathymetry, real-storm Forward ∩ Backward shipwreck search & validation."""

    def __init__(
        self,
        num_particles: int = 80,
        dt_seconds: float = 300.0,
        use_real_etopo: bool = True,
        use_real_ibtracs: bool = True,
        use_real_currents: bool = True,
        use_survival_model: bool = True,
        use_drift_residual: bool = False,
        use_inverse_check: bool = True,
        enable_tides: bool = True,
        enable_paleoclimate: bool = True,
        use_daily_eddy_currents: bool = True,
        use_subdaily_winds: bool = True,
        run_pinn_check: bool = True,
        etopo_path: str | Path = DEFAULT_ETOPO_PATH,
        ibtracs_path: str | Path = DEFAULT_IBTRACS_PATH,
        currents_path: str | Path = DEFAULT_CURRENTS_PATH,
        survival_model_path: str | Path = DEFAULT_FOUNDERING_MODEL_PATH,
        drift_residual_path: str | Path = DEFAULT_DRIFT_RESIDUAL_PATH,
        inverse_model_path: str | Path = DEFAULT_INVERSE_MODEL_PATH,
    ) -> None:
        self.num_particles = num_particles
        self.dt_seconds = dt_seconds
        self.use_real_etopo = use_real_etopo
        self.use_real_ibtracs = use_real_ibtracs
        self.use_real_currents = use_real_currents
        self.use_survival_model = use_survival_model
        self.use_drift_residual = use_drift_residual
        self.use_inverse_check = use_inverse_check
        self.enable_tides = enable_tides
        self.enable_paleoclimate = enable_paleoclimate
        self.use_daily_eddy_currents = use_daily_eddy_currents
        self.use_subdaily_winds = use_subdaily_winds
        self.run_pinn_check = run_pinn_check
        self.etopo_path = etopo_path
        self.ibtracs_path = ibtracs_path
        self.currents_path = currents_path
        self.survival_model_path = survival_model_path
        self.drift_residual_path = drift_residual_path
        self.inverse_model_path = inverse_model_path

    def _resolve_bathymetry(
        self,
        custom_bathy: Optional[Union[BathymetricGrid, Callable[[float, float], float]]],
        fallback_depth_m: float,
        ref_lat: Optional[float] = None,
        ref_lon: Optional[float] = None,
    ) -> Tuple[Optional[Union[BathymetricGrid, Callable[[float, float], float]]], str]:
        if custom_bathy is not None:
            return custom_bathy, "custom_localized_grid"
        if self.use_real_etopo:
            resolved = resolve_best_bathymetry_path(self.etopo_path)
            grid = get_cached_etopo_grid(self.etopo_path)
            if grid is not None:
                lbl = "noaa_etopo2022_30s" if "etopo2022" in resolved.name.lower() else "noaa_etopo1"
                if (
                    isinstance(grid, CompositeBathymetricGrid)
                    and ref_lat is not None
                    and ref_lon is not None
                ):
                    mtile = grid.matching_tile(ref_lat, ref_lon)
                    if mtile is not None:
                        lbl = f"{mtile.resolution_tag}+{lbl}"
                return grid, lbl
        return None, f"scalar_{fallback_depth_m:.0f}m"

    def _resolve_currents(
        self,
        custom_currents: Optional[Union[OceanCurrentGrid, Callable[[float, float], Tuple[float, float]]]],
        month: Optional[int],
    ) -> Tuple[Optional[Union[OceanCurrentGrid, Callable[[float, float], Tuple[float, float]]]], str]:
        if custom_currents is not None:
            return custom_currents, "custom_current_field"
        if self.use_real_currents:
            grid = get_cached_current_grid(self.currents_path)
            if grid is not None:
                tag = f"noaa_aoml_gdp_m{month:02d}" if month is not None else "noaa_aoml_gdp_annual"
                return grid, tag
        return None, "scalar"

    def run_search(
        self,
        case_name: str,
        year: int,
        profile: VesselProfile,
        lkp_lat: float,
        lkp_lon: float,
        drift_duration_hours: float,
        naive_uncertainty_radius_nmi: float,
        water_depth_m: float,
        u10_wind_m_s: float,
        v10_wind_m_s: float,
        u_ocean_current_m_s: float,
        v_ocean_current_m_s: float,
        wave_height_hs_m: float = 4.5,
        wave_period_tp_s: float = 9.0,
        deep_current_u_m_s: float = 0.08,
        deep_current_v_m_s: float = -0.04,
        initial_damage_fraction: float = 0.0,
        prior: Optional[EpistemicPrior] = None,
        loss_date_iso: Optional[str] = None,
        historical_storm: Optional[TropicalCyclone] = None,
        bathymetry_source: Optional[Union[BathymetricGrid, Callable[[float, float], float]]] = None,
        current_source: Optional[Union[OceanCurrentGrid, Callable[[float, float], Tuple[float, float]]]] = None,
        month: Optional[int] = None,
        downstream_evidence: Optional[DownstreamEvidence] = None,
        negative_surveys: Optional[Sequence[NegativeSurveyZone]] = None,
        alternative_hypotheses: Optional[Sequence[SearchHypothesis]] = None,
        primary_hypothesis_weight: float = 1.0,
        ground_truth_lat: Optional[float] = None,
        ground_truth_lon: Optional[float] = None,
        run_forensic_roundtrip: bool = False,
        rng_seed: int = 42,
        psychology_config: Optional[Any] = None,
        crew_psychology_mode: Optional[str] = None,
    ) -> BiDirectionalSearchResult:
        """Run coupled Forward + Backward + KDE Closure search (strictly blind to ground_truth during search)."""
        eff_psych_mode = (
            str(crew_psychology_mode).strip().lower()
            if crew_psychology_mode is not None
            else (getattr(psychology_config, "mode", "off") if psychology_config is not None else "off")
        )
        if eff_psych_mode == "compare":
            # Counterfactual two-pass run with Common Random Numbers (identical rng_seed)
            res_off = self.run_search(
                case_name=case_name,
                year=year,
                profile=profile,
                lkp_lat=lkp_lat,
                lkp_lon=lkp_lon,
                drift_duration_hours=drift_duration_hours,
                naive_uncertainty_radius_nmi=naive_uncertainty_radius_nmi,
                water_depth_m=water_depth_m,
                u10_wind_m_s=u10_wind_m_s,
                v10_wind_m_s=v10_wind_m_s,
                u_ocean_current_m_s=u_ocean_current_m_s,
                v_ocean_current_m_s=v_ocean_current_m_s,
                wave_height_hs_m=wave_height_hs_m,
                wave_period_tp_s=wave_period_tp_s,
                deep_current_u_m_s=deep_current_u_m_s,
                deep_current_v_m_s=deep_current_v_m_s,
                initial_damage_fraction=initial_damage_fraction,
                prior=prior,
                loss_date_iso=loss_date_iso,
                historical_storm=historical_storm,
                bathymetry_source=bathymetry_source,
                current_source=current_source,
                month=month,
                downstream_evidence=downstream_evidence,
                negative_surveys=negative_surveys,
                alternative_hypotheses=alternative_hypotheses,
                primary_hypothesis_weight=primary_hypothesis_weight,
                ground_truth_lat=ground_truth_lat,
                ground_truth_lon=ground_truth_lon,
                run_forensic_roundtrip=run_forensic_roundtrip,
                rng_seed=rng_seed,
                psychology_config=psychology_config,
                crew_psychology_mode="off",
            )
            res_on = self.run_search(
                case_name=case_name,
                year=year,
                profile=profile,
                lkp_lat=lkp_lat,
                lkp_lon=lkp_lon,
                drift_duration_hours=drift_duration_hours,
                naive_uncertainty_radius_nmi=naive_uncertainty_radius_nmi,
                water_depth_m=water_depth_m,
                u10_wind_m_s=u10_wind_m_s,
                v10_wind_m_s=v10_wind_m_s,
                u_ocean_current_m_s=u_ocean_current_m_s,
                v_ocean_current_m_s=v_ocean_current_m_s,
                wave_height_hs_m=wave_height_hs_m,
                wave_period_tp_s=wave_period_tp_s,
                deep_current_u_m_s=deep_current_u_m_s,
                deep_current_v_m_s=deep_current_v_m_s,
                initial_damage_fraction=initial_damage_fraction,
                prior=prior,
                loss_date_iso=loss_date_iso,
                historical_storm=historical_storm,
                bathymetry_source=bathymetry_source,
                current_source=current_source,
                month=month,
                downstream_evidence=downstream_evidence,
                negative_surveys=negative_surveys,
                alternative_hypotheses=alternative_hypotheses,
                primary_hypothesis_weight=primary_hypothesis_weight,
                ground_truth_lat=ground_truth_lat,
                ground_truth_lon=ground_truth_lon,
                run_forensic_roundtrip=run_forensic_roundtrip,
                rng_seed=rng_seed,
                psychology_config=psychology_config,
                crew_psychology_mode="on",
            )
            shift_km = haversine_distance_m(
                res_off.final_map_lat, res_off.final_map_lon, res_on.final_map_lat, res_on.final_map_lon
            ) / 1000.0
            res_on.crew_psychology_mode = "compare"
            res_on.psychology_comparison = {
                "off_map_lat": round(res_off.final_map_lat, 5),
                "off_map_lon": round(res_off.final_map_lon, 5),
                "on_map_lat": round(res_on.final_map_lat, 5),
                "on_map_lon": round(res_on.final_map_lon, 5),
                "map_shift_km": round(shift_km, 2),
                "off_area_95_km2": round(res_off.final_area_95_km2, 2),
                "on_area_95_km2": round(res_on.final_area_95_km2, 2),
                "off_grounded_pct": round(100.0 * res_off.grounded_count / max(1, res_off.forward_result.total_count), 1),
                "on_grounded_pct": round(100.0 * res_on.grounded_count / max(1, res_on.forward_result.total_count), 1),
                "off_err_km": round(res_off.final_centroid_error_km, 2) if res_off.final_centroid_error_km is not None else None,
                "on_err_km": round(res_on.final_centroid_error_km, 2) if res_on.final_centroid_error_km is not None else None,
                "err_delta_km": (
                    round(res_on.final_centroid_error_km - res_off.final_centroid_error_km, 2)
                    if (res_on.final_centroid_error_km is not None and res_off.final_centroid_error_km is not None)
                    else None
                ),
                "off_contours_95": res_off.kde_closure.contour_95_polygons if res_off.kde_closure else [],
                "psychology_summary": res_on.psychology_summary,
            }
            return res_on

        active_psych_cfg = None
        if eff_psych_mode == "on":
            from src.psychology.policy import CrewPsychologyConfig

            if psychology_config is not None:
                active_psych_cfg = replace(psychology_config, mode="on")
            else:
                active_psych_cfg = CrewPsychologyConfig.build(
                    mode="on",
                    year=year,
                    vessel_name=case_name,
                )
        # 1. Resolve NOAA CRM 3s / ETOPO bathymetry, NOAA AOML surface currents, and NOAA IBTrACS / historical storm
        resolved_month = month if month is not None else _parse_month_from_iso(loss_date_iso)
        bathy_src, bathy_label = self._resolve_bathymetry(
            bathymetry_source, water_depth_m, ref_lat=lkp_lat, ref_lon=lkp_lon
        )
        curr_src, curr_label = self._resolve_currents(current_source, resolved_month)
        surv_model = get_cached_survival_model(self.survival_model_path) if self.use_survival_model else None
        if surv_model is not None:
            surv_label = (
                "empirical_logistic_survival"
                if getattr(surv_model, "model_mode", "") == "empirical_outcomes"
                else "cox_ph_survival"
            )
        else:
            surv_label = "structural_fatigue"
        resid_model = get_cached_drift_residual_model(self.drift_residual_path) if self.use_drift_residual else None
        resid_label = f"gdp_{resid_model.backend}" if resid_model is not None else "none"
        inv_model = get_cached_inverse_backtracker(self.inverse_model_path) if self.use_inverse_check else None
        inv_label = "paired_wreck_inverse" if inv_model is not None else "none"
        if self.use_real_ibtracs:
            storm, storm_source = resolve_historical_cyclone(
                year=year,
                ref_lat=lkp_lat,
                ref_lon=lkp_lon,
                loss_date_iso=loss_date_iso,
                fallback_storm=historical_storm,
                ibtracs_path=self.ibtracs_path,
            )
        else:
            storm = historical_storm
            storm_source = f"archival:{historical_storm.storm_name}" if historical_storm else "none"

        coast_mask = get_cached_coastline_mask() if self.use_real_etopo else None
        hycom_3d = get_cached_hycom_3d_grid() if self.use_real_currents else None

        # Resolve Two-Axis Chronological Era & Paleoclimate Context
        is_observed_ibtracs = storm_source.startswith("noaa_ibtracs")
        era_ctx = EraSearchContext.from_year_and_location(
            year=year,
            lat=lkp_lat,
            lon=lkp_lon,
            month=resolved_month,
            is_observed_storm=is_observed_ibtracs,
            enable_paleoclimate=self.enable_paleoclimate,
        )

        # Apply Little Ice Age SST Potential-Intensity scaling to pre-1860 tropical hurricane analogs
        if (
            self.enable_paleoclimate
            and isinstance(storm, TropicalCyclone)
            and era_ctx.cyclone_analog_wind_scale < 0.999
        ):
            storm = replace(storm, v_max_m_s=round(storm.v_max_m_s * era_ctx.cyclone_analog_wind_scale, 2))

        # Piece A: Eddy-Resolving Daily 3D Ocean Currents (1993+) vs. Historical Meander Ensemble (<1993)
        use_meander = False
        if self.use_real_currents and current_source is None:
            if self.use_daily_eddy_currents and era_ctx.use_daily_eddy_currents and loss_date_iso:
                eddy_patch = get_cached_eddy_provider().get_patch(lkp_lat, lkp_lon, loss_date_iso)
                if eddy_patch is not None:
                    curr_src, hycom_3d = eddy_patch.to_surface_and_3d_grids()
                    curr_label = eddy_patch.source
            if not getattr(curr_src, "eddy_resolved", False) and era_ctx.use_meander_ensemble:
                use_meander = True

        # Piece B: Sub-Daily Time-Varying Frontal Winds & Lagged Directional Swell
        # Applied when no parametric/IBTrACS cyclone vortex is already rotating the wind field
        subdaily_series: Optional[SubdailyWindWaveSeries] = None
        if self.use_subdaily_winds and loss_date_iso and storm is None:
            if era_ctx.use_subdaily_reanalysis_winds:
                raw_ser = get_cached_reanalysis_provider().get_subdaily_series(
                    lkp_lat,
                    lkp_lon,
                    loss_date_iso,
                    duration_hours=max(18.0, drift_duration_hours + 12.0),
                )
                if raw_ser is not None:
                    dossier_spd = math.hypot(u10_wind_m_s, v10_wind_m_s)
                    in_idx = [i for i, h in enumerate(raw_ser.hours) if 0.0 <= h <= max(2.0, drift_duration_hours)]
                    chk_idx = in_idx if in_idx else list(range(len(raw_ser.hours)))
                    max_ser_spd = max(math.hypot(raw_ser.u10_m_s[i], raw_ser.v10_m_s[i]) for i in chk_idx)
                    if len(loss_date_iso.strip()) <= 10 and dossier_spd > 6.0 and max_ser_spd < 0.65 * dossier_spd:
                        # Date-only report landed after gale peak: preserve dossier gale mean + reanalysis rotation
                        du = u10_wind_m_s - float(np.mean([raw_ser.u10_m_s[i] for i in chk_idx]))
                        dv = v10_wind_m_s - float(np.mean([raw_ser.v10_m_s[i] for i in chk_idx]))
                        adj_u = [u + du for u in raw_ser.u10_m_s]
                        adj_v = [v + dv for v in raw_ser.v10_m_s]
                        hs_l, tp_l, dir_l, cr_l = _compute_directional_swell_and_wind_sea(raw_ser.hours, adj_u, adj_v)
                        subdaily_series = SubdailyWindWaveSeries(
                            source=f"{raw_ser.source}+dossier_gale",
                            lat=raw_ser.lat,
                            lon=raw_ser.lon,
                            date_iso=raw_ser.date_iso,
                            hours=raw_ser.hours,
                            u10_m_s=tuple(adj_u),
                            v10_m_s=tuple(adj_v),
                            hs_m=tuple(hs_l),
                            tp_s=tuple(tp_l),
                            wave_dir_to_deg=tuple(dir_l),
                            cross_sea_angle_deg=tuple(cr_l),
                        )
                    else:
                        subdaily_series = raw_ser
            elif resolved_month in (11, 12, 1, 2, 3):
                sname = getattr(storm, "storm_name", "") if storm is not None else ""
                if storm is None or ("hurricane" not in sname.lower()):
                    subdaily_series = build_canonical_norte_series(
                        base_u10=u10_wind_m_s,
                        base_v10=v10_wind_m_s,
                        duration_hours=drift_duration_hours,
                        lat=lkp_lat,
                        lon=lkp_lon,
                        date_iso=loss_date_iso,
                    )

        env = EnvironmentalConditions(
            u10_wind_m_s=u10_wind_m_s,
            v10_wind_m_s=v10_wind_m_s,
            u_ocean_current_m_s=u_ocean_current_m_s,
            v_ocean_current_m_s=v_ocean_current_m_s,
            wave_height_hs_m=wave_height_hs_m,
            wave_period_tp_s=wave_period_tp_s,
            water_depth_m=water_depth_m,
            enable_tides=self.enable_tides,
            tidal_epoch_offset_hours=compute_tidal_epoch_hours(loss_date_iso),
            bathymetry_source=bathy_src,
            coastline_mask=coast_mask,
            current_source=curr_src,
            current_3d_grid=hycom_3d,
            month=resolved_month,
            drift_residual_corrector=resid_model,
            active_cyclone=storm,
            deep_current_u_m_s=deep_current_u_m_s,
            deep_current_v_m_s=deep_current_v_m_s,
            loss_year=year,
            enable_paleoclimate=self.enable_paleoclimate,
            enable_meander_ensemble=use_meander,
            subdaily_wind_series=subdaily_series,
        )

        # 2. Forward Monte Carlo Drift Simulation (supports single primary LKP or weighted multi-hypothesis mixture)
        alt_hyps = list(alternative_hypotheses) if alternative_hypotheses else []
        if not alt_hyps:
            fwd_sim = ForwardDriftSimulator(
                profile=profile,
                prior=prior,
                survival_model=surv_model,
                dt_seconds=self.dt_seconds,
                num_particles=self.num_particles,
                enable_crew_behavior=True,
                initial_damage_fraction=initial_damage_fraction,
                rng_seed=rng_seed,
                psychology_config=active_psych_cfg,
            )
            fwd_res = fwd_sim.run(
                lkp_lat=lkp_lat,
                lkp_lon=lkp_lon,
                total_hours=drift_duration_hours,
                env=env,
            )
        else:
            hyp_specs = [
                SearchHypothesis(
                    hypothesis_id="primary",
                    label="Primary Archival LKP",
                    weight=max(1e-4, float(primary_hypothesis_weight)),
                    lkp_lat=lkp_lat,
                    lkp_lon=lkp_lon,
                    drift_duration_hours=drift_duration_hours,
                    prior=prior,
                    u10_wind_m_s=u10_wind_m_s,
                    v10_wind_m_s=v10_wind_m_s,
                ),
                *alt_hyps,
            ]
            total_w = sum(max(1e-4, float(h.weight)) for h in hyp_specs)
            merged_particles = []
            pid_offset = 0
            for h_idx, hyp in enumerate(hyp_specs):
                w_norm = max(1e-4, float(hyp.weight)) / total_w
                n_part = max(8, int(round(w_norm * self.num_particles)))
                h_env = replace(
                    env,
                    u10_wind_m_s=hyp.u10_wind_m_s if hyp.u10_wind_m_s is not None else u10_wind_m_s,
                    v10_wind_m_s=hyp.v10_wind_m_s if hyp.v10_wind_m_s is not None else v10_wind_m_s,
                )
                h_sim = ForwardDriftSimulator(
                    profile=profile,
                    prior=hyp.prior if hyp.prior is not None else prior,
                    survival_model=surv_model,
                    dt_seconds=self.dt_seconds,
                    num_particles=n_part,
                    enable_crew_behavior=True,
                    initial_damage_fraction=initial_damage_fraction,
                    rng_seed=rng_seed + 37 * h_idx,
                    psychology_config=active_psych_cfg,
                )
                h_res = h_sim.run(
                    lkp_lat=hyp.lkp_lat,
                    lkp_lon=hyp.lkp_lon,
                    total_hours=(
                        hyp.drift_duration_hours if hyp.drift_duration_hours is not None else drift_duration_hours
                    ),
                    env=h_env,
                )
                for p in h_res.particles:
                    p.particle_id = pid_offset
                    p.terminal_info["hypothesis_id"] = hyp.hypothesis_id
                    pid_offset += 1
                    merged_particles.append(p)
            fwd_res = ForwardSimulationResult(
                particles=merged_particles,
                profile=profile,
                simulation_duration_hours=drift_duration_hours,
                dt_seconds=self.dt_seconds,
            )

        grounded_n = len(fwd_res.grounded_particles)
        foundered_n = len(fwd_res.foundered_particles)
        floating_n = len(fwd_res.active_particles)
        terminal_pct = 100.0 * (grounded_n + foundered_n) / max(1, fwd_res.total_count)

        # Prefer genuinely terminated seafloor positions whenever enough particles terminated for stable 2D KDE
        terminal_particles = [p for p in fwd_res.particles if p.is_terminal]
        min_term = min(fwd_res.total_count, max(12, int(0.25 * fwd_res.total_count)))
        eval_particles = terminal_particles if len(terminal_particles) >= min_term else fwd_res.particles
        fwd_lats = [p.seafloor_lat if p.seafloor_lat is not None else p.lat for p in eval_particles]
        fwd_lons = [p.seafloor_lon if p.seafloor_lon is not None else p.lon for p in eval_particles]

        # Sample predicted seafloor depth at forward distribution using real ETOPO1 if available
        if isinstance(bathy_src, BathymetricGrid):
            depths = [max(0.0, bathy_src.sample_depth_bilinear(la, lo)) for la, lo in zip(fwd_lats, fwd_lons, strict=True)]
            mean_pred_depth = float(np.mean(depths))
        elif callable(bathy_src):
            depths = [max(0.0, float(bathy_src(la, lo))) for la, lo in zip(fwd_lats, fwd_lons, strict=True)]
            mean_pred_depth = float(np.mean(depths))
        else:
            mean_pred_depth = float(water_depth_m)

        # Forward-only containment & SAR metrics (against naive circular LKP search)
        fwd_in_50 = fwd_in_80 = fwd_in_95 = None
        fwd_err_km = None
        if ground_truth_lat is not None and ground_truth_lon is not None:
            fwd_in_50, fwd_in_80, fwd_in_95, fwd_area_95, fwd_clat, fwd_clon = compute_containment_status(
                simulated_lats=fwd_lats,
                simulated_lons=fwd_lons,
                true_lat=ground_truth_lat,
                true_lon=ground_truth_lon,
            )
            fwd_err_km, _ = compute_centroid_error(fwd_clat, fwd_clon, ground_truth_lat, ground_truth_lon)
        else:
            _, _, _, fwd_area_95, fwd_clat, fwd_clon = compute_containment_status(
                simulated_lats=fwd_lats,
                simulated_lons=fwd_lons,
                true_lat=float(np.mean(fwd_lats)),
                true_lon=float(np.mean(fwd_lons)),
            )

        naive_area_km2, fwd_sar_pct = compute_search_area_reduction(
            naive_uncertainty_radius_nmi=naive_uncertainty_radius_nmi,
            model_area_95_km2=fwd_area_95,
        )

        # 3. Reverse-Time Backtracking from Independent Downstream Archival Evidence (Mode 1 — Zero Leakage)
        bwd_res: Optional[BacktrackSimulationResult] = None
        box_inter: Optional[IntersectionResult] = None
        kde_closure: Optional[KDEClosureResult] = None
        pinn_diag: Optional[Dict[str, float]] = None

        final_area_95 = fwd_area_95
        final_sar_pct = fwd_sar_pct
        final_map_lat = fwd_clat
        final_map_lon = fwd_clon
        final_err_km = fwd_err_km
        final_in_50, final_in_80, final_in_95 = fwd_in_50, fwd_in_80, fwd_in_95

        if downstream_evidence is not None:
            bwd_profile = downstream_evidence.evidence_profile or profile
            # Surface floating debris/survivor sighting backtracks along the surface (depth ~ 1.0 m).
            # C7.3: Integrate out to 1.30 * hours_after_sink so uniform sampling over [0.70, 1.30] * T
            # is centered unbiasedly at 1.00 * hours_after_sink (+/- 30% sighting time uncertainty).
            bwd_horizon_h = max(0.5, 1.30 * downstream_evidence.hours_after_sink)
            bwd_engine = ReverseLagrangianBacktracker(
                profile=bwd_profile,
                num_particles=self.num_particles,
                dt_seconds=self.dt_seconds,
                max_velocity_knots=max(8.0, 14.0 if bwd_profile.is_modern else 9.0),
                rng_seed=rng_seed + 101,
            )
            bwd_res = bwd_engine.run(
                seafloor_lat=downstream_evidence.lat,
                seafloor_lon=downstream_evidence.lon,
                seafloor_depth_m=1.0,  # Surface sighting -> negligible vertical ascent
                total_hours=bwd_horizon_h,
                env=env,
                seafloor_uncertainty_m=downstream_evidence.uncertainty_m,
                start_elapsed_hours=drift_duration_hours + downstream_evidence.hours_after_sink,
            )

            bwd_sps_lats: List[float] = []
            bwd_sps_lons: List[float] = []
            t_rng = np.random.default_rng(rng_seed + 151)
            for p in bwd_res.valid_particles:
                if len(p.trajectory) >= 3:
                    last_i = len(p.trajectory) - 1
                    lo_i = max(1, int(round((0.70 / 1.30) * last_i)))
                    hi_i = last_i
                    pick_i = int(t_rng.integers(lo_i, hi_i + 1))
                    bwd_sps_lats.append(p.trajectory[pick_i][1])
                    bwd_sps_lons.append(p.trajectory[pick_i][2])
                else:
                    bwd_sps_lats.append(p.current_lat)
                    bwd_sps_lons.append(p.current_lon)

            # H4.3: Project backward surface sink candidates down to seafloor via 3D multi-depth currents
            bwd_seafloor_lats: List[float] = []
            bwd_seafloor_lons: List[float] = []
            for la, lo in zip(bwd_sps_lats, bwd_sps_lons, strict=True):
                local_d = (
                    max(0.0, bathy_src.sample_depth_bilinear(la, lo))
                    if isinstance(bathy_src, BathymetricGrid)
                    else (max(0.0, float(bathy_src(la, lo))) if callable(bathy_src) else water_depth_m)
                )
                if local_d > 30.0:
                    us_b, vs_b = env.sample_ocean_current(la, lo)

                    def _bwd_desc_curr(
                        xm: float,
                        ym: float,
                        z: float,
                        la0: float = la,
                        lo0: float = lo,
                        us0: float = us_b,
                        vs0: float = vs_b,
                    ) -> Tuple[float, float]:
                        dla_c, dlo_c = meters_to_lat_lon_offsets(xm, ym, la0)
                        if env.current_3d_grid is not None or env.current_source is not None:
                            return env.sample_deep_current_at_depth(
                                la0 + dla_c, lo0 + dlo_c, z, u_surface_override=us0, v_surface_override=vs0
                            )
                        return env.deep_current_u_m_s, env.deep_current_v_m_s

                    dx_d, dy_d, _, _ = simulate_3d_descent(
                        sps_x_m=0.0,
                        sps_y_m=0.0,
                        seafloor_depth_m=local_d,
                        profile=profile,
                        current_field_fn=_bwd_desc_curr,
                    )
                    dla, dlo = meters_to_lat_lon_offsets(dx_d, dy_d, la)
                    bwd_seafloor_lats.append(la + dla)
                    bwd_seafloor_lons.append(lo + dlo)
                else:
                    bwd_seafloor_lats.append(la)
                    bwd_seafloor_lons.append(lo)

            # C7.4: Intersect forward terminal wreck sites against backtracked clue origin (never pickup site)
            box_inter = bwd_res.compute_intersection(fwd_res, target_stage="downstream_to_wreck")

        # 3b. Unified 2D Gaussian KDE Closure: Forward x Closed-Loop Inverse Check x Downstream Clue Backtracking
        prior_std_m = (prior.spatial_prior_std_nmi * 1852.0) if prior is not None else 5556.0
        inv_check_fn: Optional[Callable[[np.ndarray, np.ndarray], np.ndarray]] = None
        if inv_model is not None:
            if not alt_hyps:
                def inv_check_fn(glat: np.ndarray, glon: np.ndarray) -> np.ndarray:
                    return inv_model.score_seafloor_grid(
                        grid_lats=glat,
                        grid_lons=glon,
                        lkp_lat=lkp_lat,
                        lkp_lon=lkp_lon,
                        profile=profile,
                        drift_hours=drift_duration_hours,
                        u_wind=u10_wind_m_s,
                        v_wind=v10_wind_m_s,
                        env=env,
                        prior_std_m=prior_std_m,
                    )
            else:
                def inv_check_fn(glat: np.ndarray, glon: np.ndarray) -> np.ndarray:
                    mix_hyps = [
                        SearchHypothesis(
                            hypothesis_id="primary",
                            label="Primary Archival LKP",
                            weight=max(1e-4, float(primary_hypothesis_weight)),
                            lkp_lat=lkp_lat,
                            lkp_lon=lkp_lon,
                            drift_duration_hours=drift_duration_hours,
                            prior=prior,
                            u10_wind_m_s=u10_wind_m_s,
                            v10_wind_m_s=v10_wind_m_s,
                        ),
                        *alt_hyps,
                    ]
                    w_tot = sum(max(1e-4, float(h.weight)) for h in mix_hyps)
                    acc: Optional[np.ndarray] = None
                    for h in mix_hyps:
                        wn = max(1e-4, float(h.weight)) / w_tot
                        h_std_m = (h.prior.spatial_prior_std_nmi * 1852.0) if h.prior is not None else prior_std_m
                        sc = inv_model.score_seafloor_grid(
                            grid_lats=glat,
                            grid_lons=glon,
                            lkp_lat=h.lkp_lat,
                            lkp_lon=h.lkp_lon,
                            profile=profile,
                            drift_hours=(
                                h.drift_duration_hours if h.drift_duration_hours is not None else drift_duration_hours
                            ),
                            u_wind=h.u10_wind_m_s if h.u10_wind_m_s is not None else u10_wind_m_s,
                            v_wind=h.v10_wind_m_s if h.v10_wind_m_s is not None else v10_wind_m_s,
                            env=env,
                            prior_std_m=h_std_m,
                        )
                        sc_norm = sc / max(1e-30, float(sc.sum()))
                        acc = (wn * sc_norm) if acc is None else (acc + wn * sc_norm)
                    assert acc is not None
                    return acc

        kde_closure = compute_kde_joint_closure(
            fwd_lats=fwd_lats,
            fwd_lons=fwd_lons,
            bwd_lats=bwd_seafloor_lats if downstream_evidence is not None else None,
            bwd_lons=bwd_seafloor_lons if downstream_evidence is not None else None,
            true_lat=ground_truth_lat,
            true_lon=ground_truth_lon,
            rng_seed=rng_seed + 202,
            inverse_check_fn=inv_check_fn,
            inverse_check_weight=0.35,
            negative_surveys=negative_surveys,
        )

        # Always use apples-to-apples calibrated KDE HPD areas & smooth contours
        fwd_area_95 = kde_closure.forward_area_95_km2
        _, fwd_sar_pct = compute_search_area_reduction(
            naive_uncertainty_radius_nmi=naive_uncertainty_radius_nmi,
            model_area_95_km2=fwd_area_95,
        )
        final_area_95 = kde_closure.area_95_km2
        _, final_sar_pct = compute_search_area_reduction(
            naive_uncertainty_radius_nmi=naive_uncertainty_radius_nmi,
            model_area_95_km2=final_area_95,
        )
        final_map_lat = kde_closure.map_centroid_lat
        final_map_lon = kde_closure.map_centroid_lon
        final_in_50 = kde_closure.contained_in_50
        final_in_80 = kde_closure.contained_in_80
        final_in_95 = kde_closure.contained_in_95
        if ground_truth_lat is not None and ground_truth_lon is not None:
            final_err_km, _ = compute_centroid_error(
                final_map_lat, final_map_lon, ground_truth_lat, ground_truth_lon
            )

        if downstream_evidence is not None and self.run_pinn_check:
            pinn_diag = run_pinn_ode_reverse_check(
                profile=bwd_profile,
                start_lat=downstream_evidence.lat,
                start_lon=downstream_evidence.lon,
                end_lat=final_map_lat,
                end_lon=final_map_lon,
                duration_hours=max(0.5, downstream_evidence.hours_after_sink),
                env=env,
            )

        # 4. Mode 2 Forensic Round-Trip Calibration (for known wrecks: seafloor -> SPS -> reconstructed LKP)
        rt_sps_lat = rt_sps_lon = rt_lkp_err = None
        if run_forensic_roundtrip and ground_truth_lat is not None and ground_truth_lon is not None:
            rt_engine = ReverseLagrangianBacktracker(
                profile=profile,
                num_particles=max(20, self.num_particles // 2),
                dt_seconds=self.dt_seconds,
                max_velocity_knots=max(6.0, 12.0 if profile.is_modern else 7.0),
                rng_seed=rng_seed + 303,
            )
            rt_res = rt_engine.run(
                seafloor_lat=ground_truth_lat,
                seafloor_lon=ground_truth_lon,
                seafloor_depth_m=max(2.0, water_depth_m),
                total_hours=max(1.0, drift_duration_hours),
                env=env,
                seafloor_uncertainty_m=50.0,
            )
            rt_summary = rt_res.summary()
            rt_sps_lat = rt_summary["mean_sps_lat"]
            rt_sps_lon = rt_summary["mean_sps_lon"]
            rt_lkp_err, _ = compute_centroid_error(
                rt_summary["mean_origin_lat"],
                rt_summary["mean_origin_lon"],
                lkp_lat,
                lkp_lon,
            )

        return BiDirectionalSearchResult(
            case_name=case_name,
            year=year,
            storm_source=storm_source,
            bathymetry_source_label=bathy_label,
            forward_result=fwd_res,
            backward_result=bwd_res,
            box_intersection=box_inter,
            kde_closure=kde_closure,
            pinn_ode_diagnostics=pinn_diag,
            grounded_count=grounded_n,
            foundered_count=foundered_n,
            still_floating_count=floating_n,
            terminal_fraction_pct=terminal_pct,
            mean_predicted_depth_m=mean_pred_depth,
            naive_search_area_km2=naive_area_km2,
            forward_area_95_km2=fwd_area_95,
            forward_sar_pct=fwd_sar_pct,
            final_area_95_km2=final_area_95,
            final_sar_pct=final_sar_pct,
            final_map_lat=final_map_lat,
            final_map_lon=final_map_lon,
            ground_truth_lat=ground_truth_lat,
            ground_truth_lon=ground_truth_lon,
            forward_centroid_error_km=fwd_err_km,
            final_centroid_error_km=final_err_km,
            forward_in_95=fwd_in_95,
            final_in_50=final_in_50,
            final_in_80=final_in_80,
            final_in_95=final_in_95,
            roundtrip_sps_lat=rt_sps_lat,
            roundtrip_sps_lon=rt_sps_lon,
            roundtrip_lkp_error_km=rt_lkp_err,
            current_source_label=curr_label,
            survival_model_label=surv_label,
            drift_residual_label=resid_label,
            inverse_check_label=inv_label if kde_closure.inverse_check_applied else "none",
            crew_psychology_mode=eff_psych_mode,
            psychology_summary=fwd_res.psychology_summary,
        )
