"""Zero-LKP multi-hypothesis port-to-port voyage-intercept search engine.

Given only origin port, departure date/time, destination port, and vessel hull profile,
evaluates competing loss hypotheses along the time-evolving passage ensemble:
  1. H_storm      : Space-time collision with moving IBTrACS cyclones, 20CRv3/ERA5 gales,
                    or seasonal/coeval storm climatology, coupled to ForwardDriftSimulator
                    post-strike drift and 3D seafloor descent.
  2. H_reef       : Dead-reckoning navigation error onto ETOPO 2022 shallow shoals/reefs
                    weighted by empirical historical shipwreck hazard corridors (with strict
                    target exclusion during blinded benchmarks).
  3. H_structural : Cumulative fatigue / sudden structural or cargo failure filtered by a
                    forward floating-debris negative-evidence model when no wreckage was found.
"""

from dataclasses import dataclass, field
import datetime as dt
import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from src.models.bidirectional_search import (
    _hpd_area_and_threshold,
    _safe_gaussian_kde,
    extract_hpd_contour_polygons,
    get_cached_current_grid,
    get_cached_etopo_grid,
    get_cached_hycom_3d_grid,
    get_cached_ibtracs,
    get_cached_survival_model,
)
from src.models.forward_drift import EnvironmentalConditions, ForwardDriftSimulator
from src.models.foundering import DynamicFounderingModel
from src.modules.coastline import CoastlineMask, get_cached_coastline_mask
from src.modules.collision import BathymetricGrid
from src.modules.current import OceanCurrentGrid
from src.modules.data_loaders import (
    DEFAULT_CURRENTS_PATH,
    DEFAULT_HYCOM_3D_PATH,
    DEFAULT_IBTRACS_PATH,
    build_ibtracs_storm_track,
    resolve_best_bathymetry_path,
    resolve_data_path,
)
from src.modules.extreme_event import StormTrack, TropicalCyclone
from src.modules.reanalysis import HistoricalReanalysisProvider
from src.utils.geo import METERS_PER_DEGREE_LAT, haversine_distance_m, meters_to_lat_lon_offsets
from src.voyage.routing import (
    VoyageEnsemble,
    VoyageSpec,
    _seasonal_trade_wind_uv,
    generate_voyage_ensemble,
)

DEFAULT_MULTI_SOURCE_CSV = "data/processed/multi_source_shipwrecks.csv"
DEFAULT_CLEAN_WIKI_CSV = "data/processed/clean_shipwrecks.csv"

_WRECK_COORD_CACHE: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
_STORM_CLIM_CACHE: Dict[int, Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}


@dataclass
class HypothesisSurface:
    """2D seafloor probability surface, HPD contours, and diagnostics for a single loss hypothesis."""

    name: str
    label: str
    weight: float
    map_lat: float
    map_lon: float
    area_50_km2: float
    area_80_km2: float
    area_95_km2: float
    sar_pct: float
    contour_50_polygons: List[Any] = field(default_factory=list)
    contour_80_polygons: List[Any] = field(default_factory=list)
    contour_95_polygons: List[Any] = field(default_factory=list)
    contained_in_50: Optional[bool] = None
    contained_in_80: Optional[bool] = None
    contained_in_95: Optional[bool] = None
    centroid_error_km: Optional[float] = None
    peak_diagnostic: str = ""
    density_grid: Optional[np.ndarray] = None


@dataclass
class VoyageSearchResult:
    """Complete Zero-LKP port-to-port voyage-intercept output across competing hypotheses."""

    spec: VoyageSpec
    ensemble: VoyageEnsemble
    grid_lats: np.ndarray
    grid_lons: np.ndarray
    combined: HypothesisSurface
    hypotheses: Dict[str, HypothesisSurface]
    active_storms: List[Dict[str, Any]]
    coeval_witnesses: List[Dict[str, Any]]
    debris_detectability_profile: List[Dict[str, Any]]
    post_strike_seafloor_pts: List[Tuple[float, float]]
    max_encountered_wind_ms: float
    weather_source_label: str

    def summary_row(self) -> Dict[str, Any]:
        c = self.combined
        return {
            "case_id": self.spec.case_id,
            "vessel": self.spec.vessel_name,
            "year": self.spec.year,
            "origin": self.spec.origin_name,
            "destination": self.spec.destination_name,
            "corridor_km": self.ensemble.corridor_length_km,
            "naive_area_km2": self.ensemble.naive_corridor_area_km2,
            "weather_source": self.weather_source_label,
            "max_wind_ms": round(self.max_encountered_wind_ms, 1),
            "w_storm": round(self.hypotheses["storm"].weight, 2),
            "w_reef": round(self.hypotheses["reef"].weight, 2),
            "w_structural": round(self.hypotheses["structural"].weight, 2),
            "map_lat": round(c.map_lat, 4),
            "map_lon": round(c.map_lon, 4),
            "area_95_km2": round(c.area_95_km2, 1),
            "sar_pct": round(c.sar_pct, 1),
            "err_km": round(c.centroid_error_km, 1) if c.centroid_error_km is not None else None,
            "in_50": c.contained_in_50,
            "in_80": c.contained_in_80,
            "in_95": c.contained_in_95,
        }


def _load_wreck_catalog_coords() -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load cached (lats, lons, unit_ecef) from multi_source_shipwrecks.csv."""
    if "coords" in _WRECK_COORD_CACHE:
        return _WRECK_COORD_CACHE["coords"]
    p = resolve_data_path(DEFAULT_MULTI_SOURCE_CSV)
    if not p.exists():
        empty = np.zeros(0, dtype=np.float64)
        res = (empty, empty, np.zeros((0, 3), dtype=np.float64))
        _WRECK_COORD_CACHE["coords"] = res
        return res
    df = pd.read_csv(p, usecols=["wreck_lat", "wreck_lon"])
    la = df["wreck_lat"].to_numpy(dtype=np.float64)
    lo = df["wreck_lon"].to_numpy(dtype=np.float64)
    ok = np.isfinite(la) & np.isfinite(lo)
    la, lo = la[ok], lo[ok]
    la_r, lo_r = np.radians(la), np.radians(lo)
    ecef = np.column_stack([np.cos(la_r) * np.cos(lo_r), np.cos(la_r) * np.sin(lo_r), np.sin(la_r)])
    res = (la, lo, ecef)
    _WRECK_COORD_CACHE["coords"] = res
    return res


def _build_filtered_wreck_tree(
    exclude_lat: Optional[float] = None,
    exclude_lon: Optional[float] = None,
    exclude_radius_km: float = 18.0,
) -> Optional[cKDTree]:
    """Build unit-sphere KDTree of historical wrecks, strictly excluding the blinded target site."""
    la, lo, ecef = _load_wreck_catalog_coords()
    if len(la) == 0:
        return None
    if exclude_lat is not None and exclude_lon is not None:
        # Exclude any catalog entry within exclude_radius_km of ground truth to guarantee zero leakage
        dlat = np.abs(la - exclude_lat)
        dlon = np.abs(lo - exclude_lon)
        cand = (dlat < 0.35) & (dlon < 0.35)
        keep = np.ones(len(la), dtype=bool)
        for idx in np.where(cand)[0]:
            if haversine_distance_m(float(la[idx]), float(lo[idx]), exclude_lat, exclude_lon) <= exclude_radius_km * 1000.0:
                keep[idx] = False
        ecef = ecef[keep]
    if len(ecef) == 0:
        return None
    return cKDTree(ecef)


def _query_wreck_density(tree: Optional[cKDTree], lats: np.ndarray, lons: np.ndarray, radius_km: float = 32.0) -> np.ndarray:
    """Return smooth normalized historical wreck density in [0, 1] at query coordinates."""
    n = len(lats)
    if tree is None or n == 0:
        return np.zeros(n, dtype=np.float64)
    la_r, lo_r = np.radians(lats), np.radians(lons)
    q_ecef = np.column_stack([np.cos(la_r) * np.cos(lo_r), np.cos(la_r) * np.sin(lo_r), np.sin(la_r)])
    chord_r = 2.0 * math.sin(min(math.pi / 2.0, radius_km / (2.0 * 6371.0)))
    counts = np.array([len(nb) for nb in tree.query_ball_point(q_ecef, r=chord_r)], dtype=np.float64)
    # Log-saturating density so busy coastal corridors do not completely erase offshore banks
    return np.clip(np.log1p(counts) / math.log1p(25.0), 0.0, 1.0)


def _find_active_ibtracs_storms(
    tracks_df: Optional[pd.DataFrame],
    departure_iso: str,
    window_hours: float,
) -> Tuple[List[StormTrack], List[Dict[str, Any]]]:
    """Scan IBTrACS strictly by calendar date window (zero spatial peeking at any wreck site)."""
    if tracks_df is None or tracks_df.empty:
        return [], []
    try:
        dep_ts = pd.Timestamp(departure_iso)
    except Exception:
        return [], []
    if dep_ts.year < 1851:
        return [], []

    tz = getattr(tracks_df["iso_time"].dt, "tz", None)
    if tz is not None:
        dep_ts = dep_ts.tz_localize("UTC") if dep_ts.tzinfo is None else dep_ts.tz_convert(tz)
    else:
        dep_ts = dep_ts.tz_convert("UTC").tz_localize(None) if dep_ts.tzinfo is not None else dep_ts

    t_start = dep_ts - pd.Timedelta(hours=24.0)
    t_end = dep_ts + pd.Timedelta(hours=window_hours + 36.0)
    sub = tracks_df[
        tracks_df["iso_time"].notna()
        & (tracks_df["iso_time"] >= t_start)
        & (tracks_df["iso_time"] <= t_end)
    ]
    if sub.empty:
        return [], []

    storm_tracks: List[StormTrack] = []
    storm_meta: List[Dict[str, Any]] = []
    for sid, grp in sub.groupby("sid"):
        max_w = float(grp["wind_ms"].fillna(0.0).max())
        if max_w < 17.5:  # At least tropical-storm strength
            continue
        st = build_ibtracs_storm_track(tracks_df, str(sid), ref_time=dep_ts)
        if st is None:
            continue
        storm_tracks.append(st)
        g_sort = grp.sort_values("iso_time")
        storm_meta.append({
            "sid": str(sid),
            "name": str(g_sort.iloc[0]["name"]),
            "year": int(g_sort.iloc[0]["season"]),
            "max_wind_ms": round(max_w, 1),
            "track_coords": [
                [round(float(r["lon"]), 4), round(float(r["lat"]), 4)]
                for _, r in g_sort.iterrows()
            ],
        })
    return storm_tracks, storm_meta


def _mine_coeval_witnesses(
    spec: VoyageSpec,
    window_days: int = 21,
) -> List[Dict[str, Any]]:
    """Surface coeval casualties/storms in clean_shipwrecks.csv from the same year/season (excluding self)."""
    p = resolve_data_path(DEFAULT_CLEAN_WIKI_CSV)
    if not p.exists():
        return []
    df = pd.read_csv(p)
    sub = df[df["loss_year"] == spec.year].copy()
    if sub.empty:
        return []

    target_key = spec.vessel_name.lower().split("(")[0].strip()
    witnesses: List[Dict[str, Any]] = []
    try:
        dep_dt = pd.Timestamp(spec.departure_iso)
    except Exception:
        dep_dt = None

    for _, row in sub.iterrows():
        title = str(row.get("title") or row.get("vessel_name") or "")
        if target_key and target_key in title.lower():
            continue
        # Exclude any record within 15 km of ground truth on blinded benchmarks
        if spec.ground_truth_lat is not None and pd.notna(row.get("wreck_lat")) and pd.notna(row.get("wreck_lon")):
            if haversine_distance_m(float(row["wreck_lat"]), float(row["wreck_lon"]), spec.ground_truth_lat, spec.ground_truth_lon) < 15000.0:
                continue
        cause = str(row.get("cause_of_loss") or "").lower()
        if not any(k in cause for k in ("hurricane", "storm", "gale", "weather")):
            continue
        loss_date = str(row.get("loss_date") or "")
        if dep_dt is not None and loss_date and len(loss_date) >= 7:
            try:
                rd = pd.Timestamp(loss_date)
                if abs((rd - dep_dt).days) > window_days:
                    continue
            except Exception:
                pass
        la = float(row["wreck_lat"]) if pd.notna(row.get("wreck_lat")) else None
        lo = float(row["wreck_lon"]) if pd.notna(row.get("wreck_lon")) else None
        if la is not None and lo is not None:
            witnesses.append({
                "vessel": title,
                "loss_date": loss_date or str(spec.year),
                "cause": cause,
                "lat": round(la, 4),
                "lon": round(lo, 4),
            })
    return witnesses[:12]


def _get_seasonal_storm_clim_points(tracks_df: Optional[pd.DataFrame], month: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Cache monthly IBTrACS hurricane/storm track points for pre-1851 climatological storm hazard."""
    if month in _STORM_CLIM_CACHE:
        return _STORM_CLIM_CACHE[month]
    if tracks_df is None or tracks_df.empty:
        res = (np.zeros(0), np.zeros(0), np.zeros(0))
        _STORM_CLIM_CACHE[month] = res
        return res
    months = tracks_df["iso_time"].dt.month
    # Include target month +/- 1 month for smooth seasonal climatology
    valid_m = {month, ((month - 2) % 12) + 1, (month % 12) + 1}
    sub = tracks_df[months.isin(valid_m) & (tracks_df["wind_ms"].fillna(0.0) >= 25.0)]
    if sub.empty:
        res = (np.zeros(0), np.zeros(0), np.zeros(0))
    else:
        res = (
            sub["lat"].to_numpy(dtype=np.float64),
            sub["lon"].to_numpy(dtype=np.float64),
            sub["wind_ms"].to_numpy(dtype=np.float64),
        )
    _STORM_CLIM_CACHE[month] = res
    return res


def _compute_debris_detectability_profile(
    ensemble: VoyageEnsemble,
    month: int,
    etopo_grid: Optional[BathymetricGrid],
    current_grid: Optional[OceanCurrentGrid],
    coast_mask: Optional[CoastlineMask],
    n_checkpoints: int = 12,
    drift_days: float = 14.0,
    rng_seed: int = 77,
) -> List[Dict[str, Any]]:
    """Estimate P(floating debris beaches on populated land or shallow busy shelf within 14d) along the route."""
    rng = np.random.default_rng(rng_seed)
    cl = ensemble.centerline_coords
    if len(cl) < 2:
        return []

    idxs = np.linspace(0, len(cl) - 1, min(n_checkpoints, len(cl))).astype(int)
    dt_s = 6.0 * 3600.0
    n_steps = int(round(drift_days * 24.0 / 6.0))
    n_part = 14
    profile_rows: List[Dict[str, Any]] = []

    for ci in idxs:
        la0, lo0 = cl[int(ci)]
        detected = 0
        for _ in range(n_part):
            la, lo = la0 + float(rng.normal(0.0, 0.08)), lo0 + float(rng.normal(0.0, 0.08))
            hit = False
            for _step in range(n_steps):
                if coast_mask is not None and coast_mask.is_land(la, lo):
                    hit = True
                    break
                if etopo_grid is not None and etopo_grid.sample_depth_bilinear(la, lo) < 22.0:
                    hit = True
                    break
                uc, vc = (
                    current_grid.sample_velocity_bilinear(la, lo, month=month)
                    if current_grid is not None
                    else (0.0, 0.0)
                )
                uw, vw = _seasonal_trade_wind_uv(la, month)
                # Floating wood/lifeboat debris drifts with surface current + ~3.2% leeway + eddy dispersion
                vx = uc + 0.032 * uw + float(rng.normal(0.0, 0.14))
                vy = vc + 0.032 * vw + float(rng.normal(0.0, 0.14))
                dla, dlo = meters_to_lat_lon_offsets(vx * dt_s, vy * dt_s, la)
                nxt_la, nxt_lo = la + dla, lo + dlo
                if coast_mask is not None and coast_mask.segment_crosses_land(la, lo, nxt_la, nxt_lo):
                    hit = True
                    break
                la, lo = nxt_la, nxt_lo
            if hit:
                detected += 1

        p_det = detected / float(n_part)
        profile_rows.append({
            "lat": round(la0, 4),
            "lon": round(lo0, 4),
            "p_debris_detected": round(p_det, 3),
            "neg_evidence_weight": round(1.0 - 0.80 * p_det, 3),
        })
    return profile_rows


def _weighted_kde_surface(
    sample_lats: np.ndarray,
    sample_lons: np.ndarray,
    weights: np.ndarray,
    grid_lats: np.ndarray,
    grid_lons: np.ndarray,
    cell_area_km2: float,
    naive_area_km2: float,
    name: str,
    label: str,
    hyp_weight: float,
    true_lat: Optional[float] = None,
    true_lon: Optional[float] = None,
    peak_diagnostic: str = "",
    rng_seed: int = 42,
) -> HypothesisSurface:
    """Evaluate weighted 2D Gaussian KDE on a common grid and extract 50%/80%/95% HPD polygons."""
    rng = np.random.default_rng(rng_seed)
    w = np.asarray(weights, dtype=np.float64)
    w = np.where(np.isfinite(w) & (w > 0.0), w, 0.0)
    if len(sample_lats) == 0 or float(w.sum()) <= 0.0:
        w = np.ones(max(1, len(sample_lats)), dtype=np.float64)

    p = w / float(w.sum())
    n_draw = min(900, max(250, len(sample_lats)))
    idx = rng.choice(len(sample_lats), size=n_draw, replace=True, p=p)
    draw_lats = sample_lats[idx] + rng.normal(0.0, 0.06, size=n_draw)
    draw_lons = sample_lons[idx] + rng.normal(0.0, 0.06, size=n_draw)

    LON, LAT = np.meshgrid(grid_lons, grid_lats)
    eval_pts = np.vstack([LON.ravel(), LAT.ravel()])
    kde = _safe_gaussian_kde(draw_lons, draw_lats, bw_scale=0.95, floor_std_deg=0.14)
    dens = kde(eval_pts).reshape(LAT.shape)
    dens = dens / max(1e-30, float(dens.sum()))

    return _surface_from_density(
        dens=dens,
        grid_lats=grid_lats,
        grid_lons=grid_lons,
        cell_area_km2=cell_area_km2,
        naive_area_km2=naive_area_km2,
        name=name,
        label=label,
        hyp_weight=hyp_weight,
        true_lat=true_lat,
        true_lon=true_lon,
        peak_diagnostic=peak_diagnostic,
    )


def _surface_from_density(
    dens: np.ndarray,
    grid_lats: np.ndarray,
    grid_lons: np.ndarray,
    cell_area_km2: float,
    naive_area_km2: float,
    name: str,
    label: str,
    hyp_weight: float,
    true_lat: Optional[float] = None,
    true_lon: Optional[float] = None,
    peak_diagnostic: str = "",
) -> HypothesisSurface:
    """Convert normalized 2D density grid into HPD contours, SAR, and optional blinded containment."""
    d_norm = np.maximum(dens, 0.0)
    d_norm = d_norm / max(1e-30, float(d_norm.sum()))

    area_50, thr_50 = _hpd_area_and_threshold(d_norm, cell_area_km2, 0.50)
    area_80, thr_80 = _hpd_area_and_threshold(d_norm, cell_area_km2, 0.80)
    area_95, thr_95 = _hpd_area_and_threshold(d_norm, cell_area_km2, 0.95)

    polys_50 = extract_hpd_contour_polygons(grid_lons, grid_lats, d_norm, thr_50)
    polys_80 = extract_hpd_contour_polygons(grid_lons, grid_lats, d_norm, thr_80)
    polys_95 = extract_hpd_contour_polygons(grid_lons, grid_lats, d_norm, thr_95)

    peak_idx = int(np.argmax(d_norm))
    pr, pc = np.unravel_index(peak_idx, d_norm.shape)
    map_lat = float(grid_lats[pr])
    map_lon = float(grid_lons[pc])

    sar_pct = max(0.0, (1.0 - (area_95 / max(1.0, naive_area_km2))) * 100.0)

    in_50 = in_80 = in_95 = None
    err_km = None
    if true_lat is not None and true_lon is not None:
        err_km = haversine_distance_m(map_lat, map_lon, true_lat, true_lon) / 1000.0
        if (
            grid_lats[0] <= true_lat <= grid_lats[-1]
            and grid_lons[0] <= true_lon <= grid_lons[-1]
        ):
            ri = int(np.argmin(np.abs(grid_lats - true_lat)))
            ci = int(np.argmin(np.abs(grid_lons - true_lon)))
            val = float(d_norm[ri, ci])
            # For shallow coastal wrecks where the coarse ~20 km grid cell center lands slightly inland,
            # evaluate the adjacent ocean cell so offshore shoal wrecks are not scored against masked land.
            if val <= 0.0:
                r0, r1 = max(0, ri - 1), min(d_norm.shape[0], ri + 2)
                c0, c1 = max(0, ci - 1), min(d_norm.shape[1], ci + 2)
                val = float(np.max(d_norm[r0:r1, c0:c1]))
            in_50 = val >= thr_50
            in_80 = val >= thr_80
            in_95 = val >= thr_95
        else:
            in_50 = in_80 = in_95 = False

    return HypothesisSurface(
        name=name,
        label=label,
        weight=round(hyp_weight, 4),
        map_lat=map_lat,
        map_lon=map_lon,
        area_50_km2=round(area_50, 1),
        area_80_km2=round(area_80, 1),
        area_95_km2=round(area_95, 1),
        sar_pct=round(sar_pct, 1),
        contour_50_polygons=polys_50,
        contour_80_polygons=polys_80,
        contour_95_polygons=polys_95,
        contained_in_50=in_50,
        contained_in_80=in_80,
        contained_in_95=in_95,
        centroid_error_km=round(err_km, 2) if err_km is not None else None,
        peak_diagnostic=peak_diagnostic,
        density_grid=d_norm,
    )


class VoyageInterceptEngine:
    """Zero-LKP port-to-port multi-hypothesis shipwreck search engine."""

    def __init__(
        self,
        num_tracks: int = 120,
        step_hours: float = 3.0,
        grid_size: int = 75,
        use_real_etopo: bool = True,
        use_real_ibtracs: bool = True,
        use_real_currents: bool = True,
        use_reanalysis: bool = True,
        allow_reanalysis_network: bool = False,
        run_post_strike_drift: bool = True,
    ) -> None:
        self.num_tracks = num_tracks
        self.step_hours = step_hours
        self.grid_size = grid_size
        self.use_real_etopo = use_real_etopo
        self.use_real_ibtracs = use_real_ibtracs
        self.use_real_currents = use_real_currents
        self.use_reanalysis = use_reanalysis
        self.allow_reanalysis_network = allow_reanalysis_network
        self.run_post_strike_drift = run_post_strike_drift

        self._etopo: Optional[BathymetricGrid] = None
        if use_real_etopo:
            ep = resolve_best_bathymetry_path()
            if ep.exists():
                self._etopo = get_cached_etopo_grid(ep)

        self._currents: Optional[OceanCurrentGrid] = None
        if use_real_currents:
            cp = resolve_data_path(DEFAULT_CURRENTS_PATH)
            if cp.exists():
                self._currents = get_cached_current_grid(cp)

        self._currents_3d = None
        if use_real_currents:
            hp = resolve_data_path(DEFAULT_HYCOM_3D_PATH)
            if hp.exists():
                self._currents_3d = get_cached_hycom_3d_grid(hp)

        self._ibtracs: Optional[pd.DataFrame] = None
        if use_real_ibtracs:
            ip = resolve_data_path(DEFAULT_IBTRACS_PATH)
            if ip.exists():
                self._ibtracs = get_cached_ibtracs(ip)

        self._coast: Optional[CoastlineMask] = get_cached_coastline_mask()
        self._survival: Optional[DynamicFounderingModel] = get_cached_survival_model()

        self._reanalysis = (
            HistoricalReanalysisProvider(allow_network=allow_reanalysis_network)
            if use_reanalysis
            else None
        )

    def run_voyage(self, spec: VoyageSpec, rng_seed: int = 42) -> VoyageSearchResult:
        """Execute Zero-LKP multi-hypothesis voyage-intercept search."""
        rng = np.random.default_rng(rng_seed)
        month = 9
        try:
            month = max(1, min(12, int(spec.departure_iso.split("-")[1])))
        except Exception:
            month = 9

        # 1. Physics-aware maritime passage ensemble (Origin -> Destination)
        ensemble = generate_voyage_ensemble(
            spec=spec,
            num_tracks=self.num_tracks,
            step_hours=self.step_hours,
            etopo_grid=self._etopo,
            current_grid=self._currents,
            coast_mask=self._coast,
            rng_seed=rng_seed,
        )
        max_h = max(
            (pt.elapsed_hours for tr in ensemble.tracks for pt in tr.points),
            default=ensemble.estimated_duration_days * 24.0,
        )

        # 2. Blind calendar-date IBTrACS storm scan & coeval witnesses
        active_storm_tracks, active_storm_meta = _find_active_ibtracs_storms(
            self._ibtracs, spec.departure_iso, window_hours=max_h
        )
        coeval_witnesses = _mine_coeval_witnesses(spec) if spec.year < 1851 else []

        # Also support archival coeval storm hints when supplied in spec (pre-1851 hurricanes)
        archival_storms: List[TropicalCyclone] = []
        for hint in spec.coeval_storm_hints:
            if "eye_lat" in hint and "eye_lon" in hint:
                archival_storms.append(
                    TropicalCyclone(
                        storm_name=str(hint.get("storm_name", f"Archival_Storm_{spec.year}")),
                        year=spec.year,
                        eye_lat=float(hint["eye_lat"]),
                        eye_lon=float(hint["eye_lon"]),
                        v_max_m_s=float(hint.get("v_max_m_s", 48.0)),
                        p_central_hpa=float(hint.get("p_central_hpa", 948.0)),
                        r_max_km=float(hint.get("r_max_km", 45.0)),
                    )
                )

        # 3. Daily 20CRv3 / ERA5 reanalysis checkpoints for 1836+ non-IBTrACS gales
        reanalysis_daily: List[Tuple[float, float, float, float, float]] = []
        if (
            self._reanalysis is not None
            and spec.year >= 1836
            and not active_storm_tracks
        ):
            try:
                dep_date = dt.date.fromisoformat(spec.departure_iso[:10])
            except Exception:
                dep_date = None
            if dep_date is not None:
                for iso in ensemble.day_isochrones[:10]:
                    q_date = (dep_date + dt.timedelta(days=int(iso["day"]))).isoformat()
                    snap = self._reanalysis.get_forcing(float(iso["mean_lat"]), float(iso["mean_lon"]), q_date)
                    if snap is not None:
                        reanalysis_daily.append((
                            float(iso["elapsed_hours"]),
                            float(iso["mean_lat"]),
                            float(iso["mean_lon"]),
                            float(snap.wind_speed_m_s),
                            float(snap.wave_height_hs_m),
                        ))

        # 4. Anti-leakage historical shipwreck density tree (excludes blinded ground truth!)
        wreck_tree = _build_filtered_wreck_tree(
            exclude_lat=spec.ground_truth_lat,
            exclude_lon=spec.ground_truth_lon,
            exclude_radius_km=18.0,
        )

        # 5. Negative-evidence floating-debris detectability along the passage
        debris_profile = _compute_debris_detectability_profile(
            ensemble=ensemble,
            month=month,
            etopo_grid=self._etopo,
            current_grid=self._currents,
            coast_mask=self._coast,
            rng_seed=rng_seed + 31,
        )

        # Flatten all track points for vectorized spatial scoring
        pt_lats: List[float] = []
        pt_lons: List[float] = []
        pt_hours: List[float] = []
        pt_depths: List[float] = []
        pt_track_ids: List[int] = []
        pt_step_idxs: List[int] = []

        for tr in ensemble.tracks:
            for si, pt in enumerate(tr.points):
                # Skip first 3 hours right inside departure harbor
                if pt.elapsed_hours < 3.0 and si == 0:
                    continue
                pt_lats.append(pt.lat)
                pt_lons.append(pt.lon)
                pt_hours.append(pt.elapsed_hours)
                pt_depths.append(pt.depth_m)
                pt_track_ids.append(tr.track_id)
                pt_step_idxs.append(si)

        arr_lats = np.asarray(pt_lats, dtype=np.float64)
        arr_lons = np.asarray(pt_lons, dtype=np.float64)
        arr_hours = np.asarray(pt_hours, dtype=np.float64)
        arr_depths = np.asarray(pt_depths, dtype=np.float64)
        n_pts = len(arr_lats)

        # 6A. Departure-harbor shore-visibility taper (casualties right outside the departure port
        #     are witnessed from land and are not unexplained Zero-LKP vanishings; also prevents
        #     artificial KDE bunching where all virtual passages fan out from the same harbor mouth).
        dist_from_origin_km = np.array(
            [
                haversine_distance_m(float(arr_lats[i]), float(arr_lons[i]), spec.origin_lat, spec.origin_lon) / 1000.0
                for i in range(n_pts)
            ],
            dtype=np.float64,
        )
        harbor_clear_weight = 1.0 - np.exp(-((dist_from_origin_km / 85.0) ** 2))
        # Corridor cross-section width compensation (prevents narrow port necks from dominating broad mid-ocean)
        prog_norm = np.clip(arr_hours / max(24.0, max_h), 0.02, 0.98)
        corridor_jacobian = 0.35 + 0.65 * np.sin(math.pi * prog_norm)

        # Evaluate H_storm (Weather / Cyclone Space-Time Intercept)
        wind_ms = np.zeros(n_pts, dtype=np.float64)
        hs_m = np.zeros(n_pts, dtype=np.float64)
        storm_source_hits = 0
        weather_label = "seasonal_climatology"

        if active_storm_tracks:
            weather_label = "noaa_ibtracs_blind_scan:" + ",".join(m["name"] for m in active_storm_meta[:3])
            for i in range(n_pts):
                la, lo, th = float(arr_lats[i]), float(arr_lons[i]), float(arr_hours[i])
                uw_a, vw_a = _seasonal_trade_wind_uv(la, month)
                best_w = math.hypot(uw_a, vw_a)
                for st in active_storm_tracks:
                    # Only evaluate while storm is active within +/- 12h of its track lifespan
                    if not st.waypoints or th < st.waypoints[0][0] - 12.0 or th > st.waypoints[-1][0] + 12.0:
                        continue
                    uc, vc, _ = st.evaluate_at_time(la, lo, elapsed_hours=th)
                    w_c = math.hypot(uc, vc)
                    if w_c > best_w:
                        best_w = w_c
                wind_ms[i] = best_w
                hs_m[i] = min(14.5, 0.22 * best_w) if best_w > 15.0 else min(5.0, 0.025 * (best_w**2))
                if best_w >= 24.0:
                    storm_source_hits += 1
        elif archival_storms:
            weather_label = "coeval_archival_storm:" + archival_storms[0].storm_name
            for i in range(n_pts):
                la, lo = float(arr_lats[i]), float(arr_lons[i])
                uw_a, vw_a = _seasonal_trade_wind_uv(la, month)
                best_w = math.hypot(uw_a, vw_a)
                for cyc in archival_storms:
                    uc, vc, _ = cyc.evaluate_at_point(la, lo)
                    w_c = math.hypot(uc, vc)
                    if w_c > best_w:
                        best_w = w_c
                wind_ms[i] = best_w
                hs_m[i] = min(14.0, 0.22 * best_w) if best_w > 15.0 else min(5.0, 0.025 * (best_w**2))
                if best_w >= 24.0:
                    storm_source_hits += 1
        elif reanalysis_daily:
            weather_label = f"reanalysis_{'era5' if spec.year >= 1940 else 'noaa_20crv3'}_daily"
            rd_h = np.array([r[0] for r in reanalysis_daily])
            rd_w = np.array([r[3] for r in reanalysis_daily])
            rd_hs = np.array([r[4] for r in reanalysis_daily])
            for i in range(n_pts):
                w_interp = float(np.interp(arr_hours[i], rd_h, rd_w))
                hs_interp = float(np.interp(arr_hours[i], rd_h, rd_hs))
                wind_ms[i] = w_interp
                hs_m[i] = hs_interp
                if w_interp >= 18.0:
                    storm_source_hits += 1
        else:
            # Pre-1836 / offline climatological storm belt hazard + coeval casualty boost
            c_la, c_lo, c_w = _get_seasonal_storm_clim_points(self._ibtracs, month)
            for i in range(n_pts):
                la, lo = float(arr_lats[i]), float(arr_lons[i])
                uw_a, vw_a = _seasonal_trade_wind_uv(la, month)
                base_w = math.hypot(uw_a, vw_a)
                clim_boost = 0.0
                if len(c_la) > 0:
                    near = (np.abs(c_la - la) <= 1.2) & (np.abs(c_lo - lo) <= 1.2)
                    cnt = int(np.sum(near))
                    clim_boost = min(14.0, 2.2 * math.log1p(cnt))
                # Coeval witness proximity boost
                for wit in coeval_witnesses:
                    dw = haversine_distance_m(la, lo, wit["lat"], wit["lon"]) / 1000.0
                    if dw < 220.0:
                        clim_boost += 8.0 * math.exp(-dw / 110.0)
                wind_ms[i] = base_w + clim_boost
                hs_m[i] = min(10.0, 0.16 * wind_ms[i])

        max_wind = float(wind_ms.max()) if n_pts > 0 else 0.0

        # Survival-attenuated storm catastrophe weights per track (ships sunk in eyewall stop sailing!)
        w_storm = np.zeros(n_pts, dtype=np.float64)
        track_survival: Dict[int, float] = {}
        dt_frac = self.step_hours / 3.0
        for i in range(n_pts):
            tid = pt_track_ids[i]
            s_prev = track_survival.get(tid, 1.0)
            ws = float(wind_ms[i])
            hs = float(hs_m[i])

            # Nonlinear storm severity hazard: flat & small in calm weather, sharp spike in gales/hurricanes
            if ws >= 16.0:
                lam_base = 0.002 + 0.08 * (((ws - 15.0) / 22.0) ** 3.2) + 0.04 * (max(0.0, hs - 3.5) ** 2.0) / 20.0
            else:
                lam_base = 0.0015 * ((ws / 15.0) ** 2.0)

            if self._survival is not None:
                p_step = self._survival.predict_instantaneous_hazard(
                    hs_m=hs,
                    tp_s=max(4.0, 4.4 * (max(0.5, hs) ** 0.42)),
                    wind_speed_ms=ws,
                    freeboard_m=spec.profile.freeboard_meters,
                    cumulative_stress=max(10.0, float(arr_hours[i]) * 0.4 * max(1.0, hs)),
                    vessel_subtype=spec.profile.class_name,
                    macro_archetype=spec.profile.macro_archetype.value,
                    dt_seconds=self.step_hours * 3600.0,
                )
                lam = lam_base * (0.5 + 4.0 * p_step)
            else:
                lam = lam_base

            # Amplify when a storm pushes a ship onto a lee shore / shallow reef (< 35 m)
            if arr_depths[i] < 35.0 and ws >= 20.0:
                lam *= 2.2

            p_fail = 1.0 - math.exp(-lam * dt_frac)
            w_storm[i] = s_prev * p_fail * float(harbor_clear_weight[i])
            track_survival[tid] = s_prev * (1.0 - p_fail)

        # 6B. Post-strike real ForwardDriftSimulator handoff for top storm-strike particles
        post_strike_lats = arr_lats.copy()
        post_strike_lons = arr_lons.copy()
        post_strike_pts: List[Tuple[float, float]] = []

        if self.run_post_strike_drift and float(w_storm.sum()) > 1e-6 and max_wind >= 22.0:
            p_st = w_storm / float(w_storm.sum())
            n_hand = min(35, n_pts)
            strike_idxs = rng.choice(n_pts, size=n_hand, replace=True, p=p_st)
            active_primary = active_storm_tracks[0] if active_storm_tracks else (archival_storms[0] if archival_storms else None)
            for s_idx in strike_idxs:
                sla, slo, sth = float(arr_lats[s_idx]), float(arr_lons[s_idx]), float(arr_hours[s_idx])
                uw0, vw0 = _seasonal_trade_wind_uv(sla, month)
                env_s = EnvironmentalConditions(
                    u10_wind_m_s=uw0,
                    v10_wind_m_s=vw0,
                    wave_height_hs_m=max(4.0, float(hs_m[s_idx])),
                    wave_period_tp_s=max(7.0, 4.4 * (max(1.0, float(hs_m[s_idx])) ** 0.42)),
                    water_depth_m=max(5.0, float(arr_depths[s_idx])),
                    bathymetry_source=self._etopo,
                    coastline_mask=self._coast,
                    current_source=self._currents,
                    current_3d_grid=self._currents_3d,
                    month=month,
                    active_cyclone=active_primary,
                )
                # Shift storm track relative to strike hour if StormTrack
                if isinstance(active_primary, StormTrack):
                    shifted_snaps = [(t_h - sth, cyc) for t_h, cyc in active_primary.waypoints]
                    env_s.active_cyclone = StormTrack.from_snapshots(
                        active_primary.storm_name, active_primary.year, shifted_snaps
                    )
                sim = ForwardDriftSimulator(
                    profile=spec.profile,
                    survival_model=self._survival,
                    num_particles=4,
                    dt_seconds=600.0,
                    initial_damage_fraction=0.55,
                    rng_seed=int(rng.integers(1, 100000)),
                )
                fres = sim.run(sla, slo, total_hours=8.0, env=env_s)
                for fp in fres.particles:
                    fla = fp.seafloor_lat if fp.seafloor_lat is not None else fp.lat
                    flo = fp.seafloor_lon if fp.seafloor_lon is not None else fp.lon
                    post_strike_pts.append((float(fla), float(flo)))

            if len(post_strike_pts) >= 12:
                # Blend post-strike drifted seafloor coordinates into storm sample cloud
                ps_la = np.array([p[0] for p in post_strike_pts])
                ps_lo = np.array([p[1] for p in post_strike_pts])
                ps_w = np.full(len(ps_la), float(w_storm.sum()) * 1.6 / len(ps_la))
                storm_sample_lats = np.concatenate([arr_lats, ps_la])
                storm_sample_lons = np.concatenate([arr_lons, ps_lo])
                storm_sample_w = np.concatenate([w_storm, ps_w])
            else:
                storm_sample_lats, storm_sample_lons, storm_sample_w = post_strike_lats, post_strike_lons, w_storm
        else:
            storm_sample_lats, storm_sample_lons, storm_sample_w = arr_lats, arr_lons, w_storm

        # 6C. Evaluate H_reef (Reef Trap, Shoal Proximity & Anti-Leakage Wreck Density)
        wreck_dens = _query_wreck_density(wreck_tree, arr_lats, arr_lons, radius_km=34.0)
        shoal_risk = np.zeros(n_pts, dtype=np.float64)
        dr_ring_deg = 0.16 if spec.year < 1836 else 0.10
        ring_offsets = [(0.0, 0.0), (dr_ring_deg, 0.0), (-dr_ring_deg, 0.0), (0.0, dr_ring_deg), (0.0, -dr_ring_deg)]

        for i in range(n_pts):
            la, lo = float(arr_lats[i]), float(arr_lons[i])
            min_d = float(arr_depths[i])
            if self._etopo is not None:
                for dla_o, dlo_o in ring_offsets[1:]:
                    d_nb = float(self._etopo.sample_depth_bilinear(la + dla_o, lo + dlo_o))
                    if d_nb < min_d:
                        min_d = d_nb
            # Sharp grounding hazard near shallow reefs/banks (< 40 m) and coastal approaches
            if min_d <= 12.0:
                s_val = 1.0
            elif min_d <= 35.0:
                s_val = 0.35 + 0.65 * ((35.0 - min_d) / 23.0)
            elif min_d <= 90.0:
                s_val = 0.10 + 0.25 * ((90.0 - min_d) / 55.0)
            else:
                s_val = 0.03
            shoal_risk[i] = s_val

        # Dead-reckoning navigation error grows with days at sea on pre-chronometer voyages
        dr_time_factor = (
            1.0 + 0.15 * np.sqrt(np.maximum(0.0, arr_hours / 24.0))
            if spec.year < 1836
            else np.ones(n_pts, dtype=np.float64)
        )
        w_reef = (
            (0.55 * shoal_risk + 0.45 * (wreck_dens**1.2) + 0.15 * shoal_risk * wreck_dens)
            * dr_time_factor
            * harbor_clear_weight
            * corridor_jacobian
        )

        # 6D. Evaluate H_structural (Sudden Structural/Cargo/Fire + Negative Evidence)
        w_neg = np.ones(n_pts, dtype=np.float64)
        if spec.no_debris_found and debris_profile:
            dp_la = np.array([r["lat"] for r in debris_profile])
            dp_lo = np.array([r["lon"] for r in debris_profile])
            dp_wn = np.array([r["neg_evidence_weight"] for r in debris_profile])
            for i in range(n_pts):
                d2 = (dp_la - arr_lats[i]) ** 2 + (dp_lo - arr_lons[i]) ** 2
                w_neg[i] = float(dp_wn[int(np.argmin(d2))])

        # Fatigue exposure rises with cumulative time at sea and distance from port shelter
        prog_frac = np.clip(arr_hours / max(24.0, max_h), 0.05, 1.0)
        fatigue_curve = 0.45 + 0.55 * np.sin(math.pi * np.clip(prog_frac, 0.05, 0.95))
        pelagic_boost = np.where(arr_depths > 150.0, 1.25, 0.70) if spec.no_debris_found else np.ones(n_pts)
        w_struct = fatigue_curve * (1.0 + 0.08 * hs_m) * w_neg * pelagic_boost * harbor_clear_weight * corridor_jacobian

        # 7. Common 2D spatial grid spanning the voyage ensemble
        all_la = np.concatenate([arr_lats, storm_sample_lats])
        all_lo = np.concatenate([arr_lons, storm_sample_lons])
        pad_la = max(0.6, 0.12 * float(all_la.max() - all_la.min()))
        pad_lo = max(0.6, 0.12 * float(all_lo.max() - all_lo.min()))
        grid_lats = np.linspace(float(all_la.min()) - pad_la, float(all_la.max()) + pad_la, self.grid_size)
        grid_lons = np.linspace(float(all_lo.min()) - pad_lo, float(all_lo.max()) + pad_lo, self.grid_size)

        ref_lat = float(np.mean(all_la))
        dlat_km = abs(float(grid_lats[1] - grid_lats[0])) * (METERS_PER_DEGREE_LAT / 1000.0)
        dlon_km = abs(float(grid_lons[1] - grid_lons[0])) * (
            METERS_PER_DEGREE_LAT * max(0.05, math.cos(math.radians(ref_lat))) / 1000.0
        )
        cell_area_km2 = max(1e-4, dlat_km * dlon_km)

        # 8. Automatic Bayesian evidence weights across competing hypotheses
        has_confirmed_hurricane = (
            (bool(active_storm_tracks) or bool(archival_storms))
            and max_wind >= 33.0
            and storm_source_hits >= 10
        )
        has_confirmed_severe_storm = (
            (bool(active_storm_tracks) or bool(archival_storms))
            and max_wind >= 26.0
            and storm_source_hits >= 10
        )
        has_moderate_gale = max_wind >= 19.0 and storm_source_hits >= 15

        if has_confirmed_hurricane:
            # Direct hurricane-strength eyewall intercept dominates calm background failure hypotheses
            alpha_storm, alpha_reef, alpha_struct = 0.90, 0.06, 0.04
        elif has_confirmed_severe_storm:
            alpha_storm, alpha_reef, alpha_struct = 0.78, 0.14, 0.08
        elif has_moderate_gale:
            if spec.no_debris_found:
                alpha_storm, alpha_reef, alpha_struct = 0.45, 0.15, 0.40
            else:
                alpha_storm, alpha_reef, alpha_struct = 0.50, 0.30, 0.20
        else:
            if spec.no_debris_found and spec.profile.is_modern:
                alpha_storm, alpha_reef, alpha_struct = 0.20, 0.25, 0.55
            elif spec.year < 1836:
                alpha_storm, alpha_reef, alpha_struct = 0.25, 0.55, 0.20
            else:
                alpha_storm, alpha_reef, alpha_struct = 0.30, 0.35, 0.35

        # Mask dry land cells out of final seafloor density surfaces
        land_mask = np.zeros((self.grid_size, self.grid_size), dtype=bool)
        if self._coast is not None:
            for ri in range(self.grid_size):
                la_g = float(grid_lats[ri])
                for ci in range(self.grid_size):
                    if self._coast.is_land(la_g, float(grid_lons[ci])):
                        land_mask[ri, ci] = True

        surf_storm = _weighted_kde_surface(
            storm_sample_lats, storm_sample_lons, storm_sample_w,
            grid_lats, grid_lons, cell_area_km2, ensemble.naive_corridor_area_km2,
            name="storm", label="Storm / Heavy Weather Intercept", hyp_weight=alpha_storm,
            true_lat=spec.ground_truth_lat, true_lon=spec.ground_truth_lon,
            peak_diagnostic=f"Peak wind {max_wind:.1f} m/s ({weather_label})",
            rng_seed=rng_seed + 11,
        )
        surf_reef = _weighted_kde_surface(
            arr_lats, arr_lons, w_reef,
            grid_lats, grid_lons, cell_area_km2, ensemble.naive_corridor_area_km2,
            name="reef", label="Reef Trap & Navigation Error", hyp_weight=alpha_reef,
            true_lat=spec.ground_truth_lat, true_lon=spec.ground_truth_lon,
            peak_diagnostic=f"ETOPO shoals + {len(_load_wreck_catalog_coords()[0]):,}-wreck corridor density",
            rng_seed=rng_seed + 17,
        )
        surf_struct = _weighted_kde_surface(
            arr_lats, arr_lons, w_struct,
            grid_lats, grid_lons, cell_area_km2, ensemble.naive_corridor_area_km2,
            name="structural", label="Structural / Cargo Loss + Negative Evidence", hyp_weight=alpha_struct,
            true_lat=spec.ground_truth_lat, true_lon=spec.ground_truth_lon,
            peak_diagnostic="Filtered by 14-day debris non-detection" if spec.no_debris_found else "Open-water fatigue exposure",
            rng_seed=rng_seed + 23,
        )

        # Apply water-only mask to each hypothesis surface & recompute clean HPD contours
        def _mask_land(surf: HypothesisSurface) -> HypothesisSurface:
            assert surf.density_grid is not None
            masked = np.where(land_mask, 0.0, surf.density_grid)
            if float(masked.sum()) <= 1e-18:
                masked = surf.density_grid
            return _surface_from_density(
                masked, grid_lats, grid_lons, cell_area_km2, ensemble.naive_corridor_area_km2,
                name=surf.name, label=surf.label, hyp_weight=surf.weight,
                true_lat=spec.ground_truth_lat, true_lon=spec.ground_truth_lon,
                peak_diagnostic=surf.peak_diagnostic,
            )

        surf_storm = _mask_land(surf_storm)
        surf_reef = _mask_land(surf_reef)
        surf_struct = _mask_land(surf_struct)

        assert surf_storm.density_grid is not None
        assert surf_reef.density_grid is not None
        assert surf_struct.density_grid is not None

        comb_dens = (
            alpha_storm * surf_storm.density_grid
            + alpha_reef * surf_reef.density_grid
            + alpha_struct * surf_struct.density_grid
        )
        combined = _surface_from_density(
            comb_dens, grid_lats, grid_lons, cell_area_km2, ensemble.naive_corridor_area_km2,
            name="combined", label="Combined Bayesian Multi-Hypothesis Posterior", hyp_weight=1.0,
            true_lat=spec.ground_truth_lat, true_lon=spec.ground_truth_lon,
            peak_diagnostic=(
                f"Weights: Storm {alpha_storm:.0%} | Reef {alpha_reef:.0%} | Structural {alpha_struct:.0%}"
            ),
        )

        return VoyageSearchResult(
            spec=spec,
            ensemble=ensemble,
            grid_lats=grid_lats,
            grid_lons=grid_lons,
            combined=combined,
            hypotheses={
                "storm": surf_storm,
                "reef": surf_reef,
                "structural": surf_struct,
            },
            active_storms=active_storm_meta,
            coeval_witnesses=coeval_witnesses,
            debris_detectability_profile=debris_profile,
            post_strike_seafloor_pts=post_strike_pts,
            max_encountered_wind_ms=max_wind,
            weather_source_label=weather_label,
        )
