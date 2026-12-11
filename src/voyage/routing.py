"""Physics-aware maritime passage routing, sailing polars, and stochastic voyage isochrones.

Generates physically realistic origin-to-destination passage corridors and day-by-day
reachability ensembles when only departure port, departure date, destination port, and
vessel architecture are known (Zero-LKP disappearances).
"""

from dataclasses import dataclass, field
import heapq
import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from src.modules.coastline import CoastlineMask, get_cached_coastline_mask
from src.modules.collision import BathymetricGrid
from src.modules.current import OceanCurrentGrid
from src.profiles.vessel_class import RigType, VesselProfile
from src.utils.geo import (
    METERS_PER_DEGREE_LAT,
    haversine_bearing_deg,
    haversine_distance_m,
    meters_to_lat_lon_offsets,
)

# High-resolution Caribbean & Western Atlantic data domain
BASIN_MIN_LAT = 8.5
BASIN_MAX_LAT = 35.8
BASIN_MIN_LON = -98.2
BASIN_MAX_LON = -54.8

KNOTS_TO_KMH = 1.852
MS_TO_KNOTS = 1.94384449


@dataclass
class VoyageSpec:
    """Port-to-port voyage specification with no intermediate Last Known Position (Zero-LKP)."""

    case_id: str
    vessel_name: str
    year: int
    departure_iso: str
    origin_name: str
    origin_lat: float
    origin_lon: float
    destination_name: str
    destination_lat: float
    destination_lon: float
    profile: VesselProfile
    cruising_speed_knots: Optional[float] = None
    max_voyage_days: Optional[float] = None
    departure_time_uncertainty_hours: float = 8.0
    no_debris_found: bool = False
    is_missing_target: bool = True
    description: str = ""
    intermediate_waypoints: List[Tuple[float, float]] = field(default_factory=list)
    waypoint_dwell_hours: float = 0.0
    coeval_storm_hints: List[Dict[str, Any]] = field(default_factory=list)
    ground_truth_lat: Optional[float] = None
    ground_truth_lon: Optional[float] = None

    @property
    def nominal_speed_knots(self) -> float:
        """Default cruising speed (knots) from hull type when not explicitly stated."""
        if self.cruising_speed_knots is not None and self.cruising_speed_knots > 0.5:
            return float(self.cruising_speed_knots)
        if self.profile.is_modern:
            if self.year >= 1990:
                return 17.5
            if self.year >= 1930:
                return 13.0
            if self.year >= 1880:
                return 10.5
            return 9.0
        # Historical sailing speeds made good over open ocean
        if self.profile.rig_type == RigType.FORE_AND_AFT:
            return 6.0
        if self.profile.mast_count == 2:
            return 5.2
        return 4.6


@dataclass
class VoyagePoint:
    """Single space-time state along a simulated virtual passage."""

    elapsed_hours: float
    lat: float
    lon: float
    heading_deg: float
    speed_knots: float
    depth_m: float


@dataclass
class VoyageTrack:
    """Complete simulated virtual passage from departure port toward destination."""

    track_id: int
    speed_scale: float
    departure_offset_hours: float
    lateral_bias_km: float
    points: List[VoyagePoint]


@dataclass
class VoyageEnsemble:
    """Stochastic ensemble of maritime passages and daily reachability isochrones."""

    spec: VoyageSpec
    effective_dest_lat: float
    effective_dest_lon: float
    centerline_coords: List[Tuple[float, float]]
    tracks: List[VoyageTrack]
    corridor_length_km: float
    estimated_duration_days: float
    naive_corridor_area_km2: float
    day_isochrones: List[Dict[str, Any]]
    alternative_centerlines: List[List[Tuple[float, float]]] = field(default_factory=list)


def _seasonal_trade_wind_uv(lat: float, month: int) -> Tuple[float, float]:
    """Climatological Caribbean / Western Atlantic 10 m wind vector (u_to, v_to) in m/s."""
    # Seasonal shift of subtropical high: slightly north in summer (Jul-Sep), south in winter
    seasonal_shift = 3.0 * math.sin(2.0 * math.pi * (month - 4) / 12.0)
    trade_limit = 27.0 + seasonal_shift
    if lat <= trade_limit - 3.0:
        # Steady ENE trade winds blowing toward WSW
        spd = 7.5 + 1.2 * math.cos(2.0 * math.pi * (month - 1) / 12.0)
        return -0.90 * spd, -0.35 * spd
    if lat >= trade_limit + 5.0:
        # Mid-latitude westerlies blowing toward ENE
        spd = 8.5 + 2.0 * math.cos(2.0 * math.pi * (month - 1) / 12.0)
        return 0.85 * spd, 0.25 * spd
    # Subtropical horse-latitude transition
    frac = (lat - (trade_limit - 3.0)) / 8.0
    u_t, v_t = -6.8, -2.5
    u_w, v_w = 7.2, 2.0
    return (1.0 - frac) * u_t + frac * u_w, (1.0 - frac) * v_t + frac * v_w


def sailing_polar_factor(
    heading_deg: float,
    u_wind_m_s: float,
    v_wind_m_s: float,
    profile: VesselProfile,
) -> float:
    """Return dimensionless sailing VMG multiplier for heading relative to local wind."""
    if profile.is_modern:
        return 1.0
    w_spd = math.hypot(u_wind_m_s, v_wind_m_s)
    if w_spd < 0.8:
        return 0.45
    # Wind direction wind blows FROM (meteorological convention)
    wind_to_deg = (math.degrees(math.atan2(u_wind_m_s, v_wind_m_s)) + 360.0) % 360.0
    wind_from_deg = (wind_to_deg + 180.0) % 360.0
    twa = abs((heading_deg - wind_from_deg + 180.0) % 360.0 - 180.0)

    if profile.rig_type == RigType.FORE_AND_AFT:
        if twa < 45.0:
            return 0.42  # Tacking upwind
        if twa < 75.0:
            return 0.42 + (twa - 45.0) / 30.0 * 0.48
        if twa <= 150.0:
            return 1.06
        return 0.88
    # Square-rigged vessels struggle close to the wind (< 62 deg) and excel on broad reaches
    if twa < 62.0:
        return 0.30
    if twa < 85.0:
        return 0.30 + (twa - 62.0) / 23.0 * 0.55
    if twa <= 155.0:
        return 1.05
    return 0.88


def clip_destination_to_basin(
    origin_lat: float,
    origin_lon: float,
    dest_lat: float,
    dest_lon: float,
    coast_mask: Optional[CoastlineMask] = None,
) -> Tuple[float, float]:
    """If destination lies outside our high-res basin box, project to the open-water basin exit point."""
    if (
        BASIN_MIN_LAT <= dest_lat <= BASIN_MAX_LAT
        and BASIN_MIN_LON <= dest_lon <= BASIN_MAX_LON
    ):
        return dest_lat, dest_lon

    # Parametric intersection along segment from origin toward destination
    t_candidates = []
    dlat = dest_lat - origin_lat
    dlon = dest_lon - origin_lon
    for b_lat in (BASIN_MIN_LAT + 0.25, BASIN_MAX_LAT - 0.25):
        if abs(dlat) > 1e-6:
            t = (b_lat - origin_lat) / dlat
            if 0.0 < t <= 1.0:
                lo = origin_lon + t * dlon
                if BASIN_MIN_LON <= lo <= BASIN_MAX_LON:
                    t_candidates.append(t)
    for b_lon in (BASIN_MIN_LON + 0.25, BASIN_MAX_LON - 0.25):
        if abs(dlon) > 1e-6:
            t = (b_lon - origin_lon) / dlon
            if 0.0 < t <= 1.0:
                la = origin_lat + t * dlat
                if BASIN_MIN_LAT <= la <= BASIN_MAX_LAT:
                    t_candidates.append(t)

    t_hit = min(t_candidates) if t_candidates else 1.0
    ex_lat = min(BASIN_MAX_LAT - 0.2, max(BASIN_MIN_LAT + 0.2, origin_lat + t_hit * dlat))
    ex_lon = min(BASIN_MAX_LON - 0.2, max(BASIN_MIN_LON + 0.2, origin_lon + t_hit * dlon))

    # If the clipped exit point falls on land (e.g. North Carolina coast heading to NY), nudge seaward
    if coast_mask is not None and coast_mask.is_land(ex_lat, ex_lon):
        for r_deg in (0.3, 0.6, 1.0, 1.5, 2.2):
            for ang in (90.0, 120.0, 60.0, 150.0, 30.0, 180.0, 0.0, 270.0):
                cand_la = min(BASIN_MAX_LAT - 0.15, max(BASIN_MIN_LAT + 0.15, ex_lat + r_deg * math.cos(math.radians(ang))))
                cand_lo = min(BASIN_MAX_LON - 0.15, max(BASIN_MIN_LON + 0.15, ex_lon + r_deg * math.sin(math.radians(ang))))
                if not coast_mask.is_land(cand_la, cand_lo):
                    return cand_la, cand_lo
    return ex_lat, ex_lon


def _nudge_to_water(
    lat: float,
    lon: float,
    etopo_grid: Optional[BathymetricGrid],
    coast_mask: Optional[CoastlineMask],
) -> Tuple[float, float]:
    """Ensure port departure/arrival coordinates sit on a navigable offshore water cell."""
    def _is_water(la: float, lo: float) -> bool:
        if coast_mask is not None and coast_mask.is_land(la, lo):
            return False
        if etopo_grid is not None and etopo_grid.sample_depth_bilinear(la, lo) <= 2.0:
            return False
        return True

    if _is_water(lat, lon):
        return lat, lon
    for rad in (0.12, 0.24, 0.40, 0.65, 1.0):
        for deg in range(0, 360, 30):
            cand_la = lat + rad * math.cos(math.radians(deg))
            cand_lo = lon + rad * math.sin(math.radians(deg))
            if _is_water(cand_la, cand_lo):
                return cand_la, cand_lo
    return lat, lon


def route_marine_leg(
    start_lat: float,
    start_lon: float,
    end_lat: float,
    end_lon: float,
    profile: VesselProfile,
    base_speed_knots: float,
    month: int,
    etopo_grid: Optional[BathymetricGrid] = None,
    current_grid: Optional[OceanCurrentGrid] = None,
    coast_mask: Optional[CoastlineMask] = None,
    grid_res_deg: float = 0.22,
    current_weight: float = 1.0,
    avoid_corridor: Optional[Sequence[Tuple[float, float]]] = None,
    avoid_radius_deg: float = 2.0,
    avoid_penalty: float = 2.10,
) -> List[Tuple[float, float]]:
    """Compute a minimum-time navigable marine leg via A* over bathymetry, coastlines, winds, and currents."""
    s_lat, s_lon = _nudge_to_water(start_lat, start_lon, etopo_grid, coast_mask)
    e_lat, e_lon = _nudge_to_water(end_lat, end_lon, etopo_grid, coast_mask)

    direct_km = haversine_distance_m(s_lat, s_lon, e_lat, e_lon) / 1000.0
    if direct_km < 30.0:
        return [(s_lat, s_lon), (e_lat, e_lon)]

    pad_deg = max(2.5, min(6.0, 0.28 * direct_km / 111.0))
    lat_min = max(BASIN_MIN_LAT, min(s_lat, e_lat) - pad_deg)
    lat_max = min(BASIN_MAX_LAT, max(s_lat, e_lat) + pad_deg)
    lon_min = max(BASIN_MIN_LON, min(s_lon, e_lon) - pad_deg)
    lon_max = min(BASIN_MAX_LON, max(s_lon, e_lon) + pad_deg)

    n_lat = max(12, int(round((lat_max - lat_min) / grid_res_deg)) + 1)
    n_lon = max(12, int(round((lon_max - lon_min) / grid_res_deg)) + 1)
    lats = np.linspace(lat_min, lat_max, n_lat)
    lons = np.linspace(lon_min, lon_max, n_lon)

    # Precompute navigable mask and water depth on the routing grid
    navigable = np.ones((n_lat, n_lon), dtype=bool)
    depths = np.full((n_lat, n_lon), 500.0, dtype=np.float64)
    for ri in range(n_lat):
        la = float(lats[ri])
        for ci in range(n_lon):
            lo = float(lons[ci])
            if coast_mask is not None and coast_mask.is_land(la, lo):
                navigable[ri, ci] = False
                depths[ri, ci] = 0.0
                continue
            if etopo_grid is not None:
                d = float(etopo_grid.sample_depth_bilinear(la, lo))
                depths[ri, ci] = d
                if d <= 1.5:
                    navigable[ri, ci] = False

    def _nearest_nav_cell(la: float, lo: float) -> Tuple[int, int]:
        r0 = int(np.argmin(np.abs(lats - la)))
        c0 = int(np.argmin(np.abs(lons - lo)))
        if navigable[r0, c0]:
            return r0, c0
        best_cell = (r0, c0)
        best_d2 = float("inf")
        for dr in range(-5, 6):
            for dc in range(-5, 6):
                rr, cc = r0 + dr, c0 + dc
                if 0 <= rr < n_lat and 0 <= cc < n_lon and navigable[rr, cc]:
                    d2 = dr * dr + dc * dc
                    if d2 < best_d2:
                        best_d2 = d2
                        best_cell = (rr, cc)
        navigable[best_cell[0], best_cell[1]] = True
        return best_cell

    start_cell = _nearest_nav_cell(s_lat, s_lon)
    goal_cell = _nearest_nav_cell(e_lat, e_lon)
    if start_cell == goal_cell:
        return [(s_lat, s_lon), (e_lat, e_lon)]

    # Precompute ocean currents & seasonal winds on routing grid
    u_cur_g = np.zeros((n_lat, n_lon), dtype=np.float64)
    v_cur_g = np.zeros((n_lat, n_lon), dtype=np.float64)
    u_wnd_g = np.zeros((n_lat, n_lon), dtype=np.float64)
    v_wnd_g = np.zeros((n_lat, n_lon), dtype=np.float64)
    for ri in range(n_lat):
        la = float(lats[ri])
        uw, vw = _seasonal_trade_wind_uv(la, month)
        u_wnd_g[ri, :] = uw
        v_wnd_g[ri, :] = vw
        if current_grid is not None:
            for ci in range(n_lon):
                if navigable[ri, ci]:
                    uc, vc = current_grid.sample_velocity_bilinear(la, float(lons[ci]), month=month)
                    u_cur_g[ri, ci] = uc
                    v_cur_g[ri, ci] = vc

    # Optional soft penalty around a previously found route to discover distinct maritime channels
    cell_penalty = np.ones((n_lat, n_lon), dtype=np.float64)
    if avoid_corridor and len(avoid_corridor) >= 5:
        lo_i = max(1, int(0.18 * len(avoid_corridor)))
        hi_i = min(len(avoid_corridor) - 1, int(0.82 * len(avoid_corridor)))
        mid_pts = np.asarray(avoid_corridor[lo_i:hi_i], dtype=np.float64)
        if len(mid_pts) > 0:
            r2_lim = avoid_radius_deg**2
            for ri in range(n_lat):
                la = float(lats[ri])
                dlat2 = (mid_pts[:, 0] - la) ** 2
                for ci in range(n_lon):
                    if not navigable[ri, ci]:
                        continue
                    lo = float(lons[ci])
                    min_d2 = float(np.min(dlat2 + (mid_pts[:, 1] - lo) ** 2))
                    if min_d2 < r2_lim:
                        # Smooth radial penalty peaking on the avoided centerline
                        cell_penalty[ri, ci] = 1.0 + (avoid_penalty - 1.0) * (1.0 - math.sqrt(min_d2) / avoid_radius_deg)

    # 8-connected neighbors
    neighbors = [(-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)]
    # Optimistic upper speed bound (km/h) for admissible A* heuristic
    max_possible_kmh = max(2.0, (base_speed_knots * 1.15 + 3.5) * KNOTS_TO_KMH)
    safe_depth_m = max(14.0, 2.5 * profile.draft_meters)

    def _heuristic_h(r: int, c: int) -> float:
        d_km = haversine_distance_m(float(lats[r]), float(lons[c]), float(lats[goal_cell[0]]), float(lons[goal_cell[1]])) / 1000.0
        return d_km / max_possible_kmh

    g_score: Dict[Tuple[int, int], float] = {start_cell: 0.0}
    came_from: Dict[Tuple[int, int], Tuple[int, int]] = {}
    pq: List[Tuple[float, Tuple[int, int]]] = [(_heuristic_h(*start_cell), start_cell)]
    visited = set()

    found = False
    while pq:
        _, cur = heapq.heappop(pq)
        if cur in visited:
            continue
        visited.add(cur)
        if cur == goal_cell:
            found = True
            break

        r, c = cur
        la1, lo1 = float(lats[r]), float(lons[c])
        g_cur = g_score[cur]

        for dr, dc in neighbors:
            nr, nc = r + dr, c + dc
            if not (0 <= nr < n_lat and 0 <= nc < n_lon) or not navigable[nr, nc]:
                continue
            nxt = (nr, nc)
            if nxt in visited:
                continue

            la2, lo2 = float(lats[nr]), float(lons[nc])
            if coast_mask is not None and coast_mask.segment_crosses_land(la1, lo1, la2, lo2):
                continue

            seg_km = haversine_distance_m(la1, lo1, la2, lo2) / 1000.0
            hdg = haversine_bearing_deg(la1, lo1, la2, lo2)
            hdg_rad = math.radians(hdg)

            # Midpoint wind & current
            uw = 0.5 * (u_wnd_g[r, c] + u_wnd_g[nr, nc])
            vw = 0.5 * (v_wnd_g[r, c] + v_wnd_g[nr, nc])
            uc = 0.5 * (u_cur_g[r, c] + u_cur_g[nr, nc])
            vc = 0.5 * (v_cur_g[r, c] + v_cur_g[nr, nc])

            polar = sailing_polar_factor(hdg, uw, vw, profile)
            # Current component projected onto travel heading (sin=East, cos=North)
            curr_along_kt = current_weight * (uc * math.sin(hdg_rad) + vc * math.cos(hdg_rad)) * MS_TO_KNOTS
            eff_speed_kt = max(0.30 * base_speed_knots, base_speed_knots * polar + curr_along_kt)

            # Captains steer clear of shallow reefs (< safe_depth_m) when planning passages
            shoal_pen = 1.65 if depths[nr, nc] < safe_depth_m else 1.0
            step_hours = (seg_km / (eff_speed_kt * KNOTS_TO_KMH)) * shoal_pen * cell_penalty[nr, nc]
            tentative = g_cur + step_hours

            if tentative < g_score.get(nxt, float("inf")):
                g_score[nxt] = tentative
                came_from[nxt] = cur
                heapq.heappush(pq, (tentative + _heuristic_h(nr, nc), nxt))

    if not found:
        # Fallback: interpolated geodesic nudged off land
        n_pts = max(8, int(direct_km / 25.0))
        pts = []
        for frac in np.linspace(0.0, 1.0, n_pts):
            la = s_lat + float(frac) * (e_lat - s_lat)
            lo = s_lon + float(frac) * (e_lon - s_lon)
            pts.append(_nudge_to_water(la, lo, etopo_grid, coast_mask))
        return pts

    # Reconstruct path and apply light 3-point maritime smoothing (preserving coastline clearance)
    cells = [goal_cell]
    cur = goal_cell
    while cur in came_from:
        cur = came_from[cur]
        cells.append(cur)
    cells.reverse()

    raw_pts: List[Tuple[float, float]] = [(s_lat, s_lon)]
    for r, c in cells[1:-1]:
        raw_pts.append((float(lats[r]), float(lons[c])))
    raw_pts.append((e_lat, e_lon))

    return _smooth_marine_polyline(raw_pts, coast_mask)


def _smooth_marine_polyline(
    pts: List[Tuple[float, float]],
    coast_mask: Optional[CoastlineMask],
    passes: int = 2,
) -> List[Tuple[float, float]]:
    """Apply Chaikin-like midpoint smoothing while rejecting any move that touches vector land."""
    cur = list(pts)
    for _ in range(passes):
        if len(cur) <= 2:
            break
        nxt = [cur[0]]
        for i in range(1, len(cur) - 1):
            cand_la = 0.25 * cur[i - 1][0] + 0.50 * cur[i][0] + 0.25 * cur[i + 1][0]
            cand_lo = 0.25 * cur[i - 1][1] + 0.50 * cur[i][1] + 0.25 * cur[i + 1][1]
            ok = True
            if coast_mask is not None:
                if (
                    coast_mask.is_land(cand_la, cand_lo)
                    or coast_mask.segment_crosses_land(nxt[-1][0], nxt[-1][1], cand_la, cand_lo)
                    or coast_mask.segment_crosses_land(cand_la, cand_lo, cur[i + 1][0], cur[i + 1][1])
                ):
                    ok = False
            nxt.append((cand_la, cand_lo) if ok else cur[i])
        nxt.append(cur[-1])
        cur = nxt
    return cur


def _polyline_cumulative_km(pts: Sequence[Tuple[float, float]]) -> np.ndarray:
    cum = np.zeros(len(pts), dtype=np.float64)
    for i in range(1, len(pts)):
        cum[i] = cum[i - 1] + haversine_distance_m(pts[i - 1][0], pts[i - 1][1], pts[i][0], pts[i][1]) / 1000.0
    return cum


def _interp_along_polyline(
    pts: Sequence[Tuple[float, float]],
    cum_km: np.ndarray,
    dist_km: float,
) -> Tuple[float, float, float]:
    """Return (lat, lon, heading_deg) at cumulative distance `dist_km` along polyline."""
    if dist_km <= 0.0:
        hdg = haversine_bearing_deg(pts[0][0], pts[0][1], pts[1][0], pts[1][1]) if len(pts) > 1 else 0.0
        return pts[0][0], pts[0][1], hdg
    if dist_km >= cum_km[-1]:
        hdg = haversine_bearing_deg(pts[-2][0], pts[-2][1], pts[-1][0], pts[-1][1]) if len(pts) > 1 else 0.0
        return pts[-1][0], pts[-1][1], hdg
    idx = int(np.searchsorted(cum_km, dist_km))
    idx = max(1, min(len(pts) - 1, idx))
    seg_len = max(1e-6, float(cum_km[idx] - cum_km[idx - 1]))
    frac = (dist_km - float(cum_km[idx - 1])) / seg_len
    la = pts[idx - 1][0] + frac * (pts[idx][0] - pts[idx - 1][0])
    lo = pts[idx - 1][1] + frac * (pts[idx][1] - pts[idx - 1][1])
    hdg = haversine_bearing_deg(pts[idx - 1][0], pts[idx - 1][1], pts[idx][0], pts[idx][1])
    return la, lo, hdg


def generate_voyage_ensemble(
    spec: VoyageSpec,
    num_tracks: int = 120,
    step_hours: float = 3.0,
    etopo_grid: Optional[BathymetricGrid] = None,
    current_grid: Optional[OceanCurrentGrid] = None,
    coast_mask: Optional[CoastlineMask] = None,
    rng_seed: int = 42,
) -> VoyageEnsemble:
    """Generate a physics-routed stochastic ensemble of port-to-port virtual passages."""
    rng = np.random.default_rng(rng_seed)
    c_mask = coast_mask if coast_mask is not None else get_cached_coastline_mask()

    # Extract departure calendar month
    month = 9
    try:
        month = int(spec.departure_iso.split("-")[1])
        month = max(1, min(12, month))
    except Exception:
        month = 9

    eff_dest_lat, eff_dest_lon = clip_destination_to_basin(
        spec.origin_lat,
        spec.origin_lon,
        spec.destination_lat,
        spec.destination_lon,
        coast_mask=c_mask,
    )

    waypoints: List[Tuple[float, float]] = [(spec.origin_lat, spec.origin_lon)]
    for wp_lat, wp_lon in spec.intermediate_waypoints:
        waypoints.append((wp_lat, wp_lon))
    waypoints.append((eff_dest_lat, eff_dest_lon))

    base_speed_kt = spec.nominal_speed_knots

    # Build primary optimal route + current-riding variant + penalty-diversified alternative channel
    def _build_full_route(cur_w: float, avoid_line: Optional[List[Tuple[float, float]]] = None) -> List[Tuple[float, float]]:
        full_pts: List[Tuple[float, float]] = []
        for wi in range(len(waypoints) - 1):
            leg = route_marine_leg(
                start_lat=waypoints[wi][0],
                start_lon=waypoints[wi][1],
                end_lat=waypoints[wi + 1][0],
                end_lon=waypoints[wi + 1][1],
                profile=spec.profile,
                base_speed_knots=base_speed_kt,
                month=month,
                etopo_grid=etopo_grid,
                current_grid=current_grid,
                coast_mask=c_mask,
                current_weight=cur_w,
                avoid_corridor=avoid_line,
            )
            if full_pts:
                full_pts.extend(leg[1:])
            else:
                full_pts.extend(leg)
        return full_pts

    primary_line = _build_full_route(1.0)
    alt_channel_line = _build_full_route(1.0, avoid_line=primary_line)
    curr_riding_line = _build_full_route(2.6)
    # Keep alt_channel_line only if it isn't absurdly longer (> 1.35x primary length)
    p_len = float(_polyline_cumulative_km(primary_line)[-1])
    a_len = float(_polyline_cumulative_km(alt_channel_line)[-1])
    centerlines: List[List[Tuple[float, float]]] = [primary_line]
    if a_len <= 1.35 * max(1.0, p_len):
        centerlines.append(alt_channel_line)
    else:
        centerlines.append(_build_full_route(0.35))
    centerlines.append(curr_riding_line)

    primary_cum = _polyline_cumulative_km(primary_line)
    corridor_km = float(primary_cum[-1])
    est_days = max(1.0, corridor_km / max(2.0, base_speed_kt * KNOTS_TO_KMH) / 24.0)

    # Naive port-to-port search corridor area (baseline before weather/reef/negative-evidence narrowing)
    corridor_width_km = max(180.0, min(550.0, 0.40 * corridor_km))
    naive_area_km2 = corridor_km * corridor_width_km

    max_hours = (
        spec.max_voyage_days * 24.0
        if spec.max_voyage_days is not None
        else min(30.0 * 24.0, max(48.0, est_days * 1.45 * 24.0))
    )

    # Pre-chronometer / sailing ships accumulate larger dead-reckoning & lateral route spread
    is_pre_chronometer = spec.year < 1836 or not spec.profile.is_modern
    route_spread_km = (
        min(105.0, max(35.0, 0.085 * corridor_km))
        if is_pre_chronometer
        else min(85.0, max(30.0, 0.065 * corridor_km))
    )
    dr_rate_km_per_sqrt_day = 18.0 if spec.year < 1836 else (10.0 if not spec.profile.is_modern else 5.0)

    # Precompute cumulative km along primary centerline for optional scheduled intermediate port calls
    dwell_distances_km: List[float] = []
    if spec.intermediate_waypoints and spec.waypoint_dwell_hours > 0.0:
        for wp_la, wp_lo in spec.intermediate_waypoints:
            d_wp = [haversine_distance_m(la, lo, wp_la, wp_lo) for la, lo in primary_line]
            dwell_distances_km.append(float(primary_cum[int(np.argmin(d_wp))]))

    tracks: List[VoyageTrack] = []
    cum_list = [_polyline_cumulative_km(cl) for cl in centerlines]

    # Also store all route variant centerlines for visualization
    route_variants: List[List[Tuple[float, float]]] = centerlines
    for tid in range(num_tracks):
        # 50% primary route, 30% alternative sea channel, 20% current-riding route
        bucket = tid % 10
        cl_idx = 0 if bucket < 5 else (1 if bucket < 8 else 2)
        cl = centerlines[cl_idx]
        cl_cum = cum_list[cl_idx]
        cl_total_km = float(cl_cum[-1])

        speed_scale = float(np.clip(rng.lognormal(mean=0.0, sigma=0.14 if not spec.profile.is_modern else 0.10), 0.65, 1.38))
        dep_offset_h = float(np.clip(rng.normal(0.0, spec.departure_time_uncertainty_hours), -24.0, 24.0))
        lat_bias_km = float(rng.normal(0.0, route_spread_km))
        # Subtle systematic current-set / dead-reckoning drift bias for colonial ships
        dr_walk_km = 0.0

        dist_km = 0.0
        elapsed_h = 0.0
        dwell_applied = [False] * len(dwell_distances_km)
        track_pts: List[VoyagePoint] = []

        while elapsed_h <= max_hours + spec.waypoint_dwell_hours * len(dwell_distances_km) and dist_km <= cl_total_km:
            # Apply scheduled port-call layover time once when passing an intermediate port
            for wi_d, dw_km in enumerate(dwell_distances_km):
                if not dwell_applied[wi_d] and dist_km >= dw_km:
                    dwell_applied[wi_d] = True
                    dwell_sample = float(
                        np.clip(rng.normal(spec.waypoint_dwell_hours, 0.25 * spec.waypoint_dwell_hours), 4.0, 48.0)
                    )
                    elapsed_h += dwell_sample
            base_la, base_lo, hdg = _interp_along_polyline(cl, cl_cum, dist_km)
            prog = min(1.0, dist_km / max(1.0, cl_total_km))
            # Taper route spread smoothly to 0 at departure and destination ports
            taper = math.sin(math.pi * prog) ** 0.7 if 0.0 < prog < 1.0 else 0.0
            dr_walk_km += float(rng.normal(0.0, dr_rate_km_per_sqrt_day * math.sqrt(step_hours / 24.0)))
            # Keep port approaches anchored; allow DR wander in open sea
            cross_km = (lat_bias_km + 0.55 * dr_walk_km) * taper

            perp_rad = math.radians((hdg + 90.0) % 360.0)
            dx_m = cross_km * 1000.0 * math.sin(perp_rad)
            dy_m = cross_km * 1000.0 * math.cos(perp_rad)
            dlat, dlon = meters_to_lat_lon_offsets(dx_m, dy_m, base_la)
            la = base_la + dlat
            lo = base_lo + dlon

            # If lateral spread pushes onto dry land, pull back toward centerline edge
            if c_mask is not None and c_mask.is_land(la, lo):
                for shrink in (0.6, 0.3, 0.0):
                    cand_la = base_la + shrink * dlat
                    cand_lo = base_lo + shrink * dlon
                    if not c_mask.is_land(cand_la, cand_lo):
                        la, lo = cand_la, cand_lo
                        break

            depth_m = (
                max(0.0, float(etopo_grid.sample_depth_bilinear(la, lo)))
                if etopo_grid is not None
                else 500.0
            )

            # Local physics-aware progress speed along passage
            uw, vw = _seasonal_trade_wind_uv(la, month)
            uc, vc = (
                current_grid.sample_velocity_bilinear(la, lo, month=month)
                if current_grid is not None
                else (0.0, 0.0)
            )
            polar = sailing_polar_factor(hdg, uw, vw, spec.profile)
            hdg_rad = math.radians(hdg)
            curr_along_kt = (uc * math.sin(hdg_rad) + vc * math.cos(hdg_rad)) * MS_TO_KNOTS
            inst_speed_kt = max(
                0.35 * base_speed_kt,
                (base_speed_kt * polar + curr_along_kt) * speed_scale,
            )

            track_pts.append(
                VoyagePoint(
                    elapsed_hours=round(elapsed_h + dep_offset_h, 2),
                    lat=la,
                    lon=lo,
                    heading_deg=hdg,
                    speed_knots=inst_speed_kt,
                    depth_m=depth_m,
                )
            )

            if dist_km >= cl_total_km:
                break
            dist_km += inst_speed_kt * KNOTS_TO_KMH * step_hours
            elapsed_h += step_hours

        tracks.append(
            VoyageTrack(
                track_id=tid,
                speed_scale=round(speed_scale, 3),
                departure_offset_hours=round(dep_offset_h, 2),
                lateral_bias_km=round(lat_bias_km, 2),
                points=track_pts,
            )
        )

    # Summarize daily reachability isochrones (Day 1, Day 2, ...)
    max_day = max(1, int(math.ceil(est_days * 1.15)))
    day_isochrones: List[Dict[str, Any]] = []
    for day in range(1, max_day + 1):
        target_h = day * 24.0
        d_lats, d_lons = [], []
        for tr in tracks:
            # Find point closest in elapsed time to target_h (within +/- 3h)
            best_pt = None
            best_dt = 3.5
            for pt in tr.points:
                dt = abs(pt.elapsed_hours - target_h)
                if dt < best_dt:
                    best_dt = dt
                    best_pt = pt
            if best_pt is not None:
                d_lats.append(best_pt.lat)
                d_lons.append(best_pt.lon)
        if len(d_lats) >= max(5, num_tracks // 6):
            day_isochrones.append({
                "day": day,
                "elapsed_hours": target_h,
                "mean_lat": round(float(np.mean(d_lats)), 4),
                "mean_lon": round(float(np.mean(d_lons)), 4),
                "std_lat_km": round(float(np.std(d_lats)) * (METERS_PER_DEGREE_LAT / 1000.0), 1),
                "std_lon_km": round(
                    float(np.std(d_lons))
                    * (METERS_PER_DEGREE_LAT * math.cos(math.radians(float(np.mean(d_lats)))) / 1000.0),
                    1,
                ),
                "active_tracks": len(d_lats),
            })

    return VoyageEnsemble(
        spec=spec,
        effective_dest_lat=eff_dest_lat,
        effective_dest_lon=eff_dest_lon,
        centerline_coords=primary_line,
        tracks=tracks,
        corridor_length_km=round(corridor_km, 1),
        estimated_duration_days=round(est_days, 2),
        naive_corridor_area_km2=round(naive_area_km2, 1),
        day_isochrones=day_isochrones,
        alternative_centerlines=route_variants[1:],
    )
