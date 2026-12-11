"""Real environmental data loaders for NOAA ETOPO1 bathymetry and NOAA IBTrACS cyclone tracks."""

import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
import xarray as xr

from src.modules.collision import BathymetricGrid
from src.modules.current import OceanCurrent3DGrid, OceanCurrentGrid
from src.modules.extreme_event import StormTrack, TropicalCyclone
from src.utils.geo import METERS_PER_DEGREE_LAT, knots_to_m_s

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ETOPO_PATH = "data/raw/environmental/caribbean_etopo1.nc"
DEFAULT_ETOPO2022_PATH = "data/raw/environmental/caribbean_etopo2022_30s.nc"
DEFAULT_IBTRACS_PATH = "data/raw/environmental/ibtracs.NA.list.v04r01.csv"
DEFAULT_CURRENTS_PATH = "data/raw/environmental/caribbean_currents_monthly.nc"
DEFAULT_HYCOM_3D_PATH = "data/raw/environmental/caribbean_hycom_3d_currents.nc"


def resolve_best_bathymetry_path(
    preferred: str | Path = DEFAULT_ETOPO_PATH,
) -> Path:
    """Return higher-resolution ETOPO 2022 30s NetCDF when default is requested and 30s is cached."""
    if str(preferred) == DEFAULT_ETOPO_PATH:
        hi_res = resolve_data_path(DEFAULT_ETOPO2022_PATH)
        if hi_res.exists():
            return hi_res
    return resolve_data_path(preferred)


def resolve_data_path(path: str | Path) -> Path:
    """Resolve a data path relative to the current directory first, then the repository root."""
    p = Path(path)
    if p.exists() or p.is_absolute():
        return p
    candidate = REPO_ROOT / p
    return candidate if candidate.exists() else p

# Caribbean, Gulf of Mexico, Florida Straits, Bahamas & Bermuda bounding box
CARIBBEAN_BOUNDS = (8.0, 36.0, -99.0, -54.0)


def load_etopo_bathymetry(nc_path: str | Path = DEFAULT_ETOPO_PATH) -> BathymetricGrid:
    """Load an ETOPO1 / GEBCO NetCDF elevation grid into a BathymetricGrid (positive down depth).

    Args:
        nc_path: Path to NetCDF file containing latitude, longitude, and altitude/elevation.

    Returns:
        BathymetricGrid with positive submerged depth (m) and <= 0 for land.
    """
    path = resolve_data_path(nc_path)
    if not path.exists():
        raise FileNotFoundError(f"Bathymetry NetCDF file not found: {path}")

    with xr.open_dataset(path) as ds:
        lat_name = "latitude" if "latitude" in ds.coords else "lat"
        lon_name = "longitude" if "longitude" in ds.coords else "lon"
        var_name = next(
            (v for v in ("altitude", "elevation", "z", "bathymetry") if v in ds.data_vars),
            None,
        )
        if var_name is None:
            raise ValueError(f"Could not locate elevation variable in {list(ds.data_vars)}")

        lats = np.asarray(ds[lat_name].values, dtype=np.float64)
        lons = np.asarray(ds[lon_name].values, dtype=np.float64)
        elev = np.asarray(ds[var_name].values, dtype=np.float64)

    # Ensure strictly ascending coordinates
    if lats[0] > lats[-1]:
        lats = lats[::-1]
        elev = elev[::-1, :]
    if lons[0] > lons[-1]:
        lons = lons[::-1]
        elev = elev[:, ::-1]

    # Convert elevation (negative below sea level) to positive water depth
    depth_matrix_m = -elev
    return BathymetricGrid(lats=lats, lons=lons, depth_matrix_m=depth_matrix_m)


def load_ocean_currents(nc_path: str | Path = DEFAULT_CURRENTS_PATH) -> OceanCurrentGrid:
    """Load a monthly or static gridded ocean surface current NetCDF into an OceanCurrentGrid.

    Handles NOAA AOML Global Drifter Program climatology (``drifter_monthlymeans.nc``, which stores
    dimensions as ``(ClimatologicalMonth, longitude, latitude)``) as well as CF-standard
    ``(month/time, latitude, longitude)`` or static 2D ``(latitude, longitude)`` layouts.

    Args:
        nc_path: Path to NetCDF file containing zonal (``U``/``u``) and meridional (``V``/``v``)
            current velocities in m/s.

    Returns:
        OceanCurrentGrid standardized to ascending ``lats``, ascending ``lons``, and
        ``(month, lat, lon)`` or ``(lat, lon)`` array layout.
    """
    path = resolve_data_path(nc_path)
    if not path.exists():
        raise FileNotFoundError(f"Ocean currents NetCDF file not found: {path}")

    with xr.open_dataset(path) as ds:
        lat_name = next((c for c in ("latitude", "lat", "Latitude") if c in ds.coords or c in ds.dims), None)
        lon_name = next((c for c in ("longitude", "lon", "Longitude") if c in ds.coords or c in ds.dims), None)
        if lat_name is None or lon_name is None:
            raise ValueError(f"Could not locate latitude/longitude coordinates in {list(ds.coords)}")

        u_name = next((v for v in ("U", "u", "uo", "u_current") if v in ds.data_vars), None)
        v_name = next((v for v in ("V", "v", "vo", "v_current") if v in ds.data_vars), None)
        if u_name is None or v_name is None:
            raise ValueError(f"Could not locate U/V velocity variables in {list(ds.data_vars)}")

        eu_name = next((v for v in ("eU", "eu", "u_err") if v in ds.data_vars), None)
        ev_name = next((v for v in ("eV", "ev", "v_err") if v in ds.data_vars), None)

        u_da = ds[u_name]
        v_da = ds[v_name]
        extra_dims = [d for d in u_da.dims if d not in (lat_name, lon_name)]
        target_dims = tuple(extra_dims[:1]) + (lat_name, lon_name)

        u_arr = np.asarray(u_da.transpose(*target_dims).values, dtype=np.float64)
        v_arr = np.asarray(v_da.transpose(*target_dims).values, dtype=np.float64)
        eu_arr = (
            np.asarray(ds[eu_name].transpose(*target_dims).values, dtype=np.float64)
            if eu_name is not None
            else None
        )
        ev_arr = (
            np.asarray(ds[ev_name].transpose(*target_dims).values, dtype=np.float64)
            if ev_name is not None
            else None
        )
        lats = np.asarray(ds[lat_name].values, dtype=np.float64)
        lons = np.asarray(ds[lon_name].values, dtype=np.float64)

    # Ensure strictly ascending coordinates along lat/lon axes
    lat_axis = -2
    lon_axis = -1
    if lats[0] > lats[-1]:
        lats = lats[::-1]
        u_arr = np.flip(u_arr, axis=lat_axis)
        v_arr = np.flip(v_arr, axis=lat_axis)
        if eu_arr is not None:
            eu_arr = np.flip(eu_arr, axis=lat_axis)
        if ev_arr is not None:
            ev_arr = np.flip(ev_arr, axis=lat_axis)
    if lons[0] > lons[-1]:
        lons = lons[::-1]
        u_arr = np.flip(u_arr, axis=lon_axis)
        v_arr = np.flip(v_arr, axis=lon_axis)
        if eu_arr is not None:
            eu_arr = np.flip(eu_arr, axis=lon_axis)
        if ev_arr is not None:
            ev_arr = np.flip(ev_arr, axis=lon_axis)

    return OceanCurrentGrid(
        lats=lats,
        lons=lons,
        u_m_s=u_arr,
        v_m_s=v_arr,
        eu_m_s=eu_arr,
        ev_m_s=ev_arr,
    )


def load_hycom_3d_currents(
    nc_path: str | Path = DEFAULT_HYCOM_3D_PATH,
) -> OceanCurrent3DGrid:
    """Load 3D multi-depth HYCOM ocean currents (depth x lat x lon) into OceanCurrent3DGrid."""
    path = resolve_data_path(nc_path)
    if not path.exists():
        raise FileNotFoundError(f"HYCOM 3D current NetCDF not found: {path}")
    with xr.open_dataset(path) as ds:
        depths = np.asarray(ds["depth"].values, dtype=np.float64)
        lats = np.asarray(ds["lat"].values, dtype=np.float64)
        lons = np.asarray(ds["lon"].values, dtype=np.float64)
        u_arr = np.asarray(ds["water_u"].values, dtype=np.float64)
        v_arr = np.asarray(ds["water_v"].values, dtype=np.float64)
    if lats[0] > lats[-1]:
        lats = lats[::-1]
        u_arr = np.flip(u_arr, axis=-2)
        v_arr = np.flip(v_arr, axis=-2)
    if lons[0] > lons[-1]:
        lons = lons[::-1]
        u_arr = np.flip(u_arr, axis=-1)
        v_arr = np.flip(v_arr, axis=-1)
    return OceanCurrent3DGrid(depths_m=depths, lats=lats, lons=lons, u_m_s=u_arr, v_m_s=v_arr)


def sample_bathymetry_features(
    grid: BathymetricGrid,
    lat: float,
    lon: float,
    coast_search_deg: float = 3.0,
) -> Dict[str, float]:
    """Sample seafloor depth, local seafloor slope (degrees), and distance to nearest land (km).

    Args:
        grid: Loaded BathymetricGrid (positive = submerged depth, <= 0 = land).
        lat: Target latitude in decimal degrees.
        lon: Target longitude in decimal degrees.
        coast_search_deg: Half-width of local search window (deg) for nearest coastline cell.

    Returns:
        Dictionary with etopo_elevation_m, etopo_depth_m, seafloor_slope_deg, dist_to_coast_km.
    """
    raw_depth = grid.sample_depth_bilinear(lat, lon)
    etopo_depth_m = max(0.0, raw_depth)

    # Estimate local seafloor gradient via central differences (~1 grid step ~ 1.85 km)
    d_lat = float(grid.lats[1] - grid.lats[0])
    d_lon = float(grid.lons[1] - grid.lons[0])
    z_n = grid.sample_depth_bilinear(lat + d_lat, lon)
    z_s = grid.sample_depth_bilinear(lat - d_lat, lon)
    z_e = grid.sample_depth_bilinear(lat, lon + d_lon)
    z_w = grid.sample_depth_bilinear(lat, lon - d_lon)

    dy_m = 2.0 * d_lat * METERS_PER_DEGREE_LAT
    dx_m = 2.0 * d_lon * METERS_PER_DEGREE_LAT * max(0.01, math.cos(math.radians(lat)))
    dz_dy = (z_n - z_s) / max(1.0, dy_m)
    dz_dx = (z_e - z_w) / max(1.0, dx_m)
    slope_deg = math.degrees(math.atan(math.hypot(dz_dx, dz_dy)))

    # Distance to nearest land cell (depth <= 0.0) within local window
    if raw_depth <= 0.0:
        dist_to_coast_km = 0.0
    else:
        i0 = int(np.searchsorted(grid.lats, lat - coast_search_deg, side="left"))
        i1 = int(np.searchsorted(grid.lats, lat + coast_search_deg, side="right"))
        j0 = int(np.searchsorted(grid.lons, lon - coast_search_deg, side="left"))
        j1 = int(np.searchsorted(grid.lons, lon + coast_search_deg, side="right"))
        sub_depth = grid.depth_matrix_m[i0:i1, j0:j1]
        land_idx = np.argwhere(sub_depth <= 0.0)
        if len(land_idx) == 0:
            dist_to_coast_km = coast_search_deg * (METERS_PER_DEGREE_LAT / 1000.0)
        else:
            land_lats = grid.lats[i0 + land_idx[:, 0]]
            land_lons = grid.lons[j0 + land_idx[:, 1]]
            cos_lat = max(0.01, math.cos(math.radians(lat)))
            d_km_y = (land_lats - lat) * (METERS_PER_DEGREE_LAT / 1000.0)
            d_km_x = (land_lons - lon) * (METERS_PER_DEGREE_LAT * cos_lat / 1000.0)
            dist_to_coast_km = float(np.sqrt(d_km_x**2 + d_km_y**2).min())

    return {
        "etopo_elevation_m": round(-raw_depth, 2),
        "etopo_depth_m": round(etopo_depth_m, 2),
        "seafloor_slope_deg": round(slope_deg, 3),
        "dist_to_coast_km": round(dist_to_coast_km, 2),
    }


def _latlon_to_unit_ecef(lats_deg: np.ndarray, lons_deg: np.ndarray) -> np.ndarray:
    """Convert decimal degree arrays to 3D unit-sphere ECEF coordinates for exact great-circle KDTree queries."""
    lat_r = np.radians(lats_deg)
    lon_r = np.radians(lons_deg)
    cos_lat = np.cos(lat_r)
    return np.column_stack((cos_lat * np.cos(lon_r), cos_lat * np.sin(lon_r), np.sin(lat_r)))


def _km_to_unit_chord(radius_km: float, earth_radius_km: float = 6371.0) -> float:
    """Convert great-circle arc distance (km) to 3D Euclidean chord length on the unit sphere."""
    return 2.0 * math.sin(min(math.pi, radius_km / earth_radius_km) / 2.0)


def build_bathymetry_coast_trees(grid: BathymetricGrid) -> Tuple[Optional[cKDTree], Optional[cKDTree]]:
    """Precompute unit-sphere KDTrees of coastal land cells and coastal ocean cells for fast batch queries."""
    is_land = grid.depth_matrix_m <= 0.0
    is_ocean = ~is_land

    # Boundary land cells: land cells adjacent (4-connected) to at least one ocean cell
    ocean_nbr = np.zeros_like(is_land)
    ocean_nbr[1:, :] |= is_ocean[:-1, :]
    ocean_nbr[:-1, :] |= is_ocean[1:, :]
    ocean_nbr[:, 1:] |= is_ocean[:, :-1]
    ocean_nbr[:, :-1] |= is_ocean[:, 1:]
    coast_land_idx = np.argwhere(is_land & ocean_nbr)

    # Boundary ocean cells: ocean cells adjacent to at least one land cell
    land_nbr = np.zeros_like(is_ocean)
    land_nbr[1:, :] |= is_land[:-1, :]
    land_nbr[:-1, :] |= is_land[1:, :]
    land_nbr[:, 1:] |= is_land[:, :-1]
    land_nbr[:, :-1] |= is_land[:, 1:]
    coast_ocean_idx = np.argwhere(is_ocean & land_nbr)

    land_tree = (
        cKDTree(_latlon_to_unit_ecef(grid.lats[coast_land_idx[:, 0]], grid.lons[coast_land_idx[:, 1]]))
        if len(coast_land_idx) > 0
        else None
    )
    ocean_tree = (
        cKDTree(_latlon_to_unit_ecef(grid.lats[coast_ocean_idx[:, 0]], grid.lons[coast_ocean_idx[:, 1]]))
        if len(coast_ocean_idx) > 0
        else None
    )
    return land_tree, ocean_tree


def batch_sample_bathymetry_features(
    grid: BathymetricGrid,
    lats: Sequence[float],
    lons: Sequence[float],
    coast_trees: Optional[Tuple[Optional[cKDTree], Optional[cKDTree]]] = None,
) -> List[Dict[str, Any]]:
    """Fast batch sampling of ETOPO1 depth, seafloor slope, dist_to_coast_km, and dist_to_ocean_km.

    Uses a unit-sphere KDTree over coastline cells so thousands of coordinates execute in <0.2s.
    """
    n = len(lats)
    if n == 0:
        return []

    lat_arr = np.asarray(lats, dtype=np.float64)
    lon_arr = np.asarray(lons, dtype=np.float64)
    land_tree, ocean_tree = coast_trees if coast_trees is not None else build_bathymetry_coast_trees(grid)
    pts_ecef = _latlon_to_unit_ecef(lat_arr, lon_arr)

    if land_tree is not None:
        chords_land, _ = land_tree.query(pts_ecef, k=1)
        dist_land_km = 2.0 * 6371.0 * np.arcsin(np.clip(chords_land / 2.0, 0.0, 1.0))
    else:
        dist_land_km = np.full(n, 333.0, dtype=np.float64)

    if ocean_tree is not None:
        chords_ocean, _ = ocean_tree.query(pts_ecef, k=1)
        dist_ocean_km = 2.0 * 6371.0 * np.arcsin(np.clip(chords_ocean / 2.0, 0.0, 1.0))
    else:
        dist_ocean_km = np.full(n, 0.0, dtype=np.float64)

    d_lat = float(grid.lats[1] - grid.lats[0])
    d_lon = float(grid.lons[1] - grid.lons[0])
    dy_m = max(1.0, 2.0 * d_lat * METERS_PER_DEGREE_LAT)

    results: List[Dict[str, Any]] = []
    for i in range(n):
        lat = float(lat_arr[i])
        lon = float(lon_arr[i])
        raw_depth = grid.sample_depth_bilinear(lat, lon)
        etopo_depth_m = max(0.0, raw_depth)

        z_n = grid.sample_depth_bilinear(lat + d_lat, lon)
        z_s = grid.sample_depth_bilinear(lat - d_lat, lon)
        z_e = grid.sample_depth_bilinear(lat, lon + d_lon)
        z_w = grid.sample_depth_bilinear(lat, lon - d_lon)
        dx_m = max(1.0, 2.0 * d_lon * METERS_PER_DEGREE_LAT * max(0.01, math.cos(math.radians(lat))))
        slope_deg = math.degrees(math.atan(math.hypot((z_e - z_w) / dx_m, (z_n - z_s) / dy_m)))

        d_coast = 0.0 if raw_depth <= 0.0 else float(dist_land_km[i])
        d_ocean = 0.0 if raw_depth > 0.0 else float(dist_ocean_km[i])

        results.append({
            "etopo_elevation_m": round(-raw_depth, 2),
            "etopo_depth_m": round(etopo_depth_m, 2),
            "seafloor_slope_deg": round(slope_deg, 3),
            "dist_to_coast_km": round(d_coast, 2),
            "dist_to_ocean_km": round(d_ocean, 2),
        })
    return results


def load_ibtracs_tracks(
    csv_path: str | Path = DEFAULT_IBTRACS_PATH,
    bounds: Optional[Tuple[float, float, float, float]] = CARIBBEAN_BOUNDS,
) -> pd.DataFrame:
    """Load and clean NOAA IBTrACS North Atlantic best-track CSV into a typed DataFrame.

    Args:
        csv_path: Path to ibtracs.NA.list.v04r01.csv.
        bounds: Optional (min_lat, max_lat, min_lon, max_lon) spatial filter.

    Returns:
        DataFrame with columns: sid, season, name, iso_time, lat, lon, wind_kt,
        wind_ms, pressure_hpa, rmw_km, dist2land_km, nature, subbasin.
    """
    path = resolve_data_path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"IBTrACS CSV file not found: {path}")

    usecols = [
        "SID",
        "SEASON",
        "NAME",
        "ISO_TIME",
        "NATURE",
        "SUBBASIN",
        "LAT",
        "LON",
        "WMO_WIND",
        "WMO_PRES",
        "USA_WIND",
        "USA_PRES",
        "USA_RMW",
        "DIST2LAND",
    ]
    raw = pd.read_csv(path, skiprows=[1], usecols=usecols, low_memory=False)

    df = pd.DataFrame()
    df["sid"] = raw["SID"].astype(str)
    df["season"] = pd.to_numeric(raw["SEASON"], errors="coerce")
    df["name"] = raw["NAME"].astype(str).str.strip()
    df["iso_time"] = pd.to_datetime(raw["ISO_TIME"], errors="coerce", utc=True)
    df["nature"] = raw["NATURE"].astype(str).str.strip()
    df["subbasin"] = raw["SUBBASIN"].astype(str).str.strip()
    df["lat"] = pd.to_numeric(raw["LAT"], errors="coerce")
    df["lon"] = pd.to_numeric(raw["LON"], errors="coerce")

    usa_wind = pd.to_numeric(raw["USA_WIND"], errors="coerce")
    wmo_wind = pd.to_numeric(raw["WMO_WIND"], errors="coerce")
    df["wind_kt"] = usa_wind.fillna(wmo_wind)
    df["wind_ms"] = df["wind_kt"].apply(lambda x: knots_to_m_s(float(x)) if pd.notna(x) else np.nan)

    usa_pres = pd.to_numeric(raw["USA_PRES"], errors="coerce")
    wmo_pres = pd.to_numeric(raw["WMO_PRES"], errors="coerce")
    df["pressure_hpa"] = usa_pres.fillna(wmo_pres)

    rmw_nmi = pd.to_numeric(raw["USA_RMW"], errors="coerce")
    df["rmw_km"] = rmw_nmi * 1.852
    df["dist2land_km"] = pd.to_numeric(raw["DIST2LAND"], errors="coerce")

    df = df.dropna(subset=["season", "lat", "lon"]).copy()
    df["season"] = df["season"].astype(int)

    if bounds is not None:
        min_lat, max_lat, min_lon, max_lon = bounds
        df = df[
            (df["lat"] >= min_lat)
            & (df["lat"] <= max_lat)
            & (df["lon"] >= min_lon)
            & (df["lon"] <= max_lon)
        ].copy()

    return df.reset_index(drop=True)


def ibtracs_row_to_cyclone(row: pd.Series | Dict[str, Any]) -> TropicalCyclone:
    """Convert a single IBTrACS track row into a physics TropicalCyclone instance."""
    v_max_ms = float(row["wind_ms"]) if pd.notna(row.get("wind_ms")) else 25.0
    p_central = float(row["pressure_hpa"]) if pd.notna(row.get("pressure_hpa")) else 990.0
    rmw_km = float(row["rmw_km"]) if pd.notna(row.get("rmw_km")) and float(row["rmw_km"]) > 5.0 else 35.0
    return TropicalCyclone(
        storm_name=str(row.get("name", "UNNAMED")),
        year=int(row["season"]),
        eye_lat=float(row["lat"]),
        eye_lon=float(row["lon"]),
        v_max_m_s=max(5.0, v_max_ms),
        p_central_hpa=min(1010.0, max(870.0, p_central)),
        r_max_km=min(150.0, max(10.0, rmw_km)),
    )


def _align_timestamp_tz(ts: pd.Timestamp, series: pd.Series) -> pd.Timestamp:
    """Align a pandas Timestamp's UTC timezone awareness to match ``series``."""
    target_tz = getattr(series.dt, "tz", None)
    if target_tz is not None:
        return ts.tz_localize("UTC") if ts.tzinfo is None else ts.tz_convert(target_tz)
    return ts.tz_convert("UTC").tz_localize(None) if ts.tzinfo is not None else ts


def build_ibtracs_storm_track(
    tracks_df: pd.DataFrame,
    sid: str,
    ref_time: pd.Timestamp,
) -> Optional[StormTrack]:
    """Build a time-evolving StormTrack for a single IBTrACS storm SID centered at ``ref_time``.

    Elapsed hours on each waypoint are relative to ``ref_time`` (negative before, positive after),
    with finite-difference forward translation speeds computed from consecutive 3h/6h fixes.
    """
    sub = tracks_df[tracks_df["sid"] == sid].dropna(subset=["iso_time", "lat", "lon"]).sort_values("iso_time")
    if sub.empty:
        return None
    ref_aligned = _align_timestamp_tz(pd.Timestamp(ref_time), sub["iso_time"])
    timed_snaps = []
    for _, r in sub.iterrows():
        dt_h = float((r["iso_time"] - ref_aligned).total_seconds() / 3600.0)
        timed_snaps.append((dt_h, ibtracs_row_to_cyclone(r)))
    name = str(sub.iloc[0]["name"])
    year = int(sub.iloc[0]["season"])
    return StormTrack.from_snapshots(storm_name=name, year=year, timed_snapshots=timed_snaps)


def extract_site_storm_chronology(
    tracks_df: pd.DataFrame,
    lat: float,
    lon: float,
    start_year: int,
    max_dist_km: float = 150.0,
    min_wind_ms: float = 33.0,
    after_iso_time: Optional[str] = None,
) -> List[TropicalCyclone]:
    """Extract all historical IBTrACS cyclones (>= ``min_wind_ms``) passing within ``max_dist_km`` after ``start_year``.

    When ``after_iso_time`` is provided, restricts strictly to storms occurring more than 72 hours
    after the casualty timestamp so neither pre-loss storms from earlier in the same season nor the
    sinking hurricane itself are replayed as post-depositional events.
    """
    sub = tracks_df[tracks_df["season"] >= int(start_year)]
    if after_iso_time and not sub.empty:
        try:
            cutoff = _align_timestamp_tz(pd.Timestamp(after_iso_time), sub["iso_time"])
            sub = sub[sub["iso_time"].notna() & (sub["iso_time"] > (cutoff + pd.Timedelta(days=3)))]
        except Exception:
            sub = tracks_df[tracks_df["season"] > int(start_year)]
    if sub.empty:
        return []
    lat_r = math.radians(lat)
    lon_r = math.radians(lon)
    t_lats = np.radians(sub["lat"].to_numpy(dtype=np.float64))
    t_lons = np.radians(sub["lon"].to_numpy(dtype=np.float64))
    dlat = t_lats - lat_r
    dlon = t_lons - lon_r
    a = np.sin(dlat / 2.0) ** 2 + math.cos(lat_r) * np.cos(t_lats) * (np.sin(dlon / 2.0) ** 2)
    dist_km = 2.0 * 6371.0 * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))

    mask = (dist_km <= max_dist_km) & (sub["wind_ms"].fillna(0.0).to_numpy() >= min_wind_ms)
    if not np.any(mask):
        return []

    near = sub.loc[mask].copy()
    near["_dist_km"] = dist_km[mask]
    # Keep closest approach per storm SID
    idx_min = near.groupby("sid", sort=False)["_dist_km"].idxmin()
    closest = near.loc[idx_min].sort_values("iso_time")
    return [ibtracs_row_to_cyclone(r) for _, r in closest.iterrows()]


def summarize_site_cyclone_exposure(
    tracks_df: pd.DataFrame,
    lat: float,
    lon: float,
    radius_km: float = 150.0,
    loss_year: Optional[int] = None,
    loss_year_radius_km: float = 250.0,
) -> Dict[str, Any]:
    """Compute real historical IBTrACS cyclone climatology & loss-year storm match at (lat, lon).

    Uses vectorized Haversine distance over the filtered basin IBTrACS DataFrame.
    """
    lat_r = math.radians(lat)
    lon_r = math.radians(lon)
    t_lats = np.radians(tracks_df["lat"].to_numpy(dtype=np.float64))
    t_lons = np.radians(tracks_df["lon"].to_numpy(dtype=np.float64))

    dlat = t_lats - lat_r
    dlon = t_lons - lon_r
    a = np.sin(dlat / 2.0) ** 2 + math.cos(lat_r) * np.cos(t_lats) * (np.sin(dlon / 2.0) ** 2)
    dist_km = 2.0 * 6371.0 * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))

    span_years = max(1, int(tracks_df["season"].max()) - int(tracks_df["season"].min()) + 1)
    near_mask = dist_km <= radius_km
    near = tracks_df.loc[near_mask]

    if near.empty:
        storm_count = 0
        hurricane_count = 0
        major_count = 0
        max_wind_ms = 0.0
        mean_storm_wind_ms = 0.0
    else:
        per_storm = near.groupby("sid", sort=False)["wind_kt"].max()
        storm_count = int(len(per_storm))
        hurricane_count = int((per_storm >= 64.0).sum())
        major_count = int((per_storm >= 96.0).sum())
        valid_winds = near["wind_ms"].dropna()
        max_wind_ms = float(valid_winds.max()) if not valid_winds.empty else 0.0
        mean_storm_wind_ms = float(per_storm.dropna().mean() * 0.514444) if not per_storm.dropna().empty else 0.0

    # Loss-year storm match (only meaningful inside IBTrACS observational era >= 1851)
    ly_storms = None
    ly_nearest_name = None
    ly_nearest_km = None
    ly_strongest_name = None
    ly_max_wind_ms = None
    ly_min_pres_hpa = None

    if loss_year is not None and int(loss_year) >= int(tracks_df["season"].min()):
        yr_mask = (tracks_df["season"].to_numpy() == int(loss_year)) & (dist_km <= loss_year_radius_km)
        if np.any(yr_mask):
            yr_df = tracks_df.loc[yr_mask].copy()
            yr_dists = dist_km[yr_mask]
            ly_storms = int(yr_df["sid"].nunique())
            best_idx = int(np.argmin(yr_dists))
            ly_nearest_name = str(yr_df.iloc[best_idx]["name"])
            ly_nearest_km = round(float(yr_dists[best_idx]), 1)
            w_vals = yr_df["wind_ms"].dropna()
            p_vals = yr_df["pressure_hpa"].dropna()
            if not w_vals.empty:
                strongest_row = yr_df.loc[w_vals.idxmax()]
                ly_strongest_name = str(strongest_row["name"])
                ly_max_wind_ms = round(float(w_vals.max()), 2)
            ly_min_pres_hpa = round(float(p_vals.min()), 1) if not p_vals.empty else None
        else:
            ly_storms = 0

    return {
        "ibtracs_storms_150km": storm_count,
        "ibtracs_hurricanes_150km": hurricane_count,
        "ibtracs_major_hurricanes_150km": major_count,
        "ibtracs_annual_storm_rate": round(storm_count / span_years, 4),
        "ibtracs_site_max_wind_ms": round(max_wind_ms, 2),
        "ibtracs_site_mean_storm_wind_ms": round(mean_storm_wind_ms, 2),
        "loss_year_storms_250km": ly_storms,
        "loss_year_nearest_storm": ly_nearest_name,
        "loss_year_nearest_storm_km": ly_nearest_km,
        "loss_year_strongest_storm": ly_strongest_name,
        "loss_year_max_wind_ms": ly_max_wind_ms,
        "loss_year_min_pres_hpa": ly_min_pres_hpa,
    }


def batch_summarize_cyclone_exposure(
    tracks_df: pd.DataFrame,
    lats: Sequence[float],
    lons: Sequence[float],
    loss_years: Sequence[Optional[int]],
    radius_km: float = 150.0,
    loss_year_radius_km: float = 250.0,
) -> List[Dict[str, Any]]:
    """Fast KDTree-accelerated batch computation of IBTrACS cyclone exposure & loss-year storm match.

    Uses exact 3D unit-sphere chord queries so results match `summarize_site_cyclone_exposure`
    while scaling cleanly to thousands of shipwreck coordinates in ~1-2 seconds.
    """
    n = len(lats)
    if n == 0:
        return []

    t_lats = tracks_df["lat"].to_numpy(dtype=np.float64)
    t_lons = tracks_df["lon"].to_numpy(dtype=np.float64)
    t_seasons = tracks_df["season"].to_numpy(dtype=np.int32)
    t_sids = tracks_df["sid"].to_numpy()
    # Map unique SIDs to integer codes for vectorized per-storm aggregation
    sid_codes, _ = pd.factorize(t_sids, sort=False)
    sid_codes = sid_codes.astype(np.int32)
    t_names = tracks_df["name"].to_numpy()
    t_wind_kt = tracks_df["wind_kt"].to_numpy(dtype=np.float64)
    t_wind_ms = tracks_df["wind_ms"].to_numpy(dtype=np.float64)
    t_pres = tracks_df["pressure_hpa"].to_numpy(dtype=np.float64)

    min_season = int(t_seasons.min())
    span_years = max(1, int(t_seasons.max()) - min_season + 1)

    track_ecef = _latlon_to_unit_ecef(t_lats, t_lons)
    track_tree = cKDTree(track_ecef)

    site_ecef = _latlon_to_unit_ecef(
        np.asarray(lats, dtype=np.float64),
        np.asarray(lons, dtype=np.float64),
    )

    r_clim_chord = _km_to_unit_chord(radius_km)
    clim_neighbors = track_tree.query_ball_point(site_ecef, r=r_clim_chord)

    # Only run the wider 250 km query for sites that actually have an IBTrACS-era loss_year
    r_ly_chord = _km_to_unit_chord(loss_year_radius_km)
    ly_indices_needed = [
        i for i, yr in enumerate(loss_years)
        if yr is not None and int(yr) >= min_season
    ]
    ly_neighbors_map: Dict[int, List[int]] = {}
    if ly_indices_needed:
        ly_pts = site_ecef[ly_indices_needed]
        ly_nbrs_list = track_tree.query_ball_point(ly_pts, r=r_ly_chord)
        for site_idx, nbrs in zip(ly_indices_needed, ly_nbrs_list, strict=True):
            ly_neighbors_map[site_idx] = nbrs

    results: List[Dict[str, Any]] = []
    for i in range(n):
        nbrs = clim_neighbors[i]
        if not nbrs:
            storm_count = 0
            hurricane_count = 0
            major_count = 0
            max_wind_ms = 0.0
            mean_storm_wind_ms = 0.0
        else:
            idx = np.asarray(nbrs, dtype=np.int32)
            s_codes = sid_codes[idx]
            w_kt = t_wind_kt[idx]
            w_ms = t_wind_ms[idx]

            # Aggregate max wind_kt per distinct storm SID without pandas overhead
            storm_max_kt: Dict[int, float] = {}
            for sc, wk in zip(s_codes.tolist(), w_kt.tolist(), strict=True):
                if math.isnan(wk):
                    if sc not in storm_max_kt:
                        storm_max_kt[sc] = math.nan
                else:
                    prev = storm_max_kt.get(sc)
                    if prev is None or math.isnan(prev) or wk > prev:
                        storm_max_kt[sc] = wk

            storm_count = len(storm_max_kt)
            valid_storm_kt = [v for v in storm_max_kt.values() if not math.isnan(v)]
            hurricane_count = sum(1 for v in valid_storm_kt if v >= 64.0)
            major_count = sum(1 for v in valid_storm_kt if v >= 96.0)
            valid_ms = w_ms[~np.isnan(w_ms)]
            max_wind_ms = float(valid_ms.max()) if len(valid_ms) > 0 else 0.0
            mean_storm_wind_ms = (
                float(sum(valid_storm_kt) / len(valid_storm_kt) * 0.514444)
                if valid_storm_kt
                else 0.0
            )

        ly_storms = None
        ly_nearest_name = None
        ly_nearest_km = None
        ly_strongest_name = None
        ly_max_wind_ms = None
        ly_min_pres_hpa = None

        yr = loss_years[i]
        if yr is not None and int(yr) >= min_season:
            yr_int = int(yr)
            cand = ly_neighbors_map.get(i, [])
            if cand:
                c_idx = np.asarray(cand, dtype=np.int32)
                c_idx = c_idx[t_seasons[c_idx] == yr_int]
            else:
                c_idx = np.empty(0, dtype=np.int32)

            if len(c_idx) > 0:
                # Exact great-circle distance from unit-sphere dot product
                dots = np.clip(track_ecef[c_idx] @ site_ecef[i], -1.0, 1.0)
                dists_km = 6371.0 * np.arccos(dots)
                ly_storms = int(len(set(sid_codes[c_idx].tolist())))
                best_pos = int(np.argmin(dists_km))
                ly_nearest_name = str(t_names[c_idx[best_pos]])
                ly_nearest_km = round(float(dists_km[best_pos]), 1)

                w_vals = t_wind_ms[c_idx]
                valid_w_pos = np.where(~np.isnan(w_vals))[0]
                if len(valid_w_pos) > 0:
                    strongest_pos = int(valid_w_pos[int(np.argmax(w_vals[valid_w_pos]))])
                    ly_strongest_name = str(t_names[c_idx[strongest_pos]])
                    ly_max_wind_ms = round(float(w_vals[strongest_pos]), 2)

                p_vals = t_pres[c_idx]
                valid_p = p_vals[~np.isnan(p_vals)]
                if len(valid_p) > 0:
                    ly_min_pres_hpa = round(float(valid_p.min()), 1)
            else:
                ly_storms = 0

        results.append({
            "ibtracs_storms_150km": storm_count,
            "ibtracs_hurricanes_150km": hurricane_count,
            "ibtracs_major_hurricanes_150km": major_count,
            "ibtracs_annual_storm_rate": round(storm_count / span_years, 4),
            "ibtracs_site_max_wind_ms": round(max_wind_ms, 2),
            "ibtracs_site_mean_storm_wind_ms": round(mean_storm_wind_ms, 2),
            "loss_year_storms_250km": ly_storms,
            "loss_year_nearest_storm": ly_nearest_name,
            "loss_year_nearest_storm_km": ly_nearest_km,
            "loss_year_strongest_storm": ly_strongest_name,
            "loss_year_max_wind_ms": ly_max_wind_ms,
            "loss_year_min_pres_hpa": ly_min_pres_hpa,
        })

    return results


def build_monthly_storm_timeseries(tracks_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate IBTrACS basin tracks into a continuous monthly cyclone time series.

    Returns a continuous monthly DataFrame (1851-01 to max season) with storm counts,
    hurricane counts, major hurricane counts, max wind speed (m/s), min pressure (hPa),
    and an Accumulated Cyclone Energy (ACE) proxy in 10^4 kt^2.
    """
    valid = tracks_df.dropna(subset=["iso_time"]).copy()
    valid["year"] = valid["iso_time"].dt.year
    valid["month"] = valid["iso_time"].dt.month
    valid["year_month"] = valid["iso_time"].dt.strftime("%Y-%m")

    # Standard WMO/NOAA ACE sums V_max^2 / 10^4 strictly at 6-hourly synoptic times
    # (00, 06, 12, 18 UTC, minute == 0) for tropical/subtropical systems (TS, SS, or NR/blank)
    # with wind >= 34 kt — preventing 2x inflation from 3-hourly & extratropical (ET/DS) rows.
    is_6hr = (valid["iso_time"].dt.hour % 6 == 0) & (valid["iso_time"].dt.minute == 0)
    if "nature" in valid.columns:
        nat = valid["nature"].fillna("").astype(str).str.strip().str.upper()
        is_tropical = nat.isin({"TS", "SS", "NR", ""})
    else:
        is_tropical = pd.Series(True, index=valid.index)
    valid["ace_contrib"] = np.where(
        is_6hr & is_tropical & (valid["wind_kt"].fillna(0.0) >= 34.0),
        (valid["wind_kt"].fillna(0.0) ** 2) / 10000.0,
        0.0,
    )

    # Storm-month peak wind for accurate per-month storm/hurricane counts
    storm_month = (
        valid.groupby(["year_month", "sid"], as_index=False)
        .agg(peak_wind_kt=("wind_kt", "max"), min_pres=("pressure_hpa", "min"))
    )
    monthly_counts = (
        storm_month.groupby("year_month", as_index=False)
        .agg(
            storm_count=("sid", "nunique"),
            hurricane_count=("peak_wind_kt", lambda s: int((s >= 64.0).sum())),
            major_hurricane_count=("peak_wind_kt", lambda s: int((s >= 96.0).sum())),
            max_wind_kt=("peak_wind_kt", "max"),
            min_pressure_hpa=("min_pres", "min"),
        )
    )
    monthly_ace = valid.groupby("year_month", as_index=False).agg(
        track_points=("sid", "count"),
        ace_proxy=("ace_contrib", "sum"),
    )

    merged = monthly_counts.merge(monthly_ace, on="year_month", how="outer")

    # Build complete continuous monthly index from first month to last observed month (no future zero-padding)
    min_year = int(valid["year"].min())
    max_dt = valid["iso_time"].max()
    max_year = int(max_dt.year)
    max_month = int(max_dt.month)
    full_dates = pd.date_range(f"{min_year}-01-01", f"{max_year}-{max_month:02d}-01", freq="MS")
    calendar = pd.DataFrame({
        "date": full_dates.strftime("%Y-%m-%d"),
        "year_month": full_dates.strftime("%Y-%m"),
        "year": full_dates.year,
        "month": full_dates.month,
    })

    ts = calendar.merge(merged, on="year_month", how="left")
    for col in ("storm_count", "hurricane_count", "major_hurricane_count", "track_points"):
        ts[col] = ts[col].fillna(0).astype(int)
    ts["ace_proxy"] = ts["ace_proxy"].fillna(0.0).round(3)
    ts["max_wind_ms"] = ts["max_wind_kt"].apply(
        lambda x: round(knots_to_m_s(float(x)), 2) if pd.notna(x) else 0.0
    )
    ts["max_wind_kt"] = ts["max_wind_kt"].fillna(0.0).round(1)
    ts["min_pressure_hpa"] = ts["min_pressure_hpa"].round(1)

    return ts
