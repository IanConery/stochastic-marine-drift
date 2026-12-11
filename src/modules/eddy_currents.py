"""Eddy-resolving daily 3D ocean current reanalysis (1993+) and historical meander ensembles.

Provides two capabilities addressing monthly-climatology smearing of the Loop Current, Florida
Current, and Gulf Stream:
  1. ``HistoricalEddyCurrentProvider`` (1993–present, with GODAS fallback back to 1980): fetches and
     locally caches date-specific 3D ocean current patches from HYCOM GOFS 3.1 Reanalysis
     (``GLBv0.08/expt_53.X``, 1/12° ≈ 8 km, 1994–2015), HYCOM ``GLBy0.08/expt_93.0`` (2018–2024),
     and NOAA PSL GODAS (1980–present), converting each patch into an ``eddy_resolved=True``
     ``(OceanCurrentGrid, OceanCurrent3DGrid)`` pair.
  2. ``sample_meander_realization`` (pre-1993 historical losses): replaces a single blurred 30-year
     monthly mean jet with coherent cross-stream meander realizations (inshore, central, and
     offshore jet axes) coupled with Little Ice Age western-boundary transport scaling.
"""

from __future__ import annotations

from dataclasses import dataclass
import datetime as dt
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from src.modules.current import OceanCurrent3DGrid, OceanCurrentGrid
from src.modules.data_loaders import resolve_data_path
from src.modules.paleoclimate import paleo_western_boundary_current_scale
from src.utils.geo import meters_to_lat_lon_offsets

DEFAULT_EDDY_CACHE_PATH = "data/raw/reanalysis/daily_eddy_currents_cache.json"
HYCOM_53X_BASE = "https://tds.hycom.org/thredds/dodsC/GLBv0.08/expt_53.X/data"
HYCOM_930_URL = "https://tds.hycom.org/thredds/dodsC/GLBy0.08/expt_93.0"
NOAA_GODAS_BASE = "https://psl.noaa.gov/thredds/dodsC/Datasets/godas"

TARGET_BAROCLINIC_DEPTHS_M = (0.0, 12.0, 30.0, 75.0, 150.0, 350.0, 800.0, 1500.0, 2500.0, 4000.0)


def _parse_utc_datetime(date_iso: str) -> Optional[dt.datetime]:
    if not date_iso:
        return None
    s = date_iso.strip()
    try:
        if len(s) >= 13 and (" " in s or "T" in s):
            t = dt.datetime.fromisoformat(s.replace("Z", "+00:00"))
            if t.tzinfo is not None:
                t = t.astimezone(dt.timezone.utc).replace(tzinfo=None)
            return t
        d = dt.date.fromisoformat(s[:10])
        return dt.datetime(d.year, d.month, d.day, 12, 0, 0)
    except ValueError:
        return None


def _eddy_cache_key(lat: float, lon: float, date_iso: str) -> str:
    return f"{round(float(lat), 1):.1f},{round(float(lon), 1):.1f},{date_iso.strip()[:13]}"


def _serialize_3d_array(arr: np.ndarray) -> List[List[List[Optional[float]]]]:
    out: List[List[List[Optional[float]]]] = []
    for plane in arr:
        p_rows: List[List[Optional[float]]] = []
        for row in plane:
            p_rows.append([round(float(v), 4) if np.isfinite(v) and abs(float(v)) < 15.0 else None for v in row])
        out.append(p_rows)
    return out


def _deserialize_3d_array(nested: List[List[List[Optional[float]]]]) -> np.ndarray:
    arr = np.array(
        [[[np.nan if v is None else float(v) for v in row] for row in plane] for plane in nested],
        dtype=np.float64,
    )
    return arr


@dataclass
class DailyEddyCurrentPatch:
    """Localized 3D daily/3-hourly eddy-resolving ocean current grid around a wreck search region."""

    source: str
    date_iso: str
    depths_m: np.ndarray
    lats: np.ndarray
    lons: np.ndarray
    u_3d_m_s: np.ndarray  # (n_depth, n_lat, n_lon)
    v_3d_m_s: np.ndarray  # (n_depth, n_lat, n_lon)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "source": self.source,
            "date_iso": self.date_iso,
            "depths_m": [round(float(z), 1) for z in self.depths_m],
            "lats": [round(float(la), 4) for la in self.lats],
            "lons": [round(float(lo), 4) for lo in self.lons],
            "u_3d_m_s": _serialize_3d_array(self.u_3d_m_s),
            "v_3d_m_s": _serialize_3d_array(self.v_3d_m_s),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "DailyEddyCurrentPatch":
        return cls(
            source=str(data["source"]),
            date_iso=str(data["date_iso"]),
            depths_m=np.asarray(data["depths_m"], dtype=np.float64),
            lats=np.asarray(data["lats"], dtype=np.float64),
            lons=np.asarray(data["lons"], dtype=np.float64),
            u_3d_m_s=_deserialize_3d_array(data["u_3d_m_s"]),
            v_3d_m_s=_deserialize_3d_array(data["v_3d_m_s"]),
        )

    def to_surface_and_3d_grids(self) -> Tuple[OceanCurrentGrid, OceanCurrent3DGrid]:
        """Build an eddy-resolved surface OceanCurrentGrid and multi-depth OceanCurrent3DGrid."""
        surf_grid = OceanCurrentGrid(
            lats=self.lats,
            lons=self.lons,
            u_m_s=self.u_3d_m_s[0],
            v_m_s=self.v_3d_m_s[0],
            max_coastal_search_deg=0.45,
            coastal_decay_deg=0.18,
            includes_climatological_ekman=True,
            eddy_resolved=True,
        )
        grid_3d = OceanCurrent3DGrid(
            depths_m=self.depths_m,
            lats=self.lats,
            lons=self.lons,
            u_m_s=self.u_3d_m_s,
            v_m_s=self.v_3d_m_s,
        )
        return surf_grid, grid_3d


class HistoricalEddyCurrentProvider:
    """Cached date-specific 3D ocean current provider backed by HYCOM GOFS 3.1 / GLBy0.08 & GODAS."""

    def __init__(
        self,
        cache_path: str | Path = DEFAULT_EDDY_CACHE_PATH,
        allow_network: bool = True,
    ) -> None:
        self.cache_path = resolve_data_path(cache_path)
        self.allow_network = allow_network
        self._cache: Dict[str, Dict[str, Any]] = {}
        self._load_cache()

    def _load_cache(self) -> None:
        if self.cache_path.exists():
            try:
                raw = json.loads(self.cache_path.read_text(encoding="utf-8"))
                if isinstance(raw, dict):
                    self._cache = raw
            except Exception:
                self._cache = {}

    def _save_cache(self) -> None:
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        self.cache_path.write_text(json.dumps(self._cache, indent=2, sort_keys=True), encoding="utf-8")

    def _select_depth_indices(self, depths: np.ndarray) -> List[int]:
        idxs: List[int] = []
        for z_t in TARGET_BAROCLINIC_DEPTHS_M:
            idx = int(np.argmin(np.abs(depths - z_t)))
            if idx not in idxs:
                idxs.append(idx)
        return sorted(idxs)

    def _fetch_hycom_patch(
        self,
        url: str,
        source_tag: str,
        target_dt: dt.datetime,
        lat: float,
        lon: float,
        lon_0_360: bool,
        half_span_deg: float,
        stride: int,
        date_iso: str,
    ) -> Optional[DailyEddyCurrentPatch]:
        try:
            import netCDF4

            t_ref = dt.datetime(2000, 1, 1, 0, 0, 0)
            target_h = (target_dt - t_ref).total_seconds() / 3600.0
            with netCDF4.Dataset(url) as ds:
                times = np.asarray(ds.variables["time"][:], dtype=np.float64)
                if times.size == 0:
                    return None
                ti = int(np.argmin(np.abs(times - target_h)))
                # Reject if closest snapshot is > 72 hours away from requested loss date
                if abs(float(times[ti]) - target_h) > 72.0:
                    return None

                depths = np.asarray(ds.variables["depth"][:], dtype=np.float64)
                lats = np.asarray(ds.variables["lat"][:], dtype=np.float64)
                lons = np.asarray(ds.variables["lon"][:], dtype=np.float64)

                q_lon = (lon % 360.0) if lon_0_360 else lon
                i0 = max(0, int(np.searchsorted(lats, lat - half_span_deg) - 1))
                i1 = min(len(lats), int(np.searchsorted(lats, lat + half_span_deg) + 2))
                j0 = max(0, int(np.searchsorted(lons, q_lon - half_span_deg) - 1))
                j1 = min(len(lons), int(np.searchsorted(lons, q_lon + half_span_deg) + 2))
                if (i1 - i0) < 3 or (j1 - j0) < 3:
                    return None

                z_idx = self._select_depth_indices(depths)
                u_raw = ds.variables["water_u"][ti, z_idx, i0:i1:stride, j0:j1:stride]
                v_raw = ds.variables["water_v"][ti, z_idx, i0:i1:stride, j0:j1:stride]

                u_arr = np.ma.filled(np.ma.asarray(u_raw, dtype=np.float64), np.nan)
                v_arr = np.ma.filled(np.ma.asarray(v_raw, dtype=np.float64), np.nan)
                sub_lats = lats[i0:i1:stride]
                sub_lons = lons[j0:j1:stride]
                if lon_0_360:
                    sub_lons = np.where(sub_lons > 180.0, sub_lons - 360.0, sub_lons)
                    if np.any(np.diff(sub_lons) <= 0):
                        order = np.argsort(sub_lons)
                        sub_lons = sub_lons[order]
                        u_arr = u_arr[:, :, order]
                        v_arr = v_arr[:, :, order]

                u_arr = np.where(np.abs(u_arr) < 10.0, u_arr, np.nan)
                v_arr = np.where(np.abs(v_arr) < 10.0, v_arr, np.nan)
                if int(np.sum(np.isfinite(u_arr[0]) & np.isfinite(v_arr[0]))) < 4:
                    return None

                snap_dt = t_ref + dt.timedelta(hours=float(times[ti]))
                return DailyEddyCurrentPatch(
                    source=f"{source_tag}:{snap_dt.strftime('%Y-%m-%dT%H:%M')}",
                    date_iso=date_iso,
                    depths_m=depths[z_idx],
                    lats=sub_lats,
                    lons=sub_lons,
                    u_3d_m_s=u_arr,
                    v_3d_m_s=v_arr,
                )
        except Exception:
            return None

    def _fetch_godas_patch(
        self,
        target_dt: dt.datetime,
        lat: float,
        lon: float,
        half_span_deg: float,
        date_iso: str,
    ) -> Optional[DailyEddyCurrentPatch]:
        if target_dt.year < 1980:
            return None
        try:
            import netCDF4

            t_ref = dt.datetime(1800, 1, 1, 0, 0, 0)
            target_days = (target_dt - t_ref).total_seconds() / 86400.0
            u_url = f"{NOAA_GODAS_BASE}/ucur.{target_dt.year}.nc"
            v_url = f"{NOAA_GODAS_BASE}/vcur.{target_dt.year}.nc"
            span = max(1.8, half_span_deg)
            q_lon = lon % 360.0

            with netCDF4.Dataset(u_url) as dsu, netCDF4.Dataset(v_url) as dsv:
                times = np.asarray(dsu.variables["time"][:], dtype=np.float64)
                ti = int(np.argmin(np.abs(times - target_days)))
                depths = np.asarray(dsu.variables["level"][:], dtype=np.float64)
                lats = np.asarray(dsu.variables["lat"][:], dtype=np.float64)
                lons = np.asarray(dsu.variables["lon"][:], dtype=np.float64)

                i0 = max(0, int(np.searchsorted(lats, lat - span) - 1))
                i1 = min(len(lats), int(np.searchsorted(lats, lat + span) + 2))
                j0 = max(0, int(np.searchsorted(lons, q_lon - span) - 1))
                j1 = min(len(lons), int(np.searchsorted(lons, q_lon + span) + 2))
                if (i1 - i0) < 2 or (j1 - j0) < 2:
                    return None

                z_idx = self._select_depth_indices(depths)
                u_raw = dsu.variables["ucur"][ti, z_idx, i0:i1, j0:j1]
                v_raw = dsv.variables["vcur"][ti, z_idx, i0:i1, j0:j1]
                u_arr = np.ma.filled(np.ma.asarray(u_raw, dtype=np.float64), np.nan)
                v_arr = np.ma.filled(np.ma.asarray(v_raw, dtype=np.float64), np.nan)
                sub_lats = lats[i0:i1]
                sub_lons = np.where(lons[j0:j1] > 180.0, lons[j0:j1] - 360.0, lons[j0:j1])

                u_arr = np.where(np.abs(u_arr) < 10.0, u_arr, np.nan)
                v_arr = np.where(np.abs(v_arr) < 10.0, v_arr, np.nan)
                if int(np.sum(np.isfinite(u_arr[0]) & np.isfinite(v_arr[0]))) < 4:
                    return None
                return DailyEddyCurrentPatch(
                    source=f"noaa_godas_3d:{target_dt.strftime('%Y-%m')}",
                    date_iso=date_iso,
                    depths_m=depths[z_idx],
                    lats=sub_lats,
                    lons=sub_lons,
                    u_3d_m_s=u_arr,
                    v_3d_m_s=v_arr,
                )
        except Exception:
            return None

    def get_patch(
        self,
        lat: float,
        lon: float,
        date_iso: Optional[str],
        half_span_deg: float = 1.15,
        stride: int = 2,
    ) -> Optional[DailyEddyCurrentPatch]:
        """Return cached or freshly fetched 3D ocean current patch for ``(lat, lon, date_iso)``."""
        if not date_iso:
            return None
        target_dt = _parse_utc_datetime(date_iso)
        if target_dt is None or target_dt.year < 1993:
            return None

        key = _eddy_cache_key(lat, lon, date_iso)
        if key in self._cache:
            try:
                return DailyEddyCurrentPatch.from_dict(self._cache[key])
            except Exception:
                pass

        if not self.allow_network:
            return None

        patch: Optional[DailyEddyCurrentPatch] = None
        if 1994 <= target_dt.year <= 2015:
            patch = self._fetch_hycom_patch(
                url=f"{HYCOM_53X_BASE}/{target_dt.year}",
                source_tag="hycom_gofs31_53x",
                target_dt=target_dt,
                lat=lat,
                lon=lon,
                lon_0_360=False,
                half_span_deg=half_span_deg,
                stride=stride,
                date_iso=date_iso,
            )
        elif 2018 <= target_dt.year <= 2024:
            patch = self._fetch_hycom_patch(
                url=HYCOM_930_URL,
                source_tag="hycom_glby008_930",
                target_dt=target_dt,
                lat=lat,
                lon=lon,
                lon_0_360=True,
                half_span_deg=half_span_deg,
                stride=stride,
                date_iso=date_iso,
            )

        if patch is None:
            patch = self._fetch_godas_patch(
                target_dt=target_dt,
                lat=lat,
                lon=lon,
                half_span_deg=max(1.8, half_span_deg),
                date_iso=date_iso,
            )

        if patch is not None:
            self._cache[key] = patch.to_dict()
            self._save_cache()
        return patch


def sample_meander_realization(
    base_grid: OceanCurrentGrid,
    lat: float,
    lon: float,
    month: Optional[int] = None,
    meander_shift_km: float = 0.0,
    year: Optional[int] = None,
    enable_paleoclimate: bool = True,
    fallback: Tuple[float, float] = (0.0, 0.0),
) -> Tuple[float, float]:
    """Evaluate a coherent Loop Current / Florida Current / Gulf Stream meander state for pre-1993 runs.

    Thirty-year monthly drifter averages smear wandering 1.5–2.0 m/s boundary jets across a broad
    envelope. Shifting each particle's sampling locus laterally by ``meander_shift_km`` perpendicular
    to the local streamline (e.g., drawn from [-30, +30] km) with a mild core de-smearing gain
    recovers realistic inshore, central, and offshore meander realizations while applying Little
    Ice Age transport scaling where appropriate.
    """
    u0, v0 = base_grid.sample_velocity_bilinear(lat=lat, lon=lon, month=month, fallback=fallback)
    spd0 = math.hypot(u0, v0)
    lia_scale = paleo_western_boundary_current_scale(
        year=year, lat=lat, lon=lon, enable_paleoclimate=enable_paleoclimate
    )

    # Outside energetic currents (spd < 0.20 m/s) or when shift == 0, apply paleoclimate scale directly
    if spd0 < 0.20 or abs(meander_shift_km) < 0.25:
        return u0 * lia_scale, v0 * lia_scale

    # Unit normal (-v0/spd0, +u0/spd0) perpendicular to streamline
    nx = -v0 / spd0
    ny = u0 / spd0
    dlat, dlon = meters_to_lat_lon_offsets(nx * meander_shift_km * 1000.0, ny * meander_shift_km * 1000.0, lat)
    u_m, v_m = base_grid.sample_velocity_bilinear(
        lat=lat + dlat,
        lon=lon + dlon,
        month=month,
        fallback=(u0, v0),
    )
    # Mild 8% core de-smearing in energetic boundary jets (> 0.45 m/s) to counter multi-decade spatial blur
    core_gain = 1.08 if math.hypot(u_m, v_m) >= 0.45 else 1.0
    return u_m * core_gain * lia_scale, v_m * core_gain * lia_scale
