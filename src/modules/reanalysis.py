"""Date-specific historical atmospheric & sea-state reanalysis provider with local disk caching.

Resolves real historical 10 m wind vectors (u10, v10), surface pressure, and fetch-consistent
sea state (Hs, Tp, wave direction) for any Caribbean/Western Atlantic coordinate and date:
  - 1940–present : Open-Meteo ERA5 Historical Archive (hourly 0.25° ERA5 reanalysis, no API key)
  - 1836–1939    : NOAA/CIRES/DOE 20th Century Reanalysis v3 (20CRv3 daily 1° OPeNDAP, no API key)

All fetched lookups are persisted to ``data/raw/reanalysis/historical_forcing_cache.json`` so
subsequent simulation, calibration, and test runs execute deterministically offline.
"""

from dataclasses import asdict, dataclass
import datetime as dt
import json
import math
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
import requests

from src.modules.data_loaders import resolve_data_path

DEFAULT_REANALYSIS_CACHE_PATH = "data/raw/reanalysis/historical_forcing_cache.json"
OPEN_METEO_ERA5_URL = "https://archive-api.open-meteo.com/v1/archive"
NOAA_20CRV3_BASE = "https://psl.noaa.gov/thredds/dodsC/Datasets/20thC_ReanV3/Dailies/10mSI"


@dataclass(frozen=True)
class HistoricalForcingSnapshot:
    """Date- and location-specific historical synoptic wind, pressure, and derived sea state."""

    source: str
    lat: float
    lon: float
    date_iso: str
    u10_wind_m_s: float
    v10_wind_m_s: float
    wind_speed_m_s: float
    pressure_hpa: float
    wave_height_hs_m: float
    wave_period_tp_s: float
    wave_direction_to_deg: float

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "HistoricalForcingSnapshot":
        return cls(**data)


def _wind_speed_dir_from_to_uv(speed_ms: float, dir_from_deg: float) -> Tuple[float, float]:
    """Convert meteorological wind speed (m/s) and direction-FROM (deg clockwise from N) to (u, v)."""
    # Meteorological direction FROM: 0=from North (blows South, v<0), 90=from East (blows West, u<0)
    rad = math.radians(dir_from_deg)
    u = -speed_ms * math.sin(rad)
    v = -speed_ms * math.cos(rad)
    return float(u), float(v)


def _derive_wind_sea_state(
    u10: float,
    v10: float,
    scalar_wind_speed_ms: Optional[float] = None,
) -> Tuple[float, float, float]:
    """Derive open-water Pierson-Moskowitz / Young wind-sea (Hs, Tp, heading_to_deg) from (u10, v10).

    Uses ``scalar_wind_speed_ms`` when available so rotating frontal or cyclonic winds over a
    multi-hour window do not underestimate significant wave height due to vector cancellation.
    """
    vec_spd = math.hypot(u10, v10)
    wspd = max(vec_spd, float(scalar_wind_speed_ms)) if scalar_wind_speed_ms is not None else vec_spd
    # Fetch-limited Caribbean scaling: Hs ~ 0.022 * U^2 capped by realistic fetch ceiling (~0.24 * U)
    hs_quad = 0.022 * (wspd ** 2)
    hs_lin = 0.24 * wspd
    hs = max(0.4, min(12.5, min(hs_quad, hs_lin) if wspd > 2.0 else 0.4 + 0.15 * wspd))
    tp = max(3.5, min(15.0, 4.4 * (hs ** 0.42)))
    heading_to_deg = (math.degrees(math.atan2(u10, v10)) + 360.0) % 360.0 if vec_spd > 1e-6 else 270.0
    return round(hs, 2), round(tp, 2), round(heading_to_deg, 1)


def _parse_date_and_hour(date_iso: str) -> Optional[Tuple[dt.date, Optional[int]]]:
    """Parse 'YYYY-MM-DD' or ISO-8601 timestamp into UTC (date, optional rounded UTC hour)."""
    if not date_iso:
        return None
    s = date_iso.strip()
    try:
        if len(s) >= 13 and (" " in s or "T" in s):
            t = dt.datetime.fromisoformat(s.replace("Z", "+00:00"))
            if t.tzinfo is not None:
                t = t.astimezone(dt.timezone.utc).replace(tzinfo=None)
            if t.minute >= 30 or (t.minute == 29 and t.second >= 30):
                t = t + dt.timedelta(minutes=30)
            return t.date(), t.hour
        d = dt.date.fromisoformat(s[:10])
        return d, None
    except ValueError:
        return None


def _cache_key(lat: float, lon: float, date_iso: str) -> str:
    return f"{round(float(lat), 2):.2f},{round(float(lon), 2):.2f},{date_iso.strip()[:16]}"


class HistoricalReanalysisProvider:
    """Cached historical wind/pressure provider backed by ERA5 (1940+) and NOAA 20CRv3 (1836-1939)."""

    def __init__(
        self,
        cache_path: str | Path = DEFAULT_REANALYSIS_CACHE_PATH,
        allow_network: bool = True,
        timeout_seconds: float = 15.0,
    ) -> None:
        self.cache_path = resolve_data_path(cache_path)
        self.allow_network = allow_network
        self.timeout_seconds = timeout_seconds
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

    def _fetch_era5_open_meteo(
        self, lat: float, lon: float, target_date: dt.date, target_hour: Optional[int], date_iso: str
    ) -> Optional[HistoricalForcingSnapshot]:
        """Query Open-Meteo ERA5 archive (1940-present, hourly 10 m wind & MSLP)."""
        d_str = target_date.isoformat()
        try:
            resp = requests.get(
                OPEN_METEO_ERA5_URL,
                params={
                    "latitude": round(lat, 4),
                    "longitude": round(lon, 4),
                    "start_date": d_str,
                    "end_date": d_str,
                    "hourly": "wind_speed_10m,wind_direction_10m,pressure_msl",
                    "wind_speed_unit": "ms",
                    "timezone": "UTC",
                },
                timeout=self.timeout_seconds,
            )
            if resp.status_code != 200:
                return None
            hourly = resp.json().get("hourly", {})
            speeds = hourly.get("wind_speed_10m") or []
            dirs = hourly.get("wind_direction_10m") or []
            press = hourly.get("pressure_msl") or []
            if not speeds or not dirs:
                return None

            if target_hour is not None and 0 <= target_hour < len(speeds):
                # Average +/- 2h synoptic window around reported hour
                lo = max(0, target_hour - 2)
                hi = min(len(speeds), target_hour + 3)
                idx_range = range(lo, hi)
            else:
                idx_range = range(len(speeds))

            u_vals, v_vals, spd_vals, p_vals = [], [], [], []
            for i in idx_range:
                if speeds[i] is None or dirs[i] is None:
                    continue
                sp_i = float(speeds[i])
                ui, vi = _wind_speed_dir_from_to_uv(sp_i, float(dirs[i]))
                u_vals.append(ui)
                v_vals.append(vi)
                spd_vals.append(sp_i)
                if i < len(press) and press[i] is not None:
                    p_vals.append(float(press[i]))

            if not u_vals:
                return None
            u10 = float(np.mean(u_vals))
            v10 = float(np.mean(v_vals))
            vec_spd = math.hypot(u10, v10)
            scalar_spd = float(np.mean(spd_vals))

            # H8: Prevent 24h vector cancellation when a cyclone or sharp cold front rotates over site
            if target_hour is None and len(spd_vals) >= 6 and max(spd_vals) >= 10.0 and vec_spd < 0.65 * scalar_spd:
                peak_idx = int(np.argmax(spd_vals))
                w_lo = max(0, peak_idx - 2)
                w_hi = min(len(u_vals), peak_idx + 4)
                u_pk = float(np.mean(u_vals[w_lo:w_hi]))
                v_pk = float(np.mean(v_vals[w_lo:w_hi]))
                pk_mag = math.hypot(u_pk, v_pk)
                if pk_mag > 1e-3:
                    target_mag = max(pk_mag, scalar_spd)
                    u10 = u_pk * (target_mag / pk_mag)
                    v10 = v_pk * (target_mag / pk_mag)
                    vec_spd = math.hypot(u10, v10)

            wspd = max(vec_spd, scalar_spd)
            p_hpa = float(np.mean(p_vals)) if p_vals else 1013.25
            hs, tp, wdir = _derive_wind_sea_state(u10, v10, scalar_wind_speed_ms=wspd)
            return HistoricalForcingSnapshot(
                source=f"era5_open_meteo:{d_str}",
                lat=round(lat, 4),
                lon=round(lon, 4),
                date_iso=date_iso,
                u10_wind_m_s=round(u10, 3),
                v10_wind_m_s=round(v10, 3),
                wind_speed_m_s=round(wspd, 3),
                pressure_hpa=round(p_hpa, 2),
                wave_height_hs_m=hs,
                wave_period_tp_s=tp,
                wave_direction_to_deg=wdir,
            )
        except Exception:
            return None

    def _fetch_20crv3_opendap(
        self, lat: float, lon: float, target_date: dt.date, date_iso: str
    ) -> Optional[HistoricalForcingSnapshot]:
        """Query NOAA/CIRES/DOE 20CRv3 daily 10 m wind (1836-2015) via public PSL OPeNDAP."""
        if not (1836 <= target_date.year <= 2015):
            return None
        try:
            import netCDF4

            doy_idx = (target_date - dt.date(target_date.year, 1, 1)).days
            lon_360 = lon % 360.0

            u_url = f"{NOAA_20CRV3_BASE}/uwnd.10m.{target_date.year}.nc"
            v_url = f"{NOAA_20CRV3_BASE}/vwnd.10m.{target_date.year}.nc"

            with netCDF4.Dataset(u_url) as dsu, netCDF4.Dataset(v_url) as dsv:
                lats = np.asarray(dsu.variables["lat"][:], dtype=np.float64)
                lons = np.asarray(dsu.variables["lon"][:], dtype=np.float64)
                i_lat = int(np.argmin(np.abs(lats - lat)))
                i_lon = int(np.argmin(np.abs(lons - lon_360)))
                t_idx = min(doy_idx, dsu.variables["uwnd"].shape[0] - 1)
                u10 = float(dsu.variables["uwnd"][t_idx, i_lat, i_lon])
                v10 = float(dsv.variables["vwnd"][t_idx, i_lat, i_lon])

            if not (math.isfinite(u10) and math.isfinite(v10)):
                return None
            wspd = math.hypot(u10, v10)
            hs, tp, wdir = _derive_wind_sea_state(u10, v10)
            return HistoricalForcingSnapshot(
                source=f"noaa_20crv3_daily:{target_date.isoformat()}",
                lat=round(lat, 4),
                lon=round(lon, 4),
                date_iso=date_iso,
                u10_wind_m_s=round(u10, 3),
                v10_wind_m_s=round(v10, 3),
                wind_speed_m_s=round(wspd, 3),
                pressure_hpa=1013.25,
                wave_height_hs_m=hs,
                wave_period_tp_s=tp,
                wave_direction_to_deg=wdir,
            )
        except Exception:
            return None

    def get_forcing(
        self,
        lat: float,
        lon: float,
        date_iso: Optional[str],
    ) -> Optional[HistoricalForcingSnapshot]:
        """Return cached or freshly fetched historical wind/wave forcing for (lat, lon, date_iso)."""
        if not date_iso:
            return None
        parsed = _parse_date_and_hour(date_iso)
        if parsed is None:
            return None
        target_date, target_hour = parsed
        key = _cache_key(lat, lon, date_iso)

        if key in self._cache:
            return HistoricalForcingSnapshot.from_dict(self._cache[key])
        if not self.allow_network:
            return None

        snap: Optional[HistoricalForcingSnapshot] = None
        if target_date.year >= 1940:
            snap = self._fetch_era5_open_meteo(lat, lon, target_date, target_hour, date_iso)
            if snap is None and target_date.year <= 2015:
                snap = self._fetch_20crv3_opendap(lat, lon, target_date, date_iso)
        elif 1836 <= target_date.year <= 1939:
            snap = self._fetch_20crv3_opendap(lat, lon, target_date, date_iso)

        if snap is not None:
            self._cache[key] = snap.to_dict()
            self._save_cache()
        return snap
