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
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import requests

from src.modules.data_loaders import resolve_data_path

DEFAULT_REANALYSIS_CACHE_PATH = "data/raw/reanalysis/historical_forcing_cache.json"
DEFAULT_SUBDAILY_CACHE_PATH = "data/raw/reanalysis/subdaily_wind_wave_cache.json"
OPEN_METEO_ERA5_URL = "https://archive-api.open-meteo.com/v1/archive"
NOAA_20CRV3_BASE = "https://psl.noaa.gov/thredds/dodsC/Datasets/20thC_ReanV3/Dailies/10mSI"
NOAA_20CRV3_3HOURLY_BASE = "https://psl.noaa.gov/thredds/dodsC/Datasets/20thC_ReanV3/10mSI"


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


@dataclass(frozen=True)
class SubdailyWindWaveSeries:
    """Time-varying sub-daily wind and directional swell/wind-sea sequence around loss timestamp."""

    source: str
    lat: float
    lon: float
    date_iso: str
    hours: Tuple[float, ...]
    u10_m_s: Tuple[float, ...]
    v10_m_s: Tuple[float, ...]
    hs_m: Tuple[float, ...]
    tp_s: Tuple[float, ...]
    wave_dir_to_deg: Tuple[float, ...]
    cross_sea_angle_deg: Tuple[float, ...]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "source": self.source,
            "lat": self.lat,
            "lon": self.lon,
            "date_iso": self.date_iso,
            "hours": [round(float(h), 2) for h in self.hours],
            "u10_m_s": [round(float(x), 3) for x in self.u10_m_s],
            "v10_m_s": [round(float(x), 3) for x in self.v10_m_s],
            "hs_m": [round(float(x), 2) for x in self.hs_m],
            "tp_s": [round(float(x), 2) for x in self.tp_s],
            "wave_dir_to_deg": [round(float(x), 1) for x in self.wave_dir_to_deg],
            "cross_sea_angle_deg": [round(float(x), 1) for x in self.cross_sea_angle_deg],
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "SubdailyWindWaveSeries":
        return cls(
            source=str(data["source"]),
            lat=float(data["lat"]),
            lon=float(data["lon"]),
            date_iso=str(data["date_iso"]),
            hours=tuple(float(x) for x in data["hours"]),
            u10_m_s=tuple(float(x) for x in data["u10_m_s"]),
            v10_m_s=tuple(float(x) for x in data["v10_m_s"]),
            hs_m=tuple(float(x) for x in data["hs_m"]),
            tp_s=tuple(float(x) for x in data["tp_s"]),
            wave_dir_to_deg=tuple(float(x) for x in data["wave_dir_to_deg"]),
            cross_sea_angle_deg=tuple(float(x) for x in data["cross_sea_angle_deg"]),
        )

    def evaluate_at_hour(self, elapsed_hours: float) -> Tuple[float, float, float, float, float, float]:
        """Interpolate (u10, v10, hs_m, tp_s, wave_dir_to_deg, cross_sea_angle_deg) at elapsed_hours."""
        n = len(self.hours)
        if n == 0:
            return 0.0, 0.0, 1.5, 6.0, 270.0, 0.0
        if n == 1 or elapsed_hours <= self.hours[0]:
            return (
                self.u10_m_s[0],
                self.v10_m_s[0],
                self.hs_m[0],
                self.tp_s[0],
                self.wave_dir_to_deg[0],
                self.cross_sea_angle_deg[0],
            )
        if elapsed_hours >= self.hours[-1]:
            return (
                self.u10_m_s[-1],
                self.v10_m_s[-1],
                self.hs_m[-1],
                self.tp_s[-1],
                self.wave_dir_to_deg[-1],
                self.cross_sea_angle_deg[-1],
            )

        # Binary search bracketing interval
        lo = 0
        hi = n - 1
        while hi - lo > 1:
            mid = (lo + hi) // 2
            if self.hours[mid] <= elapsed_hours:
                lo = mid
            else:
                hi = mid

        dt_h = max(1e-6, self.hours[hi] - self.hours[lo])
        w = (elapsed_hours - self.hours[lo]) / dt_h
        u = (1.0 - w) * self.u10_m_s[lo] + w * self.u10_m_s[hi]
        v = (1.0 - w) * self.v10_m_s[lo] + w * self.v10_m_s[hi]
        hs = (1.0 - w) * self.hs_m[lo] + w * self.hs_m[hi]
        tp = (1.0 - w) * self.tp_s[lo] + w * self.tp_s[hi]
        cross = (1.0 - w) * self.cross_sea_angle_deg[lo] + w * self.cross_sea_angle_deg[hi]

        # Circular interpolation for wave propagation azimuth
        a0 = math.radians(self.wave_dir_to_deg[lo])
        a1 = math.radians(self.wave_dir_to_deg[hi])
        sx = (1.0 - w) * math.sin(a0) + w * math.sin(a1)
        cy = (1.0 - w) * math.cos(a0) + w * math.cos(a1)
        wdir = (math.degrees(math.atan2(sx, cy)) + 360.0) % 360.0
        return u, v, hs, tp, wdir, cross


def _compute_directional_swell_and_wind_sea(
    hours: Sequence[float],
    u_series: Sequence[float],
    v_series: Sequence[float],
) -> Tuple[List[float], List[float], List[float], List[float]]:
    """Integrate two-timescale directional wind-sea (tau=1.6h) and swell (tau=9.5h) wave fields.

    Captures directional swell lag and crossed-sea angular spread when cold fronts (*Nortes*) or
    migrating cyclones rotate surface winds faster than background swell can realign.
    """
    tau_sea_h = 1.6
    tau_swell_h = 9.5
    hs_out: List[float] = []
    tp_out: List[float] = []
    dir_out: List[float] = []
    cross_out: List[float] = []

    sea_x = 0.0
    sea_y = 0.0
    swell_x = 0.0
    swell_y = 0.0

    for idx, (h_cur, u, v) in enumerate(zip(hours, u_series, v_series, strict=True)):
        wspd = math.hypot(u, v)
        hs_eq, _, _ = _derive_wind_sea_state(u, v, scalar_wind_speed_ms=wspd)
        if wspd > 1e-5:
            ux, uy = u / wspd, v / wspd
        else:
            ux, uy = -1.0, 0.0

        # Wave momentum vector magnitude proportional to Hs^2 along wind-to direction
        eq_x = (hs_eq ** 2) * ux
        eq_y = (hs_eq ** 2) * uy

        if idx == 0:
            sea_x, sea_y = eq_x, eq_y
            swell_x, swell_y = eq_x, eq_y
        else:
            dt_h = max(0.25, float(h_cur - hours[idx - 1]))
            a_sea = 1.0 - math.exp(-dt_h / tau_sea_h)
            a_sw = 1.0 - math.exp(-dt_h / tau_swell_h)
            sea_x += a_sea * (eq_x - sea_x)
            sea_y += a_sea * (eq_y - sea_y)
            swell_x += a_sw * (eq_x - swell_x)
            swell_y += a_sw * (eq_y - swell_y)

        e_sea = math.hypot(sea_x, sea_y)
        e_sw = math.hypot(swell_x, swell_y)
        hs_sea = math.sqrt(max(0.04, e_sea))
        hs_sw = math.sqrt(max(0.04, e_sw))

        # Partition combined significant wave height across active wind-sea and longer-period swell
        hs_tot = min(13.5, max(0.35, math.sqrt(0.62 * (hs_sea ** 2) + 0.38 * (hs_sw ** 2))))
        tp_sea = max(3.5, min(14.0, 4.25 * (hs_sea ** 0.42)))
        tp_sw = max(4.8, min(15.5, 5.20 * (hs_sw ** 0.42)))
        e_tot_scalar = max(1e-4, 0.62 * e_sea + 0.38 * e_sw)
        tp_tot = (0.62 * e_sea * tp_sea + 0.38 * e_sw * tp_sw) / e_tot_scalar

        tot_x = 0.62 * sea_x + 0.38 * swell_x
        tot_y = 0.62 * sea_y + 0.38 * swell_y
        if math.hypot(tot_x, tot_y) > 1e-6:
            wdir = (math.degrees(math.atan2(tot_x, tot_y)) + 360.0) % 360.0
        else:
            wdir = 270.0

        if e_sea > 0.05 and e_sw > 0.05:
            cos_ang = max(-1.0, min(1.0, (sea_x * swell_x + sea_y * swell_y) / (e_sea * e_sw)))
            cross_deg = math.degrees(math.acos(cos_ang))
        else:
            cross_deg = 0.0

        hs_out.append(round(hs_tot, 2))
        tp_out.append(round(tp_tot, 2))
        dir_out.append(round(wdir, 1))
        cross_out.append(round(cross_deg, 1))

    return hs_out, tp_out, dir_out, cross_out


def build_canonical_norte_series(
    base_u10: float,
    base_v10: float,
    duration_hours: float = 24.0,
    lat: float = 25.0,
    lon: float = -85.0,
    date_iso: str = "1784-01-11",
) -> SubdailyWindWaveSeries:
    """Synthesize a canonical winter cold-front (*Norte*) rotation anchored to ``(base_u10, base_v10)``.

    Used for pre-1836 winter frontal gales where gridded atmospheric reanalysis does not exist.
    Rotates winds clockwise by ~60 degrees across the frontal passage (pre-frontal trough veer ->
    squall peak -> post-frontal northerly surge) while preserving the mean vector across [0, T]
    and computing lagging pre-frontal swell direction.
    """
    t_end = max(12.0, float(duration_hours) + 6.0)
    hours = [float(h) for h in range(-18, int(math.ceil(t_end)) + 1, 2)]
    base_spd = max(2.0, math.hypot(base_u10, base_v10))
    base_rad = math.atan2(base_u10, base_v10)  # azimuth TOWARD which wind blows

    t_front = 0.35 * max(4.0, float(duration_hours))
    w_transition = max(2.5, 0.22 * max(4.0, float(duration_hours)))

    raw_u: List[float] = []
    raw_v: List[float] = []
    for h in hours:
        # Smooth tanh transition from -32 deg (pre-frontal) to +28 deg (post-frontal) clockwise shift
        phase = math.tanh((h - t_front) / w_transition)
        rot_rad = math.radians(30.0 * phase)
        # Squall-line wind intensification near frontal passage
        squall_boost = 1.0 + 0.16 * math.exp(-(((h - t_front) / w_transition) ** 2))
        spd = base_spd * squall_boost
        az = base_rad + rot_rad
        raw_u.append(spd * math.sin(az))
        raw_v.append(spd * math.cos(az))

    # Re-center [0, duration_hours] mean so mean drift direction matches archival dossier vector
    in_win = [i for i, h in enumerate(hours) if 0.0 <= h <= max(2.0, float(duration_hours))]
    if in_win:
        du = base_u10 - float(np.mean([raw_u[i] for i in in_win]))
        dv = base_v10 - float(np.mean([raw_v[i] for i in in_win]))
        raw_u = [u + du for u in raw_u]
        raw_v = [v + dv for v in raw_v]

    hs_l, tp_l, dir_l, cross_l = _compute_directional_swell_and_wind_sea(hours, raw_u, raw_v)
    return SubdailyWindWaveSeries(
        source=f"canonical_norte_front:{date_iso[:10]}",
        lat=round(lat, 4),
        lon=round(lon, 4),
        date_iso=date_iso,
        hours=tuple(hours),
        u10_m_s=tuple(raw_u),
        v10_m_s=tuple(raw_v),
        hs_m=tuple(hs_l),
        tp_s=tuple(tp_l),
        wave_dir_to_deg=tuple(dir_l),
        cross_sea_angle_deg=tuple(cross_l),
    )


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
        subdaily_cache_path: str | Path = DEFAULT_SUBDAILY_CACHE_PATH,
        allow_network: bool = True,
        timeout_seconds: float = 15.0,
    ) -> None:
        self.cache_path = resolve_data_path(cache_path)
        self.subdaily_cache_path = resolve_data_path(subdaily_cache_path)
        self.allow_network = allow_network
        self.timeout_seconds = timeout_seconds
        self._cache: Dict[str, Dict[str, Any]] = {}
        self._subdaily_cache: Dict[str, Dict[str, Any]] = {}
        self._load_cache()

    def _load_cache(self) -> None:
        if self.cache_path.exists():
            try:
                raw = json.loads(self.cache_path.read_text(encoding="utf-8"))
                if isinstance(raw, dict):
                    self._cache = raw
            except Exception:
                self._cache = {}
        if self.subdaily_cache_path.exists():
            try:
                sraw = json.loads(self.subdaily_cache_path.read_text(encoding="utf-8"))
                if isinstance(sraw, dict):
                    self._subdaily_cache = sraw
            except Exception:
                self._subdaily_cache = {}

    def _save_cache(self) -> None:
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        self.cache_path.write_text(json.dumps(self._cache, indent=2, sort_keys=True), encoding="utf-8")

    def _save_subdaily_cache(self) -> None:
        self.subdaily_cache_path.parent.mkdir(parents=True, exist_ok=True)
        self.subdaily_cache_path.write_text(
            json.dumps(self._subdaily_cache, indent=2, sort_keys=True),
            encoding="utf-8",
        )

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

    def _fetch_era5_hourly_series(
        self,
        lat: float,
        lon: float,
        ref_dt: dt.datetime,
        date_iso: str,
        horizon_hours: float,
    ) -> Optional[SubdailyWindWaveSeries]:
        start_d = (ref_dt - dt.timedelta(hours=24)).date()
        end_d = (ref_dt + dt.timedelta(hours=max(24.0, horizon_hours + 12.0))).date()
        try:
            resp = requests.get(
                OPEN_METEO_ERA5_URL,
                params={
                    "latitude": round(lat, 4),
                    "longitude": round(lon, 4),
                    "start_date": start_d.isoformat(),
                    "end_date": end_d.isoformat(),
                    "hourly": "wind_speed_10m,wind_direction_10m",
                    "wind_speed_unit": "ms",
                    "timezone": "UTC",
                },
                timeout=self.timeout_seconds,
            )
            if resp.status_code != 200:
                return None
            hourly = resp.json().get("hourly", {})
            times = hourly.get("time") or []
            speeds = hourly.get("wind_speed_10m") or []
            dirs = hourly.get("wind_direction_10m") or []
            if len(times) < 6:
                return None

            h_list: List[float] = []
            u_list: List[float] = []
            v_list: List[float] = []
            for t_str, sp, dr in zip(times, speeds, dirs, strict=False):
                if sp is None or dr is None:
                    continue
                t_cur = dt.datetime.fromisoformat(str(t_str))
                rel_h = (t_cur - ref_dt).total_seconds() / 3600.0
                if -24.5 <= rel_h <= horizon_hours + 12.5:
                    ui, vi = _wind_speed_dir_from_to_uv(float(sp), float(dr))
                    h_list.append(rel_h)
                    u_list.append(ui)
                    v_list.append(vi)

            if len(h_list) < 4:
                return None
            hs_l, tp_l, dir_l, cross_l = _compute_directional_swell_and_wind_sea(h_list, u_list, v_list)
            return SubdailyWindWaveSeries(
                source=f"era5_hourly:{ref_dt.strftime('%Y-%m-%dT%H:%M')}",
                lat=round(lat, 4),
                lon=round(lon, 4),
                date_iso=date_iso,
                hours=tuple(h_list),
                u10_m_s=tuple(u_list),
                v10_m_s=tuple(v_list),
                hs_m=tuple(hs_l),
                tp_s=tuple(tp_l),
                wave_dir_to_deg=tuple(dir_l),
                cross_sea_angle_deg=tuple(cross_l),
            )
        except Exception:
            return None

    def _fetch_20crv3_3hourly_series(
        self,
        lat: float,
        lon: float,
        ref_dt: dt.datetime,
        date_iso: str,
        horizon_hours: float,
    ) -> Optional[SubdailyWindWaveSeries]:
        if not (1836 <= ref_dt.year <= 2015):
            return None
        try:
            import netCDF4

            lon_360 = lon % 360.0
            u_url = f"{NOAA_20CRV3_3HOURLY_BASE}/uwnd.10m.{ref_dt.year}.nc"
            v_url = f"{NOAA_20CRV3_3HOURLY_BASE}/vwnd.10m.{ref_dt.year}.nc"
            t_ref_1800 = dt.datetime(1800, 1, 1, 0, 0, 0)
            ref_hours_1800 = (ref_dt - t_ref_1800).total_seconds() / 3600.0

            with netCDF4.Dataset(u_url) as dsu, netCDF4.Dataset(v_url) as dsv:
                lats = np.asarray(dsu.variables["lat"][:], dtype=np.float64)
                lons = np.asarray(dsu.variables["lon"][:], dtype=np.float64)
                times = np.asarray(dsu.variables["time"][:], dtype=np.float64)
                i_lat = int(np.argmin(np.abs(lats - lat)))
                i_lon = int(np.argmin(np.abs(lons - lon_360)))

                rel = times - ref_hours_1800
                mask = (rel >= -24.5) & (rel <= horizon_hours + 12.5)
                idx = np.where(mask)[0]
                if len(idx) < 3:
                    return None
                i0, i1 = int(idx[0]), int(idx[-1]) + 1
                u_sub = np.asarray(dsu.variables["uwnd"][i0:i1, i_lat, i_lon], dtype=np.float64)
                v_sub = np.asarray(dsv.variables["vwnd"][i0:i1, i_lat, i_lon], dtype=np.float64)
                h_sub = rel[i0:i1]

            valid = np.isfinite(u_sub) & np.isfinite(v_sub)
            if int(np.sum(valid)) < 3:
                return None
            h_list = [float(x) for x in h_sub[valid]]
            u_list = [float(x) for x in u_sub[valid]]
            v_list = [float(x) for x in v_sub[valid]]
            hs_l, tp_l, dir_l, cross_l = _compute_directional_swell_and_wind_sea(h_list, u_list, v_list)
            return SubdailyWindWaveSeries(
                source=f"noaa_20crv3_3hourly:{ref_dt.strftime('%Y-%m-%dT%H:%M')}",
                lat=round(lat, 4),
                lon=round(lon, 4),
                date_iso=date_iso,
                hours=tuple(h_list),
                u10_m_s=tuple(u_list),
                v10_m_s=tuple(v_list),
                hs_m=tuple(hs_l),
                tp_s=tuple(tp_l),
                wave_dir_to_deg=tuple(dir_l),
                cross_sea_angle_deg=tuple(cross_l),
            )
        except Exception:
            return None

    def get_subdaily_series(
        self,
        lat: float,
        lon: float,
        date_iso: Optional[str],
        duration_hours: float = 36.0,
    ) -> Optional[SubdailyWindWaveSeries]:
        """Return cached or freshly fetched sub-daily wind and directional swell series (1836–present)."""
        if not date_iso:
            return None
        parsed = _parse_date_and_hour(date_iso)
        if parsed is None:
            return None
        target_date, target_hour = parsed
        if target_date.year < 1836:
            return None

        ref_dt = dt.datetime(
            target_date.year,
            target_date.month,
            target_date.day,
            target_hour if target_hour is not None else 12,
            0,
            0,
        )
        horizon_h = max(18.0, min(96.0, float(duration_hours)))
        h_bucket = int(math.ceil(horizon_h / 24.0) * 24)
        s_key = f"{_cache_key(lat, lon, date_iso)}:h{h_bucket}"
        if s_key in self._subdaily_cache:
            try:
                return SubdailyWindWaveSeries.from_dict(self._subdaily_cache[s_key])
            except Exception:
                pass
        if not self.allow_network:
            return None

        series: Optional[SubdailyWindWaveSeries] = None
        if target_date.year >= 1940:
            series = self._fetch_era5_hourly_series(lat, lon, ref_dt, date_iso, horizon_h)
            if series is None and target_date.year <= 2015:
                series = self._fetch_20crv3_3hourly_series(lat, lon, ref_dt, date_iso, horizon_h)
        else:
            series = self._fetch_20crv3_3hourly_series(lat, lon, ref_dt, date_iso, horizon_h)

        if series is not None:
            self._subdaily_cache[s_key] = series.to_dict()
            self._save_subdaily_cache()
        return series
