#!/usr/bin/env python3
"""Fetch pre-1940 NOAA ICOADS shipboard weather logs and warm ERA5-Wave directional swell caches.

Downloads two free public oceanographic & meteorological datasets:
  1. NOAA PSL / NCEI ICOADS 2-degree Enhanced Shipboard Observations (1800–1939, 1,680 months)
     across the Caribbean, Gulf of Mexico, and Western Atlantic (7N–37N, 99W–53W) via OPeNDAP:
       - uwnd.mean.nc (eastward 10 m ship-logbook wind, m/s)
       - vwnd.mean.nc (northward 10 m ship-logbook wind, m/s)
       - wspd.mean.nc (scalar ship-logbook wind speed, m/s)
       - slp.mean.nc  (ship-logbook sea-level barometric pressure, hPa)
     Saved offline to ``data/raw/environmental/icoads_caribbean_1800_1939.npz``.
  2. ECMWF ERA5-Wave / ERA5-Ocean directional wave height, peak period, wave propagation azimuth,
     crossed-sea angle, and Stokes drift vectors (1950–present) cached in ``data/raw/reanalysis/``
     for all post-1950 missing wrecks, benchmarks, and paired calibration wrecks.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import List, Tuple

import netCDF4
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.ingest.dossier import discover_dossiers, load_dossier  # noqa: E402
from src.models.inverse_backtracker import load_paired_found_wrecks  # noqa: E402
from src.modules.icoads import DEFAULT_ICOADS_NPZ_PATH, load_icoads_shipboard_grid  # noqa: E402
from src.modules.reanalysis import HistoricalReanalysisProvider  # noqa: E402

NOAA_PSL_ICOADS_BASE = "https://psl.noaa.gov/thredds/dodsC/Datasets/icoads/2degree/enh"


def fetch_icoads_1800_1939(
    out_path: Path = REPO_ROOT / DEFAULT_ICOADS_NPZ_PATH,
    lat_min: float = 7.0,
    lat_max: float = 37.0,
    lon_min: float = -99.0,
    lon_max: float = -53.0,
) -> Path:
    """Slice 1800–1939 monthly shipboard wind & pressure fields from NOAA PSL ICOADS OPeNDAP."""
    lon360_min = lon_min % 360.0
    lon360_max = lon_max % 360.0

    var_arrays = {}
    years_arr: List[int] = []
    months_arr: List[int] = []
    lats_sub = None
    lons_sub = None

    for var_name in ("uwnd", "vwnd", "wspd", "slp"):
        url = f"{NOAA_PSL_ICOADS_BASE}/{var_name}.mean.nc"
        print(f"[ICOADS] Fetching {var_name} (1800–1939) from {url} ...")
        with netCDF4.Dataset(url) as ds:
            lats = np.asarray(ds.variables["lat"][:], dtype=np.float64)
            lons = np.asarray(ds.variables["lon"][:], dtype=np.float64)
            times = ds.variables["time"]
            dates = netCDF4.num2date(times[:], units=times.units)

            t_mask = np.array([1800 <= int(d.year) <= 1939 for d in dates], dtype=bool)
            t_idx = np.where(t_mask)[0]
            t0, t1 = int(t_idx[0]), int(t_idx[-1]) + 1

            lat_mask = (lats >= lat_min) & (lats <= lat_max)
            lon_mask = (lons >= lon360_min) & (lons <= lon360_max)
            lat_idx = np.where(lat_mask)[0]
            lon_idx = np.where(lon_mask)[0]
            la0, la1 = int(lat_idx[0]), int(lat_idx[-1]) + 1
            lo0, lo1 = int(lon_idx[0]), int(lon_idx[-1]) + 1

            raw_slice = ds.variables[var_name][t0:t1, la0:la1, lo0:lo1]
            arr = np.ma.filled(np.ma.asarray(raw_slice, dtype=np.float32), np.nan)

            if lats_sub is None:
                lats_sub = lats[la0:la1]
                lons_sub = lons[lo0:lo1] - 360.0
                for d in dates[t0:t1]:
                    years_arr.append(int(d.year))
                    months_arr.append(int(d.month))

            # Ensure South-to-North latitude ascending order
            if lats_sub[0] > lats_sub[-1]:
                arr = arr[:, ::-1, :]
            var_arrays[var_name] = arr

    assert lats_sub is not None and lons_sub is not None
    if lats_sub[0] > lats_sub[-1]:
        lats_sub = lats_sub[::-1]

    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_path,
        years=np.asarray(years_arr, dtype=np.int32),
        months=np.asarray(months_arr, dtype=np.int32),
        lats=np.asarray(lats_sub, dtype=np.float64),
        lons=np.asarray(lons_sub, dtype=np.float64),
        uwnd=var_arrays["uwnd"],
        vwnd=var_arrays["vwnd"],
        wspd=var_arrays["wspd"],
        slp=var_arrays["slp"],
    )
    load_icoads_shipboard_grid.cache_clear()
    valid_cells = int(np.isfinite(var_arrays["uwnd"]).sum())
    sz_kb = out_path.stat().st_size / 1024.0
    print(
        f"[ICOADS] Saved {len(years_arr)} monthly shipboard fields "
        f"({valid_cells:,} valid ship-track cells, {sz_kb:.1f} KB) -> {out_path}"
    )
    return out_path


def warm_era5_wave_and_icoads_caches() -> int:
    """Refresh reanalysis caches for post-1950 ERA5-Wave cases and pre-1940 ICOADS cases."""
    prov = HistoricalReanalysisProvider(allow_network=True)
    targets: List[Tuple[str, float, float, str, float]] = []

    for sub in ("missing", "benchmarks"):
        folder = REPO_ROOT / "cases" / sub
        if not folder.exists():
            continue
        for dp in discover_dossiers(folder):
            d = load_dossier(dp)
            if d.loss_date_iso and (d.year >= 1950 or 1800 <= d.year <= 1835):
                targets.append((d.case_id, d.lkp.lat, d.lkp.lon, d.loss_date_iso, d.lkp.drift_duration_hours))

    for w in load_paired_found_wrecks():
        if w.loss_date_iso and (w.year >= 1950 or 1800 <= w.year <= 1835):
            targets.append((w.wreck_id, w.anchor_lat, w.anchor_lon, w.loss_date_iso, max(12.0, w.drift_hours_est)))

    refreshed = 0
    for label, lat, lon, date_iso, dur_h in targets:
        # Force refresh if cached entry predates ERA5-Wave upgrade
        from src.modules.reanalysis import _cache_key

        ck = _cache_key(lat, lon, date_iso)
        existing = prov._cache.get(ck)
        if existing and "era5_wave" not in str(existing.get("source", "")) and int(date_iso[:4]) >= 1950:
            prov._cache.pop(ck, None)
        snap = prov.get_forcing(lat, lon, date_iso)
        if snap is not None:
            refreshed += 1
            ust, vst = snap.surface_stokes_vector_m_s
            print(
                f"  [Forcing] {label:26s} ({date_iso[:10]}): src={snap.source} | "
                f"Hs={snap.wave_height_hs_m:.2f}m Tp={snap.wave_period_tp_s:.1f}s "
                f"dir_to={snap.wave_direction_to_deg:.0f}deg Stokes=({ust:+.3f},{vst:+.3f}) m/s"
            )
        if int(date_iso[:4]) >= 1950:
            h_bucket = int(np.ceil(max(18.0, min(96.0, float(dur_h))) / 24.0) * 24)
            sk = f"{ck}:h{h_bucket}"
            ex_sub = prov._subdaily_cache.get(sk)
            if ex_sub and "era5_wave" not in str(ex_sub.get("source", "")):
                prov._subdaily_cache.pop(sk, None)
            prov.get_subdaily_series(lat, lon, date_iso, duration_hours=dur_h)

    return refreshed


def main(argv: List[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Fetch NOAA ICOADS 1800–1939 ship logs and warm ERA5-Wave caches.")
    p.add_argument("--skip-icoads", action="store_true")
    p.add_argument("--skip-era5-wave", action="store_true")
    args = p.parse_args(argv)

    if not args.skip_icoads:
        fetch_icoads_1800_1939()
    if not args.skip_era5_wave:
        n = warm_era5_wave_and_icoads_caches()
        print(f"[ERA5-Wave + ICOADS] Warmed {n} historical case forcing records.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
