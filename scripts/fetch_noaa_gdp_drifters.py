#!/usr/bin/env python3
"""Fetch real NOAA AOML Global Drifter Program (GDP) 6-hourly QC drifter trajectories
for the Caribbean, Gulf of Mexico & Western Atlantic (9°N–35°N, -98°W–-55°W) and build
leak-free 24-hour paired drift trajectories enriched with NOAA ETOPO1 + NOAA IBTrACS.

Outputs:
  - data/raw/environmental/noaa_gdp_caribbean_drifters.csv  (raw 6-hourly QC snapshot)
  - data/processed/gdp_drift_pairs.csv                      (causal 24h drift legs for physics & residual modeling)
"""

import argparse
import io
import math
from pathlib import Path
import sys
import time
from typing import Any, Dict, List
import urllib.parse
import urllib.request

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.modules.data_loaders import (
    DEFAULT_ETOPO_PATH,
    DEFAULT_IBTRACS_PATH,
    batch_sample_bathymetry_features,
    batch_summarize_cyclone_exposure,
    build_bathymetry_coast_trees,
    load_etopo_bathymetry,
    load_ibtracs_tracks,
)
from src.modules.multi_source import classify_caribbean_subbasin, in_caribbean_box
from src.utils.geo import haversine_distance_m, lat_lon_to_meters_offsets

ERDDAP_GDP_BASE = "https://erddap.aoml.noaa.gov/gdp/erddap/tabledap/drifter_6hour_qc.csv"
GDP_COLUMNS = "ID,time,latitude,longitude,ve,vn,sst,err_lat,err_lon,drogue_lost_date,typebuoy"


def fetch_gdp_chunk(
    start_iso: str,
    end_iso: str,
    lat_min: float = 9.0,
    lat_max: float = 35.0,
    lon_min: float = -98.0,
    lon_max: float = -55.0,
    timeout: float = 60.0,
    retries: int = 3,
) -> pd.DataFrame:
    """Download one time-window slice from NOAA AOML drifter_6hour_qc ERDDAP."""
    query = (
        f"{GDP_COLUMNS}"
        f"&time>={start_iso}&time<{end_iso}"
        f"&latitude>={lat_min}&latitude<={lat_max}"
        f"&longitude>={lon_min}&longitude<={lon_max}"
    )
    url = f"{ERDDAP_GDP_BASE}?{urllib.parse.quote(query, safe='&,=-:.TZ')}"

    for attempt in range(retries):
        req = urllib.request.Request(url, headers={"User-Agent": "StochasticMarineDrift/0.1 (research)"})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                text = resp.read().decode("utf-8")
            # ERDDAP CSV has units on row 2 (index 1); skip it
            df = pd.read_csv(io.StringIO(text), skiprows=[1], low_memory=False)
            return df
        except Exception as exc:
            if attempt == retries - 1:
                raise RuntimeError(f"ERDDAP GDP fetch failed ({start_iso}..{end_iso}): {exc}") from exc
            time.sleep(2.0 * (attempt + 1))
    raise RuntimeError("Unreachable")


def download_gdp_caribbean(
    raw_csv: Path,
    windows: List[tuple[str, str]],
) -> pd.DataFrame:
    """Download multi-year Caribbean/W-Atlantic GDP drifter records and cache raw CSV."""
    frames: List[pd.DataFrame] = []
    for start_iso, end_iso in windows:
        print(f"Fetching NOAA GDP drifters {start_iso[:10]} -> {end_iso[:10]} ...")
        chunk = fetch_gdp_chunk(start_iso, end_iso)
        print(f"  Received {len(chunk):,} 6-hourly QC observations ({chunk['ID'].nunique():,} drifters)")
        frames.append(chunk)
    full = pd.concat(frames, ignore_index=True).drop_duplicates(subset=["ID", "time"])
    raw_csv.parent.mkdir(parents=True, exist_ok=True)
    full.to_csv(raw_csv, index=False)
    print(f"Saved raw GDP snapshot ({len(full):,} rows, {full['ID'].nunique():,} drifters) -> {raw_csv}")
    return full


def build_24h_drift_pairs(
    raw_df: pd.DataFrame,
    etopo_nc: Path,
    ibtracs_csv: Path,
    out_csv: Path,
    step_hours: int = 24,
    max_pairs: int = 6000,
    seed: int = 42,
) -> Dict[str, Any]:
    """Construct causal, non-overlapping 24-hour paired drift trajectories with ETOPO1 & IBTrACS context."""
    df = raw_df.copy()
    df["ID"] = df["ID"].astype(str).str.strip()
    df["time"] = pd.to_datetime(df["time"], utc=True, errors="coerce")
    df["drogue_lost_date"] = pd.to_datetime(df["drogue_lost_date"], utc=True, errors="coerce")
    for col in ("latitude", "longitude", "ve", "vn", "sst", "err_lat", "err_lon"):
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # NOAA GDP uses 999.999 or NaN for missing velocities/SST; enforce physical QC bounds
    df = df.dropna(subset=["ID", "time", "latitude", "longitude", "ve", "vn"]).copy()
    df = df[
        (df["ve"].abs() < 3.0)
        & (df["vn"].abs() < 3.0)
        & (df["err_lat"].fillna(0.0) < 0.05)
        & (df["err_lon"].fillna(0.0) < 0.05)
    ].copy()
    df["sst"] = df["sst"].where(df["sst"].between(5.0, 36.0), np.nan)
    df = df.sort_values(["ID", "time"]).reset_index(drop=True)

    # Extract non-overlapping 24-hour legs (plus causal t0 - 6h antecedent velocity)
    step_td = pd.Timedelta(hours=step_hours)
    prev_td = pd.Timedelta(hours=6)

    pairs: List[Dict[str, Any]] = []
    for drifter_id, grp in df.groupby("ID", sort=False):
        if len(grp) < 6:
            continue
        times = grp["time"].tolist()
        time_to_idx = {t: i for i, t in enumerate(times)}
        lats = grp["latitude"].to_numpy(dtype=np.float64)
        lons = grp["longitude"].to_numpy(dtype=np.float64)
        ves = grp["ve"].to_numpy(dtype=np.float64)
        vns = grp["vn"].to_numpy(dtype=np.float64)
        ssts = grp["sst"].to_numpy(dtype=np.float64)
        drogue_lost = grp["drogue_lost_date"].iloc[0]
        btype = str(grp["typebuoy"].iloc[0] or "SVP").strip()

        i = 1
        while i < len(times):
            t0 = times[i]
            t_prev = t0 - prev_td
            t_end = t0 + step_td
            j_prev = time_to_idx.get(t_prev)
            j_end = time_to_idx.get(t_end)
            if j_prev is None or j_end is None:
                i += 1
                continue

            s_lat, s_lon = float(lats[i]), float(lons[i])
            e_lat, e_lon = float(lats[j_end]), float(lons[j_end])
            if not (in_caribbean_box(s_lat, s_lon) and in_caribbean_box(e_lat, e_lon)):
                i += 1
                continue

            # Exclude implausible teleportation jumps (> 220 km in 24h ~ 2.55 m/s sustained)
            dist_m = haversine_distance_m(s_lat, s_lon, e_lat, e_lon)
            if dist_m > 220_000.0:
                i += 1
                continue

            dx_m, dy_m = lat_lon_to_meters_offsets(e_lat, e_lon, s_lat, s_lon)
            u0, v0 = float(ves[i]), float(vns[i])
            u_prev, v_prev = float(ves[j_prev]), float(vns[j_prev])
            spd0 = math.hypot(u0, v0)
            brg0 = (math.degrees(math.atan2(u0, v0)) + 360.0) % 360.0
            is_undrogued = int(pd.notna(drogue_lost) and t0 >= drogue_lost)

            # Causal acceleration over prior 6 hours (m/s per 6h)
            du_prev = u0 - u_prev
            dv_prev = v0 - v_prev

            doy = t0.dayofyear
            pairs.append({
                "drifter_id": drifter_id,
                "buoy_type": btype,
                "start_time": t0.isoformat(),
                "end_time": t_end.isoformat(),
                "year": int(t0.year),
                "month": int(t0.month),
                "season_sin": round(math.sin(2.0 * math.pi * doy / 365.25), 5),
                "season_cos": round(math.cos(2.0 * math.pi * doy / 365.25), 5),
                "duration_hours": float(step_hours),
                "is_undrogued": is_undrogued,
                "start_lat": round(s_lat, 5),
                "start_lon": round(s_lon, 5),
                "start_u_ms": round(u0, 4),
                "start_v_ms": round(v0, 4),
                "start_speed_ms": round(spd0, 4),
                "start_bearing_deg": round(brg0, 2),
                "prev_6h_u_ms": round(u_prev, 4),
                "prev_6h_v_ms": round(v_prev, 4),
                "prev_6h_du_ms": round(du_prev, 4),
                "prev_6h_dv_ms": round(dv_prev, 4),
                "start_sst_c": round(float(ssts[i]), 2) if not math.isnan(ssts[i]) else np.nan,
                "end_lat": round(e_lat, 5),
                "end_lon": round(e_lon, 5),
                "true_dx_m": round(float(dx_m), 2),
                "true_dy_m": round(float(dy_m), 2),
                "true_dist_km": round(dist_m / 1000.0, 3),
                "region_subbasin": classify_caribbean_subbasin(s_lat, s_lon),
            })
            # Advance by full 24h (non-overlapping legs to prevent autocorrelation leakage)
            i = j_end

    pairs_df = pd.DataFrame(pairs)
    if pairs_df.empty:
        raise RuntimeError("No valid 24-hour GDP drifter pairs extracted.")

    # Subsample evenly across drifters if > max_pairs to keep training & notebook runs crisp
    if len(pairs_df) > max_pairs:
        rng = np.random.default_rng(seed)
        # Preserve drifter diversity by sampling proportionally per drifter (at least 1 each)
        frac = max_pairs / len(pairs_df)
        sampled_idx: List[int] = []
        for _, grp in pairs_df.groupby("drifter_id", sort=False):
            k = max(1, int(round(len(grp) * frac)))
            chosen = rng.choice(grp.index.to_numpy(), size=min(len(grp), k), replace=False)
            sampled_idx.extend(chosen.tolist())
        pairs_df = pairs_df.loc[sorted(sampled_idx)].reset_index(drop=True)

    # Enrich with real NOAA ETOPO1 bathymetry at start_lat/lon
    print(f"Enriching {len(pairs_df):,} 24h GDP drifter pairs with NOAA ETOPO1 + IBTrACS ...")
    bathy_grid = load_etopo_bathymetry(etopo_nc)
    coast_trees = build_bathymetry_coast_trees(bathy_grid)
    bathy_feats = batch_sample_bathymetry_features(
        bathy_grid,
        pairs_df["start_lat"].tolist(),
        pairs_df["start_lon"].tolist(),
        coast_trees=coast_trees,
    )
    bathy_df = pd.DataFrame(bathy_feats)
    for col in ("etopo_depth_m", "seafloor_slope_deg", "dist_to_coast_km"):
        pairs_df[col] = bathy_df[col].to_numpy()

    # Enrich with real NOAA IBTrACS climatology + exact contemporaneous (+/- 6h) active tropical cyclone check
    tracks_df = load_ibtracs_tracks(ibtracs_csv)
    clim_feats = batch_summarize_cyclone_exposure(
        tracks_df,
        pairs_df["start_lat"].tolist(),
        pairs_df["start_lon"].tolist(),
        loss_years=[None] * len(pairs_df),
    )
    clim_df = pd.DataFrame(clim_feats)
    pairs_df["ibtracs_annual_storm_rate"] = clim_df["ibtracs_annual_storm_rate"].to_numpy()
    pairs_df["ibtracs_site_max_wind_ms"] = clim_df["ibtracs_site_max_wind_ms"].to_numpy()

    # Exact same-time (+/- 6h) active cyclone match
    recent_tracks = tracks_df[tracks_df["season"] >= int(pairs_df["year"].min()) - 1].dropna(subset=["iso_time"]).copy()
    active_dist = np.full(len(pairs_df), 9999.0, dtype=np.float64)
    active_wind = np.zeros(len(pairs_df), dtype=np.float64)
    active_flag = np.zeros(len(pairs_df), dtype=np.int32)

    if not recent_tracks.empty:
        # Index tracks by 6-hour UTC timestamp floor for O(1) lookup
        recent_tracks["t6h"] = recent_tracks["iso_time"].dt.floor("6h")
        track_by_t = {t: g for t, g in recent_tracks.groupby("t6h")}
        p_times = pd.to_datetime(pairs_df["start_time"], utc=True).dt.floor("6h")
        p_lats = pairs_df["start_lat"].to_numpy(dtype=np.float64)
        p_lons = pairs_df["start_lon"].to_numpy(dtype=np.float64)

        for idx, t_key in enumerate(p_times):
            g = track_by_t.get(t_key)
            if g is None:
                continue
            d_min = 9999.0
            w_best = 0.0
            for _, tr in g.iterrows():
                dkm = haversine_distance_m(p_lats[idx], p_lons[idx], float(tr["lat"]), float(tr["lon"])) / 1000.0
                if dkm < d_min:
                    d_min = dkm
                    w_best = float(tr["wind_ms"]) if pd.notna(tr["wind_ms"]) else 0.0
            if d_min <= 600.0:
                active_dist[idx] = round(d_min, 1)
                active_wind[idx] = round(w_best, 2)
                active_flag[idx] = 1

    pairs_df["active_cyclone_600km"] = active_flag
    pairs_df["active_cyclone_dist_km"] = np.where(active_flag == 1, active_dist, np.nan)
    pairs_df["active_cyclone_wind_ms"] = active_wind

    # Deterministic group-aware 75/25 train/test split by drifter_id (zero buoy leakage across splits)
    unique_ids = sorted(pairs_df["drifter_id"].unique().tolist())
    rng = np.random.default_rng(seed)
    rng.shuffle(unique_ids)
    n_train_ids = max(1, int(round(len(unique_ids) * 0.75)))
    train_id_set = set(unique_ids[:n_train_ids])
    pairs_df["partition"] = np.where(pairs_df["drifter_id"].isin(train_id_set), "train", "test")

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    pairs_df.to_csv(out_csv, index=False)

    return {
        "total_pairs": len(pairs_df),
        "unique_drifters": int(pairs_df["drifter_id"].nunique()),
        "train_pairs": int((pairs_df["partition"] == "train").sum()),
        "test_pairs": int((pairs_df["partition"] == "test").sum()),
        "undrogued_pairs": int((pairs_df["is_undrogued"] == 1).sum()),
        "drogued_pairs": int((pairs_df["is_undrogued"] == 0).sum()),
        "active_cyclone_pairs": int(pairs_df["active_cyclone_600km"].sum()),
        "median_24h_drift_km": round(float(pairs_df["true_dist_km"].median()), 2),
        "subbasins": pairs_df["region_subbasin"].value_counts().to_dict(),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Fetch NOAA GDP drifters and build 24h drift pairs.")
    parser.add_argument("--raw-csv", default="data/raw/environmental/noaa_gdp_caribbean_drifters.csv")
    parser.add_argument("--out-csv", default="data/processed/gdp_drift_pairs.csv")
    parser.add_argument("--etopo", default=DEFAULT_ETOPO_PATH)
    parser.add_argument("--ibtracs", default=DEFAULT_IBTRACS_PATH)
    parser.add_argument("--max-pairs", type=int, default=6000)
    parser.add_argument("--skip-download", action="store_true")
    args = parser.parse_args()

    raw_csv = Path(args.raw_csv)
    if args.skip_download and raw_csv.exists():
        raw_df = pd.read_csv(raw_csv, low_memory=False)
    else:
        windows = [
            ("2023-06-01T00:00:00Z", "2023-12-01T00:00:00Z"),
            ("2023-12-01T00:00:00Z", "2024-06-01T00:00:00Z"),
            ("2024-06-01T00:00:00Z", "2024-12-01T00:00:00Z"),
            ("2024-12-01T00:00:00Z", "2025-06-01T00:00:00Z"),
        ]
        raw_df = download_gdp_caribbean(raw_csv, windows)

    stats = build_24h_drift_pairs(
        raw_df=raw_df,
        etopo_nc=Path(args.etopo),
        ibtracs_csv=Path(args.ibtracs),
        out_csv=Path(args.out_csv),
        max_pairs=args.max_pairs,
    )
    print("\n=== NOAA GDP 24h Drift Pairs Complete ===")
    for k, v in stats.items():
        print(f"  {k}: {v}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
