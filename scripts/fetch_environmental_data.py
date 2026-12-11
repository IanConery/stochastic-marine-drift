#!/usr/bin/env python3
"""Fetch NOAA ETOPO1 bathymetry, IBTrACS cyclone tracks, and AOML surface current climatology.

Downloads and verifies the core environmental forcing layers cached locally under
data/raw/environmental/:
  - caribbean_etopo1.nc          (NOAA CoastWatch ERDDAP ETOPO1 1-arc-min relief grid)
  - ibtracs.NA.list.v04r01.csv   (NOAA NCEI IBTrACS v04r01 North Atlantic best tracks)
  - caribbean_currents_monthly.nc (NOAA AOML GDP 0.25-deg monthly surface current climatology)
"""

import argparse
from pathlib import Path
import shutil
import sys
import time
import urllib.parse
import urllib.request

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.modules.data_loaders import (
    CARIBBEAN_BOUNDS,
    load_etopo_bathymetry,
    load_ibtracs_tracks,
    load_ocean_currents,
)

ERDDAP_ETOPO1_BASE = "https://coastwatch.pfeg.noaa.gov/erddap/griddap/etopo180.nc"
THREDDS_ETOPO2022_30S_URL = (
    "https://www.ngdc.noaa.gov/thredds/dodsC/global/ETOPO2022/30s/"
    "30s_surface_elev_netcdf/ETOPO_2022_v1_30s_N90W180_surface.nc"
)
ERDDAP_CURRENTS_BASE = "https://erddap.aoml.noaa.gov/gdp/erddap/griddap/drifter_monthlymeans.nc"
IBTRACS_NA_URL = (
    "https://www.ncei.noaa.gov/data/"
    "international-best-track-archive-for-climate-stewardship-ibtracs/"
    "v04r01/access/csv/ibtracs.NA.list.v04r01.csv"
)
USER_AGENT = "StochasticMarineDrift/0.1 (research)"


def build_etopo1_url(
    lat_min: float = CARIBBEAN_BOUNDS[0],
    lat_max: float = CARIBBEAN_BOUNDS[1],
    lon_min: float = CARIBBEAN_BOUNDS[2],
    lon_max: float = CARIBBEAN_BOUNDS[3],
) -> str:
    """Build NOAA CoastWatch ERDDAP griddap URL for an ETOPO1 latitude/longitude subset."""
    query = f"altitude[({lat_min:.1f}):1:({lat_max:.1f})][({lon_min:.1f}):1:({lon_max:.1f})]"
    return f"{ERDDAP_ETOPO1_BASE}?{urllib.parse.quote(query, safe='():,.-')}"


def build_currents_url(
    lat_min: float = CARIBBEAN_BOUNDS[0],
    lat_max: float = CARIBBEAN_BOUNDS[1],
    lon_min: float = CARIBBEAN_BOUNDS[2],
    lon_max: float = CARIBBEAN_BOUNDS[3],
) -> str:
    """Build NOAA AOML ERDDAP griddap URL for monthly surface current climatology (U, V, eU, eV)."""
    # drifter_monthlymeans dimension order is (ClimatologicalMonth, longitude, latitude)
    slc = f"[(0):1:(11)][({lon_min:.1f}):1:({lon_max:.1f})][({lat_min:.1f}):1:({lat_max:.1f})]"
    query = ",".join(f"{var}{slc}" for var in ("U", "V", "eU", "eV"))
    return f"{ERDDAP_CURRENTS_BASE}?{urllib.parse.quote(query, safe='():,.-')}"


def _download_file(url: str, dest: Path, timeout: float = 120.0, retries: int = 3) -> Path:
    """Stream a URL to disk atomically using a temporary file with retry backoff."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest.with_suffix(dest.suffix + ".tmp")

    for attempt in range(retries):
        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp, tmp_path.open("wb") as out:
                shutil.copyfileobj(resp, out, length=1024 * 256)
            tmp_path.replace(dest)
            return dest
        except Exception as exc:
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)
            if attempt == retries - 1:
                raise RuntimeError(f"Download failed for {url}: {exc}") from exc
            time.sleep(2.0 * (attempt + 1))

    raise RuntimeError("Unreachable")


def fetch_etopo1(
    dest: Path,
    bounds: tuple[float, float, float, float] = CARIBBEAN_BOUNDS,
    force: bool = False,
) -> Path:
    """Download and validate the Caribbean/W-Atlantic NOAA ETOPO1 NetCDF grid."""
    if dest.exists() and not force:
        print(f"Using existing ETOPO1 grid: {dest}")
    else:
        url = build_etopo1_url(*bounds)
        print(f"Downloading NOAA ETOPO1 bathymetry -> {dest} ...")
        _download_file(url, dest, timeout=180.0)

    grid = load_etopo_bathymetry(dest)
    print(
        f"  Verified ETOPO1 grid: shape={grid.depth_matrix_m.shape}, "
        f"lat=[{grid.lats[0]:.2f}, {grid.lats[-1]:.2f}], "
        f"lon=[{grid.lons[0]:.2f}, {grid.lons[-1]:.2f}]"
    )
    return dest


def fetch_etopo2022_30s(
    dest: Path,
    bounds: tuple[float, float, float, float] = CARIBBEAN_BOUNDS,
    force: bool = False,
) -> Path:
    """Slice and cache NOAA NCEI ETOPO 2022 30-arc-second (~925 m) bathymetry via OPeNDAP."""
    if dest.exists() and not force:
        print(f"Using existing ETOPO 2022 30s grid: {dest}")
    else:
        import netCDF4 as nc
        import numpy as np

        lat_min, lat_max, lon_min, lon_max = bounds
        print(f"Slicing NOAA ETOPO 2022 30s bathymetry via OPeNDAP -> {dest} ...")
        src = nc.Dataset(THREDDS_ETOPO2022_30S_URL)
        try:
            lats = np.asarray(src.variables["lat"][:], dtype=np.float64)
            lons = np.asarray(src.variables["lon"][:], dtype=np.float64)
            i0 = int(np.searchsorted(lats, lat_min))
            i1 = int(np.searchsorted(lats, lat_max, side="right"))
            j0 = int(np.searchsorted(lons, lon_min))
            j1 = int(np.searchsorted(lons, lon_max, side="right"))
            sub_lats = lats[i0:i1]
            sub_lons = lons[j0:j1]
            z = np.asarray(src.variables["z"][i0:i1, j0:j1], dtype=np.float32)
        finally:
            src.close()

        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp_dest = dest.with_suffix(".nc.tmp")
        dst = nc.Dataset(tmp_dest, "w", format="NETCDF4")
        try:
            dst.createDimension("lat", len(sub_lats))
            dst.createDimension("lon", len(sub_lons))
            v_lat = dst.createVariable("lat", "f8", ("lat",))
            v_lon = dst.createVariable("lon", "f8", ("lon",))
            v_z = dst.createVariable("z", "f4", ("lat", "lon"), zlib=True, complevel=4)
            v_lat[:] = sub_lats
            v_lon[:] = sub_lons
            v_z[:] = z
            dst.title = "NOAA NCEI ETOPO 2022 v1 30 arc-second Caribbean & Western Atlantic Relief"
            dst.source_url = THREDDS_ETOPO2022_30S_URL
        finally:
            dst.close()
        tmp_dest.replace(dest)

    grid = load_etopo_bathymetry(dest)
    print(
        f"  Verified ETOPO 2022 30s grid: shape={grid.depth_matrix_m.shape}, "
        f"lat=[{grid.lats[0]:.3f}, {grid.lats[-1]:.3f}], "
        f"lon=[{grid.lons[0]:.3f}, {grid.lons[-1]:.3f}]"
    )
    return dest


def fetch_ibtracs(dest: Path, force: bool = False) -> Path:
    """Download and validate the NOAA NCEI IBTrACS v04r01 North Atlantic CSV."""
    if dest.exists() and not force:
        print(f"Using existing IBTrACS CSV: {dest}")
    else:
        print(f"Downloading NOAA IBTrACS North Atlantic tracks -> {dest} ...")
        _download_file(IBTRACS_NA_URL, dest, timeout=180.0)

    tracks = load_ibtracs_tracks(dest)
    print(
        f"  Verified IBTrACS tracks: {len(tracks):,} points in study basin "
        f"({tracks['sid'].nunique():,} storms, {tracks['season'].min()}..{tracks['season'].max()})"
    )
    return dest


def fetch_ocean_currents(
    dest: Path,
    bounds: tuple[float, float, float, float] = CARIBBEAN_BOUNDS,
    force: bool = False,
) -> Path:
    """Download and validate the NOAA AOML 0.25-degree monthly surface current climatology."""
    if dest.exists() and not force:
        print(f"Using existing ocean currents NetCDF: {dest}")
    else:
        url = build_currents_url(*bounds)
        print(f"Downloading NOAA AOML monthly surface currents -> {dest} ...")
        _download_file(url, dest, timeout=180.0)

    grid = load_ocean_currents(dest)
    print(
        f"  Verified ocean currents grid: shape={grid.u_m_s.shape}, "
        f"lat=[{grid.lats[0]:.3f}, {grid.lats[-1]:.3f}], "
        f"lon=[{grid.lons[0]:.3f}, {grid.lons[-1]:.3f}]"
    )
    return dest


HYCOM_GLBY_OPENDAP_URL = "https://tds.hycom.org/thredds/dodsC/GLBy0.08/expt_93.0"


def fetch_hycom_3d_currents(
    dest: Path,
    bounds: tuple[float, float, float, float] = CARIBBEAN_BOUNDS,
    force: bool = False,
) -> Path:
    """Download a 4-season mean HYCOM GLBy0.08 (0.08 deg, 10 depths) 3D current NetCDF via OPeNDAP."""
    import netCDF4
    import numpy as np
    from src.modules.data_loaders import load_hycom_3d_currents

    if dest.exists() and not force:
        print(f"Using existing HYCOM 3D currents NetCDF: {dest}")
    else:
        lat_min, lat_max, lon_min, lon_max = bounds
        print(f"Downloading HYCOM GLBy0.08 3D multi-depth currents -> {dest} ...")
        ds = netCDF4.Dataset(HYCOM_GLBY_OPENDAP_URL)
        try:
            lats_all = np.asarray(ds.variables["lat"][:], dtype=np.float64)
            lons_all = np.asarray(ds.variables["lon"][:], dtype=np.float64)
            depths_all = np.asarray(ds.variables["depth"][:], dtype=np.float64)
            n_time = len(ds.variables["time"])

            lat_idx = np.where((lats_all >= lat_min) & (lats_all <= lat_max))[0]
            lon_idx = np.where((lons_all >= (lon_min % 360.0)) & (lons_all <= (lon_max % 360.0)))[0]
            target_depths = [0.0, 10.0, 25.0, 50.0, 100.0, 200.0, 500.0, 1000.0, 2000.0, 4000.0]
            d_indices = [int(np.argmin(np.abs(depths_all - td))) for td in target_depths]
            sel_depths = depths_all[d_indices]
            t_indices = [max(0, n_time - 1 - k * 720) for k in range(4)]

            u_acc = np.zeros((len(d_indices), len(lat_idx), len(lon_idx)), dtype=np.float64)
            v_acc = np.zeros_like(u_acc)
            cnt = np.zeros_like(u_acc)
            for ti in t_indices:
                for di_out, di_src in enumerate(d_indices):
                    u_raw = np.ma.filled(
                        ds.variables["water_u"][ti, di_src, lat_idx[0] : lat_idx[-1] + 1, lon_idx[0] : lon_idx[-1] + 1],
                        np.nan,
                    )
                    v_raw = np.ma.filled(
                        ds.variables["water_v"][ti, di_src, lat_idx[0] : lat_idx[-1] + 1, lon_idx[0] : lon_idx[-1] + 1],
                        np.nan,
                    )
                    ok = np.isfinite(u_raw) & np.isfinite(v_raw) & (np.abs(u_raw) < 5.0) & (np.abs(v_raw) < 5.0)
                    u_acc[di_out, ok] += u_raw[ok]
                    v_acc[di_out, ok] += v_raw[ok]
                    cnt[di_out, ok] += 1.0
        finally:
            ds.close()

        u_mean = np.where(cnt > 0, u_acc / np.maximum(1.0, cnt), np.nan).astype(np.float32)
        v_mean = np.where(cnt > 0, v_acc / np.maximum(1.0, cnt), np.nan).astype(np.float32)
        dest.parent.mkdir(parents=True, exist_ok=True)
        with netCDF4.Dataset(dest, "w") as dst:
            dst.title = "HYCOM GLBy0.08 4-Season Mean 3D Multi-Depth Ocean Currents"
            dst.source = HYCOM_GLBY_OPENDAP_URL
            dst.createDimension("depth", len(sel_depths))
            dst.createDimension("lat", len(lat_idx))
            dst.createDimension("lon", len(lon_idx))
            dst.createVariable("depth", "f4", ("depth",))[:] = sel_depths.astype(np.float32)
            dst.createVariable("lat", "f4", ("lat",))[:] = lats_all[lat_idx].astype(np.float32)
            dst.createVariable("lon", "f4", ("lon",))[:] = (lons_all[lon_idx] - 360.0).astype(np.float32)
            dst.createVariable("water_u", "f4", ("depth", "lat", "lon"), zlib=True, complevel=4, fill_value=np.nan)[:] = u_mean
            dst.createVariable("water_v", "f4", ("depth", "lat", "lon"), zlib=True, complevel=4, fill_value=np.nan)[:] = v_mean

    grid = load_hycom_3d_currents(dest)
    print(f"  Verified HYCOM 3D grid: shape={grid.u_m_s.shape}, depths={grid.depths_m.tolist()}")
    return dest


def fetch_coastline_10m(
    dest: Path,
    bounds: tuple[float, float, float, float] = CARIBBEAN_BOUNDS,
    force: bool = False,
) -> Path:
    """Clip and cache Natural Earth 10m vector land polygons for Caribbean/W-Atlantic masking."""
    from src.modules.coastline import CoastlineMask, export_caribbean_coastline_geojson

    if dest.exists() and not force:
        print(f"Using existing 10m vector coastline GeoJSON: {dest}")
    else:
        lat_min, lat_max, lon_min, lon_max = bounds
        print(f"Exporting Natural Earth 10m vector coastline -> {dest} ...")
        export_caribbean_coastline_geojson(dest, bounds=(lon_min, lat_min, lon_max, lat_max))

    mask = CoastlineMask.from_geojson(dest)
    print(f"  Verified 10m vector coastline: {len(mask.polygons)} land polygons")
    return dest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Fetch NOAA ETOPO bathymetry, IBTrACS tracks, AOML/HYCOM currents, and 10m coastlines."
    )
    parser.add_argument("--out-dir", default="data/raw/environmental")
    parser.add_argument(
        "--bounds",
        nargs=4,
        type=float,
        metavar=("LAT_MIN", "LAT_MAX", "LON_MIN", "LON_MAX"),
        default=list(CARIBBEAN_BOUNDS),
        help="Gridded subset bounding box (default: 8.0 36.0 -99.0 -54.0).",
    )
    parser.add_argument("--skip-etopo", action="store_true", help="Skip ETOPO1 bathymetry download.")
    parser.add_argument("--skip-etopo2022", action="store_true", help="Skip ETOPO 2022 30s bathymetry download.")
    parser.add_argument("--skip-ibtracs", action="store_true", help="Skip IBTrACS download.")
    parser.add_argument("--skip-currents", action="store_true", help="Skip AOML monthly currents download.")
    parser.add_argument("--skip-hycom", action="store_true", help="Skip HYCOM 3D multi-depth currents download.")
    parser.add_argument("--skip-coastline", action="store_true", help="Skip Natural Earth 10m vector coastline export.")
    parser.add_argument("--force", action="store_true", help="Re-download files even if cached locally.")
    args = parser.parse_args(argv)

    out_dir = Path(args.out_dir)
    bounds = tuple(args.bounds)

    if not args.skip_etopo:
        fetch_etopo1(out_dir / "caribbean_etopo1.nc", bounds=bounds, force=args.force)
    if not args.skip_etopo2022:
        fetch_etopo2022_30s(out_dir / "caribbean_etopo2022_30s.nc", bounds=bounds, force=args.force)
    if not args.skip_ibtracs:
        fetch_ibtracs(out_dir / "ibtracs.NA.list.v04r01.csv", force=args.force)
    if not args.skip_currents:
        fetch_ocean_currents(out_dir / "caribbean_currents_monthly.nc", bounds=bounds, force=args.force)
    if not args.skip_hycom:
        fetch_hycom_3d_currents(out_dir / "caribbean_hycom_3d_currents.nc", bounds=bounds, force=args.force)
    if not args.skip_coastline:
        fetch_coastline_10m(out_dir / "caribbean_coastline_10m.geojson", bounds=bounds, force=args.force)

    return 0


if __name__ == "__main__":
    sys.exit(main())
