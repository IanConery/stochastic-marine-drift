"""Unit and integration tests for NOAA ETOPO1 bathymetry and IBTrACS data loaders."""

from pathlib import Path
import numpy as np
import pandas as pd
import pytest

from src.modules.collision import BathymetricGrid
from src.modules.current import OceanCurrentGrid
from src.modules.data_loaders import (
    DEFAULT_CURRENTS_PATH,
    DEFAULT_ETOPO_PATH,
    DEFAULT_IBTRACS_PATH,
    build_monthly_storm_timeseries,
    ibtracs_row_to_cyclone,
    load_etopo_bathymetry,
    load_ibtracs_tracks,
    load_ocean_currents,
    resolve_data_path,
    sample_bathymetry_features,
    summarize_site_cyclone_exposure,
)
from scripts.build_clean_dataset import canonicalize_nationality, classify_era


def test_sample_bathymetry_features_synthetic_grid():
    """Verify depth, slope, and distance-to-coast calculations on a synthetic sloped grid."""
    lats = np.array([24.0, 24.5, 25.0])
    lons = np.array([-82.0, -81.5, -81.0])
    # West edge is land (-10 m depth = 10 m elevation), sloping down Eastward to 500 m depth
    depths = np.array([
        [-10.0, 100.0, 500.0],
        [-10.0, 100.0, 500.0],
        [-10.0, 100.0, 500.0],
    ])
    grid = BathymetricGrid(lats=lats, lons=lons, depth_matrix_m=depths)

    feats = sample_bathymetry_features(grid, lat=24.5, lon=-81.5, coast_search_deg=1.0)
    assert feats["etopo_depth_m"] == pytest.approx(100.0, abs=0.1)
    assert feats["etopo_elevation_m"] == pytest.approx(-100.0, abs=0.1)
    assert feats["seafloor_slope_deg"] > 0.0
    assert feats["dist_to_coast_km"] > 10.0

    land_feats = sample_bathymetry_features(grid, lat=24.5, lon=-82.0, coast_search_deg=1.0)
    assert land_feats["etopo_depth_m"] == 0.0
    assert land_feats["dist_to_coast_km"] == 0.0


def test_cyclone_exposure_and_monthly_timeseries_synthetic():
    """Verify vectorized IBTrACS exposure summary, TropicalCyclone conversion, and monthly series."""
    tracks = pd.DataFrame([
        {
            "sid": "2015271N27291",
            "season": 2015,
            "name": "JOAQUIN",
            "iso_time": pd.Timestamp("2015-10-01 12:00:00", tz="UTC"),
            "lat": 23.4,
            "lon": -74.0,
            "wind_kt": 115.0,
            "wind_ms": 59.16,
            "pressure_hpa": 931.0,
            "rmw_km": 35.0,
            "dist2land_km": 20.0,
            "nature": "TS",
            "subbasin": "NA",
        },
        {
            "sid": "2015271N27291",
            "season": 2015,
            "name": "JOAQUIN",
            "iso_time": pd.Timestamp("2015-10-02 00:00:00", tz="UTC"),
            "lat": 23.6,
            "lon": -73.9,
            "wind_kt": 110.0,
            "wind_ms": 56.59,
            "pressure_hpa": 935.0,
            "rmw_km": 35.0,
            "dist2land_km": 25.0,
            "nature": "TS",
            "subbasin": "NA",
        },
        {
            "sid": "2016273N13300",
            "season": 2016,
            "name": "MATTHEW",
            "iso_time": pd.Timestamp("2016-10-04 12:00:00", tz="UTC"),
            "lat": 19.0,
            "lon": -74.5,
            "wind_kt": 125.0,
            "wind_ms": 64.3,
            "pressure_hpa": 941.0,
            "rmw_km": 30.0,
            "dist2land_km": 10.0,
            "nature": "TS",
            "subbasin": "CS",
        },
    ])

    cyc = ibtracs_row_to_cyclone(tracks.iloc[0])
    assert cyc.storm_name == "JOAQUIN"
    assert cyc.year == 2015
    assert cyc.v_max_m_s > 50.0

    exp = summarize_site_cyclone_exposure(tracks, lat=23.59, lon=-73.89, radius_km=150.0, loss_year=2015)
    assert exp["ibtracs_storms_150km"] == 1
    assert exp["ibtracs_hurricanes_150km"] == 1
    assert exp["ibtracs_major_hurricanes_150km"] == 1
    assert exp["loss_year_nearest_storm"] == "JOAQUIN"
    assert exp["loss_year_nearest_storm_km"] < 15.0

    ts = build_monthly_storm_timeseries(tracks)
    assert len(ts) == 22  # 2015-01 through 2016-10 (no future zero-padding past last observed month)
    oct_2015 = ts[ts["year_month"] == "2015-10"].iloc[0]
    assert oct_2015["storm_count"] == 1
    assert oct_2015["major_hurricane_count"] == 1
    assert oct_2015["ace_proxy"] > 0.0


def test_nationality_and_era_helpers():
    """Verify canonical nationality normalization and historical era bucketing."""
    assert canonicalize_nationality("British") == "United Kingdom"
    assert canonicalize_nationality("Royal Navy") == "United Kingdom"
    assert canonicalize_nationality("American") == "United States"
    assert canonicalize_nationality("Spanish") == "Spain"
    assert canonicalize_nationality(None) == "Unknown"

    assert classify_era(1622) == "colonial_sail"
    assert classify_era(1865) == "steam_transition"
    assert classify_era(1942) == "world_wars"
    assert classify_era(2015) == "modern"
    assert classify_era(None) == "unknown"


@pytest.mark.skipif(
    not (resolve_data_path(DEFAULT_ETOPO_PATH).exists() and resolve_data_path(DEFAULT_IBTRACS_PATH).exists()),
    reason="Local NOAA environmental files not downloaded",
)
def test_real_noaa_loaders_integration():
    """Verify downloaded ETOPO1 bathymetry and IBTrACS CSV load and match known landmarks."""
    grid = load_etopo_bathymetry(resolve_data_path(DEFAULT_ETOPO_PATH))
    # SS El Faro rests in deep abyssal water (> 4000 m)
    el_faro = sample_bathymetry_features(grid, lat=23.5967, lon=-73.8933)
    assert el_faro["etopo_depth_m"] > 4000.0
    # Atocha rests in shallow Florida Keys reef water (< 30 m)
    atocha = sample_bathymetry_features(grid, lat=24.5292, lon=-82.2525)
    assert 0.0 < atocha["etopo_depth_m"] < 30.0

    tracks = load_ibtracs_tracks(resolve_data_path(DEFAULT_IBTRACS_PATH))
    assert len(tracks) > 50000
    assert tracks["season"].min() == 1851
    # Verify Hurricane Joaquin (2015) matches SS El Faro as the strongest storm that season
    exp = summarize_site_cyclone_exposure(tracks, lat=23.5967, lon=-73.8933, loss_year=2015)
    assert exp["loss_year_strongest_storm"] == "JOAQUIN"
    assert exp["loss_year_max_wind_ms"] > 50.0


def test_reproduction_scripts_plan_and_urls(tmp_path: Path):
    """Verify environmental URL builders and data reproduction planner work cleanly offline."""
    from scripts.fetch_environmental_data import build_currents_url, build_etopo1_url
    from scripts.reproduce_data import build_pipeline_commands

    url = build_etopo1_url(8.0, 36.0, -99.0, -54.0)
    assert "etopo180.nc" in url
    assert "(8.0):1:(36.0)" in url
    assert "(-99.0):1:(-54.0)" in url

    import urllib.parse

    curr_url = build_currents_url(8.0, 36.0, -99.0, -54.0)
    assert "drifter_monthlymeans.nc" in curr_url
    decoded_curr_url = urllib.parse.unquote(curr_url)
    assert "U[(0):1:(11)][(-99.0):1:(-54.0)][(8.0):1:(36.0)]" in decoded_curr_url
    assert "eV[" in decoded_curr_url

    # On an empty directory (fresh clone), all four public pipeline commands should be planned
    cmds_fresh = build_pipeline_commands(root=tmp_path)
    joined = [" ".join(c) for _, c in cmds_fresh]
    assert any("fetch_environmental_data.py" in c for c in joined)
    assert any("fetch_external_wrecks.py" in c for c in joined)
    assert any("fetch_noaa_gdp_drifters.py" in c for c in joined)
    assert any("merge_multi_source_wrecks.py" in c for c in joined)
    assert not any("wikidata_backfill" in c for c in joined)

    # With cached local Wikipedia cleaned corpus, wikidata_backfill is included automatically
    wiki_file = tmp_path / "data/processed/cleaned_shipwrecks.jsonl"
    wiki_file.parent.mkdir(parents=True, exist_ok=True)
    wiki_file.write_text("{}\n", encoding="utf-8")
    cmds_with_wiki = build_pipeline_commands(root=tmp_path, with_retrain=True, with_notebooks=True)
    joined_wiki = [" ".join(c) for _, c in cmds_with_wiki]
    assert any("wikidata_backfill" in c for c in joined_wiki)
    assert any("retrain_pipeline" in c for c in joined_wiki)
    assert any("build_notebooks.py" in c for c in joined_wiki)


def test_ocean_current_grid_bilinear_and_coastal_nan_handling(tmp_path: Path):
    """Verify OceanCurrentGrid transposes NetCDF dims, interpolates bilinearly, and handles coastal NaNs."""
    import xarray as xr

    lats = np.array([24.0, 24.5, 25.0])
    lons = np.array([-82.0, -81.5, -81.0])
    months = np.arange(12, dtype=np.int32)
    # Build synthetic NetCDF in NOAA AOML dim order: (ClimatologicalMonth, longitude, latitude)
    u = np.full((12, 3, 3), 0.40, dtype=np.float64)
    v = np.full((12, 3, 3), 0.20, dtype=np.float64)
    # Month index 8 (September) has stronger northward Florida Current on the east edge
    v[8, 2, :] = 1.00
    # Mask NW corner as coastal land NaN
    u[:, 0, 2] = np.nan
    v[:, 0, 2] = np.nan
    eu = np.full((12, 3, 3), 0.05, dtype=np.float64)
    ev = np.full((12, 3, 3), 0.06, dtype=np.float64)

    nc_path = tmp_path / "synthetic_currents.nc"
    ds = xr.Dataset(
        {
            "U": (("ClimatologicalMonth", "longitude", "latitude"), u),
            "V": (("ClimatologicalMonth", "longitude", "latitude"), v),
            "eU": (("ClimatologicalMonth", "longitude", "latitude"), eu),
            "eV": (("ClimatologicalMonth", "longitude", "latitude"), ev),
        },
        coords={"ClimatologicalMonth": months, "longitude": lons, "latitude": lats},
    )
    ds.to_netcdf(nc_path)

    grid = load_ocean_currents(nc_path)
    assert isinstance(grid, OceanCurrentGrid)
    assert grid.u_m_s.shape == (12, 3, 3)

    # Midpoint in September between lon=-81.5 (v=0.20) and lon=-81.0 (v=1.00) -> v=0.60
    u_mid, v_mid, eu_mid, ev_mid = grid.sample_velocity_and_error(24.25, -81.25, month=9)
    assert u_mid == pytest.approx(0.40, abs=1e-6)
    assert v_mid == pytest.approx(0.60, abs=1e-6)
    assert eu_mid == pytest.approx(0.05, abs=1e-6)
    assert ev_mid == pytest.approx(0.06, abs=1e-6)

    # Coastal masked NW corner must fall back smoothly to nearest valid ocean cell (finite, attenuated)
    u_coast, v_coast = grid.sample_velocity_bilinear(25.0, -82.0, month=9)
    assert np.isfinite(u_coast) and np.isfinite(v_coast)
    assert 0.0 < u_coast < 0.40


@pytest.mark.skipif(
    not resolve_data_path(DEFAULT_CURRENTS_PATH).exists(),
    reason="Local NOAA AOML monthly currents NetCDF not downloaded",
)
def test_real_noaa_aoml_currents_integration():
    """Verify downloaded NOAA AOML monthly currents capture Florida Straits flow and coastal stability."""
    grid = load_ocean_currents(resolve_data_path(DEFAULT_CURRENTS_PATH))
    assert grid.u_m_s.shape[0] == 12
    # Florida Straits core flows strongly northward/northeastward (> 0.6 m/s)
    u_fs, v_fs = grid.sample_velocity_bilinear(24.50, -80.20, month=9)
    assert v_fs > 0.6
    assert u_fs > 0.2
    # Marquesas Keys shallow cell (masked in 0.25-deg grid) returns finite interpolated/attenuated flow
    u_mk, v_mk = grid.sample_velocity_bilinear(24.53, -82.25, month=9)
    assert np.isfinite(u_mk) and np.isfinite(v_mk)
