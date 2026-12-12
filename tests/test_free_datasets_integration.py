"""Unit tests for ERA5-Wave directional swell/Stokes drift, U-Boat/BOEM ROV wrecks, and NOAA ICOADS."""

from __future__ import annotations

import json
import math

from src.ingest.dossier import load_dossier
from src.models.inverse_backtracker import InverseBacktrackModel, load_paired_found_wrecks
from src.modules.data_loaders import REPO_ROOT
from src.modules.icoads import load_icoads_shipboard_grid
from src.modules.reanalysis import HistoricalForcingSnapshot, HistoricalReanalysisProvider


def test_icoads_1800_1939_shipboard_grid_and_offline_reanalysis():
    """Cached 1800-1939 NOAA ICOADS shipboard logs resolve pre-1836 and pre-1940 wind & pressure offline."""
    grid = load_icoads_shipboard_grid()
    assert grid is not None
    assert len(grid.years) == 1680
    assert int(grid.years.min()) == 1800
    assert int(grid.years.max()) == 1939

    # 1827-12 (Guerrero Florida Reefs era, prior to NOAA 20CRv3's 1836 start)
    obs_1827 = grid.query(lat=25.35, lon=-80.12, year=1827, month=12)
    assert obs_1827 is not None
    assert obs_1827.scalar_wind_speed_m_s > 0.5
    assert 980.0 <= obs_1827.pressure_hpa <= 1040.0
    assert "noaa_icoads" in obs_1827.source

    # HistoricalReanalysisProvider resolves both 1827 and 1880 completely offline
    prov = HistoricalReanalysisProvider(allow_network=False)
    snap_1827 = prov.get_forcing(25.35, -80.12, "1827-12-19")
    assert snap_1827 is not None
    assert "noaa_icoads" in snap_1827.source

    snap_1880 = prov.get_forcing(32.30, -64.80, "1880-02-12")
    assert snap_1880 is not None
    assert snap_1880.wind_speed_m_s > 0.5


def test_era5_wave_directional_swell_and_stokes_vectors():
    """Post-1950 cached reanalysis snapshots carry ERA5-Wave directional swell and physical Stokes vectors."""
    # East-to-West trade swell (propagating toward 270 deg West) -> negative u_stokes, ~0 v_stokes
    snap = HistoricalForcingSnapshot(
        source="era5_open_meteo+era5_wave:2015-10-01",
        lat=23.40,
        lon=-73.90,
        date_iso="2015-10-01",
        u10_wind_m_s=-18.0,
        v10_wind_m_s=-12.0,
        wind_speed_m_s=21.63,
        pressure_hpa=988.0,
        wave_height_hs_m=5.6,
        wave_period_tp_s=8.5,
        wave_direction_to_deg=270.0,
    )
    ust, vst = snap.surface_stokes_vector_m_s
    assert ust < -0.10
    assert abs(vst) < 1e-6

    # Cached offline lookup for Marine Sulphur Queen (1963) & El Faro (2015) includes era5_wave
    msq_dossier = load_dossier(REPO_ROOT / "cases/missing/marine_sulphur_queen_1963")
    prov = HistoricalReanalysisProvider(allow_network=False)
    msq = prov.get_forcing(msq_dossier.lkp.lat, msq_dossier.lkp.lon, msq_dossier.loss_date_iso)
    assert msq is not None
    assert "era5_wave" in msq.source
    assert msq.wave_height_hs_m > 0.5
    assert math.hypot(*msq.surface_stokes_vector_m_s) > 0.005


def test_uboat_and_boem_deepwater_rov_catalogs_and_calibration():
    """WWII U-Boat KTB + BOEM ROV wrecks expand paired_found_wrecks to >=60 pairs and calibrate cleanly."""
    uboat_path = REPO_ROOT / "data/raw/external/uboat_boem_paired_wrecks.json"
    boem_rov_path = REPO_ROOT / "data/raw/external/boem_deepwater_rov_wrecks.json"
    assert uboat_path.exists()
    assert boem_rov_path.exists()

    uboat_data = json.loads(uboat_path.read_text(encoding="utf-8"))
    boem_data = json.loads(boem_rov_path.read_text(encoding="utf-8"))
    assert len(uboat_data["records"]) >= 13
    assert len(boem_data["records"]) >= 7
    assert all(r["copper_sheathed"] is True for r in boem_data["records"])

    wrecks = load_paired_found_wrecks()
    assert len(wrecks) >= 60
    ids = {w.wreck_id for w in wrecks}
    for expected_id in ("ss_robert_e_lee_1942", "u_166_1942", "ss_alcoa_puritan_1942", "uss_hatteras_1863", "ss_dixie_arrow_1942"):
        assert expected_id in ids

    # Deep-water ROV pairs must extend calibration depth coverage to ~1,960 m
    cal_depths = [w.water_depth_m for w in wrecks if w.benchmark_role == "calibration"]
    assert max(cal_depths) >= 1900.0

    inv = InverseBacktrackModel().fit(wrecks)
    assert inv.metrics["calibration_wrecks"] >= 40
    assert inv.metrics["lkp_loocv_mean_err_km"] < inv.metrics["lkp_naive_zero_mean_err_km"]
