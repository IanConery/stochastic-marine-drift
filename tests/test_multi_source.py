"""Unit and integration tests for 5-source shipwreck merging and batch NOAA environmental enrichment."""

from pathlib import Path
import numpy as np
import pandas as pd
import pytest

from src.modules.collision import BathymetricGrid
from src.modules.data_loaders import (
    batch_sample_bathymetry_features,
    batch_summarize_cyclone_exposure,
    sample_bathymetry_features,
    summarize_site_cyclone_exposure,
)
from src.modules.multi_source import (
    backfill_wikipedia_coordinates,
    classify_caribbean_subbasin,
    in_caribbean_box,
    is_pacific_side,
    merge_multi_source_wrecks,
    normalize_vessel_name,
    parse_noaa_awois_records,
    parse_noaa_enc_records,
    parse_osm_records,
    parse_wikidata_backfill,
    parse_wikidata_records,
)


def test_pacific_divide_and_subbasin():
    """Verify Eastern Pacific spillover is excluded while Caribbean/Gulf/Atlantic sites pass."""
    assert is_pacific_side(15.0, -95.0)  # Gulf of Tehuantepec (Pacific Mexico)
    assert is_pacific_side(13.27, -88.55)  # Pacific El Salvador
    assert not in_caribbean_box(15.0, -95.0)

    assert not is_pacific_side(19.97, -76.14)  # Santiago de Cuba
    assert in_caribbean_box(19.97, -76.14)
    assert classify_caribbean_subbasin(24.53, -82.25) == "Florida Straits & Keys"
    assert classify_caribbean_subbasin(28.58, -88.37) == "Gulf of Mexico"
    assert classify_caribbean_subbasin(18.48, -66.23) == "Puerto Rico & Virgin Islands"
    assert classify_caribbean_subbasin(14.74, -61.18) == "Lesser Antilles"


def test_parse_noaa_awois_filtering_units_and_history():
    """Verify AWOIS drops obstructions/disproved, converts ft/fm/m, and parses history metadata."""
    raw = [
        {
            "attributes": {
                "record": 100,
                "vesselTerm": "OBSTRUCTION",
                "depth": 20,
                "soundingTy": "Feet and tenths",
                "yearSunk": 0,
                "history": "SUBMERGED PIPE",
                "latitudeDD": 29.0,
                "longitudeD": -90.0,
            }
        },
        {
            "attributes": {
                "record": 101,
                "vesselTerm": "UNKNOWN",
                "depth": 0,
                "soundingTy": "",
                "yearSunk": 0,
                "history": "SURVEY DISPROVED WRECK; NOT A WRECK",
                "latitudeDD": 29.1,
                "longitudeD": -90.1,
            }
        },
        {
            "attributes": {
                "record": 548,
                "vesselTerm": "HENRY WELLER",
                "depth": 0,
                "soundingTy": "",
                "yearSunk": 0,
                "positionQu": "Low",
                "history": "01 1913\r\n24 NO.8761; SCHOONER, 400 GT; SUNK 10/5/12; LD 36 FT.",
                "latitudeDD": 33.8335,
                "longitudeD": -75.5829,
            }
        },
        {
            "attributes": {
                "record": 549,
                "vesselTerm": "U-352",
                "depth": 18,
                "soundingTy": "Fathoms and tenths",
                "yearSunk": 1942,
                "positionQu": "High",
                "history": "GERMAN SUBMARINE TORPEDOED / DEPTH CHARGED",
                "latitudeDD": 34.228,
                "longitudeD": -76.565,
            }
        },
    ]
    recs, stats = parse_noaa_awois_records(raw)
    assert stats["dropped_non_ship"] == 1
    assert stats["dropped_disproved"] == 1
    assert len(recs) == 2

    weller = next(r for r in recs if r["source_id"] == "awois:548")
    assert weller["vessel_name"] == "Henry Weller"
    assert weller["loss_year"] == 1912
    assert weller["tonnage"] == 400.0
    assert weller["vessel_type_hint"] == "schooner"
    assert weller["reported_depth_m"] == pytest.approx(36 * 0.3048, abs=0.05)

    u352 = next(r for r in recs if r["source_id"] == "awois:549")
    assert u352["reported_depth_m"] == pytest.approx(18 * 1.8288, abs=0.05)
    assert u352["cause_of_loss"] == "combat"
    assert u352["vessel_type_hint"] == "submarine"


def test_parse_noaa_enc_cross_scale_dedup():
    """Verify ENC deduplicates overlapping chart scales, preferring named & sounded higher-scale features."""
    raw = [
        {
            "chart_scale": "general",
            "attributes": {"OBJNAM": None, "CATWRK": "dangerous wreck", "VALSOU": None, "WATLEV": 3, "DSNM": "US2"},
            "geometry": {"x": -80.3337, "y": 25.0527},
        },
        {
            "chart_scale": "harbour",
            "attributes": {"OBJNAM": "SS Benwood", "CATWRK": "dangerous wreck", "VALSOU": 16.8, "WATLEV": 3, "DSNM": "US5"},
            "geometry": {"x": -80.3338, "y": 25.0528},
        },
    ]
    recs, stats = parse_noaa_enc_records(raw, dedup_radius_m=200.0)
    assert stats["deduped_across_scales"] == 1
    assert len(recs) == 1
    assert recs[0]["vessel_name"] == "SS Benwood"
    assert recs[0]["reported_depth_m"] == 16.8
    assert recs[0]["noaa_wreck_category"] == "dangerous_wreck"
    assert recs[0]["noaa_water_level"] == "always_submerged"


def test_parse_wikidata_and_osm_filtering():
    """Verify Wikidata drops museum ships/QID labels and OSM drops aircraft wrecks while parsing depths."""
    wd_raw = [
        {
            "item": {"value": "http://www.wikidata.org/entity/Q1500182"},
            "itemLabel": {"value": "USS Texas"},
            "coord": {"value": "Point(-95.089 29.756)"},
            "classLabel": {"value": "battleship"},
        },
        {
            "item": {"value": "http://www.wikidata.org/entity/Q1572476"},
            "itemLabel": {"value": "Nuestra Señora de Atocha"},
            "coord": {"value": "Point(-82.8306 24.5314)"},
            "date": {"value": "1622-09-06T00:00:00Z"},
            "classLabel": {"value": "shipwreck"},
            "article": {"value": "https://en.wikipedia.org/wiki/Nuestra_Se%C3%B1ora_de_Atocha"},
        },
    ]
    wd_recs, wd_stats = parse_wikidata_records(wd_raw)
    assert wd_stats["dropped_museum_or_non_wreck"] == 1
    assert len(wd_recs) == 1
    assert wd_recs[0]["loss_year"] == 1622
    assert wd_recs[0]["enwiki_title"] == "Nuestra Señora de Atocha"

    bf = parse_wikidata_backfill([
        {
            "article": {"value": "https://en.wikipedia.org/wiki/SS_Gulfstate"},
            "item": {"value": "http://www.wikidata.org/entity/Q120281671"},
            "coord": {"value": "Point(-80.29976 24.43376)"},
        },
        {
            "article": {"value": "https://en.wikipedia.org/wiki/Mary_Celeste"},
            "item": {"value": "http://www.wikidata.org/entity/Q33209"},
            "coord": {"value": "Point(-17.25 38.3333)"},  # Outside Caribbean box -> rejected
        },
    ])
    assert "ss gulfstate" in bf
    assert "mary celeste" not in bf

    osm_raw = [
        {"type": "node", "id": 1, "lat": 12.2, "lon": -69.1, "tags": {"name": "Airplane Wreck", "wreck:type": "aircraft"}},
        {
            "type": "way",
            "id": 2,
            "center": {"lat": 13.1, "lon": -59.6},
            "tags": {"name": "SS Stavronikita", "depth": "36m", "wreck:date_sunk": "1978", "seamark:wreck:category": "non-dangerous"},
        },
    ]
    osm_recs, osm_stats = parse_osm_records(osm_raw)
    assert osm_stats["dropped_non_ship"] == 1
    assert len(osm_recs) == 1
    assert osm_recs[0]["reported_depth_m"] == 36.0
    assert osm_recs[0]["loss_year"] == 1978
    assert osm_recs[0]["noaa_wreck_category"] == "non_dangerous_wreck"


def test_backfill_and_five_source_merge():
    """Verify coordinate backfill and 5-source deduplication preserve distinct named ships & provenance."""
    wiki_rows = [
        {"title": "SS Gulfstate", "vessel_name": "SS Gulfstate", "loss_year": 1943, "wreck_lat": None, "wreck_lon": None},
        {"title": "HMS Maria (1805)", "vessel_name": "HMS Maria", "loss_year": 1807, "wreck_lat": None, "wreck_lon": None},
    ]
    wd_bf = {"ss gulfstate": {"wreck_lat": 24.4338, "wreck_lon": -80.2998, "wikidata_qid": "Q120281671", "loss_year": 1943}}
    awois_recs = [
        {"source": "noaa_awois", "source_id": "awois:999", "vessel_name": "Maria", "norm_name": "maria", "wreck_lat": 29.0, "wreck_lon": -90.0, "loss_year": 1988, "reported_depth_m": 10.0}
    ]
    counts = backfill_wikipedia_coordinates(wiki_rows, wd_bf, [], [], awois_recs)
    assert counts["wikidata"] == 1
    assert wiki_rows[0]["coord_source"] == "wikidata"
    # Single-word generic 1807 ship must NOT match unrelated 1988 AWOIS boat
    assert wiki_rows[1]["coord_source"] == "missing"

    # Merge test: same ship across wiki + awois + enc merges; two distinct named ships at same coords stay separate
    cands = [
        {
            "source": "wikipedia", "source_id": "wiki:SS Tuxpam", "vessel_name": "SS Tuxpam",
            "norm_name": normalize_vessel_name("SS Tuxpam"), "wreck_lat": 20.25, "wreck_lon": -96.3333,
            "loss_year": 1942, "reported_depth_m": None, "reported_depth_source": None,
        },
        {
            "source": "wikipedia", "source_id": "wiki:SS Las Choapas", "vessel_name": "SS Las Choapas",
            "norm_name": normalize_vessel_name("SS Las Choapas"), "wreck_lat": 20.25, "wreck_lon": -96.3333,
            "loss_year": 1942, "reported_depth_m": None, "reported_depth_source": None,
        },
        {
            "source": "noaa_awois", "source_id": "awois:10", "vessel_name": "Tuxpam",
            "norm_name": normalize_vessel_name("Tuxpam"), "wreck_lat": 20.2505, "wreck_lon": -96.3335,
            "loss_year": 1942, "reported_depth_m": 850.0, "reported_depth_source": "noaa_awois",
        },
        {
            "source": "noaa_enc", "source_id": "enc:1", "vessel_name": None,
            "norm_name": "", "wreck_lat": 20.2506, "wreck_lon": -96.3335,
            "loss_year": None, "reported_depth_m": 845.0, "reported_depth_source": "noaa_enc",
            "noaa_wreck_category": "non_dangerous_wreck",
        },
    ]
    merged, stats = merge_multi_source_wrecks(cands, spatial_dedup_m=250.0, name_dedup_km=15.0)
    assert len(merged) == 2
    tux = next(r for r in merged if r["vessel_name"] == "SS Tuxpam")
    assert tux["source_count"] == 3
    assert tux["sources"] == "wikipedia+noaa_awois+noaa_enc"
    assert tux["reported_depth_m"] == 850.0  # AWOIS beats ENC depth precedence
    assert tux["noaa_wreck_category"] == "non_dangerous_wreck"


def test_batch_enrichment_matches_single_site():
    """Verify KDTree batch bathymetry & cyclone exposure match single-site reference functions."""
    lats = np.array([24.0, 24.5, 25.0])
    lons = np.array([-82.0, -81.5, -81.0])
    depths = np.array([[-10.0, 100.0, 500.0], [-10.0, 100.0, 500.0], [-10.0, 100.0, 500.0]])
    grid = BathymetricGrid(lats=lats, lons=lons, depth_matrix_m=depths)

    ref_b = sample_bathymetry_features(grid, 24.5, -81.5, coast_search_deg=1.0)
    bat_b = batch_sample_bathymetry_features(grid, [24.5], [-81.5])[0]
    assert bat_b["etopo_depth_m"] == pytest.approx(ref_b["etopo_depth_m"], abs=0.05)
    assert bat_b["seafloor_slope_deg"] == pytest.approx(ref_b["seafloor_slope_deg"], abs=0.05)
    assert bat_b["dist_to_coast_km"] == pytest.approx(ref_b["dist_to_coast_km"], abs=1.0)

    tracks = pd.DataFrame([
        {
            "sid": "2015271N27291", "season": 2015, "name": "JOAQUIN",
            "iso_time": pd.Timestamp("2015-10-01 12:00:00", tz="UTC"),
            "lat": 23.4, "lon": -74.0, "wind_kt": 115.0, "wind_ms": 59.16,
            "pressure_hpa": 931.0, "rmw_km": 35.0, "dist2land_km": 20.0,
            "nature": "TS", "subbasin": "NA",
        }
    ])
    ref_s = summarize_site_cyclone_exposure(tracks, 23.59, -73.89, radius_km=150.0, loss_year=2015)
    bat_s = batch_summarize_cyclone_exposure(tracks, [23.59], [-73.89], [2015], radius_km=150.0)[0]
    for key in ("ibtracs_storms_150km", "ibtracs_major_hurricanes_150km", "loss_year_nearest_storm", "loss_year_strongest_storm"):
        assert bat_s[key] == ref_s[key]
    assert bat_s["loss_year_nearest_storm_km"] == pytest.approx(ref_s["loss_year_nearest_storm_km"], abs=0.2)


@pytest.mark.skipif(
    not Path("data/processed/multi_source_shipwrecks.csv").exists(),
    reason="Unified multi-source CSV not built locally",
)
def test_built_multi_source_catalog_integrity():
    """Verify generated 5-source catalog has expected scale, zero critical nulls, and clean boundaries."""
    df = pd.read_csv("data/processed/multi_source_shipwrecks.csv")
    assert len(df) > 5000
    assert df[["wreck_lat", "wreck_lon", "effective_depth_m", "ibtracs_storms_150km", "region_subbasin"]].isna().sum().sum() == 0
    assert (df["wreck_lat"].between(9.0, 35.0)).all()
    assert (df["wreck_lon"].between(-98.0, -55.0)).all()
    assert df["is_multi_source_corroborated"].sum() > 500
    assert df["reported_depth_m"].notna().sum() > 900
