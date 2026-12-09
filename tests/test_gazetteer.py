"""Unit and integration tests for the Caribbean & Western Atlantic maritime gazetteer."""

from pathlib import Path
import pandas as pd
import pytest

from src.modules.data_loaders import (
    DEFAULT_ETOPO_PATH,
    batch_sample_bathymetry_features,
    build_bathymetry_coast_trees,
    load_etopo_bathymetry,
    resolve_data_path,
)
from src.modules.gazetteer import (
    MARITIME_GAZETTEER,
    apply_gazetteer_backfill,
    gazetteer_summary,
    geocode_archival_location,
)
from src.modules.multi_source import in_caribbean_box


def test_gazetteer_bounds_and_summary():
    """Every curated gazetteer site must sit inside the Caribbean/W-Atlantic study box."""
    summary = gazetteer_summary()
    assert summary["total_entries"] == len(MARITIME_GAZETTEER)
    assert summary["total_entries"] >= 100
    assert summary["tier2_local_sites"] + summary["tier3_regional_sites"] == summary["total_entries"]

    for entry in MARITIME_GAZETTEER:
        assert in_caribbean_box(entry.lat, entry.lon), f"{entry.canonical_name} outside Caribbean box"
        assert entry.precision_km > 0.0
        assert entry.epistemic_tier in (2, 3)


def test_gazetteer_all_coordinates_submerged_on_etopo1():
    """Every gazetteer reference point must sit in marine water (elevation <= 0 m on ETOPO1)."""
    etopo_path = resolve_data_path(DEFAULT_ETOPO_PATH)
    if not etopo_path.exists():
        pytest.skip("Local ETOPO1 NetCDF grid not present")

    grid = load_etopo_bathymetry(etopo_path)
    trees = build_bathymetry_coast_trees(grid)
    bathy = batch_sample_bathymetry_features(
        grid,
        [e.lat for e in MARITIME_GAZETTEER],
        [e.lon for e in MARITIME_GAZETTEER],
        coast_trees=trees,
    )
    land_points = [
        (e.canonical_name, b["etopo_elevation_m"])
        for e, b in zip(MARITIME_GAZETTEER, bathy, strict=True)
        if b["etopo_elevation_m"] > 0.0
    ]
    assert land_points == [], f"Gazetteer points sitting on land: {land_points}"


def test_gazetteer_specificity_and_diacritics():
    """Narrow local reefs/harbors must win over broader island/basin names; accents must fold cleanly."""
    m1 = geocode_archival_location("Port Royal, Jamaica")
    assert m1 is not None
    assert m1.canonical_name == "Port Royal & Kingston Harbor, Jamaica"
    assert m1.epistemic_tier == 2
    assert m1.matched_field == "lkp_description"

    m2 = geocode_archival_location("Dry Tortugas, Florida Keys")
    assert m2 is not None
    assert m2.canonical_name == "Dry Tortugas & Garden Key, FL"
    assert m2.epistemic_tier == 2

    for accented, expected_substr in (
        ("Cap-Haïtien harbor", "Cap-Haitien"),
        ("off Curaçao", "Curacao"),
        ("near Cabo Maisí, Cuba", "Cabo Maisi"),
        ("Île-à-Vache, Saint-Domingue", "Ile-a-Vache"),
    ):
        match = geocode_archival_location(accented)
        assert match is not None, f"Expected match for {accented}"
        assert expected_substr in match.canonical_name


def test_gazetteer_out_of_basin_and_voyage_exclusions():
    """Out-of-basin locations and voyage origin/destination ports must not be geocoded."""
    assert geocode_archival_location("Liverpool, England") is None
    assert geocode_archival_location("Baltimore harbor") is None
    assert geocode_archival_location("Florida Island, Solomon Islands") is None

    # Explicit out-of-basin LKP must NOT fall through to a mentioned port in evidence_quote
    assert (
        geocode_archival_location(
            "about 375 miles west of Key West, Florida",
            "Torpedoed while proceeding off Key West toward Galveston.",
        )
        is None
    )

    # Voyage origin/destination in evidence_quote must be rejected
    assert (
        geocode_archival_location(
            None,
            "The brig was lost en route from New York City to Bermuda in winter.",
        )
        is None
    )
    assert (
        geocode_archival_location(
            None,
            "Captured by USS Constellation off Nevis. The ship was later lost with all hands.",
        )
        is None
    )

    # Genuine loss-context evidence quote should match cleanly
    ev_match = geocode_archival_location(
        None,
        "On 15 October 1985 Estocin ran aground near Key West, Florida.",
    )
    assert ev_match is not None
    assert ev_match.canonical_name == "Key West Harbor & Approaches, FL"
    assert ev_match.matched_field == "evidence_quote"


def test_apply_gazetteer_backfill_preserves_precise_provenance():
    """Backfill must tag Tier-1 precise coords separately from Tier-2/3 gazetteer matches."""
    records = [
        {
            "title": "Precise Wreck",
            "wreck_lat": 24.53,
            "wreck_lon": -82.25,
            "coord_source": "wikipedia",
            "lkp_description": "Florida Keys",
        },
        {
            "title": "Reef Casualty",
            "wreck_lat": None,
            "wreck_lon": None,
            "coord_source": "missing",
            "lkp_description": "Alacranes Reef, Campeche Bank",
            "evidence_quote": None,
        },
        {
            "title": "Unlocated Atlantic Loss",
            "wreck_lat": None,
            "wreck_lon": None,
            "coord_source": "missing",
            "lkp_description": "North Atlantic Ocean, en route from Jamaica to Liverpool",
            "evidence_quote": None,
        },
    ]

    counts = apply_gazetteer_backfill(records)
    assert counts["precise_existing"] == 1
    assert counts["gazetteer_total"] == 1
    assert counts["tier2_local"] == 1
    assert counts["still_missing"] == 1

    assert records[0]["has_precise_wreck_coords"] is True
    assert records[0]["epistemic_tier"] == 1
    assert records[0]["coord_source"] == "wikipedia"
    assert records[0]["wreck_lat"] == pytest.approx(24.53)

    assert records[1]["has_precise_wreck_coords"] is False
    assert records[1]["coord_source"] == "gazetteer"
    assert records[1]["epistemic_tier"] == 2
    assert records[1]["gazetteer_match"] == "Alacranes Reef, Campeche Bank"
    assert records[1]["wreck_lat"] is not None

    assert records[2]["has_precise_wreck_coords"] is False
    assert records[2]["coord_source"] == "missing"
    assert records[2]["wreck_lat"] is None


def test_processed_catalog_anti_contamination_invariant():
    """Verify clean_shipwrecks gains gazetteer env coverage while multi_source_shipwrecks stays pure."""
    wiki_csv = resolve_data_path(Path("data/processed/clean_shipwrecks.csv"))
    ms_csv = resolve_data_path(Path("data/processed/multi_source_shipwrecks.csv"))
    if not wiki_csv.exists() or not ms_csv.exists():
        pytest.skip("Processed shipwreck CSVs not generated yet")

    wiki_df = pd.read_csv(wiki_csv)
    ms_df = pd.read_csv(ms_csv)

    assert int(wiki_df["has_wreck_coords"].sum()) >= 600
    assert int(wiki_df["has_precise_wreck_coords"].sum()) == 229
    assert int((wiki_df["coord_source"] == "gazetteer").sum()) >= 400

    # Multi-source spatial catalog must never include coarse gazetteer centroids
    assert "gazetteer" not in set(ms_df["primary_source"].astype(str))
    assert not ms_df["sources"].astype(str).str.contains("gazetteer").any()
