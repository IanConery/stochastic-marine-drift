#!/usr/bin/env python3
"""Unified 5-source Caribbean & Western Atlantic shipwreck catalog + NOAA ETOPO1/IBTrACS enrichment.

Combines:
  1. Wikipedia + Qwen 3.6 LLM Extraction (data/processed/cleaned_shipwrecks.jsonl)
  2. Wikidata SPARQL (data/raw/external/wikidata_caribbean_shipwrecks.json + wikidata_wiki_backfill.json)
  3. OpenStreetMap Overpass (data/raw/external/osm_wrecks_caribbean.json)
  4. NOAA AWOIS (data/raw/external/noaa_awois_caribbean.json)
  5. NOAA ENC Direct Live Charts (data/raw/external/noaa_enc_wrecks_caribbean.json)

Outputs:
  - data/processed/clean_shipwrecks.{csv,jsonl,geojson}         (polished Wikipedia cohort with Wikidata/OSM/AWOIS coord backfill)
  - data/processed/multi_source_shipwrecks.{csv,geojson}        (unified deduplicated 5-source spatial catalog)
  - data/processed/ibtracs_caribbean_monthly.csv                (1851-2026 monthly Caribbean cyclone series)
  - data/processed/dataset_enrichment_summary.md
  - data/processed/multi_source_summary.md
"""

import argparse
from collections import Counter
import json
from pathlib import Path
import random
import sys
import time
from typing import Any, Dict, List, Tuple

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
    build_monthly_storm_timeseries,
    load_etopo_bathymetry,
    load_ibtracs_tracks,
)
from src.modules.gazetteer import apply_gazetteer_backfill
from src.modules.multi_source import (
    MAJOR_NATIONALITY_GROUPS,
    NON_VESSEL_TITLES,
    assign_stratified_partitions,
    backfill_wikipedia_coordinates,
    canonicalize_nationality,
    classify_caribbean_subbasin,
    classify_era,
    in_caribbean_box,
    merge_multi_source_wrecks,
    normalize_vessel_name,
    parse_boem_rov_records,
    parse_noaa_awois_records,
    parse_noaa_enc_records,
    parse_osm_records,
    parse_wikidata_backfill,
    parse_wikidata_records,
)
from src.utils.geo import haversine_distance_m


def _is_marine_or_coastal(bathy_feat: Dict[str, Any]) -> bool:
    """Return False for deep inland non-marine points (>10m elevation AND >5km from nearest ocean cell)."""
    return not (
        bathy_feat["etopo_elevation_m"] > 10.0 and bathy_feat["dist_to_ocean_km"] > 5.0
    )


def _assign_spatial_partitions(records: List[Dict[str, Any]], train_ratio: float = 0.75, seed: int = 42) -> None:
    """Deterministic 75/25 stratified split by (region_subbasin, primary_source)."""
    rng = random.Random(seed)
    strata: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}
    for rec in records:
        key = (str(rec.get("region_subbasin")), str(rec.get("primary_source")))
        strata.setdefault(key, []).append(rec)
    for group in strata.values():
        rng.shuffle(group)
        n_train = max(1, int(round(len(group) * train_ratio))) if len(group) > 1 else 1
        for rec in group[:n_train]:
            rec["partition"] = "train"
        for rec in group[n_train:]:
            rec["partition"] = "test"


def _write_geojson(records: List[Dict[str, Any]], out_path: Path, compact: bool = False) -> int:
    features = []
    for rec in records:
        lat, lon = rec.get("wreck_lat"), rec.get("wreck_lon")
        if lat is None or lon is None:
            continue
        props = {k: v for k, v in rec.items() if k not in ("wreck_lat", "wreck_lon")}
        features.append({
            "type": "Feature",
            "geometry": {"type": "Point", "coordinates": [lon, lat]},
            "properties": props,
        })
    payload = {"type": "FeatureCollection", "features": features}
    text = (
        json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
        if compact
        else json.dumps(payload, indent=2, ensure_ascii=False)
    )
    out_path.write_text(text, encoding="utf-8")
    return len(features)


def run_multi_source_pipeline(
    wiki_jsonl: Path,
    external_dir: Path,
    etopo_nc: Path,
    ibtracs_csv: Path,
    out_dir: Path,
) -> Dict[str, Any]:
    """Execute the full 5-source ingestion, backfill, deduplication, and NOAA environmental enrichment."""
    t0 = time.perf_counter()

    # 1. Load real NOAA ETOPO1 bathymetry and IBTrACS tracks
    print(f"Loading NOAA ETOPO1 bathymetry from {etopo_nc} ...")
    bathy_grid = load_etopo_bathymetry(etopo_nc)
    coast_trees = build_bathymetry_coast_trees(bathy_grid)

    print(f"Loading NOAA IBTrACS tracks from {ibtracs_csv} ...")
    tracks_df = load_ibtracs_tracks(ibtracs_csv)
    print(f"  IBTrACS: {len(tracks_df):,} track points ({tracks_df['sid'].nunique():,} storms, {tracks_df['season'].min()}..{tracks_df['season'].max()})")

    # 2. Parse external snapshots
    awois_raw = json.loads((external_dir / "noaa_awois_caribbean.json").read_text(encoding="utf-8"))
    enc_raw = json.loads((external_dir / "noaa_enc_wrecks_caribbean.json").read_text(encoding="utf-8"))
    wd_raw = json.loads((external_dir / "wikidata_caribbean_shipwrecks.json").read_text(encoding="utf-8"))
    wd_bf_path = external_dir / "wikidata_wiki_backfill.json"
    wd_bf_raw = json.loads(wd_bf_path.read_text(encoding="utf-8")) if wd_bf_path.exists() else []
    osm_raw = json.loads((external_dir / "osm_wrecks_caribbean.json").read_text(encoding="utf-8"))
    boem_path = external_dir / "boem_deepwater_rov_wrecks.json"
    boem_raw = json.loads(boem_path.read_text(encoding="utf-8")) if boem_path.exists() else []

    awois_recs, awois_stats = parse_noaa_awois_records(awois_raw)
    enc_recs, enc_stats = parse_noaa_enc_records(enc_raw, dedup_radius_m=200.0)
    wd_recs, wd_stats = parse_wikidata_records(wd_raw)
    wd_backfill = parse_wikidata_backfill(wd_bf_raw)
    osm_recs, osm_stats = parse_osm_records(osm_raw)
    boem_recs, boem_stats = parse_boem_rov_records(boem_raw)

    print(f"  Parsed NOAA AWOIS   : {awois_stats['kept']:,} wrecks (from {awois_stats['raw_total']:,}; dropped {awois_stats['dropped_non_ship']:,} non-ship, {awois_stats['dropped_disproved']} disproved)")
    print(f"  Parsed NOAA ENC     : {enc_stats['kept']:,} unique wrecks (from {enc_stats['raw_total']:,} raw across 4 chart scales)")
    print(f"  Parsed Wikidata     : {wd_stats['kept']:,} shipwrecks (from {wd_stats['raw_unique_qids']} QIDs; backfill table: {len(wd_backfill)})")
    print(f"  Parsed OSM Overpass : {osm_stats['kept']:,} shipwrecks (from {osm_stats['raw_total']:,}; dropped {osm_stats['dropped_non_ship']} non-ship)")
    if boem_recs:
        print(f"  Parsed BOEM ROV     : {boem_stats['kept']:,} deep-water archaeological shipwrecks")

    # 3. Polish Wikipedia cohort + verified coordinate backfill (optional if local Wikipedia corpus exists)
    if wiki_jsonl.exists():
        raw_wiki = [json.loads(line) for line in wiki_jsonl.read_text(encoding="utf-8").splitlines() if line.strip()]
    else:
        print(f"  Note: {wiki_jsonl} not found; proceeding with the 4 public external registries.")
        raw_wiki = []
    wiki_polished: List[Dict[str, Any]] = []
    dropped_wiki_outliers = 0
    cleared_identical_lkp = 0

    for row in raw_wiki:
        title = row.get("title", "")
        if title in NON_VESSEL_TITLES:
            dropped_wiki_outliers += 1
            continue
        rec = dict(row)
        nat = canonicalize_nationality(rec.get("nationality"))
        rec["nationality"] = nat
        rec["nationality_group"] = nat if nat in MAJOR_NATIONALITY_GROUPS else ("Unknown" if nat == "Unknown" else "Other")

        w_lat, w_lon = rec.get("wreck_lat"), rec.get("wreck_lon")
        l_lat, l_lon = rec.get("lkp_lat"), rec.get("lkp_lon")
        if w_lat is not None and w_lon is not None and l_lat is not None and l_lon is not None:
            if haversine_distance_m(float(l_lat), float(l_lon), float(w_lat), float(w_lon)) < 100.0:
                rec["lkp_lat"] = None
                rec["lkp_lon"] = None
                cleared_identical_lkp += 1

        rec["era"] = classify_era(rec.get("loss_year"))
        rec["is_weather_loss"] = rec.get("cause_of_loss") in {"hurricane", "storm_gale"}
        rec["is_total_loss"] = not bool(rec.get("is_censored_survival"))
        wiki_polished.append(rec)

    # Helper to verify candidate coordinates are coastal/marine using ETOPO1
    def _marine_check_single(lat: float, lon: float) -> bool:
        b = batch_sample_bathymetry_features(bathy_grid, [lat], [lon], coast_trees=coast_trees)[0]
        return _is_marine_or_coastal(b)

    # Demote deep inland non-marine Wikipedia coordinates (e.g., island-centroid pins like +364 m Dominica)
    # so gazetteer backfill can assign a valid marine coastal coordinate instead.
    demoted_inland_wiki = 0
    for rec in wiki_polished:
        w_lat, w_lon = rec.get("wreck_lat"), rec.get("wreck_lon")
        if w_lat is not None and w_lon is not None and not _marine_check_single(float(w_lat), float(w_lon)):
            rec["wreck_lat"] = None
            rec["wreck_lon"] = None
            demoted_inland_wiki += 1
    if demoted_inland_wiki:
        print(f"  Demoted inland non-marine Wikipedia coords for gazetteer re-pinning: {demoted_inland_wiki}")

    bf_counts = backfill_wikipedia_coordinates(
        wiki_records=wiki_polished,
        wikidata_backfill=wd_backfill,
        wikidata_records=wd_recs,
        osm_records=osm_recs,
        awois_records=awois_recs,
        marine_checker=_marine_check_single,
    )
    print(f"  Wikipedia precise coord backfill: {bf_counts}")

    # Clear identical lkp == wreck pairs AFTER backfill as well (e.g., Wikidata backfill matching LKP)
    for rec in wiki_polished:
        w_lat, w_lon = rec.get("wreck_lat"), rec.get("wreck_lon")
        l_lat, l_lon = rec.get("lkp_lat"), rec.get("lkp_lon")
        if w_lat is not None and w_lon is not None and l_lat is not None and l_lon is not None:
            if haversine_distance_m(float(l_lat), float(l_lon), float(w_lat), float(w_lon)) < 100.0:
                rec["lkp_lat"] = None
                rec["lkp_lon"] = None
                cleared_identical_lkp += 1

    gaz_counts = apply_gazetteer_backfill(wiki_polished)
    print(f"  Archival gazetteer backfill     : {gaz_counts}")

    # Enrich geocoded Wikipedia records via batch ETOPO1 + IBTrACS
    geo_wiki_idx = [i for i, r in enumerate(wiki_polished) if r.get("wreck_lat") is not None and r.get("wreck_lon") is not None]
    geo_wiki_lats = [float(wiki_polished[i]["wreck_lat"]) for i in geo_wiki_idx]
    geo_wiki_lons = [float(wiki_polished[i]["wreck_lon"]) for i in geo_wiki_idx]
    geo_wiki_yrs = [wiki_polished[i].get("loss_year") for i in geo_wiki_idx]

    wiki_bathy = batch_sample_bathymetry_features(bathy_grid, geo_wiki_lats, geo_wiki_lons, coast_trees=coast_trees)
    wiki_storm = batch_summarize_cyclone_exposure(tracks_df, geo_wiki_lats, geo_wiki_lons, geo_wiki_yrs)

    for rec in wiki_polished:
        rec["has_wreck_coords"] = rec.get("wreck_lat") is not None and rec.get("wreck_lon") is not None
        rec["region_subbasin"] = (
            classify_caribbean_subbasin(float(rec["wreck_lat"]), float(rec["wreck_lon"]))
            if rec["has_wreck_coords"]
            else "Unknown"
        )
        rec.update({
            "etopo_elevation_m": None,
            "etopo_depth_m": None,
            "seafloor_slope_deg": None,
            "dist_to_coast_km": None,
            "effective_depth_m": float(rec["water_depth_m"]) if rec.get("water_depth_m") is not None else None,
            "depth_source": "archival" if rec.get("water_depth_m") is not None else "missing",
            "ibtracs_storms_150km": None,
            "ibtracs_hurricanes_150km": None,
            "ibtracs_major_hurricanes_150km": None,
            "ibtracs_annual_storm_rate": None,
            "ibtracs_site_max_wind_ms": None,
            "ibtracs_site_mean_storm_wind_ms": None,
            "loss_year_storms_250km": None,
            "loss_year_nearest_storm": None,
            "loss_year_nearest_storm_km": None,
            "loss_year_strongest_storm": None,
            "loss_year_max_wind_ms": None,
            "loss_year_min_pres_hpa": None,
        })

    for pos, idx in enumerate(geo_wiki_idx):
        rec = wiki_polished[idx]
        bf = wiki_bathy[pos]
        sf = wiki_storm[pos]
        rec["etopo_elevation_m"] = bf["etopo_elevation_m"]
        rec["etopo_depth_m"] = bf["etopo_depth_m"]
        rec["seafloor_slope_deg"] = bf["seafloor_slope_deg"]
        rec["dist_to_coast_km"] = bf["dist_to_coast_km"]
        if rec.get("water_depth_m") is not None:
            rec["effective_depth_m"] = float(rec["water_depth_m"])
            rec["depth_source"] = "archival"
        else:
            rec["effective_depth_m"] = bf["etopo_depth_m"]
            rec["depth_source"] = "etopo1"
        rec.update(sf)

    if wiki_polished:
        assign_stratified_partitions(wiki_polished, train_ratio=0.75, seed=42)

    # 4. Build canonical geocoded candidates across ALL 5 sources & filter inland non-marine points
    wiki_spatial_candidates: List[Dict[str, Any]] = []
    for rec in wiki_polished:
        # Exclude coarse archival gazetteer coordinates from the charted multi-source catalog
        if not rec.get("has_precise_wreck_coords"):
            continue
        lat_f, lon_f = float(rec["wreck_lat"]), float(rec["wreck_lon"])
        if not in_caribbean_box(lat_f, lon_f):
            continue
        vname = rec.get("vessel_name") or rec.get("title")
        wdepth = float(rec["water_depth_m"]) if rec.get("water_depth_m") is not None else None
        wiki_spatial_candidates.append({
            "source": "wikipedia",
            "source_id": f"wiki:{rec['title']}",
            "vessel_name": vname,
            "norm_name": normalize_vessel_name(vname),
            "wreck_lat": round(lat_f, 6),
            "wreck_lon": round(lon_f, 6),
            "loss_year": rec.get("loss_year"),
            "reported_depth_m": wdepth,
            "reported_depth_source": "archival" if wdepth is not None else None,
            "noaa_wreck_category": None,
            "noaa_water_level": None,
            "noaa_position_quality": None,
            "vessel_type_hint": rec.get("vessel_type") or rec.get("propulsion_type"),
            "cause_of_loss": rec.get("cause_of_loss"),
            "tonnage": rec.get("tonnage"),
            "enwiki_title": rec.get("title"),
            "wikidata_qid": None,
            "nationality": rec.get("nationality"),
            "casualty_fate": rec.get("casualty_fate"),
            "macro_archetype": rec.get("macro_archetype"),
        })

    all_candidates = wiki_spatial_candidates + boem_recs + wd_recs + osm_recs + awois_recs + enc_recs
    print(f"  Pre-filter 5-source geocoded candidates: {len(all_candidates):,}")

    # Batch bathymetry check on all candidates to remove deep inland river/monument records (>10m elev & >5km from sea)
    cand_bathy = batch_sample_bathymetry_features(
        bathy_grid,
        [c["wreck_lat"] for c in all_candidates],
        [c["wreck_lon"] for c in all_candidates],
        coast_trees=coast_trees,
    )
    marine_candidates: List[Dict[str, Any]] = []
    dropped_inland = Counter()
    for c, bf in zip(all_candidates, cand_bathy, strict=True):
        if _is_marine_or_coastal(bf):
            marine_candidates.append(c)
        else:
            dropped_inland[c["source"]] += 1
    print(f"  Dropped inland non-marine sites: {dict(dropped_inland)} -> {len(marine_candidates):,} marine candidates")

    # 5. Deduplicate & merge across all 5 sources
    merged, dedup_stats = merge_multi_source_wrecks(
        marine_candidates,
        spatial_dedup_m=250.0,
        name_dedup_km=15.0,
    )
    print(f"  Deduplicated 5-source catalog: {dedup_stats}")

    # 6. Enrich every unified wreck with real NOAA ETOPO1 + NOAA IBTrACS (batch KDTree)
    print(f"Enriching {len(merged):,} unified shipwrecks with NOAA ETOPO1 + NOAA IBTrACS ...")
    m_lats = [r["wreck_lat"] for r in merged]
    m_lons = [r["wreck_lon"] for r in merged]
    m_yrs = [r.get("loss_year") for r in merged]

    m_bathy = batch_sample_bathymetry_features(bathy_grid, m_lats, m_lons, coast_trees=coast_trees)
    m_storm = batch_summarize_cyclone_exposure(tracks_df, m_lats, m_lons, m_yrs)

    for rec, bf, sf in zip(merged, m_bathy, m_storm, strict=True):
        rec["etopo_elevation_m"] = bf["etopo_elevation_m"]
        rec["etopo_depth_m"] = bf["etopo_depth_m"]
        rec["seafloor_slope_deg"] = bf["seafloor_slope_deg"]
        rec["dist_to_coast_km"] = bf["dist_to_coast_km"]

        if rec.get("reported_depth_m") is not None:
            rec["effective_depth_m"] = float(rec["reported_depth_m"])
            rec["depth_source"] = rec.get("reported_depth_source") or "reported"
        else:
            rec["effective_depth_m"] = bf["etopo_depth_m"]
            rec["depth_source"] = "etopo1"

        rec.update(sf)
        rec["region_subbasin"] = classify_caribbean_subbasin(rec["wreck_lat"], rec["wreck_lon"])
        rec["era"] = classify_era(rec.get("loss_year"))
        rec["has_vessel_name"] = bool(rec.get("vessel_name"))
        rec["has_loss_year"] = rec.get("loss_year") is not None
        rec["is_multi_source_corroborated"] = rec["source_count"] >= 2
        if rec.get("nationality"):
            rec["nationality"] = canonicalize_nationality(rec["nationality"])
        rec.pop("norm_name", None)
        rec.pop("reported_depth_source", None)
        rec.pop("source_id", None)

    _assign_spatial_partitions(merged, train_ratio=0.75, seed=42)

    # 7. Export all datasets
    out_dir.mkdir(parents=True, exist_ok=True)

    # 7a. Updated Wikipedia cohort (clean_shipwrecks.*) when Wikipedia input is available
    wiki_jsonl_out = out_dir / "clean_shipwrecks.jsonl"
    wiki_csv_out = out_dir / "clean_shipwrecks.csv"
    wiki_geo_out = out_dir / "clean_shipwrecks.geojson"
    wiki_geo_n = 0
    wiki_df = pd.DataFrame()
    if wiki_polished:
        with wiki_jsonl_out.open("w", encoding="utf-8") as f:
            for rec in wiki_polished:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        wiki_df = pd.DataFrame(wiki_polished)
        wiki_df.to_csv(wiki_csv_out, index=False)
        wiki_geo_n = _write_geojson(wiki_polished, wiki_geo_out, compact=False)

    # 7b. Unified 5-source catalog (multi_source_shipwrecks.*)
    ms_csv_out = out_dir / "multi_source_shipwrecks.csv"
    ms_geo_out = out_dir / "multi_source_shipwrecks.geojson"
    ms_df = pd.DataFrame(merged)
    # Order columns cleanly
    col_order = [
        "primary_source",
        "sources",
        "source_count",
        "is_multi_source_corroborated",
        "source_ids",
        "vessel_name",
        "has_vessel_name",
        "enwiki_title",
        "wikidata_qid",
        "loss_year",
        "has_loss_year",
        "era",
        "wreck_lat",
        "wreck_lon",
        "region_subbasin",
        "reported_depth_m",
        "etopo_depth_m",
        "etopo_elevation_m",
        "effective_depth_m",
        "depth_source",
        "seafloor_slope_deg",
        "dist_to_coast_km",
        "noaa_wreck_category",
        "noaa_water_level",
        "noaa_position_quality",
        "vessel_type_hint",
        "macro_archetype",
        "casualty_fate",
        "cause_of_loss",
        "tonnage",
        "nationality",
        "ibtracs_storms_150km",
        "ibtracs_hurricanes_150km",
        "ibtracs_major_hurricanes_150km",
        "ibtracs_annual_storm_rate",
        "ibtracs_site_max_wind_ms",
        "ibtracs_site_mean_storm_wind_ms",
        "loss_year_storms_250km",
        "loss_year_nearest_storm",
        "loss_year_nearest_storm_km",
        "loss_year_strongest_storm",
        "loss_year_max_wind_ms",
        "loss_year_min_pres_hpa",
        "partition",
    ]
    ordered_cols = [c for c in col_order if c in ms_df.columns] + [c for c in ms_df.columns if c not in col_order]
    ms_df = ms_df[ordered_cols]
    ms_df.to_csv(ms_csv_out, index=False)
    ms_geo_n = _write_geojson(merged, ms_geo_out, compact=True)

    # 7c. Monthly IBTrACS time series
    ts_csv_out = out_dir / "ibtracs_caribbean_monthly.csv"
    monthly_ts = build_monthly_storm_timeseries(tracks_df)
    monthly_ts.to_csv(ts_csv_out, index=False)

    # 7d. Write concise markdown summaries
    if wiki_polished:
        precise_n = int(wiki_df["has_precise_wreck_coords"].sum())
        gaz_n = int((wiki_df["coord_source"] == "gazetteer").sum())
        wiki_summary_lines = [
            "# Enriched Wikipedia Maritime Casualty Dataset Summary",
            "",
            f"- **Final Polished Shipwreck Records:** {len(wiki_polished)} (dropped {dropped_wiki_outliers} non-vessel outliers)",
            f"- **Identical `lkp == wreck` Copies Cleared:** {cleared_identical_lkp}",
            f"- **Precise Charted/Archaeological Coordinates (Tier 1):** {precise_n} "
            f"(Wikipedia: {bf_counts['already_geocoded']}, Wikidata P625 backfill: +{bf_counts['wikidata']}, "
            f"OSM backfill: +{bf_counts['osm']}, NOAA AWOIS backfill: +{bf_counts['noaa_awois']})",
            f"- **Archival Maritime Gazetteer Coordinates (Tiers 2–3):** {gaz_n} "
            f"(Tier 2 local reefs/harbors <=15 km: {gaz_counts['tier2_local']}, "
            f"Tier 3 islands/sub-basins >15 km: {gaz_counts['tier3_regional']}; "
            f"lkp_description: {gaz_counts['gazetteer_lkp']}, evidence_quote: {gaz_counts['gazetteer_evidence']})",
            f"- **Total Geocoded Records with NOAA ETOPO1 + IBTrACS Coverage:** {wiki_geo_n} / {len(wiki_polished)} "
            f"({100.0 * wiki_geo_n / len(wiki_polished):.1f}%)",
            f"- **Records with Real Water Depth (`effective_depth_m`):** {int(wiki_df['effective_depth_m'].notna().sum())} "
            f"({int((wiki_df['depth_source'] == 'archival').sum())} archival + {int((wiki_df['depth_source'] == 'etopo1').sum())} ETOPO1)",
            f"- **Geocoded Wrecks Matched to Same-Year IBTrACS Storm (<= 250 km, 1851+):** {int(wiki_df['loss_year_nearest_storm'].notna().sum())}",
            f"- **IBTrACS Monthly Time-Series Rows:** {len(monthly_ts)} ({monthly_ts['year_month'].iloc[0]} to {monthly_ts['year_month'].iloc[-1]})",
        ]
        (out_dir / "dataset_enrichment_summary.md").write_text("\n".join(wiki_summary_lines) + "\n", encoding="utf-8")

    prim_counts = Counter(ms_df["primary_source"])
    depth_src_counts = Counter(ms_df["depth_source"])
    subbasin_counts = Counter(ms_df["region_subbasin"])
    cat_counts = Counter(ms_df["noaa_wreck_category"].dropna())
    multi_src_n = int(ms_df["is_multi_source_corroborated"].sum())
    named_n = int(ms_df["has_vessel_name"].sum())
    dated_n = int(ms_df["has_loss_year"].sum())
    sounded_n = int(ms_df["reported_depth_m"].notna().sum())
    ly_storm_n = int(ms_df["loss_year_nearest_storm"].notna().sum())

    ms_summary_lines = [
        "# Multi-Source Caribbean & Western Atlantic Shipwreck Catalog Summary",
        "",
        f"- **Total Deduplicated Marine Shipwrecks:** {len(ms_df):,} (from {dedup_stats['input_candidates']:,} marine candidates; merged {dedup_stats['merged_spatial']:,} spatial + {dedup_stats['merged_title_or_name']:,} name/title duplicates)",
        f"- **Multi-Source Corroborated Wrecks (`source_count >= 2`):** {multi_src_n:,}",
        f"- **Named Vessels:** {named_n:,}",
        f"- **Dated Losses (`loss_year` known):** {dated_n:,} (matched to same-year IBTrACS storm <= 250 km: {ly_storm_n:,})",
        f"- **Directly Sounded / Archival Depths (`reported_depth_m`):** {sounded_n:,} (100% have `effective_depth_m` via ETOPO1 fallback)",
        f"- **Exported Files:** `{ms_csv_out}` ({len(ms_df):,} rows × {len(ms_df.columns)} cols), `{ms_geo_out}` ({ms_geo_n:,} features)",
        "",
        "## Primary Source Breakdown",
    ]
    for k, v in prim_counts.most_common():
        ms_summary_lines.append(f"- `{k}`: {v:,}")
    ms_summary_lines.append("")
    ms_summary_lines.append("## Depth Source Provenance (`depth_source`)")
    for k, v in depth_src_counts.most_common():
        ms_summary_lines.append(f"- `{k}`: {v:,}")
    ms_summary_lines.append("")
    ms_summary_lines.append("## Geographic Sub-Basin Distribution")
    for k, v in subbasin_counts.most_common():
        ms_summary_lines.append(f"- `{k}`: {v:,}")
    ms_summary_lines.append("")
    ms_summary_lines.append("## NOAA S-57 Wreck Hazard Categories (`noaa_wreck_category`)")
    for k, v in cat_counts.most_common():
        ms_summary_lines.append(f"- `{k}`: {v:,}")

    (out_dir / "multi_source_summary.md").write_text("\n".join(ms_summary_lines) + "\n", encoding="utf-8")

    elapsed = time.perf_counter() - t0
    return {
        "elapsed_s": round(elapsed, 2),
        "wiki_total": len(wiki_polished),
        "wiki_precise_geocoded": gaz_counts["precise_existing"],
        "wiki_gazetteer_geocoded": gaz_counts["gazetteer_total"],
        "wiki_geocoded": wiki_geo_n,
        "wiki_backfill": bf_counts,
        "wiki_gazetteer": gaz_counts,
        "multi_source_total": len(ms_df),
        "multi_source_corroborated": multi_src_n,
        "multi_source_named": named_n,
        "multi_source_dated": dated_n,
        "multi_source_sounded": sounded_n,
        "multi_source_ly_storms": ly_storm_n,
        "primary_sources": dict(prim_counts),
        "subbasins": dict(subbasin_counts),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Merge 5 shipwreck registries and enrich with NOAA ETOPO1 + IBTrACS.")
    parser.add_argument("--wiki-input", default="data/processed/cleaned_shipwrecks.jsonl")
    parser.add_argument("--external-dir", default="data/raw/external")
    parser.add_argument("--etopo", default=DEFAULT_ETOPO_PATH)
    parser.add_argument("--ibtracs", default=DEFAULT_IBTRACS_PATH)
    parser.add_argument("--out-dir", default="data/processed")
    args = parser.parse_args()

    stats = run_multi_source_pipeline(
        wiki_jsonl=Path(args.wiki_input),
        external_dir=Path(args.external_dir),
        etopo_nc=Path(args.etopo),
        ibtracs_csv=Path(args.ibtracs),
        out_dir=Path(args.out_dir),
    )
    print("\n=== Multi-Source Pipeline Complete ===")
    for k, v in stats.items():
        print(f"  {k}: {v}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
