#!/usr/bin/env python3
"""Polish cleaned Wikipedia shipwrecks and join real NOAA ETOPO1 bathymetry + IBTrACS storm data.

Produces analysis-ready datasets free of target leakage or synthetic uniform covariates:
  - data/processed/clean_shipwrecks.csv
  - data/processed/clean_shipwrecks.jsonl
  - data/processed/clean_shipwrecks.geojson
  - data/processed/ibtracs_caribbean_monthly.csv
  - data/processed/dataset_enrichment_summary.md
"""

import argparse
from collections import Counter
import json
from pathlib import Path
import random
import sys
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

# Allow direct script execution without setting PYTHONPATH=.
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.modules.data_loaders import (
    DEFAULT_ETOPO_PATH,
    DEFAULT_IBTRACS_PATH,
    build_monthly_storm_timeseries,
    load_etopo_bathymetry,
    load_ibtracs_tracks,
    sample_bathymetry_features,
    summarize_site_cyclone_exposure,
)
from src.utils.geo import haversine_distance_m

# Verified non-vessel records excluded during QA verification
NON_VESSEL_EXCLUSIONS = {
    "Thunder Horse PDQ",
    "Deepwater Horizon",
    "Mansfield Cut Underwater Archeological District",
}

NATIONALITY_MAP: Dict[str, str] = {
    "united states": "United States",
    "american": "United States",
    "us": "United States",
    "u.s.": "United States",
    "united kingdom": "United Kingdom",
    "british": "United Kingdom",
    "england": "United Kingdom",
    "english": "United Kingdom",
    "kingdom of england": "United Kingdom",
    "royal navy": "United Kingdom",
    "great britain": "United Kingdom",
    "spain": "Spain",
    "spanish": "Spain",
    "france": "France",
    "french": "France",
    "germany": "Germany",
    "german": "Germany",
    "confederate states of america": "Confederate States",
    "confederate states": "Confederate States",
    "panama": "Panama",
    "panamanian": "Panama",
    "mexico": "Mexico",
    "mexican": "Mexico",
    "canada": "Canada",
    "canadian": "Canada",
    "norway": "Norway",
    "norwegian": "Norway",
    "venezuela": "Venezuela",
    "venezuelan": "Venezuela",
    "colombia": "Colombia",
    "colombian": "Colombia",
    "dutch": "Netherlands",
    "netherlands": "Netherlands",
    "greek": "Greece",
    "greece": "Greece",
    "denmark": "Denmark",
    "danish west indies": "Denmark",
    "yugoslav": "Yugoslavia",
    "indian": "India",
    "haiti": "Haiti",
    "bahamas": "Bahamas",
    "republic of texas": "Republic of Texas",
    "dominican republic": "Dominican Republic",
    "saint kitts and nevis": "Saint Kitts and Nevis",
    "cuba": "Cuba",
    "lebanon": "Lebanon",
    "antigua and barbuda": "Antigua and Barbuda",
    "latvia": "Latvia",
    "marshall islands": "Marshall Islands",
    "south africa": "South Africa",
    "nicaragua": "Nicaragua",
    "italy": "Italy",
    "poland": "Poland",
    "liberia": "Liberia",
    "honduras": "Honduras",
    "saint vincent and the grenadines": "Saint Vincent and the Grenadines",
    "grenada": "Grenada",
    "japan": "Japan",
    "singapore": "Singapore",
    "russia": "Russia",
}

MAJOR_NATIONALITY_GROUPS = {
    "United States",
    "United Kingdom",
    "Spain",
    "France",
    "Germany",
    "Confederate States",
}


def canonicalize_nationality(raw_nat: Optional[str]) -> str:
    """Normalize heterogeneous nationality strings into canonical country labels."""
    if not raw_nat or not str(raw_nat).strip():
        return "Unknown"
    cleaned = str(raw_nat).strip()
    return NATIONALITY_MAP.get(cleaned.lower(), cleaned)


def classify_era(loss_year: Optional[int]) -> str:
    """Assign historical maritime era category from loss year."""
    if loss_year is None:
        return "unknown"
    yr = int(loss_year)
    if yr < 1815:
        return "colonial_sail"
    if yr < 1914:
        return "steam_transition"
    if yr <= 1945:
        return "world_wars"
    return "modern"


def assign_stratified_partitions(records: List[Dict[str, Any]], train_ratio: float = 0.75, seed: int = 42) -> None:
    """Assign deterministic 75/25 stratified train/test split by (macro_archetype, casualty_fate)."""
    rng = random.Random(seed)
    strata: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}
    for rec in records:
        key = (str(rec.get("macro_archetype")), str(rec.get("casualty_fate")))
        strata.setdefault(key, []).append(rec)

    for group in strata.values():
        rng.shuffle(group)
        n_train = max(1, int(round(len(group) * train_ratio))) if len(group) > 1 else 1
        for rec in group[:n_train]:
            rec["partition"] = "train"
        for rec in group[n_train:]:
            rec["partition"] = "test"


def build_enriched_dataset(
    input_jsonl: Path,
    etopo_nc: Path,
    ibtracs_csv: Path,
    out_dir: Path,
) -> Dict[str, Any]:
    """Polish cleaned wrecks, join ETOPO1 + IBTrACS real features, and write final datasets."""
    raw_rows = [json.loads(line) for line in input_jsonl.read_text(encoding="utf-8").splitlines() if line.strip()]

    print(f"Loading ETOPO1 bathymetry from {etopo_nc} ...")
    bathy_grid = load_etopo_bathymetry(etopo_nc)

    print(f"Loading NOAA IBTrACS North Atlantic tracks from {ibtracs_csv} ...")
    tracks_df = load_ibtracs_tracks(ibtracs_csv)
    print(f"  Loaded {len(tracks_df):,} Caribbean/W-Atlantic track points ({tracks_df['sid'].nunique():,} storms, {tracks_df['season'].min()}..{tracks_df['season'].max()}).")

    polished: List[Dict[str, Any]] = []
    dropped_outliers = 0
    cleared_identical_lkp = 0

    for row in raw_rows:
        title = row.get("title", "")
        if title in NON_VESSEL_EXCLUSIONS:
            dropped_outliers += 1
            continue

        rec = dict(row)

        # 1. Canonicalize nationality & compact grouping for ML encoding
        nat = canonicalize_nationality(rec.get("nationality"))
        rec["nationality"] = nat
        rec["nationality_group"] = nat if nat in MAJOR_NATIONALITY_GROUPS else ("Unknown" if nat == "Unknown" else "Other")

        # 2. Clear identical lkp == wreck coordinates (not true drift pairs)
        w_lat, w_lon = rec.get("wreck_lat"), rec.get("wreck_lon")
        l_lat, l_lon = rec.get("lkp_lat"), rec.get("lkp_lon")
        if w_lat is not None and w_lon is not None and l_lat is not None and l_lon is not None:
            dist_m = haversine_distance_m(float(l_lat), float(l_lon), float(w_lat), float(w_lon))
            if dist_m < 100.0:
                rec["lkp_lat"] = None
                rec["lkp_lon"] = None
                cleared_identical_lkp += 1

        # 3. Non-leaky engineered features
        rec["era"] = classify_era(rec.get("loss_year"))
        rec["is_weather_loss"] = rec.get("cause_of_loss") in {"hurricane", "storm_gale"}
        rec["is_total_loss"] = not bool(rec.get("is_censored_survival"))
        rec["has_wreck_coords"] = w_lat is not None and w_lon is not None

        # 4. Join real ETOPO1 bathymetry + real NOAA IBTrACS storm exposure on geocoded wrecks
        if w_lat is not None and w_lon is not None:
            bathy_feats = sample_bathymetry_features(bathy_grid, float(w_lat), float(w_lon))
            rec.update(bathy_feats)

            archival_depth = rec.get("water_depth_m")
            if archival_depth is not None:
                rec["effective_depth_m"] = float(archival_depth)
                rec["depth_source"] = "archival"
            else:
                rec["effective_depth_m"] = bathy_feats["etopo_depth_m"]
                rec["depth_source"] = "etopo1"

            storm_feats = summarize_site_cyclone_exposure(
                tracks_df=tracks_df,
                lat=float(w_lat),
                lon=float(w_lon),
                radius_km=150.0,
                loss_year=rec.get("loss_year"),
                loss_year_radius_km=250.0,
            )
            rec.update(storm_feats)
        else:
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

        polished.append(rec)

    assign_stratified_partitions(polished, train_ratio=0.75, seed=42)

    # Export clean_shipwrecks.jsonl, .csv, .geojson
    out_dir.mkdir(parents=True, exist_ok=True)
    out_jsonl = out_dir / "clean_shipwrecks.jsonl"
    out_csv = out_dir / "clean_shipwrecks.csv"
    out_geojson = out_dir / "clean_shipwrecks.geojson"
    out_ts_csv = out_dir / "ibtracs_caribbean_monthly.csv"
    out_summary = out_dir / "dataset_enrichment_summary.md"

    with out_jsonl.open("w", encoding="utf-8") as f:
        for rec in polished:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    df = pd.DataFrame(polished)
    df.to_csv(out_csv, index=False)

    features = []
    for rec in polished:
        if rec.get("wreck_lat") is not None and rec.get("wreck_lon") is not None:
            props = {k: v for k, v in rec.items() if k not in ("wreck_lat", "wreck_lon")}
            features.append({
                "type": "Feature",
                "geometry": {
                    "type": "Point",
                    "coordinates": [rec["wreck_lon"], rec["wreck_lat"]],
                },
                "properties": props,
            })
    out_geojson.write_text(
        json.dumps({"type": "FeatureCollection", "features": features}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    # Export monthly IBTrACS time series (1851..2026)
    monthly_ts = build_monthly_storm_timeseries(tracks_df)
    monthly_ts.to_csv(out_ts_csv, index=False)

    # Summary statistics
    total = len(polished)
    spatial = len(features)
    depth_total = int(df["effective_depth_m"].notna().sum())
    depth_arch = int((df["depth_source"] == "archival").sum())
    depth_etopo = int((df["depth_source"] == "etopo1").sum())
    ly_matched = int(df["loss_year_nearest_storm"].notna().sum())
    nat_counts = Counter(df["nationality_group"])
    era_counts = Counter(df["era"])

    lines = [
        "# Enriched Maritime Casualty Dataset Summary",
        "",
        f"- **Final Polished Shipwreck Records:** {total} (dropped {dropped_outliers} non-vessel outliers)",
        f"- **Identical `lkp == wreck` Copies Cleared:** {cleared_identical_lkp}",
        f"- **Geocoded Spatial Wrecks (with ETOPO1 + IBTrACS):** {spatial}",
        f"- **Records with Real Water Depth (`effective_depth_m`):** {depth_total} ({depth_arch} archival + {depth_etopo} ETOPO1)",
        f"- **Geocoded Wrecks Matched to a Same-Year IBTrACS Storm (<= 250 km, 1851+):** {ly_matched}",
        f"- **IBTrACS Monthly Time-Series Rows:** {len(monthly_ts)} ({monthly_ts['year_month'].iloc[0]} to {monthly_ts['year_month'].iloc[-1]})",
        "",
        "## Generated Artifacts",
        f"- `{out_csv}` — Primary tabular ML dataset ({total} rows × {len(df.columns)} columns)",
        f"- `{out_jsonl}` — Line-delimited JSON with full provenance",
        f"- `{out_geojson}` — Spatial GeoJSON ({spatial} verified wrecks with bathymetry & storm exposure)",
        f"- `{out_ts_csv}` — Monthly Caribbean/W-Atlantic cyclone time series",
        "",
        "## Era Distribution",
    ]
    for k, v in era_counts.most_common():
        lines.append(f"- `{k}`: {v}")
    lines.append("")
    lines.append("## Canonical Nationality Groups")
    for k, v in nat_counts.most_common():
        lines.append(f"- `{k}`: {v}")

    out_summary.write_text("\n".join(lines) + "\n", encoding="utf-8")

    return {
        "total": total,
        "dropped_outliers": dropped_outliers,
        "cleared_identical_lkp": cleared_identical_lkp,
        "spatial": spatial,
        "depth_total": depth_total,
        "depth_archival": depth_arch,
        "depth_etopo1": depth_etopo,
        "loss_year_storm_matches": ly_matched,
        "monthly_ts_rows": len(monthly_ts),
        "columns": len(df.columns),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Polish cleaned shipwrecks and join ETOPO1 + IBTrACS data.")
    parser.add_argument("--input", default="data/processed/cleaned_shipwrecks.jsonl")
    parser.add_argument("--etopo", default=DEFAULT_ETOPO_PATH)
    parser.add_argument("--ibtracs", default=DEFAULT_IBTRACS_PATH)
    parser.add_argument("--out-dir", default="data/processed")
    args = parser.parse_args()

    stats = build_enriched_dataset(
        input_jsonl=Path(args.input),
        etopo_nc=Path(args.etopo),
        ibtracs_csv=Path(args.ibtracs),
        out_dir=Path(args.out_dir),
    )
    print("\n=== Enrichment Complete ===")
    for k, v in stats.items():
        print(f"  {k}: {v}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
