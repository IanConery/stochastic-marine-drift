#!/usr/bin/env python3
"""Automated QA verifier for cleaned maritime casualty corpora produced by open-weight models.

Validates JSONL schema compliance, enum values, coordinate bounds, anti-hallucination
evidence quotes, and checks for leaked non-shipwreck noise (towns, films, active ships, etc.).
"""

import argparse
from collections import Counter
import json
from pathlib import Path
import re
import sys
from typing import Any, Dict, List

ALLOWED_FATES = {
    "foundered_deep",
    "grounded_reef",
    "beached_intentional",
    "survived_damaged",
    "combat_sunk",
    "fire_explosion",
    "submerged_port",
}

ALLOWED_ARCHETYPES = {
    "1_mast_fore_aft",
    "2_mast_fore_aft",
    "2_mast_square",
    "3_mast_square",
    "modern_unmasted",
}

ALLOWED_RIGS = {"square", "fore_and_aft", "unmasted_power"}

ALLOWED_EXPOSURES = {
    "sheltered_deep",
    "sheltered_topographic",
    "exposed_high_energy",
    "unknown",
}

ALLOWED_CAUSES = {
    "hurricane",
    "storm_gale",
    "reef_navigation",
    "combat",
    "fire_explosion",
    "collision",
    "earthquake_tsunami",
    "scuttled",
    "unknown",
    None,
}

SUSPECT_TITLE_PATTERNS = [
    re.compile(r"^\d{4}$"),
    re.compile(r"-class\s+", re.IGNORECASE),
    re.compile(
        r"\b(shooting|bridge collapse|hurricane season|in piracy|in spain|in archaeology|"
        r"in panama|meters down|of the seas|state park|municipality|province|music|"
        r"boeing \d+|airways|b-47|adventure landing|disney fantasy|carnival pride)\b",
        re.IGNORECASE,
    ),
]

NON_MARITIME_INFOBOXES = [
    "{{infobox settlement",
    "{{infobox film",
    "{{infobox television",
    "{{infobox book",
    "{{infobox album",
    "{{infobox bridge",
    "{{infobox aircraft",
    "{{infobox person",
    "{{infobox church",
    "{{infobox school",
]

MIN_LAT, MAX_LAT = 9.0, 35.0
MIN_LON, MAX_LON = -98.0, -55.0


def validate_record(rec: Dict[str, Any], idx: int) -> List[str]:
    """Return a list of schema/integrity errors for a single cleaned JSONL record."""
    errors: List[str] = []
    title = rec.get("title", f"<row {idx}>")

    if not rec.get("title") or not isinstance(rec["title"], str):
        errors.append(f"Row {idx}: missing or invalid 'title'")

    if rec.get("is_valid_maritime_casualty") is not True:
        errors.append(f"Row {idx} ({title}): 'is_valid_maritime_casualty' must be true in cleaned output")

    fate = rec.get("casualty_fate")
    if fate not in ALLOWED_FATES:
        errors.append(f"Row {idx} ({title}): invalid casualty_fate={fate!r}")

    censored = rec.get("is_censored_survival")
    expected_censored = fate in {"beached_intentional", "survived_damaged"}
    if not isinstance(censored, bool) or censored != expected_censored:
        errors.append(
            f"Row {idx} ({title}): is_censored_survival={censored!r} inconsistent with fate={fate!r}"
        )

    if rec.get("macro_archetype") not in ALLOWED_ARCHETYPES:
        errors.append(f"Row {idx} ({title}): invalid macro_archetype={rec.get('macro_archetype')!r}")

    if rec.get("rig_type") not in ALLOWED_RIGS:
        errors.append(f"Row {idx} ({title}): invalid rig_type={rec.get('rig_type')!r}")

    if rec.get("taphonomic_exposure") not in ALLOWED_EXPOSURES:
        errors.append(
            f"Row {idx} ({title}): invalid taphonomic_exposure={rec.get('taphonomic_exposure')!r}"
        )

    if rec.get("cause_of_loss") not in ALLOWED_CAUSES:
        errors.append(f"Row {idx} ({title}): invalid cause_of_loss={rec.get('cause_of_loss')!r}")

    quote = rec.get("evidence_quote")
    if not isinstance(quote, str) or len(quote.strip()) < 10:
        errors.append(f"Row {idx} ({title}): missing or too-short evidence_quote")

    # Coordinate validation
    for lat_key, lon_key in [("wreck_lat", "wreck_lon"), ("lkp_lat", "lkp_lon")]:
        lat, lon = rec.get(lat_key), rec.get(lon_key)
        if (lat is None) != (lon is None):
            errors.append(f"Row {idx} ({title}): incomplete coordinate pair ({lat_key}={lat}, {lon_key}={lon})")
        elif lat is not None and lon is not None:
            if not (MIN_LAT <= float(lat) <= MAX_LAT and MIN_LON <= float(lon) <= MAX_LON):
                errors.append(
                    f"Row {idx} ({title}): {lat_key}/{lon_key}=({lat}, {lon}) outside target Caribbean/W-Atlantic box"
                )

    # Numeric sanity checks
    year = rec.get("loss_year")
    if year is not None and not (1492 <= int(year) <= 2026):
        errors.append(f"Row {idx} ({title}): implausible loss_year={year}")

    depth = rec.get("water_depth_m")
    if depth is not None and not (0.0 < float(depth) <= 9000.0):
        errors.append(f"Row {idx} ({title}): implausible water_depth_m={depth}")

    tonnage = rec.get("tonnage")
    if tonnage is not None and float(tonnage) <= 0.0:
        errors.append(f"Row {idx} ({title}): non-positive tonnage={tonnage}")

    # Suspect title leakage check
    for pat in SUSPECT_TITLE_PATTERNS:
        if pat.search(str(title)):
            errors.append(f"Row {idx} ({title}): matches suspect non-casualty title pattern {pat.pattern!r}")
            break

    # Cross-check cached article file if present
    local_path = rec.get("local_path")
    if local_path and Path(local_path).exists():
        try:
            article = json.loads(Path(local_path).read_text(encoding="utf-8"))
            raw_head = (article.get("full_text") or "")[:5000].lower()
            has_ship_ib = any(ib in raw_head for ib in ("{{infobox ship", "{{infobox shipwreck", "{{infobox watercraft"))
            if not has_ship_ib and any(ib in raw_head for ib in NON_MARITIME_INFOBOXES):
                errors.append(f"Row {idx} ({title}): source article has non-maritime infobox")
        except Exception as exc:
            errors.append(f"Row {idx} ({title}): could not read local_path {local_path}: {exc}")

    return errors


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify cleaned maritime casualty corpus quality.")
    parser.add_argument("--jsonl", required=True, help="Path to cleaned_shipwrecks.jsonl")
    parser.add_argument("--geojson", default=None, help="Optional path to cleaned_shipwrecks.geojson")
    parser.add_argument("--rejected", default=None, help="Optional path to rejected_records.jsonl")
    parser.add_argument("--max-errors-shown", type=int, default=25, help="Maximum error lines to print")
    args = parser.parse_args()

    jsonl_path = Path(args.jsonl)
    if not jsonl_path.exists():
        print(f"ERROR: JSONL file not found: {jsonl_path}", file=sys.stderr)
        return 2

    records: List[Dict[str, Any]] = []
    errors: List[str] = []
    seen_titles: set[str] = set()

    with jsonl_path.open("r", encoding="utf-8") as f:
        for idx, raw_line in enumerate(f, start=1):
            stripped = raw_line.strip()
            if not stripped:
                continue
            try:
                rec = json.loads(stripped)
            except json.JSONDecodeError as exc:
                errors.append(f"Row {idx}: invalid JSON ({exc})")
                continue

            title = rec.get("title")
            if title in seen_titles:
                errors.append(f"Row {idx} ({title}): duplicate title")
            elif title:
                seen_titles.add(title)

            errors.extend(validate_record(rec, idx))
            records.append(rec)

    if args.geojson:
        gj_path = Path(args.geojson)
        if not gj_path.exists():
            errors.append(f"GeoJSON file not found: {gj_path}")
        else:
            gj = json.loads(gj_path.read_text(encoding="utf-8"))
            if gj.get("type") != "FeatureCollection":
                errors.append("GeoJSON root 'type' must be 'FeatureCollection'")
            expected_spatial = sum(
                1 for r in records if r.get("wreck_lat") is not None and r.get("wreck_lon") is not None
            )
            actual_spatial = len(gj.get("features", []))
            if actual_spatial != expected_spatial:
                errors.append(
                    f"GeoJSON feature count ({actual_spatial}) != JSONL spatial wreck count ({expected_spatial})"
                )

    rejected_count = 0
    if args.rejected and Path(args.rejected).exists():
        with Path(args.rejected).open("r", encoding="utf-8") as f:
            rejected_count = sum(1 for line in f if line.strip())

    # Print summary report
    total = len(records)
    spatial = sum(1 for r in records if r.get("wreck_lat") is not None and r.get("wreck_lon") is not None)
    paired_lkp = sum(
        1
        for r in records
        if r.get("wreck_lat") is not None and r.get("lkp_lat") is not None
    )
    with_depth = sum(1 for r in records if r.get("water_depth_m") is not None)
    with_tonnage = sum(1 for r in records if r.get("tonnage") is not None)
    with_guns = sum(1 for r in records if r.get("armament_guns") is not None)
    fates = Counter(r.get("casualty_fate") for r in records)
    archetypes = Counter(r.get("macro_archetype") for r in records)
    partitions = Counter(r.get("partition") for r in records)

    print("=== Cleaned Corpus Verification Summary ===")
    print(f"Kept records:            {total}")
    if rejected_count:
        print(f"Rejected records logged: {rejected_count}")
    print(f"Verified wreck coords:   {spatial} ({(spatial / total * 100):.1f}%)" if total else "Verified wreck coords:   0")
    print(f"Paired LKP + wreck:      {paired_lkp}")
    print(f"With water_depth_m:      {with_depth}")
    print(f"With tonnage:            {with_tonnage}")
    print(f"With armament_guns:      {with_guns}")
    print(f"Fates:                   {dict(fates)}")
    print(f"Archetypes:              {dict(archetypes)}")
    print(f"Partitions:              {dict(partitions)}")
    print(f"Validation errors:       {len(errors)}")

    if errors:
        print("\n--- First Validation Errors ---")
        for err in errors[: args.max_errors_shown]:
            print(f"  - {err}")
        if len(errors) > args.max_errors_shown:
            print(f"  ... and {len(errors) - args.max_errors_shown} more.")
        return 1

    print("\nPASS: Cleaned corpus passed all schema, bounds, and anti-leakage checks.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
