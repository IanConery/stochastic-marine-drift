#!/usr/bin/env python3
"""Fetch public NOAA ENC S-57 coral/shoal reef polygons and Natural Earth 10m Caribbean barrier reefs."""

import json
from pathlib import Path
import sys
from typing import Any, Dict, List
import urllib.parse
import urllib.request

from shapely.geometry import box, mapping, shape

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.modules.reef_crests import DEFAULT_REEF_CRESTS_PATH

CARIBBEAN_BOX = box(-99.0, 8.0, -54.0, 36.0)
NE_10M_REEFS_URL = "https://raw.githubusercontent.com/nvkelso/natural-earth-vector/master/geojson/ne_10m_reefs.geojson"

ENC_REEF_QUERIES = [
    (
        "noaa_enc_coastal_coral",
        "https://encdirect.noaa.gov/arcgis/rest/services/encdirect/enc_coastal/MapServer/144/query",
        "natsur LIKE '%coral%'",
        1.8,
    ),
    (
        "noaa_enc_coastal_shoal",
        "https://encdirect.noaa.gov/arcgis/rest/services/encdirect/enc_coastal/MapServer/118/query",
        "valsou <= 6 OR catobs LIKE '%foul%'",
        2.2,
    ),
    (
        "noaa_enc_approach_coral",
        "https://encdirect.noaa.gov/arcgis/rest/services/encdirect/enc_approach/MapServer/205/query",
        "natsur LIKE '%coral%'",
        1.8,
    ),
    (
        "noaa_enc_approach_shoal",
        "https://encdirect.noaa.gov/arcgis/rest/services/encdirect/enc_approach/MapServer/161/query",
        "valsou <= 5.5 OR catobs LIKE '%foul%'",
        2.0,
    ),
]


def _query_arcgis_geojson(url: str, where: str, max_records: int = 1000) -> List[Dict[str, Any]]:
    features: List[Dict[str, Any]] = []
    offset = 0
    while True:
        params = urllib.parse.urlencode({
            "where": where,
            "geometry": "-98,9,-55,35",
            "geometryType": "esriGeometryEnvelope",
            "inSR": "4326",
            "spatialRel": "esriSpatialRelIntersects",
            "outFields": "OBJNAM,NATSUR,CATOBS,VALSOU,WATLEV",
            "outSR": "4326",
            "resultOffset": str(offset),
            "resultRecordCount": str(max_records),
            "f": "geojson",
        })
        req = urllib.request.Request(f"{url}?{params}", headers={"User-Agent": "smd-drift/1.0"})
        with urllib.request.urlopen(req, timeout=30) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        batch = payload.get("features", [])
        if not batch:
            break
        features.extend(batch)
        if len(batch) < max_records:
            break
        offset += len(batch)
    return features


def main() -> int:
    collected: List[Dict[str, Any]] = []

    # 1. Natural Earth 10m Basin-Wide Barrier Reefs (Mesoamerican, Bahamas, Cuba, Virgin Islands)
    print(f"Fetching Natural Earth 10m Reefs: {NE_10M_REEFS_URL}")
    req_ne = urllib.request.Request(NE_10M_REEFS_URL, headers={"User-Agent": "smd-drift/1.0"})
    with urllib.request.urlopen(req_ne, timeout=25) as resp:
        ne_gj = json.loads(resp.read().decode("utf-8"))
    ne_kept = 0
    for feat in ne_gj.get("features", []):
        geom = shape(feat["geometry"])
        if geom.intersects(CARIBBEAN_BOX):
            clipped = geom.intersection(CARIBBEAN_BOX).simplify(0.0004, preserve_topology=True)
            if not clipped.is_empty:
                collected.append({
                    "type": "Feature",
                    "properties": {
                        "source": "natural_earth_10m_reefs",
                        "name": "Caribbean Barrier Reef Crest",
                        "substrate": "coral",
                        "least_depth_m": 1.6,
                    },
                    "geometry": mapping(clipped),
                })
                ne_kept += 1
    print(f"  Kept {ne_kept} Natural Earth 10m barrier-reef crest features")

    # 2. Live NOAA ENC Direct S-57 Coral Seabed & Shallow Foul-Shoal Polygons
    for tag, url, where, default_d in ENC_REEF_QUERIES:
        try:
            feats = _query_arcgis_geojson(url, where)
        except Exception as exc:
            print(f"  Warning: {tag} query failed ({exc}); continuing")
            continue
        kept = 0
        for f in feats:
            g_raw = f.get("geometry")
            if not g_raw:
                continue
            try:
                geom = shape(g_raw).simplify(0.00025, preserve_topology=True)
            except Exception:
                continue
            if geom.is_empty or geom.area > 0.35:
                # Skip broad continental-shelf seabed background polygons (> ~3,500 km^2); keep localized reefs/shoals
                continue
            props = f.get("properties") or {}
            valsou = props.get("VALSOU")
            try:
                least_d = float(valsou) if valsou is not None and str(valsou).strip() != "" else default_d
            except (TypeError, ValueError):
                least_d = default_d
            least_d = max(0.3, min(6.5, least_d))
            collected.append({
                "type": "Feature",
                "properties": {
                    "source": tag,
                    "name": str(props.get("OBJNAM") or ""),
                    "substrate": str(props.get("NATSUR") or props.get("CATOBS") or "coral_shoal"),
                    "least_depth_m": round(least_d, 2),
                },
                "geometry": mapping(geom),
            })
            kept += 1
        print(f"  Fetched {kept:4d} localized reef/shoal polygons from {tag}")

    out_path = REPO_ROOT / DEFAULT_REEF_CRESTS_PATH
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fc = {
        "type": "FeatureCollection",
        "name": "caribbean_reef_crests",
        "description": "Public-domain NOAA ENC S-57 coral/foul-shoal polygons and Natural Earth 10m Caribbean reef crests.",
        "features": collected,
    }
    out_path.write_text(json.dumps(fc, separators=(",", ":")), encoding="utf-8")
    sz_kb = out_path.stat().st_size / 1024.0
    print(f"Saved {len(collected)} coral reef-crest & shoal features -> {out_path} ({sz_kb:.1f} KB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
