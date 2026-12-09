#!/usr/bin/env python3
"""Fetch public Caribbean / Western Atlantic shipwreck records from 4 authoritative external sources:

  1. NOAA AWOIS (Automated Wreck and Obstruction Information System) via ArcGIS REST
  2. NOAA ENC Direct (Live S-57 Electronic Navigational Chart Wreck_point layers)
  3. Wikidata SPARQL (Structured Caribbean/W-Atlantic shipwrecks + exact Wikipedia P625 backfill)
  4. OpenStreetMap Overpass (Basin-wide Caribbean/W-Atlantic seamark:type=wreck & historic=wreck)

Saves raw JSON snapshots under data/raw/external/ for reproducible offline merging.
"""

import argparse
import json
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Optional
import urllib.parse
import urllib.request

CARIBBEAN_BBOX = (-98.0, 9.0, -55.0, 35.0)  # (xmin, ymin, xmax, ymax)

NOAA_AWOIS_URL = (
    "https://services5.arcgis.com/HDRa0B57OVrv2E1q/arcgis/rest/services/"
    "Wrecks_and_Obstructions/FeatureServer/0/query"
)

NOAA_ENC_LAYERS = [
    ("harbour", "https://encdirect.noaa.gov/arcgis/rest/services/encdirect/enc_harbour/MapServer/36/query"),
    ("approach", "https://encdirect.noaa.gov/arcgis/rest/services/encdirect/enc_approach/MapServer/39/query"),
    ("coastal", "https://encdirect.noaa.gov/arcgis/rest/services/encdirect/enc_coastal/MapServer/33/query"),
    ("general", "https://encdirect.noaa.gov/arcgis/rest/services/encdirect/enc_general/MapServer/29/query"),
]

WIKIDATA_SPARQL_URL = "https://query.wikidata.org/sparql"

# Split into 2 fast Blazegraph-friendly SPARQL queries (avoids slow 3-way UNION + FILTER NOT EXISTS):
# 1) Explicit shipwrecks (Q852190) or shipwreck events (P793=Q906512)
WIKIDATA_SHIPWRECK_QUERY = """
SELECT DISTINCT ?item ?itemLabel ?coord ?date ?dissolved ?countryLabel ?classLabel ?article WHERE {
  { ?item wdt:P31/wdt:P279* wd:Q852190 . }
  UNION
  { ?item wdt:P793 wd:Q906512 . }
  ?item wdt:P625 ?coord .
  BIND(geof:latitude(?coord) AS ?lat)
  BIND(geof:longitude(?coord) AS ?lon)
  FILTER(?lat >= 9 && ?lat <= 35 && ?lon >= -98 && ?lon <= -55)
  OPTIONAL { ?item wdt:P585 ?date . }
  OPTIONAL { ?item wdt:P576 ?dissolved . }
  OPTIONAL { ?item wdt:P17 ?country . }
  OPTIONAL { ?item wdt:P31 ?class . }
  OPTIONAL {
    ?article schema:about ?item ;
             schema:isPartOf <https://en.wikipedia.org/> .
  }
  SERVICE wikibase:label { bd:serviceParam wikibase:language "en,es,fr". }
}
"""

# 2) Ships (Q11446) with P625 coordinates inside the Caribbean/W-Atlantic box (museum ships filtered in Python via classLabel)
WIKIDATA_SHIPS_WITH_COORDS_QUERY = """
SELECT DISTINCT ?item ?itemLabel ?coord ?date ?dissolved ?countryLabel ?classLabel ?article WHERE {
  ?item wdt:P31/wdt:P279* wd:Q11446 .
  ?item wdt:P625 ?coord .
  BIND(geof:latitude(?coord) AS ?lat)
  BIND(geof:longitude(?coord) AS ?lon)
  FILTER(?lat >= 9 && ?lat <= 35 && ?lon >= -98 && ?lon <= -55)
  OPTIONAL { ?item wdt:P585 ?date . }
  OPTIONAL { ?item wdt:P576 ?dissolved . }
  OPTIONAL { ?item wdt:P17 ?country . }
  OPTIONAL { ?item wdt:P31 ?class . }
  OPTIONAL {
    ?article schema:about ?item ;
             schema:isPartOf <https://en.wikipedia.org/> .
  }
  SERVICE wikibase:label { bd:serviceParam wikibase:language "en,es,fr". }
}
"""

OSM_OVERPASS_URLS = [
    "https://overpass-api.de/api/interpreter",
    "https://overpass.kumi.systems/api/interpreter",
    "https://maps.mail.ru/osm/tools/overpass/api/interpreter",
]
OSM_WRECK_QUERY = (
    "[out:json][timeout:60];"
    "("
    'node["seamark:type"="wreck"](9,-98,35,-55);'
    'node["historic"="wreck"](9,-98,35,-55);'
    'way["seamark:type"="wreck"](9,-98,35,-55);'
    'way["historic"="wreck"](9,-98,35,-55);'
    ");"
    "out center tags;"
)


def _http_json(
    url: str,
    data: Optional[bytes] = None,
    headers: Dict[str, str] | None = None,
    timeout: float = 45.0,
    retries: int = 3,
) -> Dict[str, Any]:
    req_headers = {"User-Agent": "StochasticMarineDrift/0.1 (research)"}
    if headers:
        req_headers.update(headers)
    for attempt in range(retries):
        req = urllib.request.Request(url, data=data, headers=req_headers)
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except Exception as exc:
            if attempt == retries - 1:
                raise RuntimeError(f"HTTP JSON request failed for {url[:120]}: {exc}") from exc
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError("Unreachable")


def fetch_arcgis_paginated(
    query_url: str,
    bbox: tuple[float, float, float, float] = CARIBBEAN_BBOX,
    out_fields: str = "*",
    page_size: int = 1000,
) -> List[Dict[str, Any]]:
    """Paginate through an ArcGIS REST FeatureServer/MapServer query using resultOffset."""
    xmin, ymin, xmax, ymax = bbox
    all_features: List[Dict[str, Any]] = []
    offset = 0

    while True:
        params = {
            "where": "1=1",
            "geometry": f"{xmin},{ymin},{xmax},{ymax}",
            "geometryType": "esriGeometryEnvelope",
            "inSR": "4326",
            "spatialRel": "esriSpatialRelIntersects",
            "outFields": out_fields,
            "outSR": "4326",
            "resultOffset": str(offset),
            "resultRecordCount": str(page_size),
            "f": "json",
        }
        url = f"{query_url}?{urllib.parse.urlencode(params)}"
        data = _http_json(url)
        feats = data.get("features", [])
        if not feats:
            break
        all_features.extend(feats)
        offset += len(feats)
        # Stop if server didn't indicate more pages and returned fewer than page_size
        if not data.get("exceededTransferLimit") and len(feats) < page_size:
            break

    return all_features


def fetch_noaa_awois(out_path: Path) -> int:
    """Download all NOAA AWOIS wrecks & obstructions inside the Caribbean/W-Atlantic box."""
    print("Fetching NOAA AWOIS records ...")
    feats = fetch_arcgis_paginated(NOAA_AWOIS_URL, page_size=1000)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(feats, ensure_ascii=False), encoding="utf-8")
    print(f"  Saved {len(feats):,} NOAA AWOIS raw records -> {out_path}")
    return len(feats)


def fetch_noaa_enc(out_path: Path) -> int:
    """Download live NOAA ENC Direct Wreck_point records across chart scales."""
    print("Fetching NOAA ENC Direct live chart wrecks ...")
    all_rows: List[Dict[str, Any]] = []
    enc_fields = "OBJNAM,CATWRK,VALSOU,WATLEV,INFORM,SORDAT,SORIND,QUASOU,TECSOU,DSNM"
    for scale_name, url in NOAA_ENC_LAYERS:
        feats = fetch_arcgis_paginated(url, out_fields=enc_fields, page_size=1000)
        for f in feats:
            f["chart_scale"] = scale_name
        all_rows.extend(feats)
        print(f"  ENC {scale_name:8s}: {len(feats):,} points")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(all_rows, ensure_ascii=False), encoding="utf-8")
    print(f"  Saved {len(all_rows):,} NOAA ENC raw wreck points -> {out_path}")
    return len(all_rows)


def fetch_wikidata(out_path: Path) -> int:
    """Download structured Caribbean/W-Atlantic shipwrecks from Wikidata SPARQL (2 fast queries)."""
    print("Fetching Wikidata structured shipwrecks ...")
    all_bindings: List[Dict[str, Any]] = []
    for tag, sparql in (
        ("shipwreck", WIKIDATA_SHIPWRECK_QUERY),
        ("ship_with_coord", WIKIDATA_SHIPS_WITH_COORDS_QUERY),
    ):
        payload = urllib.parse.urlencode({"query": sparql}).encode("utf-8")
        data = _http_json(
            WIKIDATA_SPARQL_URL,
            data=payload,
            headers={
                "Accept": "application/sparql-results+json",
                "Content-Type": "application/x-www-form-urlencoded",
            },
            timeout=45.0,
        )
        rows = data.get("results", {}).get("bindings", [])
        for r in rows:
            r["_query_tag"] = tag
        all_bindings.extend(rows)
        print(f"  Wikidata {tag:15s}: {len(rows):,} bindings")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(all_bindings, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"  Saved {len(all_bindings):,} Wikidata SPARQL bindings -> {out_path}")
    return len(all_bindings)


def fetch_wikidata_wiki_backfill(wiki_jsonl: Path, out_path: Path) -> int:
    """Query Wikidata P625 coordinates by exact English Wikipedia article URL for non-geocoded records."""
    if not wiki_jsonl.exists():
        print(f"  Skipping Wikidata backfill: {wiki_jsonl} not found.")
        return 0
    rows = [json.loads(line) for line in wiki_jsonl.read_text(encoding="utf-8").splitlines() if line.strip()]
    missing = [r for r in rows if r.get("wreck_lat") is None]
    print(f"Fetching Wikidata P625 backfill for {len(missing)} non-geocoded Wikipedia titles ...")
    all_bindings: List[Dict[str, Any]] = []
    for i in range(0, len(missing), 100):
        batch = missing[i : i + 100]
        urls = []
        for r in batch:
            slug = urllib.parse.quote(r["title"].replace(" ", "_"), safe="/:@!$&'()*+,;=-._~")
            urls.append(f"<https://en.wikipedia.org/wiki/{slug}>")
        query = (
            "SELECT ?article ?item ?coord ?date ?dissolved WHERE {\n"
            f"  VALUES ?article {{ {' '.join(urls)} }}\n"
            "  ?article schema:about ?item .\n"
            "  ?item wdt:P625 ?coord .\n"
            "  OPTIONAL { ?item wdt:P585 ?date . }\n"
            "  OPTIONAL { ?item wdt:P576 ?dissolved . }\n"
            "}"
        )
        payload = urllib.parse.urlencode({"query": query}).encode("utf-8")
        data = _http_json(
            WIKIDATA_SPARQL_URL,
            data=payload,
            headers={
                "Accept": "application/sparql-results+json",
                "Content-Type": "application/x-www-form-urlencoded",
            },
            timeout=45.0,
        )
        all_bindings.extend(data.get("results", {}).get("bindings", []))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(all_bindings, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"  Saved {len(all_bindings):,} Wikidata backfill bindings -> {out_path}")
    return len(all_bindings)


def fetch_osm_wrecks(out_path: Path) -> int:
    """Download Caribbean/W-Atlantic shipwrecks from OpenStreetMap Overpass API with mirror fallback."""
    print("Fetching OpenStreetMap Overpass Caribbean/W-Atlantic wrecks ...")
    payload = urllib.parse.urlencode({"data": OSM_WRECK_QUERY}).encode("utf-8")
    last_exc: Optional[Exception] = None
    data: Optional[Dict[str, Any]] = None
    for url in OSM_OVERPASS_URLS:
        try:
            data = _http_json(
                url,
                data=payload,
                headers={"Content-Type": "application/x-www-form-urlencoded"},
                timeout=75.0,
                retries=2,
            )
            print(f"  Succeeded via {url}")
            break
        except Exception as exc:
            print(f"  Mirror failed ({url}): {exc}")
            last_exc = exc
    if data is None:
        raise RuntimeError(f"All OSM Overpass mirrors failed: {last_exc}")
    elements = data.get("elements", [])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(elements, ensure_ascii=False), encoding="utf-8")
    print(f"  Saved {len(elements):,} OSM Overpass wreck elements -> {out_path}")
    return len(elements)


def main() -> int:
    parser = argparse.ArgumentParser(description="Fetch external NOAA AWOIS, NOAA ENC, Wikidata, and OSM wrecks.")
    parser.add_argument("--out-dir", default="data/raw/external")
    parser.add_argument("--wiki-input", default="data/processed/cleaned_shipwrecks.jsonl")
    parser.add_argument(
        "--sources",
        nargs="+",
        choices=["awois", "enc", "wikidata", "wikidata_backfill", "osm"],
        default=["awois", "enc", "wikidata", "wikidata_backfill", "osm"],
    )
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    selected = set(args.sources)
    if "awois" in selected:
        fetch_noaa_awois(out_dir / "noaa_awois_caribbean.json")
    if "enc" in selected:
        fetch_noaa_enc(out_dir / "noaa_enc_wrecks_caribbean.json")
    if "wikidata" in selected:
        fetch_wikidata(out_dir / "wikidata_caribbean_shipwrecks.json")
    if "wikidata_backfill" in selected:
        fetch_wikidata_wiki_backfill(Path(args.wiki_input), out_dir / "wikidata_wiki_backfill.json")
    if "osm" in selected:
        fetch_osm_wrecks(out_dir / "osm_wrecks_caribbean.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
