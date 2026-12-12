#!/usr/bin/env python3
"""Checkpointed two-track local LLM batch miner for llama-server / OpenAI-compatible endpoints.

Designed for stateless parallel execution against a local ``llama-server`` instance (e.g. Qwen 3.6 27B
with ``-rea off``) while writing exclusively into ``data/processed/llm_miner/`` so concurrent repository
work never collides with active checkpoints.

Tracks:
  1. Track A (``paired``): Mines surveyed found shipwrecks (NOAA AWOIS High/Med Direct hydrographic
     records + located Wikipedia casualties) for verified pre-sinking distress/torpedo/LKP or rapid
     sinking (SPS) coordinates, casualty dates, drift hours, and hull geometry -> outputs validated
     ``PairedFoundWreck`` records to ``data/processed/llm_miner/mined_paired_wrecks.json``.
  2. Track B (``missing``): Mines unlocated Caribbean & Western Atlantic casualties (556 unlocated
     Wikipedia maritime articles + *Archivo General de Indias* colonial losses + optional extra JSONL)
     to identify genuinely unfound historical shipwrecks with actionable search anchors -> auto-stages
     validated ``WreckCaseDossier`` YAML files in ``data/processed/llm_miner/staged_dossiers/``.

Usage:
  # Quick 4-record connectivity & schema check against running llama-server:
  python scripts/run_llm_miner.py --smoke-test

  # Full checkpointed mining run across both tracks (auto-resumes if interrupted):
  python scripts/run_llm_miner.py --base-url http://localhost:8080/v1 --workers 2
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import re
import sys
import threading
import time
from typing import Any, Dict, List, Optional, Set, Tuple

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.mine_paired_wrecks import (  # noqa: E402
    _convert_sounding_to_meters,
    _estimate_vessel_geometry,
    _extract_coords,
)
from scripts.run_local_cleaner import (  # noqa: E402
    LlamaServerClient,
    clean_wikitext,
    extract_infobox_hints,
    load_article_text,
)
from src.ingest.archival_intake import (  # noqa: E402
    _ARCHETYPE_DEFAULTS,
    _auto_fill_environment,
    _scale_dimensions_by_tonnage,
    _slugify,
)
from src.ingest.dossier import (  # noqa: E402
    LKPSpec,
    SourceCitationSpec,
    VesselDimensionsSpec,
    WreckCaseDossier,
    discover_dossiers,
    load_dossier,
    save_dossier,
)
from src.models.inverse_backtracker import load_paired_found_wrecks  # noqa: E402
from src.modules.coastline import CoastlineMask  # noqa: E402
from src.modules.data_loaders import (  # noqa: E402
    DEFAULT_ETOPO_PATH,
    load_etopo_bathymetry,
    resolve_best_bathymetry_path,
    resolve_data_path,
)
from src.modules.gazetteer import geocode_archival_location  # noqa: E402
from src.utils.geo import haversine_distance_m  # noqa: E402

MIN_LAT, MAX_LAT = 8.0, 37.0
MIN_LON, MAX_LON = -99.0, -54.0

DEFAULT_AWOIS_JSON = REPO_ROOT / "data/raw/external/noaa_awois_caribbean.json"
DEFAULT_CLEAN_CSV = REPO_ROOT / "data/processed/clean_shipwrecks.csv"
DEFAULT_AGI_JSON = REPO_ROOT / "data/raw/external/agi_colonial_shipwrecks.json"
DEFAULT_PAIRED_JSON = REPO_ROOT / "data/paired_found_wrecks.json"
DEFAULT_OUTPUT_DIR = REPO_ROOT / "data/processed/llm_miner"

NON_SHIP_TERMS = {
    "OBSTRUCTION",
    "OBSTRUCTIONS",
    "SUBMERGED PILES",
    "PILES",
    "PIPE",
    "PIPES",
    "CRIB",
    "BUOY",
    "ROCK",
    "SHOAL",
    "SPOIL",
    "PLATFORM",
    "WELL",
    "CABLE",
}

NON_SHIP_SUBSTRINGS = (
    "OBSTR",
    "PILE",
    "PIPE",
    "PLATFORM",
    "WELL",
    "ROCK",
    "RUBBLE",
    "AIRCRAFT",
    "PLANE",
    "PONTOON",
    "CAISSON",
    "TARGET",
)

GENERIC_WRECK_NAMES = {
    "",
    "UNKNOWN",
    "WRECK",
    "WRECKS",
    "SUNKEN WRECK",
    "DANGEROUS WRECK",
    "SUBMERGED WRECK",
    "UNIDENTIFIED",
    "UNIDENTIFIED WRECK",
}

UNNAMED_GENERIC_CRAFT_RE = re.compile(
    r"^(?:UNKNOWN|UNIDENTIFIED|UNSPECIFIED|F/V\s*\(UNSPECIFIED\)|SAILBOAT\s*\(UNIDENTIFIED\)"
    r"|\d+\s*(?:FT|FOOT)\s*(?:SHRIMP\s*BOAT|F/V|BOAT|VESSEL)"
    r"|[A-Z]{2}[\s\-]+\d{3,5}[\s\-]+[A-Z]{1,3})\b",
    re.IGNORECASE,
)

# Wikipedia articles lacking {{coord}} templates whose reef/park sites are already surveyed or known to divers
KNOWN_SURVEYED_REEF_SITES = {
    "hms_convert_1794",       # Wreck of the Ten Sail park, East End, Grand Cayman
    "hms_southampton_1812",   # Documented cannon/anchor site on Southampton Reef, Conception Island
    "guerrero_1827",          # Leading candidate sites surveyed by NOAA/NPS in Biscayne/Key Largo
}

TRUNCATED_AWOIS_ARCHIVAL_AUDIT: Dict[int, str] = {
    539: "RESOLVED -> Added to paired_found_wrecks.json (mount_dirfys_1936): NM94/36 & Chart 11536 abandonment fix (33-36-54N, 77-51-43W) vs H-9389 survey (0.45 km offset).",
    2779: "RESOLVED -> Added to paired_found_wrecks.json (carl_o_1982): Untruncated line-1 LNM15/82 casualty fix (18-28-19N, 66-07-55W) vs H10073/83 survey (0.39 km offset).",
    10939: "RESOLVED -> Added to paired_found_wrecks.json (fv_sea_gull_1993): Untruncated line-1 LNM 6/93 USCG sinking fix (28/57/54.0N, 094/39/36.0W) vs L-1250/03 survey (0.51 km offset, 13.7 m depth).",
    10402: "CLOSED (Excluded): USS Indra (ARL-37) deliberately scuttled Aug 1992 as NC Artificial Reef AR-330; truncated DMS equals H10844 resting coordinate.",
    8924: "CLOSED (Survey-only coordinate): Truncated H10560/94 LAT 29/45 equals surveyed resting site (29-45-00.75N, 93-17-40.99W); 1966 NM report had no coordinates.",
    4500: "CLOSED (Survey-only coordinate): Truncated H10005 LAT 30-21-49.62N equals surveyed resting site (NAD27->NAD83 datum shift only).",
    7452: "CLOSED (Survey-only coordinate): Dr. E. Lee Spence / H9865 side-scan sonar discovery of resting site (31-56-38.80N, 80-49-41.90W), not pre-loss LKP.",
    9366: "CLOSED (Chart-scaled resting site): Truncated Chart 11327 coordinate equals resting point (29-29-50N, 94-54-36W) in 2 ft depth.",
    5363: "CLOSED (Chart-scaled PD): 1960 report dragged for and not found; truncated Chart 11317 PD scaling equals resting point.",
    12925: "CLOSED (Survey-only coordinate): Untruncated H10956 coordinate (24-33-54.48N, 81-48-36.54W) equals resting site (0.0 m offset).",
    9789: "CLOSED (Survey-only coordinate): H10506 coordinate (18-19-04.613N, 64-58-10.909W) equals resting site (0.0 m offset).",
    9778: "CLOSED (Survey-only coordinate): H10505 coordinate equals resting site (NAD27->NAD83 datum shift only).",
    9772: "CLOSED (Survey-only coordinate): H10505 coordinate (18-19-50.215N, 64-55-58.570W) equals resting site (0.0 m offset).",
    10546: "OPEN (Sub-110 m minute-rounded nearshore): LNM28/80 24-33-48N, 81-49-[00W] is ~72 m from resting site (24-33-50.10N, 81-48-58.91W).",
    5467: "OPEN (Nearshore bar grounding): LNM47/85 LAT 28-25-54N (~115 m from H-10412 resting site in 1.8 m depth); exact longitude seconds truncated.",
    5844: "OPEN (Jetty stranding): Visible shrimp boat on tip of North Jetty (~40 m from 26-04-03.28N, 97-08-40.89W).",
}


def _normalize_searchability_score(val: Any) -> float:
    """Normalize LLM searchability score onto [0.0, 1.0] if emitted on a 0-10 or 0-100 scale."""
    try:
        s = float(val or 0.0)
    except (TypeError, ValueError):
        return 0.0
    if s > 10.0:
        s /= 100.0
    elif s > 1.0:
        s /= 10.0
    return round(max(0.0, min(1.0, s)), 3)

COORD_HINT_RE = re.compile(r"LAT\.?\s*\d{2}[/\-\s°]\d{1,2}", re.IGNORECASE)

# Detect 254-char dBASE/ArcGIS or mid-token coordinate truncation at the end of a narrative
TRUNC_TAIL_PATTERNS = (
    # Ends with LONG / LON / POS followed by optional partial digits/separators but NO closing W/E
    re.compile(
        r"(?:LAT\.?\s*\d{2}[/\-\s°']+\d{1,2}(?:[/\-\s°'.]+\d{1,2}(?:\.\d+)?)?\s*[NSns]?\s*[,;]?\s*)?"
        r"(?:LONG\.?|LON\.?|LONGITUDE)\s*[:=]?\s*\d{0,3}(?:[/\-\s°'.]+\d{0,2}(?:[/\-\s°'.]+\d{0,2}(?:\.\d*)?)?)?\s*$",
        re.IGNORECASE,
    ),
    # Ends with LAT / LATITUDE / POS followed by partial digits/separators without reaching LONG ... W/E
    re.compile(
        r"\b(?:IN\s+|AT\s+|APPROX\.?\s+|POS\.?\s*|POSITION\s+(?:GIVEN\s+IN\s+)?)?"
        r"(?:LAT\.?|LATITUDE|POS\.?)\s*[:=]?\s*\d{0,2}(?:[/\-\s°'.]+\d{0,2}(?:[/\-\s°'.]+\d{0,2}(?:\.\d*)?)?)?\s*[NSns]?\s*[,;]?\s*$",
        re.IGNORECASE,
    ),
)

CASUALTY_VERB_RE = re.compile(
    r"\b(?:SUNK|SANK|TORPEDOED|LOST|FOUNDERED|CAPSIZED|ABANDONED|STRANDED|BURNED|COLLIDED|MINED|WRECKED)\b",
    re.IGNORECASE,
)

JUNK_REJECTION_KEYWORDS = (
    "artificial reef",
    "fish haven",
    "scuttled",
    "scheduled for demolition",
    "demolition",
    "target hulk",
    "barge",
    "navy tender",
    "buoy tender",
    "dredg",
    "piling",
    "pipeline",
    "refloated",
    "repaired and returned",
    "sold for scrap",
    "broken up",
    "pacific ocean",
    "north sea",
    "mediterranean",
    "indian ocean",
    "english channel",
)


def detect_truncated_coordinate(narrative: str, evidence_quote: Optional[str] = None) -> Optional[str]:
    """Detect whether a coordinate expression is cut off at the end of a truncated narrative/quote.

    NOAA AWOIS ArcGIS exports truncate ``history`` at 254 characters, frequently slicing coordinates
    mid-token (e.g. ``CHARTED IN LAT 33-36-54N, LONG 77-5`` or ``IN LAT. 34/33/43.33N, LONG.``).
    Returns the cleaned truncated tail snippet if detected, else ``None``.
    """
    for text in (narrative, evidence_quote or ""):
        if not text:
            continue
        stripped = text.rstrip()
        if not stripped:
            continue
        tail = re.sub(r"\s+", " ", stripped[-90:]).strip()
        # Only flag narrative tails if near/above ArcGIS 240-char truncation or clearly lacking terminal punctuation
        if text is narrative and len(stripped) < 235 and stripped[-1] in ".!)":
            continue
        for pat in TRUNC_TAIL_PATTERNS:
            if pat.search(tail):
                return tail[-70:]
    return None


# ---------------------------------------------------------------------------
# Strict JSON Schemas & Prompts for Track A (Paired) and Track B (Missing)
# ---------------------------------------------------------------------------

PAIRED_SYSTEM_PROMPT = (
    "You are a maritime hydrographic and forensic casualty analyst. You are given a confirmed "
    "discovered seafloor shipwreck record (whose surveyed seafloor resting coordinates are ALREADY "
    "known) along with its historical narrative.\n\n"
    "Your job is to determine whether the text ALSO documents an independent PRE-SURVEY sinking "
    "report, distress broadcast, U-boat torpedo attack position, or Last Known Position (LKP) at the "
    "time of loss.\n\n"
    "STRICT REJECTION RULES (set is_valid_paired_wreck = false):\n"
    "1. If the vessel was deliberately towed out and scuttled as an artificial reef, fish haven, "
    "target hulk, or war-prize disposal.\n"
    "2. If the only coordinates mentioned in the text are hydrographic survey coordinates, chart "
    "scalings, buoy placements, or wire-drag confirmations of the resting site itself rather than "
    "an initial sinking/distress/casualty report.\n"
    "3. If the object is not a seagoing vessel (e.g., barge without propulsion towed in harbor, "
    "aircraft, dredging pipe, pier pilings).\n"
    "4. NEVER treat Notice to Mariners (NM/LNM) issue numbers or clerical entry stamps (ENT / "
    "UPDATED / BUOY DISCONTINUED) as the casualty date.\n\n"
    "ANCHOR TYPE RULES:\n"
    "- Use anchor_type = 'sps' (Sinking Point / Surface Touchdown) when the reported coordinate "
    "describes where the vessel actually sank, capsized rapidly, blew up, or struck bottom with "
    "negligible post-report surface drift (< 0.5 hours).\n"
    "- Use anchor_type = 'lkp' (Last Known Position) when the reported coordinate is a torpedo hit, "
    "radio SOS, fire/abandonment position, or hurricane distress fix after which the crippled hull "
    "drifted on the surface before sinking.\n"
    "- Convert all Degrees-Minutes-Seconds (DD/MM/SS N, DDD/MM/SS W) carefully to signed decimal "
    "degrees (North positive, West negative).\n\n"
    "Return ONLY raw JSON matching the schema."
)

PAIRED_JSON_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "properties": {
        "is_valid_paired_wreck": {"type": "boolean"},
        "is_scuttled_or_artificial_reef": {"type": "boolean"},
        "rejection_reason": {"type": ["string", "null"]},
        "vessel_name": {"type": ["string", "null"]},
        "loss_year": {"type": ["integer", "null"]},
        "loss_date_iso": {"type": ["string", "null"]},
        "anchor_type": {"type": ["string", "null"], "enum": ["sps", "lkp", None]},
        "reported_lat": {"type": ["number", "null"]},
        "reported_lon": {"type": ["number", "null"]},
        "anchor_source_summary": {"type": ["string", "null"]},
        "drift_hours_stated": {"type": ["number", "null"]},
        "macro_archetype": {
            "type": ["string", "null"],
            "enum": [
                "1_mast_fore_aft",
                "2_mast_fore_aft",
                "2_mast_square",
                "3_mast_square",
                "modern_unmasted",
                None,
            ],
        },
        "hull_material": {"type": ["string", "null"], "enum": ["wood", "iron", "steel", None]},
        "rig_type": {
            "type": ["string", "null"],
            "enum": ["square", "fore_and_aft", "unmasted_power", None],
        },
        "mast_count": {"type": ["integer", "null"]},
        "is_modern": {"type": ["boolean", "null"]},
        "length_m": {"type": ["number", "null"]},
        "beam_m": {"type": ["number", "null"]},
        "draft_m": {"type": ["number", "null"]},
        "tonnage_tonnes": {"type": ["number", "null"]},
        "cause_of_loss": {"type": ["string", "null"]},
        "evidence_quote": {"type": ["string", "null"]},
        "confidence": {"type": "number"},
    },
    "required": [
        "is_valid_paired_wreck",
        "is_scuttled_or_artificial_reef",
        "rejection_reason",
        "vessel_name",
        "loss_year",
        "loss_date_iso",
        "anchor_type",
        "reported_lat",
        "reported_lon",
        "anchor_source_summary",
        "drift_hours_stated",
        "macro_archetype",
        "hull_material",
        "rig_type",
        "mast_count",
        "is_modern",
        "length_m",
        "beam_m",
        "draft_m",
        "tonnage_tonnes",
        "cause_of_loss",
        "evidence_quote",
        "confidence",
    ],
    "additionalProperties": False,
}

MISSING_SYSTEM_PROMPT = (
    "You are a forensic maritime archaeologist identifying UNDISCOVERED / UNFOUND historical "
    "shipwrecks in the Caribbean Sea, Gulf of Mexico, Florida Straits, Bahamas, Bermuda, and "
    "adjacent Western Atlantic (8N-37N, 99W-54W).\n\n"
    "Given an archival or encyclopedia text about a vessel casualty, determine whether the ship is "
    "GENUINELY UNFOUND on the seafloor AND has enough geographical/temporal anchor information to "
    "run a physics-based Lagrangian drift search.\n\n"
    "STRICT REJECTION RULES (set is_genuinely_unfound = false):\n"
    "1. The ship ran aground and was later refloated, repaired, salvaged in place with known modern "
    "coordinates, or broken up/scrapped.\n"
    "2. The wreck site HAS already been discovered, surveyed by divers/ROV, designated an underwater "
    "archaeological park/preserve, or mapped on hydrographic charts.\n"
    "3. The ship survived the storm/battle and returned to port, or sank in a different ocean "
    "(Pacific, North Sea, Mediterranean, Indian Ocean, inland river/lake).\n\n"
    "ACTIONABLE SEARCH ANCHOR RULES (has_actionable_search_anchor = true):\n"
    "- True if the text states either an explicit Last Known Position (lat/lon), OR a specific "
    "named maritime passage/island/cape/shoal/reef where the ship was last seen or struck (e.g., "
    "'Florida Straits off Havana', 'Bahama Channel', 'off Sombrero Key', ' Mona Passage'), along "
    "with at least the loss year.\n"
    "- Convert any stated coordinates to signed decimal degrees (North positive, West negative). "
    "Do NOT invent coordinates if none are stated in the text; leave lkp_lat/lkp_lon null and "
    "populate lkp_place_name so the gazetteer can geocode it.\n\n"
    "Return ONLY raw JSON matching the schema."
)

MISSING_JSON_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "properties": {
        "is_genuinely_unfound": {"type": "boolean"},
        "has_actionable_search_anchor": {"type": "boolean"},
        "rejection_reason": {"type": ["string", "null"]},
        "vessel_name": {"type": ["string", "null"]},
        "nationality": {"type": ["string", "null"]},
        "loss_year": {"type": ["integer", "null"]},
        "loss_month": {"type": ["integer", "null"]},
        "loss_day": {"type": ["integer", "null"]},
        "lkp_lat": {"type": ["number", "null"]},
        "lkp_lon": {"type": ["number", "null"]},
        "lkp_place_name": {"type": ["string", "null"]},
        "lkp_uncertainty_radius_km": {"type": ["number", "null"]},
        "storm_or_hurricane_name": {"type": ["string", "null"]},
        "estimated_wind_kts": {"type": ["number", "null"]},
        "estimated_drift_hours": {"type": ["number", "null"]},
        "macro_archetype": {
            "type": ["string", "null"],
            "enum": [
                "1_mast_fore_aft",
                "2_mast_fore_aft",
                "2_mast_square",
                "3_mast_square",
                "modern_unmasted",
                None,
            ],
        },
        "hull_material": {"type": ["string", "null"], "enum": ["wood", "iron", "steel", None]},
        "rig_type": {
            "type": ["string", "null"],
            "enum": ["square", "fore_and_aft", "unmasted_power", None],
        },
        "mast_count": {"type": ["integer", "null"]},
        "is_modern": {"type": ["boolean", "null"]},
        "length_m": {"type": ["number", "null"]},
        "beam_m": {"type": ["number", "null"]},
        "draft_m": {"type": ["number", "null"]},
        "tonnage_tonnes": {"type": ["number", "null"]},
        "cargo_and_significance": {"type": ["string", "null"]},
        "prior_search_notes": {"type": ["string", "null"]},
        "evidence_quote": {"type": ["string", "null"]},
        "searchability_score": {"type": "number"},
        "confidence": {"type": "number"},
    },
    "required": [
        "is_genuinely_unfound",
        "has_actionable_search_anchor",
        "rejection_reason",
        "vessel_name",
        "nationality",
        "loss_year",
        "loss_month",
        "loss_day",
        "lkp_lat",
        "lkp_lon",
        "lkp_place_name",
        "lkp_uncertainty_radius_km",
        "storm_or_hurricane_name",
        "estimated_wind_kts",
        "estimated_drift_hours",
        "macro_archetype",
        "hull_material",
        "rig_type",
        "mast_count",
        "is_modern",
        "length_m",
        "beam_m",
        "draft_m",
        "tonnage_tonnes",
        "cargo_and_significance",
        "prior_search_notes",
        "evidence_quote",
        "searchability_score",
        "confidence",
    ],
    "additionalProperties": False,
}


# ---------------------------------------------------------------------------
# Candidate Loading & Prompt Builders
# ---------------------------------------------------------------------------

def _existing_paired_keys(paired_json_path: Path = DEFAULT_PAIRED_JSON) -> Tuple[Set[str], List[Tuple[float, float]]]:
    """Return existing wreck_ids/slugs and resting coordinates already in paired_found_wrecks.json."""
    slugs: Set[str] = set()
    coords: List[Tuple[float, float]] = []
    if not paired_json_path.exists():
        return slugs, coords
    for w in load_paired_found_wrecks(paired_json_path):
        slugs.add(w.wreck_id.lower())
        slugs.add(_slugify(w.vessel_name))
        coords.append((w.resting_lat, w.resting_lon))
    return slugs, coords


def _existing_case_names() -> Set[str]:
    """Return normalized vessel names and case IDs already curated in cases/missing and cases/benchmarks."""
    known: Set[str] = set()
    for sub in ("missing", "benchmarks"):
        folder = REPO_ROOT / "cases" / sub
        if not folder.exists():
            continue
        for dp in discover_dossiers(folder):
            try:
                d = load_dossier(dp)
                known.add(d.case_id.lower())
                known.add(_slugify(d.vessel_name))
            except Exception:
                continue
    return known


def collect_paired_candidates(
    awois_path: Path = DEFAULT_AWOIS_JSON,
    clean_csv_path: Path = DEFAULT_CLEAN_CSV,
    paired_json_path: Path = DEFAULT_PAIRED_JSON,
) -> List[Dict[str, Any]]:
    """Collect surveyed AWOIS wrecks and located Wikipedia wrecks not yet in paired_found_wrecks.json."""
    existing_slugs, existing_coords = _existing_paired_keys(paired_json_path)
    candidates: List[Dict[str, Any]] = []

    def _near_existing(lat: float, lon: float, tol_m: float = 180.0) -> bool:
        return any(haversine_distance_m(lat, lon, ela, elo) <= tol_m for ela, elo in existing_coords)

    # 1. Survey-confirmed NOAA AWOIS shipwrecks
    if awois_path.exists():
        raw_awois = json.loads(awois_path.read_text(encoding="utf-8"))
        records = raw_awois if isinstance(raw_awois, list) else raw_awois.get("features", [])
        for rec in records:
            attr = rec.get("attributes", {})
            hist = str(attr.get("history") or "").strip()
            if len(hist) < 90:
                continue
            vterm = str(attr.get("vesselTerm") or "").strip()
            vupper = vterm.upper()
            if vupper in NON_SHIP_TERMS or any(sub in vupper for sub in NON_SHIP_SUBSTRINGS):
                continue
            pos_qu = str(attr.get("positionQu") or "").strip()
            pos_so = str(attr.get("positionSo") or "").strip()
            if not (pos_qu in ("High", "Med", "Medium") and pos_so == "Direct"):
                continue

            has_coord_hint = bool(COORD_HINT_RE.search(hist))
            is_named = vupper not in GENERIC_WRECK_NAMES
            if not (has_coord_hint or is_named):
                continue

            try:
                rest_lat = float(attr.get("latitudeDD"))
                rest_lon = float(attr.get("longitudeD"))
            except (TypeError, ValueError):
                continue
            if not (MIN_LAT <= rest_lat <= MAX_LAT and MIN_LON <= rest_lon <= MAX_LON):
                continue
            if _near_existing(rest_lat, rest_lon):
                continue

            rec_num = attr.get("record") or attr.get("OBJECTID")
            cid = f"awois_{rec_num}"
            if _slugify(vterm) in existing_slugs and is_named:
                continue

            parsed_hints = [
                f"({la:.5f}, {lo:.5f})"
                for la, lo, _, _ in _extract_coords(hist.upper())
            ]
            candidates.append(
                {
                    "candidate_id": cid,
                    "source_type": "noaa_awois",
                    "awois_record": rec_num,
                    "vessel_hint": vterm if is_named else f"AWOIS #{rec_num} Vessel",
                    "year_hint": int(attr["yearSunk"]) if attr.get("yearSunk") and int(attr["yearSunk"]) > 1500 else None,
                    "resting_lat": rest_lat,
                    "resting_lon": rest_lon,
                    "resting_source": f"NOAA AWOIS #{rec_num} Direct Hydrographic Survey ({pos_qu} quality)",
                    "raw_depth": attr.get("depth"),
                    "sounding_type": attr.get("soundingTy"),
                    "coord_hints": parsed_hints,
                    "narrative": hist,
                }
            )

    # 2. Located Wikipedia casualties with full cached article prose
    if clean_csv_path.exists():
        df = pd.read_csv(clean_csv_path)
        loc_df = df[df["has_precise_wreck_coords"].astype(bool)] if "has_precise_wreck_coords" in df.columns else df.dropna(subset=["wreck_lat", "wreck_lon"])
        for _, row in loc_df.iterrows():
            try:
                rest_lat = float(row["wreck_lat"])
                rest_lon = float(row["wreck_lon"])
            except (TypeError, ValueError):
                continue
            if not (MIN_LAT <= rest_lat <= MAX_LAT and MIN_LON <= rest_lon <= MAX_LON):
                continue
            vname = str(row.get("vessel_name") or row.get("title") or "").strip()
            if not vname or _slugify(vname) in existing_slugs or _near_existing(rest_lat, rest_lon):
                continue

            row_dict = row.to_dict()
            raw_text = load_article_text(row_dict)
            if not raw_text or len(raw_text) < 120:
                continue
            cid = f"wiki_paired_{_slugify(str(row.get('title') or vname))}"
            lkp_hint = None
            if pd.notna(row.get("lkp_lat")) and pd.notna(row.get("lkp_lon")):
                lkp_hint = f"({float(row['lkp_lat']):.5f}, {float(row['lkp_lon']):.5f})"
            candidates.append(
                {
                    "candidate_id": cid,
                    "source_type": "wikipedia_located",
                    "vessel_hint": vname,
                    "title": str(row.get("title") or vname),
                    "year_hint": int(row["loss_year"]) if pd.notna(row.get("loss_year")) else None,
                    "resting_lat": rest_lat,
                    "resting_lon": rest_lon,
                    "resting_source": f"Verified Wikipedia / archival wreck site ({row.get('title', vname)})",
                    "raw_depth": row.get("water_depth_m") if pd.notna(row.get("water_depth_m")) else row.get("effective_depth_m"),
                    "sounding_type": "Meters",
                    "coord_hints": [lkp_hint] if lkp_hint else [],
                    "infobox_hints": extract_infobox_hints(raw_text),
                    "narrative": clean_wikitext(raw_text)[:6000],
                    "archetype_hint": row.get("macro_archetype"),
                    "tonnage_hint": float(row["tonnage"]) if pd.notna(row.get("tonnage")) else None,
                    "draft_hint": float(row["draft_m"]) if pd.notna(row.get("draft_m")) else None,
                }
            )

    return candidates


def collect_missing_candidates(
    clean_csv_path: Path = DEFAULT_CLEAN_CSV,
    agi_json_path: Path = DEFAULT_AGI_JSON,
    extra_jsonl_path: Optional[Path] = None,
) -> List[Dict[str, Any]]:
    """Collect unlocated maritime casualties from clean_shipwrecks.csv, AGI index, and optional JSONL."""
    known_cases = _existing_case_names()
    candidates: List[Dict[str, Any]] = []
    seen_ids: Set[str] = set()

    # 1. Unlocated rows from clean_shipwrecks.csv (full cached wikitext in data/raw/articles/)
    if clean_csv_path.exists():
        df = pd.read_csv(clean_csv_path)
        unloc = df[~df["has_precise_wreck_coords"].astype(bool)] if "has_precise_wreck_coords" in df.columns else df[df["wreck_lat"].isna()]
        for _, row in unloc.iterrows():
            if bool(row.get("is_censored_survival", False)):
                continue
            fate = str(row.get("casualty_fate") or "")
            if fate == "survived_damaged":
                continue
            title = str(row.get("title") or "").strip()
            vname = str(row.get("vessel_name") or title).strip()
            slug = _slugify(vname)
            if not slug or slug in known_cases or _slugify(title) in known_cases:
                continue

            cid = f"wiki_missing_{_slugify(title or vname)}"
            if cid in seen_ids:
                continue
            seen_ids.add(cid)

            row_dict = row.to_dict()
            raw_text = load_article_text(row_dict)
            prose = clean_wikitext(raw_text)[:6000] if raw_text else str(row.get("evidence_quote") or "")
            if len(prose) < 60:
                continue
            candidates.append(
                {
                    "candidate_id": cid,
                    "source_type": "wikipedia_unlocated",
                    "title": title,
                    "vessel_hint": vname,
                    "year_hint": int(row["loss_year"]) if pd.notna(row.get("loss_year")) else None,
                    "wiki_url": str(row.get("wiki_url") or ""),
                    "infobox_hints": extract_infobox_hints(raw_text) if raw_text else "None",
                    "lkp_desc_hint": str(row.get("lkp_description") or "") if pd.notna(row.get("lkp_description")) else "",
                    "archetype_hint": str(row.get("macro_archetype") or "") if pd.notna(row.get("macro_archetype")) else "",
                    "tonnage_hint": float(row["tonnage"]) if pd.notna(row.get("tonnage")) else None,
                    "narrative": prose,
                }
            )

    # 2. Archivo General de Indias (AGI) colonial fleet losses marked unfound / unsalvaged in modern era
    if agi_json_path.exists():
        agi_raw = json.loads(agi_json_path.read_text(encoding="utf-8"))
        agi_list = agi_raw.get("records", agi_raw) if isinstance(agi_raw, dict) else agi_raw
        for rec in agi_list:
            vname = str(rec.get("vessel_name") or "").strip()
            slug = _slugify(vname)
            if not slug or slug in known_cases:
                continue
            if rec.get("modern_wreck_found") is True:
                continue
            cid = f"agi_{rec.get('agi_id') or slug}"
            if cid in seen_ids:
                continue
            seen_ids.add(cid)
            candidates.append(
                {
                    "candidate_id": cid,
                    "source_type": "agi_colonial",
                    "title": vname,
                    "vessel_hint": vname,
                    "year_hint": rec.get("year"),
                    "wiki_url": "",
                    "infobox_hints": f"AGI Legajo: {rec.get('agi_legajo', 'Contratacion')}; Fleet: {rec.get('fleet', '')}",
                    "lkp_desc_hint": str(rec.get("lkp_region") or ""),
                    "archetype_hint": "3_mast_square",
                    "tonnage_hint": rec.get("tonnage_toneladas"),
                    "agi_lkp_lat": rec.get("approx_lkp_lat"),
                    "agi_lkp_lon": rec.get("approx_lkp_lon"),
                    "agi_citation": rec.get("agi_legajo"),
                    "narrative": json.dumps(rec, ensure_ascii=False, indent=2),
                }
            )

    # 3. Optional extra JSONL extracts (e.g. fresh local Wikipedia dump slices)
    if extra_jsonl_path and extra_jsonl_path.exists():
        with extra_jsonl_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                rec = json.loads(line)
                title = str(rec.get("title") or "").strip()
                if not title or _slugify(title) in known_cases:
                    continue
                cid = f"extra_{_slugify(title)}"
                if cid in seen_ids:
                    continue
                seen_ids.add(cid)
                raw_text = load_article_text(rec)
                if not raw_text:
                    continue
                candidates.append(
                    {
                        "candidate_id": cid,
                        "source_type": "extra_jsonl",
                        "title": title,
                        "vessel_hint": title,
                        "year_hint": rec.get("year"),
                        "wiki_url": str(rec.get("wiki_url") or ""),
                        "infobox_hints": extract_infobox_hints(raw_text),
                        "lkp_desc_hint": "",
                        "archetype_hint": rec.get("macro_archetype") or "",
                        "tonnage_hint": rec.get("tonnage"),
                        "narrative": clean_wikitext(raw_text)[:6000],
                    }
                )

    return candidates


def build_paired_user_prompt(cand: Dict[str, Any]) -> str:
    """Construct user prompt for Track A (paired wreck extraction)."""
    hints_str = ", ".join(cand.get("coord_hints") or []) or "None pre-parsed"
    info_str = cand.get("infobox_hints") or "N/A"
    return (
        f"Candidate ID: {cand['candidate_id']} ({cand['source_type']})\n"
        f"Vessel Name Hint: {cand.get('vessel_hint')}\n"
        f"Year Hint: {cand.get('year_hint')}\n"
        f"Confirmed Surveyed Seafloor Resting Site: lat={cand['resting_lat']:.6f}, lon={cand['resting_lon']:.6f} "
        f"({cand['resting_source']})\n"
        f"Pre-parsed DMS Coordinate Hints in Text: {hints_str}\n"
        f"Infobox Hints: {info_str}\n"
        f"Narrative Text:\n{cand['narrative']}\n\n"
        "Determine if this narrative documents an independent pre-survey sinking/distress/torpedo/LKP "
        "position for a real seagoing casualty (not a scuttled artificial reef or resurvey-only coordinate). "
        "Return strict JSON."
    )


def build_missing_user_prompt(cand: Dict[str, Any]) -> str:
    """Construct user prompt for Track B (unfound historical shipwreck discovery)."""
    return (
        f"Candidate ID: {cand['candidate_id']} ({cand['source_type']})\n"
        f"Article / Archival Title: {cand.get('title')}\n"
        f"Vessel Name Hint: {cand.get('vessel_hint')}\n"
        f"Loss Year Hint: {cand.get('year_hint')}\n"
        f"Location Hint: {cand.get('lkp_desc_hint') or 'None'}\n"
        f"Infobox / Registry Hints: {cand.get('infobox_hints')}\n"
        f"Archival / Article Text:\n{cand['narrative']}\n\n"
        "Determine if this vessel was lost at sea in the Caribbean / Gulf of Mexico / Bahamas / Bermuda / "
        "Western Atlantic, remains GENUINELY UNFOUND today, and has an actionable LKP coordinate or named "
        "maritime waypoint + loss year. Return strict JSON."
    )


# ---------------------------------------------------------------------------
# Post-LLM Deterministic Physics & Hygiene Validation
# ---------------------------------------------------------------------------

def validate_and_normalize_paired_record(
    cand: Dict[str, Any],
    llm_out: Dict[str, Any],
    coast_mask: Optional[CoastlineMask],
    etopo_grid: Any,
) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    """Apply deterministic coordinate, coastline, depth, and zero-leakage checks to Track A output."""
    if not llm_out.get("is_valid_paired_wreck"):
        return None, llm_out.get("rejection_reason") or "rejected_by_llm"
    if llm_out.get("is_scuttled_or_artificial_reef"):
        return None, "scuttled_or_artificial_reef"
    conf = float(llm_out.get("confidence") or 0.0)
    if conf < 0.70:
        return None, f"low_confidence:{conf:.2f}"

    rep_lat = llm_out.get("reported_lat")
    rep_lon = llm_out.get("reported_lon")
    if rep_lat is None or rep_lon is None:
        return None, "missing_reported_coords"
    try:
        anchor_lat = float(rep_lat)
        anchor_lon = float(rep_lon)
    except (TypeError, ValueError):
        return None, "non_numeric_coords"

    # Guard against positive West longitude oversight
    if anchor_lon > 0 and MIN_LON <= -anchor_lon <= MAX_LON:
        anchor_lon = -anchor_lon

    # Catch coordinates inferred from a 254-char truncated source tail (e.g. 'LONG 77-5' -> -77.0833)
    raw_narr = str(cand.get("narrative") or "")
    trunc_tail = detect_truncated_coordinate(raw_narr, llm_out.get("evidence_quote"))
    if trunc_tail is not None:
        complete_coords = _extract_coords(raw_narr.upper())
        # Keep only complete coordinate matches that are NOT sitting inside the final 35 truncated characters
        safe_cutoff = max(0, len(raw_narr.rstrip()) - 35)
        matches_complete_early_coord = any(
            end_idx <= safe_cutoff and abs(la - anchor_lat) <= 0.025 and abs(lo - anchor_lon) <= 0.025
            for la, lo, _, end_idx in complete_coords
        )
        if not matches_complete_early_coord:
            return None, f"truncated_coordinate_in_source:{trunc_tail}"

    if not (MIN_LAT <= anchor_lat <= MAX_LAT and MIN_LON <= anchor_lon <= MAX_LON):
        return None, f"anchor_out_of_basin:({anchor_lat:.3f},{anchor_lon:.3f})"

    rest_lat = float(cand["resting_lat"])
    rest_lon = float(cand["resting_lon"])
    offset_m = haversine_distance_m(anchor_lat, anchor_lon, rest_lat, rest_lon)
    if offset_m < 110.0:
        return None, f"datum_jitter_or_identical_to_resting_site:{offset_m:.1f}m"
    if offset_m > 180_000.0:
        return None, f"excessive_offset_km:{offset_m / 1000.0:.1f}"

    raw_narrative_upper = str(cand.get("narrative") or "").upper()
    ev_upper = str(llm_out.get("evidence_quote") or "").upper()
    if cand.get("source_type") == "noaa_awois":
        if "ITEM WAS NOT ASSIGNED" in raw_narrative_upper and "VERIFIED" not in raw_narrative_upper:
            return None, "awois_survey_item_not_assigned"
        if "SECOND WRECK IN" in ev_upper or "ANOTHER WRECK IN" in ev_upper:
            return None, "adjacent_second_wreck_coordinate"

    if coast_mask is not None and coast_mask.is_land(anchor_lat, anchor_lon):
        return None, "anchor_on_dry_land"

    year_val = llm_out.get("loss_year") or cand.get("year_hint")
    if year_val is None or not (1500 <= int(year_val) <= 2026):
        return None, f"invalid_loss_year:{year_val}"
    year_int = int(year_val)

    anchor_type = str(llm_out.get("anchor_type") or "sps").lower()
    if anchor_type not in ("sps", "lkp"):
        anchor_type = "sps"

    max_phys_offset_m = 15_000.0 if anchor_type == "sps" else 120_000.0
    if offset_m > max_phys_offset_m:
        return None, f"unphysical_{anchor_type}_offset_km:{offset_m / 1000.0:.1f}"

    # Strictly forbid distance-derived drift hours (zero data leakage)
    if anchor_type == "sps":
        drift_hours = 0.0
    else:
        stated_h = llm_out.get("drift_hours_stated")
        if stated_h is not None and 0.25 <= float(stated_h) <= 168.0:
            drift_hours = round(float(stated_h), 2)
        else:
            drift_hours = 4.0 if year_int >= 1900 else 8.0

    etopo_d = 35.0
    if etopo_grid is not None:
        try:
            sampled = float(etopo_grid.sample_depth_bilinear(rest_lat, rest_lon))
            if sampled > 1.0:
                etopo_d = sampled
        except Exception:
            pass
    water_depth_m = _convert_sounding_to_meters(cand.get("raw_depth"), cand.get("sounding_type"), etopo_d)

    vname = str(llm_out.get("vessel_name") or cand.get("vessel_hint") or cand["candidate_id"]).strip()
    if vname.upper() in GENERIC_WRECK_NAMES or UNNAMED_GENERIC_CRAFT_RE.search(vname):
        return None, f"unnamed_generic_small_craft:{vname}"
    archetype = llm_out.get("macro_archetype") or cand.get("archetype_hint")
    if archetype not in _ARCHETYPE_DEFAULTS:
        archetype = "modern_unmasted" if year_int >= 1905 else "3_mast_square"
    tonnage = llm_out.get("tonnage_tonnes") or cand.get("tonnage_hint")

    # Derive class-aware baseline (trawler/tug/schooner/tanker/freighter) for AWOIS & modern hulls
    if cand.get("source_type") == "noaa_awois" and year_int >= 1890:
        spec = dict(_estimate_vessel_geometry(vname, str(cand.get("narrative") or "")))
        if tonnage is not None and float(tonnage) > 0:
            spec = _scale_dimensions_by_tonnage(spec, float(tonnage))
    else:
        spec = _scale_dimensions_by_tonnage(_ARCHETYPE_DEFAULTS[archetype], tonnage)

    # If explicit length_m is extracted without explicit beam/draft/tonnage, scale proportions coherently
    raw_len = llm_out.get("length_m")
    if raw_len is not None and 6.0 <= float(raw_len) <= 360.0:
        new_len = round(float(raw_len), 2)
        len_ratio = max(0.12, min(3.5, new_len / max(5.0, float(spec["length_m"]))))
        spec["length_m"] = new_len
        if llm_out.get("beam_m") is None:
            spec["beam_m"] = round(max(2.0, float(spec["beam_m"]) * len_ratio), 2)
        if llm_out.get("draft_m") is None and cand.get("draft_hint") is None:
            spec["draft_m"] = round(max(0.6, float(spec["draft_m"]) * (len_ratio ** 0.85)), 2)
        spec["freeboard_m"] = round(max(0.5, float(spec["freeboard_m"]) * (len_ratio ** 0.8)), 2)
        spec["superstructure_or_rig_height_m"] = round(
            max(2.0, float(spec["superstructure_or_rig_height_m"]) * (len_ratio ** 0.75)), 2
        )
        if tonnage is None:
            spec["displacement_tonnes"] = round(max(5.0, float(spec["displacement_tonnes"]) * (len_ratio ** 2.85)), 1)

    for dim_key, min_v, max_v in (
        ("beam_m", 2.0, 65.0),
        ("draft_m", 0.5, 22.0),
    ):
        val = llm_out.get(dim_key) or (cand.get("draft_hint") if dim_key == "draft_m" else None)
        if val is not None and min_v <= float(val) <= max_v:
            spec[dim_key] = round(float(val), 2)

    if llm_out.get("hull_material") in ("wood", "iron", "steel"):
        spec["hull_material"] = llm_out["hull_material"]
    if isinstance(llm_out.get("is_modern"), bool):
        spec["is_modern"] = llm_out["is_modern"]

    # Enforce rig/mast physical consistency (prevents GBNF enum-order 'square' default on unmasted motor ships)
    if archetype == "modern_unmasted" or llm_out.get("mast_count") == 0 or (spec["is_modern"] and not llm_out.get("mast_count")):
        spec["mast_count"] = 0
        spec["rig_type"] = "unmasted_power"
    else:
        if llm_out.get("rig_type") in ("square", "fore_and_aft", "unmasted_power"):
            spec["rig_type"] = llm_out["rig_type"]
        if llm_out.get("mast_count") is not None and 0 <= int(llm_out["mast_count"]) <= 6:
            spec["mast_count"] = int(llm_out["mast_count"])
    wreck_id = f"{_slugify(vname)}_{year_int}"
    loss_iso = llm_out.get("loss_date_iso")
    if loss_iso and not re.match(r"^\d{4}-\d{2}-\d{2}", str(loss_iso)):
        loss_iso = None

    era_group = "modern_20c" if (year_int >= 1900 and spec["is_modern"]) else "historical_pre1900"
    anchor_src = str(llm_out.get("anchor_source_summary") or "LLM-extracted archival casualty report").strip()

    record = {
        "wreck_id": wreck_id,
        "candidate_id": cand["candidate_id"],
        "vessel_name": vname,
        "year": year_int,
        "loss_date_iso": loss_iso,
        "era_group": era_group,
        "anchor_type": anchor_type,
        "anchor_lat": round(anchor_lat, 6),
        "anchor_lon": round(anchor_lon, 6),
        "anchor_source": anchor_src,
        "resting_lat": round(rest_lat, 6),
        "resting_lon": round(rest_lon, 6),
        "resting_source": cand["resting_source"],
        "water_depth_m": water_depth_m,
        "drift_hours_est": drift_hours,
        "length_m": spec["length_m"],
        "beam_m": spec["beam_m"],
        "draft_m": spec["draft_m"],
        "freeboard_m": spec["freeboard_m"],
        "displacement_tonnes": spec["displacement_tonnes"],
        "superstructure_or_rig_height_m": spec["superstructure_or_rig_height_m"],
        "rig_solidity": spec["rig_solidity"],
        "hull_material": spec["hull_material"],
        "is_modern": spec["is_modern"],
        "mast_count": spec["mast_count"],
        "rig_type": spec["rig_type"],
        "benchmark_role": "calibration",
        "llm_confidence": round(conf, 3),
        "offset_km": round(offset_m / 1000.0, 2),
        "evidence_quote": llm_out.get("evidence_quote"),
    }
    return record, None


def build_staged_missing_dossier(
    cand: Dict[str, Any],
    llm_out: Dict[str, Any],
    coast_mask: Optional[CoastlineMask],
) -> Tuple[Optional[WreckCaseDossier], Optional[str]]:
    """Validate Track B output and construct a ready-to-run WreckCaseDossier if actionable."""
    if not llm_out.get("is_genuinely_unfound"):
        return None, llm_out.get("rejection_reason") or "not_unfound"
    if not llm_out.get("has_actionable_search_anchor"):
        return None, "no_actionable_anchor"
    conf = float(llm_out.get("confidence") or 0.0)
    if conf < 0.75:
        return None, f"low_confidence:{conf:.2f}"

    year_val = llm_out.get("loss_year") or cand.get("year_hint")
    if year_val is None or not (1492 <= int(year_val) <= 2026):
        return None, f"invalid_loss_year:{year_val}"
    year_int = int(year_val)

    # Resolve LKP coordinates: explicit text coordinates -> AGI registry -> maritime gazetteer
    lkp_lat = llm_out.get("lkp_lat")
    lkp_lon = llm_out.get("lkp_lon")
    coord_prov = "explicit_text_coords"
    place_name = str(llm_out.get("lkp_place_name") or cand.get("lkp_desc_hint") or "").strip()
    ev_quote = str(llm_out.get("evidence_quote") or "").strip()
    tier = 2
    std_nmi = 8.0

    if lkp_lat is not None and lkp_lon is not None:
        la, lo = float(lkp_lat), float(lkp_lon)
        if lo > 0 and MIN_LON <= -lo <= MAX_LON:
            lo = -lo
        tier = 1 if year_int >= 1910 else 2
        rad_km = float(llm_out["lkp_uncertainty_radius_km"]) if llm_out.get("lkp_uncertainty_radius_km") else (9.0 if year_int >= 1910 else 22.0)
        std_nmi = round(max(2.0, min(30.0, rad_km / 1.852)), 1)
    elif cand.get("agi_lkp_lat") is not None and cand.get("agi_lkp_lon") is not None:
        la, lo = float(cand["agi_lkp_lat"]), float(cand["agi_lkp_lon"])
        coord_prov = "agi_archival_corridor"
        tier = 2
        std_nmi = 14.0
    elif place_name or ev_quote:
        gmatch = geocode_archival_location(place_name or None, ev_quote or None)
        if gmatch is None:
            return None, f"ungeocodable_place:{place_name}"
        la, lo = float(gmatch.lat), float(gmatch.lon)
        tier = min(3, max(2, int(gmatch.epistemic_tier)))
        std_nmi = round(max(3.0, min(28.0, float(gmatch.precision_km) / 1.852)), 1)
        place_name = place_name or gmatch.canonical_name
        coord_prov = f"gazetteer:{gmatch.canonical_name}"
    else:
        return None, "no_resolvable_lkp"

    if not (MIN_LAT <= la <= MAX_LAT and MIN_LON <= lo <= MAX_LON):
        return None, f"lkp_out_of_basin:({la:.3f},{lo:.3f})"
    if coast_mask is not None and coast_mask.is_land(la, lo):
        return None, "lkp_on_dry_land"

    month_val = llm_out.get("loss_month")
    month_int = int(month_val) if month_val and 1 <= int(month_val) <= 12 else 9
    day_val = llm_out.get("loss_day")
    day_int = int(day_val) if day_val and 1 <= int(day_val) <= 31 else 15
    loss_date_iso = f"{year_int:04d}-{month_int:02d}-{day_int:02d}" if month_val else None

    archetype = llm_out.get("macro_archetype") or cand.get("archetype_hint")
    if archetype not in _ARCHETYPE_DEFAULTS:
        archetype = "modern_unmasted" if year_int >= 1905 else "3_mast_square"
    tonnage = llm_out.get("tonnage_tonnes") or cand.get("tonnage_hint")
    spec = _scale_dimensions_by_tonnage(_ARCHETYPE_DEFAULTS[archetype], tonnage)

    raw_len = llm_out.get("length_m")
    if raw_len is not None and 6.0 <= float(raw_len) <= 360.0:
        new_len = round(float(raw_len), 2)
        len_ratio = max(0.12, min(3.5, new_len / max(5.0, float(spec["length_m"]))))
        spec["length_m"] = new_len
        if llm_out.get("beam_m") is None:
            spec["beam_m"] = round(max(2.0, float(spec["beam_m"]) * len_ratio), 2)
        if llm_out.get("draft_m") is None:
            spec["draft_m"] = round(max(0.6, float(spec["draft_m"]) * (len_ratio ** 0.85)), 2)
        spec["freeboard_m"] = round(max(0.5, float(spec["freeboard_m"]) * (len_ratio ** 0.8)), 2)
        spec["superstructure_or_rig_height_m"] = round(
            max(2.0, float(spec["superstructure_or_rig_height_m"]) * (len_ratio ** 0.75)), 2
        )
        if tonnage is None:
            spec["displacement_tonnes"] = round(max(5.0, float(spec["displacement_tonnes"]) * (len_ratio ** 2.85)), 1)

    for dim_key, min_v, max_v in (
        ("beam_m", 2.0, 65.0),
        ("draft_m", 0.5, 22.0),
    ):
        val = llm_out.get(dim_key)
        if val is not None and min_v <= float(val) <= max_v:
            spec[dim_key] = round(float(val), 2)

    if llm_out.get("hull_material") in ("wood", "iron", "steel"):
        spec["hull_material"] = llm_out["hull_material"]
    if isinstance(llm_out.get("is_modern"), bool):
        spec["is_modern"] = llm_out["is_modern"]

    if archetype == "modern_unmasted" or llm_out.get("mast_count") == 0 or (spec["is_modern"] and not llm_out.get("mast_count")):
        spec["mast_count"] = 0
        spec["rig_type"] = "unmasted_power"
    else:
        if llm_out.get("rig_type") in ("square", "fore_and_aft", "unmasted_power"):
            spec["rig_type"] = llm_out["rig_type"]
        if llm_out.get("mast_count") is not None and 0 <= int(llm_out["mast_count"]) <= 6:
            spec["mast_count"] = int(llm_out["mast_count"])

    storm_hint = str(llm_out.get("storm_or_hurricane_name") or "")
    env = _auto_fill_environment(
        la,
        lo,
        cause="hurricane" if storm_hint else "",
        month=month_int,
        loss_date_iso=loss_date_iso,
        allow_reanalysis_network=False,
    )
    if llm_out.get("estimated_wind_kts"):
        wind_ms = max(6.0, min(75.0, float(llm_out["estimated_wind_kts"]) * 0.514444))
        env.u10_wind_m_s = round(-0.75 * wind_ms, 2)
        env.v10_wind_m_s = round(0.66 * wind_ms, 2)
        env.wave_height_hs_m = round(min(14.0, max(1.5, 0.22 * wind_ms)), 2)

    drift_h = float(llm_out["estimated_drift_hours"]) if llm_out.get("estimated_drift_hours") else (12.0 if spec["is_modern"] else 16.0)
    drift_h = round(max(2.0, min(168.0, drift_h)), 1)

    vname = str(llm_out.get("vessel_name") or cand.get("vessel_hint") or cand.get("title")).strip()
    case_id = f"{_slugify(vname)}_{year_int}"
    if case_id in KNOWN_SURVEYED_REEF_SITES:
        return None, f"known_archaeological_or_reef_site:{case_id}"

    citations: List[SourceCitationSpec] = []
    sources_list: List[str] = [f"llm_miner:{cand['source_type']}:{cand['candidate_id']}"]
    if cand.get("wiki_url"):
        sources_list.append(str(cand["wiki_url"]))
        citations.append(
            SourceCitationSpec(
                citation=f"Wikipedia: {cand.get('title', vname)} ({cand['wiki_url']})",
                credibility_tier=2,
                weight=1.0,
                notes=ev_quote[:240],
            )
        )
    if cand.get("agi_citation"):
        sources_list.append(f"AGI {cand['agi_citation']}")
        citations.append(
            SourceCitationSpec(
                citation=f"Archivo General de Indias ({cand['agi_citation']})",
                credibility_tier=1,
                weight=1.5,
                notes="Carrera de Indias colonial loss register",
            )
        )

    desc_parts = [
        str(llm_out.get("cargo_and_significance") or "").strip(),
        str(llm_out.get("prior_search_notes") or "").strip(),
        ev_quote[:220],
    ]
    dossier = WreckCaseDossier(
        case_id=case_id,
        vessel_name=vname,
        year=year_int,
        loss_date_iso=loss_date_iso,
        is_missing_target=True,
        description=" ".join(p for p in desc_parts if p)[:500] or f"Unfound casualty dossier for {vname} ({year_int}).",
        sources=sources_list,
        source_citations=citations,
        vessel=VesselDimensionsSpec(**spec),
        lkp=LKPSpec(
            lat=round(la, 5),
            lon=round(lo, 5),
            location_description=place_name or f"Last reported position of {vname} ({year_int})",
            anchor_type="lkp",
            credibility_tier=tier,  # type: ignore[arg-type]
            provenance_type=coord_prov,
            spatial_std_nmi=std_nmi,
            temporal_std_hours=4.0 if tier <= 2 else 12.0,
            naive_radius_nmi=round(max(20.0, std_nmi * 4.0), 1),
            drift_duration_hours=drift_h,
            initial_damage_fraction=0.35 if storm_hint else 0.25,
        ),
        environment=env,
    )
    return dossier, None


# ---------------------------------------------------------------------------
# Checkpointed Execution Engine
# ---------------------------------------------------------------------------

def _load_completed_ids(checkpoint_path: Path) -> Dict[str, Dict[str, Any]]:
    done: Dict[str, Dict[str, Any]] = {}
    if not checkpoint_path.exists():
        return done
    with checkpoint_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            s = line.strip()
            if not s:
                continue
            try:
                obj = json.loads(s)
                cid = obj.get("candidate_id")
                if cid:
                    done[str(cid)] = obj
            except json.JSONDecodeError:
                continue
    return done


def _run_track_batch(
    track_name: str,
    candidates: List[Dict[str, Any]],
    checkpoint_path: Path,
    client: LlamaServerClient,
    system_prompt: str,
    json_schema: Dict[str, Any],
    prompt_builder: Any,
    workers: int,
    max_tokens: int,
    resume: bool,
) -> Dict[str, Dict[str, Any]]:
    completed = _load_completed_ids(checkpoint_path) if resume else {}
    pending = [c for c in candidates if c["candidate_id"] not in completed]
    print(
        f"[{track_name.upper()}] Total candidates={len(candidates)} | "
        f"Already checkpointed={len(completed)} | Remaining={len(pending)}"
    )
    if not pending:
        return completed

    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    write_lock = threading.Lock()
    t0 = time.time()
    processed_count = 0

    def _worker(cand: Dict[str, Any]) -> Dict[str, Any]:
        u_prompt = prompt_builder(cand)
        t_req = time.time()
        try:
            parsed = client.chat_json(
                system_prompt=system_prompt,
                user_prompt=u_prompt,
                json_schema=json_schema,
                schema_name=f"{track_name}_extraction",
                max_tokens=max_tokens,
            )
            return {
                "candidate_id": cand["candidate_id"],
                "status": "ok",
                "latency_s": round(time.time() - t_req, 2),
                "llm": parsed,
            }
        except Exception as exc:
            return {
                "candidate_id": cand["candidate_id"],
                "status": "error",
                "latency_s": round(time.time() - t_req, 2),
                "error": str(exc),
            }

    mode = "a" if resume else "w"
    with checkpoint_path.open(mode, encoding="utf-8") as ckpt_fh:
        with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
            futs = {pool.submit(_worker, c): c for c in pending}
            for fut in as_completed(futs):
                res = fut.result()
                with write_lock:
                    ckpt_fh.write(json.dumps(res, ensure_ascii=False) + "\n")
                    ckpt_fh.flush()
                    completed[res["candidate_id"]] = res
                    processed_count += 1
                    if processed_count % 10 == 0 or processed_count == len(pending):
                        elapsed = max(0.1, time.time() - t0)
                        rate = processed_count / elapsed
                        eta_min = (len(pending) - processed_count) / max(1e-4, rate) / 60.0
                        print(
                            f"  [{track_name}] {processed_count}/{len(pending)} "
                            f"({rate:.2f} rec/s, ETA {eta_min:.1f} min) "
                            f"last={res['candidate_id']} ({res['status']}, {res['latency_s']}s)"
                        )
    return completed


def classify_for_coordinate_research(
    track: str,
    cand: Dict[str, Any],
    llm_out: Dict[str, Any],
    rejection_reason: str,
) -> Optional[Dict[str, Any]]:
    """Determine if a rejected candidate warrants follow-up archival research for exact coordinates."""
    reason_str = str(rejection_reason or "")
    reason_low = reason_str.lower()
    llm_reason_low = str(llm_out.get("rejection_reason") or "").lower()
    narr = str(cand.get("narrative") or "")
    vname = str(llm_out.get("vessel_name") or cand.get("vessel_hint") or cand.get("title") or "").strip()

    # Never queue deliberate scuttlings, artificial reefs, barges, tenders, or out-of-theater ships
    if llm_out.get("is_scuttled_or_artificial_reef") or reason_str == "scuttled_or_artificial_reef":
        return None
    if any(jk in reason_low or jk in llm_reason_low for jk in JUNK_REJECTION_KEYWORDS):
        return None

    trunc_snip = detect_truncated_coordinate(narr, llm_out.get("evidence_quote"))
    is_named_ship = bool(vname) and not vname.upper().startswith("AWOIS #") and vname.upper() not in GENERIC_WRECK_NAMES
    year_val = llm_out.get("loss_year") or cand.get("year_hint")

    category: Optional[str] = None
    action: Optional[str] = None

    if reason_str.startswith("truncated_coordinate_in_source"):
        category = "truncated_source_coordinate"
        action = "Recover untruncated coordinate digits from original NOAA H-sheet, Notice to Mariners, or USCG report."
    elif trunc_snip is not None and (is_named_ship or CASUALTY_VERB_RE.search(narr)):
        category = "truncated_source_coordinate"
        action = f"Source text truncated mid-coordinate ('{trunc_snip}'); pull full archival record."
    elif any(
        reason_str.startswith(prefix)
        for prefix in (
            "unphysical_sps_offset_km",
            "unphysical_lkp_offset_km",
            "excessive_offset_km",
            "anchor_out_of_basin",
            "lkp_out_of_basin",
            "anchor_on_dry_land",
            "lkp_on_dry_land",
            "adjacent_second_wreck_coordinate",
            "awois_survey_item_not_assigned",
            "datum_jitter_or_identical_to_resting_site",
        )
    ):
        category = "coordinate_offset_or_datum_anomaly"
        action = "Verify primary archival sinking/LKP coordinate against hydrographic survey datum or tow history."
    elif track == "missing" and (
        llm_out.get("is_genuinely_unfound")
        or any(
            reason_str.startswith(p)
            for p in ("no_actionable_anchor", "ungeocodable_place", "no_resolvable_lkp", "invalid_loss_year", "low_confidence")
        )
    ):
        if llm_out.get("is_genuinely_unfound"):
            category = "unfound_wreck_needs_lkp_coordinates"
            action = "Ship confirmed unfound; research deck logs, colonial legajos, or press for LKP coordinates & loss date."
    elif track == "paired" and is_named_ship and (year_val is not None or CASUALTY_VERB_RE.search(narr)):
        # Named casualty whose surveyed resting site is known, but snippet lacked an independent pre-loss LKP/SPS fix
        category = "named_wreck_missing_sinking_fix"
        action = "Seafloor wreck is surveyed; look up U-boat KTB, USCG casualty report, or press for pre-sinking LKP/SPS."

    if category is None:
        return None

    entry: Dict[str, Any] = {
        "candidate_id": cand["candidate_id"],
        "track": track,
        "source_type": cand.get("source_type"),
        "vessel_name": vname or cand["candidate_id"],
        "loss_year": int(year_val) if year_val is not None and str(year_val).lstrip("-").isdigit() else None,
        "research_category": category,
        "rejection_reason": reason_str,
        "truncated_tail": trunc_snip,
        "llm_reported_lat": llm_out.get("reported_lat") if track == "paired" else llm_out.get("lkp_lat"),
        "llm_reported_lon": llm_out.get("reported_lon") if track == "paired" else llm_out.get("lkp_lon"),
        "lkp_place_name": llm_out.get("lkp_place_name") or cand.get("lkp_desc_hint"),
        "surveyed_resting_lat": cand.get("resting_lat"),
        "surveyed_resting_lon": cand.get("resting_lon"),
        "awois_record": cand.get("awois_record"),
        "wiki_url": cand.get("wiki_url") or None,
        "evidence_quote": llm_out.get("evidence_quote"),
        "research_action": action,
    }
    return entry


def export_mined_outputs(
    output_dir: Path,
    paired_candidates: List[Dict[str, Any]],
    paired_ckpt: Dict[str, Dict[str, Any]],
    missing_candidates: List[Dict[str, Any]],
    missing_ckpt: Dict[str, Dict[str, Any]],
) -> Dict[str, Any]:
    """Validate all checkpointed LLM extractions and write staged JSON, YAML dossiers, and summary MD."""
    output_dir.mkdir(parents=True, exist_ok=True)
    staged_dir = output_dir / "staged_dossiers"
    if staged_dir.exists():
        import shutil

        shutil.rmtree(staged_dir)
    staged_dir.mkdir(parents=True, exist_ok=True)

    coast_path = resolve_data_path("data/raw/environmental/caribbean_coastline_10m.geojson")
    coast_mask = CoastlineMask.from_geojson(coast_path) if coast_path.exists() else None
    bathy_path = resolve_best_bathymetry_path(DEFAULT_ETOPO_PATH)
    etopo_grid = load_etopo_bathymetry(bathy_path) if bathy_path.exists() else None

    # 1. Validate Track A (Paired Found Wrecks)
    kept_paired: List[Dict[str, Any]] = []
    seen_wreck_ids: Set[str] = set()
    paired_rejections: Dict[str, int] = {}
    research_queue: List[Dict[str, Any]] = []

    for cand in paired_candidates:
        ck = paired_ckpt.get(cand["candidate_id"])
        if not ck or ck.get("status") != "ok":
            continue
        rec, reason = validate_and_normalize_paired_record(cand, ck["llm"], coast_mask, etopo_grid)
        if rec is None:
            key = (reason or "rejected").split(":")[0]
            paired_rejections[key] = paired_rejections.get(key, 0) + 1
            rq_item = classify_for_coordinate_research("paired", cand, ck["llm"], reason or "rejected")
            if rq_item is not None:
                research_queue.append(rq_item)
            continue
        wid = rec["wreck_id"]
        if wid in seen_wreck_ids:
            wid = f"{wid}_{cand['candidate_id']}"
            rec["wreck_id"] = wid
        seen_wreck_ids.add(wid)
        kept_paired.append(rec)

    kept_paired.sort(key=lambda r: (-float(r.get("llm_confidence", 0.0)), r["year"]))
    paired_out_path = output_dir / "mined_paired_wrecks.json"
    paired_out_path.write_text(
        json.dumps(
            {
                "schema_version": "1.0",
                "total_candidates_scanned": len(paired_ckpt),
                "validated_paired_count": len(kept_paired),
                "rejection_breakdown": paired_rejections,
                "records": kept_paired,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    # 2. Validate Track B (Missing Historical Wrecks) & Stage YAML Dossiers
    kept_missing: List[Dict[str, Any]] = []
    missing_rejections: Dict[str, int] = {}
    seen_case_ids: Set[str] = set()

    for cand in missing_candidates:
        ck = missing_ckpt.get(cand["candidate_id"])
        if not ck or ck.get("status") != "ok":
            continue
        dossier, reason = build_staged_missing_dossier(cand, ck["llm"], coast_mask)
        if dossier is None:
            key = (reason or "rejected").split(":")[0]
            missing_rejections[key] = missing_rejections.get(key, 0) + 1
            rq_item = classify_for_coordinate_research("missing", cand, ck["llm"], reason or "rejected")
            if rq_item is not None:
                research_queue.append(rq_item)
            continue
        cid = dossier.case_id
        if cid in seen_case_ids:
            continue
        seen_case_ids.add(cid)
        yaml_path = staged_dir / cid / "dossier.yaml"
        save_dossier(dossier, yaml_path)
        llm_d = ck["llm"]
        kept_missing.append(
            {
                "case_id": cid,
                "candidate_id": cand["candidate_id"],
                "vessel_name": dossier.vessel_name,
                "year": dossier.year,
                "loss_date_iso": dossier.loss_date_iso,
                "lkp_lat": dossier.lkp.lat,
                "lkp_lon": dossier.lkp.lon,
                "lkp_description": dossier.lkp.location_description,
                "searchability_score": _normalize_searchability_score(llm_d.get("searchability_score")),
                "confidence": round(float(llm_d.get("confidence") or 0.0), 3),
                "cargo_and_significance": llm_d.get("cargo_and_significance"),
                "staged_dossier_path": (
                    str(yaml_path.relative_to(REPO_ROOT))
                    if yaml_path.resolve().is_relative_to(REPO_ROOT.resolve())
                    else str(yaml_path)
                ),
            }
        )

    kept_missing.sort(key=lambda r: (-r["searchability_score"], -r["confidence"], r["year"]))
    missing_out_path = output_dir / "mined_missing_candidates.json"
    missing_out_path.write_text(
        json.dumps(
            {
                "schema_version": "1.0",
                "total_candidates_scanned": len(missing_ckpt),
                "staged_missing_dossiers_count": len(kept_missing),
                "rejection_breakdown": missing_rejections,
                "candidates": kept_missing,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    # 3. Export Follow-Up Coordinate Research Queue (JSON + Markdown checklist)
    cat_priority = {
        "truncated_source_coordinate": 0,
        "coordinate_offset_or_datum_anomaly": 1,
        "unfound_wreck_needs_lkp_coordinates": 2,
        "named_wreck_missing_sinking_fix": 3,
    }
    research_queue.sort(
        key=lambda x: (
            cat_priority.get(str(x.get("research_category")), 9),
            x.get("loss_year") or 9999,
            str(x.get("vessel_name") or ""),
        )
    )
    cat_counts: Dict[str, int] = {}
    for item in research_queue:
        c_key = str(item["research_category"])
        cat_counts[c_key] = cat_counts.get(c_key, 0) + 1

    research_json_path = output_dir / "needs_coordinate_research.json"
    research_json_path.write_text(
        json.dumps(
            {
                "schema_version": "1.0",
                "total_queued_for_research": len(research_queue),
                "category_counts": cat_counts,
                "records": research_queue,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    rq_lines = [
        "# Rejected & Truncated Shipwrecks Queued for Coordinate Research",
        "",
        f"- **Total Actionable Wrecks Queued:** {len(research_queue)} "
        "(excludes scuttled artificial reefs, barges, buoys, and out-of-basin vessels)",
    ]
    for c_key, label in (
        ("truncated_source_coordinate", "1. Truncated Source Coordinates (254-char Cutoffs)"),
        ("coordinate_offset_or_datum_anomaly", "2. Coordinate Offset, Land-Pin, or Survey-Assignment Anomalies"),
        ("unfound_wreck_needs_lkp_coordinates", "3. Confirmed Unfound Wrecks Needing Archival LKP Coordinates"),
        ("named_wreck_missing_sinking_fix", "4. Named Surveyed Seafloor Wrecks Needing Pre-Loss Distress/LKP Fix"),
    ):
        bucket = [r for r in research_queue if r["research_category"] == c_key]
        rq_lines.extend(["", f"## {label} ({len(bucket)})", ""])
        if not bucket:
            rq_lines.append("_None in current checkpoint slice._")
            continue
        for item in bucket:
            yr_s = str(item["loss_year"]) if item.get("loss_year") else "year?"
            ref_s = f"AWOIS #{item['awois_record']}" if item.get("awois_record") else (item.get("wiki_url") or item["candidate_id"])
            rest_s = (
                f" | surveyed=({item['surveyed_resting_lat']:.4f}, {item['surveyed_resting_lon']:.4f})"
                if item.get("surveyed_resting_lat") is not None and item.get("surveyed_resting_lon") is not None
                else ""
            )
            trunc_s = f" | truncated=`{item['truncated_tail']}`" if item.get("truncated_tail") else ""
            audit_note = TRUNCATED_AWOIS_ARCHIVAL_AUDIT.get(int(item["awois_record"])) if item.get("awois_record") else None
            box = "[x]" if (audit_note and not audit_note.startswith("OPEN")) else "[ ]"
            action_line = f"{audit_note}" if audit_note else item["research_action"]
            rq_lines.append(
                f"- {box} **{item['vessel_name']}** ({yr_s}, `{ref_s}`){rest_s}{trunc_s}\n"
                f"  - Reason: `{item['rejection_reason'][:180]}`\n"
                f"  - Status / Action: {action_line}"
            )

    research_md_path = output_dir / "needs_coordinate_research.md"
    research_md_path.write_text("\n".join(rq_lines) + "\n", encoding="utf-8")

    # 4. Write human-readable audit summary
    lines = [
        "# Local LLM Maritime Mining Summary",
        "",
        f"- **Paired Found-Wreck Candidates Scanned:** {len(paired_ckpt)} -> **Validated New Pairs:** {len(kept_paired)}",
        f"- **Unlocated Casualty Candidates Scanned:** {len(missing_ckpt)} -> **Staged Missing Dossiers:** {len(kept_missing)}",
        f"- **Actionable Wrecks Queued for Coordinate Research:** {len(research_queue)} (`needs_coordinate_research.md`)",
        "",
        "## Top Validated Paired Found Wrecks (`mined_paired_wrecks.json`)",
        "",
    ]
    for r in kept_paired[:25]:
        lines.append(
            f"- **{r['vessel_name']}** ({r['year']}, `{r['anchor_type'].upper()}`): "
            f"anchor=({r['anchor_lat']:.4f}, {r['anchor_lon']:.4f}) -> "
            f"resting=({r['resting_lat']:.4f}, {r['resting_lon']:.4f}), "
            f"offset={r['offset_km']} km, depth={r['water_depth_m']} m, conf={r['llm_confidence']}"
        )
    lines.extend(["", "## Top Staged Missing-Wreck Dossiers (`staged_dossiers/<case_id>/dossier.yaml`)", ""])
    for m in kept_missing[:25]:
        lines.append(
            f"- **{m['vessel_name']}** ({m['year']}): LKP=({m['lkp_lat']:.4f}, {m['lkp_lon']:.4f}) "
            f"[{m['lkp_description']}] | score={m['searchability_score']} | `{m['staged_dossier_path']}`"
        )

    summary_path = output_dir / "mining_summary.md"
    summary_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    return {
        "validated_paired_count": len(kept_paired),
        "staged_missing_count": len(kept_missing),
        "research_queue_count": len(research_queue),
        "paired_json": str(paired_out_path),
        "missing_json": str(missing_out_path),
        "research_json": str(research_json_path),
        "research_md": str(research_md_path),
        "summary_md": str(summary_path),
    }


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Checkpointed two-track local LLM shipwreck miner.")
    p.add_argument("--base-url", default="http://localhost:8080/v1", help="OpenAI-compatible llama-server URL.")
    p.add_argument("--model", default=None, help="Optional model alias override (auto-detected from /v1/models).")
    p.add_argument("--track", choices=("all", "paired", "missing"), default="all", help="Mining track(s) to execute.")
    p.add_argument("--workers", type=int, default=2, help="Concurrent HTTP requests (match llama-server -np slots).")
    p.add_argument("--timeout", type=float, default=120.0, help="Per-request HTTP timeout in seconds.")
    p.add_argument("--limit", type=int, default=None, help="Cap candidates per track (useful for quick tests).")
    p.add_argument("--smoke-test", action="store_true", help="Run 2 paired + 2 missing records to verify llama-server.")
    p.add_argument("--dry-run", action="store_true", help="Collect candidates and verify prompts offline without LLM calls.")
    p.add_argument("--export-only", action="store_true", help="Re-validate and export existing checkpoints without making LLM calls.")
    p.add_argument("--no-resume", action="store_true", help="Restart checkpoints from scratch instead of resuming.")
    p.add_argument("--extra-jsonl", type=Path, default=None, help="Optional extra Wikipedia extracts JSONL for Track B.")
    p.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR, help="Staging directory for checkpoints & outputs.")
    return p.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    limit = 2 if args.smoke_test else args.limit
    resume = not args.no_resume

    paired_cands = collect_paired_candidates() if args.track in ("all", "paired") else []
    missing_cands = collect_missing_candidates(extra_jsonl_path=args.extra_jsonl) if args.track in ("all", "missing") else []

    if limit is not None:
        paired_cands = paired_cands[:limit]
        missing_cands = missing_cands[:limit]

    print(
        f"Collected candidates -> Track A (paired): {len(paired_cands)} | "
        f"Track B (missing): {len(missing_cands)} | Output dir: {args.output_dir}"
    )

    if args.dry_run:
        if paired_cands:
            print("\n--- Sample Track A Prompt (truncated) ---")
            print(build_paired_user_prompt(paired_cands[0])[:700])
        if missing_cands:
            print("\n--- Sample Track B Prompt (truncated) ---")
            print(build_missing_user_prompt(missing_cands[0])[:700])
        return 0

    paired_ckpt_path = args.output_dir / "paired_checkpoint.jsonl"
    missing_ckpt_path = args.output_dir / "missing_checkpoint.jsonl"

    if args.export_only:
        paired_ckpt = _load_completed_ids(paired_ckpt_path)
        missing_ckpt = _load_completed_ids(missing_ckpt_path)
        stats = export_mined_outputs(
            output_dir=args.output_dir,
            paired_candidates=paired_cands,
            paired_ckpt=paired_ckpt,
            missing_candidates=missing_cands,
            missing_ckpt=missing_ckpt,
        )
        print(
            f"Re-exported from checkpoints -> Validated new paired wrecks: {stats['validated_paired_count']} | "
            f"Staged missing dossiers: {stats['staged_missing_count']} | "
            f"Queued for coordinate research: {stats['research_queue_count']}\n"
            f"Summary: {stats['summary_md']}\n"
            f"Research queue: {stats['research_md']}"
        )
        return 0

    client = LlamaServerClient(
        base_url=args.base_url,
        model=args.model,
        timeout_s=args.timeout,
        disable_thinking=True,
        use_json_schema=True,
    )
    print(f"Connected to LLM endpoint: {args.base_url} (model={client.model})")

    paired_ckpt: Dict[str, Dict[str, Any]] = {}
    missing_ckpt: Dict[str, Dict[str, Any]] = {}

    if paired_cands:
        paired_ckpt = _run_track_batch(
            track_name="paired",
            candidates=paired_cands,
            checkpoint_path=paired_ckpt_path,
            client=client,
            system_prompt=PAIRED_SYSTEM_PROMPT,
            json_schema=PAIRED_JSON_SCHEMA,
            prompt_builder=build_paired_user_prompt,
            workers=args.workers,
            max_tokens=650,
            resume=resume,
        )

    if missing_cands:
        missing_ckpt = _run_track_batch(
            track_name="missing",
            candidates=missing_cands,
            checkpoint_path=missing_ckpt_path,
            client=client,
            system_prompt=MISSING_SYSTEM_PROMPT,
            json_schema=MISSING_JSON_SCHEMA,
            prompt_builder=build_missing_user_prompt,
            workers=args.workers,
            max_tokens=750,
            resume=resume,
        )

    stats = export_mined_outputs(
        output_dir=args.output_dir,
        paired_candidates=paired_cands,
        paired_ckpt=paired_ckpt,
        missing_candidates=missing_cands,
        missing_ckpt=missing_ckpt,
    )
    print(
        f"\nCompleted LLM mining -> Validated new paired wrecks: {stats['validated_paired_count']} | "
        f"Staged missing dossiers: {stats['staged_missing_count']} | "
        f"Queued for coordinate research: {stats['research_queue_count']}\n"
        f"Summary: {stats['summary_md']}\n"
        f"Research queue: {stats['research_md']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
