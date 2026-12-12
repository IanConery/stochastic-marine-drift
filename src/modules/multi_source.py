"""Multi-source shipwreck ingestion, filtering, coordinate backfill, and spatial/name deduplication.

Combines 5 authoritative public shipwreck registries across the Caribbean & Western Atlantic
(9°N–35°N, -98°W–-55°W) with strict provenance tracking and zero synthetic imputation:

  1. Wikipedia + Qwen 3.6 LLM Extraction (archival vessel & casualty metadata)
  2. Wikidata SPARQL (structured shipwrecks + exact Wikipedia P625 coordinate backfill)
  3. OpenStreetMap Overpass (basin-wide Caribbean & non-US wreck coverage)
  4. NOAA AWOIS (named & unidentified shipwrecks, soundings, histories, positional quality)
  5. NOAA ENC Direct (live S-57 Electronic Navigational Chart Wreck_point layers across 4 scales)
"""

from collections import defaultdict
import math
import random
import re
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple
import urllib.parse

import numpy as np
from scipy.spatial import cKDTree

from src.modules.data_loaders import _km_to_unit_chord, _latlon_to_unit_ecef
from src.utils.geo import haversine_distance_m

CARIBBEAN_LAT_MIN = 9.0
CARIBBEAN_LAT_MAX = 35.0
CARIBBEAN_LON_MIN = -98.0
CARIBBEAN_LON_MAX = -55.0

SOURCE_PRIORITY: Dict[str, int] = {
    "wikipedia": 0,
    "boem_rov": 1,
    "wikidata": 2,
    "osm": 3,
    "noaa_awois": 4,
    "noaa_enc": 5,
}

DEPTH_SOURCE_PRIORITY: Dict[str, int] = {
    "archival": 0,
    "boem_rov": 0,
    "noaa_awois": 1,
    "noaa_enc": 2,
    "osm": 3,
    "etopo1": 4,
    "missing": 5,
}

ENC_SCALE_PRIORITY: Dict[str, int] = {
    "harbour": 0,
    "approach": 1,
    "coastal": 2,
    "general": 3,
}

# Verified non-vessel offshore structures / districts / spill incidents to exclude
NON_VESSEL_TITLES: Set[str] = {
    "Thunder Horse PDQ",
    "Deepwater Horizon",
    "Mansfield Cut Underwater Archeological District",
    "2010 Port Arthur oil spill",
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

MAJOR_NATIONALITY_GROUPS: Set[str] = {
    "United States",
    "United Kingdom",
    "Spain",
    "France",
    "Germany",
    "Confederate States",
    "Netherlands",
    "Panama",
    "Norway",
    "Canada",
}


def canonicalize_nationality(raw: Optional[str]) -> str:
    """Normalize raw archival nationality labels into canonical country names."""
    if not raw or not str(raw).strip():
        return "Unknown"
    low = str(raw).strip().lower()
    if low in ("unknown", "none", "null", "n/a", "unidentified"):
        return "Unknown"
    if low in NATIONALITY_MAP:
        return NATIONALITY_MAP[low]
    for key, canon in NATIONALITY_MAP.items():
        if key in low:
            return canon
    return str(raw).strip().title()


def classify_era(year: Optional[int]) -> str:
    """Assign canonical historical maritime era bucket from loss year."""
    if year is None:
        return "unknown"
    try:
        yr = int(year)
    except (TypeError, ValueError):
        return "unknown"
    if yr < 1700:
        return "colonial_sail"
    if yr < 1815:
        return "age_of_sail"
    if yr < 1914:
        return "steam_transition"
    if yr < 1946:
        return "world_wars"
    return "modern"


def assign_stratified_partitions(
    records: List[Dict[str, Any]],
    train_ratio: float = 0.75,
    seed: int = 42,
) -> None:
    """Deterministically assign 75/25 stratified train/test partitions by (macro_archetype, casualty_fate)."""
    rng = random.Random(seed)
    strata: Dict[Tuple[str, str], List[Dict[str, Any]]] = defaultdict(list)
    for rec in records:
        key = (str(rec.get("macro_archetype") or "unknown"), str(rec.get("casualty_fate") or "unknown"))
        strata[key].append(rec)
    for group in strata.values():
        rng.shuffle(group)
        n_train = max(1, int(round(len(group) * train_ratio))) if len(group) > 1 else 1
        for rec in group[:n_train]:
            rec["partition"] = "train"
        for rec in group[n_train:]:
            rec["partition"] = "test"

_NAME_PREFIX_RE = re.compile(
    r"^(?:u\.?s\.?s\.?|h\.?m\.?s\.?|h\.?m\.?c\.?s\.?|s\.?s\.?|r\.?m\.?s\.?|m\.?v\.?|m\.?s\.?|"
    r"m\.?t\.?|s\.?v\.?|f\.?v\.?|f/v|m/v|s/v|s/s|p/c|c\.?s\.?s\.?|u\.?s\.?n\.?s\.?|u\.?s\.?c\.?g\.?c\.?|"
    r"u\.?s\.?a\.?t\.?|s\.?m\.?|m\.?y\.?|r\.?v\.?|german submarine|spanish cruiser|spanish frigate|"
    r"spanish galleon|french ship|french frigate|french brig|french submarine|british ship|"
    r"steamship|schooner|tug|barge|wreck of(?: the)?|shipwreck of(?: the)?)\s+",
    re.IGNORECASE,
)

_GENERIC_VESSEL_NAMES: Set[str] = {
    "",
    "unknown",
    "unnamed",
    "wreck",
    "wrecks",
    "shipwreck",
    "ship",
    "vessel",
    "boat",
    "barge",
    "tug",
    "tugboat",
    "trawler",
    "schooner",
    "sailboat",
    "yacht",
    "fishing vessel",
    "fishing boat",
    "shrimp boat",
    "cargo ship",
    "freighter",
    "steamer",
    "submarine",
    "p c",
    "obstruction",
    "reported",
    "submerged wreck",
    "sunken boat",
    "sunken ship",
    "sunken vessel",
    "the barge",
    "coal barge",
}

_HULL_CODE_RE = re.compile(r"^[a-z]{1,3}[\s-]?\d{1,4}$", re.IGNORECASE)

# AWOIS non-ship vesselTerms
_AWOIS_NON_SHIP_TERMS: Set[str] = {
    "OBSTRUCTION",
    "FISH HAVEN",
    "DUMP SITE",
    "ARTIFICIAL REEF",
    "RIG POOL RANGER IV",
}

_AWOIS_DISPROVED_RE = re.compile(
    r"\b(?:DISPROVED|NOT A WRECK|NO WRECK FOUND|NO TRACE OF WRECK|NON-?EXISTENT)\b",
    re.IGNORECASE,
)

_AWOIS_SUNK_DATE_RE = re.compile(
    r"\b(?:SUNK|SANK|LOST|WRECKED|TORPEDOED|FOUNDERED|CAPSIZED|SCUTTLED|BURNED|STRANDED|GROUNDED|MINED)\b"
    r"[^;\n\r]{0,35}?(?:(\d{1,2})/(\d{1,2})/(\d{2,4})|\b(1[5-9]\d{2}|20[0-2]\d)\b)",
    re.IGNORECASE,
)

_AWOIS_LD_FT_RE = re.compile(
    r"\b(?:LD|LEAST DEPTH(?:\s+OF)?|CLEARED TO)\s+(\d+(?:\.\d+)?)\s*(?:FT|FEET)\b",
    re.IGNORECASE,
)
_AWOIS_LD_M_RE = re.compile(
    r"\b(?:LD|LEAST DEPTH(?:\s+OF)?)\s+(\d+(?:\.\d+)?)\s*(?:M|METERS?|METRES?)\b",
    re.IGNORECASE,
)
_AWOIS_GT_RE = re.compile(r"\b(\d{2,6})\s*(?:GT|GROSS\s+TONS?)\b", re.IGNORECASE)

_ENC_INFORM_M_RE = re.compile(r"(\d+(?:\.\d+)?)\s*(?:metres?|meters?)\b", re.IGNORECASE)
_ENC_INFORM_FT_RE = re.compile(r"(\d+(?:\.\d+)?)\s*(?:feet|ft)\b", re.IGNORECASE)

_WIKIDATA_EXCL_CLASSES = (
    "museum",
    "preserved",
    "hotel",
    "restaurant",
    "replica",
    "monument",
    "platform",
    "drilling",
    "rig",
    "casino",
    "lighthouse",
    "building",
    "park",
    "memorial",
    "theme park",
    "ship graveyard",
    "archaeological district",
)
_WIKIDATA_EXCL_LABEL_RE = re.compile(
    r"\b(?:casino|museum|hotel|restaurant|aquarium|memorial|monument|theme park|bridge|"
    r"pier|lighthouse|platform|drilling rig|ship graveyard|wrecks of|cruise port|recovery ship)\b",
    re.IGNORECASE,
)

# Verified active, museum, memorial, moored, or non-wreck Wikidata items lacking museum-ship P31 class
_WIKIDATA_EXCL_QIDS: Set[str] = {
    "Q1500182",   # USS Texas (museum battleship)
    "Q727245",    # USS North Carolina (museum battleship)
    "Q7866111",   # USCGC Ingham (museum cutter, Key West)
    "Q7869682",   # USS George Bancroft (submarine sail memorial, Kings Bay)
    "Q3544019",   # USS Clamagore (former museum submarine, scrapped)
    "Q7873770",   # USS Sam Rayburn (moored training sub, Charleston)
    "Q85792447",  # PT-305 (museum PT boat, New Orleans)
    "Q1228989",   # Disney Dream (active cruise ship)
    "Q3873429",   # NASA recovery ship (active support ships)
    "Q4943553",   # Boomtown New Orleans (riverboat casino)
    "Q5368274",   # Elwell Ferry (active cable ferry)
    "Q104790942", # FSO Nabarima (moored floating storage vessel)
    "Q110941572", # MV Cape Edmont (Ready Reserve Force cargo ship)
    "Q7871338",   # USS Los Alamos (floating drydock)
    "Q7867035",   # USS Adept (tug)
    "Q5542749",   # George N. Cretekos (preserved sponge boat)
    "Q30716949",  # USCGC Walnut (buoy tender)
}

_OSM_NON_SHIP_RE = re.compile(
    r"\b(?:airplane|aircraft|plane|helicopter|heli|cessna|curtiss|boeing|douglas|dc-?3|"
    r"c-?46|b-?17|b-?24|b-?25|f-?4|p-?38|train|locomotive|car wreck|truck|bus|tank wreck|"
    r"cruise port|ferry terminal)\b",
    re.IGNORECASE,
)

_ENC_CATWRK_MAP = {
    "dangerous wreck": "dangerous_wreck",
    "non-dangerous wreck (test)": "non_dangerous_wreck",
    "non-dangerous wreck": "non_dangerous_wreck",
    "wreck showing any portion of h": "wreck_showing_hull",
    "wreck showing any portion of hull": "wreck_showing_hull",
    "wreck showing mast/masts": "wreck_showing_masts",
    "distributed remains of wreck": "distributed_remains",
    "hull_showing": "wreck_showing_hull",
    "hull_visible": "wreck_showing_hull",
    "mast_showing": "wreck_showing_masts",
    "dangerous": "dangerous_wreck",
    "non-dangerous": "non_dangerous_wreck",
    "distributed_remains": "distributed_remains",
}

_ENC_WATLEV_MAP = {
    1: "partly_submerged_hw",
    2: "always_dry",
    3: "always_submerged",
    4: "covers_and_uncovers",
    5: "awash",
}


def is_pacific_side(lat: float, lon: float) -> bool:
    """Return True if (lat, lon) lies on the Eastern Pacific side of Mexico/Central America.

    Approximates the Mesoamerican continental divide from the Isthmus of Tehuantepec (16.5°N, -94.5°W)
    through Guatemala/Honduras (14.5°N, -89.5°W), Nicaragua/Costa Rica (10.5°N, -84.5°W) to Panama (9.0°N, -79.5°W).
    """
    if lat >= 18.0 or lon >= -79.5:
        return False
    # Piecewise-linear divide lon(lat): points west of divide_lon are on the Pacific side
    if lat >= 14.5:
        divide_lon = -94.5 + (16.5 - lat) * (5.0 / 2.0)
    elif lat >= 10.5:
        divide_lon = -89.5 + (14.5 - lat) * (5.0 / 4.0)
    else:
        divide_lon = -84.5 + (10.5 - lat) * (5.0 / 1.5)
    return lon < divide_lon


def in_caribbean_box(lat: float, lon: float) -> bool:
    """Return True if (lat, lon) lies inside the Caribbean / Gulf / Western Atlantic study domain."""
    return (
        CARIBBEAN_LAT_MIN <= lat <= CARIBBEAN_LAT_MAX
        and CARIBBEAN_LON_MIN <= lon <= CARIBBEAN_LON_MAX
        and not is_pacific_side(lat, lon)
    )


def normalize_vessel_name(name: Optional[str]) -> str:
    """Normalize a vessel name by stripping ship prefixes, parenthetical disambiguators, and punctuation."""
    if not name:
        return ""
    s = str(name).strip().lower()
    s = re.sub(r"\([^)]*\)", " ", s)
    # Strip trailing ENC depth annotations like 'Moonlight Gambler 17.4 meters/57 feet'
    s = re.sub(r"\b\d+(?:\.\d+)?\s*(?:meters?|metres?|feet|ft).*$", "", s)
    # Strip leading prefixes iteratively (e.g., 'SS ...' or 'Wreck of SS ...')
    for _ in range(2):
        new_s = _NAME_PREFIX_RE.sub("", s).strip()
        if new_s == s:
            break
        s = new_s
    s = re.sub(r"[^a-z0-9]+", " ", s).strip()
    return s


def is_specific_vessel_name(norm_name: str, allow_single_word: bool = False) -> bool:
    """Return True if a normalized vessel name is specific enough for cross-source name matching."""
    if not norm_name or norm_name in _GENERIC_VESSEL_NAMES:
        return False
    if len(norm_name) < 4 and not _HULL_CODE_RE.match(norm_name):
        return False
    if _HULL_CODE_RE.match(norm_name):
        return True
    tokens = norm_name.split()
    if len(tokens) >= 2:
        return True
    return allow_single_word and len(norm_name) >= 6


def classify_caribbean_subbasin(lat: float, lon: float) -> str:
    """Assign an interpretable Caribbean / Western Atlantic geographic sub-basin from (lat, lon)."""
    # Gulf of Mexico (including Campeche Bay / Veracruz down to 18.0N west of Yucatan)
    if (lon <= -83.0 and lat >= 21.5) or (lon <= -89.5 and lat >= 18.0):
        return "Gulf of Mexico"
    if 23.0 <= lat <= 27.5 and -83.0 < lon <= -79.2:
        return "Florida Straits & Keys"
    if lat > 27.5 and -83.0 < lon <= -74.0:
        return "Southeast US Atlantic"
    # Greater Antilles (Cuba, Jamaica, Hispaniola) evaluated before Bahamas to protect Eastern Cuba
    if 17.5 <= lat <= 21.8 and -85.0 <= lon <= -68.0:
        return "Greater Antilles"
    if 21.8 < lat <= 23.2 and -85.0 <= lon <= -79.2:
        return "Greater Antilles"
    if 20.5 <= lat <= 27.8 and -79.2 < lon <= -70.5:
        return "Bahamas & Turks/Caicos"
    if 17.3 <= lat <= 19.8 and -68.0 < lon <= -64.0:
        return "Puerto Rico & Virgin Islands"
    if 9.5 <= lat < 19.5 and lon > -64.0:
        return "Lesser Antilles"
    # Open Western Atlantic & Bermuda (including Sargasso Sea east of Bahamas)
    if (lat > 27.8 and lon > -74.0) or (lat >= 20.5 and lon > -70.5):
        return "Bermuda & Open Atlantic"
    return "Western & Southern Caribbean"


def _parse_year_str(val: Any) -> Optional[int]:
    """Extract a plausible maritime loss year (1500..2026) from a string or integer."""
    if val is None:
        return None
    if isinstance(val, (int, float)) and not math.isnan(val):
        yr = int(val)
        return yr if 1500 <= yr <= 2026 else None
    s = str(val).strip()
    m = re.search(r"\b(1[5-9]\d{2}|20[0-2]\d)\b", s)
    if m:
        yr = int(m.group(1))
        if 1500 <= yr <= 2026:
            return yr
    return None


def _parse_wkt_point(coord_str: Optional[str]) -> Optional[Tuple[float, float]]:
    """Parse WKT 'Point(lon lat)' into (lat, lon), rejecting blank nodes or invalid strings."""
    if not coord_str:
        return None
    m = re.match(r"^\s*Point\(\s*([-+]?\d+(?:\.\d+)?)\s+([-+]?\d+(?:\.\d+)?)\s*\)\s*$", coord_str)
    if not m:
        return None
    lon, lat = float(m.group(1)), float(m.group(2))
    if not (-90.0 <= lat <= 90.0 and -180.0 <= lon <= 180.0):
        return None
    return lat, lon


def _extract_awois_year(year_sunk: Any, history: str) -> Optional[int]:
    """Extract sinking year from AWOIS yearSunk field or structured history text."""
    yr = _parse_year_str(year_sunk)
    if yr is not None:
        return yr
    if not history:
        return None
    m = _AWOIS_SUNK_DATE_RE.search(history)
    if not m:
        return None
    if m.group(4):
        y4 = int(m.group(4))
        return y4 if 1500 <= y4 <= 2026 else None
    y_raw = m.group(3)
    if not y_raw:
        return None
    if len(y_raw) == 4:
        y4 = int(y_raw)
        return y4 if 1500 <= y4 <= 2026 else None
    yy = int(y_raw)
    # Disambiguate 2-digit years using 4-digit context years in the same AWOIS entry
    context_years = [int(x) for x in re.findall(r"\b(19\d{2}|20[0-2]\d)\b", history)]
    if yy <= 26 and context_years and max(context_years) >= 2000 and min(context_years) >= 1995:
        return 2000 + yy
    return 1900 + yy


def _extract_awois_depth_m(depth_val: Any, sounding_type: Optional[str], history: str) -> Optional[float]:
    """Convert AWOIS depth field (Feet/Fathoms/Meters) or history LD note to meters."""
    if depth_val is not None:
        try:
            val = float(depth_val)
        except (TypeError, ValueError):
            val = 0.0
        if val > 0.0:
            st = (sounding_type or "").strip().lower()
            if "fathom" in st:
                return round(val * 1.8288, 2)
            if "meter" in st or "metre" in st:
                return round(val, 2)
            # Default AWOIS sounding unit is feet ('Feet and tenths' / 'Wire-drag clearance, feet')
            return round(val * 0.3048, 2)
    if history:
        m_m = _AWOIS_LD_M_RE.search(history)
        if m_m:
            v = float(m_m.group(1))
            if 0.0 < v < 10000.0:
                return round(v, 2)
        m_ft = _AWOIS_LD_FT_RE.search(history)
        if m_ft:
            v = float(m_ft.group(1)) * 0.3048
            if 0.0 < v < 10000.0:
                return round(v, 2)
    return None


def _extract_awois_cause(history: str) -> Optional[str]:
    """Infer coarse cause_of_loss hint from AWOIS history text when explicitly stated."""
    if not history:
        return None
    if re.search(r"\b(?:TORPEDOED|U-BOAT|ENEMY ACTION|SHELLFIRE|MINED|WAR LOSS|SUBMARINE ATTACK)\b", history, re.I):
        return "combat"
    if re.search(r"\b(?:SCUTTLED|ARTIFICIAL REEF|INTENTIONALLY SUNK|SUNK AS A REEF|SUNK FOR REEF)\b", history, re.I):
        return "scuttled"
    if re.search(r"\b(?:HURRICANE|TROPICAL STORM)\b", history, re.I):
        return "hurricane"
    if re.search(r"\b(?:GALE|STORM|SQUALL|HEAVY WEATHER)\b", history, re.I):
        return "storm_gale"
    if re.search(r"\b(?:FIRE|BURNED|EXPLODED|EXPLOSION)\b", history, re.I):
        return "fire_explosion"
    if re.search(r"\b(?:COLLISION|COLLIDED|RAMMED)\b", history, re.I):
        return "collision"
    if re.search(r"\b(?:GROUNDED|STRANDED|AGROUND)\b", history, re.I):
        return "reef_navigation"
    return None


def _extract_awois_vessel_type(history: str) -> Optional[str]:
    """Extract vessel type hint from AWOIS history description when explicitly stated."""
    if not history:
        return None
    for kw, label in (
        (r"\b(?:U-BOAT|SUBMARINE)\b", "submarine"),
        (r"\bSCHOONER\b", "schooner"),
        (r"\bTANKER\b", "tanker"),
        (r"\bFREIGHTER\b", "freighter"),
        (r"\bSTEAMER\b", "steamer"),
        (r"\bTRAWLER\b", "trawler"),
        (r"\bTUG(?:BOAT)?\b", "tug"),
        (r"\bBARGE\b", "barge"),
        (r"\b(?:SAILBOAT|YACHT|SLOOP|BRIG|BARK|KETCH)\b", "sailing_vessel"),
        (r"\b(?:F/V|FISHING VESSEL|SHRIMP BOAT)\b", "fishing_vessel"),
        (r"\b(?:DESTROYER|CRUISER|FRIGATE|GUNBOAT|MINESWEEPER|PATROL)\b", "warship"),
    ):
        if re.search(kw, history, re.IGNORECASE):
            return label
    return None


def parse_noaa_awois_records(raw_features: Sequence[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
    """Filter and parse raw NOAA AWOIS ArcGIS features into canonical shipwreck records."""
    records: List[Dict[str, Any]] = []
    stats = {
        "raw_total": len(raw_features),
        "dropped_non_ship": 0,
        "dropped_disproved": 0,
        "dropped_invalid_coord": 0,
        "kept": 0,
    }
    for feat in raw_features:
        attrs = feat.get("attributes") or {}
        geom = feat.get("geometry") or {}
        vt = (attrs.get("vesselTerm") or "").strip()
        vtu = vt.upper()
        hist = attrs.get("history") or ""

        if vtu in _AWOIS_NON_SHIP_TERMS:
            stats["dropped_non_ship"] += 1
            continue
        if _AWOIS_DISPROVED_RE.search(hist):
            stats["dropped_disproved"] += 1
            continue

        lat = attrs.get("latitudeDD") if attrs.get("latitudeDD") is not None else geom.get("y")
        lon = attrs.get("longitudeD") if attrs.get("longitudeD") is not None else geom.get("x")
        if lat is None or lon is None:
            stats["dropped_invalid_coord"] += 1
            continue
        lat_f, lon_f = float(lat), float(lon)
        if not in_caribbean_box(lat_f, lon_f):
            stats["dropped_invalid_coord"] += 1
            continue

        is_named = vtu not in ("", "UNKNOWN", "WRECK")
        vessel_name = vt.title() if is_named else None
        depth_m = _extract_awois_depth_m(attrs.get("depth"), attrs.get("soundingTy"), hist)
        loss_year = _extract_awois_year(attrs.get("yearSunk"), hist)
        gt_m = _AWOIS_GT_RE.search(hist)
        tonnage = float(gt_m.group(1)) if gt_m else None
        pos_q = (attrs.get("positionQu") or "").strip() or None
        rec_id = attrs.get("record")

        records.append({
            "source": "noaa_awois",
            "source_id": f"awois:{rec_id}" if rec_id is not None else f"awois:oid:{attrs.get('OBJECTID')}",
            "vessel_name": vessel_name,
            "norm_name": normalize_vessel_name(vessel_name),
            "wreck_lat": round(lat_f, 6),
            "wreck_lon": round(lon_f, 6),
            "loss_year": loss_year,
            "reported_depth_m": depth_m,
            "reported_depth_source": "noaa_awois" if depth_m is not None else None,
            "noaa_wreck_category": None,
            "noaa_water_level": None,
            "noaa_position_quality": pos_q,
            "vessel_type_hint": _extract_awois_vessel_type(hist),
            "cause_of_loss": _extract_awois_cause(hist),
            "tonnage": tonnage,
            "enwiki_title": None,
            "wikidata_qid": None,
            "nationality": None,
            "casualty_fate": None,
            "macro_archetype": None,
        })
        stats["kept"] += 1

    return records, stats


def parse_noaa_enc_records(
    raw_features: Sequence[Dict[str, Any]],
    dedup_radius_m: float = 200.0,
) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
    """Parse and cross-scale deduplicate live NOAA ENC Direct Wreck_point records."""
    parsed: List[Dict[str, Any]] = []
    dropped_invalid = 0

    for idx, feat in enumerate(raw_features):
        attrs = feat.get("attributes") or {}
        geom = feat.get("geometry") or {}
        lon = geom.get("x")
        lat = geom.get("y")
        if lat is None or lon is None:
            dropped_invalid += 1
            continue
        lat_f, lon_f = float(lat), float(lon)
        if not in_caribbean_box(lat_f, lon_f):
            dropped_invalid += 1
            continue

        scale = str(feat.get("chart_scale") or "general").lower()
        objnam = (attrs.get("OBJNAM") or "").strip() or None
        inform = (attrs.get("INFORM") or "").strip()
        valsou = attrs.get("VALSOU")
        depth_m: Optional[float] = None
        if valsou is not None:
            try:
                v = float(valsou)
                if 0.0 <= v < 10000.0:
                    depth_m = round(v, 2)
            except (TypeError, ValueError):
                depth_m = None
        if depth_m is None and inform:
            m_m = _ENC_INFORM_M_RE.search(inform)
            if m_m:
                depth_m = round(float(m_m.group(1)), 2)
            else:
                m_ft = _ENC_INFORM_FT_RE.search(inform)
                if m_ft:
                    depth_m = round(float(m_ft.group(1)) * 0.3048, 2)

        raw_cat = (attrs.get("CATWRK") or "").strip().lower()
        catwrk = _ENC_CATWRK_MAP.get(raw_cat)
        watlev_raw = attrs.get("WATLEV")
        watlev = _ENC_WATLEV_MAP.get(int(watlev_raw)) if watlev_raw is not None else None
        dsnm = (attrs.get("DSNM") or "").strip()

        # Filter non-vessel generic OBJNAM like 'P/C' or 'DtoN2' from being treated as vessel names
        norm = normalize_vessel_name(objnam)
        clean_name = objnam if is_specific_vessel_name(norm, allow_single_word=True) else None

        parsed.append({
            "_scale_rank": ENC_SCALE_PRIORITY.get(scale, 9),
            "_has_depth": 0 if depth_m is not None else 1,
            "_has_name": 0 if clean_name is not None else 1,
            "source": "noaa_enc",
            "source_id": f"enc:{scale}:{dsnm or idx}:{round(lat_f, 4)},{round(lon_f, 4)}",
            "vessel_name": clean_name,
            "norm_name": norm if clean_name else "",
            "wreck_lat": round(lat_f, 6),
            "wreck_lon": round(lon_f, 6),
            "loss_year": None,
            "reported_depth_m": depth_m,
            "reported_depth_source": "noaa_enc" if depth_m is not None else None,
            "noaa_wreck_category": catwrk,
            "noaa_water_level": watlev,
            "noaa_position_quality": None,
            "vessel_type_hint": None,
            "cause_of_loss": None,
            "tonnage": None,
            "enwiki_title": None,
            "wikidata_qid": None,
            "nationality": None,
            "casualty_fate": None,
            "macro_archetype": None,
        })

    # Sort best-quality ENC observations first: named > sounded > highest chart resolution (harbour > general)
    parsed.sort(key=lambda r: (r["_has_name"], r["_has_depth"], r["_scale_rank"]))

    kept: List[Dict[str, Any]] = []
    if parsed:
        lats = np.array([r["wreck_lat"] for r in parsed], dtype=np.float64)
        lons = np.array([r["wreck_lon"] for r in parsed], dtype=np.float64)
        ecef = _latlon_to_unit_ecef(lats, lons)
        tree = cKDTree(ecef)
        chord = _km_to_unit_chord(dedup_radius_m / 1000.0)
        consumed = np.zeros(len(parsed), dtype=bool)

        for i, rec in enumerate(parsed):
            if consumed[i]:
                continue
            nbrs = tree.query_ball_point(ecef[i], r=chord)
            for j in nbrs:
                if j == i or consumed[j]:
                    continue
                other = parsed[j]
                # Backfill any missing fields from overlapping chart scale
                if rec["reported_depth_m"] is None and other["reported_depth_m"] is not None:
                    rec["reported_depth_m"] = other["reported_depth_m"]
                    rec["reported_depth_source"] = "noaa_enc"
                if rec["noaa_wreck_category"] is None and other["noaa_wreck_category"] is not None:
                    rec["noaa_wreck_category"] = other["noaa_wreck_category"]
                if rec["noaa_water_level"] is None and other["noaa_water_level"] is not None:
                    rec["noaa_water_level"] = other["noaa_water_level"]
                consumed[j] = True
            consumed[i] = True
            rec.pop("_scale_rank", None)
            rec.pop("_has_depth", None)
            rec.pop("_has_name", None)
            kept.append(rec)

    stats = {
        "raw_total": len(raw_features),
        "dropped_invalid_coord": dropped_invalid,
        "deduped_across_scales": len(parsed) - len(kept),
        "kept": len(kept),
    }
    return kept, stats


def parse_boem_rov_records(raw_data: Any) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
    """Parse BOEM & NOAA Okeanos Explorer deep-water archaeological ROV survey shipwrecks."""
    raw_list = raw_data.get("records", raw_data) if isinstance(raw_data, dict) else (raw_data or [])
    kept: List[Dict[str, Any]] = []
    for rec in raw_list:
        try:
            la = float(rec["lat"])
            lo = float(rec["lon"])
        except (KeyError, TypeError, ValueError):
            continue
        if not in_caribbean_box(la, lo):
            continue
        name = str(rec.get("site_name") or rec.get("vessel_name") or "").strip()
        depth_val = float(rec["water_depth_m"]) if rec.get("water_depth_m") is not None else None
        kept.append({
            "source": "boem_rov",
            "source_id": f"boem:{rec.get('site_id') or normalize_vessel_name(name)}",
            "vessel_name": name or None,
            "norm_name": normalize_vessel_name(name),
            "wreck_lat": round(la, 6),
            "wreck_lon": round(lo, 6),
            "loss_year": int(rec["estimated_year"]) if rec.get("estimated_year") else None,
            "reported_depth_m": depth_val,
            "reported_depth_source": "boem_rov" if depth_val is not None else None,
            "noaa_wreck_category": "non_dangerous_wreck",
            "noaa_water_level": "always_under_water",
            "noaa_position_quality": "High",
            "vessel_type_hint": "copper_sheathed_sailing_vessel" if rec.get("copper_sheathed") else "rov_surveyed_wreck",
            "cause_of_loss": "foundered_deep",
            "tonnage": None,
            "enwiki_title": None,
            "wikidata_qid": None,
            "nationality": None,
            "casualty_fate": "foundered_deep",
            "macro_archetype": rec.get("macro_archetype"),
        })
    return kept, {"raw_total": len(raw_list), "kept": len(kept)}


def parse_wikidata_records(raw_bindings: Sequence[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
    """Aggregate and filter Wikidata SPARQL bindings into canonical Caribbean shipwreck records."""
    grouped: Dict[str, Dict[str, Any]] = defaultdict(
        lambda: {
            "tags": set(),
            "classes": set(),
            "label": "",
            "coord": "",
            "date": None,
            "dissolved": None,
            "country": None,
            "article": None,
        }
    )
    for b in raw_bindings:
        qid = b["item"]["value"].split("/")[-1]
        g = grouped[qid]
        g["tags"].add(b.get("_query_tag", "shipwreck"))
        if "classLabel" in b:
            g["classes"].add(b["classLabel"]["value"].lower())
        if not g["label"] and "itemLabel" in b:
            g["label"] = b["itemLabel"]["value"]
        if not g["coord"] and "coord" in b:
            g["coord"] = b["coord"]["value"]
        if not g["date"] and "date" in b:
            g["date"] = b["date"]["value"]
        if not g["dissolved"] and "dissolved" in b:
            g["dissolved"] = b["dissolved"]["value"]
        if not g["country"] and "countryLabel" in b:
            g["country"] = b["countryLabel"]["value"]
        if not g["article"] and "article" in b:
            g["article"] = b["article"]["value"]

    records: List[Dict[str, Any]] = []
    stats = {
        "raw_unique_qids": len(grouped),
        "dropped_museum_or_non_wreck": 0,
        "dropped_invalid_coord": 0,
        "kept": 0,
    }
    for qid, g in grouped.items():
        if qid in _WIKIDATA_EXCL_QIDS:
            stats["dropped_museum_or_non_wreck"] += 1
            continue
        label = (g["label"] or "").strip()
        if re.match(r"^Q\d+$", label):
            label = ""
        if label in NON_VESSEL_TITLES or _WIKIDATA_EXCL_LABEL_RE.search(label):
            stats["dropped_museum_or_non_wreck"] += 1
            continue
        if any(any(ex in cls for ex in _WIKIDATA_EXCL_CLASSES) for cls in g["classes"]):
            stats["dropped_museum_or_non_wreck"] += 1
            continue

        pt = _parse_wkt_point(g["coord"])
        if pt is None or not in_caribbean_box(pt[0], pt[1]):
            stats["dropped_invalid_coord"] += 1
            continue

        lat_f, lon_f = pt
        art = g["article"] or ""
        enwiki_title = (
            urllib.parse.unquote(art.split("/wiki/")[-1]).replace("_", " ")
            if "/wiki/" in art
            else None
        )
        loss_year = _parse_year_str(g["dissolved"]) or _parse_year_str(g["date"])

        records.append({
            "source": "wikidata",
            "source_id": f"wikidata:{qid}",
            "vessel_name": label or enwiki_title,
            "norm_name": normalize_vessel_name(label or enwiki_title),
            "wreck_lat": round(lat_f, 6),
            "wreck_lon": round(lon_f, 6),
            "loss_year": loss_year,
            "reported_depth_m": None,
            "reported_depth_source": None,
            "noaa_wreck_category": None,
            "noaa_water_level": None,
            "noaa_position_quality": None,
            "vessel_type_hint": None,
            "cause_of_loss": None,
            "tonnage": None,
            "enwiki_title": enwiki_title,
            "wikidata_qid": qid,
            "nationality": g["country"],
            "casualty_fate": None,
            "macro_archetype": None,
        })
        stats["kept"] += 1

    return records, stats


def parse_wikidata_backfill(raw_bindings: Sequence[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    """Parse exact Wikipedia->Wikidata P625 backfill bindings into a lookup keyed by lowercase enwiki title."""
    lookup: Dict[str, Dict[str, Any]] = {}
    for b in raw_bindings:
        art = b.get("article", {}).get("value", "")
        if "/wiki/" not in art:
            continue
        title = urllib.parse.unquote(art.split("/wiki/")[-1]).replace("_", " ")
        pt = _parse_wkt_point(b.get("coord", {}).get("value"))
        if pt is None or not in_caribbean_box(pt[0], pt[1]):
            continue
        qid = b.get("item", {}).get("value", "").split("/")[-1]
        yr = _parse_year_str(b.get("dissolved", {}).get("value")) or _parse_year_str(
            b.get("date", {}).get("value")
        )
        lookup[title.lower()] = {
            "wreck_lat": round(pt[0], 6),
            "wreck_lon": round(pt[1], 6),
            "wikidata_qid": qid,
            "loss_year": yr,
        }
    return lookup


def _parse_osm_depth_m(tags: Dict[str, Any]) -> Optional[float]:
    raw = tags.get("seamark:wreck:depth") or tags.get("depth")
    if raw is None:
        return None
    s = str(raw).strip().lower()
    m = re.search(r"(\d+(?:\.\d+)?)", s)
    if not m:
        return None
    val = float(m.group(1))
    if val <= 0.0 or val > 10000.0:
        return None
    if "ft" in s or "feet" in s or "'" in s:
        return round(val * 0.3048, 2)
    return round(val, 2)


def parse_osm_records(raw_elements: Sequence[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
    """Filter and parse OpenStreetMap Overpass wreck elements into canonical shipwreck records."""
    records: List[Dict[str, Any]] = []
    stats = {
        "raw_total": len(raw_elements),
        "dropped_non_ship": 0,
        "dropped_invalid_coord": 0,
        "kept": 0,
    }
    for el in raw_elements:
        tags = el.get("tags") or {}
        wtype = str(tags.get("wreck:type") or "").strip().lower()
        name = (tags.get("name") or "").strip() or None
        desc = str(tags.get("description") or "")

        if wtype in ("aircraft", "plane", "airplane", "helicopter", "train", "car"):
            stats["dropped_non_ship"] += 1
            continue
        if name and (_OSM_NON_SHIP_RE.search(name) or name in NON_VESSEL_TITLES):
            stats["dropped_non_ship"] += 1
            continue
        if not name and _OSM_NON_SHIP_RE.search(desc):
            stats["dropped_non_ship"] += 1
            continue

        lat = el.get("lat") if "lat" in el else (el.get("center") or {}).get("lat")
        lon = el.get("lon") if "lon" in el else (el.get("center") or {}).get("lon")
        if lat is None or lon is None:
            stats["dropped_invalid_coord"] += 1
            continue
        lat_f, lon_f = float(lat), float(lon)
        if not in_caribbean_box(lat_f, lon_f):
            stats["dropped_invalid_coord"] += 1
            continue

        depth_m = _parse_osm_depth_m(tags)
        loss_year = (
            _parse_year_str(tags.get("wreck:date_sunk"))
            or _parse_year_str(tags.get("end_date"))
        )
        cat_raw = str(tags.get("seamark:wreck:category") or "").strip().lower()
        catwrk = _ENC_CATWRK_MAP.get(cat_raw)

        wiki_tag = str(tags.get("wikipedia") or "").strip()
        enwiki_title = None
        if wiki_tag.lower().startswith("en:"):
            enwiki_title = wiki_tag[3:].replace("_", " ").strip()
        elif wiki_tag and ":" not in wiki_tag:
            enwiki_title = wiki_tag.replace("_", " ").strip()

        norm = normalize_vessel_name(name)
        clean_name = name if is_specific_vessel_name(norm, allow_single_word=True) else None

        records.append({
            "source": "osm",
            "source_id": f"osm:{el.get('type', 'node')}/{el.get('id')}",
            "vessel_name": clean_name,
            "norm_name": norm if clean_name else "",
            "wreck_lat": round(lat_f, 6),
            "wreck_lon": round(lon_f, 6),
            "loss_year": loss_year,
            "reported_depth_m": depth_m,
            "reported_depth_source": "osm" if depth_m is not None else None,
            "noaa_wreck_category": catwrk,
            "noaa_water_level": None,
            "noaa_position_quality": None,
            "vessel_type_hint": None,
            "cause_of_loss": None,
            "tonnage": None,
            "enwiki_title": enwiki_title,
            "wikidata_qid": (tags.get("wikidata") or "").strip() or None,
            "nationality": None,
            "casualty_fate": None,
            "macro_archetype": None,
        })
        stats["kept"] += 1

    return records, stats


def backfill_wikipedia_coordinates(
    wiki_records: List[Dict[str, Any]],
    wikidata_backfill: Dict[str, Dict[str, Any]],
    wikidata_records: Sequence[Dict[str, Any]],
    osm_records: Sequence[Dict[str, Any]],
    awois_records: Sequence[Dict[str, Any]],
    marine_checker: Any = None,
) -> Dict[str, int]:
    """Backfill missing wreck_lat/lon on cleaned Wikipedia records using verified external entity links.

    Matching hierarchy (zero speculative single-word guesses):
      1. Exact English Wikipedia title match in Wikidata P625 backfill / Wikidata catalog
      2. Exact English Wikipedia tag match in OpenStreetMap
      3. High-confidence NOAA AWOIS match: specific multi-word or hull-code vessel name AND
         (year within ±2 yrs if both known, OR unique AWOIS record for post-1900 vessel)
    """
    wd_by_title: Dict[str, Dict[str, Any]] = dict(wikidata_backfill)
    for r in wikidata_records:
        if r.get("enwiki_title"):
            wd_by_title.setdefault(
                r["enwiki_title"].lower(),
                {
                    "wreck_lat": r["wreck_lat"],
                    "wreck_lon": r["wreck_lon"],
                    "wikidata_qid": r.get("wikidata_qid"),
                    "loss_year": r.get("loss_year"),
                },
            )

    osm_by_title: Dict[str, Dict[str, Any]] = {}
    for r in osm_records:
        if r.get("enwiki_title"):
            osm_by_title.setdefault(r["enwiki_title"].lower(), r)

    awois_by_norm: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in awois_records:
        nm = r.get("norm_name") or ""
        if is_specific_vessel_name(nm, allow_single_word=False):
            awois_by_norm[nm].append(r)

    counts = {"already_geocoded": 0, "wikidata": 0, "osm": 0, "noaa_awois": 0, "still_missing": 0}

    def _is_valid_marine(lat: float, lon: float) -> bool:
        if not in_caribbean_box(lat, lon):
            return False
        if marine_checker is not None:
            return bool(marine_checker(lat, lon))
        return True

    for rec in wiki_records:
        if rec.get("wreck_lat") is not None and rec.get("wreck_lon") is not None:
            rec["coord_source"] = "wikipedia"
            counts["already_geocoded"] += 1
            continue

        title_key = (rec.get("title") or "").strip().lower()

        # 1. Exact Wikidata P625 match by Wikipedia article title
        wd_hit = wd_by_title.get(title_key)
        if wd_hit and _is_valid_marine(wd_hit["wreck_lat"], wd_hit["wreck_lon"]):
            rec["wreck_lat"] = wd_hit["wreck_lat"]
            rec["wreck_lon"] = wd_hit["wreck_lon"]
            rec["coord_source"] = "wikidata"
            counts["wikidata"] += 1
            continue

        # 2. Exact OSM wikipedia=en:... tag match
        osm_hit = osm_by_title.get(title_key)
        if osm_hit and _is_valid_marine(osm_hit["wreck_lat"], osm_hit["wreck_lon"]):
            rec["wreck_lat"] = osm_hit["wreck_lat"]
            rec["wreck_lon"] = osm_hit["wreck_lon"]
            rec["coord_source"] = "osm"
            if rec.get("water_depth_m") is None and osm_hit.get("reported_depth_m") is not None:
                rec["water_depth_m"] = osm_hit["reported_depth_m"]
            counts["osm"] += 1
            continue

        # 3. Conservative NOAA AWOIS match (specific multi-word or hull-code vessel name + year sanity)
        norm = normalize_vessel_name(rec.get("vessel_name") or rec.get("title"))
        w_yr = _parse_year_str(rec.get("loss_year"))
        candidates = awois_by_norm.get(norm, [])
        best_awois = None
        for cand in candidates:
            if not _is_valid_marine(cand["wreck_lat"], cand["wreck_lon"]):
                continue
            c_yr = cand.get("loss_year")
            if w_yr is not None and c_yr is not None:
                if abs(w_yr - c_yr) <= 2:
                    best_awois = cand
                    break
            elif len(candidates) == 1 and (w_yr is None or w_yr >= 1900):
                # Require strong vessel-name specificity (>= 2 words or hull code) and single unique AWOIS record
                best_awois = cand
                break

        if best_awois is not None:
            rec["wreck_lat"] = best_awois["wreck_lat"]
            rec["wreck_lon"] = best_awois["wreck_lon"]
            rec["coord_source"] = "noaa_awois"
            if rec.get("water_depth_m") is None and best_awois.get("reported_depth_m") is not None:
                rec["water_depth_m"] = best_awois["reported_depth_m"]
            counts["noaa_awois"] += 1
            continue

        rec["coord_source"] = "missing"
        counts["still_missing"] += 1

    return counts


def _merge_record_into(master: Dict[str, Any], other: Dict[str, Any]) -> None:
    """Merge non-conflicting provenance and missing attributes from `other` into `master`."""
    master["_sources_set"].add(other["source"])
    master["_source_ids"].append(other["source_id"])

    if not master.get("vessel_name") and other.get("vessel_name"):
        master["vessel_name"] = other["vessel_name"]
        master["norm_name"] = other.get("norm_name") or normalize_vessel_name(other["vessel_name"])

    if master.get("loss_year") is None and other.get("loss_year") is not None:
        master["loss_year"] = other["loss_year"]

    # Prefer higher-priority reported depth source (archival > noaa_awois > noaa_enc > osm)
    other_depth = other.get("reported_depth_m")
    if other_depth is not None:
        cur_src = master.get("reported_depth_source") or "missing"
        oth_src = other.get("reported_depth_source") or "missing"
        if master.get("reported_depth_m") is None or (
            DEPTH_SOURCE_PRIORITY.get(oth_src, 9) < DEPTH_SOURCE_PRIORITY.get(cur_src, 9)
        ):
            master["reported_depth_m"] = other_depth
            master["reported_depth_source"] = oth_src

    for field in (
        "noaa_wreck_category",
        "noaa_water_level",
        "noaa_position_quality",
        "vessel_type_hint",
        "cause_of_loss",
        "tonnage",
        "enwiki_title",
        "wikidata_qid",
        "nationality",
        "casualty_fate",
        "macro_archetype",
    ):
        if master.get(field) is None and other.get(field) is not None:
            master[field] = other[field]


def merge_multi_source_wrecks(
    candidates: Sequence[Dict[str, Any]],
    spatial_dedup_m: float = 250.0,
    name_dedup_km: float = 15.0,
) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
    """Deduplicate and merge canonical shipwreck records across all 5 sources.

    Priority order: wikipedia > wikidata > osm > noaa_awois > noaa_enc.
    Pass 1 merges exact enwiki_title matches (any distance <= 50 km) and spatial proximity <= `spatial_dedup_m`.
    Pass 2 merges matching specific vessel names within `name_dedup_km` with compatible loss years (±2 yrs).
    """
    ordered = sorted(
        (dict(r) for r in candidates),
        key=lambda r: (
            SOURCE_PRIORITY.get(r["source"], 9),
            0 if r.get("vessel_name") else 1,
            0 if r.get("reported_depth_m") is not None else 1,
        ),
    )
    for rec in ordered:
        rec["_sources_set"] = {rec["source"]}
        rec["_source_ids"] = [rec["source_id"]]
        rec["primary_source"] = rec["source"]

    n = len(ordered)
    if n == 0:
        return [], {"input_candidates": 0, "merged_spatial": 0, "merged_title_or_name": 0, "final_unique": 0}

    lats = np.array([r["wreck_lat"] for r in ordered], dtype=np.float64)
    lons = np.array([r["wreck_lon"] for r in ordered], dtype=np.float64)
    ecef = _latlon_to_unit_ecef(lats, lons)
    tree = cKDTree(ecef)

    consumed = np.zeros(n, dtype=bool)
    merged_spatial = 0
    merged_title_or_name = 0

    # Index by exact enwiki_title and by specific normalized vessel name for fast lookup
    title_to_masters: Dict[str, int] = {}
    name_to_masters: Dict[str, List[int]] = defaultdict(list)

    r_spatial_chord = _km_to_unit_chord(spatial_dedup_m / 1000.0)
    masters: List[Dict[str, Any]] = []

    for i in range(n):
        if consumed[i]:
            continue
        rec = ordered[i]

        # Check if an existing higher-priority master has the exact same enwiki_title (within 50 km)
        title_key = (rec.get("enwiki_title") or "").strip().lower()
        if title_key and title_key in title_to_masters:
            m_idx = title_to_masters[title_key]
            m_rec = ordered[m_idx]
            d_km = haversine_distance_m(m_rec["wreck_lat"], m_rec["wreck_lon"], rec["wreck_lat"], rec["wreck_lon"]) / 1000.0
            if d_km <= 50.0:
                _merge_record_into(m_rec, rec)
                consumed[i] = True
                merged_title_or_name += 1
                continue

        # Check if an existing higher-priority master shares a specific normalized vessel name within name_dedup_km
        norm = rec.get("norm_name") or ""
        if is_specific_vessel_name(norm, allow_single_word=True) and norm in name_to_masters:
            matched_master_idx = None
            for m_idx in name_to_masters[norm]:
                m_rec = ordered[m_idx]
                d_km = haversine_distance_m(m_rec["wreck_lat"], m_rec["wreck_lon"], rec["wreck_lat"], rec["wreck_lon"]) / 1000.0
                if d_km > name_dedup_km:
                    continue
                y1, y2 = m_rec.get("loss_year"), rec.get("loss_year")
                if y1 is not None and y2 is not None and abs(int(y1) - int(y2)) > 2:
                    continue
                matched_master_idx = m_idx
                break
            if matched_master_idx is not None:
                _merge_record_into(ordered[matched_master_idx], rec)
                consumed[i] = True
                merged_title_or_name += 1
                continue

        # Otherwise this record becomes a canonical master: absorb all spatial neighbors <= spatial_dedup_m
        consumed[i] = True
        nbrs = tree.query_ball_point(ecef[i], r=r_spatial_chord)
        for j in nbrs:
            if j <= i or consumed[j]:
                continue
            other = ordered[j]
            # Never merge two distinct explicitly named vessels (even when archival coords are rounded to same grid point)
            n1 = rec.get("norm_name") or ""
            n2 = other.get("norm_name") or ""
            if n1 and n2 and n1 != n2:
                continue
            _merge_record_into(rec, other)
            consumed[j] = True
            merged_spatial += 1

        if title_key:
            title_to_masters.setdefault(title_key, i)
        if is_specific_vessel_name(norm, allow_single_word=True):
            name_to_masters[norm].append(i)
        masters.append(rec)

    # Finalize provenance fields
    final: List[Dict[str, Any]] = []
    for rec in masters:
        srcs = sorted(rec.pop("_sources_set"), key=lambda s: SOURCE_PRIORITY.get(s, 9))
        sids = rec.pop("_source_ids")
        rec["sources"] = "+".join(srcs)
        rec["source_count"] = len(srcs)
        rec["source_ids"] = ";".join(sids[:8])
        rec.pop("source", None)
        final.append(rec)

    stats = {
        "input_candidates": n,
        "merged_spatial": merged_spatial,
        "merged_title_or_name": merged_title_or_name,
        "final_unique": len(final),
    }
    return final, stats
