"""Caribbean and Western Atlantic maritime gazetteer for archival casualty geocoding.

Maps historical place descriptions (reefs, banks, harbors, passages, islands, and coastal
waters) to offshore/marine WGS84 coordinates with explicit spatial uncertainty radii
(`precision_km`) and epistemic provenance tiers (`epistemic_tier`: 2 for specific bays,
harbors, and reefs <= 15 km; 3 for islands, straits, and sub-basins > 15 km).

Gazetteer matches are kept strictly distinct from charted/archaeological coordinates via
`coord_source = "gazetteer"` so regional historical records can receive NOAA ETOPO1 and
IBTrACS environmental covariates without introducing centroid artifacts into precise spatial
shipwreck catalogs.
"""

from dataclasses import dataclass
import re
from typing import Dict, List, Optional, Tuple
import unicodedata


@dataclass(frozen=True)
class GazetteerEntry:
    """Curated marine/coastal reference location in the Caribbean & Western Atlantic."""

    canonical_name: str
    lat: float
    lon: float
    precision_km: float
    aliases: Tuple[str, ...]

    @property
    def epistemic_tier(self) -> int:
        return 2 if self.precision_km <= 15.0 else 3


@dataclass(frozen=True)
class GazetteerMatch:
    """Resolved archival gazetteer match with provenance metadata."""

    canonical_name: str
    lat: float
    lon: float
    precision_km: float
    epistemic_tier: int
    matched_field: str  # "lkp_description" or "evidence_quote"
    matched_alias: str


def _normalize_text(text: str) -> str:
    """Fold Unicode accents, smart quotes, and whitespace to lowercase ASCII."""
    nfkd = unicodedata.normalize("NFKD", text)
    ascii_txt = nfkd.encode("ascii", "ignore").decode("ascii")
    ascii_txt = ascii_txt.replace("'", "'").replace("`", "'").replace("\u2019", "'")
    return re.sub(r"\s+", " ", ascii_txt).strip().lower()


# Phrases indicating a loss outside the Caribbean/W-Atlantic study box (8..36N, -99..-54W)
# or an ambiguous open-ocean voyage that must NOT be pinned to a departure/destination port.
OUT_OF_BASIN_PATTERNS: Tuple[re.Pattern[str], ...] = tuple(
    re.compile(p, re.IGNORECASE)
    for p in (
        r"\bliverpool\b(?!.*\blost at\b)(?!.*\bwrecked\b)",
        r"\bbaltimore\b",
        r"\bsandy hook\b",
        r"\bmaransquam\b",
        r"\bdemerara\b",
        r"\bcaroband bank\b",
        r"\bflorida island\b",  # Solomon Islands, South Pacific
        r"\bdelaware river\b",
        r"\bfort mifflin\b",
        r"\bsomewhere along\b",
        r"\bstone fleet\b",
        r"\b840\s*mi\b",
        r"\b375\s*miles?\s+west\b",
        r"\bnorth atlantic(?: ocean)?,\s*en route\b",
        r"\batlantic ocean,\s*en route\b",
        r"\boff\s+virginia\b",
        r"\ben route\s+from\b.*\bto\s+(?:england|britain|liverpool|london|france|new york|boston)\b",
    )
)

# Context trigger required when falling back to narrative `evidence_quote` (prevents matching
# departure/destination ports in phrases like "sailing from Jamaica to Liverpool").
EVIDENCE_LOSS_CONTEXT_RE = re.compile(
    r"(?:"
    r"\b(?:lost|wrecked|sank|sunk|foundered|grounded|ran aground|driven ashore|driven onshore|"
    r"condemned|capsized|burnt|burned|destroyed|scuttled|disappeared|stranded|"
    r"abandoned|drowned|struck(?:\s+a\s+reef)?)\b"
    r"|\b(?:1919\s+florida\s+keys|1926\s+miami|great\s+barbados)\s+hurricane\b"
    r")",
    re.IGNORECASE,
)

_VOYAGE_PREPOSITION_RE = re.compile(
    r"\b(?:from|for|to|toward|towards|bound\s+for|en\s+route\s+to)(?:\s+the)?\s+$",
    re.IGNORECASE,
)


# Curated Caribbean & Western Atlantic marine/coastal gazetteer.
# Every coordinate sits in coastal or offshore marine water inside (8..36N, -99..-54W).
MARITIME_GAZETTEER: Tuple[GazetteerEntry, ...] = (
    # --- Florida Keys, Dry Tortugas & South Florida ---
    GazetteerEntry("Marquesas Keys & New Ground Reef, FL", 24.58, -82.25, 10.0, ("new ground reef", "marquesas keys", "atocha wreck site")),
    GazetteerEntry("Sand Key Reef, FL", 24.44, -81.95, 8.0, ("sand key lighthouse", "sand key")),
    GazetteerEntry("Key West Harbor & Approaches, FL", 24.52, -81.82, 8.0, ("north beach basin, key west", "cotteral bay", "key west", "thompson's island")),
    GazetteerEntry("Dry Tortugas & Garden Key, FL", 24.63, -82.89, 10.0, ("dry tortugas", "garden key")),
    GazetteerEntry("Bahia Honda Key, FL", 24.64, -81.27, 8.0, ("bahia honda key", "bahia honda")),
    GazetteerEntry("Key Largo & Carysfort Reef, FL", 25.18, -80.22, 10.0, ("carysfort reef", "key largo", "orange cay")),
    GazetteerEntry("Florida Keys Reef Tract, FL", 24.72, -80.85, 35.0, ("1919 florida keys hurricane", "florida keys")),
    GazetteerEntry("Miami & Biscayne Coast, FL", 25.75, -80.10, 12.0, ("1926 miami hurricane", "miami")),
    GazetteerEntry("Hillsboro Inlet / Pompano Coast, FL", 26.35, -80.05, 12.0, ("hillsboro inlet", "pompano beach")),
    GazetteerEntry("Indian River Inlet, FL", 27.47, -80.26, 10.0, ("indian river inlet",)),
    GazetteerEntry("Cape Canaveral Shoals, FL", 28.45, -80.48, 14.0, ("cape canaveral",)),
    GazetteerEntry("St. Augustine Approaches, FL", 29.89, -81.25, 12.0, ("saint augustine", "st. augustine", "st augustine")),
    # --- Northern Gulf of Mexico (FL Panhandle, AL, MS, LA, TX) ---
    GazetteerEntry("Apalachee Bay & Dog Island, FL", 29.78, -84.60, 12.0, ("dog island", "apalachee bay", "st. george's island", "st george island", "deadmans bay")),
    GazetteerEntry("Port St. Joe / Cape San Blas, FL", 29.78, -85.40, 12.0, ("port st. joe", "port st joe")),
    GazetteerEntry("Destin / Fort Walton Coast, FL", 30.35, -86.55, 15.0, ("fort walton beach", "crestview-fort walton", "destin")),
    GazetteerEntry("Pensacola Bay & Bar, FL", 30.31, -87.30, 10.0, ("pensacola bay", "pensacola harbor", "pensacola", "blackwater river", "santa rosa county")),
    GazetteerEntry("Mobile Bay & Fort Morgan, AL", 30.22, -88.03, 10.0, ("mobile bay", "fort morgan", "mobile point", "dauphin island", "off mobile")),
    GazetteerEntry("Mississippi Sound & Gulfport, MS", 30.30, -89.08, 15.0, ("mississippi sound", "gulfport", "bay st louis", "bay st. louis")),
    GazetteerEntry("Lake Pontchartrain, LA", 30.18, -90.10, 15.0, ("lake pontchartrain",)),
    GazetteerEntry("Mississippi River Delta / Balize, LA", 29.02, -89.10, 15.0, ("balize", "mouth of the mississippi", "gulf outlet canal", "mrgo", "mccalls flat", "mississippi river", "new orleans")),
    GazetteerEntry("Sabine Pass, TX/LA", 29.66, -93.83, 10.0, ("sabine pass",)),
    GazetteerEntry("Galveston Bay & Bar, TX", 29.32, -94.70, 12.0, ("galveston harbor", "red fish bar", "bird key, off galveston", "galveston")),
    GazetteerEntry("Brazos River Entrance / Freeport, TX", 28.86, -95.28, 10.0, ("brazos river", "freeport, texas")),
    GazetteerEntry("Matagorda Bay / Palacios, TX", 28.58, -96.22, 12.0, ("palacios, texas", "matagorda")),
    GazetteerEntry("South Padre Island Offshore, TX", 26.25, -96.95, 15.0, ("south padre island", "padre island")),
    # --- Southeast US Atlantic Coast (GA, SC, NC) ---
    GazetteerEntry("Savannah Approaches, GA", 31.98, -80.78, 12.0, ("savannah river", "savannah, georgia", "off savannah")),
    GazetteerEntry("Georgia Coast", 31.35, -81.10, 45.0, ("georgia coast",)),
    GazetteerEntry("Charleston Harbor & Bar, SC", 32.72, -79.82, 10.0, ("charleston harbor", "cumming's flats", "charleston, south carolina", "charleston")),
    GazetteerEntry("Cape Fear Approaches, NC", 33.82, -77.95, 15.0, ("cape fear",)),
    GazetteerEntry("Cape Hatteras Shoals, NC", 34.98, -75.52, 20.0, ("cape hatteras",)),
    # --- Bermuda ---
    GazetteerEntry("Castle Harbour, Bermuda", 32.33, -64.68, 6.0, ("castle harbour, bermuda",)),
    GazetteerEntry("Bermuda Reefs & Approaches", 32.35, -64.82, 22.0, ("bermuda",)),
    # --- Bahamas & Turks and Caicos ---
    GazetteerEntry("Grand Bahama / Port Lucaya, Bahamas", 26.50, -78.64, 12.0, ("port lucaya", "grand bahama", "grand bahamas")),
    GazetteerEntry("Little Bahama Bank, Bahamas", 26.85, -78.25, 35.0, ("little bahama bank", "great sale key")),
    GazetteerEntry("Abaco Islands, Bahamas", 26.55, -76.95, 25.0, ("abaco islands", "abaco")),
    GazetteerEntry("Nassau & New Providence, Bahamas", 25.09, -77.38, 10.0, ("clifton wall", "porpoise rocks", "rose island", "nassau", "new providence")),
    GazetteerEntry("Eleuthera Island, Bahamas", 25.15, -76.02, 22.0, ("james point, eleuthera", "eleuthera")),
    GazetteerEntry("Cat Island, Bahamas", 24.30, -75.34, 20.0, ("cat island",)),
    GazetteerEntry("San Salvador / Watling Island, Bahamas", 24.05, -74.38, 15.0, ("watling key", "watland island", "san salvador")),
    GazetteerEntry("Conception Island & Crooked Island Passage", 23.10, -74.45, 25.0, ("conception island", "crooked island passage", "crooked island")),
    GazetteerEntry("Old Bahama Channel & Cay Verde", 22.15, -75.35, 30.0, ("old bahama channel", "cay verde")),
    GazetteerEntry("Mayaguana Island, Bahamas", 22.28, -72.92, 18.0, ("mayaguana", "mariguana")),
    GazetteerEntry("Hogsty Reef, Southern Bahamas", 21.68, -73.83, 10.0, ("hogsty reef", "hog sties", "hogties")),
    GazetteerEntry("Great Inagua, Bahamas", 20.92, -73.70, 20.0, ("heneagea", "inagua")),
    GazetteerEntry("Providenciales & West Caicos", 21.75, -72.42, 18.0, ("providenciales", "west caicos")),
    GazetteerEntry("Endymion Rock, Turks Islands", 21.12, -71.30, 10.0, ("endymion rock",)),
    GazetteerEntry("Turks & Caicos Islands", 21.65, -71.65, 30.0, ("turks island", "turks islands", "caicos islands", "turks & caicos", "caicos")),
    GazetteerEntry("Bahamas Archipelago", 24.30, -76.40, 75.0, ("bahama banks", "the bahamas", "bahamas")),
    # --- Cuba ---
    GazetteerEntry("Havana Harbor & Approaches, Cuba", 23.16, -82.36, 8.0, ("havana arsenal", "havana harbour", "havana harbor", "havana")),
    GazetteerEntry("Mariel Harbor, Cuba", 23.06, -82.76, 6.0, ("port of mariel", "mariel")),
    GazetteerEntry("Bahia Honda, Cuba", 22.99, -83.17, 8.0, ("honda bay, cuba",)),
    GazetteerEntry("Santa Cruz del Norte, Cuba", 23.18, -81.92, 10.0, ("santa cruz del norte",)),
    GazetteerEntry("Colorados Reefs, Western Cuba", 22.50, -84.42, 25.0, ("colorados", "colerados")),
    GazetteerEntry("Cape Corrientes, Cuba", 21.74, -84.53, 12.0, ("cape corrientes",)),
    GazetteerEntry("Isla de la Juventud / Isle of Pines, Cuba", 21.52, -83.22, 22.0, ("isla of pines", "isle of pines", "isla de la juventud")),
    GazetteerEntry("Jardines de la Reina, Cuba", 20.72, -78.95, 25.0, ("jardines de la reina", "padro kay")),
    GazetteerEntry("Pasa Buenavista / Northern Cays, Cuba", 22.55, -78.85, 20.0, ("pasa buenavista", "roman key", "cayo blanco")),
    GazetteerEntry("Nipe Bay, Cuba", 20.80, -75.60, 10.0, ("nipe bay",)),
    GazetteerEntry("Cabo Maisi, Eastern Cuba", 20.25, -74.08, 12.0, ("cabo maysi", "cabo maisi")),
    GazetteerEntry("Santiago de Cuba & Daiquiri, Cuba", 19.95, -75.86, 10.0, ("santiago de cuba", "daiquiri, cuba")),
    GazetteerEntry("Northern Coast of Cuba", 23.25, -80.30, 55.0, ("off northern cuba",)),
    GazetteerEntry("Cuban Coastal Waters", 21.50, -79.80, 75.0, ("off cuba", "cuba")),
    # --- Jamaica & Cayman Islands ---
    GazetteerEntry("Port Royal & Kingston Harbor, Jamaica", 17.92, -76.84, 6.0, ("port royal", "king's yard, jamaica", "kingston, jamaica", "kingston")),
    GazetteerEntry("Morant Bay & Morant Cays, Jamaica", 17.60, -76.10, 15.0, ("morant keys", "morant bay", "rocky point, near morant bay")),
    GazetteerEntry("Montego Bay, Jamaica", 18.49, -77.94, 8.0, ("montego bay",)),
    GazetteerEntry("St. Ann's Bay, Jamaica", 18.46, -77.20, 8.0, ("st anne's bay", "st. ann's bay")),
    GazetteerEntry("Annotto Bay, Jamaica", 18.29, -76.77, 8.0, ("annotto bay",)),
    GazetteerEntry("Grand Cayman & George Town", 19.30, -81.40, 12.0, ("cayman wall", "east end of grand cayman", "grand cayman", "george town")),
    GazetteerEntry("Cayman Islands Waters", 19.35, -80.85, 30.0, ("cayman islands",)),
    GazetteerEntry("Jamaican Waters", 17.75, -77.40, 40.0, ("jamaica",)),
    # --- Hispaniola (Haiti & Dominican Republic) & Silver Bank ---
    GazetteerEntry("Silver Bank, North of Hispaniola", 20.55, -69.70, 22.0, ("silver bank", "silver cays")),
    GazetteerEntry("Cap-Haitien / Cap Francois, Haiti", 19.80, -72.18, 10.0, ("cap-haitien", "cap francois", "caracole reef", "lafolle reef")),
    GazetteerEntry("Gonaives Bay, Haiti", 19.44, -72.78, 8.0, ("gonaives",)),
    GazetteerEntry("Jean-Rabel / Windward Passage, Haiti", 19.95, -73.25, 12.0, ("jean-rabel", "cape dame maria")),
    GazetteerEntry("Port-au-Prince Bay, Haiti", 18.56, -72.38, 10.0, ("port-au-prince",)),
    GazetteerEntry("Ile-a-Vache & Aux Cayes, Haiti", 18.08, -73.70, 12.0, ("ile-a-vache", "isle of ash", "aux cayes")),
    GazetteerEntry("Jacmel Harbor, Haiti", 18.18, -72.54, 8.0, ("jacmel",)),
    GazetteerEntry("Puerto Plata, Dominican Republic", 19.83, -70.69, 10.0, ("puerto plata", "port-au-platt")),
    GazetteerEntry("Cape Engano / Mona Passage, DR", 18.60, -68.25, 15.0, ("cape engano",)),
    GazetteerEntry("Catalina Island & Nizao, DR", 18.30, -69.25, 18.0, ("catalina island, dominican republic", "nizao")),
    GazetteerEntry("Haiti Coastal Waters", 18.80, -73.30, 45.0, ("off the coast of haiti", "haiti", "saint-dominigue", "saint domingue")),
    GazetteerEntry("Hispaniola / Santo Domingo Waters", 18.40, -69.85, 55.0, ("santo domingo", "san domingo", "saint domingo", "hispaniola")),
    # --- Puerto Rico & Virgin Islands ---
    GazetteerEntry("Mona Island & Mona Passage, PR", 18.10, -67.80, 15.0, ("mona island", "mona passage")),
    GazetteerEntry("San Juan Approaches, PR", 18.49, -66.12, 10.0, ("san juan, puerto rico", "san juan")),
    GazetteerEntry("Vieques Island, PR", 18.06, -65.45, 12.0, ("vieques",)),
    GazetteerEntry("Puerto Rico Waters", 18.55, -66.50, 35.0, ("puerto rico",)),
    GazetteerEntry("Anegada Reefs, BVI", 18.68, -64.28, 12.0, ("anegada reefs", "anegada")),
    GazetteerEntry("Tortola & Road Town, BVI", 18.40, -64.60, 10.0, ("road town", "tortola")),
    GazetteerEntry("St. John / Coral Bay, USVI", 18.31, -64.68, 8.0, ("coral bay, off saint john", "saint john, u.s. virgin")),
    GazetteerEntry("St. Thomas, USVI", 18.31, -64.93, 10.0, ("st thomas", "saint thomas")),
    GazetteerEntry("St. Croix, USVI", 17.68, -64.72, 12.0, ("st croix", "saint croix")),
    GazetteerEntry("British & US Virgin Islands", 18.30, -64.62, 22.0, ("british virgin islands", "virgin islands")),
    # --- Lesser Antilles & Southern Caribbean ---
    GazetteerEntry("St. Martin / Philipsburg", 18.00, -63.05, 8.0, ("philipsburg", "st. martin", "st martin")),
    GazetteerEntry("Barbuda Reefs", 17.65, -61.88, 15.0, ("barbuda",)),
    GazetteerEntry("Antigua & English Harbour", 16.98, -61.78, 15.0, ("rat island, antigua", "tank bay", "antigua")),
    GazetteerEntry("Saint Kitts", 17.26, -62.82, 12.0, ("saint kitts", "st. kitts")),
    GazetteerEntry("Nevis", 17.12, -62.66, 12.0, ("nevis",)),
    GazetteerEntry("Montserrat", 16.72, -62.26, 12.0, ("montserrat",)),
    GazetteerEntry("Iles des Saintes / Petit-Terre, Guadeloupe", 15.85, -61.55, 12.0, ("iles des saintes", "petit-terre")),
    GazetteerEntry("Guadeloupe & Pointe-a-Pitre", 16.20, -61.50, 18.0, ("point-a-pitre", "pointe-a-pitre", "baie-mahault", "carret island", "guadeloupe")),
    GazetteerEntry("Dominica", 15.35, -61.45, 15.0, ("dominica",)),
    GazetteerEntry("Martinique", 14.60, -61.15, 18.0, ("martinique",)),
    GazetteerEntry("Saint Lucia", 13.92, -61.12, 15.0, ("saint lucia", "st. lucia")),
    GazetteerEntry("Saint Vincent & Kingstown", 13.14, -61.24, 12.0, ("kingstown harbour", "st. vincent", "saint vincent")),
    GazetteerEntry("Barbados, Carlisle Bay & Cobblers Reef", 13.08, -59.62, 14.0, ("carlisle bay", "bridgetown", "cobblers' rocks", "kendal point", "great barbados hurricane", "barbados")),
    GazetteerEntry("Grenada & Boss Reef", 12.02, -61.80, 14.0, ("irvin's bay", "boss reef", "maurice bishop", "grenada")),
    GazetteerEntry("Tobago", 11.15, -60.68, 15.0, ("tobago",)),
    GazetteerEntry("Trinidad & Gulf of Paria", 10.64, -61.55, 18.0, ("port of spain", "parasol rocks", "desert rock", "trinidad")),
    GazetteerEntry("Curacao", 12.10, -68.96, 15.0, ("curacao",)),
    GazetteerEntry("Venezuelan Caribbean Coast", 11.20, -66.80, 55.0, ("venezuela",)),
    # --- Western Caribbean, Mexico, Central America & Colombia ---
    GazetteerEntry("Tampico & Tuxpan Reef, Mexico", 21.50, -97.25, 20.0, ("tuxpan reef", "tampico")),
    GazetteerEntry("Veracruz, Point Lizardo & Alvarado, Mexico", 19.12, -95.92, 18.0, ("point lizardo", "veracruz", "alvarado, mexico")),
    GazetteerEntry("Alacranes Reef, Campeche Bank", 22.45, -89.70, 14.0, ("alacran reef", "alacranes reef")),
    GazetteerEntry("Cayos Arcas, Campeche Bank", 20.20, -91.97, 10.0, ("cayos arcas", "bajo de las areas", "bajo de las arcas")),
    GazetteerEntry("Sisal & Northern Yucatan, Mexico", 21.24, -90.05, 15.0, ("sisal, yucatan",)),
    GazetteerEntry("Cozumel & Yucatan Channel", 20.55, -86.65, 25.0, ("cozumel", "yucatan channel", "yucatan peninsula")),
    GazetteerEntry("Belize Barrier & Lighthouse Reef", 17.20, -87.55, 18.0, ("tobacco caye", "tobacco key", "lighthouse reef", "southern four keys", "belize")),
    GazetteerEntry("Roatan, Guanaja & Bay of Honduras", 16.45, -86.10, 28.0, ("roatan", "guanaja", "bay of honduras", "coast of honduras", "honduras")),
    GazetteerEntry("Chagres River Entrance, Panama", 9.33, -80.02, 8.0, ("chagres river", "punta de brujas", "panama")),
    GazetteerEntry("Cartagena & Puerto Colombia, Colombia", 10.42, -75.60, 18.0, ("cartagena", "puerto colombia")),
    # --- Regional Passages & Broad Basins (lowest specificity; matched only if no narrower feature matches) ---
    GazetteerEntry("Straits of Florida", 24.60, -80.60, 45.0, ("florida straits", "gulf of florida")),
    GazetteerEntry("Florida Coastal Waters", 26.80, -80.00, 65.0, ("off the coast of florida", "florida coast", "off florida")),
    GazetteerEntry("Leeward Islands Passage", 17.20, -62.20, 60.0, ("leeward islands",)),
    GazetteerEntry("Gulf of Mexico", 25.50, -90.00, 90.0, ("gulf of mexico",)),
    GazetteerEntry("Caribbean Sea", 16.50, -75.00, 95.0, ("caribbean sea", "in the caribbean", "west indies")),
)

# Pre-compile specificity-ordered (pattern, entry, alias) tuples: narrowest precision first, then longest alias
_COMPILED_PATTERNS: List[Tuple[re.Pattern[str], GazetteerEntry, str]] = []
for _entry in sorted(MARITIME_GAZETTEER, key=lambda e: (e.precision_km, -max(len(a) for a in e.aliases))):
    for _alias in sorted(_entry.aliases, key=len, reverse=True):
        _COMPILED_PATTERNS.append((
            re.compile(rf"(?<!\w){re.escape(_alias)}(?!\w)"),
            _entry,
            _alias,
        ))


def _is_out_of_basin(norm_text: str) -> bool:
    return any(pat.search(norm_text) for pat in OUT_OF_BASIN_PATTERNS)


def geocode_archival_location(
    lkp_description: Optional[str],
    evidence_quote: Optional[str] = None,
) -> Optional[GazetteerMatch]:
    """Match an archival vessel's location text against the Caribbean maritime gazetteer.

    Checks ``lkp_description`` first (most specific reef/bay/harbor before island/basin).
    If unmatched, falls back to ``evidence_quote`` only when a place appears immediately
    following an explicit loss/casualty trigger (preventing false matches on voyage origins).
    """
    if lkp_description and str(lkp_description).strip():
        norm_lkp = _normalize_text(str(lkp_description))
        if _is_out_of_basin(norm_lkp):
            return None
        for pat, entry, alias in _COMPILED_PATTERNS:
            if pat.search(norm_lkp):
                return GazetteerMatch(
                    canonical_name=entry.canonical_name,
                    lat=entry.lat,
                    lon=entry.lon,
                    precision_km=entry.precision_km,
                    epistemic_tier=entry.epistemic_tier,
                    matched_field="lkp_description",
                    matched_alias=alias,
                )

    if evidence_quote and str(evidence_quote).strip():
        norm_ev = _normalize_text(str(evidence_quote))
        if not _is_out_of_basin(norm_ev):
            # Restrict evidence matching strictly to the same clause immediately following a loss/storm trigger
            for ctx in EVIDENCE_LOSS_CONTEXT_RE.finditer(norm_ev):
                # Include the matched hurricane phrase itself (e.g., "1919 florida keys hurricane") + following 65 chars up to clause boundary
                raw_span = norm_ev[ctx.start() : ctx.end() + 65]
                clause = re.split(r"[.;]", raw_span, maxsplit=1)[0]
                for pat, entry, alias in _COMPILED_PATTERNS:
                    m = pat.search(clause)
                    if m is None:
                        continue
                    prefix = clause[: m.start()]
                    if _VOYAGE_PREPOSITION_RE.search(prefix):
                        continue
                    return GazetteerMatch(
                        canonical_name=entry.canonical_name,
                        lat=entry.lat,
                        lon=entry.lon,
                        precision_km=entry.precision_km,
                        epistemic_tier=entry.epistemic_tier,
                        matched_field="evidence_quote",
                        matched_alias=alias,
                    )
    return None


def apply_gazetteer_backfill(records: List[Dict[str, object]]) -> Dict[str, int]:
    """Populate archival gazetteer coordinates on ungeocoded records in place.

    Preserves strict provenance separation via ``has_precise_wreck_coords``,
    ``coord_source = "gazetteer"``, ``coord_precision_km``, ``epistemic_tier``,
    and ``gazetteer_match`` so downstream spatial catalogs can filter to
    ``has_precise_wreck_coords == True`` while environmental/survival models
    gain regional NOAA ETOPO1 and IBTrACS covariates.
    """
    counts = {
        "precise_existing": 0,
        "gazetteer_lkp": 0,
        "gazetteer_evidence": 0,
        "gazetteer_total": 0,
        "tier2_local": 0,
        "tier3_regional": 0,
        "still_missing": 0,
    }
    for rec in records:
        if rec.get("wreck_lat") is not None and rec.get("wreck_lon") is not None:
            rec["has_precise_wreck_coords"] = True
            rec["coord_precision_km"] = 1.0
            rec["epistemic_tier"] = 1
            rec["gazetteer_match"] = None
            rec["gazetteer_matched_field"] = None
            counts["precise_existing"] += 1
            continue

        match = geocode_archival_location(
            lkp_description=rec.get("lkp_description"),  # type: ignore[arg-type]
            evidence_quote=rec.get("evidence_quote"),  # type: ignore[arg-type]
        )
        if match is not None:
            rec["wreck_lat"] = match.lat
            rec["wreck_lon"] = match.lon
            rec["coord_source"] = "gazetteer"
            rec["has_precise_wreck_coords"] = False
            rec["coord_precision_km"] = match.precision_km
            rec["epistemic_tier"] = match.epistemic_tier
            rec["gazetteer_match"] = match.canonical_name
            rec["gazetteer_matched_field"] = match.matched_field
            counts["gazetteer_total"] += 1
            if match.matched_field == "lkp_description":
                counts["gazetteer_lkp"] += 1
            else:
                counts["gazetteer_evidence"] += 1
            if match.epistemic_tier == 2:
                counts["tier2_local"] += 1
            else:
                counts["tier3_regional"] += 1
        else:
            rec["has_precise_wreck_coords"] = False
            rec["coord_precision_km"] = None
            rec["epistemic_tier"] = None
            rec["gazetteer_match"] = None
            rec["gazetteer_matched_field"] = None
            counts["still_missing"] += 1
    return counts


def gazetteer_summary() -> Dict[str, int]:
    """Return high-level counts of curated gazetteer entries by epistemic tier."""
    tier2 = sum(1 for e in MARITIME_GAZETTEER if e.epistemic_tier == 2)
    tier3 = sum(1 for e in MARITIME_GAZETTEER if e.epistemic_tier == 3)
    return {
        "total_entries": len(MARITIME_GAZETTEER),
        "tier2_local_sites": tier2,
        "tier3_regional_sites": tier3,
        "total_aliases": sum(len(e.aliases) for e in MARITIME_GAZETTEER),
    }
