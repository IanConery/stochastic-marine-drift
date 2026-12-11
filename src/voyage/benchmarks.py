"""Blinded found-wreck validation cases and unfound port-to-port mystery voyages.

In the blinded benchmark suite, each found wreck's Last Known Position (LKP) and
downstream debris clues are completely hidden: the engine receives ONLY departure port,
departure date/time, destination port, and vessel hull profile.
"""

from typing import Dict

from src.profiles.presets import (
    ARCHETYPE_2_MAST_SQUARE,
    BERMUDA_SLOOP_1710,
    HISTORICAL_FRIGATE_1750,
    MODERN_CONTAINER_2015,
    SPANISH_GALLEON_1620,
    SPANISH_PASSENGER_STEAMER_1919,
    STEAM_SIDEWHEELER_1857,
    USN_COLLIER_1918,
)
from src.voyage.routing import VoyageSpec


# -----------------------------------------------------------------------------
# 1. Blinded Found-Wreck Benchmarks (LKP Completely Hidden — Origin/Dest Only)
# -----------------------------------------------------------------------------

BLINDED_VOYAGE_BENCHMARKS: Dict[str, VoyageSpec] = {
    "ss_el_faro_2015": VoyageSpec(
        case_id="ss_el_faro_2015",
        vessel_name="SS El Faro (Blinded Zero-LKP)",
        year=2015,
        departure_iso="2015-09-30 01:00",
        origin_name="Jacksonville, FL",
        origin_lat=30.40,
        origin_lon=-81.40,
        destination_name="San Juan, Puerto Rico",
        destination_lat=18.47,
        destination_lon=-66.11,
        profile=MODERN_CONTAINER_2015,
        cruising_speed_knots=19.5,
        departure_time_uncertainty_hours=2.0,
        is_missing_target=False,
        description=(
            "Blinded Zero-LKP test: 790-ft Ro-Ro container ship departed Jacksonville Sept 29, 2015 "
            "bound for San Juan. LKP and VDR positions are withheld; engine tests blind IBTrACS "
            "storm-track collision across the full 2,100 km passage."
        ),
        ground_truth_lat=23.5967,
        ground_truth_lon=-73.8933,
    ),
    "ss_central_america_1857": VoyageSpec(
        case_id="ss_central_america_1857",
        vessel_name="SS Central America (Blinded Zero-LKP)",
        year=1857,
        departure_iso="1857-09-08 14:00",
        origin_name="Havana, Cuba",
        origin_lat=23.14,
        origin_lon=-82.35,
        destination_name="New York Harbor",
        destination_lat=40.68,
        destination_lon=-74.04,
        profile=STEAM_SIDEWHEELER_1857,
        cruising_speed_knots=9.5,
        departure_time_uncertainty_hours=4.0,
        is_missing_target=False,
        description=(
            "Blinded Zero-LKP test: Gold-Rush sidewheel steamer departed Havana Sept 8, 1857 "
            "bound for New York with 30,000 lb of California gold. LKP withheld; engine tests "
            "blind Gulf Stream routing and 1857 IBTrACS hurricane intercept."
        ),
        ground_truth_lat=31.5806,
        ground_truth_lon=-77.0306,
    ),
    "ss_valbanera_1919": VoyageSpec(
        case_id="ss_valbanera_1919",
        vessel_name="SS Valbanera (Blinded Zero-LKP)",
        year=1919,
        departure_iso="1919-09-05 18:00",
        origin_name="Santiago de Cuba",
        origin_lat=19.95,
        origin_lon=-75.87,
        destination_name="New Orleans, LA",
        destination_lat=28.90,
        destination_lon=-89.42,
        intermediate_waypoints=[(23.22, -82.38)],  # Scheduled liner port call at Havana
        waypoint_dwell_hours=24.0,
        profile=SPANISH_PASSENGER_STEAMER_1919,
        cruising_speed_knots=10.5,
        departure_time_uncertainty_hours=4.0,
        is_missing_target=False,
        description=(
            "Blinded Zero-LKP test: Spanish steamship departed Santiago de Cuba Sept 5, 1919 "
            "via Havana bound for New Orleans. LKP withheld; engine tests blind intercept with "
            "the Category 4 1919 Florida Keys Hurricane."
        ),
        ground_truth_lat=24.5442,
        ground_truth_lon=-82.4875,
    ),
    "el_cazador_1784": VoyageSpec(
        case_id="el_cazador_1784",
        vessel_name="El Cazador (Blinded Zero-LKP)",
        year=1784,
        departure_iso="1784-01-11 12:00",
        origin_name="Veracruz, Mexico",
        origin_lat=19.20,
        origin_lon=-96.13,
        destination_name="New Orleans (Mississippi Passes)",
        destination_lat=28.90,
        destination_lon=-89.42,
        profile=ARCHETYPE_2_MAST_SQUARE,
        cruising_speed_knots=5.2,
        departure_time_uncertainty_hours=12.0,
        no_debris_found=True,
        is_missing_target=False,
        description=(
            "Blinded pre-1836 treasure-ship test: Spanish brig-of-war carrying 450,000 silver pesos "
            "departed Veracruz Jan 11, 1784 for New Orleans and vanished without a trace until 1993. "
            "Zero weather records exist; relies solely on sailing polars, currents, and Gulf hazards."
        ),
        ground_truth_lat=28.5667,
        ground_truth_lon=-89.8833,
    ),
    "atocha_1622": VoyageSpec(
        case_id="atocha_1622",
        vessel_name="Nuestra Senora de Atocha (Blinded Zero-LKP)",
        year=1622,
        departure_iso="1622-09-04 12:00",
        origin_name="Havana, Cuba",
        origin_lat=23.14,
        origin_lon=-82.35,
        destination_name="Spain (via Florida Straits & Bermuda)",
        destination_lat=32.30,
        destination_lon=-64.75,
        profile=SPANISH_GALLEON_1620,
        cruising_speed_knots=4.5,
        departure_time_uncertainty_hours=6.0,
        is_missing_target=False,
        description=(
            "Blinded pre-1836 treasure-fleet test: Tierra Firme galleon departed Havana Sept 4, 1622 "
            "for Spain. LKP and hurricane eye coordinates are withheld; relies solely on sailing "
            "polars, Gulf Stream exit routing, Florida Reef shoals, and seasonal hurricane belts."
        ),
        ground_truth_lat=24.5292,
        ground_truth_lon=-82.2525,
    ),
    "urca_de_lima_1715": VoyageSpec(
        case_id="urca_de_lima_1715",
        vessel_name="Urca de Lima — 1715 Plate Fleet (Blinded Zero-LKP)",
        year=1715,
        departure_iso="1715-07-24 12:00",
        origin_name="Havana, Cuba",
        origin_lat=23.14,
        origin_lon=-82.35,
        destination_name="Spain (via Florida Straits & Bermuda)",
        destination_lat=32.30,
        destination_lon=-64.75,
        profile=SPANISH_GALLEON_1620,
        cruising_speed_knots=4.5,
        departure_time_uncertainty_hours=8.0,
        is_missing_target=False,
        description=(
            "Blinded pre-1836 treasure-fleet test: 1715 Plate Fleet departed Havana July 24, 1715 "
            "bound for Spain. LKP withheld; tests Gulf Stream corridor and Florida coastal reef traps."
        ),
        ground_truth_lat=27.4981,
        ground_truth_lon=-80.3017,
    ),
}


# -----------------------------------------------------------------------------
# 2. Unfound Port-to-Port Disappearance Mysteries (Including Corsair / Pirate)
# -----------------------------------------------------------------------------

UNFOUND_VOYAGE_MYSTERIES: Dict[str, VoyageSpec] = {
    "uss_cyclops_1918": VoyageSpec(
        case_id="uss_cyclops_1918",
        vessel_name="USS Cyclops AC-4 (UNFOUND)",
        year=1918,
        departure_iso="1918-03-04 12:00",
        origin_name="Bridgetown, Barbados",
        origin_lat=13.10,
        origin_lon=-59.62,
        destination_name="Baltimore / Hampton Roads, VA",
        destination_lat=36.95,
        destination_lon=-75.95,
        profile=USN_COLLIER_1918,
        cruising_speed_knots=9.5,  # Operating with damaged starboard engine cylinder
        departure_time_uncertainty_hours=6.0,
        no_debris_found=True,
        is_missing_target=True,
        description=(
            "542-ft US Navy collier loaded with 10,800 tons of manganese ore departed Barbados "
            "March 4, 1918 bound for Baltimore with 309 aboard and vanished with zero debris ever "
            "recovered. Combines multi-channel routing, 20CRv3 daily weather, and negative debris filtering."
        ),
    ),
    "hms_atalanta_1880": VoyageSpec(
        case_id="hms_atalanta_1880",
        vessel_name="HMS Atalanta (UNFOUND)",
        year=1880,
        departure_iso="1880-01-31 12:00",
        origin_name="Ireland Island, Bermuda",
        origin_lat=32.33,
        origin_lon=-64.83,
        destination_name="Portsmouth, England (Atlantic Exit)",
        destination_lat=50.80,
        destination_lon=-1.10,
        profile=HISTORICAL_FRIGATE_1750,
        cruising_speed_knots=6.5,
        departure_time_uncertainty_hours=6.0,
        no_debris_found=True,
        is_missing_target=True,
        description=(
            "Royal Navy 26-gun sailing training frigate departed Bermuda Jan 31, 1880 bound for "
            "England with 281 young seamen and officers; never sighted again and no confirmed wreckage "
            "recovered inside the Western Atlantic basin."
        ),
    ),
    "duc_de_dantzig_1812": VoyageSpec(
        case_id="duc_de_dantzig_1812",
        vessel_name="Duc de Dantzig — French Corsair Brig (UNFOUND)",
        year=1812,
        departure_iso="1812-02-15 12:00",
        origin_name="Southern Caribbean Cruising Ground (Curaçao / Lesser Antilles)",
        origin_lat=12.10,
        origin_lon=-68.93,
        destination_name="Charleston / Atlantic Homeward Exit",
        destination_lat=32.78,
        destination_lon=-79.93,
        profile=ARCHETYPE_2_MAST_SQUARE,
        cruising_speed_knots=6.4,
        departure_time_uncertainty_hours=18.0,
        no_debris_found=True,
        is_missing_target=True,
        description=(
            "Notorious 14-gun French privateer/corsair brig that raided British & Spanish merchantmen "
            "across the Caribbean before vanishing without a trace in early 1812 with prize goods aboard."
        ),
    ),
    "golden_age_pirate_sloop_1718": VoyageSpec(
        case_id="golden_age_pirate_sloop_1718",
        vessel_name="Golden Age Nassau-to-Roatan Pirate Sloop (Archetype Scenario)",
        year=1718,
        departure_iso="1718-09-10 12:00",
        origin_name="Nassau, New Providence (Bahamas)",
        origin_lat=25.08,
        origin_lon=-77.35,
        destination_name="Port Royal Bay, Roatán (Bay Islands)",
        destination_lat=16.33,
        destination_lon=-86.53,
        profile=BERMUDA_SLOOP_1710,
        cruising_speed_knots=6.2,
        departure_time_uncertainty_hours=12.0,
        no_debris_found=True,
        is_missing_target=True,
        description=(
            "Illustrative Golden Age of Piracy transit: heavily laden single-masted Bermuda sloop "
            "fleeing Woodes Rogers's 1718 Nassau blockade bound for the Bay Islands careening anchorages "
            "through the Old Bahama / Windward / Yucatan reef traps during peak hurricane season."
        ),
    ),
}
