"""Year x Flag x Service maritime doctrine priors and wartime port-hostility masks.

Experimental behavioral module parameterizing institutional incentives, navigation-instrument
adoption lags, wireless rescue expectations, crew manpower density, and geopolitical port
avoidance across five centuries of Caribbean and Western Atlantic navigation.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Optional, Set, Tuple

FlagCode = Literal[
    "spanish",
    "british",
    "french",
    "dutch",
    "us",
    "pirate_privateer",
    "merchant_flag_of_convenience",
    "unknown",
]

ServiceType = Literal[
    "treasure_convoy",
    "naval_warship",
    "merchant_freighter",
    "passenger_liner",
    "privateer_smuggler",
    "training_ship",
]


@dataclass(frozen=True)
class DoctrinePriors:
    """Interpretable institutional and era baselines for captaincy under crisis."""

    year: int
    flag: FlagCode
    service_type: ServiceType
    nav_current_awareness: float  # [0, 1]: 0 = blind to Gulf Stream set overcast, 1 = GPS/LORAN
    offshore_rescue_expectation: float  # [0, 1]: pre-wireless ~0.06, post-SOS ~0.55, modern USCG ~0.88
    crew_manpower_factor: float  # scales manual pump stamina (naval ~1.45, merchant ~0.72)
    jettison_stress_threshold: float  # hull damage fraction triggering cargo jettison
    heave_to_wind_threshold_ms: float  # wind speed (m/s) triggering heave-to
    beaching_aversion: float  # institutional penalty against surrendering hull to a beach [0, 1]
    schedule_pressure: float  # commercial/mission pressure delaying course diversion [0, 1]
    base_decision_temperature: float  # baseline quantal-response noise tau_0
    w_crew_survival: float
    w_cargo_or_plunder: float
    w_evasion: float
    w_hull_duty: float


# Historical sovereign control of roadstead nodes in RoadsteadNetworkBuilder
_SPANISH_COLONIAL_PORTS: Set[str] = {
    "havana",
    "veracruz",
    "cartagena",
    "san_juan",
    "santo_domingo",
    "st_augustine",
    "matanzas",
    "nombre_de_dios",
    "portobelo",
    "campeche",
    "santiago_de_cuba",
}

_BRITISH_PORTS: Set[str] = {
    "port_royal",
    "kingston",
    "nassau",
    "bridgetown",
    "bermuda",
    "st_georges_bermuda",
    "english_harbour",
    "antigua",
}

_MAJOR_GARRISONED_CUSTOMS_PORTS: Set[str] = _SPANISH_COLONIAL_PORTS | _BRITISH_PORTS | {
    "key_west",
    "new_orleans",
    "charleston",
    "cap_francais",
}

# Documented Anglo-Spanish war intervals in the Caribbean / Western Atlantic
_ANGLO_SPANISH_WARS: Tuple[Tuple[int, int], ...] = (
    (1585, 1604),
    (1625, 1630),
    (1655, 1660),
    (1702, 1714),
    (1718, 1720),
    (1727, 1729),
    (1739, 1748),  # War of Jenkins' Ear / Austrian Succession
    (1762, 1763),  # Seven Years' War Havana campaign
    (1779, 1783),  # American Revolution Anglo-Spanish theater
    (1796, 1808),  # French Revolutionary / Napoleonic Anglo-Spanish War
)

_ANGLO_AMERICAN_WARS: Tuple[Tuple[int, int], ...] = (
    (1775, 1783),
    (1812, 1815),
)


def _in_intervals(year: int, intervals: Tuple[Tuple[int, int], ...]) -> bool:
    return any(lo <= year <= hi for lo, hi in intervals)


def infer_flag_and_service_from_name(
    vessel_name: str,
    year: int,
    description: str = "",
) -> Tuple[FlagCode, ServiceType]:
    """Infer reasonable (flag, service_type) defaults from vessel prefix and historical notes."""
    name_u = vessel_name.upper().strip()
    desc_l = f"{vessel_name} {description}".lower()

    if any(k in desc_l for k in ("pirate", "blackbeard", "privateer", "slaver", "contraband", "smuggler")):
        return "pirate_privateer", "privateer_smuggler"
    if name_u.startswith("HMS ") or "ROYAL NAVY" in desc_l:
        svc: ServiceType = "training_ship" if "training" in desc_l else "naval_warship"
        return "british", svc
    if name_u.startswith("USS ") or name_u.startswith("USCGC ") or "U.S. NAVY" in desc_l:
        return "us", "naval_warship"
    if name_u.startswith("RMS ") or "PASSENGER" in desc_l or "MAIL STEAMER" in desc_l:
        flag: FlagCode = "british" if name_u.startswith("RMS ") else ("spanish" if "valbanera" in desc_l else "us")
        return flag, "passenger_liner"
    if any(
        k in desc_l
        for k in ("atocha", "margarita", "urca", "flota", "galeon", "galleon", "plate fleet", "treasure fleet", "cazador")
    ):
        return "spanish", "treasure_convoy"
    if any(k in desc_l for k in ("panamanian", "liberian", "flag of convenience", "ore carrier")):
        return "merchant_flag_of_convenience", "merchant_freighter"
    if year >= 1900 and (name_u.startswith("SS ") or name_u.startswith("MV ")):
        return "us", "merchant_freighter"
    return "unknown", "merchant_freighter"


def is_roadstead_friendly(
    node_id: str,
    year: int,
    flag: FlagCode,
    service_type: ServiceType,
) -> bool:
    """Return False if a port/roadstead would be avoided due to wartime hostility or pirate/customs risk."""
    nid = node_id.lower().strip()

    # Pirates, privateers, and contraband slavers avoid major garrisoned naval/customs fortresses
    if flag == "pirate_privateer" or service_type == "privateer_smuggler":
        return nid not in _MAJOR_GARRISONED_CUSTOMS_PORTS

    if _in_intervals(year, _ANGLO_SPANISH_WARS):
        if flag == "spanish" and nid in _BRITISH_PORTS:
            return False
        if flag == "british" and nid in _SPANISH_COLONIAL_PORTS:
            return False

    if _in_intervals(year, _ANGLO_AMERICAN_WARS):
        if flag == "us" and nid in _BRITISH_PORTS:
            return False
        if flag == "british" and nid in {"charleston", "new_orleans", "key_west"}:
            return False

    return True


def resolve_flag_and_era_doctrine(
    year: int,
    flag: FlagCode = "unknown",
    service_type: Optional[ServiceType] = None,
) -> DoctrinePriors:
    """Compute baseline cognitive and institutional parameters from (year, flag, service_type)."""
    svc: ServiceType = service_type or (
        "privateer_smuggler"
        if flag == "pirate_privateer"
        else ("treasure_convoy" if (flag == "spanish" and year < 1815) else "merchant_freighter")
    )

    # 1. Navigation current-set awareness by era + naval chronometer adoption lag
    if year >= 1985:
        nav_aware = 0.98  # GPS
    elif year >= 1945:
        nav_aware = 0.86  # LORAN / Radar
    elif year >= 1910:
        nav_aware = 0.68  # Radio direction finding + gyrocompass
    elif year >= 1845:
        nav_aware = 0.52  # Universal chronometers + Maury current charts
    elif year >= 1780:
        # Naval ships adopted marine chronometers decades before budget merchantmen
        nav_aware = 0.46 if svc == "naval_warship" else 0.26
    else:
        nav_aware = 0.14  # Astrolabe / cross-staff / dead reckoning (blind to longitude current set)

    # 2. Expectation of offshore search-and-rescue if staying afloat in deep water
    if year >= 1955:
        rescue_exp = 0.85  # USCG aviation + automated distress
    elif year >= 1912:
        rescue_exp = 0.52  # Marconi wireless telegraphy SOS era
    elif year >= 1850:
        rescue_exp = 0.18  # Dense steam shipping lanes (visual flares / passing brig rescue)
    else:
        rescue_exp = 0.06  # Pre-steam / pre-radio: offshore foundering = near-total loss of life

    # 3. Service & Flag specific manpower, legal discipline, and utility weights
    if svc == "treasure_convoy":
        # Casa de Contratacion rules: high bullion accountability, delayed jettison, official port preference
        manpower = 1.05
        jettison_thr = 0.58
        heave_wind = 22.0
        beach_aver = 0.42
        sched_press = 0.25
        tau0 = 0.24
        w_crew, w_cargo, w_evade, w_duty = 0.34, 0.36, 0.05, 0.25
    elif svc == "naval_warship":
        # Royal Navy / USN: large disciplined crews, high pump endurance, court-martial aversion to beaching
        manpower = 1.45 if flag in ("british", "us", "french") else 1.25
        jettison_thr = 0.50
        heave_wind = 24.5
        beach_aver = 0.78
        sched_press = 0.20
        tau0 = 0.18
        w_crew, w_cargo, w_evade, w_duty = 0.30, 0.10, 0.05, 0.55
    elif svc == "training_ship":
        # Raw cadet complement: high physical headcount but higher storm-handling variance
        manpower = 1.15
        jettison_thr = 0.46
        heave_wind = 21.0
        beach_aver = 0.70
        sched_press = 0.15
        tau0 = 0.32
        w_crew, w_cargo, w_evade, w_duty = 0.38, 0.08, 0.04, 0.50
    elif svc == "privateer_smuggler":
        # Pirates, privateers & contraband runners: evade naval ports, embrace shallow inlets, prize plunder
        manpower = 1.20
        jettison_thr = 0.40
        heave_wind = 23.5
        beach_aver = 0.18
        sched_press = 0.10
        tau0 = 0.22
        w_crew, w_cargo, w_evade, w_duty = 0.30, 0.34, 0.30, 0.06
    elif svc == "passenger_liner":
        # High passenger life responsibility + scheduled liner routing
        manpower = 0.95
        jettison_thr = 0.36
        heave_wind = 23.5
        beach_aver = 0.35
        sched_press = 0.48
        tau0 = 0.22
        w_crew, w_cargo, w_evade, w_duty = 0.52, 0.08, 0.02, 0.38
    else:
        # Merchant freighter / collier / tanker: small crew (fast manual pump fatigue), commercial schedule pressure
        manpower = 0.72 if year < 1900 else 0.90
        jettison_thr = 0.38
        heave_wind = 23.0 if year < 1920 else 25.5
        beach_aver = 0.28
        sched_press = 0.55 if year >= 1945 else 0.30
        tau0 = 0.25
        w_crew, w_cargo, w_evade, w_duty = 0.46, 0.22, 0.02, 0.30

    return DoctrinePriors(
        year=int(year),
        flag=flag,
        service_type=svc,
        nav_current_awareness=round(nav_aware, 3),
        offshore_rescue_expectation=round(rescue_exp, 3),
        crew_manpower_factor=round(manpower, 3),
        jettison_stress_threshold=round(jettison_thr, 3),
        heave_to_wind_threshold_ms=round(heave_wind, 2),
        beaching_aversion=round(beach_aver, 3),
        schedule_pressure=round(sched_press, 3),
        base_decision_temperature=round(tau0, 3),
        w_crew_survival=round(w_crew, 3),
        w_cargo_or_plunder=round(w_cargo, 3),
        w_evasion=round(w_evade, 3),
        w_hull_duty=round(w_duty, 3),
    )
