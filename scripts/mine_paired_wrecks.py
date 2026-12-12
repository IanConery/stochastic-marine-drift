#!/usr/bin/env python3
"""Build provenance-cited paired found shipwrecks from canonical YAML, verified NOAA/BOEM/NTSB surveys, and strict AWOIS mining.

Enforces strict scientific quality gates:
  1. All 10 historical evaluation benchmarks in ``cases/benchmarks/*.yaml`` are synchronized directly
     from their canonical YAML dossiers and tagged ``benchmark_role='curated_benchmark'`` so they are
     withheld from ``InverseBacktrackModel.fit()`` (zero benchmark circularity).
  2. Auto-mined NOAA AWOIS pairs require ``positionQu == 'High'``, a post-loss hydrographic survey ID
     (``H#####``, ``F#####``, ``FE###``), an explicit calendar casualty date (never ``LNM`` week
     approximations or clerical database ``ENTERED``/``UPDATED`` stamps), accurate ``soundingTy``
     unit conversion (feet / meters / fathoms), and narrative-only ``anchor_type`` / ``drift_hours_est``
     priors (zero ground-truth distance leakage).
  3. All post-1836 dated records are enriched with date-specific historical 10 m winds from Open-Meteo
     ERA5 (1940-present) or NOAA 20CRv3 (1836-1939) evaluated strictly at ``(anchor_lat, anchor_lon)``.
"""

import hashlib
import json
from pathlib import Path
import re
import sys
from typing import Any, Dict, List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.ingest.dossier import load_dossier
from src.modules.coastline import get_cached_coastline_mask
from src.modules.data_loaders import load_etopo_bathymetry, resolve_best_bathymetry_path
from src.modules.reanalysis import HistoricalReanalysisProvider
from src.utils.geo import haversine_distance_m

AWOIS_PATH = REPO_ROOT / "data/raw/external/noaa_awois_caribbean.json"
UBOAT_BOEM_PATH = REPO_ROOT / "data/raw/external/uboat_boem_paired_wrecks.json"
LLM_MINED_PAIRED_PATH = REPO_ROOT / "data/processed/llm_miner/mined_paired_wrecks.json"
BENCHMARK_CASES_DIR = REPO_ROOT / "cases/benchmarks"
PAIRED_OUT_PATH = REPO_ROOT / "data/paired_found_wrecks.json"

# Primary-source verified Caribbean, Gulf of Mexico & Western Atlantic paired casualties
# (documented sinking/LKP fix + confirmed NOAA AWOIS / BOEM / USCG / ROV hydrographic survey).
VERIFIED_PRIMARY_PAIRS: List[Dict[str, Any]] = [
    # --- Modern & WWII Unpowered Dead-Drift LKP Pairs ---
    {
        "wreck_id": "hms_bounty_2012",
        "vessel_name": "HMS Bounty (1960 Replica)",
        "year": 2012,
        "loss_date_iso": "2012-10-29 05:00",
        "era_group": "modern_20c",
        "anchor_type": "lkp",
        "anchor_lat": 34.083333,
        "anchor_lon": -73.266667,
        "anchor_source": "NTSB Marine Accident Brief AAB-14/01 generator/propulsion loss LKP in Hurricane Sandy",
        "resting_lat": 33.916667,
        "resting_lon": -73.116667,
        "resting_source": "USCG District 5 / NTSB AAB-14/01 confirmed sinking datum ~90 nmi SE of Cape Hatteras",
        "water_depth_m": 4200.0,
        "drift_hours_est": 3.8,
        "length_m": 38.0,
        "beam_m": 7.8,
        "draft_m": 4.0,
        "freeboard_m": 2.8,
        "displacement_tonnes": 412.0,
        "superstructure_or_rig_height_m": 27.0,
        "rig_solidity": 0.24,
        "hull_material": "wood",
        "is_modern": False,
        "mast_count": 3,
        "rig_type": "square",
    },
    {
        "wreck_id": "georges_valentine_1904",
        "vessel_name": "Bark Georges Valentine",
        "year": 1904,
        "loss_date_iso": "1904-10-16",
        "era_group": "modern_20c",
        "anchor_type": "lkp",
        "anchor_lat": 27.185000,
        "anchor_lon": -80.125000,
        "anchor_source": "Gilbert's Bar House of Refuge storm-approach distress LKP in Oct 16, 1904 gale",
        "resting_lat": 27.198056,
        "resting_lon": -80.165278,
        "resting_source": "Florida Underwater Archaeological Preserve surveyed wreck site off Stuart, FL (6 m depth)",
        "water_depth_m": 6.0,
        "drift_hours_est": 2.5,
        "length_m": 56.4,
        "beam_m": 9.6,
        "draft_m": 5.2,
        "freeboard_m": 3.1,
        "displacement_tonnes": 767.0,
        "superstructure_or_rig_height_m": 26.0,
        "rig_solidity": 0.22,
        "hull_material": "iron",
        "is_modern": False,
        "mast_count": 3,
        "rig_type": "square",
    },
    {
        "wreck_id": "ss_papoose_1942",
        "vessel_name": "SS Papoose",
        "year": 1942,
        "loss_date_iso": "1942-03-18",
        "era_group": "modern_20c",
        "anchor_type": "lkp",
        "anchor_lat": 34.151667,
        "anchor_lon": -76.675000,
        "anchor_source": "NOAA AWOIS #574 U-124 torpedo abandonment LKP (34-09-06N, 76-40-30W; capsized hulk adrift)",
        "resting_lat": 34.143522,
        "resting_lon": -76.652331,
        "resting_source": "NOAA AWOIS #574 F00149WD/55-56 USC&GS wire-drag survey (110 ft depth)",
        "water_depth_m": 33.5,
        "drift_hours_est": 2.5,
        "length_m": 125.6,
        "beam_m": 16.2,
        "draft_m": 7.9,
        "freeboard_m": 3.9,
        "displacement_tonnes": 5939.0,
        "superstructure_or_rig_height_m": 9.8,
        "rig_solidity": 0.28,
        "hull_material": "steel",
        "is_modern": True,
        "mast_count": 0,
        "rig_type": "unmasted_power",
    },
    {
        "wreck_id": "ss_ashkhabad_1942",
        "vessel_name": "SS Ashkhabad",
        "year": 1942,
        "loss_date_iso": "1942-04-29",
        "era_group": "modern_20c",
        "anchor_type": "lkp",
        "anchor_lat": 34.375000,
        "anchor_lon": -76.350000,
        "anchor_source": "NOAA AWOIS #584 NM22/42 U-402 torpedo abandonment LKP (34-22-30N, 76-21-00W)",
        "resting_lat": 34.380669,
        "resting_lon": -76.365467,
        "resting_source": "NOAA AWOIS #584 F00036WD/42 USC&GS hydrographic survey (15 m depth)",
        "water_depth_m": 15.0,
        "drift_hours_est": 2.0,
        "length_m": 122.5,
        "beam_m": 16.0,
        "draft_m": 7.4,
        "freeboard_m": 3.8,
        "displacement_tonnes": 5284.0,
        "superstructure_or_rig_height_m": 9.5,
        "rig_solidity": 0.30,
        "hull_material": "steel",
        "is_modern": True,
        "mast_count": 0,
        "rig_type": "unmasted_power",
    },
    {
        "wreck_id": "uss_sturtevant_1942",
        "vessel_name": "USS Sturtevant (DD-240)",
        "year": 1942,
        "loss_date_iso": "1942-04-26",
        "era_group": "modern_20c",
        "anchor_type": "lkp",
        "anchor_lat": 24.750000,
        "anchor_lon": -82.016667,
        "anchor_source": "NOAA AWOIS #2673 US Navy mine detonation LKP off Key West (24-45N, 82-01W)",
        "resting_lat": 24.763250,
        "resting_lon": -82.019528,
        "resting_source": "NOAA AWOIS #2673 Gulf Sea Frontier / USC&GS surveyed wreck site (47 ft depth)",
        "water_depth_m": 14.3,
        "drift_hours_est": 1.5,
        "length_m": 95.8,
        "beam_m": 9.4,
        "draft_m": 3.0,
        "freeboard_m": 3.6,
        "displacement_tonnes": 1190.0,
        "superstructure_or_rig_height_m": 8.5,
        "rig_solidity": 0.32,
        "hull_material": "steel",
        "is_modern": True,
        "mast_count": 0,
        "rig_type": "unmasted_power",
    },
    {
        "wreck_id": "fv_little_sacha_1979",
        "vessel_name": "F/V Little Sacha",
        "year": 1979,
        "loss_date_iso": "1979-08-29",
        "era_group": "modern_20c",
        "anchor_type": "lkp",
        "anchor_lat": 31.133333,
        "anchor_lon": -81.283333,
        "anchor_source": "NOAA AWOIS #9884 LNM35/79 (8/29/79) 7th CGD abandoned/sinking LKP (31-08N, 81-17W)",
        "resting_lat": 31.142039,
        "resting_lon": -81.286536,
        "resting_source": "NOAA AWOIS #9884 H10780/97 side-scan sonar & diver confirmation (17 ft depth)",
        "water_depth_m": 5.2,
        "drift_hours_est": 2.0,
        "length_m": 17.1,
        "beam_m": 5.2,
        "draft_m": 2.0,
        "freeboard_m": 1.4,
        "displacement_tonnes": 60.0,
        "superstructure_or_rig_height_m": 4.4,
        "rig_solidity": 0.40,
        "hull_material": "wood",
        "is_modern": False,
        "mast_count": 0,
        "rig_type": "unmasted_power",
    },
    {
        "wreck_id": "lb_seacor_power_2021",
        "vessel_name": "L/B Seacor Power",
        "year": 2021,
        "loss_date_iso": "2021-04-13 20:30",
        "era_group": "modern_20c",
        "anchor_type": "lkp",
        "anchor_lat": 29.018333,
        "anchor_lon": -90.283333,
        "anchor_source": "NTSB Marine Accident Report MAR-22/02 AIS squall capsizing LKP south of Port Fourchon",
        "resting_lat": 28.995000,
        "resting_lon": -90.301667,
        "resting_source": "USCG / NTSB MAR-22/02 confirmed seafloor resting survey (16.8 m depth)",
        "water_depth_m": 16.8,
        "drift_hours_est": 1.5,
        "length_m": 71.3,
        "beam_m": 31.4,
        "draft_m": 3.4,
        "freeboard_m": 3.2,
        "displacement_tonnes": 2850.0,
        "superstructure_or_rig_height_m": 14.0,
        "rig_solidity": 0.35,
        "hull_material": "steel",
        "is_modern": True,
        "mast_count": 0,
        "rig_type": "unmasted_power",
    },
    # --- Pre-1900 Non-Benchmark Unpowered Dead-Drift LKP Pairs (cross-century transfer validation) ---
    {
        "wreck_id": "ss_commodore_1897",
        "vessel_name": "SS Commodore",
        "year": 1897,
        "loss_date_iso": "1897-01-02",
        "era_group": "historical_pre1900",
        "anchor_type": "lkp",
        "anchor_lat": 29.170000,
        "anchor_lon": -80.720000,
        "anchor_source": "Captain Edward Murphy / US Life-Saving Service boiler-flooding LKP ENE of Mosquito Inlet",
        "resting_lat": 29.118333,
        "resting_lon": -80.803333,
        "resting_source": "Confirmed Ponce Inlet archaeological wreck survey off Daytona/New Smyrna, FL (7.5 m depth)",
        "water_depth_m": 7.5,
        "drift_hours_est": 3.5,
        "length_m": 37.5,
        "beam_m": 7.9,
        "draft_m": 3.2,
        "freeboard_m": 2.3,
        "displacement_tonnes": 178.0,
        "superstructure_or_rig_height_m": 8.5,
        "rig_solidity": 0.30,
        "hull_material": "wood",
        "is_modern": False,
        "mast_count": 1,
        "rig_type": "fore_and_aft",
    },
    {
        "wreck_id": "arratoon_apcar_1878",
        "vessel_name": "SS Arratoon Apcar",
        "year": 1878,
        "loss_date_iso": "1878-02-20",
        "era_group": "historical_pre1900",
        "anchor_type": "lkp",
        "anchor_lat": 25.565000,
        "anchor_lon": -80.060000,
        "anchor_source": "Florida Reefs outer Straits storm-drift LKP prior to Fowey Rocks grounding",
        "resting_lat": 25.588056,
        "resting_lon": -80.096389,
        "resting_source": "National Park Service Biscayne National Park Maritime Heritage Trail survey (5.5 m depth)",
        "water_depth_m": 5.5,
        "drift_hours_est": 2.5,
        "length_m": 80.5,
        "beam_m": 10.1,
        "draft_m": 5.4,
        "freeboard_m": 3.6,
        "displacement_tonnes": 1480.0,
        "superstructure_or_rig_height_m": 18.0,
        "rig_solidity": 0.22,
        "hull_material": "iron",
        "is_modern": False,
        "mast_count": 2,
        "rig_type": "fore_and_aft",
    },
    {
        "wreck_id": "uss_somers_1846",
        "vessel_name": "USS Somers",
        "year": 1846,
        "loss_date_iso": "1846-12-08",
        "era_group": "historical_pre1900",
        "anchor_type": "lkp",
        "anchor_lat": 19.225000,
        "anchor_lon": -96.085000,
        "anchor_source": "Lt. Raphael Semmes US Navy court-of-inquiry norte-squall capsizing LKP off Isla Verde",
        "resting_lat": 19.205556,
        "resting_lon": -96.093333,
        "resting_source": "NPS / INAH 1986-1990 joint Veracruz archaeological survey (33 m depth)",
        "water_depth_m": 33.0,
        "drift_hours_est": 1.2,
        "length_m": 30.5,
        "beam_m": 7.6,
        "draft_m": 4.2,
        "freeboard_m": 2.2,
        "displacement_tonnes": 259.0,
        "superstructure_or_rig_height_m": 24.0,
        "rig_solidity": 0.22,
        "hull_material": "wood",
        "is_modern": False,
        "mast_count": 2,
        "rig_type": "square",
    },
    # --- Subsurface & Rapid-Sinking SPS Pairs (shallow shelf to 1,524 m deepwater ROV surveys) ---
    {
        "wreck_id": "ss_gulfoil_1942",
        "vessel_name": "SS Gulfoil",
        "year": 1942,
        "loss_date_iso": "1942-05-16",
        "era_group": "modern_20c",
        "anchor_type": "sps",
        "anchor_lat": 28.133333,
        "anchor_lon": -89.766667,
        "anchor_source": "USCG / Tenth Fleet U-506 night torpedo sinking fix (28-08N, 89-46W)",
        "resting_lat": 28.149400,
        "resting_lon": -89.723600,
        "resting_source": "BOEM / NOAA Okeanos Explorer ROV confirmed seafloor survey (530 m depth)",
        "water_depth_m": 530.0,
        "drift_hours_est": 0.0,
        "length_m": 116.7,
        "beam_m": 15.6,
        "draft_m": 7.6,
        "freeboard_m": 3.8,
        "displacement_tonnes": 5188.0,
        "superstructure_or_rig_height_m": 9.5,
        "rig_solidity": 0.28,
        "hull_material": "steel",
        "is_modern": True,
        "mast_count": 0,
        "rig_type": "unmasted_power",
    },
    {
        "wreck_id": "ss_halo_1942",
        "vessel_name": "SS Halo",
        "year": 1942,
        "loss_date_iso": "1942-05-20",
        "era_group": "modern_20c",
        "anchor_type": "sps",
        "anchor_lat": 28.700239,
        "anchor_lon": -90.133403,
        "anchor_source": "NOAA AWOIS #264 wartime U-506 rapid torpedo sinking fix south of Terrebonne Bay",
        "resting_lat": 28.693900,
        "resting_lon": -90.088600,
        "resting_source": "BOEM Gulf of Mexico Shipwreck Study multibeam & ROV survey (143 m depth)",
        "water_depth_m": 143.0,
        "drift_hours_est": 0.0,
        "length_m": 132.6,
        "beam_m": 17.1,
        "draft_m": 8.2,
        "freeboard_m": 4.0,
        "displacement_tonnes": 6986.0,
        "superstructure_or_rig_height_m": 10.0,
        "rig_solidity": 0.28,
        "hull_material": "steel",
        "is_modern": True,
        "mast_count": 0,
        "rig_type": "unmasted_power",
    },
    {
        "wreck_id": "ss_john_d_gill_1942",
        "vessel_name": "SS John D. Gill",
        "year": 1942,
        "loss_date_iso": "1942-03-12",
        "era_group": "modern_20c",
        "anchor_type": "sps",
        "anchor_lat": 33.841842,
        "anchor_lon": -77.458019,
        "anchor_source": "NOAA AWOIS #2840 (27 No. 525) wartime sound-contact sinking fix (U-158 attack)",
        "resting_lat": 33.866319,
        "resting_lon": -77.480203,
        "resting_source": "NOAA AWOIS #555 NM44/55 USC&GS wire-drag & F00461/00 hydrographic survey",
        "water_depth_m": 25.0,
        "drift_hours_est": 0.0,
        "length_m": 158.8,
        "beam_m": 21.4,
        "draft_m": 9.1,
        "freeboard_m": 4.2,
        "displacement_tonnes": 11641.0,
        "superstructure_or_rig_height_m": 10.5,
        "rig_solidity": 0.30,
        "hull_material": "steel",
        "is_modern": True,
        "mast_count": 0,
        "rig_type": "unmasted_power",
    },
    {
        "wreck_id": "ss_cassimer_1942",
        "vessel_name": "SS Cassimer",
        "year": 1942,
        "loss_date_iso": "1942-02-26",
        "era_group": "modern_20c",
        "anchor_type": "sps",
        "anchor_lat": 33.966839,
        "anchor_lon": -77.028831,
        "anchor_source": "NOAA AWOIS #565 (24 No. 461) reported collision sinking fix (33-58N, 77-01-45W)",
        "resting_lat": 33.965583,
        "resting_lon": -77.030297,
        "resting_source": "NOAA AWOIS #564 F00155WD/56 SHORAN echo-sounder & wire-drag survey (110 ft depth)",
        "water_depth_m": 33.5,
        "drift_hours_est": 0.0,
        "length_m": 119.2,
        "beam_m": 16.5,
        "draft_m": 7.8,
        "freeboard_m": 3.4,
        "displacement_tonnes": 5030.0,
        "superstructure_or_rig_height_m": 9.0,
        "rig_solidity": 0.28,
        "hull_material": "steel",
        "is_modern": True,
        "mast_count": 0,
        "rig_type": "unmasted_power",
    },
    {
        "wreck_id": "ss_we_hutton_1942",
        "vessel_name": "SS W.E. Hutton",
        "year": 1942,
        "loss_date_iso": "1942-03-19",
        "era_group": "modern_20c",
        "anchor_type": "sps",
        "anchor_lat": 34.501667,
        "anchor_lon": -76.905000,
        "anchor_source": "NOAA AWOIS #594 NM30/43 U-124 torpedo sinking fix (34-30-06N, 76-54-18W)",
        "resting_lat": 34.498994,
        "resting_lon": -76.897856,
        "resting_source": "NOAA AWOIS #594 F00043WD/44 USC&GS wire-drag survey (69 ft depth)",
        "water_depth_m": 21.0,
        "drift_hours_est": 0.0,
        "length_m": 132.6,
        "beam_m": 17.1,
        "draft_m": 8.4,
        "freeboard_m": 4.0,
        "displacement_tonnes": 7076.0,
        "superstructure_or_rig_height_m": 10.0,
        "rig_solidity": 0.28,
        "hull_material": "steel",
        "is_modern": True,
        "mast_count": 0,
        "rig_type": "unmasted_power",
    },
    {
        "wreck_id": "ss_hebe_1942",
        "vessel_name": "SS Hebe",
        "year": 1942,
        "loss_date_iso": "1942-04-11",
        "era_group": "modern_20c",
        "anchor_type": "sps",
        "anchor_lat": 33.166667,
        "anchor_lon": -78.270833,
        "anchor_source": "NOAA AWOIS #528 (24 No. 465) initial wartime charted sinking fix (33-10N, 78-16-15W)",
        "resting_lat": 33.144622,
        "resting_lon": -78.249722,
        "resting_source": "NOAA AWOIS #528 NM8/44 relocated seafloor survey (33-08-40N, 78-15-00W)",
        "water_depth_m": 22.0,
        "drift_hours_est": 0.0,
        "length_m": 69.0,
        "beam_m": 10.4,
        "draft_m": 4.6,
        "freeboard_m": 2.4,
        "displacement_tonnes": 1140.0,
        "superstructure_or_rig_height_m": 6.5,
        "rig_solidity": 0.30,
        "hull_material": "steel",
        "is_modern": True,
        "mast_count": 0,
        "rig_type": "unmasted_power",
    },
    {
        "wreck_id": "ss_proteus_1918_nc",
        "vessel_name": "SS Proteus (1918 Liner)",
        "year": 1918,
        "loss_date_iso": "1918-08-19",
        "era_group": "modern_20c",
        "anchor_type": "sps",
        "anchor_lat": 34.815169,
        "anchor_lon": -75.907947,
        "anchor_source": "NOAA AWOIS #618 (27 No. 351) 5th Naval District collision sinking fix",
        "resting_lat": 34.818225,
        "resting_lon": -75.903781,
        "resting_source": "NOAA AWOIS #619 FE3/45 confirmed hydrographic survey (4,836 GT)",
        "water_depth_m": 21.0,
        "drift_hours_est": 0.0,
        "length_m": 119.1,
        "beam_m": 14.6,
        "draft_m": 7.0,
        "freeboard_m": 5.2,
        "displacement_tonnes": 4836.0,
        "superstructure_or_rig_height_m": 11.0,
        "rig_solidity": 0.38,
        "hull_material": "steel",
        "is_modern": True,
        "mast_count": 0,
        "rig_type": "unmasted_power",
    },
    {
        "wreck_id": "ss_heredia_1942",
        "vessel_name": "SS Heredia",
        "year": 1942,
        "loss_date_iso": "1942-05-19",
        "era_group": "modern_20c",
        "anchor_type": "sps",
        "anchor_lat": 28.501944,
        "anchor_lon": -90.991667,
        "anchor_source": "NOAA AWOIS #246 NM8/44 wartime reported sinking fix (28-30-07N, 90-59-30W, U-506 attack)",
        "resting_lat": 28.506908,
        "resting_lon": -90.991756,
        "resting_source": "NOAA AWOIS #246 CL1162/82 Minerals Management Service / BOEM seafloor survey",
        "water_depth_m": 19.0,
        "drift_hours_est": 0.0,
        "length_m": 115.5,
        "beam_m": 15.2,
        "draft_m": 7.3,
        "freeboard_m": 4.5,
        "displacement_tonnes": 4732.0,
        "superstructure_or_rig_height_m": 9.5,
        "rig_solidity": 0.35,
        "hull_material": "steel",
        "is_modern": True,
        "mast_count": 0,
        "rig_type": "unmasted_power",
    },
    {
        "wreck_id": "ss_robert_e_lee_1942",
        "vessel_name": "SS Robert E. Lee",
        "year": 1942,
        "loss_date_iso": "1942-07-30",
        "era_group": "modern_20c",
        "anchor_type": "sps",
        "anchor_lat": 28.666667,
        "anchor_lon": -88.700000,
        "anchor_source": "USN PC-566 escort log U-166 torpedo sinking fix (28-40N, 88-42W)",
        "resting_lat": 28.678900,
        "resting_lon": -88.685300,
        "resting_source": "2001 C&C Technologies / BOEM ROV confirmed seafloor resting site (1,490 m depth)",
        "water_depth_m": 1490.0,
        "drift_hours_est": 0.0,
        "length_m": 114.5,
        "beam_m": 16.5,
        "draft_m": 5.8,
        "freeboard_m": 5.2,
        "displacement_tonnes": 5184.0,
        "superstructure_or_rig_height_m": 12.0,
        "rig_solidity": 0.42,
        "hull_material": "steel",
        "is_modern": True,
        "mast_count": 0,
        "rig_type": "unmasted_power",
    },
    {
        "wreck_id": "u_166_1942",
        "vessel_name": "German Submarine U-166",
        "year": 1942,
        "loss_date_iso": "1942-07-30",
        "era_group": "modern_20c",
        "anchor_type": "sps",
        "anchor_lat": 28.666700,
        "anchor_lon": -88.716700,
        "anchor_source": "USS PC-566 wartime depth-charge attack fix (28-40N, 88-43W)",
        "resting_lat": 28.683333,
        "resting_lon": -88.700000,
        "resting_source": "2001 C&C Technologies / BOEM ROV confirmed seafloor resting site (1,524 m depth)",
        "water_depth_m": 1524.0,
        "drift_hours_est": 0.0,
        "length_m": 76.8,
        "beam_m": 6.8,
        "draft_m": 4.7,
        "freeboard_m": 1.8,
        "displacement_tonnes": 1232.0,
        "superstructure_or_rig_height_m": 4.0,
        "rig_solidity": 0.25,
        "hull_material": "steel",
        "is_modern": True,
        "mast_count": 0,
        "rig_type": "unmasted_power",
    },
    {
        "wreck_id": "uscgc_magnolia_1945",
        "vessel_name": "USCGC Magnolia",
        "year": 1945,
        "loss_date_iso": "1945-08-24",
        "era_group": "modern_20c",
        "anchor_type": "sps",
        "anchor_lat": 30.210833,
        "anchor_lon": -88.019444,
        "anchor_source": "NOAA AWOIS #449 NM37/45 reported collision sinking fix (30-12-39N, 88-01-10W)",
        "resting_lat": 30.213783,
        "resting_lon": -88.035603,
        "resting_source": "NOAA AWOIS #449 T5536/47 & H8526/60 confirmed survey off Mobile Point",
        "water_depth_m": 12.0,
        "drift_hours_est": 0.0,
        "length_m": 52.7,
        "beam_m": 9.1,
        "draft_m": 3.5,
        "freeboard_m": 2.6,
        "displacement_tonnes": 825.0,
        "superstructure_or_rig_height_m": 7.5,
        "rig_solidity": 0.35,
        "hull_material": "steel",
        "is_modern": True,
        "mast_count": 0,
        "rig_type": "unmasted_power",
    },
    {
        "wreck_id": "lct_415_1950",
        "vessel_name": "LCT 415",
        "year": 1950,
        "loss_date_iso": "1950-10-01",
        "era_group": "modern_20c",
        "anchor_type": "sps",
        "anchor_lat": 31.016667,
        "anchor_lon": -81.216667,
        "anchor_source": "NOAA AWOIS NM40/50 reported sinking fix (31-01N, 81-13W)",
        "resting_lat": 31.021531,
        "resting_lon": -81.208339,
        "resting_source": "NOAA AWOIS F00218WD/74 diver gauge & wire-drag survey (40 ft depth)",
        "water_depth_m": 12.2,
        "drift_hours_est": 0.0,
        "length_m": 36.3,
        "beam_m": 9.8,
        "draft_m": 1.4,
        "freeboard_m": 1.8,
        "displacement_tonnes": 286.0,
        "superstructure_or_rig_height_m": 3.5,
        "rig_solidity": 0.35,
        "hull_material": "steel",
        "is_modern": True,
        "mast_count": 0,
        "rig_type": "unmasted_power",
    },
    {
        "wreck_id": "la_profesora_ii_1977",
        "vessel_name": "La Profesora II",
        "year": 1977,
        "loss_date_iso": "1977-10-05",
        "era_group": "modern_20c",
        "anchor_type": "sps",
        "anchor_lat": 18.466667,
        "anchor_lon": -65.983333,
        "anchor_source": "NOAA AWOIS LNM40/77 reported sinking fix (18-28N, 65-59W)",
        "resting_lat": 18.464667,
        "resting_lon": -65.982944,
        "resting_source": "NOAA AWOIS H10077 OPR-I149-MI-83 Puerto Rico hydrographic survey",
        "water_depth_m": 11.0,
        "drift_hours_est": 0.0,
        "length_m": 10.7,
        "beam_m": 3.7,
        "draft_m": 1.2,
        "freeboard_m": 1.1,
        "displacement_tonnes": 16.0,
        "superstructure_or_rig_height_m": 2.5,
        "rig_solidity": 0.40,
        "hull_material": "wood",
        "is_modern": False,
        "mast_count": 0,
        "rig_type": "unmasted_power",
    },
    {
        "wreck_id": "fv_little_tub_1983",
        "vessel_name": "F/V Little Tub",
        "year": 1983,
        "loss_date_iso": "1983-11-16",
        "era_group": "modern_20c",
        "anchor_type": "lkp",
        "anchor_lat": 30.195000,
        "anchor_lon": -88.458333,
        "anchor_source": "NOAA AWOIS #3602 LNM48/83 (11/16/83) 8th CGD swamped/adrift LKP (30-11-42N, 88-27-30W)",
        "resting_lat": 30.196092,
        "resting_lon": -88.444614,
        "resting_source": "NOAA AWOIS #3602 H10206 hydrographic survey south of Petit Bois Island",
        "water_depth_m": 5.5,
        "drift_hours_est": 1.5,
        "length_m": 9.1,
        "beam_m": 3.2,
        "draft_m": 1.1,
        "freeboard_m": 1.0,
        "displacement_tonnes": 18.0,
        "superstructure_or_rig_height_m": 2.8,
        "rig_solidity": 0.40,
        "hull_material": "wood",
        "is_modern": False,
        "mast_count": 0,
        "rig_type": "unmasted_power",
    },
    {
        "wreck_id": "fv_lenore_1985",
        "vessel_name": "F/V Lenore",
        "year": 1985,
        "loss_date_iso": "1985-08-07",
        "era_group": "modern_20c",
        "anchor_type": "sps",
        "anchor_lat": 27.903333,
        "anchor_lon": -96.471667,
        "anchor_source": "NOAA AWOIS #4187 LNM34/85 (8/7/85) 8th CGD reported sinking fix (27-54-12N, 96-28-18W)",
        "resting_lat": 27.900897,
        "resting_lon": -96.472031,
        "resting_source": "NOAA AWOIS #4187 H11244/05 200% side-scan & multibeam survey (102 ft depth)",
        "water_depth_m": 31.1,
        "drift_hours_est": 0.0,
        "length_m": 18.9,
        "beam_m": 5.8,
        "draft_m": 2.3,
        "freeboard_m": 1.5,
        "displacement_tonnes": 80.0,
        "superstructure_or_rig_height_m": 4.8,
        "rig_solidity": 0.35,
        "hull_material": "steel",
        "is_modern": True,
        "mast_count": 0,
        "rig_type": "unmasted_power",
    },
    {
        "wreck_id": "fv_lucky_1986",
        "vessel_name": "F/V Lucky",
        "year": 1986,
        "loss_date_iso": "1986-06-15",
        "era_group": "modern_20c",
        "anchor_type": "sps",
        "anchor_lat": 30.125000,
        "anchor_lon": -88.621667,
        "anchor_source": "NOAA AWOIS #4752 LNM24/86 reported sinking fix (30-07-30N, 88-37-18W)",
        "resting_lat": 30.126194,
        "resting_lon": -88.630006,
        "resting_source": "NOAA AWOIS #4752 FE313SS/88 side-scan sonar survey (43 ft depth)",
        "water_depth_m": 13.1,
        "drift_hours_est": 0.0,
        "length_m": 21.3,
        "beam_m": 6.1,
        "draft_m": 2.4,
        "freeboard_m": 1.6,
        "displacement_tonnes": 95.0,
        "superstructure_or_rig_height_m": 5.0,
        "rig_solidity": 0.35,
        "hull_material": "steel",
        "is_modern": True,
        "mast_count": 0,
        "rig_type": "unmasted_power",
    },
    {
        "wreck_id": "fv_extreme_1989",
        "vessel_name": "F/V Extreme",
        "year": 1989,
        "loss_date_iso": "1989-08-01",
        "era_group": "modern_20c",
        "anchor_type": "sps",
        "anchor_lat": 26.200000,
        "anchor_lon": -97.133333,
        "anchor_source": "NOAA AWOIS LNM31/89 8th CGD reported sinking fix (26-12-00N, 97-08-00W)",
        "resting_lat": 26.217250,
        "resting_lon": -97.134172,
        "resting_source": "NOAA AWOIS H10472/93 side-scan sonar survey (18 m depth)",
        "water_depth_m": 18.0,
        "drift_hours_est": 0.0,
        "length_m": 16.8,
        "beam_m": 5.2,
        "draft_m": 2.1,
        "freeboard_m": 1.4,
        "displacement_tonnes": 65.0,
        "superstructure_or_rig_height_m": 4.5,
        "rig_solidity": 0.35,
        "hull_material": "steel",
        "is_modern": True,
        "mast_count": 0,
        "rig_type": "unmasted_power",
    },
    {
        "wreck_id": "uss_housatonic_1864",
        "vessel_name": "USS Housatonic",
        "year": 1864,
        "loss_date_iso": "1864-02-17",
        "era_group": "historical_pre1900",
        "anchor_type": "sps",
        "anchor_lat": 32.716667,
        "anchor_lon": -79.766667,
        "anchor_source": "NOAA AWOIS #515 Union blockade anchorage attack fix (32-43N, 79-46W)",
        "resting_lat": 32.719097,
        "resting_lon": -79.776119,
        "resting_source": "NOAA AWOIS #515 H874/1865 USC&GS hydrographic wire-drag survey (8.5 m depth)",
        "water_depth_m": 8.5,
        "drift_hours_est": 0.0,
        "length_m": 62.5,
        "beam_m": 11.6,
        "draft_m": 5.0,
        "freeboard_m": 3.0,
        "displacement_tonnes": 1240.0,
        "superstructure_or_rig_height_m": 24.0,
        "rig_solidity": 0.18,
        "hull_material": "wood",
        "is_modern": False,
        "mast_count": 3,
        "rig_type": "square",
    },
    # --- Additional BOEM / WWII U-Boat Log + NOAA AWOIS Hydrographic Survey Pairs ---
    {
        "wreck_id": "ss_caribsea_1942",
        "vessel_name": "SS Caribsea",
        "year": 1942,
        "loss_date_iso": "1942-03-11",
        "era_group": "modern_20c",
        "anchor_type": "sps",
        "anchor_lat": 34.595278,
        "anchor_lon": -76.300556,
        "anchor_source": "NOAA AWOIS #602 U-158 torpedo sinking datum off Cape Lookout (34-35-43N, 76-18-02W)",
        "resting_lat": 34.606997,
        "resting_lon": -76.314633,
        "resting_source": "NOAA AWOIS #602 F00052WD/43-44 USC&GS wire-drag survey (14.9 m depth, High quality)",
        "water_depth_m": 14.9,
        "drift_hours_est": 0.0,
        "length_m": 79.6,
        "beam_m": 13.3,
        "draft_m": 5.6,
        "freeboard_m": 3.0,
        "displacement_tonnes": 4100.0,
        "superstructure_or_rig_height_m": 8.4,
        "rig_solidity": 0.30,
        "hull_material": "steel",
        "is_modern": True,
        "mast_count": 0,
        "rig_type": "unmasted_power",
    },
    {
        "wreck_id": "ss_r_w_gallagher_1942",
        "vessel_name": "SS R. W. Gallagher",
        "year": 1942,
        "loss_date_iso": "1942-07-13",
        "era_group": "modern_20c",
        "anchor_type": "lkp",
        "anchor_lat": 28.533333,
        "anchor_lon": -90.983333,
        "anchor_source": "U-67 01:40 torpedo abandonment LKP off Louisiana shelf (28-32N, 90-59W; capsized & drifted until 05:30)",
        "resting_lat": 28.541908,
        "resting_lon": -90.973422,
        "resting_source": "NOAA AWOIS #248 surveyed wreck site on Louisiana continental shelf (36 m depth)",
        "water_depth_m": 36.0,
        "drift_hours_est": 3.8,
        "length_m": 135.7,
        "beam_m": 19.6,
        "draft_m": 8.4,
        "freeboard_m": 4.0,
        "displacement_tonnes": 11400.0,
        "superstructure_or_rig_height_m": 10.2,
        "rig_solidity": 0.28,
        "hull_material": "steel",
        "is_modern": True,
        "mast_count": 0,
        "rig_type": "unmasted_power",
    },
    {
        "wreck_id": "ss_oaxaca_1942",
        "vessel_name": "SS Oaxaca",
        "year": 1942,
        "loss_date_iso": "1942-07-26",
        "era_group": "modern_20c",
        "anchor_type": "lkp",
        "anchor_lat": 28.383333,
        "anchor_lon": -96.133333,
        "anchor_source": "U-171 war diary torpedo attack LKP off Matagorda / Port O'Connor, TX (28-23N, 96-08W)",
        "resting_lat": 28.374128,
        "resting_lon": -96.186183,
        "resting_source": "NOAA AWOIS #229 H11177/03 hydrographic & side-scan sonar survey (19 m depth)",
        "water_depth_m": 19.0,
        "drift_hours_est": 2.0,
        "length_m": 110.0,
        "beam_m": 15.6,
        "draft_m": 6.8,
        "freeboard_m": 3.6,
        "displacement_tonnes": 6200.0,
        "superstructure_or_rig_height_m": 9.2,
        "rig_solidity": 0.30,
        "hull_material": "steel",
        "is_modern": True,
        "mast_count": 0,
        "rig_type": "unmasted_power",
    },
    {
        "wreck_id": "ss_amazone_1942",
        "vessel_name": "SS Amazone",
        "year": 1942,
        "loss_date_iso": "1942-05-06",
        "era_group": "modern_20c",
        "anchor_type": "lkp",
        "anchor_lat": 27.350000,
        "anchor_lon": -80.066667,
        "anchor_source": "U-333 war diary torpedo abandonment LKP off Hutchinson Island, FL (27-21N, 80-04W)",
        "resting_lat": 27.394490,
        "resting_lon": -80.051980,
        "resting_source": "NOAA AWOIS #166 charted wreck survey off Fort Pierce, FL (25 m depth)",
        "water_depth_m": 25.0,
        "drift_hours_est": 1.8,
        "length_m": 75.0,
        "beam_m": 11.4,
        "draft_m": 4.6,
        "freeboard_m": 2.9,
        "displacement_tonnes": 2150.0,
        "superstructure_or_rig_height_m": 8.2,
        "rig_solidity": 0.32,
        "hull_material": "steel",
        "is_modern": True,
        "mast_count": 0,
        "rig_type": "unmasted_power",
    },
    {
        "wreck_id": "ss_cities_service_empire_1942",
        "vessel_name": "SS Cities Service Empire",
        "year": 1942,
        "loss_date_iso": "1942-02-22",
        "era_group": "modern_20c",
        "anchor_type": "lkp",
        "anchor_lat": 28.416667,
        "anchor_lon": -80.033333,
        "anchor_source": "U-128 war diary torpedo abandonment LKP off Cape Canaveral, FL (28-25N, 80-02W)",
        "resting_lat": 28.391947,
        "resting_lon": -80.041422,
        "resting_source": "NOAA AWOIS #233 Eighth Naval District / diver-verified wreck site (50 m depth)",
        "water_depth_m": 50.0,
        "drift_hours_est": 1.5,
        "length_m": 141.7,
        "beam_m": 18.3,
        "draft_m": 8.5,
        "freeboard_m": 4.1,
        "displacement_tonnes": 11600.0,
        "superstructure_or_rig_height_m": 10.4,
        "rig_solidity": 0.28,
        "hull_material": "steel",
        "is_modern": True,
        "mast_count": 0,
        "rig_type": "unmasted_power",
    },
    {
        "wreck_id": "ss_naeco_1942",
        "vessel_name": "SS Naeco",
        "year": 1942,
        "loss_date_iso": "1942-03-23",
        "era_group": "modern_20c",
        "anchor_type": "lkp",
        "anchor_lat": 34.011667,
        "anchor_lon": -76.650000,
        "anchor_source": "NOAA AWOIS #571 U-124 torpedo breakup LKP SE of Cape Lookout (34-00-42N, 76-39-00W)",
        "resting_lat": 34.025350,
        "resting_lon": -76.647944,
        "resting_source": "NOAA AWOIS #571 F00052WD/43-44 & F00149WD/55-56 USC&GS wire-drag survey (38.1 m depth, High quality)",
        "water_depth_m": 38.1,
        "drift_hours_est": 1.5,
        "length_m": 129.5,
        "beam_m": 17.4,
        "draft_m": 8.1,
        "freeboard_m": 3.8,
        "displacement_tonnes": 7900.0,
        "superstructure_or_rig_height_m": 9.6,
        "rig_solidity": 0.28,
        "hull_material": "steel",
        "is_modern": True,
        "mast_count": 0,
        "rig_type": "unmasted_power",
    },
    {
        "wreck_id": "hms_senateur_duhamel_1942",
        "vessel_name": "HMS Senateur Duhamel",
        "year": 1942,
        "loss_date_iso": "1942-05-06",
        "era_group": "modern_20c",
        "anchor_type": "sps",
        "anchor_lat": 34.551667,
        "anchor_lon": -76.570556,
        "anchor_source": "NOAA AWOIS #599 LNM19/42 (5/13/42) reported collision sinking fix off Beaufort Inlet (34-33-06N, 76-34-14W)",
        "resting_lat": 34.550947,
        "resting_lon": -76.601283,
        "resting_source": "NOAA AWOIS #599 F00036WD/42 USC&GS wire-drag survey (15.0 m depth, High quality)",
        "water_depth_m": 15.0,
        "drift_hours_est": 0.0,
        "length_m": 63.1,
        "beam_m": 10.1,
        "draft_m": 4.8,
        "freeboard_m": 2.4,
        "displacement_tonnes": 1350.0,
        "superstructure_or_rig_height_m": 6.8,
        "rig_solidity": 0.34,
        "hull_material": "steel",
        "is_modern": True,
        "mast_count": 0,
        "rig_type": "unmasted_power",
    },
    {
        "wreck_id": "fv_old_soul_1992",
        "vessel_name": "F/V Old Soul",
        "year": 1992,
        "loss_date_iso": "1992-09-08",
        "era_group": "modern_20c",
        "anchor_type": "sps",
        "anchor_lat": 32.066667,
        "anchor_lon": -80.603333,
        "anchor_source": "NOAA AWOIS #9340 LNM37/92 (9/8/92) 7th CGD reported sinking fix (32-04-00N, 80-36-12W)",
        "resting_lat": 32.067919,
        "resting_lon": -80.603786,
        "resting_source": "NOAA AWOIS #9340 H10627/95 NOAA hydrographic survey off Hilton Head, SC (13.1 m depth, High quality)",
        "water_depth_m": 13.1,
        "drift_hours_est": 0.0,
        "length_m": 18.5,
        "beam_m": 5.3,
        "draft_m": 2.1,
        "freeboard_m": 1.4,
        "displacement_tonnes": 72.0,
        "superstructure_or_rig_height_m": 4.4,
        "rig_solidity": 0.38,
        "hull_material": "steel",
        "is_modern": True,
        "mast_count": 0,
        "rig_type": "unmasted_power",
    },
    {
        "wreck_id": "pc_great_white_1989",
        "vessel_name": "P/C Great White",
        "year": 1989,
        "loss_date_iso": "1989-12-19",
        "era_group": "modern_20c",
        "anchor_type": "sps",
        "anchor_lat": 31.925333,
        "anchor_lon": -80.907167,
        "anchor_source": "NOAA AWOIS #8902 LNM51/89 (12/19/89) 7th CGD reported sinking fix (31-55-31.2N, 80-54-25.8W)",
        "resting_lat": 31.927208,
        "resting_lon": -80.909256,
        "resting_source": "NOAA AWOIS #8902 H10576/94 charted wreck survey off Wassaw Sound, GA (6.5 m depth, High quality)",
        "water_depth_m": 6.5,
        "drift_hours_est": 0.0,
        "length_m": 20.7,
        "beam_m": 5.8,
        "draft_m": 1.8,
        "freeboard_m": 2.1,
        "displacement_tonnes": 64.0,
        "superstructure_or_rig_height_m": 4.5,
        "rig_solidity": 0.44,
        "hull_material": "wood",
        "is_modern": True,
        "mast_count": 0,
        "rig_type": "unmasted_power",
    },
    # --- Named AWOIS casualties recovered via truncated-coordinate archival audit ---
    {
        "wreck_id": "mount_dirfys_1936",
        "vessel_name": "SS Mount Dirfys",
        "year": 1936,
        "loss_date_iso": "1936-12-26",
        "era_group": "modern_20c",
        "anchor_type": "sps",
        "anchor_lat": 33.615000,
        "anchor_lon": -77.861944,
        "anchor_source": "NOAA AWOIS #539 NM94/36 (12/31/36) & Chart 11536 abandonment fix on Frying Pan Shoals (33-36-54N, 77-51-43W)",
        "resting_lat": 33.617342,
        "resting_lon": -77.858056,
        "resting_source": "NOAA AWOIS #539 & ENC H-9389 hydrographic survey (12 ft / 3.6 m least depth)",
        "water_depth_m": 3.6,
        "drift_hours_est": 0.0,
        "length_m": 121.9,
        "beam_m": 15.9,
        "draft_m": 7.6,
        "freeboard_m": 3.8,
        "displacement_tonnes": 8200.0,
        "superstructure_or_rig_height_m": 9.5,
        "rig_solidity": 0.28,
        "hull_material": "steel",
        "is_modern": True,
        "mast_count": 0,
        "rig_type": "unmasted_power",
    },
    {
        "wreck_id": "carl_o_1982",
        "vessel_name": "Tug Carl O",
        "year": 1982,
        "loss_date_iso": "1982-04-14",
        "era_group": "modern_20c",
        "anchor_type": "sps",
        "anchor_lat": 18.471944,
        "anchor_lon": -66.131944,
        "anchor_source": "NOAA AWOIS #2779 LNM15/82 reported casualty fix near Bahia de San Juan Buoy 4 (18-28-19N, 66-07-55W)",
        "resting_lat": 18.468417,
        "resting_lon": -66.132389,
        "resting_source": "NOAA AWOIS #2779 H10073/83 hydrographic survey",
        "water_depth_m": 3.5,
        "drift_hours_est": 0.0,
        "length_m": 22.0,
        "beam_m": 6.8,
        "draft_m": 2.6,
        "freeboard_m": 1.6,
        "displacement_tonnes": 140.0,
        "superstructure_or_rig_height_m": 5.5,
        "rig_solidity": 0.35,
        "hull_material": "steel",
        "is_modern": True,
        "mast_count": 0,
        "rig_type": "unmasted_power",
    },
    {
        "wreck_id": "fv_sea_gull_1993",
        "vessel_name": "F/V Sea Gull",
        "year": 1993,
        "loss_date_iso": "1993-02-09",
        "era_group": "modern_20c",
        "anchor_type": "sps",
        "anchor_lat": 28.965000,
        "anchor_lon": -94.660000,
        "anchor_source": "NOAA AWOIS #10939 LNM 6/93 (2/9/93) USCG District 8 sinking report (28/57/54.0N, 094/39/36.0W)",
        "resting_lat": 28.969597,
        "resting_lon": -94.660547,
        "resting_source": "NOAA AWOIS #10939 & ENC L-1250/03 relocated hydrographic survey (45 ft / 13.7 m depth)",
        "water_depth_m": 13.7,
        "drift_hours_est": 0.0,
        "length_m": 16.8,
        "beam_m": 5.2,
        "draft_m": 2.1,
        "freeboard_m": 1.5,
        "displacement_tonnes": 68.0,
        "superstructure_or_rig_height_m": 5.0,
        "rig_solidity": 0.32,
        "hull_material": "steel",
        "is_modern": True,
        "mast_count": 0,
        "rig_type": "unmasted_power",
    },
]

# Deterministic blind out-of-sample holdout IDs (strictly withheld from InverseBacktrackModel.fit;
# balanced across modern LKP drift wrecks and surveyed SPS wrecks with date-specific ERA5 winds).
BLIND_HOLDOUT_IDS = {
    "ss_gulfoil_1942",
    "ss_papoose_1942",
    "uss_sturtevant_1942",
    "lb_seacor_power_2021",
    "ss_cassimer_1942",
    "ss_heredia_1942",
    "fv_little_tub_1983",
    "fv_lucky_1986",
    "ss_oaxaca_1942",
    "fv_lenore_1985",
    "fv_sea_gull_1993",
    "gunsmoke_1977",
    "whippoor_will_1973",
}

STRICT_COORD_RE = re.compile(
    r"(?:LAT(?:ITUDE)?\.?\s*[:=]?\s*(\d{2})\s*[-°/\s]\s*(\d{1,2}(?:\.\d+)?)(?:\s*[-'′/\s]\s*(\d{1,2}(?:\.\d+)?))?\s*[NS]?"
    r"[\s,;/]+LON(?:G|GITUDE)?\.?\s*[:=]?\s*(\d{2,3})\s*[-°/\s]\s*(\d{1,2}(?:\.\d+)?)(?:\s*[-'′/\s]\s*(\d{1,2}(?:\.\d+)?))?\s*[EW]?)"
    r"|"
    r"(?:(\d{2})\s*[-°/]\s*(\d{1,2}(?:\.\d+)?)(?:\s*[-'′/]\s*(\d{1,2}(?:\.\d+)?))?\s*['′\"″]?\s*[N]"
    r"[\s,;/]+(?:LON(?:G)?\.?\s*)?(\d{2,3})\s*[-°/]\s*(\d{1,2}(?:\.\d+)?)(?:\s*[-'′/]\s*(\d{1,2}(?:\.\d+)?))?\s*['′\"″]?\s*[W])"
    r"|"
    r"(?:(\d{2})\s+(\d{1,2}(?:\.\d+)?)\s+(\d{1,2}(?:\.\d+)?)\s*[N][\s,;/]+(\d{2,3})\s+(\d{1,2}(?:\.\d+)?)\s+(\d{1,2}(?:\.\d+)?)\s*[W])",
    re.I,
)

CLERICAL_STAMP_RE = re.compile(
    r"(?:\(\s*(?:ENT|ENTERED|UPD|UPDATED)[^)]{0,40}\)|(?:ENTERED|UPDATED|BUOY\s+DISCONTINUED)\s+(?:APPROX\.?\s*)?\d{1,2}/\d{1,2}/\d{2,4})",
    re.I,
)
LNM_EXPLICIT_DATE_RE = re.compile(
    r"\b(?:LNM|LMM|NM)\s*\d{1,3}/(\d{2})\s*(?:\(|--\s*(?:\d+\s*TH\s*CGD|\d*CGD\d*)[;,]\s*)(\d{1,2})/(\d{1,2})/(\d{2,4})\b",
    re.I,
)
CASUALTY_SLASH_DATE_RE = re.compile(
    r"\b(?:SUNK|SANK|LOST|TORPEDOED|FOUNDERED|CAPSIZED|GROUNDED|WRECKED|BURNED|ABANDONED|COLLIDED)\b"
    r"[^.;]{0,36}?\b(0?[1-9]|1[0-2])/(0?[1-9]|[12]\d|3[01])/(\d{2}|\d{4})\b(?!\s*[NSEW°'\"])",
    re.I,
)
MONTH_NAME_RE = re.compile(
    r"\b(JANUARY|FEBRUARY|MARCH|APRIL|MAY|JUNE|JULY|AUGUST|SEPTEMBER|OCTOBER|NOVEMBER|DECEMBER|"
    r"JAN|FEB|MAR|APR|JUN|JUL|AUG|SEP|SEPT|OCT|NOV|DEC)\.?\s+(\d{1,2}),?\s*(\d{4})\b",
    re.I,
)
MONTH_MAP = {
    "JAN": 1, "JANUARY": 1, "FEB": 2, "FEBRUARY": 2, "MAR": 3, "MARCH": 3,
    "APR": 4, "APRIL": 4, "MAY": 5, "JUN": 6, "JUNE": 6, "JUL": 7, "JULY": 7,
    "AUG": 8, "AUGUST": 8, "SEP": 9, "SEPT": 9, "SEPTEMBER": 9, "OCT": 10, "OCTOBER": 10,
    "NOV": 11, "NOVEMBER": 11, "DEC": 12, "DECEMBER": 12,
}
SURVEY_CITE_RE = re.compile(r"\b(?:H\d{4,5}|F\d{4,5}[A-Z]*|FE\d{2,5}[A-Z]*|T\d{4,5})/(\d{2,4})\b", re.I)
BAD_HIST_RE = re.compile(
    r"(FAILED\s+TO\s+LOCATE|UNABLE\s+TO\s+BE\s+LOCATED|NOT\s+LOCATED|NOT\s+INVESTIGATED|"
    r"DISPROVED|NEGATIVE\s+RESULTS|SECOND\s+WRECK|SALVAGED|SALVAGE\s+OPERATIONS|REMOVED\s+FROM|"
    r"FISH\s+HAVEN|ARTIFICIAL\s+REEF|OCEAN\s+DUMPING|DUMP\s+SITE|REPORTED\s+ALSO\s+AT|"
    r"SHOWING\s+ABOVE\s+WATER|VISIBLE\s+WRECK|VESSEL\s+AGROUND)",
    re.I,
)
TON_RE = re.compile(r"\b(\d[\d,]{1,6})\s*(?:GT|GRT|G\.T\.|TONS?|TON|DWT|NT)\b", re.I)
LEN_RE = re.compile(
    r"\b(\d{2,3}(?:\.\d+)?)\s*(?:-|\s)?(?:FT\.?|FEET|FOOT|')\s*"
    r"(?:L\b|LONG|LENGTH|LOA|STEEL|WOOD|WOODEN|FIBERGLASS|HULL|F/V|M/V|S/S|TUG|TRAWLER|SHRIMPER|VESSEL|BOAT|BARGE|TANKER|FREIGHTER|SCHOONER|CRUISER|PLEASURE)\b",
    re.I,
)
BAD_NAMES = {
    "UNKNOWN", "OBSTRUCTION", "UNIDENTIFIED", "WRECK", "SUBMERGED WRECK",
    "BARGE", "SUNKEN BARGE", "TUG", "SCHOONER", "BOAT", "VESSEL",
    "FISHING VESSEL", "SHRIMP BOAT", "DRILL RIG", "PLATFORM",
    "DUMP SITE", "FISH HAVEN", "ARTIFICIAL REEF", "SPOIL AREA", "PIPE", "PILING", "PILINGS", "BUOY",
}


def _norm_key(name: str) -> str:
    cleaned = re.sub(r"\b(ss|mv|fv|f/v|m/v|s/s|uss|hms|uscgc|rms|p/c|l/b|barge)\b", "", name.lower())
    return re.sub(r"[^a-z0-9]+", "", cleaned)


def _slugify(name: str, year: int) -> str:
    s = re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")[:36]
    return f"awois_{s}_{year}"


def _expand_year(y_raw: int) -> int:
    if y_raw >= 1800:
        return y_raw
    return (1900 + y_raw) if y_raw >= 15 else (2000 + y_raw)


def _convert_sounding_to_meters(depth_val: Any, sounding_ty: Any, etopo_fallback_m: float) -> float:
    """Convert AWOIS depth attribute according to ``soundingTy`` (Feet, Meters, or Fathoms)."""
    try:
        raw_d = float(depth_val or 0.0)
    except (TypeError, ValueError):
        raw_d = 0.0
    if raw_d <= 1.0:
        return round(max(2.0, etopo_fallback_m), 1)
    st = str(sounding_ty or "").strip().lower()
    if "fathom" in st:
        return round(max(2.0, raw_d * 1.8288), 1)
    if "meter" in st:
        return round(max(2.0, raw_d), 1)
    # Default NOAA AWOIS sounding unit is Feet and tenths
    return round(max(2.0, raw_d * 0.3048), 1)


def _extract_coords(text: str) -> List[Tuple[float, float, int, int]]:
    out = []
    for m in STRICT_COORD_RE.finditer(text):
        g = m.groups()
        if g[0] is not None:
            d1, m1, s1, d2, m2, s2 = g[0:6]
        elif g[6] is not None:
            d1, m1, s1, d2, m2, s2 = g[6:12]
        else:
            d1, m1, s1, d2, m2, s2 = g[12:18]
        d1f, m1f = float(d1), float(m1)
        d2f, m2f = float(d2), float(m2)
        s1f = float(s1) if s1 else 0.0
        s2f = float(s2) if s2 else 0.0
        if not (8.0 <= d1f <= 36.0 and 55.0 <= d2f <= 99.0 and m1f < 60.0 and m2f < 60.0 and s1f < 60.0 and s2f < 60.0):
            continue
        la = d1f + m1f / 60.0 + s1f / 3600.0
        lo = -(d2f + m2f / 60.0 + s2f / 3600.0)
        out.append((la, lo, m.start(), m.end()))
    return out


def _extract_verified_casualty_date(clean_hist: str, attr_year: Any) -> Tuple[Optional[int], Optional[str]]:
    """Extract an explicit calendar casualty date; never guess dates from LNM week numbers."""
    yr_attr = int(attr_year) if attr_year and 1850 <= int(attr_year) <= 2025 else None
    scrubbed = CLERICAL_STAMP_RE.sub(" ", clean_hist)

    m = CASUALTY_SLASH_DATE_RE.search(scrubbed)
    if m:
        mo, dy, y_full = int(m.group(1)), int(m.group(2)), _expand_year(int(m.group(3)))
        if 1 <= mo <= 12 and 1 <= dy <= 31 and 1850 <= y_full <= 2025:
            if yr_attr is None or abs(y_full - yr_attr) <= 1:
                return y_full, f"{y_full:04d}-{mo:02d}-{dy:02d}"

    mm = MONTH_NAME_RE.search(scrubbed)
    if mm:
        mo = MONTH_MAP[mm.group(1).upper()]
        dy, y_full = int(mm.group(2)), int(mm.group(3))
        if 1 <= dy <= 31 and 1850 <= y_full <= 2025:
            if yr_attr is None or abs(y_full - yr_attr) <= 1:
                return y_full, f"{y_full:04d}-{mo:02d}-{dy:02d}"

    lm = LNM_EXPLICIT_DATE_RE.search(scrubbed)
    if lm:
        mo, dy, y_full = int(lm.group(2)), int(lm.group(3)), _expand_year(int(lm.group(4)))
        if 1 <= mo <= 12 and 1 <= dy <= 31 and 1850 <= y_full <= 2025:
            if yr_attr is None or abs(y_full - yr_attr) <= 1:
                return y_full, f"{y_full:04d}-{mo:02d}-{dy:02d}"

    return None, None


def _has_post_loss_survey(clean_hist: str, loss_year: int) -> Optional[str]:
    """Verify at least one NOAA/USC&GS hydrographic survey ID conducted in or after ``loss_year``."""
    for m in SURVEY_CITE_RE.finditer(clean_hist):
        s_yr = _expand_year(int(m.group(1)))
        if s_yr >= loss_year:
            return m.group(0).upper()
    return None


def _estimate_vessel_geometry(name: str, hist: str) -> Dict[str, Any]:
    """Derive universal hull geometry from AWOIS narrative length, tonnage & vessel class."""
    txt = f"{name} {hist}".upper()

    tm = TON_RE.search(hist)
    ton = float(tm.group(1).replace(",", "")) if tm else None
    if ton is not None and (ton < 5.0 or ton > 120000.0):
        ton = None

    lm = LEN_RE.search(hist)
    len_m = round(float(lm.group(1)) * 0.3048, 1) if lm and 18.0 <= float(lm.group(1)) <= 900.0 else None

    is_wood = any(w in txt for w in ("WOOD", "WOODEN", "SCHOONER", "SLOOP", "BRIG", "MINESWEEPER"))
    is_tanker_ship = any(
        w in txt for w in ("TANKER", "FREIGHTER", "CARGO", "STEAMER", "STEAMSHIP", "DESTROYER", "SUBMARINE", "COLLIER")
    )
    is_trawler = any(w in txt for w in ("F/V", "TRAWLER", "SHRIMPER", "FISHING", "TUG", "SHRIMP"))
    is_cruiser = any(w in txt for w in ("PLEASURE", "CRUISER", "YACHT", "P/C", "FIBERGLASS"))

    if is_tanker_ship:
        if len_m is None:
            len_m = round(max(45.0, min(175.0, 7.5 * ((ton or 3500.0) ** (1.0 / 3.0)))), 1)
        if ton is None:
            ton = round(max(400.0, (len_m / 115.0) ** 3 * 4500.0), 1)
        beam_m = round(len_m * 0.145, 1)
        draft_m = round(max(3.2, min(10.5, len_m * 0.062)), 2)
        freeboard_m = round(max(2.0, min(6.0, len_m * 0.032)), 2)
        super_h = round(max(5.5, min(13.5, len_m * 0.085)), 1)
        solidity = 0.30
        hull = "wood" if is_wood else "steel"
    elif is_cruiser:
        len_m = len_m or 11.0
        ton = ton or round(max(8.0, (len_m / 12.0) ** 3 * 16.0), 1)
        beam_m = round(len_m * 0.30, 1)
        draft_m = round(max(0.8, len_m * 0.09), 2)
        freeboard_m = round(max(0.9, len_m * 0.11), 2)
        super_h = round(max(1.8, len_m * 0.20), 1)
        solidity = 0.45
        hull = "wood"
    else:
        len_m = len_m or (round(max(12.0, min(42.0, 4.8 * (ton ** (1.0 / 3.0)))), 1) if ton else 19.5)
        ton = ton or round(max(15.0, (len_m / 20.0) ** 3 * 85.0), 1)
        beam_m = round(len_m * 0.28, 1)
        draft_m = round(max(1.2, min(4.2, len_m * 0.11)), 2)
        freeboard_m = round(max(1.0, min(2.8, len_m * 0.08)), 2)
        super_h = round(max(2.6, min(7.5, len_m * 0.24)), 1)
        solidity = 0.38 if is_trawler else 0.42
        hull = "wood" if is_wood else "steel"

    return {
        "length_m": len_m,
        "beam_m": beam_m,
        "draft_m": draft_m,
        "freeboard_m": freeboard_m,
        "displacement_tonnes": ton,
        "superstructure_or_rig_height_m": super_h,
        "rig_solidity": solidity,
        "hull_material": hull,
        "is_modern": not (is_wood and ("SCHOONER" in txt or "SLOOP" in txt)),
        "mast_count": 2 if "SCHOONER" in txt else 0,
        "rig_type": "fore_and_aft" if "SCHOONER" in txt else "unmasted_power",
    }


def _load_canonical_benchmark_records(reanalysis: HistoricalReanalysisProvider) -> List[Dict[str, Any]]:
    """Build all 10 curated_benchmark records directly from canonical ``cases/benchmarks/*.yaml``."""
    records: List[Dict[str, Any]] = []
    for yaml_path in sorted(BENCHMARK_CASES_DIR.glob("*.yaml")):
        dossier = load_dossier(yaml_path)
        if dossier.ground_truth is None:
            continue
        prof = dossier.vessel.to_vessel_profile(class_name=dossier.case_id)
        u10: Optional[float] = round(dossier.environment.u10_wind_m_s, 2)
        v10: Optional[float] = round(dossier.environment.v10_wind_m_s, 2)
        wind_src = "archival_dossier_storm"
        if dossier.loss_date_iso and dossier.year >= 1800:
            snap = reanalysis.get_forcing(dossier.lkp.lat, dossier.lkp.lon, dossier.loss_date_iso)
            if snap is not None:
                wind_src = snap.source
                # Post-1851 IBTrACS hurricane benchmarks resolve vortex winds dynamically from IBTrACS
                if dossier.environment.archival_storm is not None and dossier.year >= 1851:
                    u10 = round(snap.u10_wind_m_s, 2)
                    v10 = round(snap.v10_wind_m_s, 2)

        records.append({
            "wreck_id": dossier.case_id,
            "vessel_name": dossier.vessel_name,
            "year": int(dossier.year),
            "loss_date_iso": dossier.loss_date_iso,
            "era_group": "modern_20c" if dossier.year >= 1900 else "historical_pre1900",
            "anchor_type": dossier.lkp.anchor_type,
            "anchor_lat": round(dossier.lkp.lat, 6),
            "anchor_lon": round(dossier.lkp.lon, 6),
            "anchor_source": dossier.lkp.location_description or (dossier.sources[0] if dossier.sources else "Canonical YAML dossier LKP"),
            "resting_lat": round(dossier.ground_truth.lat, 6),
            "resting_lon": round(dossier.ground_truth.lon, 6),
            "resting_source": dossier.sources[-1] if dossier.sources else "Confirmed archaeological seafloor survey",
            "water_depth_m": float(dossier.environment.water_depth_m),
            "drift_hours_est": float(dossier.lkp.drift_duration_hours),
            "length_m": round(prof.length_m, 1),
            "beam_m": round(prof.beam_m, 1),
            "draft_m": round(prof.draft_meters, 2),
            "freeboard_m": round(prof.freeboard_meters, 2),
            "displacement_tonnes": round(prof.displacement_tonnes, 1),
            "superstructure_or_rig_height_m": round(prof.superstructure_or_rig_height_m, 1),
            "rig_solidity": round(prof.rig_solidity, 3),
            "hull_material": prof.hull_material,
            "is_modern": bool(prof.is_modern),
            "mast_count": int(prof.mast_count),
            "rig_type": prof.rig_type.value,
            "u10_wind_m_s": u10,
            "v10_wind_m_s": v10,
            "reanalysis_wind_source": wind_src,
            "benchmark_role": "curated_benchmark",
        })
    return records


def _load_external_paired_json(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        return []
    raw = json.loads(path.read_text(encoding="utf-8"))
    recs = raw.get("records", raw) if isinstance(raw, dict) else raw
    return [dict(r) for r in recs if isinstance(r, dict)]


def main() -> int:
    include_llm_mined = ("--no-llm-mined" not in sys.argv) or ("--include-llm-mined" in sys.argv)
    etopo = load_etopo_bathymetry(resolve_best_bathymetry_path())
    coast = get_cached_coastline_mask()
    reanalysis = HistoricalReanalysisProvider(allow_network=True)

    final_records: List[Dict[str, Any]] = []
    seen_keys = set()
    seen_ids = set()

    combined_primary = list(VERIFIED_PRIMARY_PAIRS) + _load_external_paired_json(UBOAT_BOEM_PATH)
    if include_llm_mined:
        combined_primary.extend(_load_external_paired_json(LLM_MINED_PAIRED_PATH))

    # 1. Enrich verified primary-source, U-Boat/BOEM, & named LLM-mined pairs with ERA5 / 20CRv3 / ICOADS forcing
    for raw_rec in combined_primary:
        rec = dict(raw_rec)
        for extra_k in ("candidate_id", "llm_confidence", "offset_km", "evidence_quote"):
            rec.pop(extra_k, None)
        wid = rec["wreck_id"]
        nk = _norm_key(rec["vessel_name"])
        if wid in seen_ids or (nk and nk in seen_keys):
            continue
        if any(
            bad in rec["vessel_name"].upper()
            for bad in ("UNKNOWN", "UNIDENTIFIED", "UNSPECIFIED", "SHRIMP BOAT", "22 FT F/V", "TX 7801-WS")
        ):
            continue
        seen_ids.add(wid)
        if nk:
            seen_keys.add(nk)
        rec["benchmark_role"] = "blind_holdout" if wid in BLIND_HOLDOUT_IDS else "calibration"
        u10, v10, wind_src = rec.get("u10_wind_m_s"), rec.get("v10_wind_m_s"), rec.get("reanalysis_wind_source") or "climatology_fallback"
        # Preserve documented pre-1851 hurricane eyewitness vectors where IBTrACS does not exist
        has_pre1851_hurricane = (u10 is not None and v10 is not None and int(rec["year"]) < 1851)
        if not has_pre1851_hurricane and rec.get("loss_date_iso") and int(rec["year"]) >= 1800:
            snap = reanalysis.get_forcing(float(rec["anchor_lat"]), float(rec["anchor_lon"]), rec["loss_date_iso"])
            if snap is not None:
                u10 = round(snap.u10_wind_m_s, 2)
                v10 = round(snap.v10_wind_m_s, 2)
                wind_src = snap.source
        rec["u10_wind_m_s"] = u10
        rec["v10_wind_m_s"] = v10
        rec["reanalysis_wind_source"] = wind_src
        final_records.append(rec)

    # 2. Load all 10 canonical benchmark wrecks directly from cases/benchmarks/*.yaml (withheld from fit)
    for b_rec in _load_canonical_benchmark_records(reanalysis):
        seen_keys.add(_norm_key(b_rec["vessel_name"]))
        final_records.append(b_rec)

    # 3. Mine strictly verified High-quality surveyed + explicitly dated NOAA AWOIS pairs
    raw_awois = json.loads(AWOIS_PATH.read_text(encoding="utf-8"))
    feats = raw_awois.get("features", raw_awois) if isinstance(raw_awois, dict) else raw_awois

    mined: List[Dict[str, Any]] = []
    for f in feats:
        a = f.get("attributes", f)
        name = str(a.get("vesselTerm") or "").strip()
        if not name or name.upper() in BAD_NAMES or len(name) < 3:
            continue
        if any(b in name.upper() for b in ("DUMP SITE", "FISH HAVEN", "OBSTR", "UNKNOWN", "BARGE")):
            continue
        nk = _norm_key(name)
        if not nk or nk in seen_keys:
            continue

        # C3: Require NOAA AWOIS High position quality
        pos_q = str(a.get("positionQu") or "").strip()
        if pos_q != "High":
            continue

        raw_hist = str(a.get("history") or "")
        clean_hist = re.sub(r"[^\x20-\x7e]+", " ", raw_hist)
        if not clean_hist or BAD_HIST_RE.search(clean_hist):
            continue

        rest_lat, rest_lon = a.get("latitudeDD"), a.get("longitudeD")
        if rest_lat is None or rest_lon is None:
            continue
        rest_lat, rest_lon = float(rest_lat), float(rest_lon)
        if not (8.0 <= rest_lat <= 35.5 and -98.0 <= rest_lon <= -55.0):
            continue

        et_depth = float(etopo.sample_depth_bilinear(rest_lat, rest_lon))
        if et_depth <= 1.5:
            continue
        if coast is not None and coast.is_land(rest_lat, rest_lon):
            continue

        yr, loss_date = _extract_verified_casualty_date(clean_hist, a.get("yearSunk"))
        if yr is None or loss_date is None or yr < 1850:
            continue

        survey_id = _has_post_loss_survey(clean_hist, yr)
        if survey_id is None:
            continue

        coords = _extract_coords(clean_hist)

        best = None
        for la, lo, s_idx, e_idx in coords:
            dist_m = haversine_distance_m(la, lo, rest_lat, rest_lon)
            if not (220.0 <= dist_m <= 35000.0):
                continue
            if coast is not None and coast.is_land(la, lo):
                continue
            ctx = clean_hist[max(0, s_idx - 140) : min(len(clean_hist), e_idx + 90)]
            ctx_u = ctx.upper()
            pre_ctx = clean_hist[max(0, s_idx - 75) : s_idx].upper()
            if any(w in ctx_u for w in ("BUOY ESTABLISHED", "BUOY DISCONTINUED", "ORIGINATING FROM", "PLATFORM")):
                continue
            if any(w in pre_ctx for w in ("LIGHT ", "LIGHTHOUSE", "BEACON", "BUOY ", "DAYMARKER", "JETTY", "FLOOD GATES")):
                continue
            score = 0
            if any(w in ctx_u for w in ("SANK", "SUNK", "TORPEDO", "FOUNDER", "CAPSIZ", "COLLID", "SINKING", "ABANDON", "DISTRESS")):
                score += 3
            if any(w in ctx_u for w in ("SIDESCAN", "SIDE SCAN", "MBES", "WIRE-DRAG", "WIRE DRAG", "MULTIBEAM", "FOUND IN POSITION")):
                score -= 2
            if best is None or (score, -s_idx) > (best[0], -best[3]):
                best = (score, la, lo, s_idx, ctx)

        if best is None or best[0] < 2:
            continue

        _, a_lat, a_lon, _, ctx = best
        water_depth_m = _convert_sounding_to_meters(a.get("depth"), a.get("soundingTy"), et_depth)
        geom = _estimate_vessel_geometry(name, clean_hist)

        snap = reanalysis.get_forcing(a_lat, a_lon, loss_date)
        if snap is None:
            continue
        u10 = round(snap.u10_wind_m_s, 2)
        v10 = round(snap.v10_wind_m_s, 2)
        wind_src = snap.source

        # C2: Determine anchor_type & prior drift_hours strictly from casualty narrative (NEVER dist_km)
        ctx_upper = ctx.upper()
        is_narrative_lkp = any(
            kw in ctx_upper for kw in ("ABANDON", "ADRIFT", "CAPSIZ", "DISTRESS", "SWAMP", "TOW")
        )
        anchor_type = "lkp" if is_narrative_lkp else "sps"
        drift_hours = 2.5 if is_narrative_lkp else 0.0

        rec_no = a.get("record") or a.get("awoisId") or ""
        wid = _slugify(name, yr)
        ctx_clean = re.sub(r"\s+", " ", ctx).strip()[:110]
        # Deterministic hash split for any newly mined AWOIS records (~25% blind holdout, independent of dist_km)
        h_bucket = int(hashlib.sha256(wid.encode("utf-8")).hexdigest()[:8], 16) % 4
        role = "blind_holdout" if h_bucket == 0 else "calibration"

        mined.append({
            "wreck_id": wid,
            "vessel_name": name.title(),
            "year": int(yr),
            "loss_date_iso": loss_date,
            "era_group": "modern_20c" if yr >= 1900 else "historical_pre1900",
            "anchor_type": anchor_type,
            "anchor_lat": round(a_lat, 6),
            "anchor_lon": round(a_lon, 6),
            "anchor_source": f"NOAA AWOIS #{rec_no} reported casualty fix ({ctx_clean})",
            "resting_lat": round(rest_lat, 6),
            "resting_lon": round(rest_lon, 6),
            "resting_source": f"NOAA AWOIS #{rec_no} confirmed hydrographic survey ({survey_id}, High quality)",
            "water_depth_m": water_depth_m,
            "drift_hours_est": drift_hours,
            **geom,
            "u10_wind_m_s": u10,
            "v10_wind_m_s": v10,
            "reanalysis_wind_source": wind_src,
            "benchmark_role": role,
        })
        seen_keys.add(nk)

    mined.sort(key=lambda r: r["wreck_id"])
    final_records.extend(mined)

    n_sps = sum(1 for r in final_records if r["anchor_type"] == "sps")
    n_lkp = sum(1 for r in final_records if r["anchor_type"] == "lkp")
    n_cal = sum(1 for r in final_records if r["benchmark_role"] == "calibration")
    n_bench = sum(1 for r in final_records if r["benchmark_role"] == "curated_benchmark")
    n_blind = sum(1 for r in final_records if r["benchmark_role"] == "blind_holdout")
    n_rean = sum(
        1 for r in final_records if str(r.get("reanalysis_wind_source", "")).startswith(("era5_", "noaa_20crv3_"))
    )

    payload = {
        "schema_version": "3.0",
        "description": (
            "Provenance-cited Caribbean, Gulf of Mexico, and Western Atlantic discovered shipwrecks pairing "
            "independently documented sinking/LKP positions with confirmed hydrographic/ROV/archaeological "
            "seafloor resting coordinates, universal hull geometry, and date-specific ERA5/20CRv3 wind vectors. "
            "All 10 curated_benchmark wrecks and all blind_holdout wrecks are strictly withheld from calibration."
        ),
        "summary": {
            "total_records": len(final_records),
            "calibration_cases": n_cal,
            "curated_benchmark_cases": n_bench,
            "blind_holdout_cases": n_blind,
            "sps_pairs": n_sps,
            "lkp_pairs": n_lkp,
            "reanalysis_enriched_cases": n_rean,
        },
        "records": final_records,
    }
    PAIRED_OUT_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    from src.models.inverse_backtracker import InverseBacktrackModel, load_paired_found_wrecks

    inv_out = REPO_ROOT / "data/processed/inverse_backtracker_model.pkl"
    inv_model = InverseBacktrackModel().fit(
        load_paired_found_wrecks(PAIRED_OUT_PATH),
        exclude_blind_holdout=True,
        exclude_benchmarks=True,
    )
    inv_model.save(inv_out)
    print(
        f"Wrote {len(final_records)} paired found wrecks -> {PAIRED_OUT_PATH} "
        f"(calibration={n_cal}, curated_benchmark={n_bench}, blind_holdout={n_blind}, "
        f"SPS={n_sps}, LKP={n_lkp}, real ERA5/20CRv3 winds={n_rean})"
    )
    print("\nBlind Holdout Benchmark Cases (strictly excluded from inverse calibration):")
    for r in final_records:
        if r["benchmark_role"] == "blind_holdout":
            dk = haversine_distance_m(r["anchor_lat"], r["anchor_lon"], r["resting_lat"], r["resting_lon"]) / 1000.0
            print(
                f"  {r['wreck_id']:32s} | {r['anchor_type']:3s} | {str(r['loss_date_iso']):16s} | "
                f"offset={dk:5.2f} km | prior_h={r['drift_hours_est']:4.1f}h | {r['reanalysis_wind_source']}"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
