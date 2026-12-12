"""Unit tests for the checkpointed two-track local LLM shipwreck miner (`scripts/run_llm_miner.py`)."""

from __future__ import annotations

import json
from pathlib import Path

from scripts.run_llm_miner import (
    build_missing_user_prompt,
    build_paired_user_prompt,
    build_staged_missing_dossier,
    collect_missing_candidates,
    collect_paired_candidates,
    detect_truncated_coordinate,
    export_mined_outputs,
    validate_and_normalize_paired_record,
)
from src.ingest.dossier import load_dossier
from src.models.inverse_backtracker import load_paired_found_wrecks


def test_collect_candidates_and_prompts():
    """Both Track A (paired) and Track B (missing) collect non-empty deduplicated candidates."""
    paired = collect_paired_candidates()
    missing = collect_missing_candidates()
    assert len(paired) >= 400
    assert len(missing) >= 400

    p_prompt = build_paired_user_prompt(paired[0])
    m_prompt = build_missing_user_prompt(missing[0])
    assert "Confirmed Surveyed Seafloor Resting Site" in p_prompt
    assert "GENUINELY UNFOUND" in m_prompt


def test_paired_validation_hygiene_and_loader_compatibility(tmp_path: Path):
    """Track A validator enforces scuttled rejection, zero SPS drift leakage, and PairedFoundWreck loading."""
    cand = {
        "candidate_id": "awois_9999",
        "source_type": "noaa_awois",
        "vessel_hint": "SS Test Freighter",
        "year_hint": 1942,
        "resting_lat": 25.4500,
        "resting_lon": -80.0800,
        "resting_source": "NOAA AWOIS #9999 Direct Hydrographic Survey (High quality)",
        "raw_depth": 120,
        "sounding_type": "Feet and tenths",
    }

    # 1. Scuttled artificial reef must be rejected
    bad_reef, reason = validate_and_normalize_paired_record(
        cand,
        {
            "is_valid_paired_wreck": True,
            "is_scuttled_or_artificial_reef": True,
            "confidence": 0.95,
            "reported_lat": 25.48,
            "reported_lon": -80.07,
            "loss_year": 1942,
            "anchor_type": "sps",
        },
        coast_mask=None,
        etopo_grid=None,
    )
    assert bad_reef is None
    assert reason == "scuttled_or_artificial_reef"

    # 2. Identical copy-pasted resting coordinate (< 50 m) must be rejected
    bad_dup, reason_dup = validate_and_normalize_paired_record(
        cand,
        {
            "is_valid_paired_wreck": True,
            "is_scuttled_or_artificial_reef": False,
            "confidence": 0.92,
            "reported_lat": 25.45001,
            "reported_lon": -80.08001,
            "loss_year": 1942,
            "anchor_type": "sps",
        },
        coast_mask=None,
        etopo_grid=None,
    )
    assert bad_dup is None
    assert "identical_to_resting_site" in str(reason_dup)

    # 3. Valid SPS pair forces drift_hours_est == 0.0 and converts Feet -> Meters
    valid_rec, err = validate_and_normalize_paired_record(
        cand,
        {
            "is_valid_paired_wreck": True,
            "is_scuttled_or_artificial_reef": False,
            "confidence": 0.91,
            "vessel_name": "SS Test Freighter",
            "loss_year": 1942,
            "loss_date_iso": "1942-05-14",
            "anchor_type": "sps",
            "reported_lat": 25.4720,
            "reported_lon": -80.0750,
            "anchor_source_summary": "NM22/42 torpedo sinking report",
            "drift_hours_stated": 9.5,  # Must still be clamped to 0.0 for sps!
            "macro_archetype": "modern_unmasted",
            "hull_material": "steel",
            "rig_type": "unmasted_power",
            "mast_count": 0,
            "is_modern": True,
            "length_m": 122.0,
            "beam_m": 16.5,
            "draft_m": 7.2,
            "tonnage_tonnes": 5400.0,
            "evidence_quote": "Torpedoed and sank rapidly on 5/14/42.",
        },
        coast_mask=None,
        etopo_grid=None,
    )
    assert err is None
    assert valid_rec is not None
    assert valid_rec["drift_hours_est"] == 0.0
    assert abs(valid_rec["water_depth_m"] - 36.6) < 0.2

    # Verify load_paired_found_wrecks accepts the exported schema directly
    out_json = tmp_path / "mined_paired.json"
    out_json.write_text(json.dumps({"records": [valid_rec]}), encoding="utf-8")
    loaded = load_paired_found_wrecks(out_json)
    assert len(loaded) == 1
    assert loaded[0].vessel_name == "SS Test Freighter"


def test_staged_missing_dossier_and_export(tmp_path: Path):
    """Track B builds valid WreckCaseDossier YAMLs from explicit coordinates or gazetteer place names."""
    cand = {
        "candidate_id": "wiki_missing_san_pedro_test",
        "source_type": "wikipedia_unlocated",
        "title": "San Pedro (1733 test galeon)",
        "vessel_hint": "San Pedro Test",
        "year_hint": 1733,
        "wiki_url": "https://en.wikipedia.org/wiki/San_Pedro",
        "lkp_desc_hint": "Florida Straits",
        "archetype_hint": "3_mast_square",
        "tonnage_hint": 450.0,
    }
    llm_missing = {
        "is_genuinely_unfound": True,
        "has_actionable_search_anchor": True,
        "rejection_reason": None,
        "vessel_name": "San Pedro Test",
        "nationality": "Spanish",
        "loss_year": 1733,
        "loss_month": 7,
        "loss_day": 15,
        "lkp_lat": None,
        "lkp_lon": None,
        "lkp_place_name": "Florida Straits",
        "lkp_uncertainty_radius_km": 28.0,
        "storm_or_hurricane_name": "July 1733 Florida Keys Hurricane",
        "estimated_wind_kts": 85.0,
        "estimated_drift_hours": 18.0,
        "macro_archetype": "3_mast_square",
        "hull_material": "wood",
        "rig_type": "square",
        "mast_count": 3,
        "is_modern": False,
        "length_m": 39.0,
        "beam_m": 11.0,
        "draft_m": 4.8,
        "tonnage_tonnes": 450.0,
        "cargo_and_significance": "Registered silver specie and cochineal.",
        "prior_search_notes": "Never located in modern magnetometer surveys.",
        "evidence_quote": "Vanished in the Florida Straits during the July 15, 1733 hurricane.",
        "searchability_score": 0.88,
        "confidence": 0.90,
    }

    dossier, err = build_staged_missing_dossier(cand, llm_missing, coast_mask=None)
    assert err is None
    assert dossier is not None
    assert dossier.is_missing_target is True

    stats = export_mined_outputs(
        output_dir=tmp_path,
        paired_candidates=[],
        paired_ckpt={},
        missing_candidates=[cand],
        missing_ckpt={cand["candidate_id"]: {"candidate_id": cand["candidate_id"], "status": "ok", "llm": llm_missing}},
    )
    assert stats["staged_missing_count"] == 1
    staged_dossier_path = tmp_path / "staged_dossiers" / dossier.case_id / "dossier.yaml"
    assert staged_dossier_path.exists()
    reloaded = load_dossier(staged_dossier_path)
    assert reloaded.vessel_name == "San Pedro Test"


def test_truncated_coordinate_catch_and_research_queue(tmp_path: Path):
    """254-char truncated coordinates are caught even at small offsets and routed to research queue."""
    # 1. Detector catches 254-char cutoffs while passing complete DMS strings
    trunc_narr = (
        "HISTORY\r\n  CL31/37--NM94/36; 12/31/36; GREEK STEAMER WAS ABANDONED ON FRYING PAN SHOALS, "
        "3.6 MILES 322 DEGREES FROM FRYING PAN SHOALS LT WHIS BY 2 IN 4 FMS OF WATER; "
        "MAIN DECK AND SUPERSTRUCTURE ARE ABOVE WATER; CHARTED IN LAT 33-36-54N, LONG \r\n77-5"
    )
    assert detect_truncated_coordinate(trunc_narr) is not None
    assert detect_truncated_coordinate("NM22/42; WRECK REPORTED IN LAT 34/22/30N, LONG 76/21/00W. BUOY ESTABLISHED.") is None

    # 2. Even if the guessed coordinate is only ~2 km from the resting site, truncated tail must be caught
    cand_trunc = {
        "candidate_id": "awois_539",
        "awois_record": 539,
        "source_type": "noaa_awois",
        "vessel_hint": "MOUNT DIRFYS",
        "year_hint": 1936,
        "resting_lat": 33.617342,
        "resting_lon": -77.858056,
        "resting_source": "NOAA AWOIS #539 Direct Hydrographic Survey",
        "raw_depth": 24,
        "sounding_type": "Feet and tenths",
        "narrative": trunc_narr,
    }
    llm_trunc = {
        "is_valid_paired_wreck": True,
        "is_scuttled_or_artificial_reef": False,
        "confidence": 0.94,
        "vessel_name": "MOUNT DIRFYS",
        "loss_year": 1936,
        "loss_date_iso": "1936-12-31",
        "anchor_type": "sps",
        "reported_lat": 33.6150,
        "reported_lon": -77.8333,  # Only ~2.3 km offset, so distance cap alone wouldn't catch it!
        "evidence_quote": "CHARTED IN LAT 33-36-54N, LONG 77-5",
    }
    rec, reason = validate_and_normalize_paired_record(cand_trunc, llm_trunc, coast_mask=None, etopo_grid=None)
    assert rec is None
    assert reason is not None and reason.startswith("truncated_coordinate_in_source:")

    # 3. Scuttled artificial reefs must NOT clutter the research queue, while Mount Dirfys & unfound missing-LKP wrecks DO
    cand_reef = {
        "candidate_id": "awois_9955",
        "awois_record": 9955,
        "source_type": "noaa_awois",
        "vessel_hint": "THEODORE PARKER",
        "resting_lat": 34.67,
        "resting_lon": -76.74,
        "resting_source": "NOAA AWOIS #9955",
        "narrative": "LIBERTY SHIP SUNK AS ARTIFICIAL REEF FISH HAVEN.",
    }
    llm_reef = {
        "is_valid_paired_wreck": False,
        "is_scuttled_or_artificial_reef": True,
        "rejection_reason": "Vessel deliberately scuttled as an artificial reef.",
        "confidence": 0.99,
    }
    cand_unfound_no_lkp = {
        "candidate_id": "wiki_missing_hms_mystery",
        "source_type": "wikipedia_unlocated",
        "title": "HMS Mystery (1780)",
        "vessel_hint": "HMS Mystery",
        "year_hint": 1780,
        "wiki_url": "https://en.wikipedia.org/wiki/HMS_Mystery",
        "narrative": "HMS Mystery vanished with all hands in the Great Hurricane of October 1780 somewhere in the West Indies.",
    }
    llm_unfound_no_lkp = {
        "is_genuinely_unfound": True,
        "has_actionable_search_anchor": False,
        "rejection_reason": "Exact LKP not stated in short article.",
        "vessel_name": "HMS Mystery",
        "loss_year": 1780,
        "lkp_lat": None,
        "lkp_lon": None,
        "lkp_place_name": None,
        "confidence": 0.88,
        "searchability_score": 0.50,
    }

    stats = export_mined_outputs(
        output_dir=tmp_path,
        paired_candidates=[cand_trunc, cand_reef],
        paired_ckpt={
            "awois_539": {"candidate_id": "awois_539", "status": "ok", "llm": llm_trunc},
            "awois_9955": {"candidate_id": "awois_9955", "status": "ok", "llm": llm_reef},
        },
        missing_candidates=[cand_unfound_no_lkp],
        missing_ckpt={
            "wiki_missing_hms_mystery": {"candidate_id": "wiki_missing_hms_mystery", "status": "ok", "llm": llm_unfound_no_lkp},
        },
    )
    assert stats["research_queue_count"] == 2
    rq_data = json.loads((tmp_path / "needs_coordinate_research.json").read_text(encoding="utf-8"))
    queued_names = [r["vessel_name"] for r in rq_data["records"]]
    assert "MOUNT DIRFYS" in queued_names
    assert "HMS Mystery" in queued_names
    assert "THEODORE PARKER" not in queued_names
