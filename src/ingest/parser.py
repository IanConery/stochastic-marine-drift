"""Archival text extraction engine connecting to OpenAI-compatible LLM hosts with deterministic fallback."""

import json
import logging
import re
from typing import Any, Dict, Optional, Tuple
import requests

from src.config import settings
from src.ingest.judge import evaluate_extraction_quality
from src.ingest.schemas import JudgeEvaluationRecord, VesselExtractionRecord
from src.profiles.vessel_class import RigType

logger = logging.getLogger(__name__)


def extract_coords_from_text(text: str) -> Optional[Tuple[float, float]]:
    """Extract (lat, lon) in decimal degrees from decimal-hemisphere or degrees-minutes archival notation."""
    m_dec = re.search(
        r"(\d{1,2}(?:\.\d+)?)\s*°?\s*([NS])[,;\s]+(\d{1,3}(?:\.\d+)?)\s*°?\s*([EW])",
        text,
        re.I,
    )
    if m_dec:
        la = float(m_dec.group(1)) * (1.0 if m_dec.group(2).upper() == "N" else -1.0)
        lo = float(m_dec.group(3)) * (1.0 if m_dec.group(4).upper() == "E" else -1.0)
        if -90.0 <= la <= 90.0 and -180.0 <= lo <= 180.0:
            return la, lo

    m_dm = re.search(
        r"(\d{1,2})\s*°\s*(\d{1,2}(?:\.\d+)?)\s*['′]?\s*([NS])[,;\s]+"
        r"(\d{1,3})\s*°\s*(\d{1,2}(?:\.\d+)?)\s*['′]?\s*([EW])",
        text,
        re.I,
    )
    if m_dm:
        la = (int(m_dm.group(1)) + float(m_dm.group(2)) / 60.0) * (1.0 if m_dm.group(3).upper() == "N" else -1.0)
        lo = (int(m_dm.group(4)) + float(m_dm.group(5)) / 60.0) * (1.0 if m_dm.group(6).upper() == "E" else -1.0)
        if -90.0 <= la <= 90.0 and -180.0 <= lo <= 180.0:
            return la, lo
    return None


def heuristic_text_parser(raw_text: str) -> VesselExtractionRecord:
    """Extract vessel attributes from raw text using nautical vocabularies and grounded unit rules."""
    text_lower = raw_text.lower()

    # 1. Vessel Name Extraction
    pref_match = re.search(
        r"\b((?:USS|HMS|SS|RMS|MV|USCGC)\s+[A-Z][A-Za-z0-9.\-']+(?:\s+[A-Z][A-Za-z0-9.\-']+){0,3})\b",
        raw_text,
    )
    if pref_match:
        vessel_name = pref_match.group(1).strip()
    else:
        name_match = re.search(
            r"\b(?i:ship|vessel|galleon|sloop|brig|nao)\s+([A-Z][a-zA-Z\s'\-]{2,32}?)(?=\s+(?:carrying|was|were|sank|struck|lost|driven|of|in)\b|[,.]|$)",
            raw_text,
        )
        if name_match:
            vessel_name = name_match.group(0).strip()
        else:
            quote_match = re.search(r"\"([A-Za-z\s'\-]{3,30})\"", raw_text)
            vessel_name = quote_match.group(1).strip() if quote_match else "Historical Vessel"

    # 2. Wreck Year
    year_match = re.search(r"\b(1[5-9]\d{2}|20[0-2]\d)\b", raw_text)
    wreck_year = int(year_match.group(1)) if year_match else None

    # 3. Modern vs Wooden Hull
    modern_keywords = [
        "container", "diesel", "steam", "steel", "bulk carrier",
        "cargo ship", "tanker", "collier", "freighter", "u-boat",
    ]
    is_modern = any(k in text_lower for k in modern_keywords)

    # 4. Mast Count and Rig Type
    mast_count = 3
    rig_type = RigType.SQUARE

    if is_modern:
        mast_count = 0
        rig_type = RigType.UNMASTED_POWER
    elif "one mast" in text_lower or "single mast" in text_lower or "sloop" in text_lower or "cutter" in text_lower:
        mast_count = 1
        rig_type = RigType.FORE_AND_AFT
    elif "schooner" in text_lower or "ketch" in text_lower:
        mast_count = 2
        rig_type = RigType.FORE_AND_AFT
    elif "brig" in text_lower or "snow" in text_lower or "brigantine" in text_lower:
        mast_count = 2
        rig_type = RigType.SQUARE
    elif any(k in text_lower for k in ["galleon", "frigate", "nao", "fluyt", "carrack", "three mast"]):
        mast_count = 3
        rig_type = RigType.SQUARE

    # 5. Tonnage
    tonnage = None
    ton_match = re.search(r"(\d[\d,]{1,6})\s*(?:gross\s+)?(?:tons|tonnes|ton|grt|gt|dwt|toneladas|burden)\b", text_lower)
    if ton_match:
        tonnage = float(ton_match.group(1).replace(",", ""))

    # 6. Draft and Length
    draft_meters = None
    draft_match = re.search(
        r"(?:draft|draught)\s+(?:of\s+)?(\d+(?:\.\d+)?)\s*(meters|metres|m|feet|foot|ft)\b",
        text_lower,
    )
    if not draft_match:
        draft_match = re.search(
            r"(\d+(?:\.\d+)?)\s*(meters|metres|m|feet|foot|ft)\s+(?:draft|draught)\b",
            text_lower,
        )
    if draft_match:
        val = float(draft_match.group(1))
        unit = draft_match.group(2)
        draft_meters = round(val * 0.3048, 2) if unit.startswith("f") else round(val, 2)

    length_m = None
    len_match = re.search(r"(\d{2,3}(?:\.\d+)?)\s*(?:-|\s)?(feet|foot|ft|meters|metres|m)\s+(?:long|in length|length)\b", text_lower)
    if len_match:
        lval = float(len_match.group(1))
        lunit = len_match.group(2)
        length_m = round(lval * 0.3048, 1) if lunit.startswith("f") else round(lval, 1)

    # 7. Cargo Category
    if any(k in text_lower for k in ["silver", "gold", "coins", "treasure", "specie", "reales"]):
        cargo_cat = "precious_metals"
        buoyancy = 0.28
    elif any(k in text_lower for k in ["iron", "cannon", "ballast", "lead", "ordnance", "heavy"]):
        cargo_cat = "heavy"
        buoyancy = 0.32
    elif any(k in text_lower for k in ["tobacco", "sugar", "coffee", "cotton", "timber", "cacao"]):
        cargo_cat = "medium"
        buoyancy = 0.40
    else:
        cargo_cat = "medium"
        buoyancy = 0.35

    # 8. Coordinates
    coords = extract_coords_from_text(raw_text)
    lat, lon = (coords[0], coords[1]) if coords else (None, None)

    return VesselExtractionRecord(
        vessel_name=vessel_name,
        wreck_year=wreck_year,
        mast_count=mast_count,
        rig_type=rig_type,
        is_modern=is_modern,
        tonnage=tonnage,
        cargo_mass_category=cargo_cat,  # type: ignore[arg-type]
        buoyancy_factor=buoyancy,
        draft_meters=draft_meters,
        length_m=length_m,
        lkp_lat=lat,
        lkp_lon=lon,
        loss_narrative=raw_text.strip(),
    )


def strip_llm_json(raw: str) -> Optional[Dict[str, Any]]:
    """Parse raw JSON object from an LLM response, stripping <think> blocks and code fences."""
    cleaned = re.sub(r"<think>.*?</think>", "", raw, flags=re.DOTALL | re.IGNORECASE).strip()
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.IGNORECASE).strip()
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start < 0 or end <= start:
        return None
    try:
        return json.loads(cleaned[start : end + 1])
    except json.JSONDecodeError:
        return None


def query_llm_host(
    prompt: str,
    endpoint_url: str,
    model_name: str,
    api_key: Optional[str] = None,
    timeout_s: float = 30.0,
) -> Optional[Dict[str, Any]]:
    """Query an OpenAI-compatible /v1/chat/completions endpoint (llama-server, vLLM, Ollama, HF)."""
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    system_instruction = (
        "You are an expert maritime archaeologist and naval architecture extractor. "
        "Extract structured JSON adhering strictly to: vessel_name (str), wreck_year (int or null), "
        "mast_count (int: 0, 1, 2, or 3), rig_type ('square', 'fore_and_aft', 'unmasted_power'), "
        "is_modern (bool), tonnage (float or null), cargo_mass_category ('light', 'medium', 'heavy', 'precious_metals'), "
        "buoyancy_factor (float 0.1-0.8), draft_meters (float or null), length_m (float or null), "
        "lkp_lat (float or null), lkp_lon (float or null). Return ONLY raw JSON."
    )

    payload = {
        "model": model_name,
        "messages": [
            {"role": "system", "content": system_instruction},
            {"role": "user", "content": prompt},
        ],
        "response_format": {"type": "json_object"},
        "temperature": 0.1,
    }

    try:
        url = f"{endpoint_url.rstrip('/')}/chat/completions"
        resp = requests.post(url, json=payload, headers=headers, timeout=timeout_s)
        if resp.status_code == 200:
            content = resp.json()["choices"][0]["message"]["content"]
            return strip_llm_json(content)
    except Exception as exc:
        logger.debug(f"LLM host query failed ({exc}); falling back to heuristic parser.")
        return None

    return None


def extract_vessel_record(
    raw_text: str,
    use_remote_host: bool = True,
    validate_with_judge: bool = True,
) -> Tuple[VesselExtractionRecord, JudgeEvaluationRecord]:
    """Parse raw historical text into a validated VesselExtractionRecord and Judge evaluation."""
    record: Optional[VesselExtractionRecord] = None

    if use_remote_host:
        json_data = query_llm_host(
            prompt=raw_text,
            endpoint_url=settings.llm_host_url,
            model_name=settings.parser_model_name,
            api_key=settings.llm_api_key,
            timeout_s=settings.llm_timeout_seconds,
        )
        if json_data:
            try:
                json_data["loss_narrative"] = raw_text.strip()
                record = VesselExtractionRecord(**json_data)
            except Exception as exc:
                logger.debug(f"Failed to validate LLM response schema: {exc}")

    if record is None:
        record = heuristic_text_parser(raw_text)

    judge_eval = (
        evaluate_extraction_quality(raw_text, record, use_remote_judge=use_remote_host)
        if validate_with_judge
        else JudgeEvaluationRecord(evaluator_name="unvalidated")
    )

    return record, judge_eval
