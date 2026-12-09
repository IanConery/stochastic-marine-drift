"""Archival intake converting ship names, URLs, or historical texts into auditable YAML dossiers.

Connects:
  1. Local cleaned Wikipedia casualty corpus (`data/processed/clean_shipwrecks.csv`)
  2. Public URL fetching (Wikipedia REST summary/article text or generic archival HTML)
  3. Local OpenAI-compatible LLM extraction (`settings.llm_host_url`) with grounded regex fallback
  4. Caribbean maritime gazetteer (`src/modules/gazetteer.py`) for place-name geocoding
  5. Automatic NOAA ETOPO bathymetry & AOML monthly current lookup
"""

import json
import re
from pathlib import Path
from typing import Any, Dict, Optional
import urllib.parse

import pandas as pd
import requests

from src.config import settings
from src.ingest.dossier import (
    EnvironmentSpec,
    GroundTruthSpec,
    LKPSpec,
    VesselDimensionsSpec,
    WreckCaseDossier,
)
from src.modules.data_loaders import (
    DEFAULT_CURRENTS_PATH,
    DEFAULT_ETOPO_PATH,
    load_etopo_bathymetry,
    load_ocean_currents,
    resolve_best_bathymetry_path,
    resolve_data_path,
)
from src.modules.gazetteer import geocode_archival_location

DEFAULT_CLEAN_WIKI_CSV = "data/processed/clean_shipwrecks.csv"

_ARCHETYPE_DEFAULTS: Dict[str, Dict[str, Any]] = {
    "1_mast_fore_aft": {
        "length_m": 20.0, "beam_m": 6.0, "draft_m": 2.4, "freeboard_m": 1.5,
        "displacement_tonnes": 80.0, "superstructure_or_rig_height_m": 14.0,
        "rig_solidity": 0.14, "hull_material": "wood", "is_modern": False,
        "mast_count": 1, "rig_type": "fore_and_aft",
    },
    "2_mast_fore_aft": {
        "length_m": 27.0, "beam_m": 7.2, "draft_m": 3.2, "freeboard_m": 2.0,
        "displacement_tonnes": 160.0, "superstructure_or_rig_height_m": 18.0,
        "rig_solidity": 0.16, "hull_material": "wood", "is_modern": False,
        "mast_count": 2, "rig_type": "fore_and_aft",
    },
    "2_mast_square": {
        "length_m": 30.0, "beam_m": 8.4, "draft_m": 3.6, "freeboard_m": 2.4,
        "displacement_tonnes": 240.0, "superstructure_or_rig_height_m": 22.0,
        "rig_solidity": 0.22, "hull_material": "wood", "is_modern": False,
        "mast_count": 2, "rig_type": "square",
    },
    "3_mast_square": {
        "length_m": 38.0, "beam_m": 10.8, "draft_m": 4.9, "freeboard_m": 3.2,
        "displacement_tonnes": 620.0, "superstructure_or_rig_height_m": 27.0,
        "rig_solidity": 0.26, "hull_material": "wood", "is_modern": False,
        "mast_count": 3, "rig_type": "square",
    },
    "modern_unmasted": {
        "length_m": 135.0, "beam_m": 19.0, "draft_m": 7.8, "freeboard_m": 4.8,
        "displacement_tonnes": 8500.0, "superstructure_or_rig_height_m": 11.0,
        "rig_solidity": 0.50, "hull_material": "steel", "is_modern": True,
        "mast_count": 0, "rig_type": "unmasted_power",
    },
}


def _slugify(text: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")
    return slug[:48] or "historical_wreck"


def _scale_dimensions_by_tonnage(spec: Dict[str, Any], tonnage: Optional[float]) -> Dict[str, Any]:
    out = dict(spec)
    if tonnage is None or pd.isna(tonnage) or float(tonnage) <= 0.0:
        return out
    t_val = float(tonnage)
    ref_t = float(out["displacement_tonnes"])
    sf = max(0.55, min(1.85, (t_val / max(10.0, ref_t)) ** (1.0 / 3.0)))
    out["displacement_tonnes"] = round(t_val, 1)
    out["length_m"] = round(out["length_m"] * sf, 1)
    out["beam_m"] = round(out["beam_m"] * sf, 1)
    out["draft_m"] = round(out["draft_m"] * sf, 2)
    out["freeboard_m"] = round(out["freeboard_m"] * (sf ** 0.8), 2)
    return out


def _auto_fill_environment(
    lat: float,
    lon: float,
    cause: str = "",
    month: Optional[int] = None,
) -> EnvironmentSpec:
    """Populate realistic water depth, ocean current, and storm forcing from NOAA grids."""
    depth_m = 80.0
    et_path = resolve_best_bathymetry_path(DEFAULT_ETOPO_PATH)
    if et_path.exists():
        grid = load_etopo_bathymetry(et_path)
        depth_m = max(5.0, float(grid.sample_depth_bilinear(lat, lon)))

    u_curr, v_curr = 0.20, 0.10
    curr_path = resolve_data_path(DEFAULT_CURRENTS_PATH)
    if curr_path.exists():
        cgrid = load_ocean_currents(curr_path)
        u_curr, v_curr = cgrid.sample_velocity_bilinear(lat, lon, month=month, fallback=(0.20, 0.10))

    c_low = cause.lower()
    if "hurricane" in c_low:
        u10, v10, hs, tp = -14.0, 8.0, 7.5, 10.5
    elif "storm" in c_low or "gale" in c_low:
        u10, v10, hs, tp = -12.0, -5.0, 5.5, 9.0
    else:
        u10, v10, hs, tp = -6.5, -1.5, 3.0, 7.5

    return EnvironmentSpec(
        u10_wind_m_s=round(u10, 2),
        v10_wind_m_s=round(v10, 2),
        u_ocean_current_m_s=round(u_curr, 3),
        v_ocean_current_m_s=round(v_curr, 3),
        wave_height_hs_m=hs,
        wave_period_tp_s=tp,
        water_depth_m=round(depth_m, 1),
    )


def draft_dossier_from_name(
    vessel_name: str,
    clean_csv: str | Path = DEFAULT_CLEAN_WIKI_CSV,
) -> WreckCaseDossier:
    """Look up a vessel in the cleaned historical corpus and draft an auditable YAML dossier."""
    csv_path = resolve_data_path(clean_csv)
    if not csv_path.exists():
        raise FileNotFoundError(f"Cleaned vessel corpus not found: {csv_path}")

    df = pd.read_csv(csv_path)
    q = vessel_name.strip().lower()
    exact = df[df["title"].fillna("").str.lower() == q]
    if exact.empty:
        exact = df[df["vessel_name"].fillna("").str.lower() == q]
    if exact.empty:
        exact = df[
            df["title"].fillna("").str.lower().str.contains(re.escape(q), regex=True)
            | df["vessel_name"].fillna("").str.lower().str.contains(re.escape(q), regex=True)
        ]
    if exact.empty:
        raise ValueError(f"Vessel '{vessel_name}' not found in {csv_path}")

    row = exact.iloc[0]
    title = str(row.get("title") or row.get("vessel_name") or vessel_name)
    year = int(row["loss_year"]) if pd.notna(row.get("loss_year")) else 1850
    arch = str(row.get("macro_archetype") or "3_mast_square")
    base_spec = _ARCHETYPE_DEFAULTS.get(arch, _ARCHETYPE_DEFAULTS["3_mast_square"])
    scaled = _scale_dimensions_by_tonnage(base_spec, row.get("tonnage"))
    if pd.notna(row.get("draft_m")) and float(row["draft_m"]) > 0.5:
        scaled["draft_m"] = round(float(row["draft_m"]), 2)

    has_precise = bool(row.get("has_precise_wreck_coords", False))
    lat = None
    lon = None
    loc_desc = "" if pd.isna(row.get("lkp_description")) else str(row["lkp_description"])
    if pd.notna(row.get("lkp_lat")) and pd.notna(row.get("lkp_lon")):
        lat, lon = float(row["lkp_lat"]), float(row["lkp_lon"])
        tier, std_nmi = 2, 5.0
    elif pd.notna(row.get("wreck_lat")) and pd.notna(row.get("wreck_lon")):
        lat, lon = float(row["wreck_lat"]), float(row["wreck_lon"])
        prec_km = float(row["coord_precision_km"]) if pd.notna(row.get("coord_precision_km")) else 15.0
        tier = int(row["epistemic_tier"]) if pd.notna(row.get("epistemic_tier")) else 2
        tier = min(3, max(1, tier))
        std_nmi = round(max(2.0, min(25.0, prec_km / 1.852)), 1)
    else:
        ev_txt = None if pd.isna(row.get("evidence_quote")) else str(row["evidence_quote"])
        gmatch = geocode_archival_location(loc_desc or None, ev_txt)
        if gmatch is not None:
            lat, lon = gmatch.lat, gmatch.lon
            tier = min(3, max(2, gmatch.epistemic_tier))
            std_nmi = round(max(3.0, min(25.0, gmatch.precision_km / 1.852)), 1)
            loc_desc = loc_desc or gmatch.canonical_name
        else:
            raise ValueError(
                f"Vessel '{title}' has no coordinates or Caribbean gazetteer match; provide LKP coordinates manually."
            )

    cause = "" if pd.isna(row.get("cause_of_loss")) else str(row["cause_of_loss"])
    loss_date_iso = str(row["loss_date"]) if pd.notna(row.get("loss_date")) else f"{year}-09-15"
    env = _auto_fill_environment(lat, lon, cause=cause)
    quote = "" if pd.isna(row.get("evidence_quote")) else str(row["evidence_quote"])
    wiki_url = "" if pd.isna(row.get("wiki_url")) else str(row["wiki_url"])

    gt = None
    is_missing = not has_precise
    if has_precise and pd.notna(row.get("wreck_lat")) and pd.notna(row.get("wreck_lon")):
        gt = GroundTruthSpec(lat=float(row["wreck_lat"]), lon=float(row["wreck_lon"]))

    return WreckCaseDossier(
        case_id=f"{_slugify(title)}_{year}",
        vessel_name=title,
        year=year,
        loss_date_iso=loss_date_iso,
        is_missing_target=is_missing,
        description=quote[:280] if quote else f"Archival casualty dossier drafted from clean_shipwrecks for {title}.",
        sources=[s for s in (wiki_url, f"clean_shipwrecks.csv ({row.get('coord_source', 'unknown')})") if s],
        vessel=VesselDimensionsSpec(**scaled),
        lkp=LKPSpec(
            lat=round(lat, 5),
            lon=round(lon, 5),
            location_description=loc_desc or str(row.get("gazetteer_match") or "Caribbean basin"),
            anchor_type="lkp",
            credibility_tier=tier,  # type: ignore[arg-type]
            provenance_type=f"corpus_{row.get('coord_source', 'archival')}",
            spatial_std_nmi=std_nmi,
            temporal_std_hours=4.0 if tier <= 2 else 12.0,
            naive_radius_nmi=round(max(20.0, std_nmi * 4.0), 1),
            drift_duration_hours=8.0 if not scaled["is_modern"] else 12.0,
            initial_damage_fraction=0.35 if "hurricane" in cause or "storm" in cause else 0.25,
        ),
        environment=env,
        ground_truth=gt,
    )


def _strip_llm_json(raw: str) -> Optional[Dict[str, Any]]:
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


def _query_local_llm_for_dossier(
    raw_text: str,
    base_url: str,
    model: str,
    timeout: float = 30.0,
) -> Optional[Dict[str, Any]]:
    prompt = (
        "Extract structured shipwreck facts from the text below into a single JSON object. "
        "Do NOT invent values absent from the text (use null when unknown).\n"
        "Keys: vessel_name (str), year (int|null), loss_date_iso (YYYY-MM-DD|null), "
        "location_description (str|null), lkp_lat (float|null), lkp_lon (float|null), "
        "length_m (float|null), beam_m (float|null), draft_m (float|null), displacement_tonnes (float|null), "
        "is_modern (bool), mast_count (int), rig_type ('square'|'fore_and_aft'|'unmasted_power'), "
        "cause_of_loss (str|null), debris_description (str|null), credibility_tier (1|2|3).\n\n"
        f"TEXT:\n{raw_text[:4500]}"
    )
    url = f"{base_url.rstrip('/')}/chat/completions"
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": "You are a maritime historian extracting strictly grounded JSON."},
            {"role": "user", "content": prompt},
        ],
        "temperature": 0.0,
        "max_tokens": 512,
    }
    try:
        resp = requests.post(url, json=payload, timeout=timeout)
        if resp.status_code != 200:
            return None
        content = resp.json()["choices"][0]["message"]["content"]
        return _strip_llm_json(content)
    except Exception:
        return None


def _extract_coords_from_text(text: str) -> Optional[tuple[float, float]]:
    # Decimal degrees with hemisphere: 24.55 N, 81.92 W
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
    # Degrees & minutes: 24° 31.7' N, 82° 15.1' W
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


def draft_dossier_from_text(
    raw_text: str,
    source_ref: str = "archival_text",
    use_llm: bool = False,
    base_url: Optional[str] = None,
    model: Optional[str] = None,
) -> WreckCaseDossier:
    """Draft an inspectable YAML WreckCaseDossier from raw archival text via LLM or deterministic parser."""
    extracted: Optional[Dict[str, Any]] = None
    if use_llm:
        extracted = _query_local_llm_for_dossier(
            raw_text=raw_text,
            base_url=base_url or settings.llm_host_url,
            model=model or settings.parser_model_name,
            timeout=settings.llm_timeout_seconds,
        )

    low = raw_text.lower()
    if extracted is None:
        # Clean deterministic maritime extraction fallback
        name_m = re.search(
            r"\b((?:USS|HMS|SS|RMS|MV|USCGC)\s+[A-Z][A-Za-z0-9.\-']+(?:\s+[A-Z][A-Za-z0-9.\-']+){0,3})\b",
            raw_text,
        )
        v_name = name_m.group(1).strip() if name_m else "Historical Vessel"
        yr_m = re.search(r"\b(1[5-9]\d{2}|20[0-2]\d)\b", raw_text)
        yr_val = int(yr_m.group(1)) if yr_m else 1850
        is_mod = any(k in low for k in ("steam", "tanker", "collier", "container", "freighter", "steel", "diesel", "u-boat"))
        ton_m = re.search(r"(\d[\d,]{1,6})\s*(?:gross\s+)?(?:tons|tonnes|grt|gt|dwt|toneladas)\b", low)
        ton_val = float(ton_m.group(1).replace(",", "")) if ton_m else None
        len_ft = re.search(r"(\d{2,3}(?:\.\d+)?)\s*(?:-|\s)?(?:ft|feet|foot)\s*(?:long|length)?\b", low)
        len_m = round(float(len_ft.group(1)) * 0.3048, 1) if len_ft else None
        draft_m = None
        dr_m = re.search(r"(?:draft|draught)\s+(?:of\s+)?(\d{1,2}(?:\.\d+)?)\s*(ft|feet|foot|m|meters?)\b", low)
        if not dr_m:
            dr_m = re.search(r"(\d{1,2}(?:\.\d+)?)\s*(ft|feet|foot|m|meters?)\s+(?:draft|draught)\b", low)
        if dr_m:
            dv = float(dr_m.group(1))
            draft_m = round(dv * 0.3048, 2) if dr_m.group(2).startswith("f") else round(dv, 2)

        coords = _extract_coords_from_text(raw_text)
        extracted = {
            "vessel_name": v_name,
            "year": yr_val,
            "loss_date_iso": f"{yr_val}-09-15",
            "location_description": None,
            "lkp_lat": coords[0] if coords else None,
            "lkp_lon": coords[1] if coords else None,
            "length_m": len_m,
            "displacement_tonnes": ton_val,
            "draft_m": draft_m,
            "is_modern": is_mod,
            "mast_count": 0 if is_mod else (1 if "sloop" in low else (2 if ("brig" in low or "schooner" in low) else 3)),
            "rig_type": "unmasted_power" if is_mod else ("fore_and_aft" if ("sloop" in low or "schooner" in low) else "square"),
            "cause_of_loss": "hurricane" if "hurricane" in low else ("storm_gale" if ("gale" in low or "storm" in low) else "unknown"),
            "credibility_tier": 1 if ("logbook" in low or "vdr" in low or "uscg" in low) else (2 if coords else 3),
        }

    v_name = str(extracted.get("vessel_name") or "Historical Vessel")
    year = int(extracted["year"]) if extracted.get("year") else 1850
    is_mod = bool(extracted.get("is_modern", False))
    masts = int(extracted.get("mast_count", 0 if is_mod else 3))
    rig = str(extracted.get("rig_type") or ("unmasted_power" if is_mod else "square"))
    if rig not in ("square", "fore_and_aft", "unmasted_power"):
        rig = "unmasted_power" if is_mod else "square"

    arch_key = (
        "modern_unmasted" if is_mod else (
            "1_mast_fore_aft" if masts == 1 else (
                "2_mast_fore_aft" if (masts == 2 and rig == "fore_and_aft") else (
                    "2_mast_square" if masts == 2 else "3_mast_square"
                )
            )
        )
    )
    spec = _scale_dimensions_by_tonnage(_ARCHETYPE_DEFAULTS[arch_key], extracted.get("displacement_tonnes"))
    for k_ext, k_spec in (("length_m", "length_m"), ("beam_m", "beam_m"), ("draft_m", "draft_m")):
        if extracted.get(k_ext) and float(extracted[k_ext]) > 0.5:
            spec[k_spec] = round(float(extracted[k_ext]), 2)

    lat = extracted.get("lkp_lat")
    lon = extracted.get("lkp_lon")
    loc_desc = str(extracted.get("location_description") or "")
    tier = int(extracted.get("credibility_tier") or 2)
    tier = min(3, max(1, tier))
    std_nmi = 3.0 if tier == 1 else (7.0 if tier == 2 else 15.0)

    if lat is None or lon is None:
        gmatch = geocode_archival_location(loc_desc or None, raw_text)
        if gmatch is not None:
            lat, lon = gmatch.lat, gmatch.lon
            loc_desc = loc_desc or gmatch.canonical_name
            tier = max(tier, gmatch.epistemic_tier)
            std_nmi = round(max(4.0, min(25.0, gmatch.precision_km / 1.852)), 1)
        else:
            raise ValueError(
                "Could not resolve coordinates or a Caribbean maritime gazetteer location from text."
            )

    cause = str(extracted.get("cause_of_loss") or "")
    env = _auto_fill_environment(float(lat), float(lon), cause=cause)

    return WreckCaseDossier(
        case_id=f"{_slugify(v_name)}_{year}",
        vessel_name=v_name,
        year=year,
        loss_date_iso=str(extracted.get("loss_date_iso") or f"{year}-09-15"),
        is_missing_target=True,
        description=re.sub(r"\s+", " ", raw_text).strip()[:280],
        sources=[source_ref],
        vessel=VesselDimensionsSpec(**spec),
        lkp=LKPSpec(
            lat=round(float(lat), 5),
            lon=round(float(lon), 5),
            location_description=loc_desc or "Archival LKP",
            anchor_type="lkp",
            credibility_tier=tier,  # type: ignore[arg-type]
            provenance_type="llm_extracted_dossier" if use_llm else "archival_text_dossier",
            spatial_std_nmi=std_nmi,
            temporal_std_hours=4.0 if tier <= 2 else 12.0,
            naive_radius_nmi=round(max(20.0, std_nmi * 4.0), 1),
            drift_duration_hours=10.0,
            initial_damage_fraction=0.35 if "hurricane" in cause or "storm" in cause else 0.25,
        ),
        environment=env,
    )


def draft_dossier_from_url(
    url: str,
    use_llm: bool = False,
    base_url: Optional[str] = None,
    model: Optional[str] = None,
    timeout: float = 15.0,
) -> WreckCaseDossier:
    """Fetch an archival/Wikipedia URL and draft an auditable YAML WreckCaseDossier."""
    headers = {"User-Agent": "StochasticMarineDrift/0.1 (historical-maritime-research)"}
    parsed = urllib.parse.urlparse(url)
    text = ""
    if "wikipedia.org" in parsed.netloc and "/wiki/" in parsed.path:
        title = parsed.path.split("/wiki/", 1)[1]
        api_url = (
            f"https://{parsed.netloc}/w/api.php?action=query&prop=extracts&explaintext=1"
            f"&format=json&titles={title}"
        )
        resp = requests.get(api_url, headers=headers, timeout=timeout)
        resp.raise_for_status()
        pages = resp.json().get("query", {}).get("pages", {})
        for p in pages.values():
            text = p.get("extract", "")
            if text:
                break
    if not text:
        resp = requests.get(url, headers=headers, timeout=timeout)
        resp.raise_for_status()
        # Lightweight HTML tag strip
        body = re.sub(r"<(script|style)[^>]*>.*?</\1>", " ", resp.text, flags=re.DOTALL | re.I)
        text = re.sub(r"<[^>]+>", " ", body)
        text = re.sub(r"\s+", " ", text).strip()

    return draft_dossier_from_text(
        raw_text=text,
        source_ref=url,
        use_llm=use_llm,
        base_url=base_url,
        model=model,
    )
