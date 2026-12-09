#!/usr/bin/env python3
"""Two-pass local LLM corpus cleaner for llama-server / OpenAI-compatible endpoints.

Each HTTP request to llama-server is completely stateless (fresh system + article context),
so no server restarts are needed between articles. Run llama-server once with parallel slots
(e.g. ``llama-server -m /path/to/model.gguf -c 32768 -np 4 --port 8080 --reasoning-budget 0``)
and point this script at ``http://localhost:8080/v1``.

Workflow:
  Pass 1 (Fast Triage):  Classifies all raw records into keep / reject / borderline (~35 output tokens).
  Pass 2 (Deep Extract): Extracts the full 22-field schema for Pass 1 survivors & borderline records,
                         re-stratifies 75/25 train/test splits, exports GeoJSON + summary, and runs
                         scripts/verify_cleaned_corpus.py automatically.
"""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import random
import re
import subprocess
import sys
import threading
import time
from typing import Any, Dict, List, Optional, Set, Tuple
import urllib.error
import urllib.request

# ---------------------------------------------------------------------------
# Constants & Allowed Schemas (matched to scripts/verify_cleaned_corpus.py)
# ---------------------------------------------------------------------------

ALLOWED_FATES = {
    "foundered_deep",
    "grounded_reef",
    "beached_intentional",
    "survived_damaged",
    "combat_sunk",
    "fire_explosion",
    "submerged_port",
}

ALLOWED_ARCHETYPES = {
    "1_mast_fore_aft",
    "2_mast_fore_aft",
    "2_mast_square",
    "3_mast_square",
    "modern_unmasted",
}

ALLOWED_RIGS = {"square", "fore_and_aft", "unmasted_power"}

ALLOWED_EXPOSURES = {
    "sheltered_deep",
    "sheltered_topographic",
    "exposed_high_energy",
    "unknown",
}

ALLOWED_CAUSES = {
    "hurricane",
    "storm_gale",
    "reef_navigation",
    "combat",
    "fire_explosion",
    "collision",
    "earthquake_tsunami",
    "scuttled",
    "unknown",
}

MIN_LAT, MAX_LAT = 9.0, 35.0
MIN_LON, MAX_LON = -98.0, -55.0

# ---------------------------------------------------------------------------
# Wikitext Cleanup & Infobox Hint Extraction
# ---------------------------------------------------------------------------

TRAILING_SECTION_RE = re.compile(
    r"\n==\s*(?:See also|References|Notes|External links|Further reading|Bibliography|Sources)\s*==",
    re.IGNORECASE,
)
REF_TAG_RE = re.compile(r"<ref[^>]*>.*?</ref>|<ref[^/]*/>", re.IGNORECASE | re.DOTALL)
HTML_COMMENT_RE = re.compile(r"<!--.*?-->", re.DOTALL)
HTML_TAG_RE = re.compile(r"</?[a-zA-Z][^>]*>")
FILE_LINK_RE = re.compile(r"\[\[(?:File|Image):[^\]]+\]\]", re.IGNORECASE)
CATEGORY_LINK_RE = re.compile(r"\[\[Category:[^\]]+\]\]", re.IGNORECASE)
WIKI_LINK_PIPE_RE = re.compile(r"\[\[[^\]|]+\|([^\]]+)\]\]")
WIKI_LINK_SIMPLE_RE = re.compile(r"\[\[([^\]]+)\]\]")
CITE_TEMPLATE_RE = re.compile(r"\{\{\s*(?:cite|citation|sfn|harvnb|efn)[^}]*\}\}", re.IGNORECASE)
COORD_TEMPLATE_RE = re.compile(r"\{\{coord\s*\|[^}]+\}\}", re.IGNORECASE)
INFOBOX_FIELD_RE = re.compile(
    r"^\|\s*(Ship\s+(?:name|type|class|tonnage|displacement|length|beam|draught|draft|"
    r"propulsion|sail\s+plan|armament|fate|status|country|launched|completed|struck)|"
    r"fate|status|location|coordinates|depth|tonnage|date)\s*=\s*(.+)$",
    re.IGNORECASE | re.MULTILINE,
)
THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)


def clean_wikitext(raw_text: str) -> str:
    """Strip citations, comments, file embeds, and wiki markup to yield compact readable prose."""
    m = TRAILING_SECTION_RE.search(raw_text)
    text = raw_text[: m.start()] if m else raw_text

    text = HTML_COMMENT_RE.sub(" ", text)
    text = REF_TAG_RE.sub(" ", text)
    text = FILE_LINK_RE.sub(" ", text)
    text = CATEGORY_LINK_RE.sub(" ", text)
    text = CITE_TEMPLATE_RE.sub(" ", text)
    text = HTML_TAG_RE.sub(" ", text)
    text = WIKI_LINK_PIPE_RE.sub(r"\1", text)
    text = WIKI_LINK_SIMPLE_RE.sub(r"\1", text)
    text = text.replace("'''", "").replace("''", "")

    # Drop raw infobox block from prose body once hints are separately extracted
    lines = []
    brace_depth = 0
    for line in text.splitlines():
        s = line.strip()
        if s.lower().startswith("{{infobox") or s.startswith("{|"):
            brace_depth += 1
            continue
        if brace_depth > 0:
            if s.startswith("}}") or s.startswith("|}"):
                brace_depth = max(0, brace_depth - 1)
            continue
        if s.startswith("|") or s.startswith("!"):
            continue
        if s:
            lines.append(s)

    cleaned = "\n".join(lines)
    cleaned = re.sub(r"[ \t]{2,}", " ", cleaned)
    return cleaned.strip()


def extract_infobox_hints(raw_text: str) -> str:
    """Extract concise key-value hints from Wikipedia infoboxes and {{coord}} templates."""
    head = raw_text[:8000]
    hints: List[str] = []
    seen: Set[str] = set()

    for m in INFOBOX_FIELD_RE.finditer(head):
        key = re.sub(r"\s+", " ", m.group(1).strip())
        val = REF_TAG_RE.sub("", m.group(2))
        val = WIKI_LINK_PIPE_RE.sub(r"\1", val)
        val = WIKI_LINK_SIMPLE_RE.sub(r"\1", val)
        val = HTML_TAG_RE.sub(" ", val).strip()
        val = re.sub(r"\s+", " ", val)
        if val and len(val) <= 200 and key.lower() not in seen:
            seen.add(key.lower())
            hints.append(f"{key}: {val}")

    coords = COORD_TEMPLATE_RE.findall(raw_text[:25000])
    if coords:
        hints.append(f"Coord templates: {'; '.join(coords[:3])}")

    return " | ".join(hints) if hints else "None"


def load_article_text(record: Dict[str, Any]) -> str:
    """Load complete wikitext from cached article JSON if available, falling back to JSONL record."""
    local_path = record.get("local_path")
    if local_path:
        p = Path(local_path)
        if p.exists():
            try:
                data = json.loads(p.read_text(encoding="utf-8"))
                return data.get("full_text") or data.get("extract_snippet") or ""
            except Exception:
                pass
    return record.get("full_text") or record.get("extract_snippet") or ""


# ---------------------------------------------------------------------------
# Prompts & JSON Schemas
# ---------------------------------------------------------------------------

PASS1_SYSTEM_PROMPT = (
    "You are a strict maritime archaeology triage filter. Given one Wikipedia article, determine "
    "whether it describes a REAL maritime vessel casualty or storm/reef near-miss (sinking, "
    "foundering, reef grounding, intentional beaching, combat sinking, fire/explosion loss, "
    "storm survival with severe damage/jettisoning, or submerged colonial harbor) whose casualty "
    "occurred IN the Caribbean Sea, Gulf of Mexico, Florida Straits, Bahamas, Bermuda, or "
    "adjacent Western Atlantic (9N-35N, 98W-55W).\n\n"
    "REJECT (is_valid_caribbean_casualty = false) if:\n"
    "- The ship served in the Caribbean earlier but actually sank/grounded in ANOTHER region "
    "(e.g., Pacific, North Sea, English Channel, Mediterranean, Indian Ocean, inland US river).\n"
    "- The ship was never lost or damaged in a casualty (active, scrapped, broken up, sold, museum).\n"
    "- The article is about a museum, monument, street, park, town, film, battle overview without "
    "a specific vessel loss, or a ship class rather than a specific vessel.\n\n"
    "Return ONLY raw JSON matching the schema with no commentary."
)

PASS1_JSON_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "properties": {
        "is_valid_caribbean_casualty": {"type": "boolean"},
        "loss_region": {"type": ["string", "null"]},
        "rejection_reason": {"type": ["string", "null"]},
        "confidence": {"type": "number"},
    },
    "required": [
        "is_valid_caribbean_casualty",
        "loss_region",
        "rejection_reason",
        "confidence",
    ],
    "additionalProperties": False,
}

PASS2_SYSTEM_PROMPT = (
    "You are a strict maritime archaeology data curator. Inspect the provided Wikipedia article "
    "and extract verified structured casualty data for a vessel lost or damaged in a casualty "
    "in the Caribbean Sea, Gulf of Mexico, Florida Straits, Bahamas, Bermuda, or adjacent Western "
    "Atlantic (9N-35N, 98W-55W).\n\n"
    "ALLOWED ENUM VALUES (use ONLY these exact strings):\n"
    "- casualty_fate:\n"
    "    'foundered_deep' = sank/foundered at sea or in a storm/hurricane (total loss)\n"
    "    'grounded_reef' = struck a reef, shoal, rock, or sandbar and wrecked (total loss)\n"
    "    'combat_sunk' = sunk/destroyed in naval battle or torpedoed in war (total loss)\n"
    "    'fire_explosion' = destroyed/sunk by fire or magazine explosion (total loss)\n"
    "    'submerged_port' = sunken colonial harbor/port destroyed by earthquake/tsunami\n"
    "    'beached_intentional' = deliberately run ashore to save crew (RIGHT-CENSORED survival)\n"
    "    'survived_damaged' = dismasted/damaged/jettisoned cargo but survived or made port (RIGHT-CENSORED survival)\n"
    "- is_censored_survival: true ONLY for 'beached_intentional' or 'survived_damaged'; false for all total losses.\n"
    "- macro_archetype:\n"
    "    '3_mast_square' = 3+ mast square-rigged sailing ship (galleon, frigate, ship of the line, barque, fluyt, nao)\n"
    "    '2_mast_square' = 2-mast square-rigged (brig, brigantine, snow)\n"
    "    '2_mast_fore_aft' = 2-mast fore-and-aft (schooner, ketch, bilander)\n"
    "    '1_mast_fore_aft' = 1-mast fore-and-aft (sloop, cutter, pinnace)\n"
    "    'modern_unmasted' = steamship, motor vessel, diesel, steel warship, submarine, container/tanker (0 masts)\n"
    "- rig_type: 'square' | 'fore_and_aft' | 'unmasted_power'\n"
    "- cause_of_loss: 'hurricane' | 'storm_gale' | 'reef_navigation' | 'combat' | 'fire_explosion' | 'collision' | 'earthquake_tsunami' | 'scuttled' | 'unknown'\n"
    "- taphonomic_exposure: 'sheltered_deep' (depth > 60m or deep open water) | 'sheltered_topographic' (enclosed harbor/bay/lagoon/sound/roadstead) | 'exposed_high_energy' (open reef/shoal/coastal <= 25m) | 'unknown'\n\n"
    "ANTI-HALLUCINATION RULES:\n"
    "1. Set is_valid_maritime_casualty = false if the loss occurred outside the target basin, "
    "if the vessel was never wrecked/damaged/sunk, or if the article is a museum/place/class.\n"
    "2. NEVER invent numbers or coordinates. If loss_year, tonnage, draft_m, armament_guns, "
    "water_depth_m, wreck_lat/lon, or lkp_lat/lon are not explicitly stated, return null.\n"
    "3. Convert feet -> meters (* 0.3048) and fathoms -> meters (* 1.8288) only when units are stated.\n"
    "4. Only populate wreck_lat/wreck_lon when coordinates refer to the WRECK/SINKING/GROUNDING "
    "location (NOT shipyard, port of departure, or museum coordinates).\n"
    "5. Provide a verbatim evidence_quote (<= 200 chars) copied from the article proving the casualty.\n"
    "6. Return ONLY raw JSON matching the schema."
)

PASS2_JSON_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "properties": {
        "is_valid_maritime_casualty": {"type": "boolean"},
        "rejection_reason": {"type": ["string", "null"]},
        "vessel_name": {"type": ["string", "null"]},
        "loss_year": {"type": ["integer", "null"]},
        "casualty_fate": {
            "type": ["string", "null"],
            "enum": sorted(ALLOWED_FATES) + [None],
        },
        "is_censored_survival": {"type": "boolean"},
        "macro_archetype": {
            "type": ["string", "null"],
            "enum": sorted(ALLOWED_ARCHETYPES) + [None],
        },
        "rig_type": {
            "type": ["string", "null"],
            "enum": sorted(ALLOWED_RIGS) + [None],
        },
        "mast_count": {"type": ["integer", "null"]},
        "tonnage": {"type": ["number", "null"]},
        "draft_m": {"type": ["number", "null"]},
        "armament_guns": {"type": ["integer", "null"]},
        "water_depth_m": {"type": ["number", "null"]},
        "wreck_lat": {"type": ["number", "null"]},
        "wreck_lon": {"type": ["number", "null"]},
        "lkp_lat": {"type": ["number", "null"]},
        "lkp_lon": {"type": ["number", "null"]},
        "lkp_description": {"type": ["string", "null"]},
        "cause_of_loss": {
            "type": ["string", "null"],
            "enum": sorted(ALLOWED_CAUSES) + [None],
        },
        "taphonomic_exposure": {
            "type": ["string", "null"],
            "enum": sorted(ALLOWED_EXPOSURES) + [None],
        },
        "nationality": {"type": ["string", "null"]},
        "evidence_quote": {"type": ["string", "null"]},
        "confidence": {"type": "number"},
    },
    "required": [
        "is_valid_maritime_casualty",
        "rejection_reason",
        "vessel_name",
        "loss_year",
        "casualty_fate",
        "is_censored_survival",
        "macro_archetype",
        "rig_type",
        "mast_count",
        "tonnage",
        "draft_m",
        "armament_guns",
        "water_depth_m",
        "wreck_lat",
        "wreck_lon",
        "lkp_lat",
        "lkp_lon",
        "lkp_description",
        "cause_of_loss",
        "taphonomic_exposure",
        "nationality",
        "evidence_quote",
        "confidence",
    ],
    "additionalProperties": False,
}


def build_pass1_user_prompt(record: Dict[str, Any], raw_text: str, max_chars: int = 2600) -> str:
    """Build compact triage prompt for Pass 1."""
    hints = extract_infobox_hints(raw_text)
    prose = clean_wikitext(raw_text)[:max_chars]
    cats = ", ".join(record.get("categories", [])[:10])
    return (
        f"Title: {record.get('title', '')}\n"
        f"Categories: {cats}\n"
        f"Infobox Hints: {hints}\n"
        f"Article Excerpt:\n{prose}\n\n"
        "Respond with JSON: {is_valid_caribbean_casualty, loss_region, rejection_reason, confidence}."
    )


def build_pass2_user_prompt(record: Dict[str, Any], raw_text: str, max_chars: int = 5500) -> str:
    """Build detailed extraction prompt for Pass 2."""
    hints = extract_infobox_hints(raw_text)
    prose = clean_wikitext(raw_text)[:max_chars]
    cats = ", ".join(record.get("categories", [])[:10])
    return (
        f"Title: {record.get('title', '')}\n"
        f"Categories: {cats}\n"
        f"Infobox Hints: {hints}\n"
        f"Existing Regex Metadata Hints: year={record.get('year')}, lat={record.get('lat')}, "
        f"lon={record.get('lon')}, tonnage={record.get('tonnage')}, "
        f"depth_m={record.get('water_depth_m')}, guns={record.get('armament_guns')}\n"
        f"Article Text:\n{prose}\n\n"
        "Extract the complete strict JSON object. Verify or correct any regex hints strictly from text; "
        "set unstated fields to null."
    )


# ---------------------------------------------------------------------------
# Stateless OpenAI-Compatible llama-server Client
# ---------------------------------------------------------------------------

class LlamaServerClient:
    """Stateless HTTP client for llama-server / Ollama / vLLM /v1/chat/completions."""

    def __init__(
        self,
        base_url: str = "http://localhost:8080/v1",
        model: Optional[str] = None,
        api_key: Optional[str] = None,
        timeout_s: float = 120.0,
        disable_thinking: bool = True,
        use_json_schema: bool = True,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.timeout_s = timeout_s
        self.disable_thinking = disable_thinking
        self.use_json_schema = use_json_schema
        self.model = model or self.detect_loaded_model() or "local-model"
        self._schema_fallback_lock = threading.Lock()

    def _headers(self) -> Dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers

    def detect_loaded_model(self) -> Optional[str]:
        """Query GET /v1/models to detect the currently served GGUF model name."""
        url = f"{self.base_url}/models"
        req = urllib.request.Request(url, headers=self._headers(), method="GET")
        try:
            with urllib.request.urlopen(req, timeout=5.0) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                models = data.get("data", [])
                if models and isinstance(models[0], dict):
                    return str(models[0].get("id") or "")
        except Exception:
            return None
        return None

    @staticmethod
    def _parse_json_content(raw_content: str) -> Dict[str, Any]:
        """Extract JSON object even if wrapped in <think> blocks or markdown fences."""
        cleaned = THINK_BLOCK_RE.sub("", raw_content).strip()
        if cleaned.startswith("```"):
            cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
            cleaned = re.sub(r"\s*```$", "", cleaned)
        try:
            return json.loads(cleaned)
        except json.JSONDecodeError:
            # Extract outermost JSON object
            start = cleaned.find("{")
            end = cleaned.rfind("}")
            if start != -1 and end > start:
                return json.loads(cleaned[start : end + 1])
            raise

    def chat_json(
        self,
        system_prompt: str,
        user_prompt: str,
        json_schema: Dict[str, Any],
        schema_name: str,
        max_tokens: int,
        retries: int = 2,
    ) -> Dict[str, Any]:
        """Send one stateless chat completion request and return parsed JSON."""
        url = f"{self.base_url}/chat/completions"

        for attempt in range(retries + 1):
            payload: Dict[str, Any] = {
                "model": self.model,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                "temperature": 0.0,
                "max_tokens": max_tokens,
            }
            if self.disable_thinking:
                payload["chat_template_kwargs"] = {"enable_thinking": False}

            if self.use_json_schema:
                payload["response_format"] = {
                    "type": "json_schema",
                    "json_schema": {
                        "name": schema_name,
                        "strict": True,
                        "schema": json_schema,
                    },
                }
            else:
                payload["response_format"] = {"type": "json_object"}

            body = json.dumps(payload).encode("utf-8")
            req = urllib.request.Request(url, data=body, headers=self._headers(), method="POST")

            try:
                with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                    resp_json = json.loads(resp.read().decode("utf-8"))
                content = resp_json["choices"][0]["message"]["content"]
                return self._parse_json_content(content)
            except urllib.error.HTTPError as exc:
                err_body = exc.read().decode("utf-8", errors="ignore")
                # If endpoint rejects json_schema or fails sampler/grammar compilation, fall back to json_object
                err_lower = err_body.lower()
                if exc.code == 400 and self.use_json_schema and (
                    "json_schema" in err_lower or "sampler" in err_lower or "grammar" in err_lower
                ):
                    with self._schema_fallback_lock:
                        self.use_json_schema = False
                    continue
                if attempt == retries:
                    raise RuntimeError(f"HTTP {exc.code} from {url}: {err_body[:300]}") from exc
                time.sleep(0.5 * (attempt + 1))
            except Exception as exc:
                if attempt == retries:
                    raise RuntimeError(f"Request failed after {retries + 1} attempts: {exc}") from exc
                time.sleep(0.5 * (attempt + 1))

        raise RuntimeError("Unreachable retry loop end")


# ---------------------------------------------------------------------------
# Post-Processing, Normalization & Export
# ---------------------------------------------------------------------------

def _safe_float(val: Any) -> Optional[float]:
    if val is None or isinstance(val, bool):
        return None
    try:
        return float(val)
    except (TypeError, ValueError):
        return None


def _safe_int(val: Any) -> Optional[int]:
    if val is None or isinstance(val, bool):
        return None
    try:
        return int(round(float(val)))
    except (TypeError, ValueError):
        return None


def normalize_pass2_record(
    raw_record: Dict[str, Any],
    llm_out: Dict[str, Any],
    fallback_prose: str,
) -> Tuple[Optional[Dict[str, Any]], Optional[Dict[str, Any]]]:
    """Validate and normalize a Pass 2 LLM output into (kept_record, rejected_record)."""
    title = raw_record.get("title", "")
    local_path = raw_record.get("local_path")

    if not llm_out.get("is_valid_maritime_casualty"):
        return None, {
            "title": title,
            "local_path": local_path,
            "rejection_stage": "pass2_llm",
            "rejection_reason": llm_out.get("rejection_reason") or "rejected_by_pass2_llm",
            "confidence": _safe_float(llm_out.get("confidence")),
        }

    # Check coordinates: reject if wreck coords are explicitly outside target basin
    w_lat = _safe_float(llm_out.get("wreck_lat"))
    w_lon = _safe_float(llm_out.get("wreck_lon"))
    if (w_lat is None) != (w_lon is None):
        w_lat, w_lon = None, None
    elif w_lat is not None and w_lon is not None:
        if not (MIN_LAT <= w_lat <= MAX_LAT and MIN_LON <= w_lon <= MAX_LON):
            return None, {
                "title": title,
                "local_path": local_path,
                "rejection_stage": "pass2_bounds_check",
                "rejection_reason": f"wreck_coords_out_of_basin ({w_lat}, {w_lon})",
                "confidence": _safe_float(llm_out.get("confidence")),
            }

    lkp_lat = _safe_float(llm_out.get("lkp_lat"))
    lkp_lon = _safe_float(llm_out.get("lkp_lon"))
    if (lkp_lat is None) != (lkp_lon is None) or (
        lkp_lat is not None
        and lkp_lon is not None
        and not (MIN_LAT <= lkp_lat <= MAX_LAT and MIN_LON <= lkp_lon <= MAX_LON)
    ):
        lkp_lat, lkp_lon = None, None

    # Validate enums with safe fallbacks from original record where valid
    fate = llm_out.get("casualty_fate")
    if fate not in ALLOWED_FATES:
        orig_fate = raw_record.get("casualty_fate")
        fate = orig_fate if orig_fate in ALLOWED_FATES else "foundered_deep"
    is_censored = fate in {"beached_intentional", "survived_damaged"}

    arch = llm_out.get("macro_archetype")
    if arch not in ALLOWED_ARCHETYPES:
        orig_arch = raw_record.get("macro_archetype")
        arch = orig_arch if orig_arch in ALLOWED_ARCHETYPES else "3_mast_square"

    rig = llm_out.get("rig_type")
    if rig not in ALLOWED_RIGS:
        orig_rig = raw_record.get("rig_type")
        if orig_rig in ALLOWED_RIGS:
            rig = orig_rig
        elif arch == "modern_unmasted":
            rig = "unmasted_power"
        elif "fore_aft" in arch:
            rig = "fore_and_aft"
        else:
            rig = "square"

    exposure = llm_out.get("taphonomic_exposure")
    if exposure not in ALLOWED_EXPOSURES:
        orig_exp = raw_record.get("taphonomic_exposure")
        exposure = orig_exp if orig_exp in ALLOWED_EXPOSURES else "unknown"

    cause = llm_out.get("cause_of_loss")
    if cause not in ALLOWED_CAUSES:
        cause = "unknown"

    # Numeric sanity bounds
    year = _safe_int(llm_out.get("loss_year"))
    if year is not None and not (1492 <= year <= 2026):
        year = None

    tonnage = _safe_float(llm_out.get("tonnage"))
    if tonnage is not None and not (1.0 <= tonnage <= 500000.0):
        tonnage = None

    draft_m = _safe_float(llm_out.get("draft_m"))
    if draft_m is not None and not (0.3 <= draft_m <= 30.0):
        draft_m = None

    guns = _safe_int(llm_out.get("armament_guns"))
    if guns is not None and not (1 <= guns <= 150):
        guns = None

    depth_m = _safe_float(llm_out.get("water_depth_m"))
    if depth_m is not None and not (0.5 <= depth_m <= 9000.0):
        depth_m = None

    masts = _safe_int(llm_out.get("mast_count"))
    if masts is None or not (0 <= masts <= 6):
        masts = 0 if arch == "modern_unmasted" else (1 if arch.startswith("1_") else 2 if arch.startswith("2_") else 3)

    # Reconcile rig_type / mast_count / macro_archetype consistency
    if rig == "unmasted_power" or masts == 0:
        arch = "modern_unmasted"
        rig = "unmasted_power"
        masts = 0
    elif masts == 1:
        arch = "1_mast_fore_aft"
        rig = "fore_and_aft"
    elif masts == 2:
        arch = "2_mast_fore_aft" if rig == "fore_and_aft" else "2_mast_square"
    elif masts >= 3:
        arch = "3_mast_square"
        rig = "square"

    quote = str(llm_out.get("evidence_quote") or "").strip()[:220]
    if len(quote) < 10:
        quote = fallback_prose[:180].strip()

    kept = {
        "title": title,
        "vessel_name": str(llm_out.get("vessel_name") or title).strip(),
        "is_valid_maritime_casualty": True,
        "loss_year": year,
        "casualty_fate": fate,
        "is_censored_survival": is_censored,
        "macro_archetype": arch,
        "rig_type": rig,
        "mast_count": masts,
        "tonnage": round(tonnage, 1) if tonnage is not None else None,
        "draft_m": round(draft_m, 2) if draft_m is not None else None,
        "armament_guns": guns,
        "water_depth_m": round(depth_m, 1) if depth_m is not None else None,
        "wreck_lat": round(w_lat, 6) if w_lat is not None else None,
        "wreck_lon": round(w_lon, 6) if w_lon is not None else None,
        "lkp_lat": round(lkp_lat, 6) if lkp_lat is not None else None,
        "lkp_lon": round(lkp_lon, 6) if lkp_lon is not None else None,
        "lkp_description": llm_out.get("lkp_description"),
        "cause_of_loss": cause,
        "taphonomic_exposure": exposure,
        "nationality": llm_out.get("nationality") or raw_record.get("nationality"),
        "evidence_quote": quote,
        "confidence": round(_safe_float(llm_out.get("confidence")) or 0.85, 3),
        "wiki_url": raw_record.get("wiki_url", ""),
        "local_path": local_path,
        "dump_source": raw_record.get("dump_source", "enwiki-2026-06-01"),
        "dump_filename": raw_record.get("dump_filename", ""),
        "dump_year": raw_record.get("dump_year", 2026),
        "archive_line": raw_record.get("archive_line"),
        "partition": raw_record.get("partition", "train"),
    }
    return kept, None


def assign_stratified_partitions(records: List[Dict[str, Any]], train_ratio: float = 0.75, seed: int = 42) -> None:
    """Assign deterministic 75/25 train/test partitions stratified by (macro_archetype, casualty_fate)."""
    rng = random.Random(seed)
    strata: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}
    for rec in records:
        key = (str(rec.get("macro_archetype")), str(rec.get("casualty_fate")))
        strata.setdefault(key, []).append(rec)

    for group in strata.values():
        rng.shuffle(group)
        n_train = max(1, int(round(len(group) * train_ratio))) if len(group) > 1 else 1
        for rec in group[:n_train]:
            rec["partition"] = "train"
        for rec in group[n_train:]:
            rec["partition"] = "test"


def export_cleaned_outputs(
    kept_records: List[Dict[str, Any]],
    rejected_records: List[Dict[str, Any]],
    cleaned_jsonl: Path,
    cleaned_geojson: Path,
    rejected_jsonl: Path,
    summary_md: Path,
) -> None:
    """Write final stratified JSONL, GeoJSON, rejected audit log, and Markdown summary."""
    assign_stratified_partitions(kept_records, train_ratio=0.75, seed=42)

    for p in (cleaned_jsonl, cleaned_geojson, rejected_jsonl, summary_md):
        p.parent.mkdir(parents=True, exist_ok=True)

    with cleaned_jsonl.open("w", encoding="utf-8") as f:
        for rec in kept_records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    with rejected_jsonl.open("w", encoding="utf-8") as f:
        for rec in rejected_records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    features = []
    for rec in kept_records:
        if rec.get("wreck_lat") is not None and rec.get("wreck_lon") is not None:
            props = {k: v for k, v in rec.items() if k not in ("wreck_lat", "wreck_lon")}
            features.append({
                "type": "Feature",
                "geometry": {
                    "type": "Point",
                    "coordinates": [rec["wreck_lon"], rec["wreck_lat"]],
                },
                "properties": props,
            })
    cleaned_geojson.write_text(
        json.dumps({"type": "FeatureCollection", "features": features}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    total = len(kept_records)
    spatial = len(features)
    paired = sum(1 for r in kept_records if r.get("wreck_lat") is not None and r.get("lkp_lat") is not None)
    fates = Counter(r["casualty_fate"] for r in kept_records)
    archs = Counter(r["macro_archetype"] for r in kept_records)
    rej_reasons = Counter(r.get("rejection_reason") or "unknown" for r in rejected_records)

    lines = [
        "# Cleaned Maritime Casualty Corpus Summary",
        "",
        f"- **Total Verified Kept Records:** {total}",
        f"- **Total Rejected Records:** {len(rejected_records)}",
        f"- **Verified Spatial Wrecks (`wreck_lat/lon`):** {spatial}",
        f"- **Paired LKP + Wreck Records:** {paired}",
        f"- **With Water Depth:** {sum(1 for r in kept_records if r.get('water_depth_m') is not None)}",
        f"- **With Draft:** {sum(1 for r in kept_records if r.get('draft_m') is not None)}",
        f"- **With Tonnage:** {sum(1 for r in kept_records if r.get('tonnage') is not None)}",
        f"- **With Armament Guns:** {sum(1 for r in kept_records if r.get('armament_guns') is not None)}",
        "",
        "## Casualty Fates",
    ]
    for k, v in fates.most_common():
        lines.append(f"- `{k}`: {v}")
    lines.append("")
    lines.append("## Macro-Archetypes")
    for k, v in archs.most_common():
        lines.append(f"- `{k}`: {v}")
    lines.append("")
    lines.append("## Top Rejection Reasons")
    for k, v in rej_reasons.most_common(15):
        lines.append(f"- `{k}`: {v}")

    summary_md.write_text("\n".join(lines) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# Pass Runners (Resumable + Concurrent)
# ---------------------------------------------------------------------------

def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        return []
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if s:
                rows.append(json.loads(s))
    return rows


def run_pass1(
    client: LlamaServerClient,
    raw_records: List[Dict[str, Any]],
    triage_path: Path,
    concurrency: int = 4,
    resume: bool = True,
) -> List[Dict[str, Any]]:
    """Run Pass 1 fast triage over raw_records with incremental checkpointing."""
    triage_path.parent.mkdir(parents=True, exist_ok=True)
    existing = load_jsonl(triage_path) if resume else []
    done_titles = {r["title"] for r in existing if "title" in r}
    pending = [r for r in raw_records if r.get("title") not in done_titles]

    print(
        f"[Pass 1] Model={client.model} | Total={len(raw_records)} | "
        f"Already done={len(done_titles)} | Remaining={len(pending)} | Concurrency={concurrency}"
    )
    if not pending:
        return existing

    mode = "a" if (resume and triage_path.exists()) else "w"
    write_lock = threading.Lock()
    stats = {"kept": 0, "rejected": 0, "errors": 0, "done": 0}
    start_t = time.time()

    def _worker(rec: Dict[str, Any]) -> Dict[str, Any]:
        raw_text = load_article_text(rec)
        prompt = build_pass1_user_prompt(rec, raw_text)
        out = client.chat_json(
            system_prompt=PASS1_SYSTEM_PROMPT,
            user_prompt=prompt,
            json_schema=PASS1_JSON_SCHEMA,
            schema_name="pass1_triage",
            max_tokens=120,
        )
        return {
            "title": rec.get("title"),
            "local_path": rec.get("local_path"),
            "is_valid_caribbean_casualty": bool(out.get("is_valid_caribbean_casualty")),
            "loss_region": out.get("loss_region"),
            "rejection_reason": out.get("rejection_reason"),
            "confidence": round(_safe_float(out.get("confidence")) or 0.5, 3),
            "pass1_model": client.model,
        }

    with triage_path.open(mode, encoding="utf-8") as out_f:
        with ThreadPoolExecutor(max_workers=concurrency) as pool:
            futures = {pool.submit(_worker, rec): rec for rec in pending}
            for fut in as_completed(futures):
                rec = futures[fut]
                try:
                    res = fut.result()
                except Exception as exc:
                    res = {
                        "title": rec.get("title"),
                        "local_path": rec.get("local_path"),
                        # On error, mark low-confidence so Pass 2 can still inspect it
                        "is_valid_caribbean_casualty": True,
                        "loss_region": None,
                        "rejection_reason": f"pass1_error: {exc}",
                        "confidence": 0.0,
                        "pass1_model": client.model,
                    }
                    stats["errors"] += 1
                else:
                    if res["is_valid_caribbean_casualty"]:
                        stats["kept"] += 1
                    else:
                        stats["rejected"] += 1

                stats["done"] += 1
                with write_lock:
                    out_f.write(json.dumps(res, ensure_ascii=False) + "\n")
                    if stats["done"] % 25 == 0 or stats["done"] == len(pending):
                        out_f.flush()
                        elapsed = max(0.01, time.time() - start_t)
                        rate = stats["done"] / elapsed
                        eta_min = ((len(pending) - stats["done"]) / max(1e-6, rate)) / 60.0
                        pct = (stats["done"] / len(pending)) * 100.0
                        print(
                            f"  [Pass 1 | {stats['done']}/{len(pending)} ({pct:.1f}%)] "
                            f"keep={stats['kept']} rej={stats['rejected']} err={stats['errors']} "
                            f"| {rate:.2f} rec/s | ETA {eta_min:.1f}m"
                        )

    return load_jsonl(triage_path)


def run_pass2(
    client: LlamaServerClient,
    raw_records: List[Dict[str, Any]],
    triage_records: Optional[List[Dict[str, Any]]],
    pass2_checkpoint: Path,
    cleaned_jsonl: Path,
    cleaned_geojson: Path,
    rejected_jsonl: Path,
    summary_md: Path,
    borderline_threshold: float = 0.85,
    concurrency: int = 4,
    resume: bool = True,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Run Pass 2 full 22-field extraction on Pass 1 survivors and borderline records."""
    pass2_checkpoint.parent.mkdir(parents=True, exist_ok=True)
    raw_by_title = {r["title"]: r for r in raw_records if "title" in r}

    pass1_rejected: List[Dict[str, Any]] = []
    if triage_records is not None:
        pass2_titles: List[str] = []
        for tr in triage_records:
            t = tr.get("title")
            if t not in raw_by_title:
                continue
            keep = bool(tr.get("is_valid_caribbean_casualty"))
            conf = _safe_float(tr.get("confidence"))
            is_borderline = (conf is None) or (conf < borderline_threshold)
            if keep or is_borderline:
                pass2_titles.append(t)
            else:
                pass1_rejected.append({
                    "title": t,
                    "local_path": tr.get("local_path"),
                    "rejection_stage": "pass1_triage",
                    "rejection_reason": tr.get("rejection_reason") or "rejected_by_pass1",
                    "confidence": conf,
                })
        candidates = [raw_by_title[t] for t in pass2_titles]
    else:
        candidates = list(raw_records)

    existing_p2 = load_jsonl(pass2_checkpoint) if resume else []
    done_p2_titles = {r["title"] for r in existing_p2 if "title" in r}
    pending = [r for r in candidates if r.get("title") not in done_p2_titles]

    print(
        f"[Pass 2] Model={client.model} | Candidates={len(candidates)} "
        f"(Pass1 rejected={len(pass1_rejected)}) | Already done={len(done_p2_titles)} "
        f"| Remaining={len(pending)} | Concurrency={concurrency}"
    )

    if pending:
        mode = "a" if (resume and pass2_checkpoint.exists()) else "w"
        write_lock = threading.Lock()
        stats = {"kept": 0, "rejected": 0, "errors": 0, "done": 0}
        start_t = time.time()

        def _worker(rec: Dict[str, Any]) -> Dict[str, Any]:
            raw_text = load_article_text(rec)
            prose = clean_wikitext(raw_text)
            prompt = build_pass2_user_prompt(rec, raw_text)
            out = client.chat_json(
                system_prompt=PASS2_SYSTEM_PROMPT,
                user_prompt=prompt,
                json_schema=PASS2_JSON_SCHEMA,
                schema_name="pass2_extraction",
                max_tokens=512,
            )
            kept, rej = normalize_pass2_record(rec, out, fallback_prose=prose)
            if kept is not None:
                return {"status": "kept", "title": rec["title"], "record": kept}
            return {"status": "rejected", "title": rec["title"], "record": rej}

        with pass2_checkpoint.open(mode, encoding="utf-8") as out_f:
            with ThreadPoolExecutor(max_workers=concurrency) as pool:
                futures = {pool.submit(_worker, rec): rec for rec in pending}
                for fut in as_completed(futures):
                    rec = futures[fut]
                    try:
                        entry = fut.result()
                    except Exception as exc:
                        entry = {
                            "status": "rejected",
                            "title": rec.get("title"),
                            "record": {
                                "title": rec.get("title"),
                                "local_path": rec.get("local_path"),
                                "rejection_stage": "pass2_error",
                                "rejection_reason": str(exc)[:200],
                            },
                        }
                        stats["errors"] += 1
                    else:
                        if entry["status"] == "kept":
                            stats["kept"] += 1
                        else:
                            stats["rejected"] += 1

                    stats["done"] += 1
                    with write_lock:
                        out_f.write(json.dumps(entry, ensure_ascii=False) + "\n")
                        if stats["done"] % 25 == 0 or stats["done"] == len(pending):
                            out_f.flush()
                            elapsed = max(0.01, time.time() - start_t)
                            rate = stats["done"] / elapsed
                            eta_min = ((len(pending) - stats["done"]) / max(1e-6, rate)) / 60.0
                            pct = (stats["done"] / len(pending)) * 100.0
                            print(
                                f"  [Pass 2 | {stats['done']}/{len(pending)} ({pct:.1f}%)] "
                                f"kept={stats['kept']} rej={stats['rejected']} err={stats['errors']} "
                                f"| {rate:.2f} rec/s | ETA {eta_min:.1f}m"
                            )

    # Assemble final deduplicated kept + rejected outputs
    all_p2 = load_jsonl(pass2_checkpoint)
    kept_by_title: Dict[str, Dict[str, Any]] = {}
    pass2_rejected: List[Dict[str, Any]] = []
    for entry in all_p2:
        t = entry.get("title")
        if entry.get("status") == "kept" and entry.get("record"):
            kept_by_title[t] = entry["record"]
        elif entry.get("record"):
            pass2_rejected.append(entry["record"])

    kept_records = list(kept_by_title.values())
    all_rejected = pass1_rejected + pass2_rejected

    export_cleaned_outputs(
        kept_records=kept_records,
        rejected_records=all_rejected,
        cleaned_jsonl=cleaned_jsonl,
        cleaned_geojson=cleaned_geojson,
        rejected_jsonl=rejected_jsonl,
        summary_md=summary_md,
    )
    return kept_records, all_rejected


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------

def main() -> int:
    parser = argparse.ArgumentParser(
        description="Two-pass stateless local LLM cleaner for llama-server / Ollama / vLLM."
    )
    parser.add_argument(
        "--pass",
        dest="run_pass",
        choices=["1", "2", "both"],
        default="both",
        help="Which pass to run: '1' (triage), '2' (deep extraction), or 'both'.",
    )
    parser.add_argument(
        "--base-url",
        default="http://localhost:8080/v1",
        help="OpenAI-compatible base URL (llama-server default: http://localhost:8080/v1).",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="Optional model name/path label; auto-detected from /v1/models if omitted.",
    )
    parser.add_argument("--api-key", default=None, help="Optional API key if server requires auth.")
    parser.add_argument(
        "--input",
        default="data/raw/wikipedia_maritime_extracts.jsonl",
        help="Input raw JSONL file.",
    )
    parser.add_argument("--out-dir", default="data/processed", help="Output directory for cleaned artifacts.")
    parser.add_argument("--concurrency", type=int, default=4, help="Parallel requests (match llama-server -np).")
    parser.add_argument("--timeout", type=float, default=120.0, help="Per-request HTTP timeout in seconds.")
    parser.add_argument("--limit", type=int, default=0, help="Process only first N records (0 = all; great for dry runs).")
    parser.add_argument(
        "--geocoded-first",
        action="store_true",
        help="Sort records with coordinates first (useful with --limit for dry-run testing).",
    )
    parser.add_argument(
        "--borderline-threshold",
        type=float,
        default=0.85,
        help="Pass 1 rejections with confidence < threshold are sent to Pass 2 for verification.",
    )
    parser.add_argument(
        "--disable-thinking",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Request enable_thinking=false (recommended for Qwen 3.x speed).",
    )
    parser.add_argument(
        "--json-schema",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use response_format json_schema grammar enforcement (auto-falls back to json_object).",
    )
    parser.add_argument(
        "--resume",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Resume from existing checkpoint files (disable with --no-resume to restart fresh).",
    )
    parser.add_argument(
        "--verify",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Run scripts/verify_cleaned_corpus.py automatically after Pass 2.",
    )
    args = parser.parse_args()

    input_path = Path(args.input)
    if not input_path.exists():
        print(f"ERROR: Input file not found: {input_path}", file=sys.stderr)
        return 2

    raw_records = load_jsonl(input_path)
    if args.geocoded_first:
        raw_records.sort(key=lambda r: (r.get("lat") is None, r.get("title", "")))
    if args.limit and args.limit > 0:
        raw_records = raw_records[: args.limit]

    out_dir = Path(args.out_dir)
    triage_path = out_dir / "triage_pass1.jsonl"
    pass2_checkpoint = out_dir / "pass2_checkpoint.jsonl"
    cleaned_jsonl = out_dir / "cleaned_shipwrecks.jsonl"
    cleaned_geojson = out_dir / "cleaned_shipwrecks.geojson"
    rejected_jsonl = out_dir / "rejected_records.jsonl"
    summary_md = out_dir / "cleaning_summary.md"

    client = LlamaServerClient(
        base_url=args.base_url,
        model=args.model,
        api_key=args.api_key,
        timeout_s=args.timeout,
        disable_thinking=args.disable_thinking,
        use_json_schema=args.json_schema,
    )

    triage_records: Optional[List[Dict[str, Any]]] = None
    if args.run_pass in ("1", "both"):
        triage_records = run_pass1(
            client=client,
            raw_records=raw_records,
            triage_path=triage_path,
            concurrency=max(1, args.concurrency),
            resume=args.resume,
        )

    if args.run_pass in ("2", "both"):
        if triage_records is None and triage_path.exists():
            triage_records = load_jsonl(triage_path)
        run_pass2(
            client=client,
            raw_records=raw_records,
            triage_records=triage_records,
            pass2_checkpoint=pass2_checkpoint,
            cleaned_jsonl=cleaned_jsonl,
            cleaned_geojson=cleaned_geojson,
            rejected_jsonl=rejected_jsonl,
            summary_md=summary_md,
            borderline_threshold=args.borderline_threshold,
            concurrency=max(1, args.concurrency),
            resume=args.resume,
        )

        if args.verify:
            verifier = Path(__file__).resolve().parent / "verify_cleaned_corpus.py"
            if verifier.exists():
                print("\nRunning scripts/verify_cleaned_corpus.py ...")
                res = subprocess.run(
                    [
                        sys.executable,
                        str(verifier),
                        "--jsonl",
                        str(cleaned_jsonl),
                        "--geojson",
                        str(cleaned_geojson),
                        "--rejected",
                        str(rejected_jsonl),
                    ],
                    check=False,
                )
                return res.returncode

    return 0


if __name__ == "__main__":
    sys.exit(main())
