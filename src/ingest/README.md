# Case Dossiers, Archival Intake & Epistemic Priors (`src/ingest/`)

This package converts historical shipwreck sources—local corpus entries, encyclopedia or archival URLs, raw logbook narratives, and curated YAML case files—into validated simulation inputs with calibrated spatial and temporal uncertainty priors.

---

## 1. Canonical YAML Case Dossiers (`dossier.py`)

`WreckCaseDossier` defines the human-auditable schema used across `cases/benchmarks/*.yaml` (10 documented validation losses) and `cases/missing/<case_id>/dossier.yaml` (6 self-contained unfound target folders, resolved via `discover_dossiers` and `resolve_dossier_path`):
* **`VesselDimensionsSpec`**: Parameterizes hull length, beam, draft, freeboard, superstructure or rig height, solidity, displacement mass, hull material, mast count, and rig type (with optional `preset_name` base profile and explicit dimension overrides).
* **`LKPSpec`**: Records Last Known Position (LKP) or Surface Point of Sink (SPS) coordinates, archival credibility tier (`1`–`3`), provenance label, $1\sigma$ spatial/temporal uncertainty (with optional anisotropic `lat_std_nmi`, `lon_std_nmi`, and dead-reckoning current bias offsets), naive circular search radius, drift window, and initial structural damage fraction.
* **`EnvironmentSpec`**: Captures 10 m wind components, surface and deep ocean currents, wave height/period, water depth, and optional pre-1851 parametric `ArchivalStormSpec` vortices.
* **`DownstreamEvidenceSpec`, `NegativeSurveySpec`, `AlternativeHypothesisSpec` & `SourceCitationSpec`**: Encodes independent post-loss surface clues (debris, lifeboats, survivor landings) for reverse backtracking, prior negative sonar/magnetometer survey zones ($P_{\text{detect}}$) for Bayesian post-survey probability updating, weighted alternative LKP/weather hypotheses for mixture simulation, weighted archival citations, and optional `GroundTruthSpec` coordinates for benchmark evaluation.

---

## 2. Archival Intake & Automated Drafting (`archival_intake.py`)

Drafts inspectable YAML dossiers via three entry points (`scripts/run_search.py --draft-name`, `--draft-url`, `--draft-text`):
1. **Corpus & Colonial Archive Lookup (`draft_dossier_from_name`)**: Resolves vessels from public *Archivo General de Indias* (*Carrera de Indias*) summaries (`data/raw/external/agi_colonial_shipwrecks.json`) and `data/processed/clean_shipwrecks.csv`, scaling archetype dimensions by displacement tonnage and geocoding place descriptions via `src/modules/gazetteer.py` when explicit coordinates are absent.
2. **Text & URL Drafting (`draft_dossier_from_text`, `draft_dossier_from_url`)**: Extracts structured attributes via an OpenAI-compatible LLM endpoint (`settings.llm_host_url`, with bearer-token authentication when `LLM_API_KEY` is set) or deterministic regex/nautical parsing (`parser.py`), verifies hull/rig consistency through `judge.py`, and calibrates `EpistemicPrior` (`epistemic.py`).
3. **Automatic Metocean Lookup (`_auto_fill_environment`)**: Populates water depth from NOAA ETOPO 2022 30s / ETOPO1, calendar-month surface currents from NOAA AOML 0.25° climatology, and date-specific 10 m winds and wind-sea states from cached or live ERA5 (1940–present) and NOAA 20CRv3 (1836–1939) reanalysis (`--offline` disables network fetches).

---

## 3. Extraction, Verification & Epistemic Calibration (`schemas.py`, `parser.py`, `judge.py`, `epistemic.py`)

* **`schemas.py`**: Defines `VesselExtractionRecord`, `JudgeEvaluationRecord`, and `EpistemicPrior` (mapping $1\sigma$ nautical-mile uncertainty into $2 \times 2$ metric covariance matrices and sampling LKP spatial/temporal offsets).
* **`parser.py`**: Extracts vessel designations, loss years, hull/rig classes, tonnage, draft, length, and decimal or degrees-minutes coordinates from raw archival narratives, alongside `query_llm_host`.
* **`judge.py`**: Evaluates extracted records against source text via remote Kev/Jev `/systemone` endpoints or deterministic physical-consistency rules (flagging rig/hull contradictions and assigning provenance tiers `1`–`3`).
* **`epistemic.py`**: Maps provenance tiers to default priors (`Tier 1`: `2.0 nmi / 1.0 h`; `Tier 2`: `8.0 nmi / 6.0 h`; `Tier 3`: `30.0 nmi / 48.0 h`) and builds era-calibrated anisotropic navigation ellipses via `build_era_anisotropic_prior` (elongating pre-1780 dead-reckoning longitude uncertainty relative to celestial latitude). Backward-compatible re-exports of these modules remain available under `src/agents/`.
