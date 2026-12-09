# Archival Intelligence, LLM Parsers & Quality Judges (`src/agents/`)

This package parses unstructured historical maritime records (logbooks, court-martial inquiries, colonial dispatches, and encyclopedia articles) into structured vessel and loss parameters with calibrated spatial and temporal uncertainty priors.

---

## 1. Dual-Model Extraction & Verification Architecture

Generative extraction connects to any OpenAI-compatible LLM endpoint (such as local `llama-server`, `vLLM`, or `Ollama`) paired with a lightweight discriminative verification judge (`jaredpalmer/kev-0.8b`) and deterministic heuristic fallbacks:

```mermaid
flowchart TD
    RAW["Raw Archival Text<br/>(Voyage logs, colonial dispatches, casualty records)"] --> LLM["1. Generative Extraction Engine<br/>(OpenAI-Compatible LLM Endpoint)<br/>• Resolves narrative ship descriptions<br/>• Extracts structured JSON attributes<br/>• Optional DoRA fine-tuning scaffold"]

    LLM --> JSON["Extracted Structured Record<br/>(mast_count, rig_type, draft, tonnage)"]

    RAW --> KEV["2. Kev System-One Quality Judge<br/>(jaredpalmer/kev-0.8b)<br/>• Non-autoregressive discriminative head (15–30 ms)<br/>• Lightweight (~1.6 GB FP16 / ~600 MB 4-bit)"]
    JSON --> KEV

    KEV --> VERDICT{"Judge Decisions:<br/>• Noul: Grounding / hallucination check<br/>• Choice: Credibility Tier [1, 2, 3]<br/>• Score: Extraction confidence"}

    VERDICT -- "High Confidence (>= 0.85)" --> ENGINE["Pass to Simulation Engine"]
    VERDICT -- "Uncertain" --> REVIEW["Flag for Manual Review"]
```

---

## 2. Kev / Jev System-One Decision Protocol (`judge.py`)

**Kev** (open-source on Hugging Face) and **Jev** (TypeSafe AI) provide non-autoregressive discriminative classification over extracted records:
* **`Noul` (Boolean)**: Checks whether extracted numeric attributes (tonnage, mast count, coordinates) are grounded in the source text.
* **`Choice`**: Assigns archival provenance to credibility tiers with calibrated probability distributions.
* **Offline Heuristic Fallback**: When no remote endpoint is configured, deterministic keyword and numeric-grounding rules execute locally.

---

## 3. Epistemic Uncertainty Prior Calibration (`epistemic.py`)

Historical accounts vary widely in positional accuracy. The epistemic calibrator maps provenance tier to the initial spatial covariance $\mathbf{\Sigma}_0$ and temporal variance $\sigma_t^2$ used to seed Monte Carlo particle swarms:

| Credibility Tier | Provenance Type | Spatial Radius ($1\sigma$) | Temporal Uncertainty ($1\sigma$) | Rationale |
| :--- | :--- | :--- | :--- | :--- |
| **Tier 1** | Eyewitness Captain's Journal | $2.0\text{ nmi}$ ($\approx 3.7\text{ km}$) | $1.0\text{ hr}$ | Direct observation of loss location |
| **Tier 2** | Escort Convoy Sighting | $8.0\text{ nmi}$ ($\approx 14.8\text{ km}$) | $6.0\text{ hrs}$ | Sighted by companion ship before separation |
| **Tier 3** | Retrospective Colonial Inquest | $30.0\text{ nmi}$ ($\approx 55.6\text{ km}$) | $48.0\text{ hrs}$ | Third-party account recorded after the event |

---

## 4. Endpoint Configuration & Adapter Scaffold

Extraction clients (`parser.py`, `judge.py`) target OpenAI-compatible HTTP endpoints (`/v1/chat/completions` and `/v1/systemone`) configured via `LLM_HOST_URL` in `.env` (for example `http://localhost:8080/v1` for `llama-server`, `http://localhost:8000/v1` for `vLLM`, or `http://localhost:11434/v1` for `Ollama`).

[`train_domain_model.py`](train_domain_model.py) provides instruction formatting and a **DoRA (Weight-Decomposed Low-Rank Adaptation)** PEFT configuration for supervised fine-tuning on structured historical casualty records.
