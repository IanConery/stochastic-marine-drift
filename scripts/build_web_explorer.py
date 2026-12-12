#!/usr/bin/env python3
"""Build the zero-backend static interactive web explorer (`docs/explorer/index.html`)."""

from pathlib import Path
import sys
from typing import Dict

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.build_case_packages import CASE_FORENSIC_NARRATIVES, _git_short_rev
from src.models.validation import (
    EXPANDED_HISTORICAL_BENCHMARKS,
    MISSING_HISTORICAL_WRECKS,
    CaseBenchmarkResult,
    HistoricalBenchmarkRunner,
)
from src.utils.web_explorer import render_web_explorer_html


def main() -> int:
    git_rev = _git_short_rev()
    all_cases: Dict[str, CaseBenchmarkResult] = {}

    # 1. Run 6 unfound shipwreck targets first so they appear at the top of the explorer selector
    runner_miss = HistoricalBenchmarkRunner(num_particles=140, run_pinn_check=False)
    for key, tgt in MISSING_HISTORICAL_WRECKS.items():
        all_cases[key] = runner_miss.run_case(tgt, rng_seed=42)

    # 2. Run 10 withheld historical validation benchmarks
    runner_bench = HistoricalBenchmarkRunner(num_particles=80, run_pinn_check=False)
    for key, tgt in EXPANDED_HISTORICAL_BENCHMARKS.items():
        all_cases[key] = runner_bench.run_case(tgt, rng_seed=42)

    out_html = render_web_explorer_html(
        cases=all_cases,
        out_html_path=REPO_ROOT / "docs" / "explorer" / "index.html",
        forensic_map=CASE_FORENSIC_NARRATIVES,
        git_revision=git_rev,
    )
    sz_kb = out_html.stat().st_size / 1024.0
    print(f"Built zero-backend interactive web explorer ({len(all_cases)} cases) -> {out_html} ({sz_kb:.1f} KB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
