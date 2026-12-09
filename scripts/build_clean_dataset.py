#!/usr/bin/env python3
"""Backward-compatible wrapper delegating dataset builds to `scripts/merge_multi_source_wrecks.py`.

All canonical nationality/era/partition helpers now live in `src.modules.multi_source`.
Running this script delegates to the full 5-source + maritime gazetteer + NOAA enrichment
pipeline so `data/processed/clean_shipwrecks.*` is never overwritten with a degraded schema.
"""

from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.merge_multi_source_wrecks import main as _merge_main
from src.modules.multi_source import (  # noqa: F401
    MAJOR_NATIONALITY_GROUPS,
    NATIONALITY_MAP,
    NON_VESSEL_TITLES as NON_VESSEL_EXCLUSIONS,
    assign_stratified_partitions,
    canonicalize_nationality,
    classify_era,
)


if __name__ == "__main__":
    print("Delegating to scripts/merge_multi_source_wrecks.py (canonical 5-source + gazetteer builder)...")
    sys.exit(_merge_main())
