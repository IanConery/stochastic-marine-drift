#!/usr/bin/env python3
"""Reproduce observational datasets and derived artifacts from public sources.

Runs the full public data ingestion and processing pipeline in dependency order:
  1. NOAA ETOPO1 bathymetry, IBTrACS North Atlantic cyclone tracks & AOML monthly surface currents
  2. External shipwreck registries (NOAA AWOIS, NOAA ENC Direct, Wikidata, OpenStreetMap)
  3. NOAA AOML Global Drifter Program (GDP) 6-hourly trajectories -> 24h drift legs
  4. Multi-source shipwreck catalog merge, NOAA enrichment, and monthly IBTrACS time series
  5. Optional: supervised survival/GNN retraining (--with-retrain) and notebook execution (--with-notebooks)

Existing cached raw files are reused unless --force is specified. If the raw LLM-extracted
Wikipedia corpus (data/processed/cleaned_shipwrecks.jsonl, 787 records) is present,
merge_multi_source_wrecks.py deduplicates and enriches it into data/processed/clean_shipwrecks.jsonl
and data/processed/clean_shipwrecks.csv (783 records) alongside the four public registries.
"""

import argparse
from pathlib import Path
import subprocess
import sys
from typing import List

REPO_ROOT = Path(__file__).resolve().parent.parent

ENV_FILES = (
    Path("data/raw/environmental/caribbean_etopo1.nc"),
    Path("data/raw/environmental/caribbean_etopo2022_30s.nc"),
    Path("data/raw/environmental/ibtracs.NA.list.v04r01.csv"),
    Path("data/raw/environmental/caribbean_currents_monthly.nc"),
    Path("data/raw/environmental/caribbean_hycom_3d_currents.nc"),
    Path("data/raw/environmental/caribbean_coastline_10m.geojson"),
    Path("data/raw/environmental/coastal_crm_3s_tiles.npz"),
    Path("data/raw/environmental/caribbean_reef_crests.geojson"),
    Path("data/raw/environmental/icoads_caribbean_1800_1939.npz"),
)
EXTERNAL_FILES = (
    Path("data/raw/external/noaa_awois_caribbean.json"),
    Path("data/raw/external/noaa_enc_wrecks_caribbean.json"),
    Path("data/raw/external/wikidata_caribbean_shipwrecks.json"),
    Path("data/raw/external/osm_wrecks_caribbean.json"),
    Path("data/raw/external/agi_colonial_shipwrecks.json"),
    Path("data/raw/external/uboat_boem_paired_wrecks.json"),
    Path("data/raw/external/boem_deepwater_rov_wrecks.json"),
)
GDP_RAW_FILE = Path("data/raw/environmental/noaa_gdp_caribbean_drifters.csv")
WIKI_CLEANED_FILE = Path("data/processed/cleaned_shipwrecks.jsonl")


def build_pipeline_commands(
    python_exe: str = sys.executable,
    root: Path = REPO_ROOT,
    force: bool = False,
    skip_drifters: bool = False,
    with_retrain: bool = False,
    with_notebooks: bool = False,
) -> List[tuple[str, List[str]]]:
    """Assemble ordered pipeline steps based on cached local files and CLI options."""
    commands: List[tuple[str, List[str]]] = []

    # 1. NOAA ETOPO1 + IBTrACS + 3-arc-second CRM coastal tiles
    env_cmd = [python_exe, "scripts/fetch_environmental_data.py"]
    if force:
        env_cmd.append("--force")
    commands.append(("Fetch & verify NOAA ETOPO, IBTrACS, and AOML surface currents", env_cmd))

    crm_path = root / "data/raw/environmental/coastal_crm_3s_tiles.npz"
    if force or not crm_path.exists():
        commands.append((
            "Fetch ~10 m NOAA CUDEM and ~90 m NOAA CRM coastal reef/shelf tiles",
            [python_exe, "scripts/fetch_coastal_crm.py"],
        ))

    reef_path = root / "data/raw/environmental/caribbean_reef_crests.geojson"
    if force or not reef_path.exists():
        commands.append((
            "Fetch public NOAA ENC S-57 and Natural Earth 10m coral reef-crest polygons",
            [python_exe, "scripts/fetch_reef_crests.py"],
        ))

    icoads_path = root / "data/raw/environmental/icoads_caribbean_1800_1939.npz"
    if force or not icoads_path.exists():
        commands.append((
            "Fetch 1800-1939 NOAA ICOADS shipboard weather logs & warm ERA5-Wave swell caches",
            [python_exe, "scripts/fetch_icoads_and_waves.py"],
        ))

    # 2. External public shipwreck registries
    has_wiki = (root / WIKI_CLEANED_FILE).exists()
    missing_external = [p for p in EXTERNAL_FILES if not (root / p).exists()]
    if force or missing_external or (has_wiki and not (root / "data/raw/external/wikidata_wiki_backfill.json").exists()):
        sources = ["awois", "enc", "wikidata", "osm"]
        if has_wiki:
            sources.append("wikidata_backfill")
        commands.append((
            "Fetch external shipwreck registries (NOAA AWOIS, NOAA ENC, Wikidata, OSM)",
            [python_exe, "scripts/fetch_external_wrecks.py", "--sources", *sources],
        ))

    # 3. NOAA GDP drifters -> causal 24h drift pairs
    if not skip_drifters:
        gdp_cmd = [python_exe, "scripts/fetch_noaa_gdp_drifters.py"]
        if (root / GDP_RAW_FILE).exists() and not force:
            gdp_cmd.append("--skip-download")
        commands.append(("Build NOAA GDP 24-hour ocean drift pairs", gdp_cmd))

    # 4. Multi-source shipwreck merge + ETOPO1/IBTrACS enrichment + monthly cyclone series
    commands.append((
        "Merge multi-source shipwreck catalog & build monthly IBTrACS series",
        [python_exe, "scripts/merge_multi_source_wrecks.py"],
    ))

    # 5. Optional supervised retraining (requires enriched clean_shipwrecks.jsonl cohort)
    if with_retrain:
        commands.append((
            "Retrain foundering survival model and Convoy GAT",
            [python_exe, "-m", "src.models.retrain_pipeline"],
        ))

    # 6. Optional notebook rebuild & execution
    if with_notebooks:
        commands.append((
            "Generate analysis notebooks",
            [python_exe, "scripts/build_notebooks.py"],
        ))
        commands.append((
            "Execute analysis notebooks",
            [
                python_exe,
                "-m",
                "jupyter",
                "nbconvert",
                "--to",
                "notebook",
                "--execute",
                "--inplace",
                "--ExecutePreprocessor.timeout=600",
                "notebooks/01_shipwreck_catalog_eda.ipynb",
                "notebooks/02_spatial_corridors_and_regimes.ipynb",
                "notebooks/03_cyclone_climatology_forecasting.ipynb",
                "notebooks/04_drift_and_bathymetry_residual_models.ipynb",
                "notebooks/05_historical_bidirectional_search.ipynb",
                "notebooks/06_scenario_weighting_and_fate_classification.ipynb",
            ],
        ))

    return commands


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Reproduce public NOAA, Wikidata, and OpenStreetMap datasets for Stochastic Marine Drift."
    )
    parser.add_argument("--force", action="store_true", help="Re-download raw data even if cached locally.")
    parser.add_argument("--skip-drifters", action="store_true", help="Skip NOAA GDP drifter download and pairing.")
    parser.add_argument(
        "--with-retrain",
        action="store_true",
        help="Also retrain foundering survival and Convoy GNN models (requires clean_shipwrecks.jsonl).",
    )
    parser.add_argument(
        "--with-notebooks",
        action="store_true",
        help="Also rebuild and execute all six notebooks under notebooks/.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print planned commands without executing them.",
    )
    args = parser.parse_args(argv)

    commands = build_pipeline_commands(
        python_exe=sys.executable,
        root=REPO_ROOT,
        force=args.force,
        skip_drifters=args.skip_drifters,
        with_retrain=args.with_retrain,
        with_notebooks=args.with_notebooks,
    )

    if not (REPO_ROOT / WIKI_CLEANED_FILE).exists():
        print(
            f"Note: {WIKI_CLEANED_FILE} not found. Reproducing the 4-source public catalog "
            "(NOAA AWOIS, NOAA ENC, Wikidata, OSM) and NOAA environmental layers."
        )

    for idx, (label, cmd) in enumerate(commands, start=1):
        print(f"\n[{idx}/{len(commands)}] {label}")
        print("  $", " ".join(cmd))
        if not args.dry_run:
            subprocess.run(cmd, cwd=REPO_ROOT, check=True)

    print("\nData reproduction complete." if not args.dry_run else "\nDry run complete.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
