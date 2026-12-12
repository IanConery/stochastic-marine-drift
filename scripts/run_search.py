"""End-to-end archival-to-search CLI for YAML case dossiers, archival intake, and interactive HTML maps.

Examples:
  # Run a single case folder or YAML dossier and write both GeoJSON and an interactive Leaflet HTML map:
  python scripts/run_search.py cases/missing/marine_sulphur_queen_1963/dossier.yaml \
      --html data/processed/msq_search.html --geojson data/processed/msq_search.geojson

  # Run every missing-wreck YAML dossier in cases/missing/ into a single multi-wreck atlas:
  python scripts/run_search.py --all-missing \
      --html data/processed/missing_wrecks_atlas.html \
      --geojson data/processed/missing_wrecks_search_polygons.geojson

  # Draft an auditable YAML dossier from the cleaned corpus, a URL, or an archival text file:
  python scripts/run_search.py --draft-name "HMS Atalanta" --save-dossier cases/draft_atalanta.yaml
  python scripts/run_search.py --draft-url "https://en.wikipedia.org/wiki/USS_Sea_Hawk" --save-dossier cases/draft.yaml
"""

import argparse
import json
from pathlib import Path
import sys
from typing import Dict, List

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.ingest.archival_intake import (
    draft_dossier_from_name,
    draft_dossier_from_text,
    draft_dossier_from_url,
)
from src.ingest.dossier import WreckCaseDossier, discover_dossiers, load_dossier, save_dossier
from src.models.validation import CaseBenchmarkResult, HistoricalBenchmarkRunner
from src.utils.map_viewer import render_search_map_html


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Run bi-directional shipwreck localization from YAML dossiers or draft new dossiers."
    )
    p.add_argument(
        "dossiers",
        nargs="*",
        help="Path(s) to YAML case dossier files (e.g., cases/missing/marine_sulphur_queen_1963.yaml).",
    )
    p.add_argument(
        "--all-missing",
        action="store_true",
        help="Run all YAML dossiers in cases/missing/.",
    )
    p.add_argument(
        "--all-benchmarks",
        action="store_true",
        help="Run all YAML dossiers in cases/benchmarks/.",
    )
    p.add_argument("--draft-name", type=str, default=None, help="Draft YAML dossier from clean_shipwrecks.csv by vessel name.")
    p.add_argument("--draft-url", type=str, default=None, help="Draft YAML dossier from a Wikipedia or archival URL.")
    p.add_argument("--draft-text", type=str, default=None, help="Draft YAML dossier from a local archival text file.")
    p.add_argument("--use-llm", action="store_true", help="Use local OpenAI-compatible LLM during text/URL drafting.")
    p.add_argument("--offline", action="store_true", help="Disable live ERA5/20CRv3 reanalysis network calls during dossier drafting.")
    p.add_argument("--save-dossier", type=str, default=None, help="Output YAML path for a drafted dossier.")
    p.add_argument("--run", action="store_true", help="Also execute simulation immediately after drafting a dossier.")
    p.add_argument("--particles", type=int, default=80, help="Monte Carlo ensemble size per case (default: 80).")
    p.add_argument("--seed", type=int, default=42, help="Random seed (default: 42).")
    p.add_argument("--no-inverse-check", action="store_true", help="Disable paired-wreck inverse verification check.")
    p.add_argument("--no-tides", action="store_true", help="Disable harmonic tidal elevation and shelf current forcing.")
    p.add_argument(
        "--crew-psych",
        choices=("off", "on", "compare"),
        default=None,
        help="Experimental human & captain decision mode: off (baseline), on, or compare (2-pass seed-matched).",
    )
    p.add_argument("--html", type=str, default=None, help="Path to write standalone interactive Leaflet HTML map.")
    p.add_argument("--geojson", type=str, default=None, help="Path to write GeoJSON FeatureCollection of HPD contours.")
    p.add_argument("--summary-json", type=str, default=None, help="Path to write JSON summary report.")
    p.add_argument(
        "--out-dir",
        type=str,
        default=None,
        help="Optional directory to write standard atlas/GeoJSON/summary artifacts when --html/--geojson/--summary-json are omitted.",
    )
    p.add_argument("--title", type=str, default="Stochastic Marine Drift — Shipwreck Search Atlas")
    return p.parse_args()


def main() -> int:
    args = _parse_args()
    dossiers: List[WreckCaseDossier] = []

    # 1. Optional archival intake drafting mode
    allow_net = not args.offline
    drafted: WreckCaseDossier | None = None
    if args.draft_name:
        drafted = draft_dossier_from_name(args.draft_name, allow_reanalysis_network=allow_net)
    elif args.draft_url:
        drafted = draft_dossier_from_url(args.draft_url, use_llm=args.use_llm, allow_reanalysis_network=allow_net)
    elif args.draft_text:
        txt = Path(args.draft_text).read_text(encoding="utf-8")
        drafted = draft_dossier_from_text(
            txt,
            source_ref=args.draft_text,
            use_llm=args.use_llm,
            allow_reanalysis_network=allow_net,
        )

    if drafted is not None:
        if args.save_dossier:
            out_yaml = save_dossier(drafted, args.save_dossier)
            print(f"[draft] Saved auditable case dossier -> {out_yaml}")
        else:
            print(drafted.model_dump_json(indent=2, exclude_none=True))
        if args.run:
            dossiers.append(drafted)
        elif not args.dossiers and not args.all_missing and not args.all_benchmarks:
            print("[draft] Review/edit the YAML dossier, then pass it to scripts/run_search.py to run search.")
            return 0

    # 2. Collect YAML dossier paths (supports flat *.yaml, per-case folders, and <case_id>/dossier.yaml)
    yaml_paths: List[Path] = [Path(p) for p in args.dossiers]
    if args.all_missing:
        yaml_paths.extend(discover_dossiers(REPO_ROOT / "cases" / "missing"))
    if args.all_benchmarks:
        yaml_paths.extend(discover_dossiers(REPO_ROOT / "cases" / "benchmarks"))

    for yp in yaml_paths:
        dossiers.append(load_dossier(yp))

    if not dossiers:
        print("No case dossiers specified. Pass YAML path(s), --all-missing, or --draft-name/--draft-url.", file=sys.stderr)
        return 1

    # 3. Execute Bi-Directional Search Runner
    runner = HistoricalBenchmarkRunner(
        num_particles=args.particles,
        use_inverse_check=not args.no_inverse_check,
        enable_tides=not args.no_tides,
        crew_psychology_mode=args.crew_psych,
    )
    results: Dict[str, CaseBenchmarkResult] = {}
    for d in dossiers:
        target = d.to_historical_wreck_target()
        res = runner.run_case(target, rng_seed=args.seed, run_forensic_roundtrip=False)
        results[d.case_id] = res
        m = res.metrics
        bi = res.bidirectional
        inv_tag = bi.inverse_check_label if bi else "none"
        storm_tag = bi.storm_source if bi else "none"
        err_part = f" | err={m.centroid_error_km:.2f} km (95%={m.contained_in_95_pct})" if target.ground_truth_lat is not None else ""
        print(
            f"[{d.case_id}] MAP=({m.map_centroid_lat:.4f}, {m.map_centroid_lon:.4f}) "
            f"| 95% HPD={m.model_search_area_95_km2:.1f} km² | SAR={m.search_area_reduction_pct:.1f}% "
            f"| storm={storm_tag} | check={inv_tag}{err_part}"
        )
        if bi and bi.psychology_comparison:
            pc = bi.psychology_comparison
            d_err_str = f" | dErr={pc['err_delta_km']:+.2f} km" if pc.get("err_delta_km") is not None else ""
            print(
                f"  [crew-psych compare] MAP shift={pc['map_shift_km']:.2f} km "
                f"(off=({pc['off_map_lat']:.4f},{pc['off_map_lon']:.4f}) -> on=({pc['on_map_lat']:.4f},{pc['on_map_lon']:.4f})) "
                f"| grounded {pc['off_grounded_pct']}% -> {pc['on_grounded_pct']}%{d_err_str}"
            )

    # 4. Write outputs
    html_out = args.html
    geojson_out = args.geojson
    summary_out = args.summary_json
    if args.out_dir:
        od = Path(args.out_dir)
        prefix = "missing_wrecks" if args.all_missing else ("benchmarks" if args.all_benchmarks else "search")
        html_out = html_out or str(od / f"{prefix}_atlas.html")
        geojson_out = geojson_out or str(od / f"{prefix}_search_polygons.geojson")
        summary_out = summary_out or str(od / f"{prefix}_summary.json")

    if geojson_out:
        gj = runner.to_geojson(results)
        gj_path = Path(geojson_out)
        gj_path.parent.mkdir(parents=True, exist_ok=True)
        gj_path.write_text(json.dumps(gj, indent=2), encoding="utf-8")
        print(f"[out] GeoJSON ({len(gj['features'])} features) -> {gj_path}")

    if html_out:
        html_path = render_search_map_html(results, html_out, title=args.title)
        print(f"[out] Interactive Leaflet HTML map -> {html_path}")

    if summary_out:
        summary = runner.generate_suite_report(results)
        sum_path = Path(summary_out)
        sum_path.parent.mkdir(parents=True, exist_ok=True)
        sum_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"[out] JSON summary -> {sum_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
