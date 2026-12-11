#!/usr/bin/env python3
"""CLI for Zero-LKP port-to-port voyage-intercept search, blinded benchmarks, and interactive HTML atlas."""

import argparse
import json
from pathlib import Path
import sys
from typing import Dict

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.profiles.presets import get_vessel_profile
from src.voyage.benchmarks import BLINDED_VOYAGE_BENCHMARKS, UNFOUND_VOYAGE_MYSTERIES
from src.voyage.routing import VoyageSpec
from src.voyage.search import VoyageInterceptEngine, VoyageSearchResult
from src.voyage.viewer import render_voyage_map_html


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Run Zero-LKP port-to-port voyage-intercept search (origin + departure date + destination only)."
    )
    p.add_argument("--blind-benchmarks", action="store_true", help="Run the 6 blinded found-wreck validation cases (LKP hidden).")
    p.add_argument("--mysteries", action="store_true", help="Run unfound port-to-port mystery targets (Cyclops, Atalanta, corsair/pirate).")
    p.add_argument("--vessel-name", type=str, default=None, help="Custom vessel name.")
    p.add_argument("--year", type=int, default=None, help="Departure year.")
    p.add_argument("--departure", type=str, default=None, help="Departure ISO date/time (YYYY-MM-DD or YYYY-MM-DD HH:MM).")
    p.add_argument("--origin-name", type=str, default="Departure Port")
    p.add_argument("--origin-lat", type=float, default=None)
    p.add_argument("--origin-lon", type=float, default=None)
    p.add_argument("--dest-name", type=str, default="Destination Port")
    p.add_argument("--dest-lat", type=float, default=None)
    p.add_argument("--dest-lon", type=float, default=None)
    p.add_argument("--preset", type=str, default="spanish_galleon", help="Vessel preset name (src/profiles/presets.py).")
    p.add_argument("--speed-knots", type=float, default=None, help="Optional nominal cruising speed in knots.")
    p.add_argument("--no-debris", action="store_true", help="Apply negative-evidence floating-debris filter.")
    p.add_argument("--tracks", type=int, default=120, help="Virtual passage ensemble size (default: 120).")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--allow-network", action="store_true", help="Allow live ERA5/20CRv3 fetches for uncached dates.")
    p.add_argument("--out-dir", type=str, default="data/processed/voyage", help="Output directory for HTML atlas and JSON summary.")
    return p.parse_args()


def main() -> int:
    args = _parse_args()
    specs: Dict[str, VoyageSpec] = {}

    if args.blind_benchmarks:
        specs.update(BLINDED_VOYAGE_BENCHMARKS)
    if args.mysteries:
        specs.update(UNFOUND_VOYAGE_MYSTERIES)
    if args.origin_lat is not None and args.origin_lon is not None and args.dest_lat is not None and args.dest_lon is not None:
        dep = args.departure or f"{args.year or 1718}-09-10 12:00"
        yr = args.year or int(dep[:4])
        prof = get_vessel_profile(args.preset)
        cid = (args.vessel_name or "custom_voyage").lower().replace(" ", "_")
        specs[cid] = VoyageSpec(
            case_id=cid,
            vessel_name=args.vessel_name or "Custom Voyage",
            year=yr,
            departure_iso=dep,
            origin_name=args.origin_name,
            origin_lat=args.origin_lat,
            origin_lon=args.origin_lon,
            destination_name=args.dest_name,
            destination_lat=args.dest_lat,
            destination_lon=args.dest_lon,
            profile=prof,
            cruising_speed_knots=args.speed_knots,
            no_debris_found=args.no_debris,
            is_missing_target=True,
        )

    if not specs:
        print("Specify --blind-benchmarks, --mysteries, or custom --origin-lat/--origin-lon/--dest-lat/--dest-lon.", file=sys.stderr)
        return 1

    engine = VoyageInterceptEngine(
        num_tracks=args.tracks,
        allow_reanalysis_network=args.allow_network,
    )
    results: Dict[str, VoyageSearchResult] = {}
    rows = []

    for key, spec in specs.items():
        res = engine.run_voyage(spec, rng_seed=args.seed)
        results[key] = res
        row = res.summary_row()
        rows.append(row)
        gt_txt = ""
        if row["err_km"] is not None:
            gt_txt = f" | err={row['err_km']:.1f} km (50%={row['in_50']}, 80%={row['in_80']}, 95%={row['in_95']})"
        print(
            f"[{key:28s}] MAP=({row['map_lat']:7.3f}, {row['map_lon']:8.3f}) "
            f"| 95%={row['area_95_km2']:8.1f} km² | SAR={row['sar_pct']:5.1f}% "
            f"| w(S/R/St)=({row['w_storm']:.2f}/{row['w_reef']:.2f}/{row['w_structural']:.2f}) "
            f"| peakW={row['max_wind_ms']:4.1f} m/s{gt_txt}"
        )

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = (
        "voyage_full_atlas"
        if (args.blind_benchmarks and args.mysteries)
        else ("blinded_benchmarks" if args.blind_benchmarks else ("unfound_mysteries" if args.mysteries else "custom_voyage"))
    )
    html_path = render_voyage_map_html(
        results,
        out_dir / f"{tag}.html",
        title="Stochastic Marine Drift — Zero-LKP Voyage Search Atlas",
    )
    sum_path = out_dir / f"{tag}_summary.json"
    sum_path.write_text(json.dumps(rows, indent=2), encoding="utf-8")

    gt_rows = [r for r in rows if r["in_95"] is not None]
    if gt_rows:
        n_gt = len(gt_rows)
        p95 = sum(1 for r in gt_rows if r["in_95"]) / n_gt * 100.0
        p80 = sum(1 for r in gt_rows if r["in_80"]) / n_gt * 100.0
        p50 = sum(1 for r in gt_rows if r["in_50"]) / n_gt * 100.0
        mean_sar = sum(r["sar_pct"] for r in gt_rows) / n_gt
        mean_err = sum(r["err_km"] for r in gt_rows) / n_gt
        print(
            f"\n=== Blinded Zero-LKP Summary (N={n_gt}) ===\n"
            f"  P95={p95:.1f}% | P80={p80:.1f}% | P50={p50:.1f}% | Mean SAR={mean_sar:.1f}% | Mean Err={mean_err:.1f} km"
        )

    print(f"[out] Interactive Leaflet voyage atlas -> {html_path}")
    print(f"[out] JSON summary -> {sum_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
