"""Unit tests for YAML case dossiers, archival intake, true HPD contours, and HTML map viewer."""

from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from src.ingest.archival_intake import draft_dossier_from_name, draft_dossier_from_text
from src.ingest.dossier import discover_dossiers, load_dossier, save_dossier
from src.models.bidirectional_search import extract_hpd_contour_polygons
from src.models.validation import HistoricalBenchmarkRunner
from src.utils.map_viewer import render_search_map_html, serialize_case_for_map


REPO_ROOT = Path(__file__).resolve().parents[1]


def test_all_curated_yaml_dossiers_validate_and_roundtrip(tmp_path: Path):
    """Every YAML dossier under cases/ must validate, convert to target, and roundtrip losslessly."""
    missing_yamls = discover_dossiers(REPO_ROOT / "cases" / "missing")
    bench_yamls = discover_dossiers(REPO_ROOT / "cases" / "benchmarks")
    assert len(missing_yamls) >= 6
    assert len(bench_yamls) >= 2

    for yp in missing_yamls + bench_yamls:
        dossier = load_dossier(yp)
        target = dossier.to_historical_wreck_target()
        assert target.name == dossier.vessel_name
        assert target.profile.above_water_windage_area_m2 > 0.0
        assert target.profile.below_water_lateral_area_m2 > 0.0

        saved = save_dossier(dossier, tmp_path / f"{dossier.case_id}.yaml")
        reloaded = load_dossier(saved)
        assert reloaded.case_id == dossier.case_id
        assert reloaded.lkp.lat == dossier.lkp.lat
        assert reloaded.lkp.lon == dossier.lkp.lon


def test_draft_dossier_from_text_deterministic():
    """Deterministic text intake extracts vessel name, dimensions, coordinates, and NOAA env."""
    sample_text = (
        "HMS Example was a 140 ft long, 650 tons three-masted wooden frigate with a 15 ft draft "
        "lost in a severe hurricane on September 12, 1782 near 24.45 N, 81.60 W in the Florida Straits."
    )
    dossier = draft_dossier_from_text(sample_text, source_ref="unit_test_text", use_llm=False)
    assert dossier.vessel_name == "HMS Example"
    assert dossier.year == 1782
    assert abs(dossier.lkp.lat - 24.45) < 1e-3
    assert abs(dossier.lkp.lon - (-81.60)) < 1e-3
    assert dossier.vessel.is_modern is False
    assert dossier.vessel.mast_count == 3
    assert abs(dossier.vessel.length_m - 42.7) < 0.5
    assert abs(dossier.vessel.draft_m - 4.57) < 0.1


@pytest.mark.skipif(
    not (REPO_ROOT / "data/processed/clean_shipwrecks.csv").exists(),
    reason="Cleaned corpus CSV not present",
)
def test_draft_dossier_from_name_corpus():
    """Corpus lookup drafts a ready-to-run dossier for known archival vessels."""
    dossier = draft_dossier_from_name("HMS Atalanta", allow_reanalysis_network=False)
    assert "Atalanta" in dossier.vessel_name
    assert dossier.lkp.lat != 0.0
    assert dossier.vessel.windage_ratio if hasattr(dossier.vessel, "windage_ratio") else dossier.vessel.length_m > 10.0
    target = dossier.to_historical_wreck_target()
    assert target.profile.windage_ratio > 0.5


def test_extract_hpd_contour_polygons_non_rectangular():
    """True contourpy HPD extraction produces closed non-rectangular polygons and preserves interior holes."""
    lats = np.linspace(24.0, 25.0, 41)
    lons = np.linspace(-83.0, -82.0, 41)
    LON, LAT = np.meshgrid(lons, lats)
    density = np.exp(-((LAT - 24.5) ** 2 / 0.02 + (LON + 82.5) ** 2 / 0.02))
    norm = density / density.sum()
    polys = extract_hpd_contour_polygons(lons, lats, density, threshold=float(norm.max()) * 0.25)
    assert len(polys) >= 1
    exterior_ring = polys[0][0]
    assert len(exterior_ring) > 10  # Smooth curved polygon, not a 5-point rectangle
    assert exterior_ring[0] == exterior_ring[-1]

    # Annular (ring-shaped) density must extract [exterior_ring, hole_ring]
    r2 = (LAT - 24.5) ** 2 + (LON + 82.5) ** 2
    annular = np.exp(-((np.sqrt(r2) - 0.22) ** 2) / 0.004)
    ann_norm = annular / annular.sum()
    ann_polys = extract_hpd_contour_polygons(lons, lats, annular, threshold=float(ann_norm.max()) * 0.45)
    assert len(ann_polys) >= 1
    assert len(ann_polys[0]) >= 2  # Exterior ring + interior hole ring


def test_map_viewer_and_cli_smoke(tmp_path: Path):
    """End-to-end dossier search renders valid standalone Leaflet HTML and GeoJSON via CLI."""
    dossier = load_dossier(REPO_ROOT / "cases" / "benchmarks" / "atocha_1622.yaml")
    runner = HistoricalBenchmarkRunner(
        num_particles=25,
        use_real_etopo=False,
        use_real_ibtracs=False,
        use_real_currents=False,
        use_survival_model=False,
        run_pinn_check=False,
    )
    res = runner.run_case(dossier.to_historical_wreck_target(), rng_seed=7)

    payload = serialize_case_for_map(dossier.case_id, res)
    assert payload["case_key"] == "atocha_1622"
    assert "95" in payload["contours"]
    assert payload["ground_truth"] is not None

    out_html = tmp_path / "test_atlas.html"
    render_search_map_html({dossier.case_id: res}, out_html, title="Test Atlas")
    html_text = out_html.read_text(encoding="utf-8")
    assert "leaflet" in html_text.lower()
    assert "Nuestra Senora de Atocha" in html_text
    assert "HPD Search Contours" in html_text
    assert "fmtCoord" in html_text
    assert "sailing_damaged" in html_text

    # CLI smoke test (offline drafting — instant)
    out_yaml = tmp_path / "draft.yaml"
    txt_file = tmp_path / "note.txt"
    txt_file.write_text("SS Test Ship, 300 ft steel freighter, 4000 tons, lost 1942 near 25.10 N, 80.05 W.", encoding="utf-8")
    proc = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts/run_search.py"),
            "--offline",
            "--draft-text",
            str(txt_file),
            "--save-dossier",
            str(out_yaml),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert out_yaml.exists()
    assert "Saved auditable case dossier" in proc.stdout
