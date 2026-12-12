"""Tests for ~10m NOAA CUDEM tiles, coral reef crests, AGI colonial intake, per-case folders, and the web explorer."""

from pathlib import Path

from src.ingest.archival_intake import draft_dossier_from_name
from src.ingest.dossier import discover_dossiers, load_dossier
from src.models.bidirectional_search import get_cached_etopo_grid
from src.models.validation import ATOCHA_1622, HistoricalBenchmarkRunner
from src.modules.coastal_bathymetry import CompositeBathymetricGrid
from src.modules.data_loaders import REPO_ROOT
from src.modules.reef_crests import load_reef_crest_mask
from src.utils.web_explorer import render_web_explorer_html


def test_cudem_10m_priority_and_coral_reef_crest_mask() -> None:
    """1/3-arc-second (~10 m) CUDEM tiles must take priority over 3s (~90 m) CRM tiles, alongside S-57 reef crests."""
    grid = get_cached_etopo_grid()
    assert isinstance(grid, CompositeBathymetricGrid)

    # Fort Pierce / Urca de Lima falls inside both treasure_coast_stuart (3s) and cudem_urca_fort_pierce_10m (1/3s)
    mtile = grid.matching_tile(27.51, -80.29)
    assert mtile is not None
    assert mtile.tile_id == "cudem_urca_fort_pierce_10m"
    assert mtile.resolution_tag == "noaa_cudem_10m"

    reef_mask = load_reef_crest_mask()
    assert reef_mask is not None
    assert reef_mask.count >= 500


def test_agi_colonial_registry_dossier_drafting() -> None:
    """draft_dossier_from_name must resolve vessels from public Archivo General de Indias summaries offline."""
    dossier = draft_dossier_from_name("Nuestra Senora del Juncal", allow_reanalysis_network=False)
    assert dossier.year == 1631
    assert dossier.is_missing_target is True
    assert dossier.vessel.cargo_density_class == "dense_bullion_ore"
    assert any("AGI" in s for s in dossier.sources)


def test_per_case_missing_wreck_folders_and_legacy_path_resolution() -> None:
    """All 12 missing wrecks must reside in self-contained folders while legacy .yaml paths still resolve."""
    missing_root = REPO_ROOT / "cases" / "missing"
    discovered = discover_dossiers(missing_root)
    assert len(discovered) == 12

    for dp in discovered:
        assert dp.name == "dossier.yaml"
        case_dir = dp.parent
        assert (case_dir / "README.md").exists()
        assert (case_dir / "search_contours.png").exists()
        assert (case_dir / "search_map.html").exists()

        # Verify folder path, explicit dossier.yaml path, and legacy <case_id>.yaml path all load identically
        d_file = load_dossier(dp)
        d_dir = load_dossier(case_dir)
        d_legacy = load_dossier(missing_root / f"{case_dir.name}.yaml")
        assert d_file.case_id == d_dir.case_id == d_legacy.case_id


def test_web_explorer_generation_and_storm_timeline(tmp_path: Path) -> None:
    """render_web_explorer_html must embed storm timeline frames, drift trajectories, and posterior grid."""
    runner = HistoricalBenchmarkRunner(
        num_particles=24,
        dt_seconds=600.0,
        run_pinn_check=False,
    )
    res = runner.run_case(ATOCHA_1622, rng_seed=42)
    out_html = render_web_explorer_html(
        cases={"atocha": res},
        out_html_path=tmp_path / "explorer.html",
        forensic_map={"atocha": {"why_here": "Marquesas test narrative."}},
        git_revision="testrev",
    )
    txt = out_html.read_text(encoding="utf-8")
    assert "Storm &amp; Drift Timeline Replay" in txt
    assert "Interactive Negative-Survey Simulator" in txt
    assert "Marquesas test narrative." in txt
    assert "storm_frames" in txt

    # Also verify canonical docs/explorer/index.html bundle exists
    prod_explorer = REPO_ROOT / "docs" / "explorer" / "index.html"
    assert prod_explorer.exists()
    assert prod_explorer.stat().st_size > 50_000
