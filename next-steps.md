# Next Steps & Remediation Roadmap

This roadmap tracks remediation of the codebase audit (baseline commit `7ac576e`) across four phases. Items marked `[x]` are implemented and verified; remaining `[ ]` items correspond to optional external high-resolution / restricted-archive data ingests.

---

## Phase 1 — Physics Bug Fixes, Cleanup & Scientific Honesty (Completed)

### 1.1 Core Physics Fixes
- [x] **Stokes drift (`src/modules/stokes.py`, `src/models/forward_drift.py`)**: Removed the extra `/ 2.0` denominator (`U_s(0) = pi^3 * Hs^2 / (g * Tp^3)`) and aligned non-cyclone wave direction with local wind when wave direction is omitted.
- [x] **Ocean currents & Ekman separation (`src/modules/current.py`, `src/models/forward_drift.py`, `src/models/backtrack.py`)**: Added ascending axis validation, $\cos(\text{lat})$-scaled KDTree lookups, $C^0$-continuous coastal attenuation eliminating the 33× partial-NaN boundary jump, `compute_anomalous_ekman_velocity()` to prevent trade-wind Ekman double-counting on AOML 15 m drifter grids, and speed-scaled mesoscale eddy std (`sample_eddy_std`).
- [x] **Forward / backward symmetry & numerical accuracy (`src/models/forward_drift.py`, `src/models/backtrack.py`, `src/models/post_depositional.py`)**:
  - Added coastline/land blocking to `ReverseLagrangianBacktracker` (blocking marine transit across islands while allowing beach recoveries to step seaward).
  - Made 3D underwater hydrodynamic glide symmetric between `ForwardDriftSimulator` and `ReverseLagrangianBacktracker`.
  - Fixed Weibull `turbulence_intensity` scaling (`src/modules/wind.py`) and added Ornstein-Uhlenbeck (`step_ou_process`) correlated synoptic wind and current anomalies.
  - Upgraded surface stepping to RK2 midpoint integration with sub-step reef-crossing checks.
  - Wired full 1851–2026 IBTrACS chronology (`extract_site_storm_chronology`) into `PostDepositionalDispersalModel` (`src/models/validation.py`).

### 1.2 Prune / Fix Circular, Disconnected & Leaking ML Components
- [x] **`DriftResidualCorrector` (`src/models/drift_residual.py`, `src/models/bidirectional_search.py`)**: Disabled pelagic NOAA GDP Ridge correction by default on coastal shipwrecks (`use_drift_residual=False`); retained NOAA GDP drifters as an independent buoy-grouped physics validation benchmark.
- [x] **PINN-ODE & Convoy GNN (`src/models/bidirectional_search.py`, `src/models/convoy_gnn.py`, `data/networks/caribbean_convoy_routes.geojson`)**: Fixed the `[u_stokes, v_stokes]` vs. `[Hs, Tp]` slot bug in `run_pinn_ode_reverse_check`, fixed true geometric `_polyline_midpoint()`, removed duplicate `None` validation scene and train/test wreck leakage, and rerouted all 25 sea-lane corridors offshore (0/25 overland crossings on ETOPO1).
- [x] **Notebook-only leakage (`src/models/hybrid_pipeline.py`, `src/models/classifiers.py`)**: Removed post-survey `noaa_wreck_category` (`CATWRK`) from sounded-depth features and switched CV to $1^\circ \times 1^\circ$ spatial-block `GroupKFold`; selected Top-3 scenario rankers strictly via inner training OOF drift error; removed non-existent columns (`hull_material`, `propulsion_type`) and raw `wreck_lat`/`wreck_lon` memorization from the NOAA hazard classifier.
- [x] **Retraining pipeline (`src/models/retrain_pipeline.py`)**: Fixed inverted `wave_steepness` (`tp = 4.4 * hs^0.42`), initialized fresh `ConvoyCohesionEvaluator(weights_path=None)`, and wired `InverseBacktrackModel` training.

### 1.3 Data Hygiene & Test Suite Fixes
- [x] Fixed `build_monthly_storm_timeseries` (`src/modules/data_loaders.py`) to compute WMO 6-hourly `TS`/`SS` ACE (eliminating 2.08× inflation) and stop at the last observed month (`2,110` rows, `1851-01..2026-10`).
- [x] Fixed `classify_caribbean_subbasin` (`src/modules/multi_source.py`) for Veracruz/Campeche, Eastern Cuba, and Open Atlantic; unified `"grounding"` → `"reef_navigation"`.
- [x] Cleaned `clean_shipwrecks.csv` outliers (`2010 Port Arthur oil spill`, inland Dominica `HMS Berbice (1793)`, post-backfill identical `lkp == wreck` on `SS Pennsylvania Sun`), yielding `783` Wikipedia vessels (`642` NOAA-enriched) and `5,640` multi-source wrecks.
- [x] Migrated helpers out of `scripts/build_clean_dataset.py` into `src/modules/multi_source.py`; moved intermediate LLM checkpoints into gitignored `data/interim/`.
- [x] Fixed `tests/test_convoy_gnn.py` to write to `tmp_path`, added `@pytest.mark.skipif` guards on local-file tests, fixed `tests/test_roadstead_network.py` to test genuine base expansion and zero overland crossings, and added analytical magnitude / continuity / land-blocking tests in `tests/test_physics.py`.

---

## Phase 2 — Time-Evolving Oceanography, High-Res Bathymetry & Real Paired Wreck Data

### 2.1 Spatio-Temporal Forcing & High-Resolution Grids
- [x] **Moving IBTrACS storm tracks (`src/modules/extreme_event.py`, `src/modules/data_loaders.py`, `src/models/bidirectional_search.py`)**: Added time-evolving `StormTrack` linearly interpolating 3h/6h IBTrACS eye positions, intensities, wind radii, and finite-difference translation velocity `(u_trans, v_trans)`, with strict ±2-day date matching when `loss_date_iso` is supplied.
- [x] **Higher-resolution bathymetry (`scripts/fetch_environmental_data.py`, `src/modules/data_loaders.py`)**: Downloaded and integrated NOAA NCEI **ETOPO 2022 30-arc-second** (`3,360 × 5,400`, ~925 m) via `resolve_best_bathymetry_path()`, reducing charted wrecks falling on dry grid pixels from `859` (15.2%) to `700` (12.4%).
- [x] **Harmonic tides (`src/modules/tides.py`)**: Implemented 4-constituent ($M_2, S_2, K_1, O_1$) Caribbean/W-Atlantic tidal elevation and depth-scaled shelf tidal currents coupled into keel clearance and surface drift.
- [ ] *Optional future external data upgrades (multi-GB / credentialed sources)*: GEBCO 2024 15s (~450 m), NOAA CUDEM (3–90 m), Allen Coral Atlas reef-crest polygons, HYCOM / Copernicus CMEMS GLORYS12V1 3D multi-depth currents, ERA5 / NOAA 20CRv3 wind & spectral Stokes reanalysis, and FES2014 / TPXO9 regional harmonic atlases.

### 2.2 Paired Found-Wreck Supervision & Non-US Archives
- [x] **Paired `(Sinking/LKP ↔ Resting Place)` dataset (`data/paired_found_wrecks.json`)**: Assembled 25 provenance-cited Caribbean & Western Atlantic found wrecks (`14 SPS` pairs from primary NOAA AWOIS hydrographic surveys and BOEM ROV *U-166* + `11 LKP` pairs across 20th-century steel ships and 1622–1867 sailing vessels), each with explicit universal hull dimensions and displacement mass.
- [ ] *Optional future non-US archive ingests*: UKHO Wreck Database, Spanish *Carrera de Indias* / Archivo General de Indias (PARES), BOEM Gulf archaeology catalogs, and ICOADS historical ship weather logs.

---

## Phase 3 — Trainable Inverse Backtracking Model & Closed-Loop Verification (Completed)

- [x] **Universal physical hull parameterization (`src/profiles/vessel_class.py`, `src/profiles/presets.py`)**: Added `length_m`, `beam_m`, `displacement_tonnes`, `superstructure_or_rig_height_m`, `rig_solidity`, computed windage areas ($A_{\text{above}}$, $A_{\text{below}}$), dimensionless windage ratio ($\sqrt{A_{\text{above}}/A_{\text{below}}}$), slenderness ($L/B$), and `profile_from_physical_dimensions()`.
- [x] **Trainable `InverseBacktrackModel` (`src/models/inverse_backtracker.py`)**: Trained on `data/paired_found_wrecks.json` (`k_windage = 0.0274`, `c_curr = 0.6354`, deflection `-4.47°`, SPS median offset `0.89 km`):
  - LKP Leave-One-Wreck-Out CV: `19.83 km` naive → **`11.32 km` mean / `9.75 km` median** (−42.9%).
  - Strict blind `modern_20c` → historical transfer (8 pre-1900 wrecks): `20.21 km` naive → **`9.79 km`** (−51.6%).
- [x] **Combined A + B + C operational search loop (`src/models/bidirectional_search.py`, `src/models/validation.py`)**: Fuses forward drift (`P_fwd`), closed-loop seafloor grid consistency (`P_check`), and land-blocked downstream backtracking (`P_bwd`) across all 10 historical benchmarks (`100% P95`, `100% P80`, `70% P50`, `88.2%` mean SAR, `4.84 km` mean centroid error — down from `6.99 km`).
- [x] **True non-rectangular HPD contour polygons (`extract_hpd_contour_polygons`)**: Extracted smooth 50% / 80% / 95% HPD GeoJSON polygons directly from the 2D posterior density grid via `contourpy`.

---

## Phase 4 — End-to-End Archival-to-Search Workflow & Interactive Map Viewer (Completed)

- [x] **Auditable YAML case dossiers (`cases/`)**: Added 6 curated missing-wreck dossiers (`cases/missing/`: *SS Marine Sulphur Queen*, *1715 Fleet Unfound Consort*, *USS Cyclops*, *USS Sea Hawk*, *HMS Atalanta*, *SS Sylvia L. Ossa*) and 2 ground-truth reference dossiers (`cases/benchmarks/`: *Atocha*, *SS El Faro*).
- [x] **Unified archival intake (`src/ingest/dossier.py`, `src/ingest/archival_intake.py`)**: Accepts a ship name (from `clean_shipwrecks.csv`), URL, or archival text file, extracts structured attributes via local OpenAI-compatible LLM (`src/config.py` unified to `localhost:8080/v1`) or deterministic regex/gazetteer fallback, auto-populates NOAA bathymetry and currents, and writes an auditable YAML dossier.
- [x] **End-to-end search CLI & standalone interactive Leaflet HTML map (`scripts/run_search.py`, `src/utils/map_viewer.py`)**: Exports true 50%/80%/95% HPD GeoJSON polygons and self-contained interactive Leaflet HTML search atlases (`data/processed/missing_wrecks_atlas.html`, `data/processed/benchmarks_atlas.html`) with basemap switcher, case selector, HPD polygons, LKP epistemic priors, downstream evidence pins, particle clouds, and post-depositional storm scatter overlays.
