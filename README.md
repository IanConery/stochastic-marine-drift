# Stochastic Marine Drift (SMD)

A bi-directional fluid dynamics and machine learning framework for reconstructing historical maritime drift trajectories and constraining shipwreck search areas in the Caribbean Basin and Western Atlantic.

The framework couples forward Monte Carlo Lagrangian particle tracking with paired-wreck inverse verification, reverse-time trajectory reconstruction, and residual machine learning. Environmental forcing mechanisms—atmospheric wind shear, surface currents, harmonic shelf tides, Stokes wave drift, time-evolving tropical cyclones, and deep-water currents—are decoupled into independent numerical solvers. Combining forward ensembles from a Last Known Position (LKP) with closed-loop inverse checking and reverse backtracking from independent downstream evidence produces calibrated 2D seafloor probability density maps, non-rectangular 50%/80%/95% Highest Posterior Density (HPD) search contours, 3D descent scatter footprints, and standalone interactive Leaflet search atlases.

<p align="center">
  <img src="docs/assets/herman_moll_1732_caribbean.jpg" alt="Herman Moll 1732 Map of the West Indies, Trade Winds, and Galleon Routes" width="100%"/>
  <br>
  <em>Historical Reference: Herman Moll (1732), "A Map of the West-Indies or the Islands of America in the North Sea... Explaining also ye Contrary Winds & Trade-Winds, and the Tracts made by the Gallions and Flota from Place to Place." Public Domain, Geographicus / Wikimedia Commons.</em>
</p>

---

## Geographic Scope & Generalization

Although calibrated on the Caribbean Basin, Gulf of Mexico, and Straits of Florida, the physical and statistical formulations are basin-independent.

### Governing Hydrodynamics
Lagrangian leeway drift, Stokes wave mass transport, anomalous surface Ekman deflection, harmonic shelf tides, 3D water-column descent, and bathymetric grounding constraints rely on general fluid-mechanics equations and can be applied to other basins by substituting regional inputs:
* **Bathymetry**: Replace the NOAA ETOPO 2022 / ETOPO1 / GEBCO regional elevation raster.
* **Oceanographic & Atmospheric Forcing**: Supply regional current, wind, and storm track datasets (e.g., Copernicus CMEMS, ERA5, HYCOM, or IBTrACS sub-basins).
* **Maritime Routes**: Provide regional port, roadstead, and corridor definitions in GeoJSON for the Convoy Graph Attention Network.
* **Paired Found-Wreck Calibration & Survival Models**: Fit the paired-wreck inverse backtracker, pre-loss foundering survival model, and drift residual models on regional casualty and drifter observations.

### Calibration Basin Characteristics
The Caribbean and Western Atlantic provide three useful properties for historical calibration:
1. **Archival Record Density**: Over 350 years of documented convoy traffic (*Carrera de Indias*, Royal Navy, French, and Dutch shipping) recorded in the Archivo General de Indias, Admiralty court-martial records, and Lloyd's registers, complemented by NOAA hydrographic charts and primary AWOIS survey histories.
2. **Cyclone Climatology**: Continuous North Atlantic best-track tropical cyclone records in NOAA IBTrACS v04r01 spanning 1851–2026.
3. **Bathymetric Range**: Depths within the study box ($9^\circ\text{N}\text{–}35^\circ\text{N}$, $98^\circ\text{W}\text{–}55^\circ\text{W}$) span shallow coral reefs ($2\text{–}10\text{ m}$ in the Florida Keys and Dry Tortugas) to abyssal plains ($>4,600\text{ m}$ in the Crooked Island Passage and Puerto Rico Trench), exercising both shallow grounding filters and deep water-column descent physics.

---

## Methodology

Historical maritime losses from the 17th through 20th centuries rarely have precise abandonment coordinates or timestamps; archival sources depend on dead reckoning, fragmentary logbooks, and qualitative weather descriptions. SMD addresses these boundary-condition limits through five mechanisms:

1. **Decoupled Stochastic Forcing**: Temporally correlated Ornstein-Uhlenbeck synoptic/eddy anomalies, Weibull gust turbulence, date-specific historical atmospheric reanalysis (Open-Meteo ERA5 for 1940–present and NOAA 20CRv3 for 1836–1939), spatially varying NOAA AOML surface currents with $C^0$ coastal attenuation, HYCOM GLBy0.08 3D multi-depth vertical current shear, anomalous storm Ekman transport, 4-constituent harmonic shelf tides, wind-aligned Stokes wave drift, Natural Earth 10m vector coastlines, and time-evolving Holland parametric cyclone tracks (`StormTrack`) are integrated via RK2 midpoint stepping with sub-step reef- and coastline-crossing checks.
2. **Universal Physical Hull Geometry**: Every vessel is parameterized by explicit above-water lateral windage area ($A_{\text{above}}$), below-water lateral hull/keel area ($A_{\text{below}}$), dimensionless windage ratio ($\sqrt{A_{\text{above}}/A_{\text{below}}}$), displacement mass, and slenderness ($L/B$). This shared physical representation transfers windage and descent scaling calibrated on well-documented 20th-century wrecks directly to 16th–19th century sailing vessels.
3. **Paired-Wreck Inverse Verification & Bi-Directional Spatial Closure**: An empirical `InverseBacktrackModel` trained on 21 calibration wrecks from a 39-wreck provenance-verified Caribbean and Western Atlantic paired dataset (with all 10 curated historical benchmarks and 8 NOAA AWOIS wrecks strictly withheld from calibration) scores every candidate seafloor grid cell by how consistently it backtracks onto the reported anchor ($P_{\text{check}}(\text{LKP/SPS} \mid x_{\text{cand}}, \text{hull}, \text{env})$). When independent downstream observations exist (floating debris, lifeboats, survivor landings), land-blocked reverse Lagrangian backtracking is fused via 2D Gaussian KDE ($P_{\text{joint}} \propto P_{\text{fwd}} \cdot P_{\text{check}}^{\alpha} \cdot P_{\text{bwd}}^{\gamma}$) to extract non-rectangular 50%, 80%, and 95% HPD contour polygons (preserving annular interior holes via `contourpy`).
4. **Continuous Physics-Informed Dynamics**: A PyTorch RK4 Physics-Informed Neural ODE (`PhysicsInformedNeuralODE`) regularizes continuous reverse trajectories with dimensionless kinematic drift residuals relative to reverse wind leeway, surface currents, and Stokes drift alongside time-scaled divergence smoothness and vessel maximum-speed bounds.
5. **Hybrid Physics-Guided Residual Learning**: Causal physics drift baselines and coarse bathymetric elevations are paired with regularized regression (`Ridge`, `LASSO`, `Huber`) and tree ensembles (`RandomForest`, `HistGradientBoosting`) trained strictly out-of-sample (`GroupKFold` by buoy ID or $1^\circ \times 1^\circ$ spatial block) to correct sub-grid and unmodeled forcing residuals.

---

## Subsystem Architecture

```text
                       Archival YAML Case Dossier
                   (Name / URL / Text -> src/ingest/)
                                   |
         +-------------------------+-------------------------+
         |                         |                         |
         v                         v                         v
+-----------------+       +-----------------+       +-----------------+
|   Wind Module   |       | Surface Current |       |  Extreme Events |
| (OU + Weibull)  |       | (AOML+Tide+Stk) |       | (IBTrACS Track) |
+--------+--------+       +--------+--------+       +--------+--------+
         |                         |                         |
         +-------------------------+-------------------------+
                                   |
                                   v
                      +-------------------------+
                      |  RK2 Surface Drift      | ---> Sub-Step Reef Collision
                      +------------+------------+      (ETOPO 2022 30s + Tide)
                                   |
                                   v
                      +-------------------------+
                      |   Foundering Trigger    | ---> Pre-Loss Logistic
                      +------------+------------+      Survival Hazard Model
                                   |
                                   v
                      +-------------------------+
                      |    Deep Water Column    | ---> Symmetric 3D Descent
                      +------------+------------+      (Terminal Vel. & Glide)
                                   |
                                   v
                      +-------------------------+
                      | 2D KDE Spatial Closure  | <--- Paired-Wreck Inverse Check
                      | (50% / 80% / 95% HPD)   | <--- Land-Blocked Downstream Bwd
                      +------------+------------+
                                   |
                                   v
                      +-------------------------+
                      | GeoJSON + Leaflet Atlas | ---> Multi-Century Storm Scatter
                      +-------------------------+      (1851-2026 IBTrACS Replay)
```

### Core Components

* **Case Dossiers, Archival Intake & Search CLI (`cases/`, `src/ingest/`, `scripts/run_search.py`, `src/utils/map_viewer.py`)**: Version-controlled YAML case dossiers (6 missing wrecks and 10 historical benchmarks), automated dossier drafting from `clean_shipwrecks.csv`, Wikipedia/archival URLs, or text files (with optional local LLM extraction, Kev/Jev or physical-rule verification, epistemic prior calibration, and deterministic regex/gazetteer fallback), GeoJSON HPD polygon export, and a standalone interactive Leaflet HTML search atlas.
* **Forward Drift Simulator (`src/models/forward_drift.py`)**: Ensemble Monte Carlo RK2 Lagrangian tracker with universal vessel windage geometry, latitude-dependent anomalous Ekman transport, draft-averaged Stokes drift, J2000 date-anchored harmonic shelf tides, OU correlated synoptic/eddy anomalies, radially blended `StormTrack` forcing, sub-step reef and vector-coastline grounding, and a discrete crew state machine (`SAILING_DAMAGED`, `HEAVED_TO`, `JETTISONING_CARGO`, `DERELICT_DEAD_DRIFT`, `GROUNDED_ON_REEF`, `FOUNDERED`).
* **Paired-Wreck Inverse Backtracker & Bi-Directional Closure (`src/models/inverse_backtracker.py`, `src/models/bidirectional_search.py`, `src/models/backtrack.py`, `src/models/neural_ode.py`)**: Calibrates cross-century surface leeway windage and subsurface descent offsets on 21 calibration wrecks from the 39-wreck dataset (`data/paired_found_wrecks.json`, withholding all 10 benchmarks and 8 blind holdouts), verifies forward candidate seafloor cells against the archival anchor, performs land-blocked reverse backtracking from downstream debris/survivor evidence, runs continuous RK4 PINN-ODE kinematic checks, and extracts non-rectangular 50%/80%/95% HPD contour polygons via `contourpy`.
* **Hybrid Residual ML, Clustering & Time-Series (`src/models/hybrid_pipeline.py`, `src/models/classifiers.py`, `src/models/drift_residual.py`)**: Haversine `DBSCAN` shipwreck corridor clustering, training-partition `StandardScaler → PCA → k-means` physical regime discovery, IBTrACS monthly `ARMA`/`SARIMA` cyclone forecasting, `GroupKFold` drift residual regression (`Ridge`, `LASSO`, `Huber`, `RandomForest`, `HistGradientBoosting`), inner-CV Top-3 physics scenario weighting, spatial-block sounded-depth residual regression, dual strictly-pre-loss vs. site-context historical casualty-fate classification, and physical-feature NOAA S-57 navigation hazard classification.
* **Dynamic Foundering Hazard Model (`src/models/foundering.py`)**: Pre-loss empirical logistic hazard model (`fit_empirical_outcomes`) with Hierarchical Bayesian partial pooling across era-stratified vessel macro-archetypes, trained strictly on pre-loss sea-state energy and hull geometry (excluding scuttled/combat losses and resting-site bathymetry), with optional CoxPH mode when observed time-to-foundering durations exist.
* **Colonial Convoy Breakdown Network (`src/models/convoy_gnn.py`, `src/modules/roadstead_network.py`)**: Two-layer Graph Attention Network (`GATConv`) over offshore-routed historical Caribbean shipping corridors (21 ports/roadsteads/choke points, 25 marine routes), trained on pre-2010 IBTrACS storm crossings, fleet congestion, and training-partition corridor wreck density and evaluated out-of-sample on post-2010 storms.
* **Environmental Data Loaders, Gazetteer & Multi-Source Catalog (`src/modules/data_loaders.py`, `src/modules/gazetteer.py`, `src/modules/multi_source.py`, `src/modules/wiki_extractor.py`)**: NOAA ETOPO 2022 30s and ETOPO1 NetCDF bathymetry loaders, AOML surface currents, moving IBTrACS best-track builders, 3D unit-sphere KDTree batch enrichment, a 125-site Caribbean and Western Atlantic maritime gazetteer with epistemic uncertainty tiers, Wikipedia XML archive streaming extraction, and five-source shipwreck filtering, coordinate backfill, and deduplication.
* **Bathymetric Grounding, Debris Fields & Post-Depositional Dispersal (`src/modules/collision.py`, `src/models/debris_field.py`, `src/models/post_depositional.py`)**: Bilinear bathymetric keel-clearance checking with harmonic tide and depth-limited breaking wave-trough plunge ($H_{s,\text{eff}} \le 0.78 d$), hull-scaled dual-component Muckelroy ballast/scatter ellipses, and post-loss 1851–2026 IBTrACS storm wave orbital velocity and Shields bedload saltation modeling.
* **Historical Benchmark Suite & Retraining Pipeline (`src/models/validation.py`, `src/models/retrain_pipeline.py`)**: Blind evaluation across 10 documented Caribbean/Western Atlantic losses (1622–2015) and 8 strictly withheld NOAA AWOIS survey holdouts, missing-wreck search projections, and supervised retraining of the pre-loss foundering survival model, Convoy GAT, GDP drift residual model, and paired-wreck `InverseBacktrackModel`.

---

## Quickstart: Running a Shipwreck Search

Search cases are defined as human-readable YAML dossiers under `cases/missing/` and `cases/benchmarks/`.

```bash
# Run a single missing-wreck dossier and export GeoJSON + interactive Leaflet HTML map
python scripts/run_search.py cases/missing/marine_sulphur_queen_1963.yaml \
  --html data/processed/msq_search.html \
  --geojson data/processed/msq_search.geojson

# Run all 6 curated missing-wreck dossiers into a multi-wreck interactive HTML atlas
python scripts/run_search.py --all-missing \
  --html data/processed/missing_wrecks_atlas.html \
  --geojson data/processed/missing_wrecks_search_polygons.geojson

# Draft a new YAML dossier from the cleaned archival corpus, a URL, or a local text file
python scripts/run_search.py --draft-name "HMS Atalanta" --save-dossier cases/draft_atalanta.yaml
python scripts/run_search.py --draft-url "https://en.wikipedia.org/wiki/USS_Sea_Hawk" --save-dossier cases/draft_seahawk.yaml
```

---

## Observational Datasets

Local datasets are cached under `data/raw/` and `data/processed/` (excluded from version control, except the version-controlled `data/paired_found_wrecks.json` and `data/networks/caribbean_convoy_routes.geojson`) and generated via `scripts/`:

| Dataset | Source | Coverage | Primary Usage |
| :--- | :--- | :--- | :--- |
| **Multi-Source Shipwreck Catalog** | NOAA ENC Direct, NOAA AWOIS, OpenStreetMap, Wikipedia (LLM-cleaned), Wikidata | 5,640 deduplicated marine wrecks ($9^\circ\text{N}\text{–}35^\circ\text{N}$, $98^\circ\text{W}\text{–}55^\circ\text{W}$); 1,060 multi-source corroborated; 1,102 directly sounded | Spatial corridor DBSCAN, PCA/k-means regimes, spatial-block depth residual ML, NOAA S-57 hazard classification, GNN corridor density |
| **Historical Vessel Cohort** | Wikimedia dump + Qwen 3.6 27B extraction (`cleaned_shipwrecks.jsonl`, 787 rows) → deduplicated & enriched (`clean_shipwrecks.*`, 783 rows) | 783 vessels (642 NOAA-enriched: 227 precise Tier-1 + 415 gazetteer Tiers 2–3; 124 right-censored near-misses) | Conditional casualty analysis, pre-loss foundering survival retraining, casualty-fate classification, corpus dossier lookup |
| **Paired Found-Wreck Calibration Set** | NOAA AWOIS hydrographic survey histories (`scripts/mine_paired_wrecks.py`, `positionQu=High`), BOEM ROV surveys, NTSB/USCG reports, archival depositions (`data/paired_found_wrecks.json`) | 39 provenance-verified Caribbean/W-Atlantic found wrecks (21 calibration [`14 SPS` + `7 LKP`], 10 withheld `curated_benchmark`, 8 withheld `blind_holdout`; 33 with date-specific ERA5/20CRv3 winds) | Calibration, LOOCV, cross-century transfer & strictly blind out-of-sample localization |
| **Bathymetry & Vector Coastlines** | NOAA NCEI ETOPO 2022 30s (`caribbean_etopo2022_30s.nc`), ETOPO1 (`caribbean_etopo1.nc`), Natural Earth 10m (`caribbean_coastline_10m.geojson`) | 30 arc-second ($3,360 \times 5,400$, ~925 m), 1 arc-minute, and 692 vector land polygons ($8^\circ\text{N}\text{–}36^\circ\text{N}$, $99^\circ\text{W}\text{–}54^\circ\text{W}$) | Reef grounding checks, vector island blocking, 3D descent depth, slope & coast-distance covariates |
| **Surface & 3D Multi-Depth Currents** | NOAA AOML GDP (`caribbean_currents_monthly.nc`) & HYCOM GLBy0.08 3D (`caribbean_hycom_3d_currents.nc`) | AOML 0.25° monthly ($12 \times 113 \times 181$) + HYCOM 0.08° (~9 km) 10 depth levels ($0\text{–}4,000\text{ m}$, $10 \times 701 \times 563$) | Spatially varying background currents ($C^0$ coastal attenuation), eddy dispersion & baroclinic 3D descent shear |
| **Historical Atmospheric Reanalysis** | Open-Meteo ERA5 Historical Archive (1940–present) & NOAA 20CRv3 OPeNDAP (1836–1939), cached locally | Hourly ERA5 / daily 20CRv3 10 m wind vectors $(u_{10}, v_{10})$, MSLP & derived wind-sea (`data/raw/reanalysis/`) | Date-specific historical wind/wave forcing for paired wrecks, blind benchmarks & drafted dossiers |
| **Tropical Cyclones** | NOAA NCEI IBTrACS v04r01 (`ibtracs.NA.list.v04r01.csv`) | 76,457 Caribbean/W-Atlantic track points (1,936 storms, 1851–2026); 2,110 monthly rows (`1851-01..2026-10`, WMO 6-hourly `TS`/`SS` ACE) | Time-evolving `StormTrack` forcing, multi-century post-depositional storm replay, monthly ARMA/SARIMA forecasting |
| **Ocean Drift Trajectories** | NOAA AOML Global Drifter Program (`drifter_6hour_qc`, 2023–2025) | 145,820 6-hourly QC fixes → 6,004 non-overlapping 24h drift legs across 226 buoys (4,826 undrogued, 148 active cyclone) | Causal physics drift baselines, buoy-grouped residual drift ML, scenario weighting |

### Reproducing the Datasets

All public observational datasets (NOAA ETOPO 2022 30s, NOAA ETOPO1, NOAA AOML monthly surface currents, NOAA IBTrACS tracks, NOAA AWOIS, NOAA ENC Direct, Wikidata, OpenStreetMap, and NOAA GDP drifters) can be fetched and merged with a single command:

```bash
# Preview the pipeline without downloading
python scripts/reproduce_data.py --dry-run

# Fetch public raw datasets (skips already-cached files unless --force is passed) and build processed CSV/GeoJSON files
python scripts/reproduce_data.py

# Optional: also retrain survival/GNN/inverse models and execute all six notebooks
python scripts/reproduce_data.py --with-retrain --with-notebooks
```

Individual data fetchers can also be run standalone:
* `python scripts/fetch_environmental_data.py` — NOAA ETOPO1, ETOPO 2022 30s, IBTrACS North Atlantic CSV, and AOML monthly surface current NetCDF.
* `python scripts/fetch_external_wrecks.py` — NOAA AWOIS, NOAA ENC Direct, Wikidata SPARQL, and OpenStreetMap Overpass snapshots.
* `python scripts/fetch_noaa_gdp_drifters.py` — NOAA AOML 6-hourly drifter trajectories and paired 24-hour drift legs.
* `python scripts/merge_multi_source_wrecks.py` — Deduplicated shipwreck catalog and monthly IBTrACS time series.

To include the archival Wikipedia vessel cohort (`data/processed/clean_shipwrecks.*`), extract candidate articles from a local Wikipedia XML dump and run the two-pass LLM cleaner against an OpenAI-compatible endpoint before running `reproduce_data.py`:

```bash
python -m src.modules.wiki_extractor --dump_path /path/to/enwiki-latest-pages-articles.xml.bz2 --out_dir data
python scripts/run_local_cleaner.py --input data/raw/wikipedia_maritime_extracts.jsonl --base-url http://localhost:8080/v1 --model qwen3.6
python scripts/reproduce_data.py
```

---

## Analysis Notebooks (`notebooks/`)

Six reproducible Jupyter notebooks cover exploratory analysis, unsupervised regimes, climatology forecasting, residual modeling, bi-directional shipwreck search, and classification (generated via `scripts/build_notebooks.py`):

1. **[01_shipwreck_catalog_eda.ipynb](notebooks/01_shipwreck_catalog_eda.ipynb)** — Five-source provenance breakdown (5,640 wrecks), Caribbean spatial depth distribution, covariate correlation matrix, sounded vs. ETOPO1 comparison, and conditional casualty tables (783 archival vessels).
2. **[02_spatial_corridors_and_regimes.ipynb](notebooks/02_spatial_corridors_and_regimes.ipynb)** — Haversine `DBSCAN` coastal shipwreck corridors (11 clusters + 694 isolated offshore sites) and `StandardScaler → PCA → k-means` physical regimes (5 regimes).
3. **[03_cyclone_climatology_forecasting.ipynb](notebooks/03_cyclone_climatology_forecasting.ipynb)** — 1851–2026 IBTrACS monthly cyclone energy decomposition (2,110 months, WMO 6-hourly `TS`/`SS` ACE), ADF stationarity ($p < 0.0001$), `ACF`/`PACF`, and out-of-sample 2015–2025 `ARMA(3,0,3)` / `SARIMA(1,0,1)(1,0,1,12)` holdout forecasts.
4. **[04_drift_and_bathymetry_residual_models.ipynb](notebooks/04_drift_and_bathymetry_residual_models.ipynb)** — Top-3 causal physics baselines vs. `Ridge`, `LASSO`, and `Huber` residual models on 6,004 NOAA GDP drift legs (`GroupKFold` by buoy) and 1,102 sounded shipwrecks evaluated under $1^\circ \times 1^\circ$ spatial-block cross-validation.
5. **[05_historical_bidirectional_search.ipynb](notebooks/05_historical_bidirectional_search.ipynb)** — Coupled Forward ∩ Paired-Wreck Inverse Check ∩ Backward Bayesian KDE closure over NOAA ETOPO 2022 30s, AOML currents, harmonic tides, and moving IBTrACS tracks across 10 documented historical wrecks (1622–2015), a 4-way coupling ablation, and 6 missing-shipwreck YAML dossiers.
6. **[06_scenario_weighting_and_fate_classification.ipynb](notebooks/06_scenario_weighting_and_fate_classification.ipynb)** — Inner-CV calibrated Top-3 scenario rankers (`KNN`, `LogisticRegression`, `DecisionTree`, `RandomForest`, `HistGradientBoosting`), tree-ensemble drift residuals, historical casualty-fate classification, and physical-feature NOAA S-57 navigation hazard classification.

---

## Repository Structure

```text
stochastic-marine-drift/
├── cases/                    # Canonical YAML case dossiers
│   ├── missing/              # 6 unfound historical shipwreck targets
│   └── benchmarks/           # 10 confirmed ground-truth benchmark dossiers
├── data/
│   ├── paired_found_wrecks.json # 39 provenance-verified SPS/LKP pairs (21 cal + 10 benchmark + 8 blind)
│   ├── networks/             # Offshore-routed Caribbean convoy & roadstead graph (GeoJSON)
│   ├── raw/                  # Bathymetry, 10m coastlines, IBTrACS, AOML/HYCOM 3D, ERA5/20CRv3 cache
│   ├── interim/              # Intermediate LLM triage checkpoints (gitignored)
│   └── processed/            # Deduplicated wreck catalogs, drift legs, trained models, HTML/GeoJSON
├── src/
│   ├── profiles/             # Universal hull geometry, hydrodynamic profiles & presets
│   │   ├── vessel_class.py   # VesselProfile dataclass, windage areas A_above/A_below & leeway
│   │   └── presets.py        # Calibrated historical/modern presets & physical-dimensions factory
│   ├── ingest/               # Canonical YAML dossier schema, archival extraction & epistemic priors
│   │   ├── dossier.py        # Pydantic WreckCaseDossier schema & HistoricalWreckTarget converter
│   │   ├── archival_intake.py # Name/URL/text dossier drafting with LLM, judge & gazetteer fallback
│   │   ├── parser.py         # Unstructured logbook & narrative parameter extractor
│   │   ├── judge.py          # Kev/Jev System-One & physical-rule verification judge
│   │   ├── schemas.py        # EpistemicPrior covariance & extraction schemas
│   │   └── epistemic.py      # Source reliability tiering and prior covariance
│   ├── modules/              # Environmental physics solvers and observational data loaders
│   │   ├── data_loaders.py   # NOAA ETOPO 2022/ETOPO1, AOML/HYCOM 3D currents & moving IBTrACS loaders
│   │   ├── reanalysis.py     # Cached ERA5 (1940+) & NOAA 20CRv3 (1836-1939) date-specific wind provider
│   │   ├── coastline.py      # Natural Earth 10m vector land polygons & Shapely STRtree blocking
│   │   ├── gazetteer.py      # 125-site Caribbean/W-Atlantic maritime gazetteer with epistemic tiers
│   │   ├── multi_source.py   # Five-source shipwreck ingestion, filtering, backfill & deduplication
│   │   ├── wind.py           # Wind decomposition, Weibull turbulence, OU anomalies & coastal breeze
│   │   ├── current.py        # Gridded AOML currents (C0 coastal attenuation) & anomalous Ekman
│   │   ├── tides.py          # 4-constituent (M2, S2, K1, O1) harmonic elevation & shelf currents
│   │   ├── stokes.py         # Narrow-band surface & depth-attenuated Stokes wave drift
│   │   ├── deep_water.py     # Symmetric 3D descent/ascent physics and hydrodynamic glide
│   │   ├── extreme_event.py  # Holland vortex & time-evolving StormTrack interpolator
│   │   ├── collision.py      # Bilinear bathymetric grounding filter
│   │   ├── wiki_extractor.py # Streaming parser for Wikipedia XML dumps
│   │   └── roadstead_network.py # Historical roadstead & convoy routing graph builder
│   ├── agents/               # Backward-compatible re-exports for src/ingest extraction & priors
│   │   ├── parser.py         # Unstructured logbook parameter extractor
│   │   ├── judge.py          # Kev/Jev grounding & credibility judge
│   │   ├── schemas.py        # EpistemicPrior covariance & extraction schemas
│   │   └── epistemic.py      # Source reliability tiering and prior covariance
│   ├── models/               # Simulation, inverse backtracking, search, survival, GNN & ML
│   │   ├── forward_drift.py  # RK2 Monte Carlo surface drift, reef grounding & 3D descent engine
│   │   ├── backtrack.py      # Land-blocked discrete Lagrangian reverse-time backtracker
│   │   ├── inverse_backtracker.py # Paired-wreck windage/descent model & seafloor consistency scorer
│   │   ├── bidirectional_search.py # Forward ∩ Inverse Check ∩ Backward KDE & true HPD polygons
│   │   ├── drift_residual.py # Climatological residual velocity corrector trained on NOAA GDP buoys
│   │   ├── neural_ode.py     # Continuous Physics-Informed Neural ODE (RK4)
│   │   ├── hybrid_pipeline.py # DBSCAN/PCA/k-means, IBTrACS ARMA/SARIMA, residual regression
│   │   ├── classifiers.py    # Inner-CV scenario rankers, tree-ensemble residuals & classifiers
│   │   ├── foundering.py     # Pre-loss logistic/CoxPH survival hazard model with Bayesian partial pooling
│   │   ├── convoy_gnn.py     # Graph Attention Network (GAT) on IBTrACS storm crossings
│   │   ├── debris_field.py   # Bivariate Gaussian artifact scatter generator
│   │   ├── post_depositional.py # Multi-century IBTrACS storm dispersal & site formation
│   │   ├── validation.py     # 10-wreck historical benchmark & missing-wreck search runner
│   │   └── retrain_pipeline.py # Supervised retraining on cleaned vessel cohort & paired wrecks
│   └── utils/                # Geodesic conversions, metrics & interactive map viewer
│       ├── geo.py            # Haversine distance, bearings, and metric coordinate offsets
│       ├── metrics.py        # Containment probability and Search Area Reduction (SAR)
│       └── map_viewer.py     # Standalone interactive Leaflet HTML search atlas generator
├── scripts/                  # Data fetchers, multi-source merger, search CLI & notebook builder
├── notebooks/                # Six analysis and benchmark notebooks (01–06)
├── tests/                    # Automated unit, integration, and regression test suite
├── environment.yml           # Conda environment specification
└── requirements.txt          # Pip package dependencies
```

---

## Installation & Environment Setup

### Conda (Recommended)

Conda (or Mamba) is recommended because geospatial dependencies (`GDAL`, `GEOS`, `PROJ`, `netCDF4`, `Cartopy`, `rasterio`) rely on compiled native libraries.

```bash
git clone <repository-url>
cd stochastic-marine-drift

conda env create -f environment.yml
conda activate smd-drift

pytest
```

### Python `venv` & `pip`

When using a standard virtual environment, install the system libraries (`libgdal-dev`, `libgeos-dev`, `libproj-dev`, `libnetcdf-dev`) before installing Python packages:

```bash
git clone <repository-url>
cd stochastic-marine-drift

python3 -m venv venv
source venv/bin/activate

pip install -r requirements.txt
pytest
```

---

## Empirical Benchmarks

### 1. Paired Found-Wreck Inverse Calibration (`src/models/inverse_backtracker.py`)

Calibrated strictly on 21 non-benchmark, non-holdout Caribbean and Western Atlantic discovered wrecks (`14 SPS` + `7 LKP` calibration pairs from the 39-wreck provenance-verified dataset, with all 10 `curated_benchmark` wrecks and 8 `blind_holdout` NOAA AWOIS survey wrecks strictly withheld) parameterized by universal hull windage ratio $\sqrt{A_{\text{above}}/A_{\text{below}}}$ and displacement mass:
* **Fitted Physical Parameters**: `k_windage = 0.0335`, `c_curr = 0.3914`, crosswind deflection `+7.26°`, subsurface drift scaling `beta_subsurface = 0.8359`, SPS median subsurface offset `1.27 km`.
* **LKP Leave-One-Wreck-Out Cross-Validation (LOOCV)**: Reduces anchor-to-wreck error on calibration LKP wrecks from `6.66 km` (naive zero-drift) to `4.34 km` mean (`3.53 km` median, −34.8%).
* **Strict Non-Benchmark Modern → Historical Cross-Century Transfer**: Fitted exclusively on 20th-century steel vessels (`modern_20c`) and evaluated blind on non-benchmark pre-1900 wrecks via shared physical windage/weight geometry, reducing mean error from `5.57 km` to `4.98 km`.

### 2. Historical & Strictly Blind Out-of-Sample Localization (`src/models/validation.py`)

* **10 Documented Historical Shipwrecks (1622–2015, withheld from `InverseBacktrackModel` calibration, evaluated via exact KDE HPD polygon containment over ETOPO 2022 30s + 10m coastlines + AOML/HYCOM 3D + J2000 harmonic tides + moving IBTrACS + pre-loss foundering + paired-wreck inverse check):**
  * **Aggregate Metrics**: `P95 = 90.0%` (9/10), `P80 = 90.0%` (9/10), `P50 = 60.0%` (6/10), mean SAR **`89.4%`**, mean centroid error **`6.09 km`**, mean seafloor termination **`77.6%`**.
* **8 Strictly Blind Out-of-Sample NOAA AWOIS Wrecks (`run_blind_paired_benchmark`, high-precision hydrographic survey pairs, zero tuning, zero downstream debris, uniform Tier-2 prior & date-specific ERA5 winds):**
  * **Aggregate Metrics**: `P95 = 100.0%` (8/8), `P80 = 87.5%` (7/8), `P50 = 87.5%` (7/8), mean SAR **`75.6%`**, mean centroid error **`3.83 km`**.
* **6 Missing-Shipwreck Search Atlas (`cases/missing/*.yaml` → `data/processed/missing_wrecks_atlas.html`, `data/processed/missing_wrecks_search_polygons.geojson`):**
  * ***SS Marine Sulphur Queen* (1963):** `3,246.4 km²` 95% HPD (`85.1%` SAR, MAP `24.43°N, 82.85°W`).
  * ***1715 Plate Fleet Unfound Consort* (*Nieves / El Ciervo*):** `345.6 km²` 95% HPD (`93.4%` SAR, MAP `27.87°N, 80.45°W`).
  * ***USS Cyclops AC-4* (1918):** `10,783.7 km²` 95% HPD (`72.2%` SAR, MAP `19.75°N, 66.67°W`).
  * ***USS Sea Hawk SP-2365* (1919):** Moving IBTrACS Category 4 Florida Keys Hurricane track → `1,854.2 km²` 95% HPD (`72.5%` SAR, MAP `24.49°N, 81.93°W`).
  * ***HMS Atalanta* (1880):** `9,372.7 km²` 95% HPD (`71.2%` SAR, MAP `32.67°N, 64.02°W`).
  * ***SS Sylvia L. Ossa* (1976):** `2,886.8 km²` 95% HPD (`86.8%` SAR, MAP `32.23°N, 67.40°W`).

### 3. Hybrid Physics-Guided ML, Time-Series & Survival Results

* **NOAA GDP 24h Ocean Drift (4,541 train / 1,463 test legs; 56 held-out buoys, `GroupKFold`):**
  * Naive Zero-Drift LKP: `21.39 km` mean ($R^2 = -0.011$)
  * Physics Climatological Currents (`S2`, NOAA AOML 0.25° grid): `20.91 km` ($R^2 = 0.058$)
  * Physics Top-3 Equal Mean: `12.75 km` ($R^2 = 0.641$)
  * Physics Single Best (`S1`): `10.86 km` ($R^2 = 0.721$)
  * Weighted Top-3 Physics (inner-CV `HistGradientBoosting` ranker): `10.77 km` ($P_{95} = 25.65\text{ km}$)
  * Weighted Physics + Polynomial Ridge Residual: `9.74 km` ($R^2 = 0.748$)
  * Weighted Physics + Random Forest / GBDT Residual: `9.58 km` mean / `7.77 km` median (`GBDT`: `9.59 km`, $P_{95} = 23.85\text{ km}$, $R^2 = 0.770$, −55.2% vs. Naive)
* **Sounded Shipwreck Bathymetry Residual ($N = 1,102$ directly sounded wrecks, $1^\circ \times 1^\circ$ spatial-block CV, no `CATWRK` leakage):**
  * Train Median Baseline: $R^2_{\log} = -0.001$ (MAE `16.31 m`)
  * ETOPO1 Only: $R^2_{\log} = -0.220$ (median `3.05 m`, MAE `32.82 m`)
  * ML-Only (no ETOPO1): $R^2_{\log} = 0.210$
  * Hybrid (ETOPO1 + In-Fold Regime PCA/k-means + Residual Poly-Ridge): $R^2_{\log} = 0.514$, median error `2.95 m`, MAE `20.58 m`
* **NOAA IBTrACS Monthly Cyclone Energy (1950–2014 train → 2015–2025 holdout, 132 months, WMO 6-hourly `TS`/`SS` ACE):**
  * Seasonal Climatology Baseline: $\text{RMSE}_{\log 1p} = 0.7964$ ($R^2 = 0.6700$)
  * Deseasonalized `ARMA(3,0,3)` (1-Step Rolling): $\text{RMSE}_{\log 1p} = 0.7919$ ($R^2 = 0.6738$)
  * `SARIMA(1,0,1)(1,0,1,12)` (1-Step Rolling): $\text{RMSE}_{\log 1p} = 0.7849$ ($R^2 = 0.6795$)
* **Casualty & Navigation Hazard Classification:**
  * Historical Casualty-Fate & Reef Grounding ($N = 783$, `590` train / `193` test, always excluding post-loss `cause_of_loss`):
    * **Strictly Pre-Loss Vessel & Basin Regime** (excluding site bathymetry and coastal distance): binary reef-grounding ROC-AUC `0.794` (`HistGradientBoosting`) and 4-class macro OvR ROC-AUC `0.782`.
    * **Site-Context Casualty Regime** (incorporating corridor/site bathymetry and coastal proximity): binary reef-grounding ROC-AUC `0.800` and 4-class macro OvR ROC-AUC `0.796` (`RandomForest`).
  * NOAA S-57 Navigation Wreck Hazard ($N = 4,332$, physical seafloor geometry & IBTrACS exposure without raw lat/lon coordinates): 3-class macro OvR ROC-AUC `0.826`, macro-F1 `0.656`, balanced accuracy `0.685` (`HistGradientBoosting`).
* **Supervised Retraining (`src/models/retrain_pipeline.py`):**
  * Strictly pre-loss empirical foundering model (428 train / 144 test natural marine casualties after excluding scuttled and combat losses, 80.4% real NOAA forcing, zero resting-depth or outcome-text leakage): holdout ROC-AUC / C-index `0.5862`, calibrated Brier score `0.1117`, out-of-sample blind paired-wreck localization SAR `75.2%`, Convoy GAT post-2010 IBTrACS validation loss `0.00046` (train `0.00056`), paired-wreck `InverseBacktrackModel` LKP LOOCV mean `4.34 km` (`3.53 km` median).

---

## Package Documentation

* Vessel Hydrodynamics & Universal Hull Geometry: [src/profiles/README.md](src/profiles/README.md)
* Case Dossiers, Archival Intake & Epistemic Priors: [src/ingest/README.md](src/ingest/README.md)
* Environmental Physics Solvers, Data Loaders & Roadstead Graph: [src/modules/README.md](src/modules/README.md)
* Backward-Compatible Extraction & Judge Shims: [src/agents/README.md](src/agents/README.md)
* Simulation, Inverse Backtracking, Search & Machine Learning Models: [src/models/README.md](src/models/README.md)
* Geodesic Utilities, Search Metrics & Interactive Map Viewer: [src/utils/README.md](src/utils/README.md)
