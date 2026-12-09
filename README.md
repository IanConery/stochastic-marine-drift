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
* **Paired Found-Wreck Calibration & Survival Models**: Fit the paired-wreck inverse backtracker, Cox Proportional Hazards survival model, and drift residual models on regional casualty and drifter observations.

### Calibration Basin Characteristics
The Caribbean and Western Atlantic provide three useful properties for historical calibration:
1. **Archival Record Density**: Over 350 years of documented convoy traffic (*Carrera de Indias*, Royal Navy, French, and Dutch shipping) recorded in the Archivo General de Indias, Admiralty court-martial records, and Lloyd's registers, complemented by NOAA hydrographic charts and primary AWOIS survey histories.
2. **Cyclone Climatology**: Continuous North Atlantic best-track tropical cyclone records in NOAA IBTrACS v04r01 spanning 1851–2026.
3. **Bathymetric Range**: Depths within the study box ($9^\circ\text{N}\text{–}35^\circ\text{N}$, $-98^\circ\text{W}\text{–}-55^\circ\text{W}$) span shallow coral reefs ($2\text{–}10\text{ m}$ in the Florida Keys and Dry Tortugas) to abyssal plains ($>4,600\text{ m}$ in the Crooked Island Passage and Puerto Rico Trench), exercising both shallow grounding filters and deep water-column descent physics.

---

## Methodology

Historical maritime losses from the 17th through 20th centuries rarely have precise abandonment coordinates or timestamps; archival sources depend on dead reckoning, fragmentary logbooks, and qualitative weather descriptions. SMD addresses these boundary-condition limits through five mechanisms:

1. **Decoupled Stochastic Forcing**: Temporally correlated Ornstein-Uhlenbeck synoptic/eddy anomalies, Weibull gust turbulence, spatially varying NOAA AOML surface currents with $C^0$ coastal attenuation, anomalous storm Ekman transport, 4-constituent harmonic shelf tides, wind-aligned Stokes wave drift, and time-evolving Holland parametric cyclone tracks (`StormTrack`) are integrated via RK2 midpoint stepping with sub-step reef-crossing checks.
2. **Universal Physical Hull Geometry**: Every vessel is parameterized by explicit above-water lateral windage area ($A_{\text{above}}$), below-water lateral hull/keel area ($A_{\text{below}}$), dimensionless windage ratio ($\sqrt{A_{\text{above}}/A_{\text{below}}}$), displacement mass, and slenderness ($L/B$). This shared physical representation transfers windage and descent scaling calibrated on well-documented 20th-century wrecks directly to 16th–19th century sailing vessels.
3. **Paired-Wreck Inverse Verification & Bi-Directional Spatial Closure**: An empirical `InverseBacktrackModel` trained on 25 Caribbean and Western Atlantic found wrecks with both exact sinking fixes (`SPS`) and Last Known Positions (`LKP`) scores every candidate seafloor grid cell by how consistently it backtracks onto the reported anchor ($P_{\text{check}}(\text{LKP/SPS} \mid x_{\text{cand}}, \text{hull}, \text{env})$). When independent downstream observations exist (floating debris, lifeboats, survivor landings), land-blocked reverse Lagrangian backtracking is fused via 2D Gaussian KDE ($P_{\text{joint}} \propto P_{\text{fwd}} \cdot P_{\text{check}}^{\alpha} \cdot P_{\text{bwd}}^{\gamma}$) to extract non-rectangular 50%, 80%, and 95% HPD contour polygons.
4. **Continuous Physics-Informed Dynamics**: A PyTorch RK4 Physics-Informed Neural ODE (`PhysicsInformedNeuralODE`) regularizes continuous reverse trajectories with horizontal fluid continuity ($\nabla \cdot \vec{V} \approx 0$) and vessel maximum-speed bounds.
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
                      |   Foundering Trigger    | ---> CoxPH Hull Fatigue
                      +------------+------------+      Survival Model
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

* **Case Dossiers, Archival Intake & Search CLI (`cases/`, `src/ingest/`, `scripts/run_search.py`, `src/utils/map_viewer.py`)**: Version-controlled YAML case dossiers (6 missing wrecks and 2 reference benchmarks), automated dossier drafting from `clean_shipwrecks.csv`, Wikipedia/archival URLs, or text files (with optional local LLM extraction and deterministic regex/gazetteer fallback), GeoJSON HPD polygon export, and a standalone interactive Leaflet HTML search atlas.
* **Forward Drift Simulator (`src/models/forward_drift.py`)**: Ensemble Monte Carlo RK2 Lagrangian tracker with universal vessel windage geometry, anomalous Ekman transport, wind-aligned Stokes drift, harmonic shelf tides, OU correlated synoptic/eddy anomalies, moving `StormTrack` forcing, sub-step reef grounding, and a discrete crew state machine (`SAILING_DAMAGED`, `HEAVED_TO`, `JETTISONING_CARGO`, `DERELICT_DEAD_DRIFT`, `GROUNDED_ON_REEF`, `FOUNDERED`).
* **Paired-Wreck Inverse Backtracker & Bi-Directional Closure (`src/models/inverse_backtracker.py`, `src/models/bidirectional_search.py`, `src/models/backtrack.py`, `src/models/neural_ode.py`)**: Calibrates cross-century surface leeway windage and subsurface descent offsets on 25 paired found wrecks (`data/paired_found_wrecks.json`), verifies forward candidate seafloor cells against the archival anchor, performs land-blocked reverse backtracking from downstream debris/survivor evidence, runs continuous RK4 PINN-ODE continuity checks, and extracts non-rectangular 50%/80%/95% HPD contour polygons via `contourpy`.
* **Hybrid Residual ML, Clustering & Time-Series (`src/models/hybrid_pipeline.py`, `src/models/classifiers.py`, `src/models/drift_residual.py`)**: Haversine `DBSCAN` shipwreck corridor clustering, `StandardScaler → PCA → k-means` physical regime discovery, IBTrACS monthly `ARMA`/`SARIMA` cyclone forecasting, `GroupKFold` drift residual regression (`Ridge`, `LASSO`, `Huber`, `RandomForest`, `HistGradientBoosting`), inner-CV Top-3 physics scenario weighting, spatial-block sounded-depth residual regression, pre-loss historical casualty-fate classification, and physical-feature NOAA S-57 navigation hazard classification.
* **Dynamic Foundering Survival Model (`src/models/foundering.py`)**: Cox Proportional Hazards survival model (`lifelines.CoxPHFitter`) with Hierarchical Bayesian partial pooling across vessel macro-archetypes, evaluating hull failure hazard from wave height, wave steepness, and wind stress.
* **Colonial Convoy Breakdown Network (`src/models/convoy_gnn.py`, `src/modules/roadstead_network.py`)**: Two-layer Graph Attention Network (`GATConv`) over offshore-routed historical Caribbean shipping corridors (21 ports/roadsteads/choke points, 25 marine routes), trained on pre-2010 IBTrACS storm crossings and empirical corridor wreck density and evaluated out-of-sample on post-2010 storms.
* **Environmental Data Loaders, Gazetteer & Multi-Source Catalog (`src/modules/data_loaders.py`, `src/modules/gazetteer.py`, `src/modules/multi_source.py`, `src/modules/wiki_extractor.py`)**: NOAA ETOPO 2022 30s and ETOPO1 NetCDF bathymetry loaders, AOML surface currents, moving IBTrACS best-track builders, 3D unit-sphere KDTree batch enrichment, a 125-site Caribbean and Western Atlantic maritime gazetteer with epistemic uncertainty tiers, Wikipedia XML archive streaming extraction, and five-source shipwreck filtering, coordinate backfill, and deduplication.
* **Bathymetric Grounding, Debris Fields & Post-Depositional Dispersal (`src/modules/collision.py`, `src/models/debris_field.py`, `src/models/post_depositional.py`)**: Bilinear bathymetric keel-clearance checking with harmonic tide and wave-trough plunge, dual-component Muckelroy ballast/scatter ellipses, and multi-century 1851–2026 IBTrACS storm wave orbital velocity and Shields bedload saltation modeling.
* **Historical Benchmark Suite & Retraining Pipeline (`src/models/validation.py`, `src/models/retrain_pipeline.py`)**: Blind evaluation across 10 documented Caribbean/Western Atlantic losses (1622–2015), missing-wreck search projections, and supervised retraining of the Cox survival model, Convoy GAT, GDP drift residual model, and paired-wreck `InverseBacktrackModel`.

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
| **Multi-Source Shipwreck Catalog** | NOAA ENC Direct, NOAA AWOIS, OpenStreetMap, Wikipedia (LLM-cleaned), Wikidata | 5,640 deduplicated marine wrecks ($9^\circ\text{N}\text{–}35^\circ\text{N}$, $-98^\circ\text{W}\text{–}-55^\circ\text{W}$); 1,060 multi-source corroborated; 1,102 directly sounded | Spatial corridor DBSCAN, PCA/k-means regimes, spatial-block depth residual ML, NOAA S-57 hazard classification, GNN corridor density |
| **Historical Vessel Cohort** | Wikimedia dump + Qwen 3.6 27B two-pass extraction + Wikidata/AWOIS/OSM backfill + maritime gazetteer | 783 vessels (642 NOAA-enriched: 227 precise Tier-1 + 415 gazetteer Tiers 2–3; 124 right-censored near-misses) | Conditional casualty analysis, Cox survival retraining, pre-loss casualty-fate classification, corpus dossier lookup |
| **Paired Found-Wreck Calibration Set** | NOAA AWOIS hydrographic histories, BOEM ROV surveys, NTSB/USCG reports, archival depositions (`data/paired_found_wrecks.json`) | 25 Caribbean/W-Atlantic found wrecks (`14 SPS` pairs + `11 LKP` pairs) with explicit hull dimensions and displacement | Training & LOOCV / blind modern→historical calibration of `InverseBacktrackModel` |
| **Bathymetry Grids** | NOAA NCEI ETOPO 2022 30s (`caribbean_etopo2022_30s.nc`) & CoastWatch ETOPO1 (`caribbean_etopo1.nc`) | 30 arc-second ($3,360 \times 5,400$, ~925 m) and 1 arc-minute ($1,681 \times 2,701$), $8^\circ\text{N}\text{–}36^\circ\text{N}$, $-99^\circ\text{W}\text{–}-54^\circ\text{W}$ | Reef grounding checks, coastline blocking, 3D descent depth, seafloor slope and distance-to-coast covariates |
| **Surface Current Climatology** | NOAA AOML Global Drifter Program (`drifter_monthlymeans`, Laurindo et al., 2017) | 0.25° monthly grid ($12 \times 113 \times 181$), $U, V, eU, eV$ in m/s | Spatially varying background currents ($C^0$ coastal attenuation) and eddy dispersion |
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
├── cases/                    # Version-controlled YAML case dossiers
│   ├── missing/              # 6 unfound historical shipwreck targets
│   └── benchmarks/           # Confirmed ground-truth reference dossiers
├── data/
│   ├── paired_found_wrecks.json # 25 provenance-cited SPS/LKP found-wreck calibration pairs
│   ├── networks/             # Offshore-routed Caribbean convoy & roadstead graph (GeoJSON)
│   ├── raw/                  # Bathymetry rasters, IBTrACS tracks, drifters, external registries
│   ├── interim/              # Intermediate LLM triage checkpoints (gitignored)
│   └── processed/            # Deduplicated wreck catalogs, drift legs, trained models, HTML/GeoJSON
├── src/
│   ├── profiles/             # Universal hull geometry, hydrodynamic profiles & presets
│   │   ├── vessel_class.py   # VesselProfile dataclass, windage areas A_above/A_below & leeway
│   │   └── presets.py        # Calibrated historical/modern presets & physical-dimensions factory
│   ├── ingest/               # Auditable YAML dossier schema and archival intake
│   │   ├── dossier.py        # Pydantic WreckCaseDossier schema & HistoricalWreckTarget converter
│   │   └── archival_intake.py # Name/URL/text dossier drafting with LLM + regex/gazetteer fallback
│   ├── modules/              # Environmental physics solvers and observational data loaders
│   │   ├── data_loaders.py   # NOAA ETOPO 2022/ETOPO1, AOML currents & moving IBTrACS track loaders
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
│   ├── agents/               # Archival text extraction and epistemic uncertainty calibration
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
│   │   ├── foundering.py     # Cox PH survival model with Bayesian partial pooling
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

Trained on 25 provenance-cited Caribbean and Western Atlantic discovered wrecks (`14 SPS` pairs from primary NOAA AWOIS hydrographic surveys and BOEM ROV records + `11 LKP` pairs across 20th-century steel ships and 1622–1867 sailing vessels) parameterized by universal hull windage ratio $\sqrt{A_{\text{above}}/A_{\text{below}}}$ and displacement mass:
* **Fitted Physical Parameters**: `k_windage = 0.0274`, `c_curr = 0.6354`, crosswind deflection `-4.47°`, SPS median subsurface offset `0.89 km`.
* **LKP Leave-One-Wreck-Out Cross-Validation (LOOCV)**: Reduces mean anchor-to-wreck error from `19.83 km` (naive zero-drift) to `11.32 km` mean (`9.75 km` median, −42.9%).
* **Strict Blind Modern → Historical Cross-Century Transfer**: Fitted exclusively on 20th-century steel vessels (`modern_20c`) and evaluated blind on 8 pre-1900 wooden/iron wrecks (1622–1867) via their shared physical windage/weight geometry, cutting mean error from `20.21 km` to `9.79 km` (−51.6%).

### 2. Historical Bi-Directional Validation (`src/models/validation.py`)

Ten documented Caribbean and Western Atlantic losses (1622–2015; depths from 4 m to 4,600 m) evaluated over NOAA ETOPO 2022 30s bathymetry, NOAA AOML monthly surface currents, harmonic shelf tides, moving NOAA IBTrACS cyclone tracks (post-1851), the 783-vessel CoxPH survival model (`foundering_model.pkl`), and the paired-wreck inverse verification check (`inverse_backtracker_model.pkl`), blind to seafloor ground truth during search:

| Historical Target | Year | Storm Forcing | Seafloor Term. % | Pred. Depth (m) | Forward 95% ($\text{km}^2$) | Joint 95% ($\text{km}^2$) | Joint SAR % | Centroid Err | $P_{95}$ |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Nuestra Señora de Atocha** | 1622 | 1622 Hurricane (archival) | 100.0% | 15.6 | 836.3 | 486.1 | 88.7% | 5.29 km | True |
| **Santa Margarita** | 1622 | 1622 Hurricane (archival) | 100.0% | 16.4 | 880.2 | 500.5 | 88.4% | 5.29 km | True |
| **Urca de Lima (1715 Fleet)** | 1715 | 1715 Hurricane (archival) | 100.0% | 10.4 | 672.1 | 323.9 | 92.5% | 1.86 km | True |
| **HMS Looe** | 1744 | 1744 Gale (archival) | 98.8% | 8.8 | 556.3 | 324.8 | 86.6% | 7.57 km | True |
| **HMS Fowey** | 1748 | Coastal trade drift | 32.5% | 6.5 | 592.6 | 380.3 | 84.3% | 2.84 km | True |
| **El Cazador** | 1784 | 1784 Winter Gulf storm | 91.2% | 110.8 | 2,192.4 | 1,762.6 | 81.8% | 7.95 km | True |
| **SS Central America** | 1857 | NOAA IBTrACS 1857-09-12 | 100.0% | 1,839.9 | 1,343.7 | 777.7 | 88.5% | 3.67 km | True |
| **RMS Rhone** | 1867 | NOAA IBTrACS 1867-10-29 | 90.0% | 6.1 | 633.9 | 263.4 | 89.1% | 3.31 km | True |
| **SS Valbanera** | 1919 | NOAA IBTrACS 1919-09-10 | 72.5% | 12.0 | 678.5 | 425.9 | 91.8% | 2.46 km | True |
| **SS El Faro** | 2015 | NOAA IBTrACS Joaquin | 48.8% | 4,899.4 | 1,304.4 | 647.9 | 90.4% | 8.18 km | True |
| **10-Wreck Aggregate** | — | Physics + CoxPH + Inverse Check | Mean: 83.4% | — | — | — | Mean: 88.2% | Mean: 4.84 km | 100.0% ($P_{80}=100\%$, $P_{50}=70\%$) |

* **Missing-Shipwreck Search Atlas (`cases/missing/*.yaml` → `data/processed/missing_wrecks_atlas.html`, `data/processed/missing_wrecks_search_polygons.geojson`):**
  * ***SS Marine Sulphur Queen* (1963):** `3,382.1 km²` 95% HPD (84.5% SAR, MAP `24.42°N, -82.74°W`, ~573 m depth).
  * ***1715 Plate Fleet Unfound Consort* (*Nieves / El Ciervo*):** `432.9 km²` 95% HPD (91.7% SAR, MAP `27.81°N, -80.41°W`, ~14 m outer barrier reef).
  * ***USS Cyclops AC-4* (1918):** Tier-3 deep-water search envelope → `11,480.8 km²` 95% HPD (70.4% SAR, MAP `19.74°N, -66.73°W`, Puerto Rico Trench).
  * ***USS Sea Hawk SP-2365* (1919):** Moving IBTrACS Category 4 Florida Keys Hurricane track → `2,205.5 km²` 95% HPD (67.2% SAR, MAP `24.45°N, -82.01°W`).
  * ***HMS Atalanta* (1880):** NE departure corridor off Bermuda → `10,352.6 km²` 95% HPD (68.2% SAR, MAP `32.60°N, -64.03°W`).
  * ***SS Sylvia L. Ossa* (1976):** Forward gale drift ∩ USCG lifeboat/oil slick recovery → `2,265.8 km²` 95% HPD (89.6% SAR, MAP `32.22°N, -67.39°W`, ~5,022 m abyssal plain).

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
  * Historical Casualty-Fate & Reef Grounding ($N = 783$, 82.0% NOAA ETOPO/IBTrACS coverage, excluding post-loss `cause_of_loss`): holdout ROC-AUC `0.800` (binary reef grounding) and `0.796` (4-class macro OvR, `RandomForest`).
  * NOAA S-57 Navigation Wreck Hazard ($N = 4,332$, physical seafloor geometry & IBTrACS exposure without raw lat/lon coordinates): 3-class macro OvR ROC-AUC `0.826`, macro-F1 `0.656`, balanced accuracy `0.685` (`HistGradientBoosting`).
* **Supervised Retraining (`src/models/retrain_pipeline.py`):**
  * Holdout Harrell's $C$-index `0.7498` (82.0% real NOAA forcing across 590 train / 193 test vessels), fixed-horizon Brier score `0.1950`, backtracker SAR `97.3%`, Convoy GAT post-2010 IBTrACS validation loss `0.00223` (train `0.00216`), paired-wreck `InverseBacktrackModel` LKP LOOCV `11.32 km` (modern→historical `9.79 km`).

---

## Package Documentation

* Vessel Hydrodynamics & Universal Hull Geometry: [src/profiles/README.md](src/profiles/README.md)
* Environmental Physics Solvers, Data Loaders & Roadstead Graph: [src/modules/README.md](src/modules/README.md)
* Archival NLP Extraction, Quality Judge & Epistemic Priors: [src/agents/README.md](src/agents/README.md)
* Simulation, Inverse Backtracking, Search & Machine Learning Models: [src/models/README.md](src/models/README.md)
* Geodesic Utilities, Search Metrics & Interactive Map Viewer: [src/utils/README.md](src/utils/README.md)
