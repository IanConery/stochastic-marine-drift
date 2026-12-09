# Stochastic Marine Drift (SMD)

A bi-directional fluid dynamics and machine learning framework for reconstructing historical maritime drift trajectories and constraining shipwreck search areas in the Caribbean Basin and Western Atlantic.

The framework couples forward Monte Carlo Lagrangian particle tracking with reverse-time trajectory reconstruction and residual machine learning. Environmental forcing mechanisms—atmospheric wind shear, surface currents, Stokes wave drift, tropical cyclones, and deep-water currents—are decoupled into independent numerical solvers. Combining forward ensembles from a Last Known Position (LKP) with reverse backtracking from independent downstream evidence produces calibrated 2D seafloor probability density maps and 3D descent scatter footprints.

<p align="center">
  <img src="docs/assets/herman_moll_1732_caribbean.jpg" alt="Herman Moll 1732 Map of the West Indies, Trade Winds, and Galleon Routes" width="100%"/>
  <br>
  <em>Historical Reference: Herman Moll (1732), "A Map of the West-Indies or the Islands of America in the North Sea... Explaining also ye Contrary Winds & Trade-Winds, and the Tracts made by the Gallions and Flota from Place to Place." Public Domain, Geographicus / Wikimedia Commons.</em>
</p>

---

## Geographic Scope & Generalization

Although calibrated on the Caribbean Basin, Gulf of Mexico, and Straits of Florida, the physical and statistical formulations are basin-independent.

### Governing Hydrodynamics
Lagrangian leeway drift, Stokes wave mass transport, surface Ekman deflection, 3D water-column descent, and bathymetric grounding constraints rely on general fluid-mechanics equations and can be applied to other basins by substituting regional inputs:
* **Bathymetry**: Replace the ETOPO1/GEBCO regional elevation raster.
* **Oceanographic & Atmospheric Forcing**: Supply regional current, wind, and storm track datasets (e.g., Copernicus CMEMS, ERA5, HYCOM, or IBTrACS sub-basins).
* **Maritime Routes**: Provide regional port, roadstead, and corridor definitions in GeoJSON for the Convoy Graph Attention Network.
* **Survival & Residual Models**: Retrain the Cox Proportional Hazards survival model and drift residual models on regional casualty and drifter observations.

### Calibration Basin Characteristics
The Caribbean and Western Atlantic provide three useful properties for historical calibration:
1. **Archival Record Density**: Over 350 years of documented convoy traffic (*Carrera de Indias*, Royal Navy, French, and Dutch shipping) recorded in the Archivo General de Indias, Admiralty court-martial records, and Lloyd's registers, complemented by NOAA hydrographic charts.
2. **Cyclone Climatology**: Continuous North Atlantic best-track tropical cyclone records in NOAA IBTrACS v04r01 spanning 1851–2026.
3. **Bathymetric Range**: Depths within the study box ($9^\circ\text{N}\text{–}35^\circ\text{N}$, $-98^\circ\text{W}\text{–}-55^\circ\text{W}$) span shallow coral reefs ($2\text{–}10\text{ m}$ in the Florida Keys and Dry Tortugas) to abyssal plains ($>4,600\text{ m}$ in the Crooked Island Passage and Puerto Rico Trench), exercising both shallow grounding filters and deep water-column descent physics.

---

## Methodology

Historical maritime losses from the 17th through 20th centuries rarely have precise abandonment coordinates or timestamps; archival sources depend on dead reckoning, fragmentary logbooks, and qualitative weather descriptions. SMD addresses these boundary-condition limits through four mechanisms:

1. **Decoupled Stochastic Forcing**: Windage (high-frequency turbulence), ocean currents (mesoscale flow), Stokes wave drift, and Holland parametric cyclone vortices are integrated as separate forcing modules with independent uncertainty parameters.
2. **Bi-Directional Spatial Closure**: Forward Monte Carlo drift seeded from archival LKP epistemic priors is intersected via 2D Gaussian KDE ($P_{\text{joint}} \propto P_{\text{fwd}} \cdot P_{\text{bwd}}^{\gamma}$) with reverse Lagrangian backtracking from independent downstream evidence (floating debris recoveries, survivor sightings, or wreckage reports). Reverse backtracking from discovered seafloor wrecks also reconstructs the Surface Point of Sink (SPS) to sample environmental forcing at loss time for survival training.
3. **Continuous Physics-Informed Dynamics**: A PyTorch RK4 Physics-Informed Neural ODE (`PhysicsInformedNeuralODE`) regularizes continuous reverse trajectories with horizontal fluid continuity ($\nabla \cdot \vec{V} \approx 0$) and vessel maximum-speed bounds to constrain reverse-time numerical diffusion.
4. **Hybrid Physics-Guided Residual Learning**: Causal physics drift baselines and ETOPO1 bathymetric elevations are paired with regularized regression (`Ridge`, `LASSO`, `Huber`) and tree ensembles (`RandomForest`, `HistGradientBoosting`) trained strictly out-of-sample (`GroupKFold` by buoy ID or stratified holdout) to correct systematic sub-grid and unmodeled forcing residuals.

---

## Subsystem Architecture

```text
                       Last Known Position & Time
                     (Seeded via Epistemic Priors)
                                   |
         +-------------------------+-------------------------+
         |                         |                         |
         v                         v                         v
+-----------------+       +-----------------+       +-----------------+
|   Wind Module   |       | Surface Current |       |  Extreme Events |
| (Weibull Noise) |       | (Ekman & Stokes)|       | (IBTrACS Tracks)|
+--------+--------+       +--------+--------+       +--------+--------+
         |                         |                         |
         +-------------------------+-------------------------+
                                   |
                                   v
                      +-------------------------+
                      |  Surface Drift Engine   | ---> Bathymetric Collision Check
                      +------------+------------+      (Depth <= Draft -> Grounded)
                                   |
                                   v
                      +-------------------------+
                      |   Foundering Trigger    | ---> Dynamic Hull Fatigue
                      +------------+------------+      Survival Model
                                   |
                                   v
                      +-------------------------+
                      |    Deep Water Column    | ---> 3D Hydrodynamic Descent
                      +------------+------------+      (Terminal Velocity & Glide)
                                   |
                                   v
                      +-------------------------+
                      |   Seafloor Deposition   | ---> Bivariate Gaussian Footprint
                      +-------------------------+      (Ballast Mound vs. Scatter)
```

### Core Components

* **Forward Drift Simulator (`src/models/forward_drift.py`)**: Ensemble Monte Carlo Lagrangian tracker with vessel-archetype leeway coefficients, Ekman/Stokes transport, fetch-limited cyclonic wave scaling, stochastic jibe switching, and a discrete crew state machine (`SAILING_DAMAGED`, `HEAVED_TO`, `JETTISONING_CARGO`, `DERELICT_DEAD_DRIFT`, `GROUNDED_ON_REEF`, `FOUNDERED`).
* **Bi-Directional Search & Spatial Closure (`src/models/bidirectional_search.py`, `src/models/backtrack.py`, `src/models/neural_ode.py`, `src/models/drift_residual.py`)**: Couples forward drift from archival LKP with reverse backtracking from independent downstream observations, a continuous PyTorch RK4 PINN-ODE continuity check, the trained 784-vessel CoxPH foundering survival model, and a bounded climatological drift residual velocity corrector calibrated on NOAA GDP drifters. Evaluates 50%, 80%, and 95% seafloor search contours over NOAA ETOPO1 bathymetry, NOAA AOML monthly surface currents, and NOAA IBTrACS cyclone tracks.
* **Hybrid Residual ML, Clustering & Time-Series (`src/models/hybrid_pipeline.py`, `src/models/classifiers.py`)**: Haversine `DBSCAN` shipwreck corridor clustering, `StandardScaler → PCA → k-means` physical regime discovery, IBTrACS monthly `ARMA`/`SARIMA` cyclone forecasting, `GroupKFold` drift residual regression (`Ridge`, `LASSO`, `Huber`, `RandomForest`, `HistGradientBoosting`), Top-3 physics scenario weighting (`KNN`, `LogisticRegression`, `DecisionTree`, `RandomForest`, `HistGradientBoosting`), sounded-depth residual regression, pre-loss historical casualty-fate classification, and NOAA S-57 navigation hazard classification.
* **Dynamic Foundering Survival Model (`src/models/foundering.py`)**: Cox Proportional Hazards survival model (`lifelines.CoxPHFitter`) with Hierarchical Bayesian partial pooling across vessel macro-archetypes, evaluating hull failure hazard from wave height, wave period, and wind stress.
* **Colonial Convoy Breakdown Network (`src/models/convoy_gnn.py`, `src/modules/roadstead_network.py`)**: Two-layer Graph Attention Network (`GATConv`) over historical Caribbean shipping corridors (21 ports/roadsteads/choke points, 25 routes), trained on pre-2010 IBTrACS storm crossings and empirical corridor wreck density and evaluated out-of-sample on post-2010 storms.
* **Archival Extraction & Epistemic Priors (`src/agents/parser.py`, `src/agents/judge.py`, `src/agents/epistemic.py`)**: OpenAI-compatible LLM extraction interface with a discriminative credibility/grounding judge (`Kev`/`Jev` protocol), deterministic heuristic fallback, and provenance-tier spatial/temporal prior calibration.
* **Environmental Data Loaders, Gazetteer & Multi-Source Catalog (`src/modules/data_loaders.py`, `src/modules/gazetteer.py`, `src/modules/multi_source.py`, `src/modules/wiki_extractor.py`)**: NetCDF bathymetry, AOML surface currents, and IBTrACS best-track loaders with 3D unit-sphere KDTree batch enrichment; a 125-site Caribbean and Western Atlantic maritime gazetteer assigning epistemic uncertainty radii to archival place descriptions while excluding coarse gazetteer points from the charted wreck catalog; Wikipedia XML archive streaming extraction; and five-source shipwreck filtering, coordinate backfill, and spatial/name deduplication.
* **Bathymetric Grounding, Debris Fields & Post-Depositional Dispersal (`src/modules/collision.py`, `src/models/debris_field.py`, `src/models/post_depositional.py`)**: Bilinear bathymetric keel-clearance checking with wave-trough plunge, dual-component Muckelroy ballast/scatter ellipses, and multi-century storm wave orbital velocity and Shields bedload saltation modeling.
* **Historical Benchmark Suite & Retraining Pipeline (`src/models/validation.py`, `src/models/retrain_pipeline.py`)**: Blind evaluation across 10 documented Caribbean/Western Atlantic losses (1622–2015), search projections for 3 undiscovered wrecks, and supervised retraining of the Cox survival model and Convoy GAT on the cleaned historical vessel cohort.

---

## Observational Datasets

Local datasets are cached under `data/raw/` and `data/processed/` (excluded from version control) and generated via the scripts in `scripts/`:

| Dataset | Source | Coverage | Primary Usage |
| :--- | :--- | :--- | :--- |
| **Multi-Source Shipwreck Catalog** | NOAA ENC Direct, NOAA AWOIS, OpenStreetMap, Wikipedia (LLM-cleaned), Wikidata | 5,641 deduplicated marine wrecks ($9^\circ\text{N}\text{–}35^\circ\text{N}$, $-98^\circ\text{W}\text{–}-55^\circ\text{W}$); 1,060 multi-source corroborated; 1,102 directly sounded | Spatial corridor DBSCAN, PCA/k-means regimes, bathymetry depth residual ML, NOAA S-57 hazard classification, GNN corridor density |
| **Historical Vessel Cohort** | Wikimedia dump + Qwen 3.6 27B two-pass extraction + Wikidata/AWOIS/OSM backfill + maritime gazetteer | 784 vessels (644 NOAA-enriched: 229 precise Tier-1 + 415 gazetteer Tiers 2–3; 125 right-censored near-misses) | Conditional casualty analysis, Cox survival retraining, pre-loss casualty-fate classification |
| **Bathymetry Grid** | NOAA CoastWatch ERDDAP ETOPO1 (`caribbean_etopo1.nc`) | 1 arc-minute ($1,681 \times 2,701$), $8^\circ\text{N}\text{–}36^\circ\text{N}$, $-99^\circ\text{W}\text{–}-54^\circ\text{W}$ | Reef grounding checks, 3D descent depth, seafloor slope and distance-to-coast covariates |
| **Surface Current Climatology** | NOAA AOML Global Drifter Program (`drifter_monthlymeans`, Laurindo et al., 2017) | 0.25° monthly grid ($12 \times 113 \times 181$), $U, V, eU, eV$ in m/s | Spatially varying background currents and mesoscale uncertainty in forward/backward drift and S2 physics baseline |
| **Tropical Cyclones** | NOAA NCEI IBTrACS v04r01 (`ibtracs.NA.list.v04r01.csv`) | 76,457 Caribbean/W-Atlantic track points (1,936 storms, 1851–2026); 2,112 monthly rows | Monthly ARMA/SARIMA forecasting, historical storm forcing, GNN storm-crossing labels |
| **Ocean Drift Trajectories** | NOAA AOML Global Drifter Program (`drifter_6hour_qc`, 2023–2025) | 145,820 6-hourly QC fixes → 6,004 non-overlapping 24h drift legs across 226 buoys (4,826 undrogued, 148 active cyclone) | Causal physics drift baselines, buoy-grouped residual drift ML, scenario weighting |

### Reproducing the Datasets

All public observational datasets (NOAA ETOPO1 bathymetry, NOAA AOML monthly surface currents, NOAA IBTrACS tracks, NOAA AWOIS, NOAA ENC Direct, Wikidata, OpenStreetMap, and NOAA GDP drifters) can be fetched and merged with a single command:

```bash
# Preview the pipeline without downloading
python scripts/reproduce_data.py --dry-run

# Fetch public raw datasets (skips already-cached files unless --force is passed) and build processed CSV/GeoJSON files
python scripts/reproduce_data.py

# Optional: also retrain survival/GNN weights and execute all six notebooks
python scripts/reproduce_data.py --with-retrain --with-notebooks
```

Individual data fetchers can also be run standalone:
* `python scripts/fetch_environmental_data.py` — NOAA ETOPO1 NetCDF, NOAA IBTrACS North Atlantic CSV, and NOAA AOML monthly surface current NetCDF.
* `python scripts/fetch_external_wrecks.py` — NOAA AWOIS, NOAA ENC Direct, Wikidata SPARQL, and OpenStreetMap Overpass snapshots.
* `python scripts/fetch_noaa_gdp_drifters.py` — NOAA AOML 6-hourly drifter trajectories and paired 24-hour drift legs.
* `python scripts/merge_multi_source_wrecks.py` — Deduplicated shipwreck catalog and monthly IBTrACS time series.

To include the archival Wikipedia vessel cohort (`data/processed/clean_shipwrecks.*`), extract candidate articles from a local Wikipedia XML dump and run the two-pass LLM cleaner against an OpenAI-compatible endpoint before running `reproduce_data.py`:

```bash
python -m src.modules.wiki_extractor --dump /path/to/enwiki-latest-pages-articles.xml.bz2 --out data/raw
python scripts/run_local_cleaner.py --input data/raw/wikipedia_maritime_extracts.jsonl --base-url http://localhost:8080/v1 --model qwen3.6
python scripts/reproduce_data.py
```

---

## Analysis Notebooks (`notebooks/`)

Six reproducible Jupyter notebooks cover exploratory analysis, unsupervised regimes, climatology forecasting, residual modeling, bi-directional shipwreck search, and classification (generated via `scripts/build_notebooks.py`):

1. **[01_shipwreck_catalog_eda.ipynb](notebooks/01_shipwreck_catalog_eda.ipynb)** — Five-source provenance breakdown, Caribbean spatial depth distribution, covariate correlation matrix, sounded vs. ETOPO1 comparison, and conditional casualty tables.
2. **[02_spatial_corridors_and_regimes.ipynb](notebooks/02_spatial_corridors_and_regimes.ipynb)** — Haversine `DBSCAN` coastal shipwreck corridors (11 clusters + 694 isolated offshore sites) and `StandardScaler → PCA → k-means` physical regimes (5 regimes; 97.1% variance in 5 PCs).
3. **[03_cyclone_climatology_forecasting.ipynb](notebooks/03_cyclone_climatology_forecasting.ipynb)** — 1851–2026 IBTrACS monthly cyclone energy decomposition, ADF stationarity ($p < 0.0001$), `ACF`/`PACF`, and out-of-sample 2015–2025 `ARMA(2,0,1)` / `SARIMA` holdout forecasts.
4. **[04_drift_and_bathymetry_residual_models.ipynb](notebooks/04_drift_and_bathymetry_residual_models.ipynb)** — Top-3 causal physics baselines vs. `Ridge`, `LASSO`, and `Huber` residual models on 6,004 NOAA GDP drift legs (`GroupKFold` by buoy) and 1,102 sounded shipwrecks (in-fold regime features).
5. **[05_historical_bidirectional_search.ipynb](notebooks/05_historical_bidirectional_search.ipynb)** — Coupled Forward ∩ Backward Bayesian KDE closure over NOAA ETOPO1 and IBTrACS across 10 documented historical wrecks (1622–2015) and 3 missing-shipwreck search projections (*SS Marine Sulphur Queen*, *1715 Fleet Consort*, *USS Cyclops*).
6. **[06_scenario_weighting_and_fate_classification.ipynb](notebooks/06_scenario_weighting_and_fate_classification.ipynb)** — Calibrated Top-3 scenario rankers (`KNN`, `LogisticRegression`, `DecisionTree`, `RandomForest`, `HistGradientBoosting`), tree-ensemble drift residuals, pre-loss historical fate classification, and NOAA S-57 navigation hazard classification.

---

## Repository Structure

```text
stochastic-marine-drift/
├── data/
│   ├── raw/                  # Bathymetry rasters, IBTrACS tracks, drifter snapshots, external registries
│   ├── processed/            # Deduplicated wreck catalogs, drift legs, trained artifacts, GeoJSON exports
│   └── networks/             # Caribbean convoy and roadstead graph (GeoJSON)
├── src/
│   ├── profiles/             # Vessel hydrodynamic profiles and macro-archetype presets
│   │   ├── vessel_class.py   # VesselProfile dataclass and leeway definitions
│   │   └── presets.py        # Calibrated historical and modern vessel parameters
│   ├── modules/              # Environmental physics solvers and observational data loaders
│   │   ├── data_loaders.py   # NOAA ETOPO1 NetCDF, AOML currents & IBTrACS loaders + KDTree enrichment
│   │   ├── gazetteer.py      # 125-site Caribbean/W-Atlantic maritime gazetteer with epistemic tiers
│   │   ├── multi_source.py   # Five-source shipwreck ingestion, filtering, backfill & deduplication
│   │   ├── wind.py           # Wind decomposition, Weibull turbulence & coastal breeze
│   │   ├── current.py        # Multi-depth current interpolation and Ekman shear
│   │   ├── stokes.py         # Wave mass transport (Stokes drift)
│   │   ├── deep_water.py     # 3D descent/ascent physics and hydrodynamic glide
│   │   ├── extreme_event.py  # Parametric Holland cyclonic storm vortex model
│   │   ├── collision.py      # Bilinear bathymetric grounding filter
│   │   ├── wiki_extractor.py # Streaming parser for Wikipedia XML dumps
│   │   └── roadstead_network.py # Historical roadstead & convoy routing graph builder
│   ├── agents/               # Archival text extraction and epistemic uncertainty calibration
│   │   ├── parser.py         # Unstructured logbook parameter extractor
│   │   ├── judge.py          # Kev/Jev System-One grounding & credibility judge
│   │   ├── train_domain_model.py # DoRA fine-tuning scaffold for historical extraction
│   │   └── epistemic.py      # Source reliability tiering and prior covariance
│   ├── models/               # Simulation, bi-directional search, survival, GNN & residual ML
│   │   ├── forward_drift.py  # Monte Carlo surface drift, reef grounding & 3D descent engine
│   │   ├── backtrack.py      # Discrete Lagrangian reverse-time backtracker
│   │   ├── bidirectional_search.py # Forward ∩ Backward 2D KDE closure over ETOPO1/AOML/IBTrACS
│   │   ├── drift_residual.py # Climatological residual velocity corrector trained on NOAA GDP drifters
│   │   ├── neural_ode.py     # Continuous Physics-Informed Neural ODE (RK4)
│   │   ├── hybrid_pipeline.py # DBSCAN/PCA/k-means, IBTrACS ARMA/SARIMA, residual regression
│   │   ├── classifiers.py    # Top-3 scenario rankers, tree-ensemble residuals & casualty classifiers
│   │   ├── foundering.py     # Cox PH survival model with Bayesian partial pooling
│   │   ├── convoy_gnn.py     # Graph Attention Network (GAT) on IBTrACS storm crossings
│   │   ├── debris_field.py   # Bivariate Gaussian artifact scatter generator
│   │   ├── post_depositional.py # Post-depositional storm dispersal & site formation
│   │   ├── validation.py     # 10-wreck historical benchmark & 3 missing-wreck search suite
│   │   └── retrain_pipeline.py # Supervised retraining on cleaned vessel cohort
│   └── utils/                # Geodesic conversions and search-theory evaluation metrics
│       ├── geo.py            # Haversine distance, bearings, and metric coordinate offsets
│       └── metrics.py        # Containment probability and Search Area Reduction (SAR)
├── scripts/                  # Data fetchers, multi-source merger, LLM cleaner & notebook builder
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

### 1. Historical Bi-Directional Validation (`src/models/validation.py`)

Ten documented Caribbean and Western Atlantic losses (1622–2015; depths from 4 m to 4,600 m) are evaluated over NOAA ETOPO1 bathymetry, NOAA AOML monthly surface currents, NOAA IBTrACS cyclones (for post-1851 events), the trained 784-vessel CoxPH survival model (`foundering_model.pkl`), and the NOAA GDP climatological drift residual corrector (`drift_residual_model.pkl`), blind to seafloor ground truth during forward drift and downstream-evidence backtracking:

| Historical Target | Year | Storm Forcing | Seafloor Term. % | Pred. Depth (m) | Forward 95% ($\text{km}^2$) | Joint 95% ($\text{km}^2$) | Joint SAR % | Centroid Err | $P_{95}$ |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Nuestra Señora de Atocha** | 1622 | 1622 Hurricane (archival) | 100.0% term. | 16.5 | 729.1 | 483.3 | 88.8% | 6.58 km | True |
| **Santa Margarita** | 1622 | 1622 Hurricane (archival) | 100.0% term. | 15.8 | 827.7 | 475.8 | 89.0% | 7.23 km | True |
| **Urca de Lima (1715 Fleet)** | 1715 | 1715 Hurricane (archival) | 100.0% term. | 11.0 | 580.5 | 386.9 | 91.0% | 5.45 km | True |
| **HMS Looe** | 1744 | 1744 Gale (archival) | 97.5% grounded | 8.7 | 498.3 | 345.8 | 85.7% | 7.07 km | True |
| **HMS Fowey** | 1748 | Coastal trade drift | 10.0% grounded | 113.6 | 681.5 | 376.9 | 84.5% | 1.40 km | True |
| **El Cazador** | 1784 | 1784 Winter Gulf storm | 98.8% foundered | 144.3 | 1,758.0 | 1,758.0 | 81.9% | 10.81 km | True |
| **SS Central America** | 1857 | NOAA IBTrACS 1857-09-12 | 100.0% foundered | 1,871.7 | 1,354.0 | 860.7 | 87.2% | 8.08 km | True |
| **RMS Rhone** | 1867 | NOAA IBTrACS 1867-10-29 | 97.5% grounded | 6.4 | 484.6 | 304.2 | 87.5% | 4.27 km | True |
| **SS Valbanera** | 1919 | NOAA IBTrACS 1919-09-10 | 85.0% term. | 16.0 | 886.8 | 496.6 | 90.5% | 5.88 km | True |
| **SS El Faro** | 2015 | NOAA IBTrACS Joaquin | 61.2% foundered | 4,892.4 | 958.2 | 729.6 | 89.2% | 13.18 km | True |
| **10-Wreck Aggregate** | — | Full Coupled (Physics + CoxPH + Residual) | Mean: 85.0% | — | — | — | Mean: 87.5% | Mean: 6.99 km | 100.0% ($P_{80}=90\%$, $P_{50}=40\%$) |

* **Missing-Shipwreck Search Projections (`data/processed/missing_wrecks_search_polygons.geojson`):**
  * ***SS Marine Sulphur Queen* (1963):** Forward `4,970 km²` ∩ Backward from USCG Key West debris → `2,992 km²` (86.3% SAR, 61.2% foundered, MAP `24.59°N, -82.50°W`, ~382 m depth).
  * ***1715 Plate Fleet Unfound Consort* (*Nieves / El Ciervo*):** 100% terminated along Vero–Sebastian ETOPO1 barrier reef → `675 km²` (87.1% SAR).
  * ***USS Cyclops AC-4* (1918):** Tier-3 epistemic deep-water search corridor → `7,754 km²` (80.0% SAR, 3.8% foundered in Puerto Rico Trench).

### 2. Hybrid Physics-Guided ML, Time-Series & Survival Results

* **NOAA GDP 24h Ocean Drift (4,541 train / 1,463 test legs; 56 held-out buoys, `GroupKFold`):**
  * Naive Zero-Drift LKP: `21.39 km` mean ($R^2 = -0.011$)
  * Physics Climatological Currents (`S2`, NOAA AOML 0.25° grid): `20.94 km` ($R^2 = 0.057$)
  * Physics Top-3 Equal Mean: `12.73 km` ($R^2 = 0.643$)
  * Physics Single Best (`S1`): `10.79 km` ($R^2 = 0.724$)
  * Weighted Top-3 Physics (`HistGradientBoosting` ranker): `10.74 km` ($P_{95} = 25.16\text{ km}$)
  * Weighted Physics + Polynomial Ridge Residual: `9.74 km` ($R^2 = 0.740$)
  * Weighted Physics + Random Forest / GBDT Residual: `9.55 km` mean / `7.55 km` median (`GBDT`: `9.57 km`, $P_{95} = 23.73\text{ km}$, $R^2 = 0.771$, −55.4% vs. Naive)
* **Sounded Shipwreck Bathymetry Residual ($N = 1,102$ directly sounded wrecks, in-fold PCA/k-means):**
  * Train Median Baseline: $R^2_{\log} = -0.002$ (MAE `33.6 m`)
  * ETOPO1 Only: $R^2_{\log} = 0.096$ (MAE `28.4 m`)
  * ML-Only (no ETOPO1): $R^2_{\log} = 0.401$
  * Hybrid (ETOPO1 + In-Fold Regime PCA/k-means + Residual Poly-Ridge): $R^2_{\log} = 0.636$, median error `2.69 m`, MAE `21.88 m`
* **NOAA IBTrACS Monthly Cyclone Energy (1950–2014 train → 2015–2025 holdout, 132 months):**
  * Seasonal Climatology Baseline: $\text{RMSE}_{\log 1p} = 0.9916$ ($R^2 = 0.6594$)
  * Deseasonalized `ARMA(2,0,1)`: $\text{RMSE}_{\log 1p} = 0.9709$ ($R^2 = 0.6734$)
* **Casualty & Navigation Hazard Classification:**
  * Historical Pre-Loss Reef Grounding ($N = 784$, 82.1% NOAA ETOPO1/IBTrACS coverage, excluding post-loss `cause_of_loss`): holdout ROC-AUC `0.800` (binary) and `0.782` (4-class macro OvR).
  * NOAA S-57 Navigation Wreck Hazard ($N = 4,332$, ETOPO1 + IBTrACS covariates): 3-class macro OvR ROC-AUC `0.713`, balanced accuracy `0.543`.
* **Supervised Survival, Convoy GNN & Drift Residual Retraining (`src/models/retrain_pipeline.py`, `src/models/drift_residual.py`):**
  * Holdout Harrell's $C$-index `0.7673` (82.1% real NOAA forcing across 590 train / 194 test vessels), fixed-horizon Brier score `0.1935`, backtracker SAR `97.1%`, Convoy GAT post-2010 IBTrACS validation loss `0.00142` (train `0.00121`), climatological drift residual velocity corrector holdout $R^2$ lift `0.0571 → 0.0961` (`P95` error `46.52 → 44.87 km` on held-out buoys).

---

## Package Documentation

* Vessel Hydrodynamics & Macro-Archetype Taxonomy: [src/profiles/README.md](src/profiles/README.md)
* Environmental Physics Solvers, Data Loaders & Roadstead Graph: [src/modules/README.md](src/modules/README.md)
* Archival NLP Extraction, Quality Judge & Epistemic Priors: [src/agents/README.md](src/agents/README.md)
* Simulation, Bi-Directional Search & Machine Learning Models: [src/models/README.md](src/models/README.md)
* Geodesic Utilities & Search Theory Metrics: [src/utils/README.md](src/utils/README.md)
