# Stochastic Marine Drift (SMD)

**Stochastic Marine Drift (SMD)** is an open-source ocean physics and machine learning toolkit for reconstructing how disabled ships drift, founder, and settle on the seafloor—and for narrowing down where to search for lost historical shipwrecks.

Built and validated across the Caribbean, Gulf of Mexico, and Western Atlantic (and adaptable to any ocean basin by swapping regional depth and weather grids), SMD turns uncertain historical records into ranked seafloor search zones, debris-field estimates, GeoJSON survey polygons, and standalone interactive HTML maps.

<p align="center">
  <img src="docs/assets/herman_moll_1732_caribbean.jpg" alt="Herman Moll 1732 Map of the West Indies, Trade Winds, and Galleon Routes" width="100%"/>
  <br>
  <em>Herman Moll (1732), "A Map of the West-Indies or the Islands of America in the North Sea... Explaining also ye Contrary Winds & Trade-Winds, and the Tracts made by the Gallions and Flota from Place to Place." Public Domain, Wikimedia Commons.</em>
</p>

---

## Why Finding Historical Shipwrecks Is Hard

When a ship disappeared in the 17th, 18th, or 19th century—or lost power inside a modern hurricane—records rarely give exact sinking coordinates:

1. **Uncertain Starting Positions**: Colonial logbooks, survivor testimonies, and distress calls rely on dead reckoning under overcast skies—especially before marine chronometers (~1780), when celestial latitude was fairly tight while dead-reckoning longitude stretched tens of miles east–west—often leaving thousands of square kilometers of open water to search.
2. **Surface Drift & Seamanship Before Sinking**: A dismasted galleon or disabled steamer does not sink where trouble starts. Before losing steerage, crews try to claw off dangerous lee shores or bear away toward sheltered hurricane roadsteads; once overwhelmed, high upper decks and rigging act like a sail ("windage") while deep keels catch ocean currents, tides, and storm waves for hours—with freeboard shrinking, masts snapping, or bow anchors dragging across shallow approaches—before the hull grounds on a reef or floods and sinks.
3. **Underwater Drift in Deep Water**: In water 1,000 to 5,000 meters deep, a heavy ship takes 10 to 25 minutes to reach the bottom, gliding laterally (or breaking into bow and stern sections) and riding subsurface eddy currents hundreds of meters—or several kilometers—away from where it left the surface.
4. **Centuries of Seafloor Storm Scatter & Changing Sea Levels**: In shallow water, heavy ballast stones and cannons anchor near the initial impact point, while passing hurricanes over the next several centuries push lighter hull timbers and artifacts across the seabed—and sea levels 250–400 years ago sat roughly 30 to 40 centimeters lower across shallow coral flats than today.

---

## How Forward and Backward Search Work Together

Instead of relying on a single simulation direction, SMD approaches shipwreck localization the way you verify a math problem—working the physics **forward** from where the vessel was last seen and **backward** from downstream clues and seafloor physics, keeping only the region where both directions agree.

<p align="center">
  <img src="docs/assets/forward_backward_explainer.png" alt="Forward Drift, Backward Cross-Checking, and Combined Search Contours on Nuestra Senora de Atocha (1622)" width="100%"/>
</p>

1. **Forward Search (From Last Known Position to the Seafloor)**:
   Starting from the vessel's Last Known Position (widened according to how reliable the historical source is), the simulator releases an ensemble of virtual vessels into historical winds, moving hurricane wind fields, surface currents, shelf tides, and storm waves. Each virtual hull responds according to its physical dimensions—above-water sail/hull area, underwater keel area, draft, and weight—until it either strikes a shallow reef on high-resolution seafloor charts or floods and descends through 3D deep-ocean currents to the seabed.
2. **Backward Search & Inverse Cross-Checking**:
   * **Rewinding Downstream Clues**: When survivors, lifeboats, or floating wreckage were spotted hours or days later, a reverse-time particle model rewinds those sightings backward against the winds, waves, and currents (respecting coastlines and islands) to estimate where the wreckage entered the water.
   * **Closed-Loop Seafloor Verification**: Even when no floating debris was ever recovered, an inverse model trained on discovered shipwrecks tests every candidate square of seafloor backward in time—checking whether a ship resting at that depth and location would rewind cleanly back to the reported distress position under the storm's winds and currents.
3. **Combined Search Zones, Prior Surveys & Debris Field**:
   Combining the forward and backward probability maps—and discounting boxes already swept clean by prior sonar or magnetometer surveys—produces nested **50%, 80%, and 95% search zones** (the smallest seafloor areas containing 50%, 80%, and 95% of the total probability), a single highest-probability **Predicted Resting Place**, and an estimated **storm-scatter debris ellipse** showing which way subsequent hurricanes would push lighter artifacts.

> **Looking for the fluid-mechanics equations and statistical derivations?**
> All governing equations, hull windage ratios, 3D descent integrals, neural ODE regularizers, and cross-validation details are documented in [**docs/methodology.md**](docs/methodology.md) and [**docs/benchmarks_and_data.md**](docs/benchmarks_and_data.md).

---

## Predicted Wreck Sites vs. Historical Discovery Expeditions

To test whether the model meaningfully improves upon real-world search areas without "peeking" at the answers, I withheld 10 well-documented shipwrecks (spanning 1622 to 2015 and depths from 4 meters to 4,694 meters) from all model calibration and ran the search engine blind using only pre-discovery historical information.

The figure below compares four elements on real seafloor bathymetry: **(1) the actual seafloor wreck site**, **(2) my model's predicted resting place**, **(3) my 50%/80%/95% search zones**, and **(4) the historical search zone surveyed when each wreck was pursued or discovered**.

<p align="center">
  <img src="docs/assets/historical_vs_model_search.png" alt="Comparison of Actual Wreck Sites, Predicted Resting Places, Model Search Zones, and Historical Discovery Expedition Grids" width="100%"/>
</p>

| Shipwreck | Depth | Historical Expedition / Prior Search Zone | My 95% Search Zone | My 50% Core Zone | Peak Prediction Error | Takeaway |
| :--- | :---: | :--- | :---: | :---: | :---: | :--- |
| ***SS Central America* (1857)** | `2,200 m` | `~3,626 km²` (`1,400 sq mi`) 1986 side-scan sonar survey box (Columbus-America expedition) | **`584 km²`** | **`145 km²`** | **`9.01 km`** | **6.2× smaller** than the 1986 sonar grid; actual wreck lies inside my 95% search zone |
| ***Nuestra Señora de Atocha* (1622)** | `17 m` | `~610 km²` Marquesas / Quicksands salvage corridor searched from 1970–1985 (after earlier searches 100+ km east) | **`443 km²`** | **`107 km²`** | **`2.77 km`** | Using `~90 m` Marquesas reef bathymetry, lands `2.77 km` from the primary ballast mound (inside my 50% core) and captures the Hawk Channel storm-scatter trail |
| ***El Cazador* (1784)** | `91 m` | `9,690 km²` (`30 nmi`) coastal uncertainty zone; unfound by 1784 Spanish searches, snagged by a trawler in 1993 | **`1,526 km²`** | **`324 km²`** | **`6.53 km`** | Shrinks the open-shelf search area by **`84.3%`** and places the wreck inside my 50% core zone |
| ***SS El Faro* (2015)** | `4,694 m` | `~343 km²` (`100 sq nmi`) USNS *Apache* sonar box guided by modern minute-by-minute satellite GPS fixes (`6,735 km²` archival-equivalent circle) | **`526 km²`** | **`114 km²`** | **`10.08 km`** | Using daily 3D HYCOM eddy currents with broader archival-style uncertainty, overlaps *Apache*'s deep Bahamas corridor (`-92.2%` area) |

---

## Backward Modeling: Reconstructing Surface Sinking Coordinates (SPS)

Why train a backward model on wrecks that have already been found?

Modern 20th- and 21st-century shipwrecks often have **both** a confirmed hydrographic sonar position on the seafloor **and** a documented **Surface Point of Sink (SPS)** or distress **Last Known Position (LKP)** recorded by Coast Guard or naval logs, along with known vessel blueprints and historical weather reanalysis. By expressing every ship through universal physical traits—how large a "sail" its hull and rigging present above the waterline ($\sqrt{A_{\text{above}} / A_{\text{below}}}$) and its displacement weight—drift relationships learned on modern wrecks transfer directly to 17th–19th century wooden sailing vessels.

<p align="center">
  <img src="docs/assets/sps_backtrack_accuracy.png" alt="Backward Model Validation: Estimated vs. Actual Surface Sinking (SPS) and Origin Coordinates" width="100%"/>
</p>

* **Rapid-Plunge `SPS` Wrecks (`47` wrecks, `2 m` to `1,524 m` depth)**: When a vessel sinks rapidly at a reported surface fix (green markers in Panel A, including *U-166* and *SS Robert E. Lee* nearly a mile deep in the Gulf of Mexico), the horizontal gap between the surface report and the seafloor wreck combines underwater current/glide drift during the plunge with surface-fix uncertainty.
* **Surface-Drifting Losses**: When a disabled ship drifts for hours before sinking (blue circles vs. orange backtracked triangles in Panel A, and paired bars in Panel B), rewinding from the seafloor wreck using hull windage, daily eddy currents, and sub-daily winds cuts median out-of-sample surface-origin error by **`60%`** (`6.28 km` naive baseline down to **`2.49 km` median / `4.16 km` mean** across Leave-One-Wreck-Out testing on 55 calibration wrecks up to `1,960 m` depth, `1.83 km` blind-holdout backtrack error across 13 withheld NOAA AWOIS wrecks, and `23.1 km` down to `4.5 km` on deep-water *HMS Bounty*).
* **Cross-Century Transfer**: Training the inverse model strictly on 20th-century steel ships and testing it blind on pre-1900 wooden and iron sailing vessels reduces surface-origin error (`5.83 km` $\rightarrow$ **`4.64 km`**) without adjusting a single historical parameter.

---

## Overall Validation & Unfound Shipwreck Projections

Across both historical shipwrecks and modern instrumented ocean buoys, every model component is tested strictly out-of-sample:

<p align="center">
  <img src="docs/assets/benchmark_comparison.png" alt="Search Area Reduction Across 10 Historical Shipwrecks and 24-Hour NOAA Ocean Drifter Error Reduction" width="100%"/>
</p>

* **10 Withheld Historical Shipwrecks (1622–2015)**:
  * **9 out of 10 (`90%`)** actual wreck sites fall inside my 95% search zone (7 out of 10 inside the 80% zone; **6 out of 10 inside the 50% core**). The single boundary miss, *Urca de Lima* (1715), landed in 4 meters of surf just `2.51 km` shoreward of my narrow `236 km²` offshore contour.
  * Average search area reduction is **`89.5%`** (shrinking thousands of square kilometers down to surveyable corridors), with an average peak distance error of **`5.62 km`** (*Atocha* `2.77 km`, *Urca de Lima* `2.51 km`, *RMS Rhone* `3.28 km`, *SS Valbanera* `3.95 km`).
* **13 Strictly Blind NOAA Hydrographic Survey Holdouts**:
  * Tested on 13 high-precision NOAA wire-drag, multibeam, and side-scan sonar wrecks never used during development or tuning, **13 out of 13 (`100%`)** fall inside the 95% search zone, with a **`1.83 km`** inverse backtrack error (vs. `1.94 km` naive) and **`~75%`** search area reduction.
* **1,463 Unseen 24-Hour NOAA Ocean Drifter Buoy Tracks (`56` held-out buoys)**:
  * Combining ocean current, wind, and wave physics with residual machine learning (`RandomForest` / `HistGradientBoosting`) lowers 24-hour open-ocean drift error by **`55.2%`** (`21.39 km` $\rightarrow$ **`9.58 km`**, $R^2 = 0.770$).

### Projections for 12 Unfound Historical Shipwrecks (1551–1976)

Running the validated pipeline on twelve curated dossiers for vessels that remain unlocated (`cases/missing/<case_id>/`) produces per-case forensic write-ups (`README.md`), static and interactive maps (`search_contours.png`, `search_map.html`), GeoJSON survey polygons, and a unified zero-backend interactive web explorer ([`docs/explorer/index.html`](docs/explorer/index.html)):

<p align="center">
  <img src="docs/assets/missing_wrecks_basin_map.png" alt="Caribbean Basin and Florida Straits Map of Predicted Resting Positions and 95% Search Zones for Twelve Unfound Shipwrecks" width="100%"/>
</p>

| # | Unfound Vessel | Year | Loss Region | Naive Area | My 95% Search Zone | Area Reduction | Highest-Probability Peak | Case Folder |
| :-: | :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| **1** | ***1715 Plate Fleet Consort*** (*Nieves / El Ciervo*) | 1715 | Treasure Coast shelf, Florida | `5,215 km²` | **`370 km²`** | **`92.9%`** | `27.87°N, 80.42°W` | [Dossier & Analysis](cases/missing/plate_fleet_1715_consort/README.md) |
| **2** | ***USS Sea Hawk (SP-2365)*** | 1919 | Florida Keys Hurricane corridor | `6,735 km²` | **`1,816 km²`** | **`73.0%`** | `24.46°N, 81.86°W` | [Dossier & Analysis](cases/missing/uss_sea_hawk_1919/README.md) |
| **3** | ***SS Marine Sulphur Queen*** | 1963 | SW Florida Straits / Dry Tortugas slope | `21,820 km²` | **`3,359 km²`** | **`84.6%`** | `24.52°N, 82.96°W` | [Dossier & Analysis](cases/missing/marine_sulphur_queen_1963/README.md) |
| **4** | ***USS Cyclops (AC-4)*** | 1918 | Northern Puerto Rico Trench approach | `38,791 km²` | **`7,182 km²`** | **`81.5%`** | `19.78°N, 66.65°W` | [Dossier & Analysis](cases/missing/uss_cyclops_1918/README.md) |
| **5** | ***SS Sylvia L. Ossa*** | 1976 | Sargasso Sea, west of Bermuda | `21,820 km²` | **`2,739 km²`** | **`87.4%`** | `32.09°N, 67.44°W` | [Dossier & Analysis](cases/missing/ss_sylvia_l_ossa_1976/README.md) |
| **6** | ***HMS Atalanta*** | 1880 | North Atlantic / Bermuda gale corridor | `32,596 km²` | **`9,697 km²`** | **`70.3%`** | `32.58°N, 63.97°W` | [Dossier & Analysis](cases/missing/hms_atalanta_1880/README.md) |
| **7** | ***San Miguel*** (*1551 Treasure Nao*) | 1551 | Northern Hispaniola shelf, Puerto Plata | `8,448 km²` | **`1,641 km²`** | **`80.6%`** | `19.92°N, 70.96°W` | [Dossier & Analysis](cases/missing/san_miguel_1551/README.md) |
| **8** | ***Nuestra Señora del Juncal*** | 1631 | Outer Campeche Bank north of Cayo Arcas | `11,034 km²` | **`3,260 km²`** | **`70.5%`** | `20.56°N, 91.82°W` | [Dossier & Analysis](cases/missing/nuestra_senora_del_juncal_1631/README.md) |
| **9** | ***Santísima Trinidad*** (*1711 Galleon*) | 1711 | Northern Cuban slope east of Havana | `13,200 km²` | **`4,027 km²`** | **`69.5%`** | `23.40°N, 82.15°W` | [Dossier & Analysis](cases/missing/santisima_trinidad_1711/README.md) |
| **10** | ***HMS Persian*** (*1809 Brig-Sloop*) | 1813 | Silver Bank margin north of Hispaniola | `6,735 km²` | **`3,162 km²`** | **`53.1%`** | `20.57°N, 69.87°W` | [Dossier & Analysis](cases/missing/hms_persian_1813/README.md) |
| **11** | ***SS Cubadist*** | 1920 | Gulf Stream wall SSW of Diamond Shoals | `8,448 km²` | **`3,394 km²`** | **`59.8%`** | `33.58°N, 75.83°W` | [Dossier & Analysis](cases/missing/ss_cubadist_1920/README.md) |
| **12** | ***I'm Alone*** (*1923 Rum-Runner*) | 1929 | Deep central Gulf of Mexico off Louisiana | `6,207 km²` | **`2,609 km²`** | **`58.0%`** | `25.93°N, 90.74°W` | [Dossier & Analysis](cases/missing/im_alone_1929/README.md) |

> *Note: If you use these search coordinates to go out and actually find one of these ships, don't forget to kick me a finder's fee.*

---

## Quickstart: Running a Shipwreck Search

Every search case is stored as an easy-to-read YAML file under [`cases/missing/`](cases/missing/) or [`cases/benchmarks/`](cases/benchmarks/). You can run an existing case, generate a multi-wreck interactive map in your browser, or draft a new case file automatically from a ship's name, a Wikipedia/archival URL, or a text document:

```bash
# 1. Run a single missing-wreck case folder and export GeoJSON polygons + an interactive HTML map
python scripts/run_search.py cases/missing/marine_sulphur_queen_1963 \
  --html data/processed/msq_search.html \
  --geojson data/processed/msq_search.geojson

# 2. Rebuild all 12 missing-wreck folders (README.md, search_contours.png, search_map.html)
#    and the 22-case zero-backend Interactive Storm & Wreck Web Explorer:
python scripts/build_case_packages.py
python scripts/build_web_explorer.py

# 3. Run all 10 historical benchmark cases and print localization accuracy
python scripts/run_search.py --all-benchmarks \
  --html data/processed/historical_benchmarks_atlas.html

# 4. Draft an auditable YAML case file from the vessel catalog / AGI colonial archive, a web URL, or notes
python scripts/run_search.py --draft-name "Nuestra Senora del Juncal" --save-dossier cases/draft_juncal.yaml
python scripts/run_search.py --draft-url "https://en.wikipedia.org/wiki/USS_Sea_Hawk" --save-dossier cases/draft_seahawk.yaml
```

Opening [`docs/explorer/index.html`](docs/explorer/index.html) (or any generated `.html` map) in a browser launches a zero-backend interactive explorer with ocean bathymetry basemaps, an animated storm-track and drift time slider, client-side negative-survey simulation, forensic case notes, custom GeoJSON overlay support, and one-click coordinate copying.

---

## Installation & Data Setup

### 1. Environment Installation

**Conda / Mamba (Recommended)** — handles native geospatial libraries (`GDAL`, `GEOS`, `PROJ`, `netCDF4`, `Cartopy`) automatically:

```bash
git clone <repository-url>
cd stochastic-marine-drift

conda env create -f environment.yml
conda activate smd-drift
pytest
```

**Python `venv` + `pip`** — install system geospatial headers (`libgdal-dev`, `libgeos-dev`, `libproj-dev`, `libnetcdf-dev`) first:

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
pytest
```

### 2. Fetching Public Ocean & Shipwreck Datasets

All public datasets—NOAA 1/3-arc-second (`~10 m`) CUDEM surf-zone DEMs, 3-arc-second (`~90 m`) Coastal Relief Model reef tiles, 30-arc-second ETOPO 2022 bathymetry, NOAA ENC S-57 + Natural Earth coral reef-crest polygons, Natural Earth 10m coastlines, NOAA AOML surface currents, HYCOM 3D currents, NOAA IBTrACS hurricane tracks (1851–2026), ERA5 / ECMWF ERA5-Wave directional swell & Stokes drift (1950–present), NOAA 20CRv3 & NOAA ICOADS 1800–1939 digitized shipboard weather logs, WWII U-Boat *Kriegstagebücher* + BOEM deep-water ROV shipwreck surveys, NOAA Global Drifter Program buoy tracks, and the 5,647-wreck multi-source catalog—can be fetched and built with one script:

```bash
# Preview what will be fetched or built
python scripts/reproduce_data.py --dry-run

# Download public datasets (skips files already present locally) and build processed catalogs
python scripts/reproduce_data.py

# Optional: also retrain survival/inverse/graph models and execute all 6 Jupyter notebooks
python scripts/reproduce_data.py --with-retrain --with-notebooks

# Regenerate the static documentation charts in docs/assets/
python scripts/generate_doc_figures.py
```

---

## Technical Reference & Documentation Map

For graduate-level physical derivations, full numerical benchmark tables, and subsystem details:

* **Mathematical & Physical Methodology**: [docs/methodology.md](docs/methodology.md) — Universal hull windage scaling, RK2 surface drift, harmonic tides, Stokes drift, moving Holland cyclone vortices, 3D baroclinic descent/ascent, paired-wreck inverse verification, PINN-ODE regularization, and 2D KDE spatial closure.
* **Datasets, Validation Protocols & Full Benchmark Tables**: [docs/benchmarks_and_data.md](docs/benchmarks_and_data.md) — Provenance of all 8 observational datasets, anti-leakage cross-validation design, per-wreck historical metrics, and ML/time-series benchmarks.
* **Reproducible Jupyter Notebooks (`notebooks/`)**:
  1. [01_shipwreck_catalog_eda.ipynb](notebooks/01_shipwreck_catalog_eda.ipynb) — Six-source shipwreck catalog exploration (`5,647` wrecks) and historical casualty patterns (`783` vessels).
  2. [02_spatial_corridors_and_regimes.ipynb](notebooks/02_spatial_corridors_and_regimes.ipynb) — Coastal shipwreck corridor clustering (`DBSCAN`) and physical marine regimes (`PCA` + `k-means`).
  3. [03_cyclone_climatology_forecasting.ipynb](notebooks/03_cyclone_climatology_forecasting.ipynb) — 1851–2026 hurricane energy analysis and out-of-sample `ARMA` / `SARIMA` forecasting.
  4. [04_drift_and_bathymetry_residual_models.ipynb](notebooks/04_drift_and_bathymetry_residual_models.ipynb) — Ocean drifter physics + ML residual models (`6,004` buoy legs) and sounded wreck depth models (`1,102` wrecks).
  5. [05_historical_bidirectional_search.ipynb](notebooks/05_historical_bidirectional_search.ipynb) — Bi-directional localization across the 10 historical benchmarks, blind NOAA survey holdouts, ablations, and unfound targets.
  6. [06_scenario_weighting_and_fate_classification.ipynb](notebooks/06_scenario_weighting_and_fate_classification.ipynb) — Physics scenario weighting, tree-ensemble drift residuals, and casualty/hazard classification.
  7. [07_experimental_crew_psychology.ipynb](notebooks/07_experimental_crew_psychology.ipynb) — **Experimental addition:** `year` $\times$ `flag` $\times$ `service` crisis psychology, navigator "phantom position" dead-reckoning belief, individual captain personas (e.g., Blackbeard's *Queen Anne's Revenge*, 1718), and seed-matched accuracy ablations (`--crew-psych {off,on,compare}`).
* **Package Guides**:
  * [src/profiles/README.md](src/profiles/README.md) — Vessel hull geometry, windage ratios, presets, and tonnage scaling.
  * [src/ingest/README.md](src/ingest/README.md) — YAML case dossier schema, archival text/URL intake, quality checks, and spatial priors.
  * [src/modules/README.md](src/modules/README.md) — Wind, current, tide, wave, cyclone, coastline, bathymetry, and reanalysis solvers.
  * [src/models/README.md](src/models/README.md) — Forward drift, backward tracking, paired-wreck inverse verification, survival, GNN, debris scatter, and residual ML.
  * [src/psychology/README.md](src/psychology/README.md) — **Experimental addition:** Bounded-rational captain & crew crisis decision-making (`off` | `on` | `compare`), `year` $\times$ `flag` doctrine priors, and commander personas.
  * [src/agents/README.md](src/agents/README.md) — Compatibility shims for archival extraction and verification judges.
  * [src/utils/README.md](src/utils/README.md) — Geodesic math, containment/area-reduction metrics, and the interactive HTML map viewer.

---

## Repository Structure

```text
stochastic-marine-drift/
├── cases/
│   ├── benchmarks/              # 10 documented historical wreck dossiers (1622–2015)
│   ├── experimental/            # Experimental captain-persona dossiers (e.g., Queen Anne's Revenge 1718)
│   └── missing/                 # 12 self-contained unfound wreck folders (dossier, analysis & maps)
├── data/
│   ├── paired_found_wrecks.json # 78 provenance-cited found wrecks pairing surface & seafloor fixes
│   ├── networks/                # Historical Caribbean shipping & roadstead graph (GeoJSON)
│   ├── raw/                     # Cached bathymetry, reef crests, currents, cyclones & AGI records
│   └── processed/               # Merged catalogs, trained model weights, GeoJSON & HTML atlases
├── docs/
│   ├── assets/                  # Historical reference map & generated benchmark figures
│   ├── explorer/                # Zero-backend interactive storm & shipwreck web explorer (index.html)
│   ├── methodology.md           # Governing fluid-dynamics equations & statistical formulations
│   └── benchmarks_and_data.md   # Dataset inventory, validation design & complete results tables
├── src/
│   ├── profiles/                # Universal hull geometry, windage ratios & vessel presets
│   ├── ingest/                  # YAML dossier schema, archival intake & uncertainty priors
│   ├── modules/                 # Decoupled wind, current, tide, wave, cyclone & depth solvers
│   ├── psychology/              # Experimental captain & crew crisis decision engine (off/on/compare)
│   ├── agents/                  # Archival extraction & verification compatibility shims
│   ├── models/                  # Forward/backward search, inverse verification, survival & ML
│   └── utils/                   # Geodesic helpers, evaluation metrics & Leaflet HTML viewer
├── scripts/                     # Search CLI (run_search.py), LLM miner, data pipeline & figure generator
├── notebooks/                   # Seven executed analysis and validation notebooks (01–07)
├── tests/                       # Unit, physical-consistency, and regression test suite
├── environment.yml              # Conda environment specification
└── requirements.txt             # Python package dependencies
```
