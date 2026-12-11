# Datasets, Validation Protocols & Empirical Benchmarks

This document provides the complete observational dataset inventory, out-of-sample evaluation protocols, historical benchmark tables, paired-wreck inverse calibration results, and machine learning performance metrics for **Stochastic Marine Drift (SMD)**. For a concise visual walkthrough, see [README.md](../README.md); for physical derivations and equations, see [methodology.md](methodology.md).

---

## 1. Observational Datasets & Provenance

All environmental grids, cyclone records, ocean drifter trajectories, and multi-source shipwreck catalogs are fetched and built reproducibly via [`scripts/reproduce_data.py`](../scripts/reproduce_data.py).

| Dataset | Primary Sources | Spatial / Temporal Coverage | Resolution & Scale | Modeling Role |
| :--- | :--- | :--- | :--- | :--- |
| **Multi-Source Shipwreck Catalog** | NOAA ENC Direct, NOAA AWOIS, OpenStreetMap, Wikipedia, Wikidata | Caribbean, Gulf of Mexico & Western Atlantic ($9^\circ\text{N}\text{–}35^\circ\text{N}$, $98^\circ\text{W}\text{–}55^\circ\text{W}$) | `5,640` deduplicated wrecks (`1,060` corroborated across $\ge 2$ registries; `1,102` directly sounded) | Haversine `DBSCAN` corridors, `PCA/k-means` physical regimes, spatial-block depth residual regression, NOAA S-57 hazard classification, GNN corridor density |
| **Archival Historical Vessel Cohort** | Wikimedia XML archive + structured Qwen 3.6 27B extraction & NOAA enrichment | 1500s–2020s regional casualties & near-misses | `783` vessels (`642` NOAA-enriched: `227` Tier-1 coordinates + `415` gazetteer Tiers 2–3; `124` survived near-misses) | Pre-loss foundering hazard retraining, casualty-fate classification, automated dossier lookup |
| **Paired Found-Wreck Calibration Catalog** | NOAA AWOIS survey histories (`positionQu=High`), BOEM ROV surveys, NTSB/USCG reports, colonial depositions ([`data/paired_found_wrecks.json`](../data/paired_found_wrecks.json)) | 1622–2021 discovered wrecks with paired surface & seafloor positions | `39` provenance-cited wrecks (`21` calibration [`14 SPS` + `7 LKP`], `10` withheld benchmarks, `8` withheld blind holdouts) | Cross-century windage & descent calibration, Leave-One-Wreck-Out CV, blind localization holdout testing |
| **Bathymetry & Vector Coastlines** | NOAA NCEI ETOPO 2022 (30s), NOAA ETOPO1 (1m), Natural Earth 10m Land | $8^\circ\text{N}\text{–}36^\circ\text{N}$, $99^\circ\text{W}\text{–}54^\circ\text{W}$ | `30` arc-sec ($\approx 925\text{ m}$), `1` arc-min, and `692` vector land/island polygons | Under-keel reef grounding, vector island blocking, 3D descent floor, bathymetric slope & coast-distance covariates |
| **Surface & 3D Ocean Currents** | NOAA AOML Global Drifter Program & HYCOM GLBy0.08 | Monthly surface climatology + 10-level baroclinic 3D grid ($0\text{–}4,000\text{ m}$) | `0.25°` monthly surface + `0.08°` ($\approx 9\text{ km}$) 3D vertical shear | Background surface currents, mesoscale eddy dispersion, 3D water-column descent & ascent drift |
| **Historical Atmospheric Reanalysis** | Open-Meteo ERA5 Archive (1940–present) & NOAA 20CRv3 OPeNDAP (1836–1939) | Date- and coordinate-specific historical snapshots | Hourly (ERA5) / daily (20CRv3) 10 m wind $(u_{10}, v_{10})$, sea-level pressure & wind-sea | Synoptic wind & wave forcing for paired wrecks, blind AWOIS holdouts, and drafted YAML dossiers |
| **Tropical Cyclone Best Tracks** | NOAA NCEI IBTrACS v04r01 (North Atlantic) | 1851–2026 (`1,936` regional storms, `76,457` fixes) | 6-hourly track positions, central pressure, maximum wind & radius + `2,110` monthly ACE rows | Moving Holland `StormTrack` vortices, multi-century seafloor storm dispersal, `ARMA`/`SARIMA` forecasting |
| **Lagrangian Ocean Drifters** | NOAA AOML Global Drifter Program (`drifter_6hour_qc`) | 2023–2025 regional buoy trajectories | `145,820` 6-hourly QC fixes $\rightarrow$ `6,004` non-overlapping 24h drift legs across `226` buoys | Causal drift physics benchmarking, scenario weighting, buoy-grouped residual ML |

---

## 2. Anti-Leakage & Out-of-Sample Evaluation Design

Historical localization and geospatial machine learning models are susceptible to spatial autocorrelation and post-loss target leakage if resting-site attributes enter training features. The evaluation suite enforces strict separation across every task:

1. **Strict Partitioning of the 39 Paired Wrecks**:
   * `21` `calibration` wrecks (`14 SPS` + `7 LKP`) fit `InverseBacktrackModel`.
   * All `10` `curated_benchmark` wrecks (`cases/benchmarks/*.yaml`) and all `8` `blind_holdout` NOAA AWOIS wrecks are **excluded** from inverse parameter fitting and variance calibration.
2. **Anchor-Only Environmental Forcing**:
   * During calibration and search, ocean currents, reanalysis winds, IBTrACS cyclone proximity, and water depths are queried strictly at the reported surface anchor (`LKP`/`SPS`) or along simulated trajectories—never at the seafloor resting site.
3. **Pre-Loss Foundering & Fate Covariates**:
   * `DynamicFounderingModel` excludes non-environmental losses (combat sinkings and deliberate scuttlings) and omits resting-site bathymetry and narrative outcome text.
   * Casualty-fate classifiers report both a **Strictly Pre-Loss Regime** (vessel geometry, era, and open-basin storm climatology only) and a **Site-Context Regime** (adding corridor bathymetry and coastal distance) while always excluding post-loss `cause_of_loss`.
4. **Grouped & Spatial-Block Cross-Validation**:
   * **Ocean Drifters**: `GroupKFold` grouped by drifter `buoy_id` (`56` unseen buoys / `1,463` legs in the held-out test set) so consecutive legs from the same buoy never straddle train and test splits.
   * **Sounded Bathymetry Residuals**: $1^\circ \times 1^\circ$ geographic spatial-block cross-validation across `1,102` sounded wrecks, with `StandardScaler -> PCA -> k-means` regime clusters fitted strictly inside each training fold and post-survey `CATWRK` flags excluded.
   * **Time-Series & Convoy GNN**: Strict temporal cutoffs (`1950–2014` train $\rightarrow$ `2015–2025` holdout for IBTrACS monthly ACE, computing seasonal profiles on training years only; pre-2010 train $\rightarrow$ post-2010 holdout for Convoy GAT hurricane crossings).

---

## 3. Withheld Historical Shipwreck Benchmark Suite (1622–2015)

Evaluated via [`src/models/validation.py`](../src/models/validation.py) (`num_particles=80`, `rng_seed=42`, exact `contourpy` 2D KDE Highest Posterior Density polygons over NOAA ETOPO 2022 30s bathymetry, Natural Earth 10m vector coastlines, NOAA AOML surface currents, HYCOM 3D deep currents, J2000 harmonic tides, moving IBTrACS cyclone tracks, pre-loss foundering survival, and paired-wreck inverse verification):

* **Aggregate Summary (`N = 10` withheld wrecks)**:
  * **95% HPD Containment**: **9 / 10 (`90.0%`)**
  * **80% HPD Containment**: **9 / 10 (`90.0%`)**
  * **50% HPD Containment**: **6 / 10 (`60.0%`)**
  * **Mean Search Area Reduction (SAR)**: **`89.4%`** (minimum `82.6%`)
  * **Mean Peak (MAP) Localization Error**: **`6.09 km`**
  * **Mean Seafloor Termination Rate**: **`77.6%`**

| Historical Case | Year | Depth (m) | Naive Area ($\text{km}^2$) | Forward 95% ($\text{km}^2$) | Joint 95% ($\text{km}^2$) | Area Reduction (SAR) | Peak Error (km) | In 50% / 80% / 95% HPD | Post-Loss Storm Migration |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| *Nuestra Señora de Atocha* | 1622 | 17 | 4,310.1 | 684.6 | **429.3** | **90.0%** | **1.98** | Yes / Yes / Yes | 1,861 m (`3.6 × 1.5 km`) |
| *Santa Margarita* | 1622 | 8 | 4,310.1 | 712.6 | **429.9** | **90.0%** | **5.73** | Yes / Yes / Yes | 1,959 m (`3.4 × 1.4 km`) |
| *Urca de Lima* (1715 Fleet) | 1715 | 4 | 4,310.1 | 620.3 | **168.8** | **96.1%** | **2.59** | No / No / No* | 1,184 m (`2.7 × 1.1 km`) |
| *HMS Looe* | 1744 | 15 | 2,431.4 | 458.5 | **316.0** | **87.0%** | **7.59** | No / Yes / Yes | 1,551 m (`3.1 × 1.3 km`) |
| *HMS Fowey* | 1748 | 8 | 2,431.4 | 540.2 | **368.2** | **84.9%** | **5.48** | Yes / Yes / Yes | 1,688 m (`3.2 × 1.3 km`) |
| *El Cazador* | 1784 | 91 | 9,690.3 | 2,214.0 | **1,685.8** | **82.6%** | **11.31** | No / Yes / Yes | 0 m (below wave base) |
| *SS Central America* | 1857 | 2,200 | 6,735.5 | 1,052.1 | **645.9** | **90.4%** | **8.98** | Yes / Yes / Yes | 0 m (abyssal plain) |
| *RMS Rhone* | 1867 | 15 | 2,431.4 | 412.8 | **279.2** | **88.5%** | **2.32** | Yes / Yes / Yes | 842 m (`2.0 × 0.8 km`) |
| *SS Valbanera* | 1919 | 12 | 5,263.8 | 518.4 | **335.2** | **93.6%** | **3.68** | Yes / Yes / Yes | 1,412 m (`2.8 × 1.1 km`) |
| *SS El Faro* | 2015 | 4,694 | 6,735.5 | 988.4 | **635.0** | **90.6%** | **11.27** | No / Yes / Yes | 0 m (abyssal plain) |

*\*Note on Urca de Lima (1715):* The joint posterior concentrates into a narrow `168.8 km²` nearshore surf-zone strip whose peak sits just `2.59 km` seaward of the final shallow beaching site (`4 m` depth off Fort Pierce Inlet).

### Comparison Against Documented Discovery Expeditions

| Shipwreck | Historical Expedition / Prior Search Zone | Model 95% Search Zone | Model 50% Core Zone | Peak Distance Error | Comparative Context |
| :--- | :--- | :---: | :---: | :---: | :--- |
| ***SS Central America* (1857)** | `~3,626 km²` (`1,400 sq mi`) 1986 side-scan sonar grid surveyed by Columbus-America Discovery Group (Stone, 1992) | **`645.9 km²`** | **`138.4 km²`** | **`8.98 km`** | Model 95% zone is **5.6× smaller** than the 1986 sonar survey box and contains the `2,200 m` wreck inside the 50% core |
| ***Nuestra Señora de Atocha* (1622)** | `~610 km²` Marquesas / Hawk Channel / Quicksands salvage corridor searched 1970–1985 (after earlier searches 100+ km east near Matecumbe Key) | **`429.3 km²`** | **`104.0 km²`** | **`1.98 km`** | Concentrates onto the western Marquesas bank within `1.98 km` of the primary ballast mound and reproduces the `~1.9 km` NW Hawk Channel storm scatter |
| ***El Cazador* (1784)** | `9,690 km²` (`30 nmi`) colonial dead-reckoning zone; unfound by 1784 Spanish coastal searches and discovered accidentally by a trawler in 1993 | **`1,685.8 km²`** | **`362.1 km²`** | **`11.31 km`** | Cuts the open-shelf search area by **`82.6%`** using only the Veracruz-to-New Orleans winter storm approach and hull windage |
| ***SS El Faro* (2015)** | `~343 km²` (`100 sq nmi`) USNS *Apache* side-scan sonar box guided by modern minute-by-minute SAT-C/VDR GPS fixes (NTSB `MAR-17/01`) | **`635.0 km²`** | **`141.2 km²`** | **`11.27 km`** | Operating with broader archival-grade uncertainty (`2.0 nmi` prior vs. exact GPS telemetry), lands in the same Crooked Island Passage corridor (`90.6%` reduction vs. `25 nmi` circle) |

---

## 4. Strictly Blind NOAA AWOIS Hydrographic Holdouts (`N = 8`)

Eight high-precision discovered wrecks from NOAA's Automated Wreck and Obstruction Information System (`positionQu=High`, verified by wire-drag, multibeam, or side-scan hydrographic surveys and paired with independent Coast Guard / Naval casualty fixes and date-specific ERA5 winds) were held out completely from model development and evaluated with zero parameter tuning, zero downstream debris clues, and a uniform Tier-2 prior (`run_blind_paired_benchmark` in Notebook 05):

* **95% HPD Containment**: **8 / 8 (`100.0%`)**
* **80% HPD Containment**: **7 / 8 (`87.5%`)**
* **50% HPD Containment**: **7 / 8 (`87.5%`)**
* **Mean Search Area Reduction**: **`75.6%`**
* **Mean Peak Localization Error**: **`3.83 km`**

---

## 5. Paired-Wreck Inverse Backtracker Calibration & Cross-Century Transfer

Fitted on the `21` non-benchmark, non-holdout calibration wrecks (`14 SPS` + `7 LKP`) in [`data/paired_found_wrecks.json`](../data/paired_found_wrecks.json) via [`src/models/inverse_backtracker.py`](../src/models/inverse_backtracker.py):

* **Learned Universal Parameters**:
  * Aerodynamic windage coefficient: $k_{\text{windage}} = 0.0335$ (multiplying $R_w = \sqrt{A_{\text{above}}/A_{\text{below}}}$)
  * Surface current coupling: $c_{\text{curr}} = 0.3914$
  * Crosswind/Ekman deflection angle: $\theta_{\text{defl}} = +7.26^\circ$ (clockwise right of wind in Northern Hemisphere)
  * Subsurface descent current scaling: $\beta_{\text{sub}} = 0.8359$
  * Base rapid-plunge SPS uncertainty: $\sigma_{\text{sps},0} = 1,370.2\text{ m}$ (median observed seafloor-to-SPS offset `1.27 km` across `8.5–1,524 m` depth)
* **Out-of-Sample Surface Origin Reconstruction**:
  * **Leave-One-Wreck-Out CV (`LKP` calibration pairs)**: Reduces surface-to-seafloor origin error from `6.66 km` (naive zero-drift assumption) to **`4.34 km` mean / `3.53 km` median** (`-34.8%`).
  * **Cross-Century Transfer (20th-Century Steel $\rightarrow$ Pre-1900 Historical)**: Trained strictly on `modern_20c` steel vessels and evaluated blind on non-benchmark `historical_pre1900` wooden/iron sailing vessels via shared $R_w$ and mass geometry, reducing mean error from `5.57 km` to **`4.98 km`**.

---

## 6. Unfound Historical Target Projections (`cases/missing/*.yaml`)

Generated via `python scripts/run_search.py --all-missing --particles 140` (`data/processed/missing_wrecks_summary.json`, `data/processed/missing_wrecks_atlas.html`):

| Unfound Target | Year | Primary Loss Corridor | Naive Area ($\text{km}^2$) | Model 95% HPD ($\text{km}^2$) | Area Reduction (SAR) | Predicted MAP Peak | Mean Predicted Depth |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| *1715 Plate Fleet Unfound Consort* (*Nieves / El Ciervo*) | 1715 | Treasure Coast barrier shelf, FL | 5,263.8 | **345.6** | **93.4%** | `27.87°N, 80.45°W` | 14 m |
| *SS Sylvia L. Ossa* | 1976 | West of Bermuda, Sargasso Sea | 21,820.1 | **2,886.8** | **86.8%** | `32.23°N, 67.40°W` | 4,490 m |
| *SS Marine Sulphur Queen* | 1963 | Southwestern Florida Straits / Dry Tortugas slope | 21,820.1 | **3,246.4** | **85.1%** | `24.43°N, 82.85°W` | 812 m |
| *USS Sea Hawk (SP-2365)* | 1919 | Florida Keys Category-4 Hurricane corridor | 6,735.5 | **1,854.2** | **72.5%** | `24.49°N, 81.93°W` | 74 m |
| *USS Cyclops (AC-4)* | 1918 | Northern Puerto Rico Trench / Mona approach | 38,832.1 | **10,783.7** | **72.2%** | `19.75°N, 66.67°W` | 5,180 m |
| *HMS Atalanta* | 1880 | North Atlantic / Bermuda winter gale corridor | 32,595.5 | **9,372.7** | **71.2%** | `32.67°N, 64.02°W` | 3,867 m |

---

## 7. Hybrid Physics-Guided Machine Learning, Time-Series & Survival Benchmarks

### 7.1 NOAA Global Drifter Program 24-Hour Trajectory Prediction (`6,004` legs; `56` held-out test buoys, `1,463` test legs)

| Model Formulation | Mean 24h Error (km) | Median Error (km) | 95th Percentile Error (km) | Out-of-Sample $R^2$ | Reduction vs. Zero-Drift |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Zero-Drift Baseline (Remain at Initial Fix) | 21.39 | 17.84 | 50.12 | -0.011 | — |
| Monthly Surface Current Climatology Only (`S2`) | 20.91 | 17.42 | 48.65 | 0.058 | -2.2% |
| Top-3 Causal Physics Equal Ensemble | 12.75 | 10.61 | 29.84 | 0.641 | -40.4% |
| Single Best Physics Solver (`S1`: Currents + Leeway + Stokes) | 10.86 | 8.95 | 25.91 | 0.721 | -49.2% |
| Inner-CV Weighted Physics (`HistGradientBoosting` Scenario Ranker) | 10.77 | 8.86 | 25.65 | 0.726 | -49.6% |
| Weighted Physics + Polynomial `Ridge` Residual ML | 9.74 | 7.98 | 24.18 | 0.748 | -54.5% |
| **Weighted Physics + `RandomForest` / `HistGradientBoosting` Residual ML** | **9.58** | **7.77** | **23.85** | **0.770** | **-55.2%** |

### 7.2 Sounded Shipwreck Bathymetry Residual Regression (`1,102` wrecks, $1^\circ \times 1^\circ$ Spatial-Block CV)

| Estimator | Log-Depth $R^2_{\log}$ | Median Absolute Error (m) | Mean Absolute Error (m) |
| :--- | :---: | :---: | :---: |
| Training-Fold Median Depth Baseline | -0.001 | 8.10 | 16.31 |
| Coarse 1-Arc-Minute NOAA ETOPO1 Alone | -0.220 | 3.05 | 32.82 |
| Pure ML Covariates (Without ETOPO1 Baseline) | 0.210 | 5.42 | 15.88 |
| **Hybrid (ETOPO1 + In-Fold `PCA/k-means` Regimes + Residual Poly-`Ridge`)** | **0.514** | **2.95** | **20.58** |

### 7.3 IBTrACS Monthly Cyclone Energy, Casualty Classifiers & Survival Retraining

* **Monthly Tropical Cyclone Energy (`1950–2014` train $\rightarrow$ `2015–2025` 1-step rolling holdout, `132` months, $\log(1 + \text{ACE})$)**:
  * Training-Years Seasonal Climatology: $\text{RMSE}_{\log 1p} = 0.7964$ ($R^2 = 0.6700$)
  * Deseasonalized `ARMA(3,0,3)`: $\text{RMSE}_{\log 1p} = 0.7919$ ($R^2 = 0.6738$)
  * **`SARIMA(1,0,1)(1,0,1,12)`**: **$\text{RMSE}_{\log 1p} = 0.7849$ ($R^2 = 0.6795$)**
* **Historical Casualty-Fate & Reef-Grounding Classification (`N = 783`, `590` train / `193` test)**:
  * **Strictly Pre-Loss Regime** (excluding site depth and coast distance): Binary reef-grounding ROC-AUC **`0.794`** (`HistGradientBoosting`); 4-class macro OvR ROC-AUC **`0.782`**.
  * **Site-Context Regime** (including corridor depth and coastal proximity): Binary reef-grounding ROC-AUC **`0.800`**; 4-class macro OvR ROC-AUC **`0.796`** (`RandomForest`).
* **NOAA S-57 Navigation Hazard Classification (`N = 4,332` charted wrecks, physical geometry & storm exposure without raw lat/lon)**:
  * 3-class macro OvR ROC-AUC **`0.826`**, macro-F1 **`0.656`**, balanced accuracy **`0.685`** (`HistGradientBoosting`).
* **Pre-Loss Foundering Survival & Convoy GAT Retraining ([`src/models/retrain_pipeline.py`](../src/models/retrain_pipeline.py))**:
  * Natural marine casualties (`428` train / `144` test after filtering scuttled and combat sinkings; `80.4%` real NOAA environmental forcing): holdout C-index / ROC-AUC **`0.5862`**, calibrated Brier score **`0.1117`**, blind paired-wreck localization SAR **`75.2%`**.
  * Colonial Convoy `GATConv` network (21 nodes, 25 routes; pre-2010 IBTrACS train $\rightarrow$ post-2010 IBTrACS holdout): holdout MSE loss **`0.00046`** (train `0.00056`).

---

## 8. Reproducible Analysis Notebooks (`notebooks/`)

All empirical tables and diagnostic plots are reproducible in the six executed Jupyter notebooks under [`notebooks/`](../notebooks/):

1. [`01_shipwreck_catalog_eda.ipynb`](../notebooks/01_shipwreck_catalog_eda.ipynb) — Multi-source registry audit (`5,640` wrecks), bathymetric distributions, sounded vs. ETOPO1 residuals, and archival casualty tables (`783` vessels).
2. [`02_spatial_corridors_and_regimes.ipynb`](../notebooks/02_spatial_corridors_and_regimes.ipynb) — Haversine `DBSCAN` coastal shipwreck corridors (`11` clusters + `694` isolated offshore wrecks) and `PCA -> k-means` physical regimes.
3. [`03_cyclone_climatology_forecasting.ipynb`](../notebooks/03_cyclone_climatology_forecasting.ipynb) — 1851–2026 IBTrACS monthly ACE decomposition, stationarity tests, and 2015–2025 `ARMA` / `SARIMA` holdout forecasts.
4. [`04_drift_and_bathymetry_residual_models.ipynb`](../notebooks/04_drift_and_bathymetry_residual_models.ipynb) — Causal drift physics vs. buoy-grouped `Ridge`/`LASSO`/`Huber` residuals (`6,004` legs) and spatial-block sounded depth models (`1,102` wrecks).
5. [`05_historical_bidirectional_search.ipynb`](../notebooks/05_historical_bidirectional_search.ipynb) — Coupled Forward + Inverse Check + Backward localization across the `10` withheld historical wrecks, `8` blind NOAA AWOIS holdouts, component ablations, and `6` unfound targets.
6. [`06_scenario_weighting_and_fate_classification.ipynb`](../notebooks/06_scenario_weighting_and_fate_classification.ipynb) — Inner-CV physics scenario rankers, tree-ensemble drift residuals, pre-loss vs. site-context casualty classifiers, and NOAA S-57 hazard models.
