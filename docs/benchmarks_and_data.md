# Datasets, Validation Protocols & Empirical Benchmarks

This document provides the complete observational dataset inventory, out-of-sample evaluation protocols, historical benchmark tables, paired-wreck inverse calibration results, and machine learning performance metrics for **Stochastic Marine Drift (SMD)**. For a concise visual walkthrough, see [README.md](../README.md); for physical derivations and equations, see [methodology.md](methodology.md).

---

## 1. Observational Datasets & Provenance

All environmental grids, cyclone records, ocean drifter trajectories, and multi-source shipwreck catalogs are fetched and built reproducibly via [`scripts/reproduce_data.py`](../scripts/reproduce_data.py).

| Dataset | Primary Sources | Spatial / Temporal Coverage | Resolution & Scale | Modeling Role |
| :--- | :--- | :--- | :--- | :--- |
| **Multi-Source Shipwreck Catalog** | NOAA ENC Direct, NOAA AWOIS, BOEM Deep-Water ROV Surveys, OpenStreetMap, Wikipedia, Wikidata | Caribbean, Gulf of Mexico & Western Atlantic ($9^\circ\text{N}\text{–}35^\circ\text{N}$, $98^\circ\text{W}\text{–}55^\circ\text{W}$) | `5,647` deduplicated wrecks (`1,060` corroborated across $\ge 2$ registries; `1,109` directly sounded, including `610–2,100 m` copper-sheathed ROV hulls) | Haversine `DBSCAN` corridors, `PCA/k-means` physical regimes, spatial-block depth residual regression, NOAA S-57 hazard classification, GNN corridor density |
| **Archival Historical Vessel Cohort** | Wikimedia XML archive + structured Qwen 3.6 27B extraction, NOAA enrichment & public AGI (*Carrera de Indias*) index | 1500s–2020s regional casualties & near-misses | `783` Wikipedia vessels + `13` AGI/PARES *Flota* loss records ([`data/raw/external/agi_colonial_shipwrecks.json`](../data/raw/external/agi_colonial_shipwrecks.json)) | Pre-loss foundering hazard retraining, casualty-fate classification, automated colonial & modern dossier lookup |
| **Paired Found-Wreck Calibration Catalog** | NOAA AWOIS Direct surveys, WWII U-Boat *Kriegstagebücher* (`uboat_boem_paired_wrecks.json`), BOEM ROV multibeam surveys, LLM-mined & archival-recovered AWOIS casualties, USCG/NTSB reports, colonial depositions ([`data/paired_found_wrecks.json`](../data/paired_found_wrecks.json)) | 1622–2021 discovered wrecks with paired surface & seafloor positions (`2.0–4,694 m` depths) | `78` provenance-cited wrecks (`55` calibration [`39 SPS` + `16 LKP`], `10` withheld benchmarks, `13` withheld blind holdouts) | Cross-century windage & descent calibration, Leave-One-Wreck-Out CV, blind localization holdout testing |
| **Bathymetry, Coral Reefs & Coastlines** | NOAA CUDEM (1/3s), NOAA CRM (3s), NOAA ETOPO 2022 (30s), NOAA ENC S-57 Reefs, Natural Earth 10m Land & Reefs | $8^\circ\text{N}\text{–}36^\circ\text{N}$, $99^\circ\text{W}\text{–}54^\circ\text{W}$ | `~10 m` CUDEM surf DEMs, `~90 m` CRM tiles, `30s` ETOPO 2022, `914` coral/shoal crest polygons, and `692` vector land polygons | Fine-scale surf-bar & coral-crest grounding, vector island blocking, 3D descent floor, slope & coast-distance covariates |
| **Surface & 3D Ocean Currents** | HYCOM GOFS 3.1 / GLBy0.08 Reanalysis, NOAA PSL GODAS & NOAA AOML GDP | Daily 3D eddy-resolving patches (`1993+`) + `0.25°` monthly climatology + 10-level baroclinic 3D grid (`0–4,000 m`) | `0.08°` ($\approx 8\text{ km}$) daily 3D eddies + `0.25°` monthly + pre-1993 jet-meander ensembles | Eddy-resolving daily drift (`1993+`), boundary-jet meander realizations, 3D water-column descent & ascent |
| **Historical Atmospheric, Wave & Shipboard Reanalysis** | Open-Meteo ERA5 + ECMWF ERA5-Wave (1950–present), ERA5 Wind (1940–1949), NOAA 20CRv3 (1836–1939) & NOAA ICOADS Shipboard Logs (1800–1939, `1,680` monthly grids / `176,935` ship-track cells) | Sub-daily wind sequences, directional swell/Stokes drift & pre-1940 ship-logbook wind/pressure | Hourly ERA5 + ERA5-Wave $(H_s, T_p, \theta_{\text{wave}}, \mathbf{u}_{\text{Stokes}})$, 3-hourly 20CRv3, and `icoads_caribbean_1800_1939.npz` | Forerunner hurricane swell Stokes drift, crossed-sea steepness, and pre-ERA5 / pre-20CRv3 forcing |
| **Tropical Cyclone Best Tracks** | NOAA NCEI IBTrACS v04r01 (North Atlantic) | 1851–2026 (`1,936` regional storms, `76,457` fixes) | 6-hourly track positions, central pressure, maximum wind & radius + `2,110` monthly ACE rows | Moving Holland `StormTrack` vortices, multi-century seafloor storm dispersal, `ARMA`/`SARIMA` forecasting |
| **Lagrangian Ocean Drifters** | NOAA AOML Global Drifter Program (`drifter_6hour_qc`) | 2023–2025 regional buoy trajectories | `145,820` 6-hourly QC fixes $\rightarrow$ `6,004` non-overlapping 24h drift legs across `226` buoys | Causal drift physics benchmarking, scenario weighting, buoy-grouped residual ML |

---

## 2. Anti-Leakage & Out-of-Sample Evaluation Design

Historical localization and geospatial machine learning models are susceptible to spatial autocorrelation and post-loss target leakage if resting-site attributes enter training features. The evaluation suite enforces strict separation across every task:

1. **Strict Partitioning of the 78 Paired Wrecks**:
   * `55` `calibration` wrecks (`39 SPS` + `16 LKP`, `2.0–1,960 m` depths) fit `InverseBacktrackModel`.
   * All `10` `curated_benchmark` wrecks (`cases/benchmarks/*.yaml`) and all `13` `blind_holdout` NOAA AWOIS wrecks are **excluded** from inverse parameter fitting and variance calibration.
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

Evaluated via [`src/models/validation.py`](../src/models/validation.py) (`num_particles=80`, `rng_seed=42`, exact `contourpy` 2D KDE Highest Posterior Density polygons over 3-arc-second NOAA CRM + 30-arc-second NOAA ETOPO 2022 composite bathymetry, Natural Earth 10m vector coastlines, daily HYCOM / AOML currents, HYCOM 3D deep currents, J2000 harmonic tides, moving IBTrACS cyclone tracks, pre-loss foundering survival, era-anisotropic navigation priors, tactical seamanship, and paired-wreck inverse verification):

* **Aggregate Summary (`N = 10` withheld wrecks)**:
  * **95% HPD Containment**: **9 / 10 (`90.0%`)**
  * **80% HPD Containment**: **7 / 10 (`70.0%`)**
  * **50% HPD Containment**: **6 / 10 (`60.0%`)**
  * **Mean Search Area Reduction (SAR)**: **`89.5%`** (minimum `84.3%`)
  * **Mean Peak (MAP) Localization Error**: **`5.62 km`**
  * **Mean Seafloor Termination Rate**: **`83.9%`**

| Historical Case | Year | Depth (m) | Naive Area ($\text{km}^2$) | Forward 95% ($\text{km}^2$) | Joint 95% ($\text{km}^2$) | Area Reduction (SAR) | Peak Error (km) | In 50% / 80% / 95% HPD | Post-Loss Storm Migration |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| *Nuestra Señora de Atocha* | 1622 | 17 | 4,310.1 | 839.3 | **442.9** | **89.7%** | **2.77** | Yes / Yes / Yes | 1,861 m (`3.6 × 1.5 km`) |
| *Santa Margarita* | 1622 | 8 | 4,310.1 | 877.1 | **461.9** | **89.3%** | **4.21** | Yes / Yes / Yes | 1,959 m (`3.4 × 1.4 km`) |
| *Urca de Lima* (1715 Fleet) | 1715 | 4 | 4,310.1 | 793.4 | **235.5** | **94.5%** | **2.51** | No / No / No* | 1,184 m (`2.7 × 1.1 km`) |
| *HMS Looe* | 1744 | 15 | 2,431.4 | 611.3 | **322.9** | **86.7%** | **6.35** | No / Yes / Yes | 1,551 m (`3.1 × 1.3 km`) |
| *HMS Fowey* | 1748 | 8 | 2,431.4 | 616.2 | **361.1** | **85.1%** | **7.50** | Yes / Yes / Yes | 1,688 m (`3.2 × 1.3 km`) |
| *El Cazador* | 1784 | 91 | 9,690.3 | 2,381.8 | **1,526.1** | **84.3%** | **6.53** | Yes / Yes / Yes | 0 m (below wave base) |
| *SS Central America* | 1857 | 2,200 | 6,735.5 | 1,193.5 | **584.2** | **91.3%** | **9.01** | No / No / Yes | 0 m (abyssal plain) |
| *RMS Rhone* | 1867 | 15 | 2,431.4 | 698.3 | **267.1** | **89.0%** | **3.28** | Yes / Yes / Yes | 842 m (`2.0 × 0.8 km`) |
| *SS Valbanera* | 1919 | 12 | 5,263.8 | 644.4 | **393.1** | **92.5%** | **3.95** | Yes / Yes / Yes | 1,412 m (`2.8 × 1.1 km`) |
| *SS El Faro* | 2015 | 4,694 | 6,735.5 | 1,225.2 | **525.6** | **92.2%** | **10.08** | No / No / Yes | 0 m (abyssal plain) |

*\*Note on Urca de Lima (1715):* The joint posterior concentrates into a narrow `235.5 km²` nearshore surf-zone strip whose peak sits just `2.51 km` seaward of the final shallow beaching site (`4 m` depth off Fort Pierce Inlet).

### Comparison Against Documented Discovery Expeditions

| Shipwreck | Historical Expedition / Prior Search Zone | Model 95% Search Zone | Model 50% Core Zone | Peak Distance Error | Comparative Context |
| :--- | :--- | :---: | :---: | :---: | :--- |
| ***SS Central America* (1857)** | `~3,626 km²` (`1,400 sq mi`) 1986 side-scan sonar grid surveyed by Columbus-America Discovery Group (Stone, 1992) | **`584.2 km²`** | **`144.5 km²`** | **`9.01 km`** | Model 95% zone is **6.2× smaller** than the 1986 sonar survey box and contains the `2,200 m` wreck inside the 95% contour |
| ***Nuestra Señora de Atocha* (1622)** | `~610 km²` Marquesas / Hawk Channel / Quicksands salvage corridor searched 1970–1985 (after earlier searches 100+ km east near Matecumbe Key) | **`442.9 km²`** | **`107.1 km²`** | **`2.77 km`** | Using `~90 m` Marquesas CRM bathymetry, lands within `2.77 km` of the primary ballast mound (inside the 50% core) and reproduces the NW Hawk Channel storm scatter |
| ***El Cazador* (1784)** | `9,690 km²` (`30 nmi`) colonial dead-reckoning zone; unfound by 1784 Spanish coastal searches and discovered accidentally by a trawler in 1993 | **`1,526.1 km²`** | **`324.4 km²`** | **`6.53 km`** | Cuts the open-shelf search area by **`84.3%`** and places the wreck inside the 50% core using winter *Norte* frontal rotation and `~90 m` delta paleobathymetry |
| ***SS El Faro* (2015)** | `~343 km²` (`100 sq nmi`) USNS *Apache* side-scan sonar box guided by modern minute-by-minute SAT-C/VDR GPS fixes (NTSB `MAR-17/01`) | **`525.6 km²`** | **`113.9 km²`** | **`10.08 km`** | Driven by daily HYCOM GOFS 3.1 3D eddy currents (`2015-10-01T09:00`) with broader archival-grade prior uncertainty, overlaps *Apache*'s corridor (`92.2%` reduction vs. `25 nmi` circle) |

---

## 4. Strictly Blind NOAA AWOIS Hydrographic Holdouts (`N = 13`)

Thirteen high-precision discovered wrecks from NOAA's Automated Wreck and Obstruction Information System (verified by wire-drag, multibeam, or side-scan hydrographic surveys and paired with independent Coast Guard / Naval casualty fixes and date-specific ERA5 / ERA5-Wave winds) were held out completely from model development and evaluated with zero parameter tuning, zero downstream debris clues, and a uniform Tier-2 prior (`run_blind_paired_benchmark`):

* **95% HPD Containment**: **13 / 13 (`100.0%`)**
* **Blind Inverse Backtrack Mean Error**: **`1.83 km`** (vs. `1.94 km` naive zero-drift)
* **Mean Search Area Reduction**: **`~75%`**

---

## 5. Paired-Wreck Inverse Backtracker Calibration & Cross-Century Transfer

Fitted on the `55` non-benchmark, non-holdout calibration wrecks (`39 SPS` + `16 LKP`, spanning `2.0–1,960 m` depth) in [`data/paired_found_wrecks.json`](../data/paired_found_wrecks.json) via [`src/models/inverse_backtracker.py`](../src/models/inverse_backtracker.py):

* **Learned Universal Parameters**:
  * Aerodynamic windage coefficient: $k_{\text{windage}} = 0.0197$ (`timber_sail_windage_mult = 1.0130`, multiplying $R_w = \sqrt{A_{\text{above}}/A_{\text{below}}}$)
  * Surface current coupling: $c_{\text{curr}} = 0.4155$
  * Crosswind/Ekman deflection angle: $\theta_{\text{defl}} = +8.49^\circ$ (clockwise right of wind in Northern Hemisphere)
  * Subsurface descent current scaling: $\beta_{\text{sub}} = 0.7648$
  * Base rapid-plunge SPS uncertainty: $\sigma_{\text{sps},0} = 1,370.2\text{ m}$ (median observed calibration seafloor-to-SPS offset `1.04 km` across `2.0–1,960 m` depth)
* **Out-of-Sample Surface Origin Reconstruction**:
  * **Leave-One-Wreck-Out CV (`LKP` calibration pairs)**: Reduces surface-to-seafloor origin error from `6.28 km` (naive zero-drift assumption) to **`2.49 km` median / `4.16 km` mean** (`-60.4%` median reduction, `-33.8%` mean reduction), and reduces blind holdout backtrack error on the 13 untouched NOAA AWOIS wrecks from `1.94 km` to **`1.83 km`**.
  * **Cross-Century Transfer (20th-Century Steel $\rightarrow$ Pre-1900 Historical)**: Trained strictly on `modern_20c` steel vessels and evaluated blind on `4` non-benchmark `historical_pre1900` wooden/iron vessels via shared $R_w$ and mass geometry, reducing mean error from `5.83 km` to **`4.64 km`** (`-20.4%`).

---

## 6. Unfound Historical Target Projections (`cases/missing/<case_id>/`)

Generated via `python scripts/build_case_packages.py` and `python scripts/build_web_explorer.py` (producing per-case `dossier.yaml`, `README.md`, `search_contours.png`, `search_map.html`, and the unified 22-case interactive explorer [`docs/explorer/index.html`](explorer/index.html)):

| Unfound Target | Year | Primary Loss Corridor | Naive Area ($\text{km}^2$) | Model 95% HPD ($\text{km}^2$) | Area Reduction (SAR) | Predicted MAP Peak | Mean Predicted Depth |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| *1715 Plate Fleet Unfound Consort* (*Nieves / El Ciervo*) | 1715 | Treasure Coast barrier shelf, FL | 5,215.3 | **370.4** | **92.9%** | `27.87°N, 80.42°W` | 16 m |
| *SS Sylvia L. Ossa* | 1976 | West of Bermuda, Sargasso Sea | 21,820.1 | **2,739.4** | **87.4%** | `32.09°N, 67.44°W` | 5,035 m |
| *SS Marine Sulphur Queen* | 1963 | Southwestern Florida Straits / Dry Tortugas slope | 21,820.1 | **3,358.9** | **84.6%** | `24.52°N, 82.96°W` | 191 m |
| *USS Cyclops (AC-4)* | 1918 | Northern Puerto Rico Trench / Mona approach | 38,791.3 | **7,181.8** | **81.5%** | `19.78°N, 66.65°W` | 7,711 m |
| *San Miguel* (*1551 Treasure Nao*) | 1551 | Northern Hispaniola shelf, Puerto Plata | 8,447.9 | **1,641.2** | **80.6%** | `19.92°N, 70.96°W` | 341 m |
| *USS Sea Hawk (SP-2365)* | 1919 | Florida Keys Category-4 Hurricane corridor | 6,734.6 | **1,816.1** | **73.0%** | `24.46°N, 81.86°W` | 155 m |
| *Nuestra Señora del Juncal* | 1631 | Outer Campeche Bank north of Cayo Arcas | 11,034.0 | **3,259.8** | **70.5%** | `20.56°N, 91.82°W` | 158 m |
| *HMS Atalanta* | 1880 | North Atlantic / Bermuda winter gale corridor | 32,595.5 | **9,696.6** | **70.3%** | `32.58°N, 63.97°W` | 3,717 m |
| *Santísima Trinidad* (*1711 Galleon*) | 1711 | Northern Cuban slope east of Havana | 13,199.8 | **4,026.6** | **69.5%** | `23.40°N, 82.15°W` | 1,315 m |
| *SS Cubadist* | 1920 | Gulf Stream wall SSW of Diamond Shoals | 8,447.9 | **3,393.6** | **59.8%** | `33.58°N, 75.83°W` | 2,732 m |
| *I'm Alone* (*1923 Rum-Running Schooner*) | 1929 | Deep central Gulf of Mexico off Louisiana | 6,206.6 | **2,608.5** | **58.0%** | `25.93°N, 90.74°W` | 3,379 m |
| *HMS Persian* (*1809 Brig-Sloop*) | 1813 | Silver Bank margin north of Hispaniola | 6,734.6 | **3,161.5** | **53.1%** | `20.57°N, 69.87°W` | 212 m |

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

### 7.4 Experimental Addition: Human & Captain Crisis Psychology Ablation (`src/psychology/`)

Evaluated via matched Common Random Numbers (`num_particles=120`, `dt_seconds=600.0`, `rng_seed=42`) across the `10` canonical historical benchmarks plus the experimental *Queen Anne's Revenge* (1718, Edward Teach / "Blackbeard") dossier ([`cases/experimental/queen_annes_revenge_1718.yaml`](../cases/experimental/queen_annes_revenge_1718.yaml)):

| Configuration | All 11 Wrecks Mean Error | All 11 Wrecks Median Error | 10 Standard Benchmarks Mean | 10 Standard Benchmarks Median | 95% HPD Containment |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Pass 1: Pure Physics (`off`, default)** | `5.82 km` | `6.21 km` | `6.35 km` | `6.76 km` | `90.9%` (`10/11`) |
| **Pass 2a: `Year` $\times$ `Flag` $\times$ `Service` Doctrine (Neutral Captain)** | `5.45 km` | `4.81 km` | `5.96 km` | `6.06 km` | `90.9%` (`10/11`) |
| **Pass 2b: Full `Doctrine` + `CaptainPersonaProfile` (`on`)** | **`5.39 km`** (`-7.4%`) | **`4.81 km`** (`-22.5%`) | **`5.90 km`** (`-7.1%`) | **`6.06 km`** (`-10.4%`) | **`90.9%`** (`10/11`) |

* **Where Behavioral & Captain Modeling Improves Accuracy**: Deliberate inlet/sandbar groundings (*Queen Anne's Revenge* 1718: `0.54 km` pure physics $\rightarrow$ `0.36 km` generic pirate doctrine $\rightarrow$ **`0.26 km`** Blackbeard persona; *Urca de Lima* 1715: `2.58 km` generic treasure-convoy doctrine $\rightarrow$ **`2.14 km`** Capt. Miguel de Lima life-saving beaching persona), tactical roadstead exits (*RMS Rhone* 1867: `3.15 km` $\rightarrow$ **`3.05 km`**), and high-windage 1622 gale drifts (*Santa Margarita*: `6.21 km` $\rightarrow$ **`4.04 km`**; *Atocha*: `1.42 km` $\rightarrow$ **`1.25 km`**).
* **Where Pure Physics Remains Preferable (Why `off | on | compare` Is Retained)**: On vessels whose propulsion/boilers failed early in open water while dossier `initial_damage_fraction < 0.70` (*SS Central America* 1857: `9.72 km` $\rightarrow$ `10.38 km`; *SS Valbanera* 1919: `4.37 km` $\rightarrow$ `4.81 km`), assuming prolonged active helm quartering slightly resists passive downwind drift (`+0.4–0.7 km`, still within 95% HPD). Running `--crew-psych compare` exposes both passes side-by-side.

---

## 8. Reproducible Analysis Notebooks (`notebooks/`)

All empirical tables and diagnostic plots are reproducible in the seven executed Jupyter notebooks under [`notebooks/`](../notebooks/):

1. [`01_shipwreck_catalog_eda.ipynb`](../notebooks/01_shipwreck_catalog_eda.ipynb) — Multi-source registry audit (`5,647` wrecks), bathymetric distributions, sounded vs. ETOPO1 residuals, and archival casualty tables (`783` vessels).
2. [`02_spatial_corridors_and_regimes.ipynb`](../notebooks/02_spatial_corridors_and_regimes.ipynb) — Haversine `DBSCAN` coastal shipwreck corridors (`11` clusters + `694` isolated offshore wrecks) and `PCA -> k-means` physical regimes.
3. [`03_cyclone_climatology_forecasting.ipynb`](../notebooks/03_cyclone_climatology_forecasting.ipynb) — 1851–2026 IBTrACS monthly ACE decomposition, stationarity tests, and 2015–2025 `ARMA` / `SARIMA` holdout forecasts.
4. [`04_drift_and_bathymetry_residual_models.ipynb`](../notebooks/04_drift_and_bathymetry_residual_models.ipynb) — Causal drift physics vs. buoy-grouped `Ridge`/`LASSO`/`Huber` residuals (`6,004` legs) and spatial-block sounded depth models (`1,102` wrecks).
5. [`05_historical_bidirectional_search.ipynb`](../notebooks/05_historical_bidirectional_search.ipynb) — Coupled Forward + Inverse Check + Backward localization across the `10` withheld historical wrecks, `10` blind NOAA AWOIS holdouts, component ablations, and `6` unfound targets.
6. [`06_scenario_weighting_and_fate_classification.ipynb`](../notebooks/06_scenario_weighting_and_fate_classification.ipynb) — Inner-CV physics scenario rankers, tree-ensemble drift residuals, pre-loss vs. site-context casualty classifiers, and NOAA S-57 hazard models.
7. [`07_experimental_crew_psychology.ipynb`](../notebooks/07_experimental_crew_psychology.ipynb) — **Experimental addition:** `year` $\times$ `flag` $\times$ `service` crisis doctrine, manual bilge-pump stamina decay, navigator "phantom position" belief lag, Blackbeard / *Urca de Lima* counterfactuals, and the 11-wreck seed-matched ablation.
