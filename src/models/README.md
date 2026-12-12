# Simulation Engines & Machine Learning Models (`src/models/`)

This package contains the RK2 forward Monte Carlo particle drift simulator, land-blocked reverse-time trajectory backtracker, paired-wreck inverse verification model, bi-directional spatial closure engine, Physics-Informed Neural ODE solver, dynamic foundering survival model, convoy Graph Attention Network, post-depositional dispersal model, and hybrid physics-guided machine learning pipelines. For full derivations and benchmark tables, see [`docs/methodology.md`](../../docs/methodology.md) and [`docs/benchmarks_and_data.md`](../../docs/benchmarks_and_data.md).

---

## 1. Bi-Directional & Closed-Loop Coupling Architecture

Forward drift simulation, paired-wreck inverse verification, and downstream backtracking operate as coupled components:

```mermaid
flowchart TD
    subgraph PairedCal["1. Paired Found-Wreck Calibration (SPS & LKP)"]
        FOUND["28 Calibration Wrecks from 48-Wreck Dataset<br/>(10 Benchmarks + 10 Blind Holdouts Withheld)"] --> INVFIT["Fit InverseBacktrackModel<br/>(k_windage, c_curr, deflection, beta_sub)"]
    end

    subgraph ForwardLoop["2. RK2 Forward Drift & Survival"]
        LKP["Archival LKP + Anisotropic Era Prior"] --> FWD["ForwardDriftSimulator<br/>(90m CRM + ETOPO 2022 30s + 10m Coast + HYCOM/AOML + Tides + StormTrack)"]
        FWD --> CAND["Candidate Seafloor Grid P_fwd(x)"]
    end

    subgraph ClosureLoop["3. Closed-Loop Verification, Surveys & Backtrack"]
        INVFIT --> CHECK["Closed-Loop Consistency Check<br/>P_check(LKP/SPS | x_cand, hull, env)"]
        DEBRIS["Downstream Evidence<br/>(Debris / Lifeboat / Survivors)"] --> BWD["Land-Blocked Reverse Backtracker<br/>P_bwd(x)"]
        CAND --> KDE["2D Gaussian KDE + Negative-Survey Posterior<br/>P_post ∝ P_fwd · P_check^α · P_bwd^γ · Π(1 - P_det)"]
        CHECK --> KDE
        BWD --> KDE
        KDE --> HPD["True 50% / 80% / 95% HPD Polygons<br/>(GeoJSON + Interactive Leaflet Atlas)"]
    end
```

### Roles of Inverse Backtracking
1. **Cross-Century Calibration Transfer (`inverse_backtracker.py`)**: Fits empirical windage scaling (`k_windage = 0.0226`, `timber_sail_windage_mult = 0.9444`), current coupling (`c_curr = 0.2500`), crosswind deflection (`+16.11°`), and subsurface descent scaling (`beta_subsurface = 0.8287`) on 28 non-benchmark, non-holdout discovered wrecks (`17 SPS` + `11 LKP`) parameterized by universal above-water windage area ($A_{\text{above}}$), below-water hull area ($A_{\text{below}}$), and displacement mass.
2. **Closed-Loop Forward Verification (`score_seafloor_grid`)**: Scores every candidate seafloor grid cell by how consistently it backtracks onto the reported archival LKP/SPS under local forcing and hull windage, providing physical constraint even when zero downstream debris was recovered.
3. **Downstream Evidence Closure (`backtrack.py`, `bidirectional_search.py`)**: Traces independent post-loss sightings (debris, lifeboats, survivor landings) backward in time over coastline-blocked bathymetry and intersects the resulting cloud with the forward seafloor distribution via 2D Gaussian KDE.
4. **Supervised Survival Label Extraction (`retrain_pipeline.py`)**: Traces confirmed seafloor wrecks backward through multi-depth current vectors to sample Surface Point of Sink (SPS) conditions for foundering model training.

---

## 2. Forward Monte Carlo Drift Engine (`forward_drift.py`)

Propagates ensemble particle swarms using 2nd-order Runge-Kutta (RK2 midpoint) integration with sub-step reef-crossing checks under coupled stochastic forces:
$$\vec{V}_{\text{particle}}(t) = \vec{V}_{\text{current}}(t, \mathbf{x}) + \vec{V}_{\text{tide}}(t, \mathbf{x}) + \vec{V}_{\text{Ekman,anom}}(t) + \vec{U}_{\text{Stokes}}(t, \mathbf{x}) + \vec{L}(t, \vec{U}_{10})$$
where synoptic wind and eddy current anomalies evolve via Ornstein-Uhlenbeck autocorrelation and leeway drift $\vec{L}$ includes downwind and crosswind components with stochastic jibe tack switching:
$$P(\text{jibe}) = 1 - e^{-\lambda_{\text{jibe}} \Delta t}$$

### Crew Behavioral State Machine
Simulates discrete maritime transitions under severe weather:
1. **`SAILING_DAMAGED`**: Steered drift under jury rig or reduced propulsion, including tactical lee-shore clawing-off and downwind hurricane roadstead diversion (`src/modules/roadstead_network.py`).
2. **`HEAVED_TO`**: Bow into seas; downwind leeway drops by $50\%$.
3. **`JETTISONING_CARGO`**: Triggered when cumulative stress reaches $45\%$ of structural capacity, reducing cargo mass by $40\%$ and increasing reserve buoyancy.
4. **`DERELICT_DEAD_DRIFT`**: Loss of steering; passive unpowered leeway drift.
5. **`GROUNDED_ON_REEF`**: Terminal state when effective depth $D_{\text{eff}} \le Z_{\text{draft}}$.
6. **`FOUNDERED`**: Terminal state when cumulative structural fatigue or the survival hazard breaches threshold, triggering symmetric 3D water-column descent and debris field deposition.

---

## 3. Paired-Wreck Inverse Backtracker (`inverse_backtracker.py`)

Fits an interpretable physical inverse model on `data/paired_found_wrecks.json` (`78` provenance-verified wrecks: `55` calibration pairs [`39 SPS` + `16 LKP`], `10` withheld `curated_benchmark` pairs, and `13` withheld ERA5-forced NOAA AWOIS `blind_holdout` pairs, evaluating environmental forcing strictly at the anchor position):
* **Subsurface (`SPS`) Offset Calibration**: Isolates depth-scaled vertical descent drift and reporting uncertainty (`sps_median_offset_km = 1.04 km`, `sps_sigma_base_m = 1370.2 m`).
* **Surface Windage (`LKP`) Calibration**: Learns universal windage coefficient `k_windage = 0.0197` (`timber_sail_windage_mult = 1.0130`) scaled by $\sqrt{A_{\text{above}}/A_{\text{below}}}$ with Leave-One-Wreck-Out CV (`2.49 km` median / `4.16 km` mean vs. `6.28 km` naive zero-drift) and `1.83 km` blind holdout backtrack error across 13 withheld wrecks.
* **Cross-Century Transfer Validation**: Trained strictly on 20th-century steel ships (`modern_20c`) and tested blind on non-benchmark pre-1900 vessels, lowering mean error from `5.83 km` to `4.64 km`.

---

## 4. Discrete Inverse Lagrangian Backtracker (`backtrack.py`)

Traces reverse trajectories from candidate seafloor sites or downstream surface sightings backward in time:

1. **3D Vertical Ascent**:
   $$\Delta \mathbf{x}_{\text{ascent}} = -(\vec{V}_{\text{deep}} + \vec{V}_{\text{glide}}) \cdot \frac{Z_{\text{depth}}}{w_{\text{term}}}$$
   Reverses deep ocean currents and hydrodynamic hull glide from seafloor coordinates to the Surface Point of Sink (SPS) ensemble.
2. **Coastline-Blocked Reverse Surface Drift**:
   $$\mathbf{x}(t - \Delta t) = \mathbf{x}(t) - \vec{V}_{\text{effective}}(t) \cdot \Delta t$$
   Evaluates moving storm tracks at reverse timestamps (`start_elapsed_hours - elapsed`) while preventing marine particles from crossing islands or landmasses (allowing stranded beach recoveries to step seaward).
3. **Velocity Gating & Spatial Intersection (`compute_intersection`)**:
   Bounds reverse velocities to physical hull speed ceilings and computes forward/backward spatial overlap diagnostics.

---

## 5. Continuous Physics-Informed Neural ODE (`neural_ode.py`)

Continuous-time PyTorch RK4 trajectory solver for inverse drift reconstruction:

$$\frac{d\mathbf{x}}{dt} = f_{\theta}(\mathbf{x}(t), t, \mathbf{u}(t))$$

$$\mathcal{L} = \mathcal{L}_{\text{data}} + \lambda_{\text{ns}} \mathcal{L}_{\text{Navier-Stokes}} + \lambda_{\text{speed}} \mathcal{L}_{\text{speed}}$$

* **$\mathcal{L}_{\text{Navier-Stokes}}$ (Dimensionless Kinematic & Smoothness Residual)**: Penalizes normalized departure from physical reverse drift $\|f_{\theta} - \vec{V}_{\text{phys,rev}}\|^2 / V_{\max}^2$ (incorporating vessel wind leeway, surface currents, and draft-averaged Stokes drift) alongside time-scaled divergence smoothness $(T_0 \nabla \cdot \vec{V})^2$.
* **$\mathcal{L}_{\text{speed}}$ (Maximum Hull Speed Penalty)**: Penalizes speeds above $V_{\max}$ using exact forcing vector `[u_wind, v_wind, u_curr, v_curr, u_stokes, v_stokes]`.

---

## 6. Dynamic Foundering Hazard Model (`foundering.py`)

Pre-loss empirical logistic hazard model (`fit_empirical_outcomes`, with optional `coxph` mode when observed time-to-foundering durations exist) paired with Hierarchical Bayesian partial pooling across era-stratified vessel macro-archetypes ($\omega_j = \frac{n_j}{n_j + \kappa}$). Trained strictly on pre-loss sea-state energy and hull freeboard/stress (excluding scuttled/combat losses and resting-site bathymetry), converting predicted event probability over a 12-hour storm reference window to hourly hazard $\lambda(\mathbf{x}) = -\ln(1 - p_{\text{event}}(\mathbf{x})) / T_{\text{ref}}$ and step probability $1 - \exp(-\lambda \Delta t / 3600)$.

---

## 7. Convoy Breakdown Graph Attention Network (`convoy_gnn.py`)

Two-layer Graph Attention Network (`GATConv`) over offshore-routed historical Caribbean shipping corridors ([`caribbean_convoy_routes.geojson`](../../data/networks/caribbean_convoy_routes.geojson): 21 nodes, 25 routes). Uses geometric polyline midpoints for storm-distance calculations, trains on pre-2010 NOAA IBTrACS hurricane crossings combined with training-partition corridor wreck density, and evaluates out-of-sample on post-2010 IBTrACS crossings.

---

## 8. Archaeological Debris Field & Post-Depositional Dispersal (`debris_field.py`, `post_depositional.py`)

* **`debris_field.py`**: Dual-component bivariate Gaussian seafloor footprint separating an anchored primary ballast mound from an elongated downstream light-artifact scatter trail (Muckelroy, 1978).
* **`post_depositional.py`**: Replays the full 1851–2026 NOAA IBTrACS tropical cyclone chronology within 150 km of each site (`extract_site_storm_chronology`), evaluating near-bed wave orbital velocities $u_b = \frac{\pi H_s}{T_p \sinh(kd)}$, ballast scour depth, and Shields bedload artifact saltation, exporting GeoJSON features (`initial_touchdown_site`, `ballast_mound_95_percent_contour`, `migrated_artifact_scatter_centroid`, `secondary_scatter_95_percent_contour`, `storm_driven_migration_vector`).

---

## 9. Historical, Blind Holdout & Missing-Wreck Search (`bidirectional_search.py`, `validation.py`)

Couples `ForwardDriftSimulator`, `InverseBacktrackModel`, `ReverseLagrangianBacktracker`, `PhysicsInformedNeuralODE`, and `DynamicFounderingModel` over 3-arc-second (`~90 m`) NOAA CRM + 30-arc-second NOAA ETOPO 2022 composite bathymetry, Natural Earth 10m vector coastlines, daily HYCOM / monthly NOAA AOML currents, HYCOM GLBy0.08 3D multi-depth currents, harmonic shelf tides, moving NOAA IBTrACS tracks, prior negative-survey updating, and multi-hypothesis mixtures, extracting non-rectangular 50%/80%/95% HPD contour polygons via `contourpy`:
* **10 Documented Wrecks (1622–2015, withheld from inverse calibration)**: 90.0% 95%-containment (9/10), 70.0% 80%-containment (7/10), 60.0% 50%-containment (6/10), 89.5% mean SAR, 83.9% seafloor termination, and 5.62 km mean centroid error.
* **10 Strictly Blind Out-of-Sample NOAA AWOIS Holdout Wrecks (`run_blind_paired_benchmark`)**: High-precision hydrographic survey pairs evaluated with zero parameter tuning, zero downstream debris clues, uniform Tier-2 prior, and date-specific ERA5 winds — 100.0% 95%-containment (10/10), 100.0% 80%-containment (10/10), 100.0% 50%-containment (10/10), 75.1% mean SAR, and 2.99 km mean centroid error.
* **6 Self-Contained Missing-Wreck Folders (`cases/missing/<case_id>/`)**: *SS Marine Sulphur Queen* (1963), *1715 Fleet Unfound Consort*, *USS Cyclops* (1918), *USS Sea Hawk* (1919), *HMS Atalanta* (1880), and *SS Sylvia L. Ossa* (1976), packaged via `scripts/build_case_packages.py` and `scripts/build_web_explorer.py` into per-case `dossier.yaml`, `README.md`, `search_contours.png`, `search_map.html`, and the zero-backend interactive web explorer `docs/explorer/index.html`.

---

## 10. Hybrid Physics-Guided ML Pipeline (`hybrid_pipeline.py`, `classifiers.py`, `drift_residual.py`)

* **Unsupervised Corridors & Regimes**: Haversine `DBSCAN` coastal corridors and `StandardScaler → PCA → k-means` physical regimes across 5,640 multi-source wrecks.
* **Cyclone Time-Series Forecasting**: Seasonal decomposition, ADF stationarity testing, `ACF`/`PACF`, and temporal-holdout `ARMA(3,0,3)` / `SARIMA(1,0,1)(1,0,1,12)` forecasting on 2,110 monthly WMO 6-hourly `TS`/`SS` ACE observations (1950–2025).
* **Drift & Bathymetry Residual Modeling**: Top-3 causal physics baselines paired with cross-validated `Ridge`, `LASSO`, and `Huber` residual models on 6,004 NOAA GDP drifter legs (`GroupKFold` by buoy) and 1,102 directly sounded shipwrecks evaluated under $1^\circ \times 1^\circ$ spatial-block cross-validation without post-survey `CATWRK` features.
* **Scenario Weighting & Casualty Classifiers**: Inner-CV calibrated Top-3 scenario rankers, tree-ensemble drift residuals ($R^2 = 0.770$, `9.58–9.59 km` mean error), dual strictly-pre-loss (`0.794` reef ROC-AUC) vs. site-context (`0.800` reef ROC-AUC) casualty-fate classification (`783` vessels), and physical-feature NOAA S-57 hazard classification (`4,332` charted wrecks, ROC-AUC `0.826`).

---

## 11. Supervised Retraining Pipeline (`retrain_pipeline.py`)

Retrains `DynamicFounderingModel` (strictly pre-loss empirical outcome mode), `ConvoyBreakdownGNN`, `DriftResidualCorrector`, and `InverseBacktrackModel` on the 572 natural marine casualties (`428` train / `144` test after excluding scuttled and combat losses), 6,004 NOAA GDP drift pairs, and 48 provenance-verified paired found wrecks (28 calibration + 10 withheld benchmarks + 10 withheld blind holdouts), saving checkpoints and out-of-sample blind localization metrics to `data/processed/`.
