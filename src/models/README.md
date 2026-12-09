# Simulation Engines & Machine Learning Models (`src/models/`)

This package contains the forward Monte Carlo particle drift simulator, reverse-time trajectory backtracker, bi-directional spatial closure engine, Physics-Informed Neural ODE solver, dynamic foundering survival model, convoy Graph Attention Network, post-depositional dispersal model, and hybrid physics-guided machine learning pipelines.

---

## 1. Bi-Directional Coupling Architecture

Forward drift simulation and inverse backtracking operate as coupled components:

```mermaid
flowchart TD
    subgraph InverseLoop["1. Inverse Backtrack (Discovered Ground Truth Wrecks)"]
        WRECKS["Confirmed Seafloor Wreck Coordinates<br/>(Atocha, Santa Margarita, HMS Looe, El Faro)"] --> ASCENT["3D Terminal Ascent (-V_deep)"]
        ASCENT --> SPS["Calculated Surface Point of Sink (SPS)"]
        SPS --> WEATHER["Sample Bathymetry & IBTrACS at SPS Timestamp"]
    end

    subgraph MLLoop["2. Supervised Survival Learning"]
        WEATHER --> TRAIN["Extracted Training Features:<br/>• Sustained Wave Height (Hs)<br/>• Wave Steepness & Period (Tp)<br/>• Wind Stress Integral<br/>• Hull Cargo & Draft"]
        TRAIN --> CPH["Cox Proportional Hazards +<br/>Bayesian Partial Pooling (foundering.py)"]
    end

    subgraph ForwardLoop["3. Forward Drift Simulation"]
        CPH --> FORWARD["Forward Engine (forward_drift.py)<br/>Triggers underwater descent<br/>when learned hazard rate is breached"]
    end
```

### Dual Role of the Backtracker
1. **Supervised Survival Label Extraction**: Tracing confirmed seafloor wrecks backward through multi-depth current vectors estimates the Surface Point of Sink (SPS). Intersecting the SPS with historical bathymetry and storm records provides environmental stress covariates for training the foundering survival model.
2. **Bi-Directional Bayesian Closure**: For historical losses with independent downstream evidence (recovered debris, survivor rescues, or wreckage sightings), forward particles seeded from the Last Known Position (LKP) are intersected with reverse particles propagated from the downstream evidence via 2D Gaussian KDE ($P_{\text{joint}} \propto P_{\text{fwd}} \cdot P_{\text{bwd}}^{\gamma}$), yielding calibrated 50%, 80%, and 95% seafloor search polygons.

---

## 2. Forward Monte Carlo Drift Engine (`forward_drift.py`)

Propagates ensemble particle swarms under coupled stochastic forces:
$$\vec{V}_{\text{particle}}(t) = \vec{V}_{\text{current}}(t, \mathbf{x}) + \vec{U}_{\text{Stokes}}(t, \mathbf{x}) + \vec{L}(t, \vec{U}_{10})$$
where leeway drift $\vec{L}$ includes downwind and crosswind components with stochastic jibe tack switching:
$$P(\text{jibe}) = 1 - e^{-\lambda_{\text{jibe}} \Delta t}$$

### Crew Behavioral State Machine
Simulates discrete maritime transitions under severe weather:
1. **`SAILING_DAMAGED`**: Steered drift under jury rig.
2. **`HEAVED_TO`**: Bow into seas; downwind leeway drops by $50\%$.
3. **`JETTISONING_CARGO`**: Triggered when cumulative stress reaches $45\%$ of structural capacity, reducing cargo mass by $40\%$ and increasing reserve buoyancy.
4. **`DERELICT_DEAD_DRIFT`**: Loss of steering; passive unpowered leeway drift.
5. **`GROUNDED_ON_REEF`**: Terminal state when effective depth $D_{\text{eff}} \le Z_{\text{draft}}$.
6. **`FOUNDERED`**: Terminal state when cumulative structural fatigue or the survival hazard breaches threshold, triggering 3D water-column descent and debris field deposition.

---

## 3. Archaeological Debris Field Model (`debris_field.py`)

Generates a two-component bivariate Gaussian seafloor footprint (Muckelroy, 1978):
* **Primary Ballast Mound**: Dense anchors, ordnance, and ballast settle near touchdown $\mathbf{x}_{\text{touchdown}}$ with axes scaled to vessel length and beam.
* **Peripheral Scatter Trail**: Lighter timbers, rigging, and cargo drift downstream along the deep current vector $\vec{V}_{\text{deep}}$ during descent, forming an elongated secondary dispersal ellipse.
* **Output**: GeoJSON FeatureCollection with 95% confidence contour polygons.

---

## 4. Discrete Inverse Lagrangian Backtracker (`backtrack.py`)

Traces reverse trajectories from candidate seafloor sites or downstream surface sightings backward in time:

1. **3D Vertical Ascent**:
   $$\Delta \mathbf{x}_{\text{ascent}} = -(\vec{V}_{\text{deep}} + \vec{V}_{\text{glide}}) \cdot \frac{Z_{\text{depth}}}{w_{\text{term}}}$$
   Reverses deep ocean currents and hydrodynamic hull glide from seafloor coordinates to the Surface Point of Sink (SPS) ensemble.
2. **Reverse Surface Drift**:
   $$\mathbf{x}(t - \Delta t) = \mathbf{x}(t) - \vec{V}_{\text{effective}}(t) \cdot \Delta t$$
   Integrates surface wind, Ekman shear, Stokes drift, and rig-specific leeway backward in time.
3. **Velocity Gating**:
   Bounds reverse velocities to physical maximum sailing speeds ($V_{\max} \le 6\text{ knots} \approx 3.087\text{ m/s}$) to limit reverse-time diffusion.
4. **Spatial Intersection (`compute_intersection`)**:
   Computes the spatial overlap between forward-propagated and reverse-backtracked particle clouds to produce the Maximum A Posteriori (MAP) search polygon.

---

## 5. Continuous Physics-Informed Neural ODE (`neural_ode.py`)

Continuous-time PyTorch RK4 trajectory solver for inverse drift reconstruction:

$$\frac{d\mathbf{x}}{dt} = f_{\theta}(\mathbf{x}(t), t, \mathbf{u}(t))$$

### Loss Formulation
$$\mathcal{L} = \mathcal{L}_{\text{data}} + \lambda_{\text{ns}} \mathcal{L}_{\text{Navier-Stokes}} + \lambda_{\text{speed}} \mathcal{L}_{\text{speed}}$$

* **$\mathcal{L}_{\text{Navier-Stokes}}$ (Horizontal Continuity)**: Penalizes divergence in the horizontal velocity field via PyTorch autograd:
  $$\nabla \cdot \vec{V} = \frac{\partial u}{\partial x} + \frac{\partial v}{\partial y} = 0, \quad \mathcal{L}_{\text{ns}} = \mathbb{E}[(\nabla \cdot \vec{V})^2]$$
* **$\mathcal{L}_{\text{speed}}$ (Maximum Hull Speed Penalty)**:
  $$\mathcal{L}_{\text{speed}} = \mathbb{E}\left[\max(0, \|\vec{V}\| - V_{\max})^2\right]$$
* **Integrator**: Built-in 4th-order Runge-Kutta (`rk4_step`) and Euler integrators exporting GeoJSON LineString trajectories.

---

## 6. Dynamic Foundering Survival Model (`foundering.py`)

Cox Proportional Hazards survival model (`lifelines.CoxPHFitter`) predicting foundering hazard from wave energy and hull fatigue:

$$\lambda(t \mid \mathbf{X}) = \lambda_0(t) \exp(\boldsymbol{\beta}^T \mathbf{X}) \cdot \theta_{\text{archetype}}$$

### Hierarchical Bayesian Partial Pooling
To address sample sparsity across historical vessel designations, subtype hazard multipliers shrink toward their parent Macro-Archetype prior:
$$\theta_j = \omega_j \hat{y}_j + (1 - \omega_j) \mu_k, \quad \omega_j = \frac{n_j}{n_j + \kappa}$$
* For common subtypes ($n_j \gg 1$), $\omega_j \to 1$.
* For rare subtypes ($n_j = 1$), $\omega_j \to 0$, shrinking toward the macro-archetype baseline $\mu_k$.

### Forward Simulator Coupling
At each time step $\Delta t$, foundering probability is evaluated as:
$$P(\text{founder in }[t, t+\Delta t]) = 1 - \exp\left(-\lambda(t \mid \mathbf{X}) \cdot \frac{\Delta t}{3600}\right)$$
When triggered, particles transition to `ParticleState.FOUNDERED`, initiating 3D water-column descent and debris field deposition.

---

## 7. Convoy Breakdown Graph Attention Network (`convoy_gnn.py`)

Models historical shipping network connectivity and estimates corridor detachment risk under tropical cyclones:

* **Maritime Route Graph**: Graph $\mathcal{G} = (\mathcal{V}, \mathcal{E}, \mathbf{X})$ loaded from [`caribbean_convoy_routes.geojson`](../../data/networks/caribbean_convoy_routes.geojson) containing 21 ports, submerged harbors, roadsteads, and choke points connected by 25 corridors.
* **Message Passing (`GATConv`)**: Two-layer Graph Attention Network with node features (coordinates, 10 m wind speed, wave height, distance to storm eye, local fleet density) and edge features (corridor distance, empirical wreck hazard, current speed, headwind angle, storm intensity).
* **Training & Evaluation**: Trained on pre-2010 NOAA IBTrACS hurricane crossings combined with empirical multi-source corridor wreck density, and evaluated out-of-sample on post-2010 IBTrACS crossings. Outputs per-corridor straggler probability $P(\text{straggler} \mid e) \in [0, 1]$ and scatter drift offset vectors $(\Delta u, \Delta v)$.

---

## 8. Post-Depositional Site Formation (`post_depositional.py`)

Simulates multi-century tropical cyclone reworking of seafloor wreck sites from loss year to the present (Muckelroy, 1978; Mathewson, 1986):

* **Immobile Primary Core**: Dense ballast, ordnance, and anchors remain near $\mathbf{X}_{\text{touchdown}}$, developing sediment scour depressions ($\Delta z_{\text{scour}}$).
* **Mobile Secondary Scatter**: In shallow water ($d < 50\text{ m}$), storm waves induce near-bed orbital velocities $u_b = \frac{\pi H_s}{T_p \sinh(kd)}$. When $u_b \ge 0.8\text{ m/s}$, lighter artifacts saltate downstream along the surge vector.
* **GeoJSON Exports**: Emits `initial_touchdown_site`, `ballast_mound_95_percent_contour`, `migrated_artifact_scatter_centroid`, `secondary_scatter_95_percent_contour`, and `storm_driven_migration_vector`.

---

## 9. Historical Bi-Directional Validation & Missing-Wreck Search (`bidirectional_search.py`, `drift_residual.py`, `validation.py`)

Couples `ForwardDriftSimulator`, `ReverseLagrangianBacktracker`, `PhysicsInformedNeuralODE`, the trained 784-vessel CoxPH survival model (`foundering_model.pkl`), and the NOAA GDP climatological drift residual corrector (`drift_residual_model.pkl`) over NOAA ETOPO1 bathymetry (`caribbean_etopo1.nc`), NOAA AOML monthly surface currents (`caribbean_currents_monthly.nc`), and NOAA IBTrACS cyclones across:
* **10 Documented Wrecks (1622–2015)**: *Atocha*, *Santa Margarita*, *Urca de Lima*, *HMS Looe*, *HMS Fowey*, *El Cazador*, *SS Central America*, *RMS Rhone*, *SS Valbanera*, and *SS El Faro* — 100.0% 95%-containment (90.0% at 80%, 40.0% at 50%), 87.5% mean SAR, 85.0% seafloor termination, and 6.99 km mean centroid error.
* **3 Undiscovered Wrecks (`MISSING_HISTORICAL_WRECKS`)**: *SS Marine Sulphur Queen* (1963; 86.3% SAR), *1715 Fleet Unfound Consort* (87.1% SAR), and *USS Cyclops* (1918; 80.0% SAR), exported to `data/processed/missing_wrecks_search_polygons.geojson`.

---

## 10. Hybrid Physics-Guided ML Pipeline (`hybrid_pipeline.py`, `classifiers.py`)

* **Unsupervised Corridors & Regimes (`fit_spatial_corridors_dbscan`, `fit_casualty_regimes_pca_kmeans`)**: Haversine `DBSCAN` coastal corridors and `StandardScaler → PCA → k-means` physical regimes across 5,641 multi-source wrecks.
* **Cyclone Time-Series Forecasting (`run_ibtracs_time_series_forecast`)**: Seasonal decomposition, ADF stationarity testing, `ACF`/`PACF`, and temporal-holdout `ARMA(2,0,1)` / `SARIMA` forecasting on 1950–2025 IBTrACS monthly cyclone energy.
* **Drift & Bathymetry Residual Modeling (`run_physics_baseline_scenarios`, `run_drift_residual_ablation`, `run_shipwreck_depth_residual_ablation`)**: Top-3 causal physics baselines paired with cross-validated `Ridge`, `LASSO`, and `Huber` residual models on 6,004 NOAA GDP drifter legs (`GroupKFold` by buoy) and 1,102 directly sounded shipwrecks (with in-fold `RegimeClusterFeatureAdder`).
* **Scenario Weighting & Casualty Classifiers (`run_scenario_weighting_and_ensembles`, `run_historical_fate_classification`, `run_noaa_hazard_classification`)**: Out-of-fold calibrated Top-3 scenario rankers (`KNN`, `LogisticRegression`, `DecisionTree`, `RandomForest`, `HistGradientBoosting`), tree-ensemble drift residuals ($R^2 = 0.771$, `9.55–9.57 km` mean error), pre-loss historical fate classification, and 4,332-wreck NOAA S-57 hazard classification.

---

## 11. Supervised Retraining Pipeline (`retrain_pipeline.py`)

Retrains `DynamicFounderingModel`, `ConvoyBreakdownGNN`, and `DriftResidualCorrector` on the 784 NOAA-enriched historical vessels (`data/processed/clean_shipwrecks.jsonl`, 590 train / 194 test, 125 right-censored near-misses) and 6,004 NOAA GDP drift pairs:
* Uses NOAA IBTrACS wind exposure (82.1% real NOAA forcing across 229 precise sites and 415 maritime gazetteer matches), ETOPO1 water depths (including depths sampled at backtracked precise SPS coordinates), pre-2010 vs. post-2010 IBTrACS storm crossings with empirical corridor wreck density for the Convoy GAT, and buoy-grouped `GroupKFold` cross-validation for the climatological drift residual velocity corrector (`data/processed/drift_residual_model.pkl`).
* Writes holdout metrics (Harrell's $C$-index `0.7673`, Brier score `0.1935`, backtracker SAR `97.1%`, and post-2010 GNN validation loss `0.00142`) to `data/processed/retraining_metrics.json`.
