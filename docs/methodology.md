# Mathematical & Physical Methodology

This document details the fluid-mechanics formulations, hull geometry parameterizations, inverse verification equations, survival hazard models, and statistical closure methods implemented in **Stochastic Marine Drift (SMD)**. For a visual and non-technical overview, see the main [README.md](../README.md); for dataset inventories, cross-validation designs, and full empirical tables, see [benchmarks_and_data.md](benchmarks_and_data.md).

---

## 1. Universal Physical Hull Geometry & Cross-Century Scaling

Historical casualty records span four centuries of naval architecture, from 16th-century high-poop wooden galleons to 20th-century steel freighters. Rather than fitting isolated drift coefficients to individual ship names, every vessel in [`src/profiles/vessel_class.py`](../src/profiles/vessel_class.py) and [`src/profiles/presets.py`](../src/profiles/presets.py) is parameterized through shared physical dimensions and mass:

* **Projected Above-Water Windage Area ($A_{\text{above}}$, $\text{m}^2$)**:
  $$A_{\text{above}} = L \cdot \left(F + H_{\text{super/rig}} \cdot s_{\text{rig}}\right)$$
  where $L$ is waterline length, $F$ is hull freeboard, $H_{\text{super/rig}}$ is superstructure or standing mast height above deck, and $s_{\text{rig}} \in [0, 1]$ is aerodynamic solidity (accounting for spars, rigging, and sails or deckhouses).
* **Submerged Lateral Hull Area ($A_{\text{below}}$, $\text{m}^2$)**:
  $$A_{\text{below}} = L \cdot T \cdot C_{\text{lat}}$$
  where $T$ is keel draft and $C_{\text{lat}}$ is the lateral underwater profile coefficient.
* **Dimensionless Aerodynamic-to-Hydrodynamic Windage Ratio ($R_w$)**:
  $$R_w = \sqrt{\frac{A_{\text{above}}}{A_{\text{below}}}}$$
  Balancing quadratic aerodynamic drag ($\frac{1}{2}\rho_a C_{d,a} A_{\text{above}} |\vec{U}_{10} - \vec{V}|^2$) against quadratic hydrodynamic lateral resistance ($\frac{1}{2}\rho_w C_{d,w} A_{\text{below}} |\vec{V} - \vec{V}_{\text{water}}|^2$) yields an equilibrium leeway speed proportional to $R_w \sqrt{\rho_a / \rho_w} \, |\vec{U}_{10}|$. Because $R_w$ and displacement mass ($M_{\text{disp}}$) are physically observable across eras, windage and subsurface descent parameters calibrated on instrumented 20th-century wrecks transfer directly to pre-1900 wooden and iron vessels.
* **Volumetric Tonnage Scaling**: When archival sources report only vessel rig class and tonnage $M$, linear dimensions scale around the macro-archetype reference displacement $M_{\text{ref}}$ via $s = \operatorname{clip}\!\left((M / M_{\text{ref}})^{1/3}, \, 0.6, \, 1.8\right)$.

When crew remain aboard prior to abandonment, [`src/models/forward_drift.py`](../src/models/forward_drift.py) tracks discrete operational states (`SAILING_DAMAGED`, `HEAVED_TO`, `JETTISONING_CARGO`, `DERELICT_DEAD_DRIFT`, `GROUNDED_ON_REEF`, and `FOUNDERED`), adjusting downwind leeway and reserve buoyancy as structural wave stress accumulates.

### 1.1 Progressive Flooding, Dismasting, Anchor Dragging & Cargo Specific Gravity
Rather than holding hull geometry fixed until an abrupt sinking event, [`src/profiles/vessel_class.py`](../src/profiles/vessel_class.py) and [`src/models/forward_drift.py`](../src/models/forward_drift.py) evolve above- and below-water geometry continuously during severe casualties:
* **Progressive Hull Flooding & Dynamic Trim**: Once cumulative structural stress exceeds $35\%$ of capacity, water ingress $f_{\text{flood}}(t) \in [0, 0.88]$ reduces reserve freeboard $F_{\text{eff}}(t) = F_0 \max(0.15, 1 - 0.78 f_{\text{flood}})$ and deepens keel draft $T_{\text{eff}}(t) = T_0 (1 + 0.42 f_{\text{flood}})$, while free-surface sloshing amplifies internal structural stress by $(1 + 0.30 f_{\text{flood}})$. Because $A_{\text{above}}(t)$ shrinks while $A_{\text{below}}(t)$ grows, the instantaneous windage multiplier $R_w(t) / R_{w,0}$ decreases smoothly, shifting a swamped vessel from wind-dominated leeway toward current- and wave-dominated drift.
* **Hurricane Dismasting**: Masted vessels exposed to wind gusts $\ge 24\text{ m/s}$ under structural stress experience a Poisson dismasting hazard, shedding $62\%$ of standing rig windage when spars snap or are cut away.
* **Outer-Shelf Anchor Dragging**: Before losing steerage on shallow coastal approaches ($1.4 T_{\text{eff}} \le d \le 20\text{ m}$) in storm winds ($\ge 18\text{ m/s}$), crews deploy bow anchors that retard surface drift by $68\%$ until wave and wind tension part the anchor cables.
* **Cargo Density & Mid-Water Breakup**: `cargo_density_class` (`light_buoyant`, `standard_mixed`, `dense_bullion_ore`) scales flooding rates and terminal descent speed $w_{\text{term}}$. Slender modern bulk carriers and tankers ($L/B \ge 6.4$) carrying dense ore or molten sulphur in deep water ($d \ge 250\text{ m}$) model stochastic mid-water hull breakup into steeper-sinking stern/machinery and wider-gliding bow sections, with underwater glide headings biased along the vessel's storm-drift / weathervaning axis.

### 1.2 Two-Axis Era Classification & Paleoclimate Boundary Adjustments
[`src/modules/paleoclimate.py`](../src/modules/paleoclimate.py) separates **chronological era (`year`)** from **vessel construction (`VesselProfile`)** so modern wooden tall-ship losses receive modern satellite oceanography alongside timber-hull physics, whereas 16th–19th century losses incorporate regional paleoclimate boundary conditions:
1. **Historical Sea-Level & Subsidence Curve ($\Delta\text{SL}(\text{year}, \phi, \lambda)$)**: Subtracts eustatic Western Atlantic sea-level rise ($\approx -0.36\text{ to }-0.40\text{ m}$ in 1600–1715; $-0.22\text{ m}$ in 1850; $0.0\text{ m}$ today) plus localized Holocene deltaic subsidence over the Mississippi River Delta shelf directly inside submerged bathymetric depth queries.
2. **Little Ice Age Storm & Boundary-Current Scaling**: Pre-1860 reconstructed tropical hurricane analogs scale peak wind speed by $0.94\text{–}1.00$ to reflect $\approx 0.9^\circ\text{C}$ cooler Little Ice Age Caribbean SST Potential-Intensity ceilings (leaving winter extratropical *Nortes* and directly observed post-1851 IBTrACS best-track storms un-discounted), while Florida Current / Gulf Stream background speeds scale by $0.93\text{–}1.00$ per Straits of Florida paleoceanographic core reconstructions.

---

## 2. Forward Surface Drift Kinematics

From an initial Last Known Position (LKP) sampled from an era-calibrated anisotropic spatial and temporal prior $\mathbf{\Sigma}_0$ ([`src/ingest/epistemic.py`](../src/ingest/epistemic.py)—capturing tight celestial latitude versus elongated dead-reckoning longitude uncertainty and unmeasured current drift on pre-1780 losses, or weighted multi-hypothesis LKP mixtures) and rejecting/resampling any particle drawn onto vector land polygons, each ensemble member $\mathbf{x}_i(t) = (\phi_i(t), \lambda_i(t))$ is integrated forward in time via second-order Runge-Kutta (RK2 midpoint) stepping in [`src/models/forward_drift.py`](../src/models/forward_drift.py):

$$\frac{d\mathbf{x}}{dt} = \vec{V}_{\text{geo}}(\mathbf{x}, m) + \vec{V}_{\text{res}}(\mathbf{x}) + \vec{V}_{\text{tide}}(\mathbf{x}, t) + \vec{V}_{\text{Ekman,anom}}(\mathbf{x}, t) + \vec{U}_{\text{Stokes}}(\mathbf{x}, t) + \vec{L}(\vec{U}_{10}, \text{hull}) + \vec{V}_{\text{tactical}}(\mathbf{x}, \vec{U}_{10}) + \vec{\eta}_{\text{OU}}(t)$$

where $\vec{V}_{\text{tactical}}$ ([`src/modules/roadstead_network.py`](../src/modules/roadstead_network.py)) is active while the crew retains partial steerage (`SAILING_DAMAGED`, undismasted), steering across the wind to claw off shoaling lee shores or bearing away toward reachable downwind hurricane roadsteads within $45\text{ nmi}$ before severe seas force the ship to heave to.

### 2.1 Eddy-Resolving Daily Ocean Currents, Meander Ensembles & Anomalous Ekman Transport
* **Eddy-Resolving Daily 3D Ocean Reanalysis (1993–present)**: [`src/modules/eddy_currents.py`](../src/modules/eddy_currents.py) (`HistoricalEddyCurrentProvider`) fetches and locally caches date-specific 3D ocean current patches from 1/12° ($\approx 8\text{ km}$) HYCOM GOFS 3.1 (`GLBv0.08/expt_53.X`, 1994–2015), HYCOM `GLBy0.08/expt_93.0` (2018–2024), and NOAA PSL GODAS, resolving the exact Loop Current, Gulf Stream, and mesoscale eddy state on the day of loss across 10 depth levels ($0\text{–}4,000\text{ m}$).
* **Climatological Currents & Pre-1993 Meander Ensembles ($\vec{V}_{\text{geo}}$)**: For pre-1993 losses where satellite altimetry does not exist, background surface currents are interpolated from NOAA AOML Global Drifter Program $0.25^\circ$ monthly climatology ([`src/modules/current.py`](../src/modules/current.py)) with $C^0$-continuous coastal attenuation. Rather than evaluating a single blurred 30-year monthly mean jet, `sample_meander_realization` draws coherent cross-stream lateral shifts ($\pm 34\text{ km}$ perpendicular to the streamline) across ensemble particles to span inshore, central, and offshore Gulf Stream and Loop Current meander realizations.
* **Climatological Residual Correction ($\vec{V}_{\text{res}}$)**: Optional spatial residual velocity field learned from 6,004 NOAA GDP 24-hour buoy trajectories ([`src/models/drift_residual.py`](../src/models/drift_residual.py)).
* **Anomalous Surface Ekman Shear ($\vec{V}_{\text{Ekman,anom}}$)**: Surface wind stress $\tau = \rho_a C_d |\vec{U}_{10}|^2$ drives an Ekman surface velocity deflected $45^\circ$ to the right of the wind in the Northern Hemisphere ($f = 2\Omega\sin\phi > 0$):
  $$V_0 = \frac{\tau}{\rho_w \sqrt{|f| A_z}}$$
  Because 15 m drogued drifter climatology already embeds steady seasonal trade-wind Ekman transport, `compute_anomalous_ekman_velocity` subtracts background trade-wind stress and applies only the excess storm-driven Ekman anomaly, avoiding double-counting under calm or moderate conditions.

### 2.2 Draft-Averaged Stokes Wave Transport
Surface gravity waves impart Lagrangian mass transport aligned with wave propagation ([`src/modules/stokes.py`](../src/modules/stokes.py)). For significant wave height $H_s$, peak period $T_p$, and deep-water wavenumber $k = 4\pi^2 / (g T_p^2)$, surface Stokes drift is:

$$U_s(0) = \frac{\pi^3 H_s^2}{g T_p^3}, \qquad U_s(z) = U_s(0) e^{2kz} \quad (z \le 0)$$

Integrating vertically from the waterline ($z = 0$) to vessel draft ($z = -T$) yields the effective hull-averaged Stokes speed:

$$\bar{U}_s(T) = \frac{1}{T} \int_{-T}^{0} U_s(0) e^{2kz} \, dz = U_s(0) \frac{1 - e^{-2kT}}{2kT}$$

### 2.3 Harmonic Shelf Tides
[`src/modules/tides.py`](../src/modules/tides.py) evaluates four principal astronomical tidal constituents ($M_2, S_2, K_1, O_1$) referenced to the J2000.0 UTC epoch (`2000-01-01 12:00:00 UTC`):

$$\eta_{\text{tide}}(\mathbf{x}, t) = \sum_{c \in \{M_2, S_2, K_1, O_1\}} A_c(\mathbf{x}) \cos\!\left(\omega_c (t_{\text{epoch}} + t) - \psi_c(\mathbf{x})\right)$$

Regional sub-basin amplitudes and angular offsets capture micro-tidal open-Caribbean regimes versus amplified Gulf Coast, Bahamas bank, and Southeast U.S. shelf tides, coupling $\eta_{\text{tide}}$ into shallow reef keel-clearance checks and generating depth-amplified onshore flood/ebb shelf currents $\vec{V}_{\text{tide}}(\mathbf{x}, t)$.

### 2.4 Moving Parametric Cyclone Vortices & Stochastic Fluctuations
For post-1851 storm losses, [`src/modules/extreme_event.py`](../src/modules/extreme_event.py) interpolates multi-fix NOAA IBTrACS v04r01 trajectories (`StormTrack`), computing storm forward translation $(u_{\text{trans}}, v_{\text{trans}})$ by finite differences along the track. At radial distance $r$ from the moving eye, the Holland (1980) barometric pressure and gradient wind profiles are:

$$P(r) = P_c + (P_n - P_c)\exp\!\left(-\left(\frac{R_{\max}}{r}\right)^B\right)$$

$$V_{\text{grad}}(r) = \sqrt{\frac{B}{\rho_a}\left(\frac{R_{\max}}{r}\right)^B (P_n - P_c)\exp\!\left(-\left(\frac{R_{\max}}{r}\right)^B\right) + \left(\frac{rf}{2}\right)^2} - \frac{rf}{2}$$

Note that NOAA IBTrACS `USA_WIND` best-track intensities already include storm forward motion; subtracting a fraction of translation speed before fitting peak vortex rotational speed prevents artificial over-intensification in the right-front quadrant. Boundary-layer reduction, cross-isobar inflow ($15^\circ\text{–}25^\circ$), and smooth radial blending (`blend_cyclone_and_ambient_wind` across $4 R_{\max} \to 10 R_{\max}$) merge the vortex smoothly into synoptic reanalysis winds (ERA5 + ECMWF ERA5-Wave directional swell for 1950–present; ERA5 for 1940–1949; NOAA 20CRv3 + NOAA ICOADS shipboard weather logs for 1836–1939; and NOAA ICOADS digitized shipboard logbooks for 1800–1835 via [`src/modules/reanalysis.py`](../src/modules/reanalysis.py) and [`src/modules/icoads.py`](../src/modules/icoads.py)).

For non-cyclone frontal gales, winter *Nortes*, and squall passages, `HistoricalReanalysisProvider.get_subdaily_series` (and `build_canonical_norte_series` for pre-1836 winter fronts) supplies hourly ERA5 wind + ECMWF ERA5-Wave directional swell $(H_s(t), T_p(t), \theta_{\text{wave}}(t))$ (1950–present) or hourly ERA5 / 3-hourly NOAA 20CRv3 wind time series $(u_{10}(t), v_{10}(t))$ paired with a two-timescale directional wave-relaxation model ($\tau_{\text{sea}} = 1.6\text{ h}$, $\tau_{\text{swell}} = 9.5\text{ h}$). This captures forerunner hurricane swell Stokes drift, decouples lagging pre-frontal swell propagation $\theta_{\text{wave}}(t)$ from rapidly rotating post-frontal winds, and amplifies hull wave stress under crossed seas.

Sub-grid wind gusts and mesoscale current eddies evolve via continuous-time Ornstein-Uhlenbeck autocorrelation ($\tau_{\text{OU}} = 3\text{ h}$) paired with unit-mean Weibull boundary-layer gust multipliers ([`src/modules/wind.py`](../src/modules/wind.py)).

### 2.5 Wind Leeway & Tack Switching
Vessel leeway velocity $\vec{L}$ decomposes into downwind leeway ($L_{\text{dw}} = a_{\text{dw}} |\vec{U}_{10}| + b_{\text{dw}}$) and crosswind leeway ($L_{\text{cw}} = \pm L_{\text{dw}} \tan\theta_{\text{cw}}$), where sign $\pm 1$ switches stochastically according to a Poisson jibe hazard $P(\text{jibe in } \Delta t) = 1 - \exp(-\lambda_{\text{jibe}} \Delta t)$.

---

## 3. Reef Grounding, Foundering Survival & 3D Water-Column Descent

### 3.1 Depth-Limited Wave-Trough Grounding & Vector Coastlines
At both the midpoint and endpoint of every RK2 time increment, [`src/modules/collision.py`](../src/modules/collision.py) and [`src/modules/coastline.py`](../src/modules/coastline.py) test two physical boundaries:
1. **Vector Landmass Intersection**: Segment-polygon intersection against 692 Natural Earth 10m land and island polygons indexed in a `shapely.STRtree`, ensuring narrow cays and barrier islands are never skipped.
2. **Breaking-Limited Under-Keel Clearance & Coral Reef Crests**: Bilinear depth $d = Z_{\text{bathy}}(\phi, \lambda)$—queried from 1/3-arc-second ($\approx 10\text{ m}$) NOAA CUDEM surf-bar DEMs and 3-arc-second ($\approx 90\text{ m}$) NOAA Coastal Relief Model tiles ([`src/modules/coastal_bathymetry.py`](../src/modules/coastal_bathymetry.py)), clamped against 914 NOAA ENC S-57 and Natural Earth coral reef-crest / foul-shoal polygons ([`src/modules/reef_crests.py`](../src/modules/reef_crests.py)), and blending smoothly into 30-arc-second NOAA ETOPO 2022 offshore—is adjusted for historical sea level, instantaneous tidal height $\eta_{\text{tide}}$, and depth-limited breaking wave trough plunge ($H_{s,\text{eff}} = \min(H_s, \, 0.78 \max(0, d + \eta_{\text{tide}}))$):
   $$D_{\text{eff}} = d + \eta_{\text{tide}} - \frac{1}{2} H_{s,\text{eff}} \le T$$
   Breaching $D_{\text{eff}} \le T$ terminates surface drift in `GROUNDED_ON_REEF`.

### 3.2 Pre-Loss Foundering Hazard Model
Open-water foundering is governed by [`src/models/foundering.py`](../src/models/foundering.py). Because historical archives record binary sinking vs. survival outcomes rather than continuous time-to-foundering sensors, `fit_empirical_outcomes` fits a regularized logistic hazard model strictly on **pre-loss covariates**—wind kinetic energy, wave steepness/height, hull freeboard ratio, displacement, and vessel age—excluding combat/scuttled losses and post-loss seafloor depth. Hierarchical Bayesian partial pooling shrinks sparse vessel classes toward the global natural-casualty prior via $\omega_j = n_j / (n_j + \kappa)$. Predicted storm-window event probability $p_{\text{event}}(\mathbf{z})$ converts to an instantaneous hourly hazard rate:

$$\lambda(\mathbf{z}) = -\frac{\ln\!\left(1 - p_{\text{event}}(\mathbf{z})\right)}{T_{\text{ref}}}, \qquad P(\text{founder in } \Delta t) = 1 - \exp\!\left(-\lambda(\mathbf{z}) \frac{\Delta t}{3600}\right)$$

### 3.3 Baroclinic 3D Descent & Seafloor Site Formation
Upon foundering at a Surface Point of Sink (SPS) in water depth $d > T$, [`src/modules/deep_water.py`](../src/modules/deep_water.py) integrates the hull downward through 10 depth levels ($0\text{–}4,000\text{ m}$) of HYCOM GLBy0.08 3D currents (`OceanCurrent3DGrid`):

$$w_{\text{term}} = \sqrt{\frac{2(\rho_{\text{hull}} - \rho_w) V_{\text{disp}} g}{\rho_w C_d A_{\text{proj}}}}, \qquad \Delta \mathbf{x}_{\text{descent}} = \int_{0}^{d} \frac{\vec{V}_{3\text{D}}(\mathbf{x}(z), z) + \vec{V}_{\text{glide}}(z)}{w_{\text{term}}} \, dz$$

Notice that $\vec{V}_{3\text{D}}(\mathbf{x}(z), z)$ is queried at the horizontally evolving latitude and longitude as the hull glides and drifts through deep shear layers (e.g., the Gulf Stream over the Blake Plateau).

Once on the seabed, [`src/models/debris_field.py`](../src/models/debris_field.py) generates a dual-component Muckelroy (1978) bivariate footprint separating the heavy ballast/machinery core from lighter hull/cargo scatter, and [`src/models/post_depositional.py`](../src/models/post_depositional.py) replays every historical cyclone in NOAA IBTrACS (1851–2026) passing within 150 km of the site. Near-bed wave orbital speed $u_b = \pi H_s / (T_p \sinh(kd))$ is compared against the Shields critical bedload threshold to estimate net light-artifact migration and ballast scour depth over centuries.

---

## 4. Backward Modeling, Inverse Verification & Spatial Closure

SMD combines three distinct backward mechanisms—none of which ever access ground-truth wreck coordinates during a search:

### 4.1 Paired-Wreck Inverse Verification (`InverseBacktrackModel`)
[`src/models/inverse_backtracker.py`](../src/models/inverse_backtracker.py) calibrates an interpretable physical inverse displacement model on 40 non-benchmark, non-holdout discovered wrecks (`24 SPS` rapid-sinking pairs + `16 LKP` surface-drift pairs from the 60-wreck `data/paired_found_wrecks.json` catalog spanning `6.5–1,960 m` depth, evaluating environmental forcing strictly at the reported anchor coordinate):

$$\Delta \mathbf{x}_{\text{fwd}} = T_{\text{drift}} \left[c_{\text{curr}} \vec{V}_{\text{curr}} + k_{\text{windage}} R_w \mathbf{R}(\theta_{\text{defl}}) \vec{U}_{10}\right] + \beta_{\text{sub}} \vec{V}_{\text{curr}} t_{\text{descent}}$$

Solved via precision-weighted, ridge-regularized normal equations centered on physical drift theory (weighting modern GPS/LORAN survey pairs above coarser 19th-century visual fixes while applying hierarchical Bayesian partial pooling $\omega_{\text{sail}} = n_{\text{sail}} / (n_{\text{sail}} + \kappa)$ between rigged wooden hulls and powered steel hulls), the calibration yields $k_{\text{windage}} = 0.0226$ (`timber_sail_windage_mult = 0.9444`), $c_{\text{curr}} = 0.2500$, Northern Hemisphere deflection $\theta_{\text{defl}} = +16.11^\circ$, and subsurface scaling $\beta_{\text{sub}} = 0.8287$, together with depth- and duration-scaled uncertainty variances:

$$\sigma_{\text{total}}^2(d, T_{\text{drift}}) = \sigma_{\text{prior}}^2 + \left(\sigma_{\text{sps},0} + \sigma_{\text{sps},z} \, d\right)^2 + \left(\sigma_{\text{lkp},t} \, T_{\text{drift}}\right)^2$$

During any forward search, `score_seafloor_grid` rewinds every candidate seafloor cell $\mathbf{x}_{\text{cand}}$ backward through this inverse operator and evaluates the Gaussian consistency likelihood $P_{\text{check}}(\text{LKP} \mid \mathbf{x}_{\text{cand}}, \text{hull}, \text{env})$. Candidate cells whose implied origin disagrees with the reported LKP under local winds, currents, and depth are down-weighted automatically—even when no floating debris was ever sighted.

### 4.2 Land-Blocked Reverse Lagrangian Backtracking (`ReverseLagrangianBacktracker`)
When independent downstream clues exist (rescued survivors, lifeboats, floating spars, or debris sightings), [`src/models/backtrack.py`](../src/models/backtrack.py) seeds a reverse-time RK2 particle swarm at the sighting coordinates $(\phi_{\text{clue}}, \lambda_{\text{clue}})$ at $t = T_{\text{drift}} + T_{\text{after\_sink}}$:
1. Integrates backward in time ($\Delta \mathbf{x} = -\vec{V}_{\text{eff}}(t)\Delta t$) out to $1.30 \, T_{\text{after\_sink}}$ while sampling sink-time uncertainty uniformly across $[0.70, 1.30] \, T_{\text{after\_sink}}$.
2. Enforces physical velocity ceilings ($|\vec{V}_{\text{eff}}| \le V_{\max}$) and full 10m vector coastline land-blocking at all water depths (allowing beach-stranded clues to step seaward while blocking trajectories from crossing islands).
3. Projects backtracked Surface Point of Sink candidates downward to the seafloor through `OceanCurrent3DGrid` whenever local bathymetry exceeds $30\text{ m}$.

When run in forensic round-trip or SPS reconstruction mode from a known seafloor wreck $( \phi_{\text{wreck}}, \lambda_{\text{wreck}}, d )$, `ReverseLagrangianBacktracker` first integrates `simulate_3d_ascent_backtrack` upward against 3D deep currents and hull glide to reconstruct the **Estimated Surface Point of Sink (SPS)** ensemble before integrating reverse surface drift.

### 4.3 Continuous Physics-Informed Neural ODE (`PhysicsInformedNeuralODE`)
[`src/models/neural_ode.py`](../src/models/neural_ode.py) provides a continuous-time PyTorch RK4 trajectory solver $d\mathbf{x}/dt = f_{\theta}(\mathbf{x}(t), t, \mathbf{u}(t))$ regularized by three dimensionless physical losses:

$$\mathcal{L} = \mathcal{L}_{\text{endpoint}} + \lambda_{\text{ns}} \left(\frac{\|f_{\theta} - \vec{V}_{\text{phys,rev}}\|^2}{V_{\max}^2} + \left(T_0 \, \nabla \cdot f_{\theta}\right)^2\right) + \lambda_{\text{speed}} \, \operatorname{ReLU}\!\left(\frac{\|f_{\theta}\| - V_{\max}}{V_{\max}}\right)^2$$

where $\vec{V}_{\text{phys,rev}} = -(\vec{V}_{\text{curr}} + \vec{U}_{\text{Stokes}} + \vec{L}_{\text{wind}})$ is the exact reverse kinematic drift vector and $T_0$ is the characteristic drift timescale.

### 4.4 Joint 2D KDE Closure, Negative-Survey Updating & Hole-Preserving HPD Contours
[`src/models/bidirectional_search.py`](../src/models/bidirectional_search.py) fuses the forward terminal cloud $P_{\text{fwd}}(\mathbf{x})$, the paired-wreck inverse verification likelihood $P_{\text{check}}(\mathbf{x})$, and (when downstream clues exist) the backtracked clue density $P_{\text{bwd}}(\mathbf{x})$ over a regular geographic grid via calibrated 2D Gaussian Kernel Density Estimation, followed by exact Bayesian post-survey updating across any prior negative sonar or magnetometer surveys $S_k$ with estimated sensor detection probability $P_{\text{detect},k}$:

$$P_{\text{post}}(\mathbf{x}) \propto P_{\text{fwd}}(\mathbf{x}) \cdot P_{\text{check}}(\mathbf{x})^{\alpha} \cdot P_{\text{bwd}}(\mathbf{x})^{\gamma} \prod_{k=1}^{K} \left(1 - P_{\text{detect},k} \cdot \mathbb{I}[\mathbf{x} \in S_k]\right), \qquad (\alpha = 0.35, \; \gamma = 0.45)$$

gated by the Bhattacharyya overlap coefficient ($\sum_{\mathbf{x}} \sqrt{P_1(\mathbf{x}) P_2(\mathbf{x})}$) so contradictory or corrupted clues cannot collapse the distribution onto a spurious numerical midpoint. Sorting normalized grid probabilities in descending order extracts exact 50%, 80%, and 95% Highest Posterior Density (HPD) thresholds, and `contourpy` (`FillType.OuterOffset`) converts those thresholds into RFC 7946 GeoJSON polygons preserving multi-modal islands and annular interior holes (such as dry keys inside a circular reef shoal).

---

## 5. Complementary Machine Learning & Graph Models

* **Buoy-Grouped Ocean Drift Residual Learning ([`src/models/hybrid_pipeline.py`](../src/models/hybrid_pipeline.py), [`src/models/classifiers.py`](../src/models/classifiers.py))**: Evaluates three causal physics drift formulations on 6,004 24-hour NOAA GDP drifter trajectories, weights scenarios out-of-fold via an inner-CV `HistGradientBoosting` ranker, and predicts remaining `(dx, dy)` displacement residuals using `Ridge`, `LASSO`, `Huber`, `RandomForest`, and `HistGradientBoosting` under `GroupKFold` grouped by drifter buoy ID.
* **Spatial-Block Bathymetry Residual Regression**: Predicts fine-scale local wreck depth residuals relative to 1-arc-minute ETOPO1 across 1,102 directly sounded wrecks using $1^\circ \times 1^\circ$ spatial-block cross-validation and in-fold `StandardScaler -> PCA -> k-means` topographic regime indicators.
* **Colonial Convoy Breakdown Graph Attention Network ([`src/models/convoy_gnn.py`](../src/models/convoy_gnn.py), [`src/modules/roadstead_network.py`](../src/modules/roadstead_network.py))**: Two-layer `GATConv` network over an offshore-routed 21-node, 25-corridor Caribbean shipping graph, predicting corridor disruption probabilities from historical IBTrACS hurricane crossings (evaluated on a strict pre-2010 train / post-2010 test split).
* **Monthly Tropical Cyclone Energy Forecasting**: Deseasonalized `ARMA(3,0,3)` and `SARIMA(1,0,1)(1,0,1,12)` models fitted on 1950–2014 monthly WMO 6-hourly `TS`/`SS` Accumulated Cyclone Energy ($\log(1 + \text{ACE})$) and evaluated via 1-step rolling forecasts across 2015–2025.

---

## 6. Experimental Addition: Human & Captain Crisis Decision Modeling (`src/psychology/`)

[`src/psychology/`](../src/psychology/README.md) provides an optional, experimental behavioral layer (default `off`, toggleable to `on` or two-pass Common-Random-Numbers `compare` mode via `--crew-psych {off,on,compare}`). While steerage remains (`SAILING_DAMAGED` / `HEAVED_TO`), it couples four mechanisms on an isolated RNG stream (`psych_rng`):

1. **Institutional `Year` $\times$ `Flag` $\times$ `Service` Priors (`doctrine.py`)**: Chronometer adoption lags between naval warships and merchantmen, the ~1910 wireless SOS threshold for offshore rescue expectation, crew-complement pumping manpower density, and wartime hostile-port avoidance (`is_roadstead_friendly`).
2. **Crew Stamina & Manual Pump Collapse (`fatigue.py`)**: Continuous stamina $E_{\text{crew}}(t) \in [0.08, 1.0]$ evolving under storm wave height $H_s$, active flooding, and night watches, modulating manual bilge-pump flooding rates and softmax decision noise $\tau(t)$.
3. **Navigator "Phantom Position" Belief (`belief.py`)**: Accumulates unmeasured ocean-current set during overcast gales proportional to $1 - \kappa_{\text{nav}}(\text{year}, \text{flag}, \kappa_{\text{local}})$ until lead-line shoaling ($\le 28\text{ m}$) triggers coastal surprise.
4. **Individual Captain Personas (`persona.py` — Klein RPD + Kahneman–Tversky Prospect Theory)**: Bounded Hierarchical Bayesian trait deltas ($\boldsymbol{\theta} = \boldsymbol{\theta}_{\text{era,flag}} + \Delta\boldsymbol{\theta}_{\text{captain}}$, defaulting to $\mathbf{0}$ when the commander is unknown) over loss-frame risk seeking, local shoal familiarity, plan-continuation bias, crisis composure, and tactical beaching affinity.
