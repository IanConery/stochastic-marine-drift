# Decoupled Environmental Physics Modules (`src/modules/`)

This package implements independent numerical solvers for atmospheric, hydrodynamic, tidal, wave, cyclone, bathymetric, and deep-water forcing, along with observational data loaders and archival/multi-source wreck catalog builders. Full governing equations are documented in [`docs/methodology.md`](../../docs/methodology.md).

---

## 1. Physics Modules

### A. Stokes Wave Drift (`stokes.py`)
Narrow-band deep-water wave mass transport acts on surface hulls independently of geostrophic ocean currents:
$$U_s(0) = \frac{\pi^3 H_s^2}{g T_p^3}$$
Vertical depth attenuation:
$$U_s(z) = U_s(0) \exp(2 k z), \quad k = \frac{4\pi^2}{g T_p^2}, \quad z \le 0$$

### B. Atmospheric Turbulence, OU Correlation & Coastal Land-Sea Breeze (`wind.py`)
* **Weibull Stochastic Gust Turbulence**: Samples normalized boundary-layer wind fluctuations preserving $\mathbb{E}[\text{multiplier}] = 1.0$ with standard deviation scaled directly to `turbulence_intensity`.
* **Ornstein-Uhlenbeck Synoptic Anomalies (`step_ou_process`)**: Generates temporally correlated velocity anomalies across successive time steps rather than white-noise draws.
* **Island Coastal Diurnal Breeze**: Models daytime onshore heating and nighttime offshore katabatic drainage near high-relief Caribbean islands (Cuba, Hispaniola, Jamaica, Puerto Rico):
  $$\Delta \vec{U}_{\text{breeze}}(d, t) = V_{\max} \cdot \sin\left(\frac{2\pi (t_{\text{local}} - 9)}{24}\right) \exp\left(-\frac{d}{d_0}\right) \hat{n}_{\text{coast}}$$

### C. Ocean Currents, Gridded Climatology & Anomalous Ekman Shear (`current.py`)
* **Gridded Surface & 3D Multi-Depth Velocity (`OceanCurrentGrid`, `OceanCurrent3DGrid`)**: Bilinear interpolation of monthly surface current grids `(U, V)` loaded from NOAA AOML Global Drifter Program climatology (`caribbean_currents_monthly.nc`), with ascending axis validation, $\cos(\phi)$-scaled KDTree lookups, $C^0$-continuous coastal attenuation across masked boundaries, and speed-scaled mesoscale eddy dispersion (`sample_eddy_std`). `OceanCurrent3DGrid` loads HYCOM GLBy0.08 3D multi-depth currents (`caribbean_hycom_3d_currents.nc`, 0.08° ≈ 9 km across 10 depth levels from 0 m to 4,000 m) for trilinear vertical current shear during 3D descent and ascent.
* **Ekman Boundary Layer**: Surface wind stress $\tau = \rho_a C_d W_{10}^2$ deflects surface drift $+45^\circ$ to the right of the wind in the Northern Hemisphere (Coriolis parameter $f = 2\Omega\sin\phi > 0$):
  $$V_0 = \frac{\tau}{\rho_w \sqrt{|f| A_z}}$$
  When operating on NOAA AOML 15 m drogued drifter climatology (`includes_climatological_ekman=True`), `compute_anomalous_ekman_velocity` applies only the storm-wind Ekman anomaly above seasonal background trades so steady trade-wind Ekman transport is not double-counted.
* **Depth Interpolation**: Smooth cosine transition between surface currents and deep reference layers.

### D. Harmonic Tides (`tides.py`)
Four-constituent ($M_2, S_2, K_1, O_1$) Caribbean and Western Atlantic harmonic tidal solver (`evaluate_tidal_state`, anchored to J2000.0 UTC via `compute_tidal_epoch_hours`) providing smooth sub-basin tidal elevation $\eta_{\text{tide}}(t)$ for shallow keel clearance and onshore-oriented shelf flood/ebb currents $(u_{\text{tide}}, v_{\text{tide}})$.

### E. Extreme Events: Holland Cyclone Vortex & Moving Tracks (`extreme_event.py`)
Synthesizes parametric cyclonic wind and barometric pressure fields (Holland, 1980) for both hemispheres, supporting both static snapshots (`TropicalCyclone`) and time-evolving multi-fix tracks (`StormTrack`) linearly interpolated from NOAA IBTrACS v04r01 with finite-difference translation velocity $(u_{\text{trans}}, v_{\text{trans}})$:
$$P(r) = P_c + (P_n - P_c) \exp\left(-\left(\frac{R_{\max}}{r}\right)^B\right)$$
$$V_{\text{grad}}(r) = \sqrt{\frac{B}{\rho_a} \left(\frac{R_{\max}}{r}\right)^B \Delta P \exp\left(-\left(\frac{R_{\max}}{r}\right)^B\right) + \left(\frac{r f}{2}\right)^2} - \frac{r f}{2}$$
Incorporates boundary-layer cross-isobar inflow angles ($15^\circ\text{–}25^\circ$) and forward storm translation asymmetry.

### F. 3D Water Column Descent & Ascent (`deep_water.py`)
* **Terminal Descent Velocity**: Balances negative submerged weight against quadratic hydrodynamic drag:
  $$w_{\text{term}} = \sqrt{\frac{2 (\rho_{\text{hull}} - \rho_{\text{water}}) V_{\text{disp}} g}{\rho_{\text{water}} C_d A_{\text{proj}}}}$$
* **Symmetric Bi-Directional Trajectories**:
  * Forward 3D descent integrates multi-depth horizontal current deflections and hydrodynamic glide ($L/D$).
  * Inverse 3D ascent reverses velocity vectors ($-\vec{V}_{\text{deep}} - \vec{V}_{\text{glide}}$) from seafloor wreck coordinates up to the Surface Point of Sink (SPS).

### G. Bathymetric Collision, 10 m CUDEM / 90 m CRM, Coral Reef Crests, Coastlines, Eddy Currents, Paleoclimate & Reanalysis (`collision.py`, `coastal_bathymetry.py`, `reef_crests.py`, `coastline.py`, `eddy_currents.py`, `paleoclimate.py`, `reanalysis.py`)
* **Bathymetric Grounding, Multi-Scale Coastal DEMs & Reef Crests (`collision.py`, `coastal_bathymetry.py`, `reef_crests.py`)**: Evaluates instantaneous water depth under the keel against `CompositeBathymetricGrid` arrays fusing 6 ultra-fine 1/3-arc-second ($\approx 10\text{ m}$) NOAA CUDEM surf-bar tiles and 10 regional 3-arc-second ($\approx 90\text{ m}$) NOAA Coastal Relief Model tiles (`coastal_crm_3s_tiles.npz`) with 914 NOAA ENC S-57 and Natural Earth 10m coral reef-crest / foul-shoal polygons (`caribbean_reef_crests.geojson` via `ReefCrestMask`) and 30-arc-second NOAA ETOPO 2022 offshore, incorporating depth-limited breaking wave-trough plunge ($D_{\text{eff}} = Z_{\text{depth}} + \eta_{\text{tide}} - \frac{1}{2}\min(H_s, 0.78(Z_{\text{depth}} + \eta_{\text{tide}})) \le Z_{\text{draft}}$).
* **Vector Coastlines (`coastline.py`)**: Natural Earth 10m clipped Caribbean/W-Atlantic land polygons (`caribbean_coastline_10m.geojson`, 692 polygons) indexed via `shapely.STRtree` for fast `is_land` and `segment_crosses_land` checks so narrow cays and barrier islands do not blur into coarse grid cells.
* **Daily 3D Eddy Currents & Meander Ensembles (`eddy_currents.py`)**: `HistoricalEddyCurrentProvider` fetches and caches 1/12° ($\approx 8\text{ km}$) 3D ocean current patches from HYCOM GOFS 3.1 (`1994–2015`), HYCOM `GLBy0.08/expt_93.0` (`2018–2024`), and NOAA PSL GODAS (`1993+`), while `sample_meander_realization` draws cross-stream Loop Current and Gulf Stream meander states for pre-1993 losses.
* **Two-Axis Era & Paleoclimate Modifiers (`paleoclimate.py`)**: Decouples chronological era (`year`) from hull construction (`VesselProfile`), applying historical Western Atlantic sea-level and Mississippi Delta subsidence depth offsets, Little Ice Age tropical SST Potential-Intensity scaling, and Straits of Florida paleocurrent scaling.
* **Sub-Daily Reanalysis, ERA5-Wave Directional Swell & NOAA ICOADS Shipboard Logs (`reanalysis.py`, `icoads.py`)**: `HistoricalReanalysisProvider` fetches and caches snapshot and sub-daily 10 m wind and directional swell/Stokes series (`SubdailyWindWaveSeries`) from Open-Meteo ERA5 + ECMWF ERA5-Wave (1950–present, hourly $H_s, T_p, \theta_{\text{wave}}, \mathbf{u}_{\text{Stokes}}$), ERA5 (1940–1949), NOAA 20CRv3 OPeNDAP (1836–1939), and cached NOAA ICOADS digitized shipboard logbooks (`ICOADSShipboardGrid` over 1800–1939, `1,680` monthly grids / `176,935` ship-track cells in `data/raw/environmental/icoads_caribbean_1800_1939.npz`).

---

## 2. Data Loaders & Network Builders

### H. Archival Knowledge Extraction (`wiki_extractor.py`)
Streaming parser extracting maritime wreck accounts, right-censored near-miss casualties, and taphonomic exposure regimes from compressed Wikipedia XML archives (`enwiki_*.xml.bz2`) and JSON dumps:
* Filters articles within geographic bounds ($9^\circ\text{N}\text{–}35^\circ\text{N}$, $98^\circ\text{W}\text{–}55^\circ\text{W}$).
* Extracts narrative loss accounts, dates, infoboxes, coordinates, and canonical Wikipedia URLs (`wiki_url`).
* Categorizes sites into `sheltered_deep`, `sheltered_topographic`, and `exposed_high_energy` exposure regimes with a stratified 75/25 train/test split.

### I. Colonial Roadsteads & Convoy Routing Network (`roadstead_network.py`)
Geospatial graph builder defining historical Caribbean roadsteads, submerged colonial ports, and emergency diversion corridors:
* **Submerged Ports**: *Port Royal* (Jamaica, 1692) and *Nombre de Dios* (Panama, 1596).
* **Hurricane Roadsteads**: *Dry Tortugas*, *Isle of Pines*, *Roatán*, *Virgin Gorda*, and *Sint Eustatius*.
* **Corridor Diversions & Tactical Seamanship**: Computes geodesic distances and wind/current hazard attributes for emergency detour edges linking roadsteads to main *Carrera de Indias* routes (21-node, 25-edge GeoJSON graph for [`src/models/convoy_gnn.py`](../models/convoy_gnn.py)), and exposes `compute_tactical_seamanship_velocity` so damaged vessels retaining partial steerage (`SAILING_DAMAGED`) claw off shoaling lee shores or divert toward reachable downwind hurricane roadsteads before losing steerage.

### J. Environmental Data Loaders (`data_loaders.py`), Maritime Gazetteer (`gazetteer.py`) & Multi-Source Merger (`multi_source.py`)
* **`data_loaders.py`**: Loads NOAA ETOPO 2022 30s (`caribbean_etopo2022_30s.nc`) and ETOPO1 (`caribbean_etopo1.nc`) NetCDF bathymetry (`resolve_best_bathymetry_path`), NOAA AOML monthly surface current climatology (`caribbean_currents_monthly.nc`), and NOAA IBTrACS v04r01 best-track CSVs (`ibtracs.NA.list.v04r01.csv`), with moving `StormTrack` construction (`build_ibtracs_storm_track`), multi-century site storm extraction (`extract_site_storm_chronology`), 3D unit-sphere KDTree batch enrichment, and WMO 6-hourly `TS`/`SS` monthly storm time-series aggregation (`build_monthly_storm_timeseries`).
* **`gazetteer.py`**: Maps archival place descriptions (`lkp_description`, loss-context `evidence_quote`) against 125 marine reference sites (81 Tier-2 local reefs/harbors $\le 15\text{ km}$, 44 Tier-3 islands/sub-basins $> 15\text{ km}$; 293 aliases) with out-of-basin and voyage-origin exclusion, lifting NOAA ETOPO + IBTrACS coverage on the 783-vessel historical cohort to 642 vessels (82.0%) while keeping `has_precise_wreck_coords = False` so coarse matches never enter the charted wreck catalog.
* **`multi_source.py`**: Ingests, filters (non-ship obstructions, oil spills, museum/active ships, aircraft, inland sites, Pacific spillover), backfills precise Wikipedia coordinates via Wikidata P625/OSM/AWOIS, assigns canonical nationality/era/sub-basin labels, and deduplicates 5,647 marine shipwrecks across six public registries (including BOEM deep-water copper-sheathed ROV archaeological surveys).
