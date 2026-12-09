# Decoupled Environmental Physics Modules (`src/modules/`)

This package implements independent numerical solvers for atmospheric, hydrodynamic, wave, cyclone, bathymetric, and deep-water forcing, along with observational data loaders and archival/multi-source wreck catalog builders.

---

## 1. Physics Modules

### A. Stokes Wave Drift (`stokes.py`)
Wave mass transport acts on surface hulls independently of geostrophic ocean currents:
$$U_s(0) = \frac{\pi^3 H_s^2}{2 g T_p^3}$$
Vertical depth attenuation:
$$U_s(z) = U_s(0) \exp(2 k z), \quad k = \frac{4\pi^2}{g T_p^2}, \quad z \le 0$$

### B. Atmospheric Turbulence & Coastal Land-Sea Breeze (`wind.py`)
* **Weibull Stochastic Gust Turbulence**: Samples normalized boundary-layer wind fluctuations preserving $\mathbb{E}[\text{multiplier}] = 1.0$:
  $$\xi \sim \text{Weibull}(k_{\text{shape}}), \quad \text{normalized by } \Gamma(1 + 1/k)$$
* **Island Coastal Diurnal Breeze**: Models daytime onshore heating and nighttime offshore katabatic drainage near high-relief Caribbean islands (Cuba, Hispaniola, Jamaica, Puerto Rico):
  $$\Delta \vec{U}_{\text{breeze}}(d, t) = V_{\max} \cdot \sin\left(\frac{2\pi (t_{\text{local}} - 9)}{24}\right) \exp\left(-\frac{d}{d_0}\right) \hat{n}_{\text{coast}}$$

### C. Ocean Currents, Gridded Climatology & Ekman Shear (`current.py`)
* **Gridded Surface Velocity (`OceanCurrentGrid`)**: Bilinear interpolation of monthly or static surface current grids `(U, V)` with observational standard error `(eU, eV)` loaded from NOAA AOML Global Drifter Program climatology (`caribbean_currents_monthly.nc`), with coastal-mask weight renormalization and nearest-ocean decay.
* **Ekman Boundary Layer**: Surface wind stress $\tau = \rho_a C_d W_{10}^2$ deflects surface drift $+45^\circ$ to the right of the wind in the Northern Hemisphere (Coriolis parameter $f = 2\Omega\sin\phi > 0$):
  $$V_0 = \frac{\tau}{\rho_w \sqrt{|f| A_z}}$$
* **Depth Interpolation**: Smooth cosine transition between surface currents and deep reference layers.

### D. Extreme Events: Holland Cyclone Vortex (`extreme_event.py`)
Synthesizes parametric cyclonic wind and barometric pressure fields (Holland, 1980) for both hemispheres, parameterized directly from NOAA IBTrACS v04r01 rows via `ibtracs_row_to_cyclone()` in `data_loaders.py`:
$$P(r) = P_c + (P_n - P_c) \exp\left(-\left(\frac{R_{\max}}{r}\right)^B\right)$$
$$V_{\text{grad}}(r) = \sqrt{\frac{B}{\rho_a} \left(\frac{R_{\max}}{r}\right)^B \Delta P \exp\left(-\left(\frac{R_{\max}}{r}\right)^B\right) + \left(\frac{r f}{2}\right)^2} - \frac{r f}{2}$$
Incorporates boundary-layer cross-isobar inflow angles ($15^\circ\text{–}25^\circ$) and forward storm translation asymmetry.

### E. 3D Water Column Descent & Ascent (`deep_water.py`)
* **Terminal Descent Velocity**: Balances negative submerged weight against quadratic hydrodynamic drag:
  $$w_{\text{term}} = \sqrt{\frac{2 (\rho_{\text{hull}} - \rho_{\text{water}}) V_{\text{disp}} g}{\rho_{\text{water}} C_d A_{\text{proj}}}}$$
* **Bi-Directional Trajectories**:
  * Forward 3D descent integrates multi-depth horizontal current deflections and hydrodynamic glide ($L/D$).
  * Inverse 3D ascent reverses velocity vectors ($-\vec{V}_{\text{deep}}$) from seafloor wreck coordinates up to the Surface Point of Sink (SPS).

### F. Bathymetric Collision & Reef Grounding (`collision.py`)
Evaluates instantaneous water depth under the keel against NOAA ETOPO1 bilinear `BathymetricGrid` arrays (loaded via `load_etopo_bathymetry()` in `data_loaders.py`), callable depth functions, or scalar depths:
$$D_{\text{eff}}(t, \mathbf{x}) = Z_{\text{water\_depth}}(\mathbf{x}) + \eta_{\text{tide}}(t) - \frac{H_s(t)}{2}$$
$$\text{Grounding Trigger: } D_{\text{eff}}(t, \mathbf{x}) \le Z_{\text{draft}}$$
When effective depth drops below keel draft, particle propagation terminates and registers a `GROUNDED_ON_REEF` event.

---

## 2. Data Loaders & Network Builders

### G. Archival Knowledge Extraction (`wiki_extractor.py`)
Streaming parser extracting maritime wreck accounts, right-censored near-miss casualties, and taphonomic exposure regimes from compressed Wikipedia XML archives (`enwiki_*.xml.bz2`) and JSON dumps:
* Filters articles within geographic bounds ($9^\circ\text{N}\text{–}35^\circ\text{N}$, $-98^\circ\text{W}\text{–}-55^\circ\text{W}$).
* Extracts narrative loss accounts, dates, infoboxes, coordinates, and canonical Wikipedia URLs (`wiki_url`).
* Categorizes sites into `sheltered_deep`, `sheltered_topographic`, and `exposed_high_energy` exposure regimes with a stratified 75/25 train/test split.

### H. Colonial Roadsteads & Convoy Routing Network (`roadstead_network.py`)
Geospatial graph builder defining historical Caribbean roadsteads, submerged colonial ports, and emergency diversion corridors:
* **Submerged Ports**: *Port Royal* (Jamaica, 1692) and *Nombre de Dios* (Panama, 1596).
* **Hurricane Roadsteads**: *Dry Tortugas*, *Isle of Pines*, *Roatán*, *Virgin Gorda*, and *Sint Eustatius*.
* **Corridor Diversions**: Computes geodesic distances and wind/current hazard attributes for emergency detour edges linking roadsteads to main *Carrera de Indias* routes, exporting a 21-node, 25-edge GeoJSON graph for [`src/models/convoy_gnn.py`](../models/convoy_gnn.py).

### I. Environmental Data Loaders (`data_loaders.py`), Maritime Gazetteer (`gazetteer.py`) & Multi-Source Merger (`multi_source.py`)
* **`data_loaders.py`**: Loads NOAA ETOPO1 NetCDF bathymetry (`caribbean_etopo1.nc`), NOAA AOML monthly surface current climatology (`caribbean_currents_monthly.nc`), and NOAA IBTrACS v04r01 best-track CSVs (`ibtracs.NA.list.v04r01.csv`), with 3D unit-sphere KDTree batch enrichment (`batch_sample_bathymetry_features`, `batch_summarize_cyclone_exposure`) and monthly storm time-series aggregation (`build_monthly_storm_timeseries`).
* **`gazetteer.py`**: Maps archival place descriptions (`lkp_description`, loss-context `evidence_quote`) against 125 marine reference sites (81 Tier-2 local reefs/harbors $\le 15\text{ km}$, 44 Tier-3 islands/sub-basins $> 15\text{ km}$; 293 aliases) with out-of-basin and voyage-origin exclusion, lifting NOAA ETOPO1 + IBTrACS coverage on the 784-vessel historical cohort to 644 vessels (82.1%) while keeping `has_precise_wreck_coords = False` so coarse matches never enter the charted wreck catalog.
* **`multi_source.py`**: Ingests, filters (non-ship obstructions, museum/active ships, aircraft, inland riverboats, Pacific spillover), backfills precise Wikipedia coordinates via Wikidata P625/OSM/AWOIS, and deduplicates 5,641 marine shipwrecks across five public registries.
