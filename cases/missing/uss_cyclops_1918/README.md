# USS Cyclops AC-4 (UNFOUND) (1918)

19,360-ton Proteus-class US Navy collier carrying manganese ore vanished in March 1918 between Barbados and Baltimore; zero wreckage recovered. Pure Tier-3 forward + paired-wreck inverse-check search envelope.

* **Case Files**: [`dossier.yaml`](dossier.yaml) | [`search_map.html`](search_map.html) *(open in a browser for interactive zoom, layer toggles, and coordinate copy)*

![Seafloor Search Contours for USS Cyclops AC-4 (UNFOUND)](search_contours.png)

---

## Priority Search Summary

| Metric | Value |
| :--- | :--- |
| **Predicted Peak Resting Coordinate (MAP)** | **`19.7793°N, 66.6466°W`** |
| **Mean Predicted Water Depth** | **`7,711 m`** |
| **50% Core Search Zone** | **`1,601.5 km²`** |
| **80% Search Zone** | **`3,756.0 km²`** |
| **95% Search Zone** | **`7,181.8 km²`** *(down from `38,791.3 km²` naive radius — **`81.5%` reduction**)* |
| **Archival Starting Anchor (LKP)** | `19.8000°N, 66.2000°W` (Tier 3, `Estimated NNW transit north of Puerto Rico Trench bound for Baltimore`) |
| **Downstream Surface Clue** | None documented (forward + paired-wreck inverse check) |

---

## Why I Place the Wreck Here

I place *USS Cyclops (AC-4)* west-northwest of her projected Barbados–Baltimore Great Circle crossing north of the Puerto Rico Trench based on heavy-ore hull physics and March 1918 reanalysis:

1. **Dense Manganese Ore Loading & Asymmetric Trim**: Carrying `~10,800 tons` of dense manganese ore (`19,360 t` displacement, `L/B = 8.34`) with a reported cracked starboard cylinder reducing steaming speed, *Cyclops* had minimal reserve buoyancy and high longitudinal bending stress in steep head/beam seas.
2. **Antilles Current & Trade-Gale Drift**: Under strong ENE winds and the WNW-flowing Antilles Current north of Puerto Rico and Hispaniola, disabled surface drift and paired-wreck inverse verification (`InverseBacktrackModel`) shift the highest-probability corridor westward along the northern trench margin (`19.8°N, 66.6°W`).
3. **Deep Abyssal Descent & Mid-Water Breakup**: At `5,000–7,700 m` trench depths, a heavy ore collier descends at `>4 m/s` (`20–30 minutes` fall time), with slender-hull mid-water breakup creating distinct heavy engine/ore stern and gliding bow touchdown footprints.

### Field Survey & Acoustic Considerations

Extreme abyssal / trench topography (`5,200–7,800 m`). Requires full-ocean-depth `6,000+ m`-rated deep-tow or autonomous AUV multibeam/side-scan capability (similar to the *USS Johnston* or *SS El Faro* deep-ocean searches).

---

## Vessel Geometry & Environmental Forcing

| Parameter | Value |
| :--- | :--- |
| **Hull Dimensions ($L \times B \times T$)** | `165.2 m × 19.8 m × 8.50 m` (freeboard `4.50 m`) |
| **Displacement & Material** | `19,360 t` (`steel`, `standard_mixed`) |
| **Windage Area & Ratio ($R_w$)** | $A_{\text{above}} = 1546.3\text{ m}^2$, $A_{\text{below}} = 1291.9\text{ m}^2$, $R_w = 1.094$ |
| **Bathymetry & Coastline Layer** | `noaa_etopo2022_30s` + Natural Earth 10m islands + S-57 coral reef crests |
| **Ocean Current & Storm Forcing** | `noaa_aoml_gdp_m03` | Storm: `none` |
| **Closed-Loop Verification** | `paired_wreck_inverse` (78-wreck calibrated `InverseBacktrackModel`) |

### Primary Sources

* US Navy Office of Naval Intelligence / DANFS record for USS Cyclops (AC-4)
* NOAA ETOPO 2022 30s & AOML Antilles Current climatology

---

## Model & Run Provenance

| Stamp | Value |
| :--- | :--- |
| **Last Generated (UTC)** | `2026-12-12 06:25 UTC` |
| **Repository Revision** | `stochastic-marine-drift@76004f6` |
| **Active Models** | `ForwardDriftSimulator` (RK2) + `DynamicFounderingModel` + `InverseBacktrackModel` + `ReverseLagrangianBacktracker` |
| **Ensemble Configuration** | `140` Monte Carlo particles (`dt = 300 s`, `seed = 42`) |
