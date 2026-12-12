# I'm Alone (1923 Rum-Running Schooner) (1929)

205-ton Lunenburg auxiliary two-masted schooner (Captain Jack Randell) chased for two days from Marsh Island, Louisiana and sunk by 3-inch gunfire from USCGC Dexter on March 22, 1929 in deep international Gulf of Mexico waters (~3,400 m depth), triggering landmark US-Canada maritime arbitration; seafloor hull remains undiscovered.

* **Case Files**: [`dossier.yaml`](dossier.yaml) | [`search_map.html`](search_map.html) *(open in a browser for interactive zoom, layer toggles, and coordinate copy)*

![Seafloor Search Contours for I'm Alone (1923 Rum-Running Schooner)](search_contours.png)

---

## Priority Search Summary

| Metric | Value |
| :--- | :--- |
| **Predicted Peak Resting Coordinate (MAP)** | **`25.9280°N, 90.7368°W`** |
| **Mean Predicted Water Depth** | **`3,379 m`** |
| **50% Core Search Zone** | **`567.6 km²`** |
| **80% Search Zone** | **`1,352.4 km²`** |
| **95% Search Zone** | **`2,608.5 km²`** *(down from `6,206.6 km²` naive radius — **`58.0%` reduction**)* |
| **Archival Starting Anchor (LKP)** | `25.9200°N, 90.7500°W` (Tier 2, `Central Gulf of Mexico ~215 miles south of Marsh Island, Louisiana`) |
| **Downstream Surface Clue** | None documented (forward + paired-wreck inverse check) |

---

## Why I Place the Wreck Here

I place the Prohibition rum-running schooner *I'm Alone* on the deep central Gulf of Mexico abyssal floor roughly `215 miles` south of Marsh Island, Louisiana:

1. **Daily NOAA 20CRv3 Gale Verification of *USCGC Dexter*'s Log**: Daily March 22, 1929 20CRv3 reanalysis independently reconstructs `11.0 m/s` (`21.4 kt`) SSE winds and `2.6 m` seas at the interception coordinates—matching *USCGC Dexter*'s official arbitration testimony that heavy southerly seas prevented boarding and prompted 3-inch gunfire.
2. **Rapid Shellfire Sinking (`SPS`) Through a 3,400 m Water Column**: Because *I'm Alone* sank rapidly under direct visual observation by two Coast Guard cutters (`anchor_type: sps`), surface drift duration is minimal (~1 hour), and uncertainty is dominated by 1929 celestial/dead-reckoning cutter fix error (`6.5 nmi` 1-sigma) plus `3,396 m` multi-layer HYCOM water-column glide calibrated against deep-water BOEM ROV wrecks.

### Field Survey & Acoustic Considerations

Flat northern Sigsbee / central Gulf abyssal plain (`~3,350–3,450 m`). Despite her wooden hull, twin auxiliary diesel engines, shafting, anchor windlass, and intact glass/contraband cargo mound create a sharp acoustic shadow on flat abyssal clay for a `4,000 m`-rated AUV SAS survey.

---

## Vessel Geometry & Environmental Forcing

| Parameter | Value |
| :--- | :--- |
| **Hull Dimensions ($L \times B \times T$)** | `38.1 m × 8.2 m × 3.80 m` (freeboard `2.10 m`) |
| **Displacement & Material** | `285 t` (`wood`, `standard_mixed`) |
| **Windage Area & Ratio ($R_w$)** | $A_{\text{above}} = 222.5\text{ m}^2$, $A_{\text{below}} = 112.9\text{ m}^2$, $R_w = 1.404$ |
| **Bathymetry & Coastline Layer** | `noaa_etopo2022_30s` + Natural Earth 10m islands + S-57 coral reef crests |
| **Ocean Current & Storm Forcing** | `noaa_aoml_gdp_m03` | Storm: `none` |
| **Closed-Loop Verification** | `paired_wreck_inverse` (78-wreck calibrated `InverseBacktrackModel`) |

### Primary Sources

* US Coast Guard Cutter Dexter & Wolcott pursuit logs / 1935 US-Canada Joint Commission Report
* American Journal of International Law, Vol. 23 (1929) & Vol. 29 (1935)
* https://en.wikipedia.org/wiki/I%27m_Alone

---

## Model & Run Provenance

| Stamp | Value |
| :--- | :--- |
| **Last Generated (UTC)** | `2026-12-12 06:25 UTC` |
| **Repository Revision** | `stochastic-marine-drift@76004f6` |
| **Active Models** | `ForwardDriftSimulator` (RK2) + `DynamicFounderingModel` + `InverseBacktrackModel` + `ReverseLagrangianBacktracker` |
| **Ensemble Configuration** | `140` Monte Carlo particles (`dt = 300 s`, `seed = 42`) |
