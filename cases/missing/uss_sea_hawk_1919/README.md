# USS Sea Hawk SP-2365 (UNFOUND) (1919)

US Navy wooden motor patrol boat (SP-2365) assigned to Key West Seventh Naval District; vanished during the Category 4 Florida Keys Hurricane of September 9-10, 1919 and was never recovered. Uses live NOAA IBTrACS 1919 moving storm track.

* **Case Files**: [`dossier.yaml`](dossier.yaml) | [`search_map.html`](search_map.html) *(open in a browser for interactive zoom, layer toggles, and coordinate copy)*

![Seafloor Search Contours for USS Sea Hawk SP-2365 (UNFOUND)](search_contours.png)

---

## Priority Search Summary

| Metric | Value |
| :--- | :--- |
| **Predicted Peak Resting Coordinate (MAP)** | **`24.4582°N, 81.8622°W`** |
| **Mean Predicted Water Depth** | **`155 m`** |
| **50% Core Search Zone** | **`443.6 km²`** |
| **80% Search Zone** | **`1,018.6 km²`** |
| **95% Search Zone** | **`1,816.1 km²`** *(down from `6,734.6 km²` naive radius — **`73.0%` reduction**)* |
| **Archival Starting Anchor (LKP)** | `24.4800°N, 81.7500°W` (Tier 2, `Key West outer approach channel prior to Sept 9-10 1919 hurricane peak`) |
| **Downstream Surface Clue** | None documented (forward + paired-wreck inverse check) |

---

## Why I Place the Wreck Here

I place *USS Sea Hawk (SP-2365)* west-southwest of Key West along the Hawk Channel / outer reef margin between Sand Key and the Marquesas Keys:

1. **Moving 1919 Category-4 IBTrACS Eye Passage**: The September 9–10, 1919 Florida Keys Hurricane tracked WNW directly south of Key West and Dry Tortugas with sustained winds exceeding `55 m/s`. Caught on the northern right-hand semicircle of the westbound vortex, a `13.7 m`, `16-ton` wooden patrol launch experienced ferocious east-to-northeast hurricane winds driving her WSW.
2. **High Superstructure Windage & Rapid Swamping**: Small wooden motor launches (`1.0 m` freeboard, `1.2 m` draft) lose propulsion early in `8 m` seas; once swamped, progressive flooding trims the hull deeper into the westward hurricane surge along the outer Keys shelf before either striking coral heads or foundering over the outer shelf break.

### Field Survey & Acoustic Considerations

Mixed patch-reef and outer shelf sand channels (`18–160 m`). Because a `13.7 m` wooden launch carries modest ferrous mass (engine block, shaft, fittings), high-frequency side-scan sonar + tightly spaced magnetometer/gradiometer lanes over the 50% core (`<450 km²`) offer the highest detection odds.

---

## Vessel Geometry & Environmental Forcing

| Parameter | Value |
| :--- | :--- |
| **Hull Dimensions ($L \times B \times T$)** | `13.7 m × 3.4 m × 1.20 m` (freeboard `1.00 m`) |
| **Displacement & Material** | `16 t` (`wood`, `standard_mixed`) |
| **Windage Area & Ratio ($R_w$)** | $A_{\text{above}} = 34.8\text{ m}^2$, $A_{\text{below}} = 12.8\text{ m}^2$, $R_w = 1.647$ |
| **Bathymetry & Coastline Layer** | `noaa_etopo2022_30s` + Natural Earth 10m islands + S-57 coral reef crests |
| **Ocean Current & Storm Forcing** | `noaa_aoml_gdp_m09` | Storm: `noaa_ibtracs_track:UNNAMED_1919-09-09 18` |
| **Closed-Loop Verification** | `paired_wreck_inverse` (78-wreck calibrated `InverseBacktrackModel`) |

### Primary Sources

* Dictionary of American Naval Fighting Ships (DANFS), USS Sea Hawk (SP-2365)
* NOAA IBTrACS v04r01 1919 Florida Keys Hurricane track

---

## Model & Run Provenance

| Stamp | Value |
| :--- | :--- |
| **Last Generated (UTC)** | `2026-12-12 06:25 UTC` |
| **Repository Revision** | `stochastic-marine-drift@76004f6` |
| **Active Models** | `ForwardDriftSimulator` (RK2) + `DynamicFounderingModel` + `InverseBacktrackModel` + `ReverseLagrangianBacktracker` |
| **Ensemble Configuration** | `140` Monte Carlo particles (`dt = 300 s`, `seed = 42`) |
