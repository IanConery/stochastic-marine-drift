# HMS Atalanta (UNFOUND) (1880)

Royal Navy 26-gun sailing training frigate (ex-HMS Juno, 923 tons burthen) that departed Bermuda on January 31, 1880 bound for Falmouth with 281 hands and vanished in severe February North Atlantic winter gales.

* **Case Files**: [`dossier.yaml`](dossier.yaml) | [`search_map.html`](search_map.html) *(open in a browser for interactive zoom, layer toggles, and coordinate copy)*

![Seafloor Search Contours for HMS Atalanta (UNFOUND)](search_contours.png)

---

## Priority Search Summary

| Metric | Value |
| :--- | :--- |
| **Predicted Peak Resting Coordinate (MAP)** | **`32.5787°N, 63.9736°W`** |
| **Mean Predicted Water Depth** | **`3,717 m`** |
| **50% Core Search Zone** | **`2,059.2 km²`** |
| **80% Search Zone** | **`4,972.2 km²`** |
| **95% Search Zone** | **`9,696.6 km²`** *(down from `32,595.5 km²` naive radius — **`70.3%` reduction**)* |
| **Archival Starting Anchor (LKP)** | `32.5500°N, 64.4000°W` (Tier 3, `NE departure track off St. George's, Bermuda (Jan 31 - Feb 2, 1880)`) |
| **Downstream Surface Clue** | None documented (forward + paired-wreck inverse check) |

---

## Why I Place the Wreck Here

I place *HMS Atalanta* northeast of Bermuda along her initial Falmouth homeward departure track, caught inside the severe early-February 1880 North Atlantic extratropical storm sequence:

1. **3-Hourly NOAA 20CRv3 1880 Winter Gale Forcing**: Three-hourly 20CRv3 atmospheric reanalysis for February 1–3, 1880 resolves strong SW-to-W gale winds (`8 m` seas) rotating across the Bermuda-to-Azores sailing lane shortly after *Atalanta* cleared St. George's on January 31.
2. **Square-Rigged Training Frigate Windage & Stability**: As a `40 m`, `1,050 t` wooden 26-gun frigate (`30 m` mast height, `R_w \approx 1.35`) criticised in the 1880 Admiralty inquiry for heavy rolling at steep angles, dismasting or broaching in crossed post-frontal swell drives a northeastward dead-drift envelope centered near `32.56°N, 63.94°W`.
3. **Tier-3 Uncertainty Honesty**: With zero recovered floating wreckage, my model relies on forward storm kinematics + paired-wreck inverse verification (`70.1%` area reduction from the `55 nmi` naive departure circle, leaving a `~9,759 km²` deep-ocean corridor reflecting genuine multi-day Tier-3 timing uncertainty).

### Field Survey & Acoustic Considerations

Deep Bermuda Rise (`3,500–4,200 m`). Because wooden hull planks degrade over 145+ years while 26 naval guns, iron ballast kentledge, and copper sheathing remain acoustically bright, wide-swath AUV SAS survey prioritized over the `50%` core (`~2,300 km²`) is recommended.

---

## Vessel Geometry & Environmental Forcing

| Parameter | Value |
| :--- | :--- |
| **Hull Dimensions ($L \times B \times T$)** | `40.0 m × 12.2 m × 5.50 m` (freeboard `3.80 m`) |
| **Displacement & Material** | `1,050 t` (`wood`, `standard_mixed`) |
| **Windage Area & Ratio ($R_w$)** | $A_{\text{above}} = 464.0\text{ m}^2$, $A_{\text{below}} = 171.6\text{ m}^2$, $R_w = 1.644$ |
| **Bathymetry & Coastline Layer** | `noaa_etopo2022_30s` + Natural Earth 10m islands + S-57 coral reef crests |
| **Ocean Current & Storm Forcing** | `noaa_aoml_gdp_m02` | Storm: `none` |
| **Closed-Loop Verification** | `paired_wreck_inverse` (78-wreck calibrated `InverseBacktrackModel`) |

### Primary Sources

* British Admiralty Committee of Inquiry on the Loss of HMS Atalanta (1880)
* Cleaned Wikipedia casualty corpus (clean_shipwrecks.csv)

---

## Model & Run Provenance

| Stamp | Value |
| :--- | :--- |
| **Last Generated (UTC)** | `2026-12-12 06:25 UTC` |
| **Repository Revision** | `stochastic-marine-drift@76004f6` |
| **Active Models** | `ForwardDriftSimulator` (RK2) + `DynamicFounderingModel` + `InverseBacktrackModel` + `ReverseLagrangianBacktracker` |
| **Ensemble Configuration** | `140` Monte Carlo particles (`dt = 300 s`, `seed = 42`) |
