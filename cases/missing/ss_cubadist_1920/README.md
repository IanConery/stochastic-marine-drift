# SS Cubadist (1920)

5,788-GRT Fore River-built steel steam tanker carrying 1,600,000 gallons of dense Cuban blackstrap molasses from Havana to Baltimore; transmitted her final wireless position on February 29, 1920 roughly 111 nmi SSW of Diamond Shoals Lightship before vanishing with all 39 hands in a severe Gulf Stream winter gale.

* **Case Files**: [`dossier.yaml`](dossier.yaml) | [`search_map.html`](search_map.html) *(open in a browser for interactive zoom, layer toggles, and coordinate copy)*

![Seafloor Search Contours for SS Cubadist](search_contours.png)

---

## Priority Search Summary

| Metric | Value |
| :--- | :--- |
| **Predicted Peak Resting Coordinate (MAP)** | **`33.5816°N, 75.8269°W`** |
| **Mean Predicted Water Depth** | **`2,732 m`** |
| **50% Core Search Zone** | **`832.0 km²`** |
| **80% Search Zone** | **`1,876.6 km²`** |
| **95% Search Zone** | **`3,393.6 km²`** *(down from `8,447.9 km²` naive radius — **`59.8%` reduction**)* |
| **Archival Starting Anchor (LKP)** | `33.3700°N, 76.1900°W` (Tier 1, `Gulf Stream axis ~111 nmi SSW of Diamond Shoals Lightship`) |
| **Downstream Surface Clue** | None documented (forward + paired-wreck inverse check) |

---

## Why I Place the Wreck Here

I place the vanished `5,788 GRT` molasses tanker *SS Cubadist* along the western Gulf Stream wall northeast of her February 29, 1920 wireless report (`111 nmi` SSW of Diamond Shoals Lightship):

1. **2.2-Knot Gulf Stream Core & Dense Liquid Cargo**: Fully laden with `1,600,000 gallons` of blackstrap molasses (`11,400 t` displacement, `8.2 m` draft, only `3.4 m` freeboard), *Cubadist* had minimal reserve buoyancy when a severe winter gale overtook her along the `~1.15 m/s` NE-flowing Gulf Stream jet—matching the structural midships breakup of her sister tanker *SS Mielero* one month earlier.
2. **Consistency with the *Lake Elizabeth* Debris Sighting**: Northeastward storm winds and Gulf Stream advection carry disabled tankers and upper-works debris rapidly toward Cape Hatteras, explaining why floating bridge woodwork and fire buckets appeared `50 miles` NE of Diamond Shoals while the heavy steel hull plunged to the `650–950 m` Blake/Carolina slope far upstream.

### Field Survey & Acoustic Considerations

Upper continental slope under the Gulf Stream axis (`600–1,000 m`). Recommend AUV multibeam and synthetic aperture sonar targeting a `118.6 m` steel tanker (potentially broken into two sections within `500 m` along the current axis).

---

## Vessel Geometry & Environmental Forcing

| Parameter | Value |
| :--- | :--- |
| **Hull Dimensions ($L \times B \times T$)** | `118.6 m × 16.6 m × 8.20 m` (freeboard `3.40 m`) |
| **Displacement & Material** | `11,400 t` (`steel`, `dense_bullion_ore`) |
| **Windage Area & Ratio ($R_w$)** | $A_{\text{above}} = 839.1\text{ m}^2$, $A_{\text{below}} = 894.7\text{ m}^2$, $R_w = 0.968$ |
| **Bathymetry & Coastline Layer** | `noaa_etopo2022_30s` + Natural Earth 10m islands + S-57 coral reef crests |
| **Ocean Current & Storm Forcing** | `noaa_aoml_gdp_m02` | Storm: `none` |
| **Closed-Loop Verification** | `paired_wreck_inverse` (78-wreck calibrated `InverseBacktrackModel`) |

### Primary Sources

* Wireless LKP dispatch reported in Brooklyn Daily Eagle (March 9, 1920) & Boston Globe (March 19, 1920)
* https://en.wikipedia.org/wiki/SS_Cubadist

---

## Model & Run Provenance

| Stamp | Value |
| :--- | :--- |
| **Last Generated (UTC)** | `2026-12-12 06:25 UTC` |
| **Repository Revision** | `stochastic-marine-drift@76004f6` |
| **Active Models** | `ForwardDriftSimulator` (RK2) + `DynamicFounderingModel` + `InverseBacktrackModel` + `ReverseLagrangianBacktracker` |
| **Ensemble Configuration** | `140` Monte Carlo particles (`dt = 300 s`, `seed = 42`) |
