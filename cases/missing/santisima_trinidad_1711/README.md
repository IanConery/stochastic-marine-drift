# Santisima Trinidad (1711 Galleon) (1711)

480-tonelada Spanish Armada de Barlovento / Almiranta galleon caught in the late-September 1711 hurricane off northern Cuba east of Havana carrying artillery and royal/private silver remittances; primary wreck site remains unverified on the northern Cuban slope.

* **Case Files**: [`dossier.yaml`](dossier.yaml) | [`search_map.html`](search_map.html) *(open in a browser for interactive zoom, layer toggles, and coordinate copy)*

![Seafloor Search Contours for Santisima Trinidad (1711 Galleon)](search_contours.png)

---

## Priority Search Summary

| Metric | Value |
| :--- | :--- |
| **Predicted Peak Resting Coordinate (MAP)** | **`23.4033°N, 82.1526°W`** |
| **Mean Predicted Water Depth** | **`1,315 m`** |
| **50% Core Search Zone** | **`1,040.9 km²`** |
| **80% Search Zone** | **`2,267.4 km²`** |
| **95% Search Zone** | **`4,026.6 km²`** *(down from `13,199.8 km²` naive radius — **`69.5%` reduction**)* |
| **Archival Starting Anchor (LKP)** | `23.2400°N, 82.0800°W` (Tier 3, `Northern Cuban Straits approach east of Havana`) |
| **Downstream Surface Clue** | None documented (forward + paired-wreck inverse check) |

---

## Why I Place the Wreck Here

I place the 1711 *Santísima Trinidad* along the steep northern Cuban insular slope east of Havana:

1. **Opposing Hurricane Eyewall Winds vs. Florida Current Entrance**: During the late-September 1711 Havana hurricane (*AGI Santo Domingo 377*), ferocious northeasterly cyclone winds drove the `480-tonelada` square-rigged warship southwestward against an east-northeastward `0.55 m/s` Florida Straits boundary current, generating steep breaking cross-seas.
2. **Narrow Cuban Shelf Break**: Because the northern Cuban shelf drops from `20 m` to `>1,000 m` within a few kilometers of shore, crippled hulls that miss the immediate coastal reef founder along the `200–1,100 m` bathyal slope where paired-wreck inverse verification bounds subsurface plunge dispersion.

### Field Survey & Acoustic Considerations

Steep carbonate escarpment and bathyal slope (`150–1,100 m`) east of Havana. Requires deep-tow or AUV side-scan sonar and multibeam bathymetry oriented parallel to the slope contours.

---

## Vessel Geometry & Environmental Forcing

| Parameter | Value |
| :--- | :--- |
| **Hull Dimensions ($L \times B \times T$)** | `35.0 m × 10.2 m × 4.50 m` (freeboard `3.20 m`) |
| **Displacement & Material** | `520 t` (`wood`, `dense_bullion_ore`) |
| **Windage Area & Ratio ($R_w$)** | $A_{\text{above}} = 344.1\text{ m}^2$, $A_{\text{below}} = 122.9\text{ m}^2$, $R_w = 1.673$ |
| **Bathymetry & Coastline Layer** | `noaa_etopo2022_30s` + Natural Earth 10m islands + S-57 coral reef crests |
| **Ocean Current & Storm Forcing** | `noaa_aoml_gdp_m09` | Storm: `archival_reconstructed:September_1711_Havana_Hurricane` |
| **Closed-Loop Verification** | `paired_wreck_inverse` (78-wreck calibrated `InverseBacktrackModel`) |

### Primary Sources

* Archivo General de Indias (AGI) Santo Domingo 377 (1711 Havana hurricane dispatches)
* Robert F. Marx, Shipwrecks in the Americas (1987)

---

## Model & Run Provenance

| Stamp | Value |
| :--- | :--- |
| **Last Generated (UTC)** | `2026-12-12 06:25 UTC` |
| **Repository Revision** | `stochastic-marine-drift@76004f6` |
| **Active Models** | `ForwardDriftSimulator` (RK2) + `DynamicFounderingModel` + `InverseBacktrackModel` + `ReverseLagrangianBacktracker` |
| **Ensemble Configuration** | `140` Monte Carlo particles (`dt = 300 s`, `seed = 42`) |
