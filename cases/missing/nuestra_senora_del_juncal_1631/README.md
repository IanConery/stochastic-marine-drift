# Nuestra Senora del Juncal (1631)

600-tonelada Capitana (flagship) of the 1631 New Spain Treasure Fleet that cut away her mainmast and foundered on October 31 - November 1, 1631 roughly eight leagues north of Cayo Arcas (Bay of Campeche) carrying over one million pesos in silver, gold, cochineal, and indigo; unlocated despite joint INAH-Spain geophysical search campaigns.

* **Case Files**: [`dossier.yaml`](dossier.yaml) | [`search_map.html`](search_map.html) *(open in a browser for interactive zoom, layer toggles, and coordinate copy)*

![Seafloor Search Contours for Nuestra Senora del Juncal](search_contours.png)

---

## Priority Search Summary

| Metric | Value |
| :--- | :--- |
| **Predicted Peak Resting Coordinate (MAP)** | **`20.5601°N, 91.8236°W`** |
| **Mean Predicted Water Depth** | **`158 m`** |
| **50% Core Search Zone** | **`896.2 km²`** |
| **80% Search Zone** | **`1,915.4 km²`** |
| **95% Search Zone** | **`3,259.8 km²`** *(down from `11,034.0 km²` naive radius — **`70.5%` reduction**)* |
| **Archival Starting Anchor (LKP)** | `20.6600°N, 91.9700°W` (Tier 2, `Outer Campeche Bank roughly 8 Spanish leagues north of Cayo Arcas`) |
| **Downstream Surface Clue** | `20.2100°N, 91.9700°W` (+16 h — Launch carrying 39 survivors driven south-southwest onto Cayo Arcas / Campeche coast after sinking) |

---

## Why I Place the Wreck Here

I place *Nuestra Señora del Juncal*—flagship of the 1631 New Spain Fleet carrying over one million pesos in bullion and dyes—on the outer Campeche Bank shelf north-northwest of Cayo Arcas:

1. **Dismasted *Norte* Cyclone Drift**: Survivor depositions in *AGI México 360* record that the `600-tonelada` *Capitana* cut away her mainmast before foundering roughly `8 Spanish leagues` (`~27 nmi`) north of *Bajo de las Arcas*. Dismasting drops aerodynamic rig windage sharply while waterlogging (`4.8 m` draft, `dense_bullion_ore` cargo) locks the heavy galleon into the southward Campeche *norte* surge.
2. **Bidirectional Closure with the 39 Survivors' Launch**: Rewinding the launch carrying the 39 survivors—which drove south-southwestward onto the Cayo Arcas / Campeche reefs over ~16 hours—intersects the forward heavy-galleon foundering cloud along the `35–65 m` outer Campeche Bank terrace, tightening the search footprint substantially over the naive 8-league bearing arc.

### Field Survey & Acoustic Considerations

Outer Campeche Bank carbonate-mud and patch-reef shelf (`35–70 m`). Ideal for systematic AUV or towed multibeam + cesium magnetometer + sub-bottom chirp lines targeting bronze/iron artillery, anchors, and a `650 t` ballast tumulus.

---

## Vessel Geometry & Environmental Forcing

| Parameter | Value |
| :--- | :--- |
| **Hull Dimensions ($L \times B \times T$)** | `36.5 m × 10.6 m × 4.80 m` (freeboard `3.40 m`) |
| **Displacement & Material** | `650 t` (`wood`, `dense_bullion_ore`) |
| **Windage Area & Ratio ($R_w$)** | $A_{\text{above}} = 375.6\text{ m}^2$, $A_{\text{below}} = 136.7\text{ m}^2$, $R_w = 1.658$ |
| **Bathymetry & Coastline Layer** | `noaa_etopo2022_30s` + Natural Earth 10m islands + S-57 coral reef crests |
| **Ocean Current & Storm Forcing** | `noaa_aoml_gdp_m10` | Storm: `archival_reconstructed:October_1631_Campeche_Norte_Cyclone` |
| **Closed-Loop Verification** | `paired_wreck_inverse` (78-wreck calibrated `InverseBacktrackModel`) |

### Primary Sources

* Archivo General de Indias (AGI) Mexico 360 & Contratacion 5117 (39 survivor depositions)
* Trejo Rivera, Junco Sanchez & Leon Amores (2024), Memorias de un Naufragio (INAH)
* https://en.wikipedia.org/wiki/Nuestra_Se%C3%B1ora_del_Juncal

---

## Model & Run Provenance

| Stamp | Value |
| :--- | :--- |
| **Last Generated (UTC)** | `2026-12-12 06:25 UTC` |
| **Repository Revision** | `stochastic-marine-drift@76004f6` |
| **Active Models** | `ForwardDriftSimulator` (RK2) + `DynamicFounderingModel` + `InverseBacktrackModel` + `ReverseLagrangianBacktracker` |
| **Ensemble Configuration** | `140` Monte Carlo particles (`dt = 300 s`, `seed = 42`) |
