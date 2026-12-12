# HMS Persian (1809 Brig-Sloop) (1813)

18-gun Royal Navy Cruizer-class brig-sloop (388 tons bm, Commander Charles Bertram) that struck the Silver Cays (Silver Bank) north of Hispaniola on June 16, 1813 under an uncharted southerly current, briefly refloated after jettisoning guns, and foundered off the bank margin; all 120 crew escaped in boats, wreck never located.

* **Case Files**: [`dossier.yaml`](dossier.yaml) | [`search_map.html`](search_map.html) *(open in a browser for interactive zoom, layer toggles, and coordinate copy)*

![Seafloor Search Contours for HMS Persian (1809 Brig-Sloop)](search_contours.png)

---

## Priority Search Summary

| Metric | Value |
| :--- | :--- |
| **Predicted Peak Resting Coordinate (MAP)** | **`20.5731°N, 69.8694°W`** |
| **Mean Predicted Water Depth** | **`212 m`** |
| **50% Core Search Zone** | **`643.6 km²`** |
| **80% Search Zone** | **`1,627.2 km²`** |
| **95% Search Zone** | **`3,161.5 km²`** *(down from `6,734.6 km²` naive radius — **`53.1%` reduction**)* |
| **Archival Starting Anchor (LKP)** | `20.5800°N, 69.7200°W` (Tier 2, `Silver Bank (Silver Cays) margin north of Hispaniola`) |
| **Downstream Surface Clue** | None documented (forward + paired-wreck inverse check) |

---

## Why I Place the Wreck Here

I place the 18-gun Royal Navy *Cruizer*-class brig-sloop *HMS Persian* off the southwestern margin of Silver Bank north of Hispaniola:

1. **1813 Court-Martial Current Set & Jettisoned Refloating**: Both the October 1813 Admiralty court-martial aboard *HMS Goliath* and June 1813 NOAA ICOADS shipboard wind logs confirm brisk easterly trades (`~7 m/s`) paired with a strong southerly set across Silver Bank. After striking the coral heads on June 16, 1813 and jettisoning her 32-pounder carronades to refloat, *Persian*'s bilged `30.5 m` hull drifted west-southwestward off the shallow bank before foundering while all 120 crew took to the boats.
2. **Reef-Edge to Slope Transition**: Combining S-57 coral bank polygons with progressive flooding places the primary hull touchdown off the leeward bank edge (`60–250 m` depth), downstream of the initial coral impact scatter.

### Field Survey & Acoustic Considerations

Coral bank margin transitioning into deeper carbonate talus (`45–260 m`). Split survey strategy: shallow magnetometer sweep over the reef crest for the jettisoned 32-pdr carronade trail, followed by AUV side-scan/ROV inspection down the leeward slope for the copper-sheathed hull.

---

## Vessel Geometry & Environmental Forcing

| Parameter | Value |
| :--- | :--- |
| **Hull Dimensions ($L \times B \times T$)** | `30.5 m × 9.3 m × 3.90 m` (freeboard `2.40 m`) |
| **Displacement & Material** | `420 t` (`wood`, `standard_mixed`) |
| **Windage Area & Ratio ($R_w$)** | $A_{\text{above}} = 234.5\text{ m}^2$, $A_{\text{below}} = 92.8\text{ m}^2$, $R_w = 1.590$ |
| **Bathymetry & Coastline Layer** | `noaa_etopo2022_30s` + Natural Earth 10m islands + S-57 coral reef crests |
| **Ocean Current & Storm Forcing** | `noaa_aoml_gdp_m06` | Storm: `none` |
| **Closed-Loop Verification** | `paired_wreck_inverse` (78-wreck calibrated `InverseBacktrackModel`) |

### Primary Sources

* Royal Navy Court-Martial Record aboard HMS Goliath (October 1813)
* Rif Winfield (2008), British Warships in the Age of Sail 1793-1817, p. 300
* https://en.wikipedia.org/wiki/HMS_Persian_%281809%29

---

## Model & Run Provenance

| Stamp | Value |
| :--- | :--- |
| **Last Generated (UTC)** | `2026-12-12 06:25 UTC` |
| **Repository Revision** | `stochastic-marine-drift@76004f6` |
| **Active Models** | `ForwardDriftSimulator` (RK2) + `DynamicFounderingModel` + `InverseBacktrackModel` + `ReverseLagrangianBacktracker` |
| **Ensemble Configuration** | `140` Monte Carlo particles (`dt = 300 s`, `seed = 42`) |
