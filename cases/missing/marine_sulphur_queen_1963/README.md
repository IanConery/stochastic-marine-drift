# SS Marine Sulphur Queen (UNFOUND) (1963)

524-ft T2-SE-A1 molten-sulphur tanker vanished February 1963 in the western Florida Straits between Dry Tortugas and Key West; floating debris recovered SW of Key West, main hull never located.

* **Case Files**: [`dossier.yaml`](dossier.yaml) | [`search_map.html`](search_map.html) *(open in a browser for interactive zoom, layer toggles, and coordinate copy)*

![Seafloor Search Contours for SS Marine Sulphur Queen (UNFOUND)](search_contours.png)

---

## Priority Search Summary

| Metric | Value |
| :--- | :--- |
| **Predicted Peak Resting Coordinate (MAP)** | **`24.5175°N, 82.9577°W`** |
| **Mean Predicted Water Depth** | **`191 m`** |
| **50% Core Search Zone** | **`687.8 km²`** |
| **80% Search Zone** | **`1,713.2 km²`** |
| **95% Search Zone** | **`3,358.9 km²`** *(down from `21,820.1 km²` naive radius — **`84.6%` reduction**)* |
| **Archival Starting Anchor (LKP)** | `24.5500°N, 83.1500°W` (Tier 2, `Western Florida Straits SW of Dry Tortugas (missed Feb 4 12:00 EST radio check-in)`) |
| **Downstream Surface Clue** | `24.3500°N, 81.9500°W` (+32 h — USCG debris recovery (lifejackets, foghorn, nameplate board, shirt) 12-15 nmi SW of Key West (Feb 20, 1963)) |

---

## Why I Place the Wreck Here

I place the main hull of *SS Marine Sulphur Queen* along the outer continental slope southwest of Dry Tortugas—upstream of where her floating debris emerged near Key West—based on bidirectional closure between her missed February 4, 1963 radio check-in and the February 20 USCG debris recovery:

1. **Sub-Daily Frontal Gale & Gulf Stream Shear**: In early February 1963, a strong winter frontal gale blew south-southeastward across an eastbound `0.75 m/s` Florida Current entrance jet. A deeply laden `16,300 t` T2-SE-A1 molten-sulphur tanker (`9.2 m` draft, low freeboard-to-draft ratio) experiences heavy wave-steepness stress where northwesterly gale waves oppose/cross the boundary jet.
2. **32-Hour Downstream Debris Rewind**: Floating lifejackets, a foghorn, and a nameplate board recovered `12–15 nmi` SW of Key West have high surface windage and current coupling (`FLOATING_DEBRIS_PROFILE`). Rewinding those light floating items backward against the east-flowing Florida Straits jet places their water-entry zone south/southwest of the Tortugas bank—not near Key West itself.
3. **Multi-Hypothesis Mixture & Tortugas Bank Exclusion**: Weighting both the primary northern Straits track (`70%`) and the outer Gulf Stream axis hypothesis (`30%`) while discounting the 1963 shallow Tortugas acoustic sweep ($P_{\text{detect}} = 0.75$) concentrates the search along the deeper `150–350 m` outer slope where mid-water breakup of a slender ($L/B = 7.7$) hull is plausible.

### Field Survey & Acoustic Considerations

Outer carbonate terrace sloping into the western Florida Straits (`140–400 m`). Recommend synthetic aperture sonar (SAS) or AUV side-scan/multibeam lines oriented parallel to isobaths, looking for either an intact `160 m` steel target or dual bow/stern sections separated by `300–900 m`.

## Weighted Archival Hypotheses

| ID | Scenario | Mixture Weight | LKP Coordinates | Provenance |
| :--- | :--- | :---: | :---: | :--- |
| `primary` | Primary Archival LKP | `70.0%` | `24.5500°N, 83.1500°W` | Western Florida Straits SW of Dry Tortugas (missed Feb 4 12:00 EST radio check-in) |
| `southern_straits_axis` | Outer Straits Gulf Stream Axis Track | `30.0%` | `24.3800°N, 83.0500°W` | USCG 1964 MBI alternate offshore course south of Rebecca Shoal |

## Prior Negative Surveys Applied

| Survey | Year | Sensor $P_{\text{detect}}$ | Notes |
| :--- | :---: | :---: | :--- |
| USCG / US Navy Shallow Tortugas Bank Acoustic Sweep | 1963 | `75%` | Shallow Tortugas shelf acoustic search found no 524-ft steel hull target. |

---

## Vessel Geometry & Environmental Forcing

| Parameter | Value |
| :--- | :--- |
| **Hull Dimensions ($L \times B \times T$)** | `159.7 m × 20.7 m × 9.20 m` (freeboard `4.90 m`) |
| **Displacement & Material** | `16,300 t` (`steel`, `standard_mixed`) |
| **Windage Area & Ratio ($R_w$)** | $A_{\text{above}} = 1664.1\text{ m}^2$, $A_{\text{below}} = 1351.7\text{ m}^2$, $R_w = 1.110$ |
| **Bathymetry & Coastline Layer** | `noaa_etopo2022_30s` + Natural Earth 10m islands + S-57 coral reef crests |
| **Ocean Current & Storm Forcing** | `noaa_aoml_gdp_m02` | Storm: `none` |
| **Closed-Loop Verification** | `paired_wreck_inverse` (78-wreck calibrated `InverseBacktrackModel`) |

### Primary Sources

* USCG Marine Board of Investigation Report (1964), SS Marine Sulphur Queen
* NOAA AOML Florida Straits climatology & ETOPO 2022 30s bathymetry

---

## Model & Run Provenance

| Stamp | Value |
| :--- | :--- |
| **Last Generated (UTC)** | `2026-12-12 06:25 UTC` |
| **Repository Revision** | `stochastic-marine-drift@76004f6` |
| **Active Models** | `ForwardDriftSimulator` (RK2) + `DynamicFounderingModel` + `InverseBacktrackModel` + `ReverseLagrangianBacktracker` |
| **Ensemble Configuration** | `140` Monte Carlo particles (`dt = 300 s`, `seed = 42`) |
