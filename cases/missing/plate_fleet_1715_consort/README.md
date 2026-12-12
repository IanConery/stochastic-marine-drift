# 1715 Fleet Unfound Consort (Nieves/El Ciervo) (1715)

Unverified primary ballast mound of a 1715 Spanish Plate Fleet consort driven onto the Vero Beach to Sebastian Inlet outer reef system during the July 31, 1715 hurricane.

* **Case Files**: [`dossier.yaml`](dossier.yaml) | [`search_map.html`](search_map.html) *(open in a browser for interactive zoom, layer toggles, and coordinate copy)*

![Seafloor Search Contours for 1715 Fleet Unfound Consort (Nieves/El Ciervo)](search_contours.png)

---

## Priority Search Summary

| Metric | Value |
| :--- | :--- |
| **Predicted Peak Resting Coordinate (MAP)** | **`27.8666°N, 80.4225°W`** |
| **Mean Predicted Water Depth** | **`16 m`** |
| **50% Core Search Zone** | **`104.5 km²`** |
| **80% Search Zone** | **`211.6 km²`** |
| **95% Search Zone** | **`370.4 km²`** *(down from `5,215.3 km²` naive radius — **`92.9%` reduction**)* |
| **Archival Starting Anchor (LKP)** | `27.8100°N, 80.1600°W` (Tier 2, `Northern flank of 1715 Plate Fleet off Sebastian/Vero barrier reef`) |
| **Downstream Surface Clue** | `27.8500°N, 80.4400°W` (+2.5 h — Wreckage and survivor landings documented along barrier beach near Sebastian Inlet (August 1715)) |

---

## Why I Place the Wreck Here

I place this unlocated 650-ton 1715 *Flota* consort along the outer Sebastian–Vero barrier reef platform rather than inside the heavily salvaged inner surf zone for three physical reasons:

1. **High-Poop Galleon Windage vs. Onshore Hurricane Surge**: With `38.0 m` hull length, `3.6 m` freeboard, and `26.0 m` standing rig height ($R_w \approx 1.39$), the July 31, 1715 hurricane's east-northeasterly eyewall drove the straggling northern-flank galleon shoreward across the northward Florida Current before progressive hull flooding and dismasting cut her surface leeway.
2. **10 m CUDEM Surf-Bar & Reef-Crest Grounding**: Resolving the Treasure Coast shelf with `~10 m` NOAA CUDEM bathymetry, mapped S-57 coral/rock shoals, and a `-0.38 m` Little Ice Age sea-level offset causes a `4.8 m`-draft galleon under `7.5 m` breaking hurricane seas to strike the outer `6–18 m` reef line kilometers seaward of the beach where lighter upper-works washed ashore.
3. **Downstream Beach-Wreckage Backtracking & Negative-Survey Updating**: Rewinding the August 1715 Sebastian Inlet beach wreckage sightings backward against the onshore wave transport—while discounting the worked inner surf-zone magnetometer corridor ($P_{\text{detect}} = 0.70$)—focuses the 50% core zone onto the outer reef terrace.

### Field Survey & Acoustic Considerations

Shallow carbonate hardbottom and sand-veneered reef ridges (`10–22 m`). Ideal for towed marine magnetometer (`50–75 m` lane spacing for iron cannon/anchors and ballast pile anomalies) paired with sub-bottom chirp profiler where migrating barrier-shelf sand waves bury lower hull timbers.

## Prior Negative Surveys Applied

| Survey | Year | Sensor $P_{\text{detect}}$ | Notes |
| :--- | :---: | :---: | :--- |
| Nearshore Surf-Zone Magnetometer Salvage Corridor | 1965 | `70%` | Heavily worked inner surf zone containing secondary scatter without primary 650-t hull mound. |

---

## Vessel Geometry & Environmental Forcing

| Parameter | Value |
| :--- | :--- |
| **Hull Dimensions ($L \times B \times T$)** | `38.0 m × 11.2 m × 4.80 m` (freeboard `3.60 m`) |
| **Displacement & Material** | `650 t` (`wood`, `standard_mixed`) |
| **Windage Area & Ratio ($R_w$)** | $A_{\text{above}} = 413.4\text{ m}^2$, $A_{\text{below}} = 142.3\text{ m}^2$, $R_w = 1.705$ |
| **Bathymetry & Coastline Layer** | `noaa_crm_3s+noaa_etopo2022_30s` + Natural Earth 10m islands + S-57 coral reef crests |
| **Ocean Current & Storm Forcing** | `noaa_aoml_gdp_m07` | Storm: `archival_reconstructed:July_1715_Plate_Fleet_Hurricane` |
| **Closed-Loop Verification** | `paired_wreck_inverse` (78-wreck calibrated `InverseBacktrackModel`) |

### Primary Sources

* Archivo General de Indias (AGI) 1715 Flota survivor depositions
* Florida Division of Historical Resources 1715 Fleet reef surveys

---

## Model & Run Provenance

| Stamp | Value |
| :--- | :--- |
| **Last Generated (UTC)** | `2026-12-12 06:25 UTC` |
| **Repository Revision** | `stochastic-marine-drift@76004f6` |
| **Active Models** | `ForwardDriftSimulator` (RK2) + `DynamicFounderingModel` + `InverseBacktrackModel` + `ReverseLagrangianBacktracker` |
| **Ensemble Configuration** | `140` Monte Carlo particles (`dt = 300 s`, `seed = 42`) |
