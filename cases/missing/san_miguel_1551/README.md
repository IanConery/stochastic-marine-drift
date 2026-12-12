# San Miguel (1551 Treasure Nao) (1551)

200-tonelada Spanish New Spain treasure nao lost on April 29, 1551 off the northern coast of Hispaniola (Puerto Plata to Monte Cristi shelf) carrying registered silver, gold, and early colonial bullion; main ballast mound remains unlocated despite archival research and modern underwater searches.

* **Case Files**: [`dossier.yaml`](dossier.yaml) | [`search_map.html`](search_map.html) *(open in a browser for interactive zoom, layer toggles, and coordinate copy)*

![Seafloor Search Contours for San Miguel (1551 Treasure Nao)](search_contours.png)

---

## Priority Search Summary

| Metric | Value |
| :--- | :--- |
| **Predicted Peak Resting Coordinate (MAP)** | **`19.9197°N, 70.9560°W`** |
| **Mean Predicted Water Depth** | **`341 m`** |
| **50% Core Search Zone** | **`392.8 km²`** |
| **80% Search Zone** | **`929.4 km²`** |
| **95% Search Zone** | **`1,641.2 km²`** *(down from `8,447.9 km²` naive radius — **`80.6%` reduction**)* |
| **Archival Starting Anchor (LKP)** | `19.9000°N, 70.8200°W` (Tier 2, `Northern Hispaniola shelf off Puerto Plata and Isabel de Torres`) |
| **Downstream Surface Clue** | None documented (forward + paired-wreck inverse check) |

---

## Why I Place the Wreck Here

I place the 1551 New Spain treasure *nao* *San Miguel* along the outer carbonate reef shelf off northern Hispaniola between Puerto Plata and Monte Cristi:

1. **High-Castled 16th-Century *Nao* Windage**: A `200-tonelada` (`23.0 m` hull, `15.0 m` keel) early colonial *nao* with high fore- and sterncastles (`20.5 m` standing rig) develops severe leeward leeway under strong ENE-to-NE spring gale winds sweeping the Old Bahama / Hispaniola exit.
2. **CUDEM/CRM Outer Fringing-Reef Grounding & Crew Survival**: Because historical dispatches record zero loss of life and partial colonial salvage after the April 29, 1551 wrecking, my bathymetric grounding physics (`3.4 m` draft + `-0.35 m` 16th-century sea-level offset) arrest particles along the `8–45 m` outer barrier-reef spur-and-groove terrace rather than over the steep `1,500+ m` Hispaniola Trench drop-off immediately seaward.

### Field Survey & Acoustic Considerations

High-energy northern Dominican carbonate reef terrace (`10–45 m`). Towed marine magnetometer and gradiometer lanes (`30–50 m` spacing) targeting wrought-iron lombard artillery, anchors, and river-cobble ballast mounds buried beneath coral rubble.

---

## Vessel Geometry & Environmental Forcing

| Parameter | Value |
| :--- | :--- |
| **Hull Dimensions ($L \times B \times T$)** | `23.0 m × 7.2 m × 3.40 m` (freeboard `2.30 m`) |
| **Displacement & Material** | `260 t` (`wood`, `dense_bullion_ore`) |
| **Windage Area & Ratio ($R_w$)** | $A_{\text{above}} = 170.8\text{ m}^2$, $A_{\text{below}} = 61.0\text{ m}^2$, $R_w = 1.673$ |
| **Bathymetry & Coastline Layer** | `noaa_etopo2022_30s` + Natural Earth 10m islands + S-57 coral reef crests |
| **Ocean Current & Storm Forcing** | `noaa_aoml_gdp_m04` | Storm: `none` |
| **Closed-Loop Verification** | `paired_wreck_inverse` (78-wreck calibrated `InverseBacktrackModel`) |

### Primary Sources

* Archivo General de Indias (AGI) Contratacion & Santo Domingo 1551 loss registers
* Robert F. Marx, Shipwrecks in the Americas (1987)
* https://en.wikipedia.org/wiki/San_Miguel_%281551_shipwreck%29

---

## Model & Run Provenance

| Stamp | Value |
| :--- | :--- |
| **Last Generated (UTC)** | `2026-12-12 06:25 UTC` |
| **Repository Revision** | `stochastic-marine-drift@76004f6` |
| **Active Models** | `ForwardDriftSimulator` (RK2) + `DynamicFounderingModel` + `InverseBacktrackModel` + `ReverseLagrangianBacktracker` |
| **Ensemble Configuration** | `140` Monte Carlo particles (`dt = 300 s`, `seed = 42`) |
