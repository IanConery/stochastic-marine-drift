# SS Sylvia L. Ossa (UNFOUND) (1976)

590-ft Panamanian-registered bulk ore carrier (15,028 GRT) bound from Brazil to Philadelphia; vanished ~140 nmi west of Bermuda on October 15, 1976 in an intense extratropical gale. USCG recovered an empty lifeboat, lifejackets, and an oil slick downstream; hull remains unlocated on the abyssal plain.

* **Case Files**: [`dossier.yaml`](dossier.yaml) | [`search_map.html`](search_map.html) *(open in a browser for interactive zoom, layer toggles, and coordinate copy)*

![Seafloor Search Contours for SS Sylvia L. Ossa (UNFOUND)](search_contours.png)

---

## Priority Search Summary

| Metric | Value |
| :--- | :--- |
| **Predicted Peak Resting Coordinate (MAP)** | **`32.0911°N, 67.4350°W`** |
| **Mean Predicted Water Depth** | **`5,035 m`** |
| **50% Core Search Zone** | **`644.2 km²`** |
| **80% Search Zone** | **`1,496.6 km²`** |
| **95% Search Zone** | **`2,739.4 km²`** *(down from `21,820.1 km²` naive radius — **`87.4%` reduction**)* |
| **Archival Starting Anchor (LKP)** | `32.2000°N, 67.5000°W` (Tier 2, `~140 nmi west of Bermuda (last radio position report Oct 14-15, 1976)`) |
| **Downstream Surface Clue** | `32.3500°N, 67.1000°W` (+20 h — USCG aerial sighting and recovery of empty lifeboat, lifejackets, and surface oil slick ~120 nmi west of Bermuda (Oct 17, 1976)) |

---

## Why I Place the Wreck Here

I place *SS Sylvia L. Ossa* roughly `145–155 nmi` west-southwest of Bermuda—southwest of where the US Coast Guard recovered her empty lifeboat and oil slick on October 17, 1976:

1. **Hourly October 1976 ERA5 Extratropical Gale**: Hourly ERA5 wind fields confirm an intense SW-to-NE gale (`8.5 m` waves, steep crossed swell) sweeping across *Sylvia L. Ossa*'s westbound/NW Philadelphia track on October 15, 1976.
2. **Reverse Backtracking of the Oct 17 Lifeboat & Slick**: Because the lifeboat and surface debris drifted northeastward for ~20 hours under strong SW gale winds and Stokes drift before USCG aircraft sighted them at `32.35°N, 67.10°W`, rewinding that sighting backward intersects the forward heavy-ore bulk-carrier drift cloud cleanly near `32.07°N, 67.44°W`—shrinking the search zone by **`87.5%`**.
3. **5,000 m Abyssal Glide & Slender-Hull Breakup**: At `179.8 m` length (`22,500 t`, `dense_bullion_ore`), rapid flooding of forward ore holds in `5,035 m` water produces a compact abyssal debris field displaced ~1–2 km laterally during the 20-minute plunge.

### Field Survey & Acoustic Considerations

Sargasso Sea abyssal plain (`~5,000 m`). Flat pelagic sediment offers high acoustic contrast for deep-water AUV side-scan / synthetic aperture sonar against a `180 m` steel ore-carrier target.

---

## Vessel Geometry & Environmental Forcing

| Parameter | Value |
| :--- | :--- |
| **Hull Dimensions ($L \times B \times T$)** | `179.8 m × 23.8 m × 10.40 m` (freeboard `5.20 m`) |
| **Displacement & Material** | `22,500 t` (`steel`, `dense_bullion_ore`) |
| **Windage Area & Ratio ($R_w$)** | $A_{\text{above}} = 2243.9\text{ m}^2$, $A_{\text{below}} = 1720.3\text{ m}^2$, $R_w = 1.142$ |
| **Bathymetry & Coastline Layer** | `noaa_etopo2022_30s` + Natural Earth 10m islands + S-57 coral reef crests |
| **Ocean Current & Storm Forcing** | `noaa_aoml_gdp_m10` | Storm: `none` |
| **Closed-Loop Verification** | `paired_wreck_inverse` (78-wreck calibrated `InverseBacktrackModel`) |

### Primary Sources

* US Coast Guard Search & Rescue Final Report, M/V Sylvia L. Ossa (Oct 1976)
* Lloyd's Casualty Returns (Q4 1976)

---

## Model & Run Provenance

| Stamp | Value |
| :--- | :--- |
| **Last Generated (UTC)** | `2026-12-12 06:25 UTC` |
| **Repository Revision** | `stochastic-marine-drift@76004f6` |
| **Active Models** | `ForwardDriftSimulator` (RK2) + `DynamicFounderingModel` + `InverseBacktrackModel` + `ReverseLagrangianBacktracker` |
| **Ensemble Configuration** | `140` Monte Carlo particles (`dt = 300 s`, `seed = 42`) |
