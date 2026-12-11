# Vessel Profiles & Universal Hull Geometry (`src/profiles/`)

This package defines the hydrodynamic, aerodynamic, and physical hull properties governing how vessels drift on the surface, respond to wave stress, and descend through the water column across historical and modern eras. For full mathematical derivations, see [`docs/methodology.md`](../../docs/methodology.md).

---

## 1. Universal Physical Hull Geometry (Cross-Century Transfer)

In addition to era-specific sail archetypes, every `VesselProfile` carries explicit physical dimensions and mass so drift and descent calibration from documented 20th-century vessels transfers physically to 16th–19th century sailing ships:

* **Above-Water Windage Area ($A_{\text{above}}$, $\text{m}^2$)**: Projected lateral "sail" / wind-catcher area combining freeboard and standing superstructure or mast/rigging height:
  $$A_{\text{above}} = L \cdot \left(F + H_{\text{super/rig}} \cdot s_{\text{rig}}\right)$$
* **Below-Water Lateral Hull Area ($A_{\text{below}}$, $\text{m}^2$)**: Submerged keel and lateral hull drag area ($L \cdot T \cdot C_{\text{lat}}$).
* **Dimensionless Windage Ratio ($\sqrt{A_{\text{above}} / A_{\text{below}}}$)**: Governs equilibrium surface leeway slope under aerodynamic vs. hydrodynamic drag balance (`physics_leeway_slope()`).
* **Displacement Mass (`displacement_tonnes`), Cargo Density (`cargo_density_class`) & Slenderness ($L/B$)**: Govern terminal sinking velocity ($w_{\text{term}}$, via `effective_terminal_descent_rate`), progressive flooding freeboard/draft evolution (`effective_freeboard_at_flooding`, `effective_draft_at_flooding`, `dynamic_windage_scale`), crosswind divergence, hydrodynamic glide ($L/D$), and mid-water hull breakup.

---

## 2. The 2D Classification Matrix (Mast Count x Rig Type)

To avoid $N=1$ sample sparsity across obscure archival designations (*nao*, *urca*, *pinnace*, *snow*, *ketch*, *bilander*), vessels map to **5 physical Macro-Archetypes** defined by standing mast count and primary sail plan orientation:

```text
                               PRIMARY RIG ORIENTATION
                      Square-Rigged          Fore-and-Aft Rigged
                  +----------------------+--------------------------+
           1 Mast | (Rare historical)    | ONE_MAST_FORE_AFT        |  <-- Sloop, Cutter
                  |                      | (High CWL, agile, shallow)|
                  +----------------------+--------------------------+
          2 Masts | TWO_MAST_SQUARE      | TWO_MAST_FORE_AFT        |  <-- Schooner, Ketch
 MAST             | (Brig, Snow)         | (Bimodal zigzag drift)   |
 COUNT            +----------------------+--------------------------+
         3+ Masts | THREE_MAST_SQUARE    | (Rare historical)        |  <-- Galleon, Frigate, Nao
                  | (High DWL, deep keel)|                          |
                  +----------------------+--------------------------+
          0 Masts | MODERN_UNMASTED (Powered steel, hydrodynamic glide)
                  +-------------------------------------------------+
```

### Macro-Archetype Reference Properties

| Macro-Archetype | Typical Historical Designations | Draft Range | Downwind Leeway ($a_{dw}$) | Crosswind Divergence ($\theta_{cw}$) | Typical Ballast Ratio |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `1_MAST_FORE_AFT` | Bermuda Sloop, Cutter, Jamaican Sloop | $1.5\text{–}2.8\text{ m}$ | $0.036$ ($3.6\%$) | $26.0^\circ$ | $0.20$ |
| `2_MAST_FORE_AFT` | Schooner, Ketch, Bilander | $2.5\text{–}3.8\text{ m}$ | $0.034$ ($3.4\%$) | $20.0^\circ$ | $0.25$ |
| `2_MAST_SQUARE` | Brig, Snow, Brigantine | $3.0\text{–}4.2\text{ m}$ | $0.036$ ($3.6\%$) | $6.0^\circ$ | $0.28$ |
| `3_MAST_SQUARE` | Spanish Galleon, Frigate, Nao, Fluyt | $4.5\text{–}7.0\text{ m}$ | $0.039$ ($3.9\%$) | $2.0^\circ$ | $0.33$ |
| `MODERN_UNMASTED` | Container Ship, Bulk Carrier, Tanker | $8.0\text{–}14.0\text{ m}$ | $0.036$ ($3.6\%$) | $10.0^\circ$ | $0.15$ |

---

## 3. Continuous Dimensional & Volumetric Scaling

* **Explicit Dimensions (`profile_from_physical_dimensions`)**: Constructs a calibrated `VesselProfile` directly from archival length, beam, draft, freeboard, superstructure/rig height, solidity, and displacement tonnes, deriving leeway slope and terminal descent velocity from $A_{\text{above}}$, $A_{\text{below}}$, and hull density.
* **Tonnage Scaling (`profile_from_masts_and_rig`)**: When only vessel rig and tonnage are known, scales length, beam, draft, freeboard, rig height, and leeway continuously via cubic volumetric scaling $s = \text{clip}((M_{\text{tons}}/M_{\text{ref}})^{1/3}, 0.6, 1.8)$.

---

## 4. Core Files

* [`vessel_class.py`](vessel_class.py): Immutable `VesselProfile` dataclass, physical parameter validation, windage geometry properties (`above_water_windage_area_m2`, `below_water_lateral_area_m2`, `windage_ratio`, `slenderness_ratio`, `physics_leeway_slope()`), `RigType` enum, and `MacroArchetype` enum.
* [`presets.py`](presets.py): Calibrated vessel instances (`SPANISH_GALLEON_1620`, `BERMUDA_SLOOP_1710`, `MODERN_CONTAINER_2015`, etc.), `profile_from_masts_and_rig(...)`, and `profile_from_physical_dimensions(...)`.
