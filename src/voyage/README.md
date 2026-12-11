# Zero-LKP Port-to-Port Voyage-Intercept Search (`src/voyage/`)

This package models historical maritime disappearances where no Last Known Position (LKP) or downstream debris fix was ever recorded—only the **departure port**, **departure date/time**, **destination port**, and **vessel class**.

---

## 1. Maritime Passage Routing & Isochrones (`routing.py`)

* **Physics-Aware A\* Marine Router (`route_marine_leg`)**: Computes minimum-time navigable water corridors over NOAA ETOPO 2022 30s bathymetry, Natural Earth 10m vector coastlines, NOAA AOML monthly ocean currents, and rig-dependent sailing polars (`sailing_polar_factor` for square-rigged, fore-and-aft, and powered hulls).
* **Multi-Channel Discovery**: Applies a soft corridor-avoidance penalty to uncover distinct navigable channels around island chains (such as the outer Atlantic vs. Crooked Island Passage through the Bahamas, or Windward vs. Mona Passages).
* **Stochastic Passage Ensemble (`generate_voyage_ensemble`)**: Propagates virtual vessels across departure-time jitter, cruising-speed variation, lateral route choice, and cumulative pre-chronometer dead-reckoning drift to construct daily reachability isochrones.

---

## 2. Competing-Hypothesis Space–Time Intercept (`search.py`)

`VoyageInterceptEngine` scores every space–time passage state across three competing loss hypotheses and blends them by marginal physical evidence:
1. **`H_storm` (Weather / Cyclone Intercept)**: Scans NOAA IBTrACS strictly by calendar date window (zero spatial peeking at any wreck site), samples daily 20CRv3/ERA5 weather checkpoints for 1836+ non-cyclone gales, or combines seasonal climatology with coeval storm witnesses for pre-1836 voyages. Top storm-strike candidates are handed off to `ForwardDriftSimulator` for post-strike drift, reef grounding, and 3D seafloor descent.
2. **`H_reef` (Reef Traps & Navigation Error)**: Combines shallow shoal proximity on ETOPO 2022 (within a dead-reckoning error ring) with anti-leakage historical shipwreck corridor density (`multi_source_shipwrecks.csv`, excluding the target wreck site during blinded validation).
3. **`H_structural` (Structural / Cargo Loss + Negative Evidence)**: Weights cumulative voyage fatigue by a 14-day forward floating-debris detectability filter when `no_debris_found=True`, downweighting coastal zones where wreckage would likely have washed ashore.

---

## 3. Benchmarks, Mysteries & Interactive Atlas (`benchmarks.py`, `viewer.py`, `scripts/run_voyage_search.py`)

```bash
# Run the 6 blinded found-wreck validation cases (LKP completely hidden)
python scripts/run_voyage_search.py --blind-benchmarks

# Run the unfound port-to-port mystery suite (USS Cyclops, HMS Atalanta, Duc de Dantzig, 1718 pirate sloop)
python scripts/run_voyage_search.py --mysteries

# Query any custom port-to-port disappearance
python scripts/run_voyage_search.py \
  --vessel-name "Custom Galleon" --year 1718 --departure "1718-09-10" \
  --origin-name "Havana" --origin-lat 23.14 --origin-lon -82.35 \
  --dest-name "Bermuda" --dest-lat 32.30 --dest-lon -64.75 \
  --preset spanish_galleon --no-debris
```
