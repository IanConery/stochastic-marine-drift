# Geospatial, Search Metrics & Map Viewer Utilities (`src/utils/`)

This package provides geodesic coordinate transformations, search-theory evaluation metrics, and a standalone interactive Leaflet HTML search atlas generator shared across simulation, backtracking, and validation workflows.

---

## 1. Geodesic & Coordinate Transformations (`geo.py`)

Converts between WGS84 geographic coordinates (latitude and longitude in decimal degrees) and local metric Cartesian offsets $(dx, dy)$ in meters:

* **Cartesian Offsets**:
  $$\Delta \phi = \frac{dy}{\text{METERS\_PER\_DEGREE\_LAT}}$$
  $$\Delta \lambda = \frac{dx}{\text{METERS\_PER\_DEGREE\_LAT} \cdot \cos(\phi)}$$
* **Great-Circle Distance (Haversine)**:
  $$a = \sin^2\left(\frac{\Delta \phi}{2}\right) + \cos(\phi_1)\cos(\phi_2)\sin^2\left(\frac{\Delta \lambda}{2}\right)$$
  $$d = 2 R_{\text{earth}} \,\text{atan2}\left(\sqrt{a}, \sqrt{1-a}\right)$$
* **Compass Azimuth Bearing**:
  $$\theta = \text{atan2}\left(\sin(\Delta \lambda)\cos(\phi_2), \, \cos(\phi_1)\sin(\phi_2) - \sin(\phi_1)\cos(\phi_2)\cos(\Delta \lambda)\right)$$

---

## 2. Search Theory & Verification Metrics (`metrics.py`)

Quantifies localization accuracy against confirmed archaeological seafloor coordinates:

1. **Containment Probability Rate ($P_{\text{contain}}$)**:
   Evaluates whether confirmed wreck coordinates fall inside simulated 50%, 80%, and 95% Highest Posterior Density (HPD) contours.
2. **Search Area Reduction (SAR) Ratio**:
   Measures reduction in 95% search polygon area relative to a circular dead-reckoning search zone around the Last Known Position:
   $$\text{SAR} = \left(1 - \frac{\text{Area}_{\text{model\_95\%}}}{\text{Area}_{\text{naive\_LKP}}}\right) \times 100\%$$
   Across the 10-wreck withheld historical benchmark suite, mean joint SAR is 89.5% with 90.0% 95%-contour containment and 5.62 km mean centroid error (and 100.0% 95%-contour containment with 75.1% mean SAR and 2.99 km mean centroid error across the 10 strictly blind NOAA AWOIS holdout wrecks).
3. **Centroid Localization Error**:
   Great-circle distance from the predicted Maximum A Posteriori (MAP) peak to the documented seafloor site.

---

## 3. Standalone Map Viewer & Zero-Backend Interactive Web Explorer (`map_viewer.py`, `web_explorer.py`)

Generates self-contained HTML search atlases (`render_search_map_html`) for single cases or batches (`scripts/run_search.py --html`) alongside a 16-case zero-backend GitHub Pages web explorer (`render_web_explorer_html` -> `docs/explorer/index.html` via `scripts/build_web_explorer.py`):
* Basemap selector (ESRI Ocean Bathymetry, CartoDB Dark, OpenStreetMap) and Basin Overview / Unfound / Benchmark filters.
* Scrubbable storm-track and bi-directional drift timeline replay slider animating moving IBTrACS hurricane eyes, wind-field rings, forward grounding/foundering paths, and reverse clue trajectories.
* Client-side Bayesian negative-survey box simulator ($1 - P_{\text{detect}}$) with live MAP peak updating, custom GeoJSON drag-and-drop overlay, GeoJSON export, and forensic analysis tabs.
* Toggleable overlays for non-rectangular 50%/80%/95% HPD contour polygons, archival LKP + anisotropic navigation ellipse, alternative LKP hypothesis pins, prior negative-survey polygons, downstream evidence pins, forward/backward particle clouds, post-depositional storm migration ellipses, naive search radius, and confirmed ground truth markers when present.
