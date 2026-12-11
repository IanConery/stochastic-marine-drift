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
   Across the 10-wreck withheld historical benchmark suite, mean joint SAR is 89.4% with 90.0% 95%-contour and 80%-contour containment and 6.09 km mean centroid error (and 100.0% 95%-contour containment with 75.6% mean SAR across the 8 strictly blind NOAA AWOIS holdout wrecks).
3. **Centroid Localization Error**:
   Great-circle distance from the predicted Maximum A Posteriori (MAP) peak to the documented seafloor site.

---

## 3. Standalone Interactive Leaflet Map Viewer (`map_viewer.py`)

Generates self-contained HTML search atlases (`render_search_map_html`) for single cases or multi-wreck batches (`scripts/run_search.py --html`):
* Basemap selector (ESRI Ocean Bathymetry, CartoDB Dark, OpenStreetMap).
* Multi-wreck dropdown selector with automatic viewport framing and one-click MAP coordinate copy.
* Toggleable overlays for non-rectangular 50%/80%/95% HPD contour polygons, archival LKP + epistemic prior circle, downstream evidence pins, forward/backward particle clouds, post-depositional storm migration ellipses, naive search radius, and confirmed ground truth markers when present.
