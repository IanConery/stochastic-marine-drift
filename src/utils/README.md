# Geospatial & Search Theory Utilities (`src/utils/`)

This package provides geodesic coordinate transformations and search-theory evaluation metrics shared across simulation, backtracking, and validation workflows.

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
   Evaluates whether confirmed wreck coordinates fall inside simulated 50%, 80%, and 95% probability contours.
2. **Search Area Reduction (SAR) Ratio**:
   Measures reduction in 95% search polygon area relative to a circular dead-reckoning search zone around the Last Known Position:
   $$\text{SAR} = \left(1 - \frac{\text{Area}_{\text{model\_95\%}}}{\text{Area}_{\text{naive\_LKP}}}\right) \times 100\%$$
   Across the 10-wreck historical benchmark suite, mean joint SAR is 87.4% with 100% 95%-contour containment.
3. **Centroid Localization Error**:
   Great-circle distance from the predicted Maximum A Posteriori (MAP) peak or posterior centroid to the documented seafloor site.
