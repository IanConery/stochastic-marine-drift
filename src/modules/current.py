"""Ocean current velocity interpolation, Ekman surface layer shear, and multi-depth profiles."""

from dataclasses import dataclass, field
import math
from typing import Dict, Optional, Tuple
import numpy as np
from scipy.spatial import cKDTree

# Earth's angular velocity (rad/s)
OMEGA_EARTH = 7.2921159e-5
# Standard seawater density (kg/m^3)
RHO_SEAWATER = 1025.0
# Standard air density at sea level (kg/m^3)
RHO_AIR = 1.225


def coriolis_parameter(latitude_deg: float) -> float:
    """Calculate the Coriolis frequency f = 2 * Omega * sin(phi) in s^-1.

    Args:
        latitude_deg: Latitude in degrees [-90, 90].

    Returns:
        Coriolis frequency f in radians per second (positive in Northern Hemisphere).
    """
    lat_rad = math.radians(latitude_deg)
    return 2.0 * OMEGA_EARTH * math.sin(lat_rad)


def drag_coefficient_wu(wind_speed_m_s: float) -> float:
    """Compute 10m wind drag coefficient C_d using the Wu (1982) formulation.

    C_d = (0.8 + 0.065 * U_10) * 1e-3, bounded between 1.0e-3 and 3.0e-3.

    Args:
        wind_speed_m_s: Wind speed in m/s.

    Returns:
        Dimensionless air-sea drag coefficient.
    """
    speed = max(0.0, wind_speed_m_s)
    cd = (0.8 + 0.065 * speed) * 1e-3
    return min(max(cd, 1.0e-3), 3.0e-3)


def compute_ekman_surface_velocity(
    u10: float,
    v10: float,
    latitude_deg: float,
    vertical_eddy_viscosity: float = 0.02,
) -> Tuple[float, float]:
    """Calculate wind-driven Ekman surface drift velocity in m/s.

    In the Northern Hemisphere (including the entire Caribbean Basin), surface Ekman
    transport is deflected 45 degrees to the right of the surface wind vector.

    Args:
        u10: Eastward wind component in m/s.
        v10: Northward wind component in m/s.
        latitude_deg: Latitude in degrees (must be non-equatorial, |lat| >= 2.0).
        vertical_eddy_viscosity: Vertical turbulent eddy viscosity A_z in m^2/s (~0.01 - 0.05).

    Returns:
        Tuple of (u_ekman, v_ekman) in m/s.
    """
    wind_speed = math.hypot(u10, v10)
    if wind_speed == 0.0:
        return 0.0, 0.0

    f = coriolis_parameter(latitude_deg)
    if abs(f) < 1.0e-6:
        # Near equator (|lat| < 0.4°), Ekman balance breaks down; return zero
        return 0.0, 0.0

    # Wind stress tau = rho_air * C_d * W^2
    cd = drag_coefficient_wu(wind_speed)
    tau = RHO_AIR * cd * (wind_speed**2)

    # Surface Ekman speed V_0 = tau / (rho_w * sqrt(|f| * A_z))
    denom = RHO_SEAWATER * math.sqrt(abs(f) * vertical_eddy_viscosity)
    v0 = tau / denom
    # Physical cap: Ekman drift rarely exceeds 3.5% of wind speed and saturates near ~0.85 m/s
    # under hurricane forcing due to mixed-layer deepening and wave breaking (Price 1981; Sanford et al. 2011)
    v0 = min(v0, 0.035 * wind_speed, 0.85)

    # Wind angle: angle clockwise from North towards which wind blows
    wind_dir_rad = math.atan2(u10, v10)

    # Deflection angle: +45 degrees (pi/4) in Northern Hemisphere, -45 degrees in Southern
    deflection_rad = math.pi / 4.0 if f > 0 else -math.pi / 4.0
    ekman_dir_rad = wind_dir_rad + deflection_rad

    u_ekman = v0 * math.sin(ekman_dir_rad)
    v_ekman = v0 * math.cos(ekman_dir_rad)
    return u_ekman, v_ekman


def interpolate_current_with_depth(
    depth_m: float,
    u_surface: float,
    v_surface: float,
    u_deep: float,
    v_deep: float,
    deep_reference_depth_m: float = 100.0,
) -> Tuple[float, float]:
    """Interpolate horizontal ocean current between surface and deep reference layers.

    Uses a smooth cosine taper transitioning from surface current to deep column.

    Args:
        depth_m: Current depth below surface (positive down, e.g. 30.0 for 30m depth).
        u_surface: Eastward velocity at surface (m/s).
        v_surface: Northward velocity at surface (m/s).
        u_deep: Eastward velocity at deep reference layer (m/s).
        v_deep: Northward velocity at deep reference layer (m/s).
        deep_reference_depth_m: Depth at which deep current dominates in meters.

    Returns:
        Tuple of (u_current, v_current) at specified depth in m/s.
    """
    if depth_m <= 0.0:
        return u_surface, v_surface
    if deep_reference_depth_m <= 0.0:
        raise ValueError("deep_reference_depth_m must be strictly positive")

    # Weight factor w: 1 at surface, 0 at deep_reference_depth_m
    norm_depth = min(1.0, depth_m / deep_reference_depth_m)
    # Cosine taper for smooth transition
    weight_surface = 0.5 * (1.0 + math.cos(math.pi * norm_depth))
    weight_deep = 1.0 - weight_surface

    u = weight_surface * u_surface + weight_deep * u_deep
    v = weight_surface * v_surface + weight_deep * v_deep
    return u, v


def compute_total_surface_drift_current(
    u_ocean_geostrophic: float,
    v_ocean_geostrophic: float,
    u10_wind: float,
    v10_wind: float,
    latitude_deg: float,
    include_ekman: bool = True,
) -> Tuple[float, float]:
    """Compute total effective surface current combining geostrophic/tidal ocean vectors with Ekman drift.

    Args:
        u_ocean_geostrophic: Background ocean model Eastward current in m/s.
        v_ocean_geostrophic: Background ocean model Northward current in m/s.
        u10_wind: 10m Eastward wind component in m/s.
        v10_wind: 10m Northward wind component in m/s.
        latitude_deg: Latitude in degrees.
        include_ekman: Whether to compute and add surface Ekman deflection layer.

    Returns:
        Tuple of (u_total, v_total) current vectors in m/s.
    """
    u_tot = u_ocean_geostrophic
    v_tot = v_ocean_geostrophic

    if include_ekman:
        u_ek, v_ek = compute_ekman_surface_velocity(u10_wind, v10_wind, latitude_deg=latitude_deg)
        u_tot += u_ek
        v_tot += v_ek

    return u_tot, v_tot


@dataclass
class OceanCurrentGrid:
    """2D/monthly gridded ocean surface current field with bilinear interpolation and coastal NaN handling.

    Supports either monthly climatology arrays of shape ``(12, n_lat, n_lon)`` (e.g., NOAA AOML
    Global Drifter Program 0.25-degree monthly surface velocity climatology) or static 2D arrays
    of shape ``(n_lat, n_lon)``. Velocities are eastward (``u``) and northward (``v``) in m/s.
    """

    lats: np.ndarray
    lons: np.ndarray
    u_m_s: np.ndarray
    v_m_s: np.ndarray
    eu_m_s: Optional[np.ndarray] = None
    ev_m_s: Optional[np.ndarray] = None
    max_coastal_search_deg: float = 0.75
    _u_annual: np.ndarray = field(init=False, repr=False)
    _v_annual: np.ndarray = field(init=False, repr=False)
    _eu_annual: Optional[np.ndarray] = field(init=False, repr=False)
    _ev_annual: Optional[np.ndarray] = field(init=False, repr=False)
    _valid_trees: Dict[int, Tuple[Optional[cKDTree], np.ndarray, np.ndarray]] = field(
        default_factory=dict, init=False, repr=False
    )

    def __post_init__(self) -> None:
        self.lats = np.asarray(self.lats, dtype=np.float64)
        self.lons = np.asarray(self.lons, dtype=np.float64)
        self.u_m_s = np.asarray(self.u_m_s, dtype=np.float64)
        self.v_m_s = np.asarray(self.v_m_s, dtype=np.float64)
        if self.eu_m_s is not None:
            self.eu_m_s = np.asarray(self.eu_m_s, dtype=np.float64)
        if self.ev_m_s is not None:
            self.ev_m_s = np.asarray(self.ev_m_s, dtype=np.float64)

        if self.u_m_s.shape != self.v_m_s.shape:
            raise ValueError(f"u_m_s shape {self.u_m_s.shape} != v_m_s shape {self.v_m_s.shape}")
        if self.u_m_s.ndim == 2:
            expected = (len(self.lats), len(self.lons))
            if self.u_m_s.shape != expected:
                raise ValueError(f"2D current grid shape {self.u_m_s.shape} != {expected}")
            self._u_annual = self.u_m_s
            self._v_annual = self.v_m_s
            self._eu_annual = self.eu_m_s
            self._ev_annual = self.ev_m_s
        elif self.u_m_s.ndim == 3:
            expected = (len(self.lats), len(self.lons))
            if self.u_m_s.shape[1:] != expected:
                raise ValueError(f"3D current grid spatial shape {self.u_m_s.shape[1:]} != {expected}")
            # Safe nanmean avoiding RuntimeWarning on permanently masked land cells
            valid_u = np.isfinite(self.u_m_s)
            count_u = valid_u.sum(axis=0)
            self._u_annual = np.where(count_u > 0, np.nansum(self.u_m_s, axis=0) / np.maximum(1, count_u), np.nan)
            valid_v = np.isfinite(self.v_m_s)
            count_v = valid_v.sum(axis=0)
            self._v_annual = np.where(count_v > 0, np.nansum(self.v_m_s, axis=0) / np.maximum(1, count_v), np.nan)
            if self.eu_m_s is not None:
                c_eu = np.isfinite(self.eu_m_s).sum(axis=0)
                self._eu_annual = np.where(c_eu > 0, np.nansum(self.eu_m_s, axis=0) / np.maximum(1, c_eu), np.nan)
            else:
                self._eu_annual = None
            if self.ev_m_s is not None:
                c_ev = np.isfinite(self.ev_m_s).sum(axis=0)
                self._ev_annual = np.where(c_ev > 0, np.nansum(self.ev_m_s, axis=0) / np.maximum(1, c_ev), np.nan)
            else:
                self._ev_annual = None
        else:
            raise ValueError(f"OceanCurrentGrid expects 2D or 3D velocity arrays, got ndim={self.u_m_s.ndim}")

    @property
    def is_monthly(self) -> bool:
        return self.u_m_s.ndim == 3

    def _get_slice(
        self, month: Optional[int]
    ) -> Tuple[int, np.ndarray, np.ndarray, Optional[np.ndarray], Optional[np.ndarray]]:
        if not self.is_monthly or month is None:
            return (-1, self._u_annual, self._v_annual, self._eu_annual, self._ev_annual)
        m_idx = (int(month) - 1) % self.u_m_s.shape[0]
        eu_s = self.eu_m_s[m_idx] if self.eu_m_s is not None else None
        ev_s = self.ev_m_s[m_idx] if self.ev_m_s is not None else None
        return (m_idx, self.u_m_s[m_idx], self.v_m_s[m_idx], eu_s, ev_s)

    def _get_valid_tree(self, slice_key: int, u_2d: np.ndarray, v_2d: np.ndarray) -> Tuple[Optional[cKDTree], np.ndarray, np.ndarray]:
        cached = self._valid_trees.get(slice_key)
        if cached is not None:
            return cached
        mask = np.isfinite(u_2d) & np.isfinite(v_2d)
        ii, jj = np.nonzero(mask)
        if len(ii) == 0:
            res = (None, ii, jj)
        else:
            coords = np.column_stack([self.lats[ii], self.lons[jj]])
            res = (cKDTree(coords), ii, jj)
        self._valid_trees[slice_key] = res
        return res

    def sample_velocity_and_error(
        self,
        lat: float,
        lon: float,
        month: Optional[int] = None,
        fallback: Tuple[float, float] = (0.0, 0.0),
    ) -> Tuple[float, float, float, float]:
        """Sample bilinearly interpolated (u, v, eU, eV) in m/s at (lat, lon) for the given month (1..12).

        Near coastlines where some corners of a 0.25-degree cell are masked (NaN), bilinear weights
        are renormalized over the finite ocean corners. If all four corners are masked, the nearest
        valid ocean cell within ``max_coastal_search_deg`` is used with smooth exponential decay.
        """
        pad = self.max_coastal_search_deg
        if (
            lat < float(self.lats[0]) - pad
            or lat > float(self.lats[-1]) + pad
            or lon < float(self.lons[0]) - pad
            or lon > float(self.lons[-1]) + pad
        ):
            return fallback[0], fallback[1], 0.05, 0.05

        slice_key, u_2d, v_2d, eu_2d, ev_2d = self._get_slice(month)

        lat_c = float(np.clip(lat, self.lats[0], self.lats[-1]))
        lon_c = float(np.clip(lon, self.lons[0], self.lons[-1]))

        i1 = int(np.searchsorted(self.lats, lat_c))
        i1 = min(max(i1, 1), len(self.lats) - 1)
        i0 = i1 - 1

        j1 = int(np.searchsorted(self.lons, lon_c))
        j1 = min(max(j1, 1), len(self.lons) - 1)
        j0 = j1 - 1

        dlat = float(self.lats[i1] - self.lats[i0])
        dlon = float(self.lons[j1] - self.lons[j0])
        ty = (lat_c - float(self.lats[i0])) / dlat if dlat > 0 else 0.0
        tx = (lon_c - float(self.lons[j0])) / dlon if dlon > 0 else 0.0

        corners = (
            (i0, j0, (1.0 - ty) * (1.0 - tx)),
            (i0, j1, (1.0 - ty) * tx),
            (i1, j0, ty * (1.0 - tx)),
            (i1, j1, ty * tx),
        )

        w_sum = 0.0
        u_acc = 0.0
        v_acc = 0.0
        eu_acc = 0.0
        ev_acc = 0.0
        eu_w = 0.0
        ev_w = 0.0

        for ii, jj, w in corners:
            if w <= 0.0:
                continue
            u_val = float(u_2d[ii, jj])
            v_val = float(v_2d[ii, jj])
            if math.isfinite(u_val) and math.isfinite(v_val):
                w_sum += w
                u_acc += w * u_val
                v_acc += w * v_val
                if eu_2d is not None:
                    eu_val = float(eu_2d[ii, jj])
                    if math.isfinite(eu_val):
                        eu_acc += w * eu_val
                        eu_w += w
                if ev_2d is not None:
                    ev_val = float(ev_2d[ii, jj])
                    if math.isfinite(ev_val):
                        ev_acc += w * ev_val
                        ev_w += w

        if w_sum > 0.0:
            # No-slip coastal boundary condition: masked land corners contribute (0, 0) velocity,
            # giving exact bilinear interpolation in open ocean (w_sum == 1) and smooth linear
            # boundary-layer attenuation toward coastlines (0 < w_sum < 1).
            u_out = u_acc
            v_out = v_acc
            eu_out = (eu_acc / eu_w) if eu_w > 0.0 else 0.05
            ev_out = (ev_acc / ev_w) if ev_w > 0.0 else 0.05
            return u_out, v_out, eu_out, ev_out

        # All four corners masked (shallow coastal shoal / island edge): query nearest valid ocean cell
        tree, valid_i, valid_j = self._get_valid_tree(slice_key, u_2d, v_2d)
        if tree is None:
            return fallback[0], fallback[1], 0.05, 0.05

        dist_deg, idx = tree.query([lat_c, lon_c], k=1)
        dist_f = float(dist_deg)
        if dist_f > self.max_coastal_search_deg:
            return fallback[0], fallback[1], 0.05, 0.05

        ii = int(valid_i[idx])
        jj = int(valid_j[idx])
        # Smooth coastal boundary attenuation so velocities taper naturally onto shallow reefs
        atten = math.exp(-dist_f / 0.40)
        u_out = float(u_2d[ii, jj]) * atten
        v_out = float(v_2d[ii, jj]) * atten
        eu_out = float(eu_2d[ii, jj]) if (eu_2d is not None and math.isfinite(float(eu_2d[ii, jj]))) else 0.05
        ev_out = float(ev_2d[ii, jj]) if (ev_2d is not None and math.isfinite(float(ev_2d[ii, jj]))) else 0.05
        return u_out, v_out, eu_out, ev_out

    def sample_velocity_bilinear(
        self,
        lat: float,
        lon: float,
        month: Optional[int] = None,
        fallback: Tuple[float, float] = (0.0, 0.0),
    ) -> Tuple[float, float]:
        """Sample bilinearly interpolated (u, v) ocean surface current in m/s."""
        u, v, _, _ = self.sample_velocity_and_error(lat=lat, lon=lon, month=month, fallback=fallback)
        return u, v
