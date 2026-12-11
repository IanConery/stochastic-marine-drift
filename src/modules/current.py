"""Ocean current velocity interpolation, Ekman surface layer shear, and multi-depth profiles."""

from dataclasses import dataclass, field
import math
from typing import Dict, List, Optional, Tuple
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


def _climatological_zonal_wind(latitude_deg: float) -> Tuple[float, float]:
    """Return latitude-dependent baseline 10 m wind (u10_clim, v10_clim) in m/s.

    Tropical trade-wind belt (|lat| <= 24 deg): steady ENE/ESE trades (-6.0, -1.5 * sign(lat)).
    Subtropical horse-latitude transition (24 < |lat| < 32 deg): smooth cosine taper across ridge.
    Mid-latitude westerlies (|lat| >= 32 deg): prevailing WSW westerlies (+4.5, +1.0 * sign(lat)).
    """
    abs_lat = abs(latitude_deg)
    hemi = 1.0 if latitude_deg >= 0.0 else -1.0
    if abs_lat <= 24.0:
        return -6.0, -1.5 * hemi
    if abs_lat >= 32.0:
        return 4.5, 1.0 * hemi
    frac = (abs_lat - 24.0) / 8.0
    w_trade = 0.5 * (1.0 + math.cos(math.pi * frac))
    u_c = w_trade * (-6.0) + (1.0 - w_trade) * 4.5
    v_c = hemi * (w_trade * (-1.5) + (1.0 - w_trade) * 1.0)
    return u_c, v_c


def compute_anomalous_ekman_velocity(
    u10: float,
    v10: float,
    latitude_deg: float,
    u10_clim: Optional[float] = None,
    v10_clim: Optional[float] = None,
    vertical_eddy_viscosity: float = 0.02,
) -> Tuple[float, float]:
    """Compute anomalous wind-driven Ekman drift above the latitude-dependent climatological wind baseline.

    Prevents double-counting steady Ekman transport when the underlying current grid
    (e.g., NOAA AOML 15 m drogued drifters) already embeds seasonal wind-driven Ekman flow,
    while smoothly transitioning from tropical trade winds (|lat| <= 24 deg) across the
    subtropical ridge to mid-latitude westerlies (|lat| >= 32 deg).
    """
    if u10_clim is None or v10_clim is None:
        def_u, def_v = _climatological_zonal_wind(latitude_deg)
        if u10_clim is None:
            u10_clim = def_u
        if v10_clim is None:
            v10_clim = def_v

    u_full, v_full = compute_ekman_surface_velocity(
        u10=u10, v10=v10, latitude_deg=latitude_deg, vertical_eddy_viscosity=vertical_eddy_viscosity
    )
    u_base, v_base = compute_ekman_surface_velocity(
        u10=u10_clim, v10=v10_clim, latitude_deg=latitude_deg, vertical_eddy_viscosity=vertical_eddy_viscosity
    )
    return u_full - u_base, v_full - v_base


def compute_total_surface_drift_current(
    u_ocean_geostrophic: float,
    v_ocean_geostrophic: float,
    u10_wind: float,
    v10_wind: float,
    latitude_deg: float,
    include_ekman: bool = True,
    current_includes_clim_ekman: bool = False,
) -> Tuple[float, float]:
    """Compute total effective surface current combining ocean vectors with Ekman drift.

    When ``current_includes_clim_ekman=True`` (e.g., drifter-derived monthly climatologies
    such as NOAA AOML GDP), only the anomalous Ekman deflection above steady Caribbean
    trade-wind climatology is added so steady Ekman transport is not double-counted.
    """
    u_tot = u_ocean_geostrophic
    v_tot = v_ocean_geostrophic

    if include_ekman:
        if current_includes_clim_ekman:
            u_ek, v_ek = compute_anomalous_ekman_velocity(u10_wind, v10_wind, latitude_deg=latitude_deg)
        else:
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
    coastal_decay_deg: float = 0.28
    includes_climatological_ekman: bool = True
    eddy_resolved: bool = False
    _cos_ref: float = field(init=False, repr=False)
    _u_annual: np.ndarray = field(init=False, repr=False)
    _v_annual: np.ndarray = field(init=False, repr=False)
    _eu_annual: Optional[np.ndarray] = field(init=False, repr=False)
    _ev_annual: Optional[np.ndarray] = field(init=False, repr=False)
    _filled_slices: Dict[int, Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = field(
        default_factory=dict, init=False, repr=False
    )

    def __post_init__(self) -> None:
        self.lats = np.asarray(self.lats, dtype=np.float64)
        self.lons = np.asarray(self.lons, dtype=np.float64)
        if len(self.lats) < 2 or len(self.lons) < 2:
            raise ValueError(
                f"OceanCurrentGrid requires at least 2 lat and 2 lon points, got ({len(self.lats)}, {len(self.lons)})"
            )
        if not np.all(np.diff(self.lats) > 0) or not np.all(np.diff(self.lons) > 0):
            raise ValueError("OceanCurrentGrid lats and lons must be strictly ascending.")
        self._cos_ref = max(0.1, math.cos(math.radians(float(np.mean(self.lats)))))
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

    def _get_filled_slice(
        self,
        slice_key: int,
        u_2d: np.ndarray,
        v_2d: np.ndarray,
        eu_2d: Optional[np.ndarray],
        ev_2d: Optional[np.ndarray],
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Build a C^0-continuous coastal-attenuated velocity slice via cos(lat)-scaled nearest-ocean fill.

        Open-ocean cells retain exact unperturbed values. Masked coastal/land nodes within
        ``max_coastal_search_deg`` inherit the nearest valid ocean cell attenuated by
        ``exp(-dist / coastal_decay_deg)``, tapering smoothly to zero inland with no jump
        across partial-NaN vs. all-NaN cell boundaries.
        """
        cached = self._filled_slices.get(slice_key)
        if cached is not None:
            return cached

        valid = np.isfinite(u_2d) & np.isfinite(v_2d)
        u_fill = np.zeros_like(u_2d, dtype=np.float64)
        v_fill = np.zeros_like(v_2d, dtype=np.float64)
        eu_fill = np.full_like(u_2d, 0.05, dtype=np.float64)
        ev_fill = np.full_like(v_2d, 0.05, dtype=np.float64)

        if np.any(valid):
            u_fill[valid] = u_2d[valid]
            v_fill[valid] = v_2d[valid]
            if eu_2d is not None:
                eu_ok = valid & np.isfinite(eu_2d)
                eu_fill[eu_ok] = eu_2d[eu_ok]
            if ev_2d is not None:
                ev_ok = valid & np.isfinite(ev_2d)
                ev_fill[ev_ok] = ev_2d[ev_ok]

            invalid = ~valid
            if np.any(invalid):
                vi, vj = np.nonzero(valid)
                ii, ij = np.nonzero(invalid)
                valid_pts = np.column_stack([self.lats[vi], self.lons[vj] * self._cos_ref])
                inv_pts = np.column_stack([self.lats[ii], self.lons[ij] * self._cos_ref])
                tree = cKDTree(valid_pts)
                dists, idxs = tree.query(inv_pts, k=1)
                within = dists <= self.max_coastal_search_deg
                if np.any(within):
                    wi = ii[within]
                    wj = ij[within]
                    ni = vi[idxs[within]]
                    nj = vj[idxs[within]]
                    atten = np.exp(-dists[within] / max(0.05, self.coastal_decay_deg))
                    u_fill[wi, wj] = u_2d[ni, nj] * atten
                    v_fill[wi, wj] = v_2d[ni, nj] * atten
                    eu_fill[wi, wj] = eu_fill[ni, nj]
                    ev_fill[wi, wj] = ev_fill[ni, nj]

        res = (u_fill, v_fill, eu_fill, ev_fill)
        self._filled_slices[slice_key] = res
        return res

    def sample_velocity_and_error(
        self,
        lat: float,
        lon: float,
        month: Optional[int] = None,
        fallback: Tuple[float, float] = (0.0, 0.0),
    ) -> Tuple[float, float, float, float]:
        """Sample C^0-continuous bilinearly interpolated (u, v, eU, eV) in m/s at (lat, lon).

        Open-ocean cells use exact bilinear interpolation. Masked coastal cells smoothly decay
        from the nearest valid ocean cell with ``exp(-dist / coastal_decay_deg)`` so velocity
        remains continuous across partial-NaN and coastal-shelf boundaries.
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
        if not np.any(np.isfinite(u_2d) & np.isfinite(v_2d)):
            return fallback[0], fallback[1], 0.05, 0.05

        u_fill, v_fill, eu_fill, ev_fill = self._get_filled_slice(slice_key, u_2d, v_2d, eu_2d, ev_2d)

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

        w00 = (1.0 - ty) * (1.0 - tx)
        w01 = (1.0 - ty) * tx
        w10 = ty * (1.0 - tx)
        w11 = ty * tx

        u_out = float(w00 * u_fill[i0, j0] + w01 * u_fill[i0, j1] + w10 * u_fill[i1, j0] + w11 * u_fill[i1, j1])
        v_out = float(w00 * v_fill[i0, j0] + w01 * v_fill[i0, j1] + w10 * v_fill[i1, j0] + w11 * v_fill[i1, j1])
        eu_out = float(w00 * eu_fill[i0, j0] + w01 * eu_fill[i0, j1] + w10 * eu_fill[i1, j0] + w11 * eu_fill[i1, j1])
        ev_out = float(w00 * ev_fill[i0, j0] + w01 * ev_fill[i0, j1] + w10 * ev_fill[i1, j0] + w11 * ev_fill[i1, j1])

        # Smooth cosine blend toward fallback across outer pad margin (no step jump at pad boundary)
        out_lat = max(0.0, float(self.lats[0]) - lat, lat - float(self.lats[-1]))
        out_lon = max(0.0, float(self.lons[0]) - lon, lon - float(self.lons[-1]))
        out_deg = math.hypot(out_lat, out_lon)
        if out_deg > 0.0 and pad > 0.0:
            w_in = 0.5 * (1.0 + math.cos(math.pi * min(1.0, out_deg / pad)))
            u_out = w_in * u_out + (1.0 - w_in) * fallback[0]
            v_out = w_in * v_out + (1.0 - w_in) * fallback[1]
        return u_out, v_out, eu_out, ev_out

    def sample_eddy_std(
        self,
        lat: float,
        lon: float,
        month: Optional[int] = None,
    ) -> Tuple[float, float]:
        """Estimate mesoscale eddy velocity standard deviation (sigma_u, sigma_v) in m/s.

        Avoids using climatological standard error of the mean (eU, eV ~ sigma / sqrt(N)),
        which shrinks in densely sampled high-EKE western boundary currents. Scales physically
        with local mean current speed (0.08 m/s quiet open ocean to 0.25 m/s in Florida Current).
        """
        u, v, eu, ev = self.sample_velocity_and_error(lat=lat, lon=lon, month=month)
        spd = math.hypot(u, v)
        if self.eddy_resolved:
            # Daily 1/12-deg HYCOM already resolves mesoscale eddies; retain only sub-mesoscale dispersion
            sub = min(0.11, max(0.035, 0.035 + 0.09 * spd))
            return sub, sub
        base = min(0.25, max(0.08, 0.07 + 0.22 * spd))
        return max(base, min(0.25, eu)), max(base, min(0.25, ev))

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


class OceanCurrent3DGrid:
    """3D multi-depth ocean current grid (depth x lat x lon), e.g., HYCOM GLBy0.08 (~9 km).

    Stores one C^0 coastal-attenuated 2D ``OceanCurrentGrid`` per depth level and performs
    linear interpolation in depth between bracketing levels so 3D water-column descent and
    ascent resolve baroclinic vertical current shear (Florida Current, Loop Current eddies).
    """

    def __init__(
        self,
        depths_m: np.ndarray,
        lats: np.ndarray,
        lons: np.ndarray,
        u_m_s: np.ndarray,
        v_m_s: np.ndarray,
    ) -> None:
        self.depths_m = np.asarray(depths_m, dtype=np.float64)
        self.lats = np.asarray(lats, dtype=np.float64)
        self.lons = np.asarray(lons, dtype=np.float64)
        u_arr = np.asarray(u_m_s, dtype=np.float64)
        v_arr = np.asarray(v_m_s, dtype=np.float64)

        if self.depths_m.ndim != 1 or len(self.depths_m) < 2:
            raise ValueError("OceanCurrent3DGrid requires at least 2 depth levels")
        if np.any(np.diff(self.depths_m) <= 0):
            order = np.argsort(self.depths_m)
            self.depths_m = self.depths_m[order]
            u_arr = u_arr[order]
            v_arr = v_arr[order]

        self.u_m_s = u_arr
        self.v_m_s = v_arr
        self._level_grids: List[OceanCurrentGrid] = [
            OceanCurrentGrid(
                lats=self.lats,
                lons=self.lons,
                u_m_s=u_arr[k],
                v_m_s=v_arr[k],
                max_coastal_search_deg=0.40,
                coastal_decay_deg=0.18,
                includes_climatological_ekman=(float(self.depths_m[k]) <= 25.0),
            )
            for k in range(len(self.depths_m))
        ]

    def sample_velocity_at_depth(
        self,
        lat: float,
        lon: float,
        depth_m: float,
        fallback: Tuple[float, float] = (0.0, 0.0),
    ) -> Tuple[float, float]:
        """Trilinearly interpolate (u, v) in m/s at (lat, lon, depth_m)."""
        z = max(0.0, float(depth_m))
        if z <= float(self.depths_m[0]):
            return self._level_grids[0].sample_velocity_bilinear(lat, lon, fallback=fallback)
        if z >= float(self.depths_m[-1]):
            return self._level_grids[-1].sample_velocity_bilinear(lat, lon, fallback=fallback)

        k1 = int(np.searchsorted(self.depths_m, z))
        k1 = min(max(k1, 1), len(self.depths_m) - 1)
        k0 = k1 - 1
        dz = float(self.depths_m[k1] - self.depths_m[k0])
        wz = (z - float(self.depths_m[k0])) / dz if dz > 0 else 0.0

        u0, v0 = self._level_grids[k0].sample_velocity_bilinear(lat, lon, fallback=fallback)
        u1, v1 = self._level_grids[k1].sample_velocity_bilinear(lat, lon, fallback=fallback)
        return (1.0 - wz) * u0 + wz * u1, (1.0 - wz) * v0 + wz * v1

