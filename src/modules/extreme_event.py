"""Tropical cyclone forcing via parametric Holland vortex model and IBTrACS integration."""

from dataclasses import dataclass
import math
from typing import List, Optional, Tuple

from src.modules.current import coriolis_parameter, RHO_AIR
from src.utils.geo import (
    haversine_bearing_deg,
    haversine_distance_m,
    lat_lon_to_meters_offsets,
    meters_to_lat_lon_offsets,
)

# Earth radius in kilometers
EARTH_RADIUS_KM = 6371.0


def haversine_distance_and_bearing(
    lat1_deg: float, lon1_deg: float, lat2_deg: float, lon2_deg: float
) -> Tuple[float, float]:
    """Calculate great-circle distance (km) and initial compass bearing (deg) from point 1 to point 2.

    Args:
        lat1_deg: Origin latitude in degrees.
        lon1_deg: Origin longitude in degrees.
        lat2_deg: Destination latitude in degrees.
        lon2_deg: Destination longitude in degrees.

    Returns:
        Tuple of (distance_km, bearing_deg_clockwise_from_north).
    """
    distance_km = haversine_distance_m(
        lat1_deg, lon1_deg, lat2_deg, lon2_deg, earth_radius_m=EARTH_RADIUS_KM * 1000.0
    ) / 1000.0
    bearing_deg = haversine_bearing_deg(lat1_deg, lon1_deg, lat2_deg, lon2_deg)
    return distance_km, bearing_deg


@dataclass(frozen=True)
class TropicalCyclone:
    """Parametric representation of an intense tropical cyclone (hurricane).

    Attributes:
        storm_name: Identifier for the tropical storm.
        year: Year of storm occurrence.
        eye_lat: Latitude of storm center in degrees.
        eye_lon: Longitude of storm center in degrees.
        v_max_m_s: Maximum sustained 10m wind speed in m/s (1 kt = 0.51444 m/s).
        p_central_hpa: Central minimum barometric pressure in hPa.
        p_ambient_hpa: Ambient environmental pressure outside vortex in hPa.
        r_max_km: Radius of maximum winds (RMW) in kilometers.
        u_trans_m_s: Forward translation speed of storm eye Eastward (m/s).
        v_trans_m_s: Forward translation speed of storm eye Northward (m/s).
        inflow_angle_deg: Boundary layer cross-isobar inflow angle (typically 15° - 25°).
    """

    storm_name: str
    year: int
    eye_lat: float
    eye_lon: float
    v_max_m_s: float
    p_central_hpa: float
    p_ambient_hpa: float = 1013.25
    r_max_km: float = 35.0
    u_trans_m_s: float = 0.0
    v_trans_m_s: float = 0.0
    inflow_angle_deg: float = 20.0

    def holland_b_parameter(self) -> float:
        """Calculate the Holland shape parameter B from symmetric rotational V_max.

        IBTrACS ``v_max_m_s`` represents total 10 m peak wind (rotational + ~0.55 * translation).
        Subtracting the translational component before fitting B avoids double-counting forward
        motion when translational asymmetry is added in ``evaluate_at_point``.
        Physically bounded between 1.0 and 2.5 (Holland, 1980).
        """
        delta_p = max(5.0, self.p_ambient_hpa - self.p_central_hpa)
        delta_p_pa = delta_p * 100.0  # Convert hPa to Pa
        v_trans = math.hypot(self.u_trans_m_s, self.v_trans_m_s)
        v_rot_max = max(5.0, self.v_max_m_s - 0.55 * v_trans)
        b = (RHO_AIR * math.e * (v_rot_max**2)) / delta_p_pa
        return min(max(b, 1.0), 2.5)

    def evaluate_at_point(
        self, target_lat: float, target_lon: float
    ) -> Tuple[float, float, float]:
        """Compute surface wind vector (u, v) in m/s and barometric pressure at a target location.

        Args:
            target_lat: Latitude of target particle in degrees.
            target_lon: Longitude of target particle in degrees.

        Returns:
            Tuple of (u_cyclonic_m_s, v_cyclonic_m_s, pressure_hpa).
        """
        r_km, bearing_eye_to_pt = haversine_distance_and_bearing(
            self.eye_lat, self.eye_lon, target_lat, target_lon
        )

        delta_p = max(5.0, self.p_ambient_hpa - self.p_central_hpa)
        delta_p_pa = delta_p * 100.0
        b = self.holland_b_parameter()

        # Handle singularity in the dead center of the eye
        if r_km < 1.0:
            return self.u_trans_m_s, self.v_trans_m_s, self.p_central_hpa

        # 1. Barometric pressure at radius r: P(r) = P_c + delta_P * exp(-(R_max / r)^B)
        ratio = (self.r_max_km / r_km) ** b
        pressure_hpa = self.p_central_hpa + delta_p * math.exp(-ratio)

        # 2. Gradient cyclonic wind speed
        r_meters = r_km * 1000.0
        f = abs(coriolis_parameter(target_lat))
        # V_grad = sqrt( (B / rho_a) * (R_max/r)^B * delta_P * exp(-(R_max/r)^B) + (r*f/2)^2 ) - (r*f/2)
        term1 = (b / RHO_AIR) * ratio * delta_p_pa * math.exp(-ratio)
        term2 = (r_meters * f / 2.0) ** 2
        v_rotational = math.sqrt(max(0.0, term1 + term2)) - (r_meters * f / 2.0)

        # 3. Wind direction:
        # Northern Hemisphere (eye_lat >= 0): counter-clockwise cyclonic flow (-90°, inward -inflow).
        # Southern Hemisphere (eye_lat < 0): clockwise cyclonic flow (+90°, inward +inflow).
        hemi_sign = -1.0 if self.eye_lat >= 0.0 else 1.0
        tangential_deg = (bearing_eye_to_pt + hemi_sign * 90.0) % 360.0
        inflow_deg = (tangential_deg + hemi_sign * self.inflow_angle_deg) % 360.0
        inflow_rad = math.radians(inflow_deg)

        u_rot = v_rotational * math.sin(inflow_rad)
        v_rot = v_rotational * math.cos(inflow_rad)

        # 4. Add forward motion asymmetry (higher winds in right front quadrant in NH)
        # Translation velocity decays far outside storm radius
        trans_weight = math.exp(-0.5 * (r_km / (3.0 * self.r_max_km)))
        u_total = u_rot + self.u_trans_m_s * trans_weight
        v_total = v_rot + self.v_trans_m_s * trans_weight

        return u_total, v_total, pressure_hpa

    def at_elapsed_hours(self, elapsed_hours: float) -> "TropicalCyclone":
        """Advect storm eye along its translation velocity vector by ``elapsed_hours``."""
        if elapsed_hours == 0.0 or (self.u_trans_m_s == 0.0 and self.v_trans_m_s == 0.0):
            return self
        dt_s = elapsed_hours * 3600.0
        dlat, dlon = meters_to_lat_lon_offsets(
            self.u_trans_m_s * dt_s,
            self.v_trans_m_s * dt_s,
            self.eye_lat,
        )
        return TropicalCyclone(
            storm_name=self.storm_name,
            year=self.year,
            eye_lat=self.eye_lat + dlat,
            eye_lon=self.eye_lon + dlon,
            v_max_m_s=self.v_max_m_s,
            p_central_hpa=self.p_central_hpa,
            p_ambient_hpa=self.p_ambient_hpa,
            r_max_km=self.r_max_km,
            u_trans_m_s=self.u_trans_m_s,
            v_trans_m_s=self.v_trans_m_s,
            inflow_angle_deg=self.inflow_angle_deg,
        )

    def evaluate_at_time(
        self, target_lat: float, target_lon: float, elapsed_hours: float = 0.0
    ) -> Tuple[float, float, float]:
        """Evaluate wind vector (u, v) and pressure at (target_lat, target_lon) at ``elapsed_hours``."""
        return self.at_elapsed_hours(elapsed_hours).evaluate_at_point(target_lat, target_lon)


@dataclass(frozen=True)
class StormTrack:
    """Time-evolving tropical cyclone track interpolated from 3h/6h NOAA IBTrACS fixes.

    Each waypoint is ``(elapsed_hours_from_reference, TropicalCyclone)`` sorted in ascending
    chronological order, with finite-difference translation velocity ``(u_trans, v_trans)``
    computed directly from consecutive track positions.
    """

    storm_name: str
    year: int
    waypoints: Tuple[Tuple[float, TropicalCyclone], ...]
    max_extrapolation_hours: float = 12.0

    def snapshot_at(self, elapsed_hours: float) -> Optional[TropicalCyclone]:
        """Return interpolated TropicalCyclone snapshot at ``elapsed_hours``, or None outside track window."""
        if not self.waypoints:
            return None
        t0, c0 = self.waypoints[0]
        t_end, c_end = self.waypoints[-1]

        if elapsed_hours < t0 - self.max_extrapolation_hours or elapsed_hours > t_end + self.max_extrapolation_hours:
            return None
        if elapsed_hours <= t0:
            return c0.at_elapsed_hours(elapsed_hours - t0)
        if elapsed_hours >= t_end:
            return c_end.at_elapsed_hours(elapsed_hours - t_end)

        for idx in range(len(self.waypoints) - 1):
            ta, ca = self.waypoints[idx]
            tb, cb = self.waypoints[idx + 1]
            if ta <= elapsed_hours <= tb:
                span = max(1e-6, tb - ta)
                w = (elapsed_hours - ta) / span
                dlon = ((cb.eye_lon - ca.eye_lon + 180.0) % 360.0) - 180.0
                interp_lon = ((ca.eye_lon + w * dlon + 180.0) % 360.0) - 180.0
                return TropicalCyclone(
                    storm_name=self.storm_name,
                    year=self.year,
                    eye_lat=ca.eye_lat + w * (cb.eye_lat - ca.eye_lat),
                    eye_lon=interp_lon,
                    v_max_m_s=ca.v_max_m_s + w * (cb.v_max_m_s - ca.v_max_m_s),
                    p_central_hpa=ca.p_central_hpa + w * (cb.p_central_hpa - ca.p_central_hpa),
                    p_ambient_hpa=ca.p_ambient_hpa,
                    r_max_km=ca.r_max_km + w * (cb.r_max_km - ca.r_max_km),
                    u_trans_m_s=ca.u_trans_m_s + w * (cb.u_trans_m_s - ca.u_trans_m_s),
                    v_trans_m_s=ca.v_trans_m_s + w * (cb.v_trans_m_s - ca.v_trans_m_s),
                    inflow_angle_deg=ca.inflow_angle_deg,
                )
        return c_end

    def evaluate_at_point(self, target_lat: float, target_lon: float) -> Tuple[float, float, float]:
        """Evaluate at reference time elapsed_hours=0.0 (backward-compatible API)."""
        return self.evaluate_at_time(target_lat, target_lon, elapsed_hours=0.0)

    def evaluate_at_time(
        self, target_lat: float, target_lon: float, elapsed_hours: float = 0.0
    ) -> Tuple[float, float, float]:
        """Evaluate moving storm wind vector (u, v) and pressure at (lat, lon, elapsed_hours)."""
        snap = self.snapshot_at(elapsed_hours)
        if snap is None:
            return 0.0, 0.0, 1013.25
        return snap.evaluate_at_point(target_lat, target_lon)

    @property
    def eye_lat(self) -> float:
        snap = self.snapshot_at(0.0) or self.waypoints[0][1]
        return snap.eye_lat

    @property
    def eye_lon(self) -> float:
        snap = self.snapshot_at(0.0) or self.waypoints[0][1]
        return snap.eye_lon

    @property
    def v_max_m_s(self) -> float:
        snap = self.snapshot_at(0.0) or self.waypoints[0][1]
        return snap.v_max_m_s

    @classmethod
    def from_snapshots(
        cls,
        storm_name: str,
        year: int,
        timed_snapshots: List[Tuple[float, TropicalCyclone]],
    ) -> "StormTrack":
        """Build a StormTrack with finite-difference forward translation speeds from timed fixes."""
        ordered = sorted(timed_snapshots, key=lambda pair: pair[0])
        n = len(ordered)
        enriched: List[Tuple[float, TropicalCyclone]] = []
        for i, (t_h, cyc) in enumerate(ordered):
            u_tr, v_tr = cyc.u_trans_m_s, cyc.v_trans_m_s
            if n >= 2 and u_tr == 0.0 and v_tr == 0.0:
                i_prev = max(0, i - 1)
                i_next = min(n - 1, i + 1)
                dt_s = (ordered[i_next][0] - ordered[i_prev][0]) * 3600.0
                if dt_s > 60.0:
                    dx_m, dy_m = lat_lon_to_meters_offsets(
                        ordered[i_next][1].eye_lat,
                        ordered[i_next][1].eye_lon,
                        ordered[i_prev][1].eye_lat,
                        ordered[i_prev][1].eye_lon,
                    )
                    # Cap extreme IBTrACS track jumps to physical hurricane translation <= 22 m/s (~43 kt)
                    u_tr = max(-22.0, min(22.0, dx_m / dt_s))
                    v_tr = max(-22.0, min(22.0, dy_m / dt_s))
            enriched.append((
                t_h,
                TropicalCyclone(
                    storm_name=cyc.storm_name,
                    year=cyc.year,
                    eye_lat=cyc.eye_lat,
                    eye_lon=cyc.eye_lon,
                    v_max_m_s=cyc.v_max_m_s,
                    p_central_hpa=cyc.p_central_hpa,
                    p_ambient_hpa=cyc.p_ambient_hpa,
                    r_max_km=cyc.r_max_km,
                    u_trans_m_s=round(u_tr, 3),
                    v_trans_m_s=round(v_tr, 3),
                    inflow_angle_deg=cyc.inflow_angle_deg,
                ),
            ))
        return cls(storm_name=storm_name, year=year, waypoints=tuple(enriched))


def cyclone_eye_distance_and_rmw_km(
    cyclone: Optional[TropicalCyclone | StormTrack],
    target_lat: float,
    target_lon: float,
    elapsed_hours: float = 0.0,
) -> Optional[Tuple[float, float]]:
    """Return ``(distance_to_eye_km, r_max_km)`` for a active cyclone or moving StormTrack at ``elapsed_hours``."""
    if cyclone is None:
        return None
    if isinstance(cyclone, StormTrack):
        snap = cyclone.snapshot_at(elapsed_hours)
    else:
        snap = cyclone.at_elapsed_hours(elapsed_hours)
    if snap is None:
        return None
    r_km, _ = haversine_distance_and_bearing(snap.eye_lat, snap.eye_lon, target_lat, target_lon)
    return float(r_km), max(5.0, float(snap.r_max_km))


def blend_cyclone_and_ambient_wind(
    u_ambient: float,
    v_ambient: float,
    u_cyclone: float,
    v_cyclone: float,
    dist_to_eye_km: float,
    r_max_km: float = 35.0,
) -> Tuple[float, float]:
    """Radially blend parametric Holland inner-core vortex winds into outer synoptic/reanalysis ambient winds.

    Within ``r <= 3 * R_max`` the vortex dominates completely (alpha = 1.0), avoiding double-counting
    ERA5/20CRv3 or archival synoptic background winds inside the eyewall. Between ``3 * R_max`` and
    ``8 * R_max``, a smooth cosine taper transitions seamlessly to ``(u_ambient, v_ambient)``.
    """
    if u_cyclone == 0.0 and v_cyclone == 0.0:
        return float(u_ambient), float(v_ambient)
    rmw = max(5.0, float(r_max_km))
    r_inner = 3.0 * rmw
    r_outer = 8.0 * rmw
    if dist_to_eye_km <= r_inner:
        alpha = 1.0
    elif dist_to_eye_km >= r_outer:
        alpha = 0.0
    else:
        frac = (dist_to_eye_km - r_inner) / (r_outer - r_inner)
        alpha = 0.5 * (1.0 + math.cos(math.pi * frac))
    return (
        float(alpha * u_cyclone + (1.0 - alpha) * u_ambient),
        float(alpha * v_cyclone + (1.0 - alpha) * v_ambient),
    )
