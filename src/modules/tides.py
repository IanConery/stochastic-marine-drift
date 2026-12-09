"""Harmonic tidal elevation and shallow-shelf tidal current approximation for the Caribbean & W. Atlantic.

Models the four principal tidal constituents (M2, S2, K1, O1) with regional amplitudes
calibrated to NOAA CO-OPS stations across the Gulf of Mexico (diurnal micro-tidal),
Florida Keys / Bahamas (mixed semidiurnal), Southeast US Atlantic (mesotidal), and
Caribbean Sea (micro-tidal).
"""

import math
from typing import Tuple

# Principal tidal angular frequencies (rad / hour)
OMEGA_M2 = 2.0 * math.pi / 12.4206012  # Principal lunar semidiurnal
OMEGA_S2 = 2.0 * math.pi / 12.0000000  # Principal solar semidiurnal
OMEGA_K1 = 2.0 * math.pi / 23.9344696  # Lunar-solar diurnal
OMEGA_O1 = 2.0 * math.pi / 25.8193417  # Principal lunar diurnal


def _regional_constituent_amplitudes_m(lat: float, lon: float) -> Tuple[float, float, float, float]:
    """Return approximate (A_M2, A_S2, A_K1, A_O1) tidal amplitudes in meters by sub-basin."""
    # Southeast US Atlantic Bight (GA / SC / NC — mesotidal semidiurnal)
    if lat >= 28.0 and lon >= -81.8:
        return (0.78, 0.16, 0.11, 0.09)
    # Gulf of Mexico (predominantly diurnal micro-tidal)
    if lon <= -83.0 and lat >= 18.0:
        return (0.08, 0.03, 0.16, 0.15)
    # Florida Keys, Straits & Bahamas Banks (mixed semidiurnal)
    if 21.5 <= lat < 28.0 and -83.0 < lon <= -72.0:
        return (0.34, 0.08, 0.10, 0.08)
    # Caribbean Sea & Greater/Lesser Antilles (micro-tidal)
    return (0.12, 0.04, 0.10, 0.08)


def evaluate_tidal_state(
    lat: float,
    lon: float,
    water_depth_m: float,
    epoch_hours: float = 0.0,
) -> Tuple[float, float, float]:
    """Compute harmonic tidal height (m) and shallow-shelf tidal current (u, v) in m/s.

    Args:
        lat: Latitude in degrees.
        lon: Longitude in degrees.
        water_depth_m: Local water depth in meters (tidal currents decay rapidly offshore > 40 m).
        epoch_hours: Continuous elapsed hours from reference tidal epoch.

    Returns:
        Tuple of ``(tide_height_m, u_tide_m_s, v_tide_m_s)``.
    """
    a_m2, a_s2, a_k1, a_o1 = _regional_constituent_amplitudes_m(lat, lon)
    # Smooth spatial phase propagation westward across the basin (~10 deg/hr M2 cotidal progression)
    phase_lon_rad = math.radians((lon + 75.0) * 1.8)
    phase_lat_rad = math.radians((lat - 20.0) * 1.2)

    p_m2 = OMEGA_M2 * epoch_hours + phase_lon_rad
    p_s2 = OMEGA_S2 * epoch_hours + phase_lon_rad * 1.04
    p_k1 = OMEGA_K1 * epoch_hours + phase_lat_rad
    p_o1 = OMEGA_O1 * epoch_hours + phase_lat_rad * 0.95

    eta_m = (
        a_m2 * math.cos(p_m2)
        + a_s2 * math.cos(p_s2)
        + a_k1 * math.cos(p_k1)
        + a_o1 * math.cos(p_o1)
    )

    # Barotropic shelf tidal current scales as sqrt(g / h) * eta over shallow reefs/banks (< 40 m)
    # and decays smoothly to zero in deep pelagic basins.
    if water_depth_m <= 1.0 or water_depth_m > 80.0:
        return eta_m, 0.0, 0.0

    shelf_factor = math.exp(-max(0.0, water_depth_m - 12.0) / 18.0)
    # Peak reversing pass/bank velocity capped at physically realistic ~0.45 m/s (~0.9 kt)
    d_eta_dt_norm = (
        -a_m2 * math.sin(p_m2)
        - a_s2 * math.sin(p_s2)
        - 0.5 * a_k1 * math.sin(p_k1)
        - 0.5 * a_o1 * math.sin(p_o1)
    )
    mag = min(0.45, max(-0.45, 0.55 * d_eta_dt_norm * shelf_factor))
    # Rotary tidal ellipse (semi-minor 35% orthogonal component)
    u_tide = mag
    v_tide = 0.35 * min(0.45, max(-0.45, 0.55 * eta_m * shelf_factor))
    return eta_m, u_tide, v_tide
