"""Harmonic tidal elevation and shallow-shelf tidal current approximation for the Caribbean & W. Atlantic.

Models the four principal tidal constituents (M2, S2, K1, O1) with spatially smooth regional
amplitudes calibrated to NOAA CO-OPS stations across the Gulf of Mexico (diurnal micro-tidal),
Florida Keys / Bahamas (mixed semidiurnal), Southeast US Atlantic (mesotidal), and
Caribbean Sea (micro-tidal), anchored to calendar dates relative to J2000.0 UTC.
"""

import datetime as dt
import math
from typing import Optional, Tuple

# Principal tidal angular frequencies (rad / hour)
OMEGA_M2 = 2.0 * math.pi / 12.4206012  # Principal lunar semidiurnal
OMEGA_S2 = 2.0 * math.pi / 12.0000000  # Principal solar semidiurnal
OMEGA_K1 = 2.0 * math.pi / 23.9344696  # Lunar-solar diurnal
OMEGA_O1 = 2.0 * math.pi / 25.8193417  # Principal lunar diurnal

_J2000_UTC = dt.datetime(2000, 1, 1, 0, 0, 0)


def _sigmoid(x: float) -> float:
    x_c = max(-30.0, min(30.0, x))
    return 1.0 / (1.0 + math.exp(-x_c))


def compute_tidal_epoch_hours(loss_date_iso: Optional[str]) -> float:
    """Compute continuous elapsed hours since J2000.0 (2000-01-01T00:00:00Z) from an ISO casualty date.

    When ``loss_date_iso`` contains only a calendar date ``YYYY-MM-DD``, anchors to ``12:00 UTC``
    local midday rather than pinning every historical wreck across 1622-2015 to identical synthetic
    spring high tide at ``epoch_hours = 0.0``.
    """
    if not loss_date_iso:
        return 0.0
    s = loss_date_iso.strip()
    try:
        if len(s) >= 13 and (" " in s or "T" in s):
            parsed = dt.datetime.fromisoformat(s.replace("Z", "+00:00"))
            if parsed.tzinfo is not None:
                parsed = parsed.astimezone(dt.timezone.utc).replace(tzinfo=None)
        else:
            d = dt.date.fromisoformat(s[:10])
            parsed = dt.datetime(d.year, d.month, d.day, 12, 0, 0)
        return float((parsed - _J2000_UTC).total_seconds() / 3600.0)
    except ValueError:
        return 0.0


def _regional_constituent_amplitudes_m(lat: float, lon: float) -> Tuple[float, float, float, float]:
    """Return C^infinity-smooth (A_M2, A_S2, A_K1, A_O1) tidal amplitudes in meters across sub-basins."""
    # Smooth transition weights (no step discontinuities across lon = -83.0 or lat = 28.0)
    w_se_bight = _sigmoid((lat - 28.0) / 0.8) * _sigmoid((lon - (-81.8)) / 0.7)
    w_gulf = _sigmoid(((-83.0) - lon) / 0.7) * _sigmoid((lat - 18.5) / 0.8) * (1.0 - w_se_bight)
    w_straits_bah = (
        _sigmoid((lat - 21.5) / 0.8)
        * _sigmoid((28.0 - lat) / 0.8)
        * _sigmoid((lon - (-83.0)) / 0.7)
        * _sigmoid(((-72.0) - lon) / 1.2)
        * (1.0 - w_se_bight)
    )
    w_carib = max(0.0, 1.0 - (w_se_bight + w_gulf + w_straits_bah))
    norm = max(1e-9, w_se_bight + w_gulf + w_straits_bah + w_carib)

    # Regional basis tuples: (M2, S2, K1, O1)
    se = (0.78, 0.16, 0.11, 0.09)
    gf = (0.08, 0.03, 0.16, 0.15)
    sb = (0.34, 0.08, 0.10, 0.08)
    cb = (0.12, 0.04, 0.10, 0.08)

    out = tuple(
        (w_se_bight * se[k] + w_gulf * gf[k] + w_straits_bah * sb[k] + w_carib * cb[k]) / norm
        for k in range(4)
    )
    return out[0], out[1], out[2], out[3]


def _default_onshore_azimuth_deg(lat: float, lon: float) -> float:
    """Infer approximate onshore flood-tide bearing (deg clockwise from North) when bathymetric gradient is absent."""
    # East-facing US Atlantic & Florida east coast / Bahamas western margins: rising flood pushes West-Northwest (285 deg)
    if lat >= 24.8 and lon >= -81.6:
        return 285.0
    # Florida Keys reef tract (south-facing shelf): rising flood pushes NNW into Hawk Channel / Florida Bay (340 deg)
    if 24.0 <= lat < 25.2 and -83.2 <= lon < -80.2:
        return 340.0
    # Northern Gulf of Mexico shelf: rising flood pushes North toward coast (0 deg)
    if lat >= 27.5 and lon < -82.5:
        return 0.0
    # Western Gulf / Veracruz shelf: rising flood pushes West (270 deg)
    if lon <= -94.0:
        return 270.0
    # Greater/Lesser Antilles & open Caribbean passes: WNW flood propagation (290 deg)
    return 290.0


def evaluate_tidal_state(
    lat: float,
    lon: float,
    water_depth_m: float,
    epoch_hours: float = 0.0,
    onshore_azimuth_deg: Optional[float] = None,
) -> Tuple[float, float, float]:
    """Compute harmonic tidal height (m) and shallow-shelf tidal current (u, v) in m/s.

    Rising tide (``d_eta / dt > 0``) drives barotropic flood flow along ``onshore_azimuth_deg``
    (inferred from local bathymetric upslope or sub-basin coastal orientation), while falling
    ebb tide reverses offshore.

    Args:
        lat: Latitude in degrees.
        lon: Longitude in degrees.
        water_depth_m: Local water depth in meters (tidal currents decay rapidly offshore > 40 m).
        epoch_hours: Continuous elapsed hours from reference J2000.0 tidal epoch.
        onshore_azimuth_deg: Optional compass bearing (deg clockwise from N) toward shallow water / shore.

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

    if water_depth_m <= 0.05 or water_depth_m > 80.0:
        return eta_m, 0.0, 0.0

    # Smooth shallow-water friction ramp (0..2 m) and offshore pelagic decay (>12 m)
    shallow_ramp = min(1.0, max(0.0, water_depth_m / 2.0))
    offshore_decay = math.exp(-max(0.0, water_depth_m - 12.0) / 18.0)
    shelf_factor = shallow_ramp * offshore_decay

    # Positive when tide is rising (flood), negative when falling (ebb)
    d_eta_dt_norm = (
        -a_m2 * math.sin(p_m2)
        - a_s2 * math.sin(p_s2)
        - 0.5 * a_k1 * math.sin(p_k1)
        - 0.5 * a_o1 * math.sin(p_o1)
    )
    flood_speed = min(0.45, max(-0.45, 0.55 * d_eta_dt_norm * shelf_factor))
    cross_speed = 0.30 * min(0.45, max(-0.45, 0.55 * eta_m * shelf_factor))

    az_deg = onshore_azimuth_deg if onshore_azimuth_deg is not None else _default_onshore_azimuth_deg(lat, lon)
    az_rad = math.radians(az_deg)
    # Along-axis flood/ebb + 90-deg rotary semi-minor ellipse component
    u_tide = flood_speed * math.sin(az_rad) + cross_speed * math.cos(az_rad)
    v_tide = flood_speed * math.cos(az_rad) - cross_speed * math.sin(az_rad)
    return eta_m, u_tide, v_tide
