"""Perceived vs. true geography ('Phantom Position' navigator dead-reckoning belief state).

Under overcast storm skies without celestial sun/star sights (and prior to LORAN/GPS), navigators
cannot directly observe ocean-current set (such as the 2-3.5 kt Florida Current / Gulf Stream).
Their believed chart coordinate (lat_hat, lon_hat) diverges gradually from true position (lat, lon)
until lead-line soundings (< 28 m) or visible surf breakers force an abrupt coastal 'surprise' fix.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

from src.utils.geo import meters_to_lat_lon_offsets


@dataclass
class NavigatorBeliefState:
    """Internal chart belief offset (perceived_coord = true_coord + offset_deg)."""

    lat_offset_deg: float = 0.0
    lon_offset_deg: float = 0.0
    coastal_surprise_triggered: bool = False

    def perceived_position(self, true_lat: float, true_lon: float) -> Tuple[float, float]:
        return true_lat + self.lat_offset_deg, true_lon + self.lon_offset_deg


def step_navigator_belief(
    belief: NavigatorBeliefState,
    true_lat: float,
    true_lon: float,
    dt_seconds: float,
    u_ocean_current_ms: float,
    v_ocean_current_ms: float,
    wind_speed_ms: float,
    nav_current_awareness: float,
    true_water_depth_m: Optional[float] = None,
) -> bool:
    """Update navigator dead-reckoning belief offset; return True if sudden coastal shoaling occurs."""
    if dt_seconds <= 0.0:
        return False

    # Lead-line sounding (< 28 m) or breaker sighting immediately collapses open-ocean DR belief error
    if true_water_depth_m is not None and 0.0 < true_water_depth_m <= 28.0:
        err_mag_deg = abs(belief.lat_offset_deg) + abs(belief.lon_offset_deg)
        belief.lat_offset_deg *= 0.20
        belief.lon_offset_deg *= 0.20
        if not belief.coastal_surprise_triggered and err_mag_deg >= 0.04:
            belief.coastal_surprise_triggered = True
            return True
        return False

    # Under overcast storm skies (wind >= 13 m/s) or pre-GPS eras, unmeasured current set accumulates:
    # navigator believes they did NOT experience (1 - awareness) of the ocean current displacement.
    overcast_factor = 1.0 if wind_speed_ms >= 13.0 else 0.45
    blind_frac = max(0.0, min(0.92, (1.0 - float(nav_current_awareness)) * overcast_factor))
    if blind_frac <= 0.02:
        return False

    unmeasured_dx_m = -blind_frac * u_ocean_current_ms * dt_seconds
    unmeasured_dy_m = -blind_frac * v_ocean_current_ms * dt_seconds
    dlat, dlon = meters_to_lat_lon_offsets(unmeasured_dx_m, unmeasured_dy_m, true_lat)

    # Cap cumulative post-LKP belief drift to +/- 0.85 deg (~90 km) so belief stays physically bounded
    belief.lat_offset_deg = max(-0.85, min(0.85, belief.lat_offset_deg + dlat))
    belief.lon_offset_deg = max(-0.85, min(0.85, belief.lon_offset_deg + dlon))
    return False
