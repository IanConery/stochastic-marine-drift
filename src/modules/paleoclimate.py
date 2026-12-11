"""Two-axis chronological era classification and paleoclimate / paleobathymetry adjustments.

Separates chronological instrumentation & climate regime (Axis 1: ``year``) from physical vessel
construction (Axis 2: ``VesselProfile`` material, rig, and cargo density) so cases like a modern
wooden tall-ship replica (e.g., *HMS Bounty*, 2012) receive modern GPS/eddy-resolving forcing
alongside traditional timber-hull physics, whereas 17th–18th century losses receive Little Ice Age
sea-level, SST Potential-Intensity, and Florida Current transport adjustments.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import math
from typing import List, Optional, Tuple


class ChronologicalEra(str, Enum):
    """Chronological navigation, instrumentation, and climate regimes."""

    PRE_CHRONOMETER_LIA = "pre_chronometer_lia"  # < 1780: Little Ice Age, pre-chronometer dead reckoning
    CHRONOMETER_EARLY_INSTRUMENT = "chronometer_early_instrument"  # 1780–1913: marine chronometer, 20CRv3 (1836+)
    RADIO_LORAN_ERA = "radio_loran_era"  # 1914–1992: radio distress, LORAN/radar, ERA5 hourly (1940+)
    SATELLITE_EDDY_ERA = "satellite_eddy_era"  # 1993–present: GPS/AIS & eddy-resolving 3D ocean reanalysis


# Piecewise-linear Western Atlantic / Caribbean eustatic relative sea-level curve (meters vs. 2015–2025 datum)
# Synthesized from Kemp et al. (2011, PNAS) Western Atlantic salt-marsh curve & IPCC AR6 regional tide-gauge series.
_CARIBBEAN_SEA_LEVEL_KNOTS: List[Tuple[int, float]] = [
    (1500, -0.42),
    (1600, -0.40),
    (1700, -0.36),
    (1750, -0.32),
    (1800, -0.26),
    (1850, -0.22),
    (1900, -0.17),
    (1950, -0.10),
    (1990, -0.04),
    (2015, 0.00),
    (2030, 0.01),
]


def resolve_chronological_era(year: Optional[int]) -> ChronologicalEra:
    """Map calendar loss year onto one of four chronological instrumentation/climate regimes."""
    if year is None or year >= 1993:
        return ChronologicalEra.SATELLITE_EDDY_ERA
    if year >= 1914:
        return ChronologicalEra.RADIO_LORAN_ERA
    if year >= 1780:
        return ChronologicalEra.CHRONOMETER_EARLY_INSTRUMENT
    return ChronologicalEra.PRE_CHRONOMETER_LIA


def historical_sea_level_offset_m(
    year: Optional[int],
    lat: Optional[float] = None,
    lon: Optional[float] = None,
) -> float:
    """Return signed historical sea-level offset in meters relative to modern datum (<= 0 in the past).

    Includes eustatic Western Atlantic sea-level rise plus a localized Holocene deltaic-subsidence
    term over the Mississippi River Delta shelf (28.4°N–29.7°N, 90.8°W–88.6°W).
    """
    if year is None:
        return 0.0
    yr = int(year)
    if yr <= _CARIBBEAN_SEA_LEVEL_KNOTS[0][0]:
        eustatic = _CARIBBEAN_SEA_LEVEL_KNOTS[0][1]
    elif yr >= _CARIBBEAN_SEA_LEVEL_KNOTS[-1][0]:
        eustatic = _CARIBBEAN_SEA_LEVEL_KNOTS[-1][1]
    else:
        eustatic = 0.0
        for (y0, s0), (y1, s1) in zip(_CARIBBEAN_SEA_LEVEL_KNOTS[:-1], _CARIBBEAN_SEA_LEVEL_KNOTS[1:], strict=True):
            if y0 <= yr <= y1:
                frac = (yr - y0) / float(max(1, y1 - y0))
                eustatic = s0 + frac * (s1 - s0)
                break

    delta_subsidence = 0.0
    if lat is not None and lon is not None and yr < 2015:
        # Smooth cosine bell centered on the active Balize / birdfoot Mississippi Delta lobe (29.05N, -89.45W)
        dlat = abs(float(lat) - 29.05) / 0.70
        dlon = abs(float(lon) - (-89.45)) / 1.15
        r = math.hypot(dlat, dlon)
        if r < 1.0:
            weight = 0.5 * (1.0 + math.cos(math.pi * r))
            age_years = min(350.0, max(0.0, 2015.0 - float(yr)))
            delta_subsidence = -min(0.65, 0.0028 * age_years) * weight

    return round(float(eustatic + delta_subsidence), 4)


def adjust_paleo_bathymetry_depth(
    modern_depth_m: float,
    year: Optional[int],
    lat: Optional[float] = None,
    lon: Optional[float] = None,
    enable_paleoclimate: bool = True,
) -> float:
    """Adjust modern charted water depth (positive downward) to historical loss-year sea level.

    Dry land cells (``modern_depth_m <= 0``) remain dry so vector island/coastline masks stay aligned,
    while shallow submerged reef flats and bars reflect the lower colonial sea surface. A 0.25 m
    minimum submerged floor prevents modern sub-meter tidal flats or dredged inlet margins from
    turning into artificial mainland walls.
    """
    d = float(modern_depth_m)
    if not enable_paleoclimate or year is None or d <= 0.0:
        return d
    offset = historical_sea_level_offset_m(year=year, lat=lat, lon=lon)
    return max(0.25, d + offset) if d > 0.25 else d


def paleo_tropical_cyclone_wind_scale(
    year: Optional[int],
    month: Optional[int] = None,
    is_observed_best_track: bool = False,
) -> float:
    """Return SST Potential-Intensity wind multiplier for pre-1851 reconstructed tropical cyclones.

    - Directly observed IBTrACS best-track vortices (``is_observed_best_track=True``) return 1.00.
    - Winter extratropical gales / *Nortes* (months Dec–Apr) return 1.00 because steeper Little Ice Age
      meridional temperature gradients sustained full frontal wind intensity.
    - Pre-1860 tropical hurricane reconstructions scale by 0.94–1.00 to reflect ~0.9°C cooler Little
      Ice Age Caribbean SSTs relative to post-1980 modern hurricane analogs.
    """
    if year is None or is_observed_best_track or year >= 1860:
        return 1.0
    if month is not None and month in (12, 1, 2, 3, 4):
        return 1.0
    if year <= 1700:
        return 0.94
    frac = (float(year) - 1700.0) / 160.0
    return round(0.94 + 0.06 * frac, 4)


def paleo_western_boundary_current_scale(
    year: Optional[int],
    lat: float,
    lon: float,
    enable_paleoclimate: bool = True,
) -> float:
    """Return Little Ice Age Florida Current / Gulf Stream transport factor (Lund et al., Nature 2006).

    Sediment-core reconstructions across the Straits of Florida indicate ~7% weaker mean Florida
    Current transport during the Little Ice Age (1550–1820) relative to modern AOML climatology.
    """
    if not enable_paleoclimate or year is None or year >= 1890:
        return 1.0
    # Smoothly localized to Florida Straits -> Blake Plateau Gulf Stream corridor
    if not (22.5 <= lat <= 35.0 and -84.0 <= lon <= -73.0):
        return 1.0
    lia_base = 0.93 if year <= 1760 else 0.93 + 0.07 * ((float(year) - 1760.0) / 130.0)
    return round(min(1.0, max(0.90, lia_base)), 4)


def calibration_fix_precision_weight(year: int, anchor_type: str) -> float:
    """Return inverse-variance observation weight for paired-wreck calibration across eras.

    Modern GPS/AIS/LORAN & hydrographic survey pairs carry higher positional certainty than
    19th-century visual bearings, preventing colonial dead-reckoning noise from distorting the
    shared physical windage/current curve while still incorporating all eras.
    """
    era = resolve_chronological_era(year)
    if era == ChronologicalEra.SATELLITE_EDDY_ERA:
        w = 1.30
    elif era == ChronologicalEra.RADIO_LORAN_ERA:
        w = 1.05 if year >= 1940 else 0.90
    elif era == ChronologicalEra.CHRONOMETER_EARLY_INSTRUMENT:
        w = 0.72
    else:
        w = 0.55
    if anchor_type == "sps":
        w *= 1.10
    return round(w, 3)


@dataclass(frozen=True)
class EraSearchContext:
    """Resolved two-axis search context combining chronological era and paleoclimate modifiers."""

    year: Optional[int]
    era: ChronologicalEra
    sea_level_offset_m: float
    cyclone_analog_wind_scale: float
    use_daily_eddy_currents: bool
    use_meander_ensemble: bool
    use_subdaily_reanalysis_winds: bool

    @classmethod
    def from_year_and_location(
        cls,
        year: Optional[int],
        lat: float,
        lon: float,
        month: Optional[int] = None,
        is_observed_storm: bool = False,
        enable_paleoclimate: bool = True,
    ) -> "EraSearchContext":
        era = resolve_chronological_era(year)
        sl_off = historical_sea_level_offset_m(year, lat, lon) if enable_paleoclimate else 0.0
        cyc_sc = (
            paleo_tropical_cyclone_wind_scale(year, month=month, is_observed_best_track=is_observed_storm)
            if enable_paleoclimate
            else 1.0
        )
        return cls(
            year=year,
            era=era,
            sea_level_offset_m=sl_off,
            cyclone_analog_wind_scale=cyc_sc,
            use_daily_eddy_currents=(year is not None and year >= 1993),
            use_meander_ensemble=(year is None or year < 1993),
            use_subdaily_reanalysis_winds=(year is not None and year >= 1836),
        )
