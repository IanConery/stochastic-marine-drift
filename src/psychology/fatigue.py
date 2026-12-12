"""Physical and cognitive crew exhaustion decay curve and pump/decision coupling.

Models continuous crew stamina E_crew(t) in [0.08, 1.0] under storm wave height, active hull
flooding, night/low-visibility watches, and manpower complement size, coupling stamina into:
  1. Manual bilge-pump degradation on pre-steam or dead-plant hulls.
  2. Sail-handling / broaching / dismasting hazard under delayed watch reactions.
  3. Quantal-response decision temperature tau(t) widening as panic and fatigue mount.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class CrewFatigueState:
    """Per-particle evolving crew stamina and acute crisis stress."""

    stamina: float = 1.0  # E_crew(t) in [0.08, 1.0]
    acute_surprise_stress: float = 0.0  # spikes upon sudden shoaling / dismasting [0.0, 1.0]
    hours_under_gale: float = 0.0


def step_crew_fatigue(
    state: CrewFatigueState,
    dt_hours: float,
    wave_height_hs_m: float,
    wind_speed_ms: float,
    flooding_fraction: float,
    crew_manpower_factor: float,
    is_modern_powered: bool,
    elapsed_hours: float,
) -> None:
    """Advance crew stamina E_crew(t) over ``dt_hours`` in place."""
    if dt_hours <= 0.0:
        return

    if wind_speed_ms >= 15.0 or wave_height_hs_m >= 3.5:
        state.hours_under_gale += dt_hours

    hs_ratio = max(0.0, wave_height_hs_m / 4.5)
    storm_drain = 0.020 * (hs_ratio ** 1.35)
    # Manual bilge pumping is vastly more exhausting on non-motorized hulls
    pump_coeff = 0.022 if is_modern_powered else 0.055
    pump_drain = pump_coeff * max(0.0, flooding_fraction)

    # Approximate 12h diurnal cycle: night watches add low-visibility cognitive strain
    is_night = ((elapsed_hours % 24.0) >= 12.0) or (wind_speed_ms >= 26.0)
    night_drain = 0.008 if is_night else 0.0

    manpower = max(0.45, float(crew_manpower_factor))
    d_stamina = -((storm_drain + pump_drain) / manpower + night_drain) * dt_hours

    # Slight recovery only in calm seas (< 2.0 m) without active flooding
    if wave_height_hs_m < 2.0 and wind_speed_ms < 10.0 and flooding_fraction < 0.10:
        d_stamina += 0.015 * dt_hours

    state.stamina = min(1.0, max(0.08, state.stamina + d_stamina))
    # Acute surprise stress decays over ~2.5 hours as crew adapts
    state.acute_surprise_stress = max(0.0, state.acute_surprise_stress * max(0.0, 1.0 - dt_hours / 2.5))


def manual_pump_flooding_multiplier(
    stamina: float,
    is_modern_powered: bool,
    damage_fraction: float,
) -> float:
    """Return multiplier on progressive flooding target based on remaining bilge-pump endurance.

    Fresh disciplined crews (stamina > 0.65) actively hold water below lower-deck seams (~0.80x);
    exhausted pre-steam crews (stamina < 0.35) lose headway against seam leaks (~1.26x).
    """
    if is_modern_powered and damage_fraction < 0.65:
        # Motorized bilge pumps hold until main plant / generators flood (>65% damage)
        return 0.90
    # Smooth linear-clamped curve from 0.78 at stamina=1.0 to 1.28 at stamina=0.10
    mult = 1.33 - 0.55 * max(0.08, min(1.0, stamina))
    return max(0.76, min(1.30, mult))


def decision_temperature(
    base_tau: float,
    stamina: float,
    crisis_composure: float,
    acute_surprise_stress: float = 0.0,
) -> float:
    """Compute softmax decision temperature tau(t); rises under exhaustion and sudden shoal surprise."""
    comp = max(0.5, float(crisis_composure))
    eff_stamina = max(0.15, float(stamina))
    surprise_boost = 1.0 + 0.45 * max(0.0, min(1.0, acute_surprise_stress))
    return (base_tau * surprise_boost) / (comp * eff_stamina)
