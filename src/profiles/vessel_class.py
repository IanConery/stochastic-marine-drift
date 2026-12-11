"""Vessel taxonomy and hydrodynamic parameter definitions for Stochastic Marine Drift."""

from dataclasses import dataclass
from enum import Enum
import math
from typing import Literal


class RigType(str, Enum):
    """Primary aerodynamic sail plan orientation."""

    SQUARE = "square"
    FORE_AND_AFT = "fore_and_aft"
    UNMASTED_POWER = "unmasted_power"


class MacroArchetype(str, Enum):
    """Macro-archetype categories collapsing historical micro-classes into physical clusters."""

    ONE_MAST_FORE_AFT = "1_mast_fore_aft"
    TWO_MAST_FORE_AFT = "2_mast_fore_aft"
    TWO_MAST_SQUARE = "2_mast_square"
    THREE_MAST_SQUARE = "3_mast_square"
    MODERN_UNMASTED = "modern_unmasted"


@dataclass(frozen=True)
class VesselProfile:
    """Defines hydrodynamic, leeway, and structural characteristics for a vessel class.

    Attributes:
        class_name: Identifier for the vessel type (e.g., 'spanish_galleon').
        is_modern: False for historical timber/sail; True for modern powered/steel.
        hull_material: Hull composition ('wood', 'iron', 'steel').
        mast_count: Number of standing masts (0 for modern powered vessels).
        rig_type: Sail plan ('square', 'fore_and_aft', 'unmasted_power').
        macro_archetype: Physical clustering category.
        draft_meters: Distance from waterline to bottom of keel.
        freeboard_meters: Height of reserve buoyancy from waterline to main deck.
        downwind_leeway_slope: Multiplier for wind speed along downwind vector (a_dw).
        downwind_leeway_offset: Additive leeway speed offset in m/s (b_dw).
        crosswind_divergence_deg: Absolute divergence angle off downwind vector.
        crosswind_leeway_slope: Multiplier for crosswind leeway speed (a_cw).
        crosswind_leeway_offset: Additive crosswind leeway offset in m/s (b_cw).
        jibe_probability_per_hour: Hourly probability of shifting crosswind tack.
        ballast_ratio: Ballast mass as a fraction of total displacement.
        terminal_descent_rate_m_s: Vertical sinking velocity through water column.
        glide_ratio: Horizontal displacement per unit of vertical descent (L/D).
        structural_fatigue_rate: Hull failure sensitivity under wave impact stress.
    """

    class_name: str
    is_modern: bool
    hull_material: Literal["wood", "iron", "steel"]
    draft_meters: float
    freeboard_meters: float
    downwind_leeway_slope: float
    mast_count: int = 3
    rig_type: RigType = RigType.SQUARE
    macro_archetype: MacroArchetype | None = None
    downwind_leeway_offset: float = 0.0
    crosswind_divergence_deg: float = 0.0
    crosswind_leeway_slope: float = 0.0
    crosswind_leeway_offset: float = 0.0
    jibe_probability_per_hour: float = 0.05
    ballast_ratio: float = 0.25
    terminal_descent_rate_m_s: float = 0.65
    glide_ratio: float = 0.10
    structural_fatigue_rate: float = 1.0
    # Universal physical hull geometry enabling cross-century transfer (modern -> historical)
    length_m: float = 40.0
    beam_m: float = 10.0
    displacement_tonnes: float = 500.0
    superstructure_or_rig_height_m: float = 14.0
    rig_solidity: float = 0.25

    def __post_init__(self) -> None:
        """Validate physical parameters."""
        if self.hull_material not in ("wood", "iron", "steel"):
            raise ValueError(f"hull_material must be 'wood', 'iron', or 'steel', got {self.hull_material!r}")
        if self.mast_count < 0:
            raise ValueError(f"mast_count cannot be negative, got {self.mast_count}")
        if self.draft_meters <= 0:
            raise ValueError(f"draft_meters must be positive, got {self.draft_meters}")
        if self.freeboard_meters <= 0:
            raise ValueError(f"freeboard_meters must be positive, got {self.freeboard_meters}")
        if not (0.005 <= self.downwind_leeway_slope <= 0.10):
            raise ValueError(
                f"downwind_leeway_slope must be in [0.005, 0.10], got {self.downwind_leeway_slope}"
            )
        if self.downwind_leeway_offset < 0 or self.crosswind_leeway_slope < 0 or self.crosswind_leeway_offset < 0:
            raise ValueError("Leeway slopes and offsets must be non-negative.")
        if not (0.0 <= self.crosswind_divergence_deg <= 60.0):
            raise ValueError(
                f"crosswind_divergence_deg must be in [0, 60], got {self.crosswind_divergence_deg}"
            )
        if self.jibe_probability_per_hour < 0:
            raise ValueError(f"jibe_probability_per_hour cannot be negative, got {self.jibe_probability_per_hour}")
        if not (0.0 <= self.ballast_ratio <= 1.0):
            raise ValueError(f"ballast_ratio must be in [0, 1], got {self.ballast_ratio}")
        if self.terminal_descent_rate_m_s <= 0:
            raise ValueError(
                f"terminal_descent_rate_m_s must be positive, got {self.terminal_descent_rate_m_s}"
            )
        if self.glide_ratio < 0:
            raise ValueError(f"glide_ratio cannot be negative, got {self.glide_ratio}")
        if self.structural_fatigue_rate <= 0:
            raise ValueError(f"structural_fatigue_rate must be positive, got {self.structural_fatigue_rate}")
        if self.length_m <= 0 or self.beam_m <= 0 or self.displacement_tonnes <= 0:
            raise ValueError("length_m, beam_m, and displacement_tonnes must be positive.")
        if self.superstructure_or_rig_height_m < 0 or not (0.0 <= self.rig_solidity <= 1.0):
            raise ValueError("superstructure_or_rig_height_m must be >= 0 and rig_solidity in [0, 1].")

    @property
    def above_water_windage_area_m2(self) -> float:
        """Projected lateral wind-catching ('sail') area above the waterline in m^2."""
        effective_height = self.freeboard_meters + self.superstructure_or_rig_height_m * self.rig_solidity
        return self.length_m * effective_height

    @property
    def below_water_lateral_area_m2(self) -> float:
        """Submerged lateral keel/hull hydrodynamic resistance area in m^2."""
        lateral_block = 0.92 if self.is_modern else 0.78
        return self.length_m * self.draft_meters * lateral_block

    @property
    def windage_ratio(self) -> float:
        """Dimensionless aerodynamic-to-hydrodynamic area ratio sqrt(A_above / A_below).

        From steady wind/water drag equilibrium (Breivik & Allen 2008):
            U_leeway / W_10 ~ sqrt((rho_a * C_da) / (rho_w * C_dw)) * sqrt(A_above / A_below)
        """
        return math.sqrt(self.above_water_windage_area_m2 / max(1e-6, self.below_water_lateral_area_m2))

    @property
    def slenderness_ratio(self) -> float:
        """Hull length-to-beam ratio (L / B), governing crosswind divergence and underwater glide."""
        return self.length_m / max(1e-6, self.beam_m)

    def physics_leeway_slope(self, drag_coeff_ratio: float = 0.025) -> float:
        """Estimate downwind leeway slope directly from physical sail/keel geometry."""
        return min(0.085, max(0.008, drag_coeff_ratio * self.windage_ratio))
