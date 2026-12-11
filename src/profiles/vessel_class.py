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
    cargo_density_class: Literal["light_buoyant", "standard_mixed", "dense_bullion_ore"] = "standard_mixed"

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
        if self.cargo_density_class not in ("light_buoyant", "standard_mixed", "dense_bullion_ore"):
            raise ValueError(
                f"cargo_density_class must be 'light_buoyant', 'standard_mixed', or 'dense_bullion_ore', "
                f"got {self.cargo_density_class!r}"
            )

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

    def effective_draft_at_flooding(self, flooding_fraction: float) -> float:
        """Return hull keel draft (m) as progressive water ingress increases hull sinkage."""
        f = min(1.0, max(0.0, float(flooding_fraction)))
        return self.draft_meters * (1.0 + 0.42 * f)

    def effective_freeboard_at_flooding(self, flooding_fraction: float) -> float:
        """Return remaining reserve freeboard (m) as hull compartments flood."""
        f = min(1.0, max(0.0, float(flooding_fraction)))
        return self.freeboard_meters * max(0.15, 1.0 - 0.78 * f)

    def dynamic_windage_scale(
        self,
        flooding_fraction: float = 0.0,
        mast_remaining_fraction: float = 1.0,
    ) -> float:
        """Return dimensionless leeway multiplier as flooding reduces freeboard or dismasting sheds rig area.

        Equals 1.0 for an intact hull (flooding_fraction=0, mast_remaining_fraction=1). As a disabled
        ship swamps or loses masts, A_above shrinks while A_below grows, shifting drift balance from
        wind leeway toward ocean current and wave transport.
        """
        f = min(1.0, max(0.0, float(flooding_fraction)))
        m = min(1.0, max(0.15, float(mast_remaining_fraction)))
        if f <= 1e-6 and m >= 0.9999:
            return 1.0
        fb_eff = self.effective_freeboard_at_flooding(f)
        dr_eff = self.effective_draft_at_flooding(f)
        a_above_t = self.length_m * (fb_eff + self.superstructure_or_rig_height_m * self.rig_solidity * m)
        lateral_block = 0.92 if self.is_modern else 0.78
        a_below_t = max(1e-6, self.length_m * dr_eff * lateral_block)
        rw_t = math.sqrt(max(0.02, a_above_t) / a_below_t)
        base_rw = max(1e-6, self.windage_ratio)
        return min(1.15, max(0.28, rw_t / base_rw))

    def effective_terminal_descent_rate(
        self,
        hull_section: Literal["intact", "heavy_stern", "bow_section"] = "intact",
    ) -> float:
        """Return terminal vertical sinking speed (m/s) adjusted for cargo density and hull breakup."""
        if self.cargo_density_class == "dense_bullion_ore":
            cargo_mult = 1.25
        elif self.cargo_density_class == "light_buoyant":
            cargo_mult = 0.74
        else:
            cargo_mult = 1.00

        if hull_section == "heavy_stern":
            sec_mult = 1.20
        elif hull_section == "bow_section":
            sec_mult = 0.86
        else:
            sec_mult = 1.00
        return max(0.25, self.terminal_descent_rate_m_s * cargo_mult * sec_mult)
