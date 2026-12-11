"""Standard calibrated vessel profiles and hierarchical archetype factories."""

from dataclasses import replace
from typing import Dict, Literal
import math

from src.profiles.vessel_class import MacroArchetype, RigType, VesselProfile

# -------------------------------------------------------------------------
# Macro-Archetype Baseline Profiles (Collapse micro-classes into physical clusters)
# -------------------------------------------------------------------------

ARCHETYPE_1_MAST_FORE_AFT = VesselProfile(
    class_name="archetype_1_mast_fore_aft",
    is_modern=False,
    hull_material="wood",
    mast_count=1,
    rig_type=RigType.FORE_AND_AFT,
    macro_archetype=MacroArchetype.ONE_MAST_FORE_AFT,
    draft_meters=2.2,
    freeboard_meters=1.3,
    downwind_leeway_slope=0.024,
    downwind_leeway_offset=0.02,
    crosswind_divergence_deg=26.0,
    crosswind_leeway_slope=0.012,
    crosswind_leeway_offset=0.01,
    jibe_probability_per_hour=0.15,
    ballast_ratio=0.20,
    terminal_descent_rate_m_s=0.70,
    glide_ratio=0.14,
    structural_fatigue_rate=0.80,
    length_m=18.0,
    beam_m=5.5,
    displacement_tonnes=60.0,
    superstructure_or_rig_height_m=12.0,
    rig_solidity=0.06,
)

ARCHETYPE_2_MAST_FORE_AFT = VesselProfile(
    class_name="archetype_2_mast_fore_aft",
    is_modern=False,
    hull_material="wood",
    mast_count=2,
    rig_type=RigType.FORE_AND_AFT,
    macro_archetype=MacroArchetype.TWO_MAST_FORE_AFT,
    draft_meters=3.2,
    freeboard_meters=1.9,
    downwind_leeway_slope=0.028,
    downwind_leeway_offset=0.03,
    crosswind_divergence_deg=20.0,
    crosswind_leeway_slope=0.009,
    crosswind_leeway_offset=0.01,
    jibe_probability_per_hour=0.08,
    ballast_ratio=0.25,
    terminal_descent_rate_m_s=0.65,
    glide_ratio=0.12,
    structural_fatigue_rate=0.85,
    length_m=26.0,
    beam_m=7.0,
    displacement_tonnes=140.0,
    superstructure_or_rig_height_m=16.0,
    rig_solidity=0.09,
)

ARCHETYPE_2_MAST_SQUARE = VesselProfile(
    class_name="archetype_2_mast_square",
    is_modern=False,
    hull_material="wood",
    mast_count=2,
    rig_type=RigType.SQUARE,
    macro_archetype=MacroArchetype.TWO_MAST_SQUARE,
    draft_meters=3.6,
    freeboard_meters=2.3,
    downwind_leeway_slope=0.035,
    downwind_leeway_offset=0.03,
    crosswind_divergence_deg=6.0,
    crosswind_leeway_slope=0.004,
    crosswind_leeway_offset=0.0,
    jibe_probability_per_hour=0.04,
    ballast_ratio=0.28,
    terminal_descent_rate_m_s=0.62,
    glide_ratio=0.08,
    structural_fatigue_rate=0.95,
    length_m=30.0,
    beam_m=8.2,
    displacement_tonnes=220.0,
    superstructure_or_rig_height_m=21.0,
    rig_solidity=0.16,
)

ARCHETYPE_3_MAST_SQUARE = VesselProfile(
    class_name="archetype_3_mast_square",
    is_modern=False,
    hull_material="wood",
    mast_count=3,
    rig_type=RigType.SQUARE,
    macro_archetype=MacroArchetype.THREE_MAST_SQUARE,
    draft_meters=5.0,
    freeboard_meters=3.2,
    downwind_leeway_slope=0.040,
    downwind_leeway_offset=0.05,
    crosswind_divergence_deg=2.0,
    crosswind_leeway_slope=0.001,
    crosswind_leeway_offset=0.0,
    jibe_probability_per_hour=0.02,
    ballast_ratio=0.33,
    terminal_descent_rate_m_s=0.58,
    glide_ratio=0.06,
    structural_fatigue_rate=1.10,
    length_m=40.0,
    beam_m=11.0,
    displacement_tonnes=650.0,
    superstructure_or_rig_height_m=27.0,
    rig_solidity=0.25,
)

ARCHETYPE_MODERN_UNMASTED = VesselProfile(
    class_name="archetype_modern_unmasted",
    is_modern=True,
    hull_material="steel",
    mast_count=0,
    rig_type=RigType.UNMASTED_POWER,
    macro_archetype=MacroArchetype.MODERN_UNMASTED,
    draft_meters=11.5,
    freeboard_meters=6.5,
    downwind_leeway_slope=0.023,
    downwind_leeway_offset=0.0,
    crosswind_divergence_deg=10.0,
    crosswind_leeway_slope=0.005,
    crosswind_leeway_offset=0.0,
    jibe_probability_per_hour=0.02,
    ballast_ratio=0.15,
    terminal_descent_rate_m_s=3.60,
    glide_ratio=1.15,
    structural_fatigue_rate=0.40,
    length_m=210.0,
    beam_m=30.0,
    displacement_tonnes=35000.0,
    superstructure_or_rig_height_m=12.0,
    rig_solidity=0.25,
)

# -------------------------------------------------------------------------
# Calibrated Specific Historical Ship Presets
# -------------------------------------------------------------------------

SPANISH_GALLEON_1620 = VesselProfile(
    class_name="spanish_galleon",
    is_modern=False,
    hull_material="wood",
    mast_count=3,
    rig_type=RigType.SQUARE,
    macro_archetype=MacroArchetype.THREE_MAST_SQUARE,
    draft_meters=4.8,
    freeboard_meters=3.5,
    downwind_leeway_slope=0.042,
    downwind_leeway_offset=0.05,
    crosswind_divergence_deg=0.0,
    crosswind_leeway_slope=0.0,
    crosswind_leeway_offset=0.0,
    jibe_probability_per_hour=0.01,
    ballast_ratio=0.35,
    terminal_descent_rate_m_s=0.55,
    glide_ratio=0.05,
    structural_fatigue_rate=1.20,
    length_m=34.0,
    beam_m=10.5,
    displacement_tonnes=550.0,
    superstructure_or_rig_height_m=26.0,
    rig_solidity=0.28,
)

BERMUDA_SLOOP_1710 = VesselProfile(
    class_name="bermuda_sloop",
    is_modern=False,
    hull_material="wood",
    mast_count=1,
    rig_type=RigType.FORE_AND_AFT,
    macro_archetype=MacroArchetype.ONE_MAST_FORE_AFT,
    draft_meters=2.6,
    freeboard_meters=1.4,
    downwind_leeway_slope=0.025,
    downwind_leeway_offset=0.02,
    crosswind_divergence_deg=28.0,
    crosswind_leeway_slope=0.012,
    crosswind_leeway_offset=0.01,
    jibe_probability_per_hour=0.15,
    ballast_ratio=0.20,
    terminal_descent_rate_m_s=0.70,
    glide_ratio=0.15,
    structural_fatigue_rate=0.80,
    length_m=20.0,
    beam_m=6.0,
    displacement_tonnes=85.0,
    superstructure_or_rig_height_m=14.0,
    rig_solidity=0.06,
)

DUTCH_FLUYT_1680 = VesselProfile(
    class_name="dutch_fluyt",
    is_modern=False,
    hull_material="wood",
    mast_count=3,
    rig_type=RigType.SQUARE,
    macro_archetype=MacroArchetype.THREE_MAST_SQUARE,
    draft_meters=3.8,
    freeboard_meters=2.8,
    downwind_leeway_slope=0.039,
    downwind_leeway_offset=0.04,
    crosswind_divergence_deg=5.0,
    crosswind_leeway_slope=0.003,
    crosswind_leeway_offset=0.0,
    jibe_probability_per_hour=0.03,
    ballast_ratio=0.28,
    terminal_descent_rate_m_s=0.60,
    glide_ratio=0.08,
    structural_fatigue_rate=1.00,
    length_m=35.0,
    beam_m=8.5,
    displacement_tonnes=380.0,
    superstructure_or_rig_height_m=22.0,
    rig_solidity=0.20,
)

HISTORICAL_FRIGATE_1750 = VesselProfile(
    class_name="historical_frigate",
    is_modern=False,
    hull_material="wood",
    mast_count=3,
    rig_type=RigType.SQUARE,
    macro_archetype=MacroArchetype.THREE_MAST_SQUARE,
    draft_meters=5.2,
    freeboard_meters=2.6,
    downwind_leeway_slope=0.035,
    downwind_leeway_offset=0.03,
    crosswind_divergence_deg=8.0,
    crosswind_leeway_slope=0.005,
    crosswind_leeway_offset=0.0,
    jibe_probability_per_hour=0.04,
    ballast_ratio=0.30,
    terminal_descent_rate_m_s=0.65,
    glide_ratio=0.10,
    structural_fatigue_rate=0.90,
    length_m=42.0,
    beam_m=11.0,
    displacement_tonnes=800.0,
    superstructure_or_rig_height_m=28.0,
    rig_solidity=0.20,
)

MODERN_CONTAINER_2015 = VesselProfile(
    class_name="modern_container_ship",
    is_modern=True,
    hull_material="steel",
    mast_count=0,
    rig_type=RigType.UNMASTED_POWER,
    macro_archetype=MacroArchetype.MODERN_UNMASTED,
    draft_meters=12.0,
    freeboard_meters=8.0,
    downwind_leeway_slope=0.026,
    downwind_leeway_offset=0.0,
    crosswind_divergence_deg=12.0,
    crosswind_leeway_slope=0.006,
    crosswind_leeway_offset=0.0,
    jibe_probability_per_hour=0.02,
    ballast_ratio=0.15,
    terminal_descent_rate_m_s=3.80,
    glide_ratio=1.20,
    structural_fatigue_rate=0.40,
    length_m=240.0,
    beam_m=32.0,
    displacement_tonnes=45000.0,
    superstructure_or_rig_height_m=16.0,
    rig_solidity=0.28,
)

PRESETS: Dict[str, VesselProfile] = {
    # Named historical presets
    "spanish_galleon": SPANISH_GALLEON_1620,
    "bermuda_sloop": BERMUDA_SLOOP_1710,
    "dutch_fluyt": DUTCH_FLUYT_1680,
    "historical_frigate": HISTORICAL_FRIGATE_1750,
    "modern_container": MODERN_CONTAINER_2015,
    # Macro-archetypes
    "archetype_1_mast_fore_aft": ARCHETYPE_1_MAST_FORE_AFT,
    "archetype_2_mast_fore_aft": ARCHETYPE_2_MAST_FORE_AFT,
    "archetype_2_mast_square": ARCHETYPE_2_MAST_SQUARE,
    "archetype_3_mast_square": ARCHETYPE_3_MAST_SQUARE,
    "archetype_modern_unmasted": ARCHETYPE_MODERN_UNMASTED,
}


def get_vessel_profile(preset_name: str) -> VesselProfile:
    """Retrieve a calibrated vessel profile by preset identifier."""
    if preset_name not in PRESETS:
        valid_keys = list(PRESETS.keys())
        raise KeyError(f"Unknown preset '{preset_name}'. Valid options: {valid_keys}")
    return PRESETS[preset_name]


def profile_from_masts_and_rig(
    mast_count: int,
    rig_type: RigType | str = RigType.SQUARE,
    is_modern: bool = False,
    tonnage: float | None = None,
    class_name: str | None = None,
) -> VesselProfile:
    """Derive physics parameters based on mast count and sail plan orientation.

    This function collapses messy archival descriptions into robust physical macro-archetypes,
    eliminating N=1 data sparsity for rare ship classes while scaling draft and leeway
    continuously if displacement tonnage is known.

    Args:
        mast_count: Number of masts (0 for modern powered vessels).
        rig_type: 'square' or 'fore_and_aft' or RigType enum.
        is_modern: True for steel/powered vessels.
        tonnage: Estimated displacement or burden in tons (optional for dimensional scaling).
        class_name: Optional custom label (e.g. 'armed_snow').

    Returns:
        Calibrated VesselProfile instance.
    """
    if isinstance(rig_type, str):
        rig_type = RigType(rig_type.lower())

    if is_modern or mast_count == 0 or rig_type == RigType.UNMASTED_POWER:
        base = ARCHETYPE_MODERN_UNMASTED
        derived_name = class_name or "modern_unmasted"
        ref_tonnage = 35000.0
    elif mast_count == 1:
        base = ARCHETYPE_1_MAST_FORE_AFT
        derived_name = class_name or "1_mast_fore_aft"
        ref_tonnage = 60.0
    elif mast_count == 2:
        if rig_type == RigType.FORE_AND_AFT:
            base = ARCHETYPE_2_MAST_FORE_AFT
            derived_name = class_name or "2_mast_fore_aft"
            ref_tonnage = 140.0
        else:
            base = ARCHETYPE_2_MAST_SQUARE
            derived_name = class_name or "2_mast_square"
            ref_tonnage = 220.0
    else:  # mast_count >= 3
        base = ARCHETYPE_3_MAST_SQUARE
        derived_name = class_name or f"{mast_count}_mast_square"
        ref_tonnage = 650.0

    # If tonnage is provided, apply continuous volumetric scaling (L, B, Draft ~ Tonnage^(1/3))
    draft = base.draft_meters
    freeboard = base.freeboard_meters
    downwind_slope = base.downwind_leeway_slope
    length_m = base.length_m
    beam_m = base.beam_m
    super_h = base.superstructure_or_rig_height_m
    disp_t = float(tonnage) if (tonnage is not None and tonnage > 0) else base.displacement_tonnes
    descent_rate = base.terminal_descent_rate_m_s
    glide = base.glide_ratio
    fatigue = base.structural_fatigue_rate

    if tonnage is not None and tonnage > 0:
        scale_factor = (tonnage / ref_tonnage) ** (1.0 / 3.0)
        # Constrain scaling to realistic physical limits [0.5, 1.8]
        scale_factor = max(0.5, min(1.8, scale_factor))
        draft = round(base.draft_meters * scale_factor, 2)
        freeboard = round(base.freeboard_meters * (scale_factor ** 0.8), 2)
        length_m = round(base.length_m * scale_factor, 1)
        beam_m = round(base.beam_m * scale_factor, 1)
        super_h = round(base.superstructure_or_rig_height_m * (scale_factor ** 0.7), 1)
        # Heavier/larger hulls have faster terminal descent and slightly lower leeway slope
        downwind_slope = round(max(0.010, min(0.080, base.downwind_leeway_slope / (scale_factor ** 0.2))), 4)
        descent_rate = round(max(0.35, min(6.0, base.terminal_descent_rate_m_s * (scale_factor ** 0.35))), 2)
        glide = round(max(0.02, min(1.5, base.glide_ratio * (scale_factor ** 0.25))), 3)
        fatigue = round(max(0.25, min(1.8, base.structural_fatigue_rate / (scale_factor ** 0.15))), 3)

    resolved_mast = 0 if base.is_modern else mast_count
    resolved_rig = RigType.UNMASTED_POWER if base.is_modern else rig_type

    return VesselProfile(
        class_name=derived_name,
        is_modern=base.is_modern,
        hull_material=base.hull_material,
        mast_count=resolved_mast,
        rig_type=resolved_rig,
        macro_archetype=base.macro_archetype,
        draft_meters=draft,
        freeboard_meters=freeboard,
        downwind_leeway_slope=downwind_slope,
        downwind_leeway_offset=base.downwind_leeway_offset,
        crosswind_divergence_deg=base.crosswind_divergence_deg,
        crosswind_leeway_slope=base.crosswind_leeway_slope,
        crosswind_leeway_offset=base.crosswind_leeway_offset,
        jibe_probability_per_hour=base.jibe_probability_per_hour,
        ballast_ratio=base.ballast_ratio,
        terminal_descent_rate_m_s=descent_rate,
        glide_ratio=glide,
        structural_fatigue_rate=fatigue,
        length_m=length_m,
        beam_m=beam_m,
        displacement_tonnes=disp_t,
        superstructure_or_rig_height_m=super_h,
        rig_solidity=base.rig_solidity,
    )


def profile_from_physical_dimensions(
    class_name: str,
    length_m: float,
    beam_m: float,
    draft_m: float,
    freeboard_m: float,
    displacement_tonnes: float,
    superstructure_or_rig_height_m: float = 8.0,
    rig_solidity: float = 0.45,
    hull_material: Literal["wood", "iron", "steel"] = "steel",
    is_modern: bool = True,
    mast_count: int = 0,
    rig_type: RigType = RigType.UNMASTED_POWER,
    k_windage: float = 0.025,
    cargo_density_class: Literal["light_buoyant", "standard_mixed", "dense_bullion_ore"] = "standard_mixed",
) -> VesselProfile:
    """Construct a VesselProfile directly from universal physical dimensions and weight.

    Derives downwind leeway slope from the dimensionless wind-catcher / keel ratio
    sqrt(A_above / A_below), terminal descent velocity from hull density/weight scaling,
    and hydrodynamic glide from hull slenderness (L/B). Works seamlessly across both
    20th-century steel ships and 16th-19th century sailing vessels.
    """
    a_above = length_m * (freeboard_m + superstructure_or_rig_height_m * rig_solidity)
    lateral_block = 0.92 if is_modern else 0.78
    a_below = max(1.0, length_m * draft_m * lateral_block)
    windage_ratio = math.sqrt(a_above / a_below)
    dwl_slope = round(min(0.085, max(0.010, k_windage * windage_ratio)), 4)

    slenderness = length_m / max(1.0, beam_m)
    cwl_div = round(min(28.0, max(4.0, 2.2 * slenderness)), 1) if rig_type != RigType.SQUARE else 4.0
    cwl_slope = round(dwl_slope * math.tan(math.radians(cwl_div)) * 0.65, 4)

    # Terminal descent rate scales with excess density (steel/iron sink faster than wooden hulls)
    # and square root of linear hull scale (~ displacement^(1/6))
    mat_factor = 1.0 if hull_material == "steel" else (0.90 if hull_material == "iron" else 0.30)
    w_term = round(min(5.5, max(0.45, 0.72 * mat_factor * (displacement_tonnes ** (1.0 / 6.0)))), 2)
    glide = round(min(1.3, max(0.04, (0.14 if is_modern else 0.025) * slenderness)), 3)
    fatigue = round(0.45 if hull_material == "steel" else (0.65 if hull_material == "iron" else 1.0), 2)

    if is_modern or mast_count == 0:
        macro = MacroArchetype.MODERN_UNMASTED
    elif mast_count == 1:
        macro = MacroArchetype.ONE_MAST_FORE_AFT
    elif mast_count == 2:
        macro = MacroArchetype.TWO_MAST_FORE_AFT if rig_type == RigType.FORE_AND_AFT else MacroArchetype.TWO_MAST_SQUARE
    else:
        macro = MacroArchetype.THREE_MAST_SQUARE

    return VesselProfile(
        class_name=class_name,
        is_modern=is_modern,
        hull_material=hull_material,
        mast_count=0 if is_modern else mast_count,
        rig_type=RigType.UNMASTED_POWER if is_modern else rig_type,
        macro_archetype=macro,
        draft_meters=draft_m,
        freeboard_meters=freeboard_m,
        downwind_leeway_slope=dwl_slope,
        downwind_leeway_offset=0.0 if is_modern else 0.03,
        crosswind_divergence_deg=cwl_div,
        crosswind_leeway_slope=cwl_slope,
        crosswind_leeway_offset=0.0,
        jibe_probability_per_hour=0.02 if is_modern else (0.12 if rig_type == RigType.FORE_AND_AFT else 0.03),
        ballast_ratio=0.18 if is_modern else 0.30,
        terminal_descent_rate_m_s=w_term,
        glide_ratio=glide,
        structural_fatigue_rate=fatigue,
        length_m=length_m,
        beam_m=beam_m,
        displacement_tonnes=displacement_tonnes,
        superstructure_or_rig_height_m=superstructure_or_rig_height_m,
        rig_solidity=rig_solidity,
        cargo_density_class=cargo_density_class,
    )


# -------------------------------------------------------------------------
# Historical Steamer / Collier / Debris Profiles
# -------------------------------------------------------------------------

STEAM_SIDEWHEELER_1857 = profile_from_masts_and_rig(
    mast_count=2,
    rig_type=RigType.SQUARE,
    is_modern=False,
    tonnage=2283.0,
    class_name="steam_sidewheeler_1857",
)

IRON_MAIL_STEAMER_1867 = profile_from_masts_and_rig(
    mast_count=0,
    rig_type=RigType.UNMASTED_POWER,
    is_modern=True,
    tonnage=2738.0,
    class_name="iron_mail_steamer_1867",
)

SPANISH_PASSENGER_STEAMER_1919 = profile_from_masts_and_rig(
    mast_count=0,
    rig_type=RigType.UNMASTED_POWER,
    is_modern=True,
    tonnage=5099.0,
    class_name="passenger_steamer_1919",
)

USN_COLLIER_1918 = replace(
    profile_from_masts_and_rig(
        mast_count=0,
        rig_type=RigType.UNMASTED_POWER,
        is_modern=True,
        tonnage=19360.0,
        class_name="proteus_class_collier_1918",
    ),
    cargo_density_class="dense_bullion_ore",
)

T2_SULPHUR_TANKER_1963 = replace(
    profile_from_masts_and_rig(
        mast_count=0,
        rig_type=RigType.UNMASTED_POWER,
        is_modern=True,
        tonnage=16300.0,
        class_name="t2_molten_sulphur_tanker_1963",
    ),
    cargo_density_class="dense_bullion_ore",
)

FLOATING_DEBRIS_PROFILE = replace(
    profile_from_masts_and_rig(
        mast_count=1,
        rig_type=RigType.FORE_AND_AFT,
        is_modern=False,
        tonnage=15.0,
        class_name="surface_debris_lifeboat",
    ),
    cargo_density_class="light_buoyant",
)

PRESETS.update(
    {
        "steam_sidewheeler_1857": STEAM_SIDEWHEELER_1857,
        "iron_mail_steamer_1867": IRON_MAIL_STEAMER_1867,
        "passenger_steamer_1919": SPANISH_PASSENGER_STEAMER_1919,
        "usn_collier_1918": USN_COLLIER_1918,
        "t2_sulphur_tanker_1963": T2_SULPHUR_TANKER_1963,
        "floating_debris": FLOATING_DEBRIS_PROFILE,
    }
)
