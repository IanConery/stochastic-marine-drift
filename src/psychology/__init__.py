"""Experimental human & captain decision-making sub-package for Stochastic Marine Drift.

Couples Klein's Recognition-Primed Decision (RPD) framing, Kahneman-Tversky Prospect Theory,
``year x flag x service_type`` maritime doctrine priors, navigator dead-reckoning belief state
('phantom position'), and physical crew stamina decay into Lagrangian shipwreck drift search.

Supports three execution modes:
  - ``off``     : Pure physical ocean/atmosphere/bathymetry/hull-damage baseline.
  - ``on``      : Active crew & captain psychology engine.
  - ``compare`` : Two-pass counterfactual execution with Common Random Numbers (matched seeds).
"""

from src.psychology.belief import NavigatorBeliefState, step_navigator_belief
from src.psychology.doctrine import (
    DoctrinePriors,
    FlagCode,
    ServiceType,
    infer_flag_and_service_from_name,
    is_roadstead_friendly,
    resolve_flag_and_era_doctrine,
)
from src.psychology.fatigue import (
    CrewFatigueState,
    decision_temperature,
    manual_pump_flooding_multiplier,
    step_crew_fatigue,
)
from src.psychology.persona import (
    CURATED_CAPTAIN_PERSONAS,
    NEUTRAL_CAPTAIN_PERSONA,
    CaptainPersonaProfile,
    resolve_captain_persona,
)
from src.psychology.policy import (
    CaptainAction,
    CaptainPsychologyEngine,
    CrewPsychologyConfig,
    ParticlePsychState,
)

__all__ = [
    "CURATED_CAPTAIN_PERSONAS",
    "CaptainAction",
    "CaptainPersonaProfile",
    "CaptainPsychologyEngine",
    "CrewFatigueState",
    "CrewPsychologyConfig",
    "DoctrinePriors",
    "FlagCode",
    "NEUTRAL_CAPTAIN_PERSONA",
    "NavigatorBeliefState",
    "ParticlePsychState",
    "ServiceType",
    "decision_temperature",
    "infer_flag_and_service_from_name",
    "is_roadstead_friendly",
    "manual_pump_flooding_multiplier",
    "resolve_captain_persona",
    "resolve_flag_and_era_doctrine",
    "step_crew_fatigue",
    "step_navigator_belief",
]
