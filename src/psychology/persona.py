"""Individual captain cognitive-trait and persona layer (Klein RPD + Kahneman-Tversky Prospect Theory).

Models commander-specific behavioral deviations as bounded Hierarchical Bayesian deltas around the
``year x flag x service_type`` doctrine prior. When a captain is unknown or undocumented, all deltas
default to zero so the engine reverts cleanly to institutional era/flag priors without hallucination.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional

from src.psychology.doctrine import DoctrinePriors


@dataclass(frozen=True)
class CaptainPersonaProfile:
    """Bounded cognitive-trait adjustments for a specific historical captain or commander.

    Attributes:
        captain_name: Historical name of the commanding officer or master.
        loss_frame_risk_seeking: [-0.5, +1.0] Prospect-Theory shift toward high-variance gambles
            (e.g. threading shallow inlet bars or reef channels) when facing imminent loss/capture.
        local_shoal_familiarity: [0.0, 1.0] Commander/pilot familiarity with local coastal bars,
            inlets, and currents (shrinks navigator belief error and unlocks inlet refuge).
        plan_continuation_bias: [-0.3, +1.0] Normalcy/optimism bias delaying course diversion or
            heaving-to along a scheduled route despite deteriorating storm indicators.
        crisis_composure: [0.5, 1.6] Multiplier on cognitive noise stability under crew exhaustion.
        tactical_beaching_affinity: [-0.5, +1.0] Willingness (or ulterior motive) to ground/beach on
            a shallow sandy inlet bar rather than fight offshore for deep sea room.
        delta_w_crew: Bounded shift on crew life-preservation utility weight.
        delta_w_plunder_cargo: Bounded shift on personal plunder / cargo retention utility weight.
        delta_w_evasion: Bounded shift on naval/customs evasion utility weight.
        delta_w_duty: Bounded shift on institutional ship/mission retention weight.
        evidence_citations: Verbatim archival depositions, court-martial notes, or NTSB findings.
    """

    captain_name: str = "Unknown Master (Era/Flag Baseline)"
    loss_frame_risk_seeking: float = 0.0
    local_shoal_familiarity: float = 0.25
    plan_continuation_bias: float = 0.0
    crisis_composure: float = 1.0
    tactical_beaching_affinity: float = 0.0
    delta_w_crew: float = 0.0
    delta_w_plunder_cargo: float = 0.0
    delta_w_evasion: float = 0.0
    delta_w_duty: float = 0.0
    evidence_citations: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def apply_to_doctrine(self, base: DoctrinePriors) -> Dict[str, float]:
        """Combine institutional era/flag baseline with bounded captain-specific trait deltas."""
        nav_aware = min(
            0.99,
            max(0.05, base.nav_current_awareness + 0.35 * max(0.0, self.local_shoal_familiarity - 0.25)),
        )
        heave_wind = max(
            16.0,
            min(34.0, base.heave_to_wind_threshold_ms + 5.5 * self.plan_continuation_bias),
        )
        beach_aversion = min(
            0.95,
            max(0.02, base.beaching_aversion - 0.45 * self.tactical_beaching_affinity - 0.15 * self.loss_frame_risk_seeking),
        )
        sched_pressure = min(1.0, max(0.0, base.schedule_pressure + 0.40 * self.plan_continuation_bias))

        w_crew = max(0.02, base.w_crew_survival + self.delta_w_crew)
        w_cargo = max(0.02, base.w_cargo_or_plunder + self.delta_w_plunder_cargo)
        w_evade = max(0.0, base.w_evasion + self.delta_w_evasion)
        w_duty = max(0.02, base.w_hull_duty + self.delta_w_duty)
        w_sum = w_crew + w_cargo + w_evade + w_duty

        return {
            "nav_current_awareness": nav_aware,
            "offshore_rescue_expectation": base.offshore_rescue_expectation,
            "crew_manpower_factor": base.crew_manpower_factor,
            "jettison_stress_threshold": base.jettison_stress_threshold,
            "heave_to_wind_threshold_ms": heave_wind,
            "beaching_aversion": beach_aversion,
            "schedule_pressure": sched_pressure,
            "base_decision_temperature": base.base_decision_temperature,
            "crisis_composure": max(0.5, min(1.6, self.crisis_composure)),
            "loss_frame_risk_seeking": max(-0.5, min(1.0, self.loss_frame_risk_seeking)),
            "local_shoal_familiarity": max(0.0, min(1.0, self.local_shoal_familiarity)),
            "plan_continuation_bias": max(-0.3, min(1.0, self.plan_continuation_bias)),
            "tactical_beaching_affinity": max(-0.5, min(1.0, self.tactical_beaching_affinity)),
            "w_crew": w_crew / w_sum,
            "w_cargo": w_cargo / w_sum,
            "w_evade": w_evade / w_sum,
            "w_duty": w_duty / w_sum,
        }


NEUTRAL_CAPTAIN_PERSONA = CaptainPersonaProfile()

# Citation-backed historical commander profiles for validation & counterfactual benchmarking
CURATED_CAPTAIN_PERSONAS: Dict[str, CaptainPersonaProfile] = {
    "blackbeard_1718": CaptainPersonaProfile(
        captain_name="Edward Teach ('Blackbeard')",
        loss_frame_risk_seeking=0.82,
        local_shoal_familiarity=0.88,
        plan_continuation_bias=-0.10,
        crisis_composure=1.25,
        tactical_beaching_affinity=0.92,
        delta_w_crew=-0.12,
        delta_w_plunder_cargo=0.32,
        delta_w_evasion=0.35,
        delta_w_duty=-0.20,
        evidence_citations=[
            "1718 trial depositions of Ignatius Pell (boatswain) and David Herriot (master of Adventure): "
            "Teach deliberately ran Queen Anne's Revenge onto Beaufort (Topsail) Inlet bar to break up his "
            "300-man company and abscond with select hands and Charleston plunder in a shallow-draft sloop.",
            "Intimate Carolina Sound & Pamlico/Ocracoke/Beaufort Inlet pilotage (1717-1718).",
        ],
    ),
    "urca_de_lima_1715": CaptainPersonaProfile(
        captain_name="Capt. Miguel de Lima y Melo / Santisteban (Urca de Lima, 1715)",
        loss_frame_risk_seeking=0.30,
        local_shoal_familiarity=0.35,
        plan_continuation_bias=0.0,
        crisis_composure=1.20,
        tactical_beaching_affinity=0.68,
        delta_w_crew=0.28,
        delta_w_plunder_cargo=-0.05,
        delta_w_evasion=0.0,
        delta_w_duty=0.05,
        evidence_citations=[
            "AGI Contratacion 5103 / 1715 survivor depositions: Urca de Lima steered into a coastal river/inlet "
            "mouth near Fort Pierce bar during the July 31, 1715 hurricane, grounding intact on sandbar rather "
            "than shattering on outer rock reefs and saving most of the crew and stores.",
        ],
    ),
    "herndon_central_america_1857": CaptainPersonaProfile(
        captain_name="Cmdr. William Lewis Herndon, USN (SS Central America, 1857)",
        loss_frame_risk_seeking=-0.15,
        local_shoal_familiarity=0.30,
        plan_continuation_bias=0.05,
        crisis_composure=1.45,
        tactical_beaching_affinity=-0.20,
        delta_w_crew=0.35,
        delta_w_plunder_cargo=0.0,
        delta_w_evasion=0.0,
        delta_w_duty=0.25,
        evidence_citations=[
            "1857 survivor testimonies (brig Marine & bark Ellen): Naval commander Herndon organized disciplined "
            "24-hour passenger bailing brigades after boiler flooding, transferred women and children into lifeboats, "
            "and kept the sidewheeler head-to-sea off the Carolina/Georgia Gulf Stream until final foundering.",
        ],
    ),
    "woolley_rhone_1867": CaptainPersonaProfile(
        captain_name="Capt. Robert F. Woolley (RMS Rhone, 1867)",
        loss_frame_risk_seeking=0.20,
        local_shoal_familiarity=0.65,
        plan_continuation_bias=0.10,
        crisis_composure=1.30,
        tactical_beaching_affinity=-0.35,
        delta_w_crew=0.25,
        delta_w_plunder_cargo=0.0,
        delta_w_evasion=0.0,
        delta_w_duty=0.25,
        evidence_citations=[
            "Royal Mail Steam Packet Co. 1867 inquiry: Capt. Woolley rode out the first eyewall at anchor in "
            "Peter Island / Great Harbour; when the 3,000-lb anchor parted during the eye lull, he steamed "
            "full-ahead for open sea room through Salt Island Passage before rear-eyewall winds drove Rhone onto Black Rock Point.",
        ],
    ),
    "davidson_el_faro_2015": CaptainPersonaProfile(
        captain_name="Capt. Michael C. Davidson (SS El Faro, 2015)",
        loss_frame_risk_seeking=0.15,
        local_shoal_familiarity=0.70,
        plan_continuation_bias=0.72,
        crisis_composure=1.10,
        tactical_beaching_affinity=-0.30,
        delta_w_crew=0.05,
        delta_w_plunder_cargo=0.05,
        delta_w_evasion=0.0,
        delta_w_duty=0.28,
        evidence_citations=[
            "NTSB Marine Accident Report MAR-17/01 (26-hour VDR bridge audio transcript): Documented plan-continuation "
            "bias along the scheduled Old Bahama Channel / Crooked Island route based on outdated weather packages "
            "and commercial schedule adherence until loss of main propulsion near Hurricane Joaquin's eyewall.",
        ],
    ),
    "bounty_walbridge_2012": CaptainPersonaProfile(
        captain_name="Capt. Robin Walbridge (HMS Bounty Replica, 2012)",
        loss_frame_risk_seeking=0.45,
        local_shoal_familiarity=0.40,
        plan_continuation_bias=0.65,
        crisis_composure=1.15,
        tactical_beaching_affinity=-0.40,
        delta_w_crew=0.05,
        delta_w_plunder_cargo=0.0,
        delta_w_evasion=0.0,
        delta_w_duty=0.25,
        evidence_citations=[
            "NTSB Marine Accident Brief MAB-14/03: Attempted to sail around Hurricane Sandy offshore for sea room "
            "rather than diverting to port, until generator and bilge-pump failure forced abandonment.",
        ],
    ),
}


def resolve_captain_persona(
    persona_key_or_name: Optional[str] = None,
    vessel_name: str = "",
    year: Optional[int] = None,
) -> CaptainPersonaProfile:
    """Resolve a curated CaptainPersonaProfile by key, captain name, or famous benchmark ship, else neutral."""
    if persona_key_or_name:
        key_norm = persona_key_or_name.strip().lower()
        if key_norm in CURATED_CAPTAIN_PERSONAS:
            return CURATED_CAPTAIN_PERSONAS[key_norm]
        for k, prof in CURATED_CAPTAIN_PERSONAS.items():
            if key_norm in prof.captain_name.lower() or key_norm in k:
                return prof

    v_low = vessel_name.lower()
    if "queen anne" in v_low or "blackbeard" in v_low:
        return CURATED_CAPTAIN_PERSONAS["blackbeard_1718"]
    if "urca de lima" in v_low and (year is None or year == 1715):
        return CURATED_CAPTAIN_PERSONAS["urca_de_lima_1715"]
    if "central america" in v_low and (year is None or year == 1857):
        return CURATED_CAPTAIN_PERSONAS["herndon_central_america_1857"]
    if "rhone" in v_low and (year is None or year == 1867):
        return CURATED_CAPTAIN_PERSONAS["woolley_rhone_1867"]
    if "el faro" in v_low and (year is None or year == 2015):
        return CURATED_CAPTAIN_PERSONAS["davidson_el_faro_2015"]
    if "bounty" in v_low and year == 2012:
        return CURATED_CAPTAIN_PERSONAS["bounty_walbridge_2012"]

    return NEUTRAL_CAPTAIN_PERSONA
