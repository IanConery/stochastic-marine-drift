"""Bounded-rational & Recognition-Primed Decision (RPD) captaincy policy engine.

Evaluates discrete crisis actions over the navigator's perceived geography, hull flooding/damage,
crew stamina, institutional ``year x flag x service`` doctrine, and optional ``CaptainPersonaProfile``.
Uses an isolated RNG stream (``psych_rng``) so enabling psychology preserves Common Random Numbers
(identical initial LKP draws, wind gusts, and ocean eddies) relative to pure-physics ``off`` passes.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import math
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

from src.modules.roadstead_network import RoadsteadNode, get_shelter_roadsteads
from src.profiles.vessel_class import RigType, VesselProfile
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
    NEUTRAL_CAPTAIN_PERSONA,
    CaptainPersonaProfile,
    resolve_captain_persona,
)
from src.utils.geo import haversine_bearing_deg, haversine_distance_m, meters_to_lat_lon_offsets


class CaptainAction(str, Enum):
    """Discrete crisis seamanship actions available while steerage or ground tackle remains."""

    PLAN_CONTINUATION = "plan_continuation"
    FIGHT_FOR_SEA_ROOM = "fight_for_sea_room"
    RUN_FOR_SHELTER = "run_for_shelter"
    INTENTIONAL_BEACHING = "intentional_beaching"
    HEAVE_TO_CONSERVATIVE = "heave_to_conservative"
    CLUB_HAUL_ANCHOR_STAND = "club_haul_anchor_stand"
    JETTISON_AND_SURVIVE = "jettison_and_survive"
    LAUNCH_BOATS_ABANDON = "launch_boats_abandon"


@dataclass
class ParticlePsychState:
    """Per-particle psychological, belief, and decision trace."""

    fatigue: CrewFatigueState = field(default_factory=CrewFatigueState)
    belief: NavigatorBeliefState = field(default_factory=NavigatorBeliefState)
    current_action: CaptainAction = CaptainAction.FIGHT_FOR_SEA_ROOM
    last_decision_hour: float = -999.0
    jettison_executed: bool = False
    intentional_beaching_committed: bool = False
    action_counts: Dict[str, int] = field(default_factory=dict)
    cached_coast_info: Optional[Dict[str, Any]] = None
    cached_shelter_dir: Optional[Tuple[float, float]] = None


@dataclass(frozen=True)
class CrewPsychologyConfig:
    """Complete configuration for experimental human & captain decision modeling."""

    mode: LiteralMode = "off"  # type: ignore[valid-type]
    year: int = 1715
    flag: FlagCode = "unknown"
    service_type: Optional[ServiceType] = None
    persona: CaptainPersonaProfile = NEUTRAL_CAPTAIN_PERSONA
    decision_interval_hours: float = 0.50
    helm_survival_prior: float = 0.65  # mixture weight p_helm in 'compare' bimodal posterior

    @classmethod
    def build(
        cls,
        mode: str = "off",
        year: int = 1715,
        vessel_name: str = "",
        description: str = "",
        flag: Optional[str] = None,
        service_type: Optional[str] = None,
        captain_persona: Optional[CaptainPersonaProfile | str] = None,
        helm_survival_prior: float = 0.65,
    ) -> "CrewPsychologyConfig":
        norm_mode = str(mode or "off").strip().lower()
        if norm_mode not in ("off", "on", "compare"):
            raise ValueError(f"crew_psychology mode must be 'off', 'on', or 'compare', got {mode!r}")

        inf_flag, inf_svc = infer_flag_and_service_from_name(vessel_name, year, description)
        use_flag: FlagCode = flag if flag in (  # type: ignore[assignment]
            "spanish",
            "british",
            "french",
            "dutch",
            "us",
            "pirate_privateer",
            "merchant_flag_of_convenience",
            "unknown",
        ) else inf_flag
        use_svc: ServiceType = service_type if service_type in (  # type: ignore[assignment]
            "treasure_convoy",
            "naval_warship",
            "merchant_freighter",
            "passenger_liner",
            "privateer_smuggler",
            "training_ship",
        ) else inf_svc

        if isinstance(captain_persona, CaptainPersonaProfile):
            pers = captain_persona
        else:
            pers = resolve_captain_persona(captain_persona, vessel_name=vessel_name, year=year)

        return cls(
            mode=norm_mode,  # type: ignore[arg-type]
            year=int(year),
            flag=use_flag,
            service_type=use_svc,
            persona=pers,
            helm_survival_prior=max(0.05, min(0.95, float(helm_survival_prior))),
        )


LiteralMode = str


class CaptainPsychologyEngine:
    """Stateful bounded-rational decision engine coupled to ForwardDriftSimulator particles."""

    def __init__(
        self,
        config: CrewPsychologyConfig,
        profile: VesselProfile,
        rng_seed: Optional[int] = 42,
    ) -> None:
        self.config = config
        self.profile = profile
        self.doctrine: DoctrinePriors = resolve_flag_and_era_doctrine(
            year=config.year,
            flag=config.flag,
            service_type=config.service_type,
        )
        self.params: Dict[str, float] = config.persona.apply_to_doctrine(self.doctrine)
        # Isolated RNG stream guarantees Common Random Numbers parity with 'off' mode
        base_seed = 42 if rng_seed is None else int(rng_seed)
        self.psych_rng = np.random.default_rng(base_seed + 7919)
        self._states: Dict[int, ParticlePsychState] = {}
        self._friendly_nodes: List[RoadsteadNode] = [
            n
            for n in get_shelter_roadsteads()
            if is_roadstead_friendly(n.node_id, config.year, self.doctrine.flag, self.doctrine.service_type)
        ]

    def state_for(self, particle_id: int) -> ParticlePsychState:
        st = self._states.get(particle_id)
        if st is None:
            st = ParticlePsychState()
            self._states[particle_id] = st
        return st

    def _find_best_friendly_shelter(
        self,
        perc_lat: float,
        perc_lon: float,
        u_wind: float,
        v_wind: float,
        depth_sampler: Optional[Callable[[float, float], float]],
    ) -> Tuple[float, Optional[Tuple[float, float]]]:
        """Score reachable friendly roadsteads from the navigator's perceived chart position."""
        wspd = math.hypot(u_wind, v_wind)
        if wspd < 1.0:
            downwind_brg = 270.0
        else:
            downwind_brg = (math.degrees(math.atan2(u_wind, v_wind)) + 360.0) % 360.0

        if self.profile.rig_type == RigType.UNMASTED_POWER or self.profile.is_modern:
            max_ang = 130.0
        elif self.profile.rig_type == RigType.FORE_AND_AFT:
            max_ang = 108.0
        else:
            max_ang = 88.0

        best_score = 0.0
        best_dir: Optional[Tuple[float, float]] = None
        for node in self._friendly_nodes:
            if abs(node.latitude - perc_lat) > 0.95 or abs(node.longitude - perc_lon) > 1.0:
                continue
            dist_km = haversine_distance_m(perc_lat, perc_lon, node.latitude, node.longitude) / 1000.0
            if dist_km < 2.5 or dist_km > 88.0:
                continue
            brg = haversine_bearing_deg(perc_lat, perc_lon, node.latitude, node.longitude)
            ang_diff = abs(((brg - downwind_brg + 180.0) % 360.0) - 180.0)
            if ang_diff > max_ang:
                continue
            if depth_sampler is not None:
                mid_la = 0.5 * (perc_lat + node.latitude)
                mid_lo = 0.5 * (perc_lon + node.longitude)
                if float(depth_sampler(mid_la, mid_lo)) <= 1.15 * self.profile.draft_meters:
                    continue
            prox = 1.0 - (dist_km / 92.0)
            ang_w = math.cos(math.radians(0.5 * ang_diff))
            qual = 1.15 if node.holding_quality == "excellent" else 1.0
            sc = prox * ang_w * qual
            if sc > best_score:
                best_score = sc
                rad = math.radians(brg)
                best_dir = (math.sin(rad), math.cos(rad))
        return best_score, best_dir

    def _probe_coastal_geometry(
        self,
        lat: float,
        lon: float,
        u_wind: float,
        v_wind: float,
        depth_sampler: Optional[Callable[[float, float], float]],
    ) -> Dict[str, Any]:
        """Probe downwind and crosswind bathymetry to detect lee shores and gentle sandy beaching bars."""
        info: Dict[str, Any] = {
            "local_depth_m": 80.0,
            "lee_shore_imminent": False,
            "gentle_sandy_bar_bearing_rad": None,
            "claw_off_unit": (0.0, 0.0),
        }
        if depth_sampler is None:
            return info

        wspd = max(1e-3, math.hypot(u_wind, v_wind))
        ux_dw, uy_dw = u_wind / wspd, v_wind / wspd
        local_d = float(depth_sampler(lat, lon))
        info["local_depth_m"] = local_d

        probe_m = 6500.0
        dlat_dw, dlon_dw = meters_to_lat_lon_offsets(ux_dw * probe_m, uy_dw * probe_m, lat)
        dw_d = float(depth_sampler(lat + dlat_dw, lon + dlon_dw))

        shoal_thresh = max(6.5, 2.4 * self.profile.draft_meters)
        if local_d > self.profile.draft_meters and dw_d < shoal_thresh and dw_d < 0.82 * local_d:
            info["lee_shore_imminent"] = True
            lx, ly = -uy_dw, ux_dw
            rx, ry = uy_dw, -ux_dw
            dlat_l, dlon_l = meters_to_lat_lon_offsets(lx * probe_m, ly * probe_m, lat)
            dlat_r, dlon_r = meters_to_lat_lon_offsets(rx * probe_m, ry * probe_m, lat)
            d_left = float(depth_sampler(lat + dlat_l, lon + dlon_l))
            d_right = float(depth_sampler(lat + dlat_r, lon + dlon_r))
            cx, cy = (lx, ly) if d_left >= d_right else (rx, ry)

            claw_deg = (
                18.0
                if (self.profile.rig_type == RigType.UNMASTED_POWER or self.profile.is_modern)
                else (14.0 if self.profile.rig_type == RigType.FORE_AND_AFT else 4.5)
            )
            crad = math.radians(claw_deg)
            info["claw_off_unit"] = (
                cx * math.cos(crad) - ux_dw * math.sin(crad),
                cy * math.cos(crad) - uy_dw * math.sin(crad),
            )

        # Check 5 downwind/broad-reach bearings for a gradual sandy bar / barrier beach / inlet shelf
        if local_d <= 55.0 and local_d > self.profile.draft_meters:
            best_bar_score = -1.0
            best_bar_rad: Optional[float] = None
            downwind_rad = math.atan2(ux_dw, uy_dw)
            for offset_deg in (-60.0, -30.0, 0.0, 30.0, 60.0):
                cand_rad = downwind_rad + math.radians(offset_deg)
                bx, by = math.sin(cand_rad), math.cos(cand_rad)
                d1_la, d1_lo = meters_to_lat_lon_offsets(bx * 3500.0, by * 3500.0, lat)
                d2_la, d2_lo = meters_to_lat_lon_offsets(bx * 7500.0, by * 7500.0, lat)
                d3_la, d3_lo = meters_to_lat_lon_offsets(bx * 12000.0, by * 12000.0, lat)
                z1 = float(depth_sampler(lat + d1_la, lon + d1_lo))
                z2 = float(depth_sampler(lat + d2_la, lon + d2_lo))
                z3 = float(depth_sampler(lat + d3_la, lon + d3_lo))
                # Reaches <= 12 m bar/beach within 12 km via a gradual shelf slope (< 0.009 m/m), not a sheer wall
                reaches_bar = min(z1, z2, z3) <= 12.0 and max(z1, z2) >= 0.5
                near_slope = max(0.0, local_d - max(0.0, z1)) / 3500.0
                if reaches_bar and near_slope < 0.009:
                    sc = math.cos(math.radians(0.55 * abs(offset_deg))) * (1.0 - near_slope / 0.010)
                    if sc > best_bar_score:
                        best_bar_score = sc
                        best_bar_rad = cand_rad
            info["gentle_sandy_bar_bearing_rad"] = best_bar_rad

        return info

    def step_particle_psychology(
        self,
        particle: Any,
        dt_seconds: float,
        elapsed_hours: float,
        u_wind: float,
        v_wind: float,
        u_curr: float,
        v_curr: float,
        wave_height_hs_m: float,
        true_local_depth_m: float,
        depth_sampler: Optional[Callable[[float, float], float]] = None,
    ) -> Dict[str, float]:
        """Advance fatigue, belief, and bounded-rational action choice; return physical modifiers."""
        p_st = self.state_for(particle.particle_id)
        dt_h = dt_seconds / 3600.0
        wspd = math.hypot(u_wind, v_wind)
        dmg_frac = min(1.0, max(0.0, particle.cumulative_stress / max(1.0, particle.stress_threshold)))

        # 1. Advance crew physical & cognitive stamina
        step_crew_fatigue(
            state=p_st.fatigue,
            dt_hours=dt_h,
            wave_height_hs_m=wave_height_hs_m,
            wind_speed_ms=wspd,
            flooding_fraction=particle.flooding_fraction,
            crew_manpower_factor=self.params["crew_manpower_factor"],
            is_modern_powered=bool(self.profile.is_modern),
            elapsed_hours=elapsed_hours,
        )

        # 2. Advance navigator dead-reckoning belief ('phantom position') & coastal surprise check
        surprised = step_navigator_belief(
            belief=p_st.belief,
            true_lat=particle.lat,
            true_lon=particle.lon,
            dt_seconds=dt_seconds,
            u_ocean_current_ms=u_curr,
            v_ocean_current_ms=v_curr,
            wind_speed_ms=wspd,
            nav_current_awareness=self.params["nav_current_awareness"],
            true_water_depth_m=true_local_depth_m,
        )
        if surprised:
            p_st.fatigue.acute_surprise_stress = min(1.0, p_st.fatigue.acute_surprise_stress + 0.65)

        flood_mult = manual_pump_flooding_multiplier(
            stamina=p_st.fatigue.stamina,
            is_modern_powered=bool(self.profile.is_modern),
            damage_fraction=dmg_frac,
        )

        # Dead-drift hulls have no remaining human steering agency
        from src.models.forward_drift import ParticleState

        if particle.state == ParticleState.DERELICT_DEAD_DRIFT or particle.is_terminal:
            return {"u_tactical": 0.0, "v_tactical": 0.0, "flood_mult": flood_mult}

        # 3. Evaluate RPD + Prospect-Theory action utilities at decision intervals (or upon coastal surprise)
        if (
            surprised
            or p_st.cached_coast_info is None
            or (elapsed_hours - p_st.last_decision_hour) >= self.config.decision_interval_hours
        ):
            p_st.last_decision_hour = elapsed_hours
            perc_lat, perc_lon = p_st.belief.perceived_position(particle.lat, particle.lon)
            coast_info = self._probe_coastal_geometry(perc_lat, perc_lon, u_wind, v_wind, depth_sampler)
            shelter_score, shelter_dir = self._find_best_friendly_shelter(
                perc_lat, perc_lon, u_wind, v_wind, depth_sampler
            )
            p_st.cached_coast_info = coast_info
            p_st.cached_shelter_dir = shelter_dir
            action = self._select_quantal_action(
                particle=particle,
                p_st=p_st,
                wspd=wspd,
                wave_hs=wave_height_hs_m,
                dmg_frac=dmg_frac,
                true_depth_m=true_local_depth_m,
                coast_info=coast_info,
                shelter_score=shelter_score,
            )
            p_st.current_action = action
            p_st.action_counts[action.value] = p_st.action_counts.get(action.value, 0) + 1
            self._apply_discrete_state_side_effects(particle, p_st, action, dmg_frac, wspd, true_local_depth_m)
        else:
            coast_info = p_st.cached_coast_info
            shelter_dir = p_st.cached_shelter_dir

        # 4. Translate active CaptainAction into bounded physical velocity adjustment (u_tactical, v_tactical)
        u_tac, v_tac = self._compute_action_velocity(
            particle=particle,
            p_st=p_st,
            u_wind=u_wind,
            v_wind=v_wind,
            dmg_frac=dmg_frac,
            coast_info=coast_info,
            shelter_dir=shelter_dir,
        )
        return {"u_tactical": u_tac, "v_tactical": v_tac, "flood_mult": flood_mult}

    def _select_quantal_action(
        self,
        particle: Any,
        p_st: ParticlePsychState,
        wspd: float,
        wave_hs: float,
        dmg_frac: float,
        true_depth_m: float,
        coast_info: Dict[str, Any],
        shelter_score: float,
    ) -> CaptainAction:
        """Compute bounded-rational utility U(a_k) across candidate crisis actions and sample via softmax."""
        w_crew = self.params["w_crew"]
        w_cargo = self.params["w_cargo"]
        w_evade = self.params["w_evade"]
        w_duty = self.params["w_duty"]
        rescue_exp = self.params["offshore_rescue_expectation"]
        beach_aver = self.params["beaching_aversion"]
        risk_seek = self.params["loss_frame_risk_seeking"]
        shoal_fam = self.params["local_shoal_familiarity"]
        plan_bias = self.params["plan_continuation_bias"]
        beach_aff = self.params["tactical_beaching_affinity"]
        heave_wind = self.params["heave_to_wind_threshold_ms"]

        flood = particle.flooding_fraction
        stamina = p_st.fatigue.stamina
        # Prospect-Theory loss frame: approaches 1.0 when pumps fail, hull damage mounts, or lee shore looms
        loss_frame = min(1.0, max(0.0, 0.75 * dmg_frac + 0.65 * flood + (0.35 if coast_info["lee_shore_imminent"] else 0.0)))

        utilities: Dict[CaptainAction, float] = {}

        # A1. FIGHT_FOR_SEA_ROOM: preferred when pumps hold and sea room / wireless rescue is viable
        u_sea = (
            w_duty * (0.85 - 0.55 * flood)
            + w_cargo * (0.65 - 0.50 * flood)
            + w_crew * (0.30 + 0.55 * rescue_exp) * (1.0 - 0.65 * flood)
        )
        if coast_info["lee_shore_imminent"] and beach_aver > 0.35:
            u_sea += 0.30 * beach_aver
        utilities[CaptainAction.FIGHT_FOR_SEA_ROOM] = u_sea

        # A2. PLAN_CONTINUATION: commercial schedule / normalcy bias early in storm before plant failure
        if (self.params["schedule_pressure"] > 0.25 or plan_bias > 0.15) and dmg_frac < 0.62:
            utilities[CaptainAction.PLAN_CONTINUATION] = (
                0.35
                + 0.65 * plan_bias
                + 0.45 * self.params["schedule_pressure"] * (1.0 - dmg_frac)
                + 0.25 * w_duty
            )

        # A3. RUN_FOR_SHELTER: bearing off for a reachable friendly roadstead
        if shelter_score > 0.08 and not particle.is_dismasted:
            utilities[CaptainAction.RUN_FOR_SHELTER] = (
                0.28 + 0.85 * shelter_score * (w_crew + 0.7 * w_cargo + 0.5 * w_evade)
            )

        # A4. INTENTIONAL_BEACHING: life-saving sandy-bar beaching (pre-wireless pump collapse) OR tactical pirate/inlet grounding
        bar_rad = coast_info.get("gentle_sandy_bar_bearing_rad")
        if bar_rad is not None or p_st.intentional_beaching_committed:
            # Pre-wireless life-saving desperation when pumps/stamina fail near a gentle sandy shelf
            life_saving_pull = (1.0 - rescue_exp) * max(0.0, (dmg_frac - 0.30) + (0.72 - stamina)) * 1.35
            # Tactical / ulterior inlet-bar grounding (e.g. Blackbeard 1718 downsizing/evasion with high shoal familiarity)
            tactical_pull = (
                0.95 * max(0.0, beach_aff)
                + 0.65 * w_evade * shoal_fam
                + 0.40 * max(0.0, risk_seek) * loss_frame
            )
            u_beach = 0.25 + w_crew * life_saving_pull + tactical_pull - 0.55 * beach_aver * (1.0 - loss_frame)
            if p_st.intentional_beaching_committed:
                u_beach += 0.50
            utilities[CaptainAction.INTENTIONAL_BEACHING] = u_beach

        # A5. HEAVE_TO_CONSERVATIVE: physically requires working storm canvas/steerage (not dismasted or waterlogged)
        max_heave_dmg = min(0.56, self.params["jettison_stress_threshold"] + 0.06)
        if (
            not particle.is_dismasted
            and not p_st.jettison_executed
            and not p_st.intentional_beaching_committed
            and dmg_frac < max_heave_dmg
            and flood < 0.36
            and (wspd >= heave_wind - 2.0 or wave_hs >= 5.0)
        ):
            gale_excess = min(1.2, max(0.0, (wspd - heave_wind) / 12.0) + max(0.0, (wave_hs - 5.0) / 5.0))
            utilities[CaptainAction.HEAVE_TO_CONSERVATIVE] = (
                0.38 + 0.38 * gale_excess * (w_crew + w_duty) - 0.42 * max(0.0, plan_bias) - 0.30 * max(0.0, beach_aff)
            )

        # A6. CLUB_HAUL_ANCHOR_STAND: emergency ground-tackle stand on 7..22 m reef approach
        eff_draft = self.profile.effective_draft_at_flooding(flood)
        if (
            not particle.anchor_cable_parted
            and max(5.5, 1.35 * eff_draft) <= true_depth_m <= 22.0
            and (coast_info["lee_shore_imminent"] or wspd >= 17.0)
        ):
            utilities[CaptainAction.CLUB_HAUL_ANCHOR_STAND] = (
                0.35 + 0.55 * beach_aver + 0.35 * w_duty
            )

        # A7. JETTISON_AND_SURVIVE: lighten ship once damage crosses doctrine jettison threshold
        if not p_st.jettison_executed and dmg_frac >= self.params["jettison_stress_threshold"]:
            utilities[CaptainAction.JETTISON_AND_SURVIVE] = (
                0.55 + 0.65 * w_crew + 0.40 * (dmg_frac - self.params["jettison_stress_threshold"])
            )

        # A8. LAUNCH_BOATS_ABANDON: crew morale/stamina collapse at extreme damage
        if dmg_frac >= 0.72 or (flood >= 0.68 and stamina <= 0.25):
            utilities[CaptainAction.LAUNCH_BOATS_ABANDON] = (
                0.60 + 0.80 * max(0.0, dmg_frac - 0.70) + 0.35 * (1.0 - stamina) - 0.25 * w_duty
            )

        tau = decision_temperature(
            base_tau=self.params["base_decision_temperature"],
            stamina=stamina,
            crisis_composure=self.params["crisis_composure"],
            acute_surprise_stress=p_st.fatigue.acute_surprise_stress,
        )
        tau = max(0.06, min(1.20, tau))

        actions = list(utilities.keys())
        u_vals = np.array([utilities[a] for a in actions], dtype=np.float64)
        logits = (u_vals - np.max(u_vals)) / tau
        probs = np.exp(logits)
        probs /= np.sum(probs)
        idx = int(self.psych_rng.choice(len(actions), p=probs))
        return actions[idx]

    def _apply_discrete_state_side_effects(
        self,
        particle: Any,
        p_st: ParticlePsychState,
        action: CaptainAction,
        dmg_frac: float,
        wspd: float,
        true_depth_m: float,
    ) -> None:
        """Apply state transitions (heaving-to, cargo jettison, anchor drop, or abandonment)."""
        from src.models.forward_drift import ParticleState

        if action == CaptainAction.HEAVE_TO_CONSERVATIVE:
            particle.state = ParticleState.HEAVED_TO
        elif action in (
            CaptainAction.FIGHT_FOR_SEA_ROOM,
            CaptainAction.PLAN_CONTINUATION,
            CaptainAction.RUN_FOR_SHELTER,
            CaptainAction.INTENTIONAL_BEACHING,
        ):
            if dmg_frac >= 0.70:
                particle.state = ParticleState.DERELICT_DEAD_DRIFT
            elif p_st.jettison_executed and action != CaptainAction.INTENTIONAL_BEACHING:
                particle.state = ParticleState.JETTISONING_CARGO
            else:
                particle.state = ParticleState.SAILING_DAMAGED
            if action == CaptainAction.INTENTIONAL_BEACHING:
                p_st.intentional_beaching_committed = True
                particle.is_dragging_anchor = False
        elif action == CaptainAction.CLUB_HAUL_ANCHOR_STAND:
            if not particle.anchor_cable_parted and true_depth_m <= 24.0:
                particle.is_dragging_anchor = True
                # Disciplined naval/colonial crews cut away upper masts at anchor in >25 m/s hurricane gusts
                if self.profile.mast_count > 0 and not particle.is_dismasted and wspd >= 25.0:
                    particle.is_dismasted = True
                    particle.mast_remaining_fraction = 0.36
        elif action == CaptainAction.JETTISON_AND_SURVIVE and not p_st.jettison_executed:
            p_st.jettison_executed = True
            particle.state = ParticleState.JETTISONING_CARGO
            particle.cargo_mass_kg *= 0.58
            particle.buoyancy_factor = min(0.62, particle.buoyancy_factor + 0.16)
        elif action == CaptainAction.LAUNCH_BOATS_ABANDON:
            particle.state = ParticleState.DERELICT_DEAD_DRIFT
            particle.is_dragging_anchor = False

        particle.terminal_info["captain_last_action"] = action.value
        particle.terminal_info["crew_final_stamina"] = round(p_st.fatigue.stamina, 3)

    def _compute_action_velocity(
        self,
        particle: Any,
        p_st: ParticlePsychState,
        u_wind: float,
        v_wind: float,
        dmg_frac: float,
        coast_info: Dict[str, Any],
        shelter_dir: Optional[Tuple[float, float]],
    ) -> Tuple[float, float]:
        """Compute bounded tactical velocity vector (u_east, v_north) in m/s for active CaptainAction."""
        if particle.is_dragging_anchor or particle.is_dismasted:
            return 0.0, 0.0

        steer_cap = max(0.0, (1.0 - dmg_frac / 0.76) * (0.45 + 0.55 * p_st.fatigue.stamina))
        if steer_cap <= 0.04:
            return 0.0, 0.0

        if self.profile.rig_type == RigType.UNMASTED_POWER or self.profile.is_modern:
            base_spd = 0.92
        elif self.profile.rig_type == RigType.FORE_AND_AFT:
            base_spd = 0.74
        else:
            base_spd = 0.55

        act = p_st.current_action
        wspd = math.hypot(u_wind, v_wind)

        if act == CaptainAction.INTENTIONAL_BEACHING:
            bar_rad = coast_info.get("gentle_sandy_bar_bearing_rad")
            if bar_rad is not None:
                v_beach = 0.80 * base_spd * max(0.35, steer_cap)
                return v_beach * math.sin(bar_rad), v_beach * math.cos(bar_rad)

        if act == CaptainAction.RUN_FOR_SHELTER and shelter_dir is not None:
            v_sh = 0.78 * base_spd * steer_cap
            return v_sh * shelter_dir[0], v_sh * shelter_dir[1]

        if act == CaptainAction.FIGHT_FOR_SEA_ROOM:
            if coast_info["lee_shore_imminent"]:
                cx, cy = coast_info["claw_off_unit"]
                v_cl = base_spd * steer_cap
                return v_cl * cx, v_cl * cy
            # In open water, quarter slightly into seas to hold sea room and reduce downwind drift
            if wspd > 2.5:
                v_hold = 0.28 * base_spd * steer_cap
                return -v_hold * (u_wind / wspd), -v_hold * (v_wind / wspd)

        if act == CaptainAction.PLAN_CONTINUATION and wspd > 2.0:
            # Ship presses forward before losing propulsion, resisting passive cross-track leeway slightly
            if shelter_dir is not None:
                v_pc = 0.55 * base_spd * steer_cap
                return v_pc * shelter_dir[0], v_pc * shelter_dir[1]

        return 0.0, 0.0

    def summarize_ensemble(self) -> Dict[str, Any]:
        """Aggregate action frequencies, final crew stamina, and coastal surprises across particles."""
        if not self._states:
            return {}
        totals: Dict[str, int] = {}
        staminas: List[float] = []
        surprises = 0
        beachings = 0
        for st in self._states.values():
            staminas.append(st.fatigue.stamina)
            if st.belief.coastal_surprise_triggered:
                surprises += 1
            if st.intentional_beaching_committed:
                beachings += 1
            for k, cnt in st.action_counts.items():
                totals[k] = totals.get(k, 0) + cnt
        if totals:
            tot_decisions = max(1, sum(totals.values()))
            action_shares = {
                k: round(100.0 * v / tot_decisions, 1)
                for k, v in sorted(totals.items(), key=lambda kv: -kv[1])
            }
        else:
            action_shares = {"dead_drift_no_steerage": 100.0}
        return {
            "captain_name": self.config.persona.captain_name,
            "flag": self.doctrine.flag,
            "service_type": self.doctrine.service_type,
            "year": self.doctrine.year,
            "mean_final_stamina": round(float(np.mean(staminas)), 3),
            "coastal_surprise_pct": round(100.0 * surprises / len(self._states), 1),
            "intentional_beaching_pct": round(100.0 * beachings / len(self._states), 1),
            "action_share_pct": action_shares,
        }
