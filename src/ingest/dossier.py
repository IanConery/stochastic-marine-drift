"""Auditable YAML case dossier schema connecting archival records to the bi-directional search engine."""

from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field
import yaml

from src.ingest.epistemic import build_era_anisotropic_prior
from src.ingest.schemas import EpistemicPrior
from src.modules.extreme_event import TropicalCyclone
from src.profiles.presets import (
    FLOATING_DEBRIS_PROFILE,
    PRESETS,
    get_vessel_profile,
    profile_from_physical_dimensions,
)
from src.profiles.vessel_class import RigType, VesselProfile

if TYPE_CHECKING:
    from src.models.validation import HistoricalWreckTarget


class VesselDimensionsSpec(BaseModel):
    """Universal physical hull dimensions & weight (modern steel -> colonial timber transfer)."""

    preset_name: Optional[str] = None
    length_m: float = Field(default=40.0, gt=0.0)
    beam_m: float = Field(default=10.0, gt=0.0)
    draft_m: float = Field(default=4.5, gt=0.0)
    freeboard_m: float = Field(default=2.8, gt=0.0)
    displacement_tonnes: float = Field(default=500.0, gt=0.0)
    superstructure_or_rig_height_m: float = Field(default=14.0, ge=0.0)
    rig_solidity: float = Field(default=0.30, ge=0.0, le=1.0)
    hull_material: Literal["wood", "iron", "steel"] = "wood"
    is_modern: bool = False
    mast_count: int = Field(default=3, ge=0)
    rig_type: Literal["square", "fore_and_aft", "unmasted_power"] = "square"
    cargo_density_class: Literal["light_buoyant", "standard_mixed", "dense_bullion_ore"] = "standard_mixed"

    def to_vessel_profile(self, class_name: str) -> VesselProfile:
        """Build a calibrated VesselProfile from explicit dimensions or a named preset."""
        if self.preset_name:
            try:
                base = get_vessel_profile(self.preset_name)
            except KeyError as exc:
                raise ValueError(
                    f"Unknown vessel preset '{self.preset_name}'. "
                    f"Valid presets: {sorted(PRESETS.keys())}"
                ) from exc

            explicit = self.model_fields_set - {"preset_name"}
            if not explicit:
                return base

            overrides: Dict[str, Any] = {}
            field_map = {
                "length_m": ("length_m", self.length_m),
                "beam_m": ("beam_m", self.beam_m),
                "draft_m": ("draft_meters", self.draft_m),
                "freeboard_m": ("freeboard_meters", self.freeboard_m),
                "displacement_tonnes": ("displacement_tonnes", self.displacement_tonnes),
                "superstructure_or_rig_height_m": (
                    "superstructure_or_rig_height_m",
                    self.superstructure_or_rig_height_m,
                ),
                "rig_solidity": ("rig_solidity", self.rig_solidity),
                "hull_material": ("hull_material", self.hull_material),
                "is_modern": ("is_modern", self.is_modern),
                "mast_count": ("mast_count", self.mast_count),
                "rig_type": ("rig_type", RigType(self.rig_type)),
                "cargo_density_class": ("cargo_density_class", self.cargo_density_class),
            }
            for src_key in explicit:
                if src_key in field_map:
                    dst_key, val = field_map[src_key]
                    overrides[dst_key] = val

            merged = replace(base, **overrides)
            windage_keys = {
                "draft_m",
                "freeboard_m",
                "superstructure_or_rig_height_m",
                "rig_solidity",
                "is_modern",
            }
            if explicit & windage_keys and base.windage_ratio > 0:
                scaled_dwl = round(
                    min(0.085, max(0.010, base.downwind_leeway_slope * (merged.windage_ratio / base.windage_ratio))),
                    4,
                )
                merged = replace(merged, downwind_leeway_slope=scaled_dwl)
            return merged

        return profile_from_physical_dimensions(
            class_name=class_name,
            length_m=self.length_m,
            beam_m=self.beam_m,
            draft_m=self.draft_m,
            freeboard_m=self.freeboard_m,
            displacement_tonnes=self.displacement_tonnes,
            superstructure_or_rig_height_m=self.superstructure_or_rig_height_m,
            rig_solidity=self.rig_solidity,
            hull_material=self.hull_material,
            is_modern=self.is_modern,
            mast_count=self.mast_count,
            rig_type=RigType(self.rig_type),
            cargo_density_class=self.cargo_density_class,
        )


class LKPSpec(BaseModel):
    """Last Known Position (or reported sinking fix) and epistemic uncertainty bounds."""

    lat: float = Field(..., ge=-90.0, le=90.0)
    lon: float = Field(..., ge=-180.0, le=180.0)
    location_description: str = ""
    anchor_type: Literal["lkp", "sps"] = "lkp"
    credibility_tier: Literal[1, 2, 3] = 2
    provenance_type: str = "archival_record"
    spatial_std_nmi: float = Field(default=6.0, gt=0.0)
    lat_std_nmi: Optional[float] = Field(default=None, gt=0.0)
    lon_std_nmi: Optional[float] = Field(default=None, gt=0.0)
    east_bias_nmi: float = 0.0
    north_bias_nmi: float = 0.0
    temporal_std_hours: float = Field(default=4.0, ge=0.0)
    naive_radius_nmi: float = Field(default=30.0, gt=0.0)
    drift_duration_hours: float = Field(default=10.0, gt=0.0)
    initial_damage_fraction: float = Field(default=0.25, ge=0.0, le=0.90)


class ArchivalStormSpec(BaseModel):
    """Reconstructed historical tropical cyclone parameters (for pre-1851 or fallback forcing)."""

    storm_name: str
    year: int
    eye_lat: float
    eye_lon: float
    v_max_m_s: float = Field(..., gt=0.0)
    p_central_hpa: float = Field(default=955.0, ge=860.0, le=1015.0)
    r_max_km: float = Field(default=38.0, gt=5.0)
    u_trans_m_s: float = 0.0
    v_trans_m_s: float = 0.0

    def to_cyclone(self) -> TropicalCyclone:
        return TropicalCyclone(
            storm_name=self.storm_name,
            year=self.year,
            eye_lat=self.eye_lat,
            eye_lon=self.eye_lon,
            v_max_m_s=self.v_max_m_s,
            p_central_hpa=self.p_central_hpa,
            r_max_km=self.r_max_km,
            u_trans_m_s=self.u_trans_m_s,
            v_trans_m_s=self.v_trans_m_s,
        )


class EnvironmentSpec(BaseModel):
    """Optional synoptic/environmental overrides; bathymetry, currents & IBTrACS auto-resolve."""

    u10_wind_m_s: float = -7.0
    v10_wind_m_s: float = -2.0
    u_ocean_current_m_s: float = 0.20
    v_ocean_current_m_s: float = 0.10
    wave_height_hs_m: float = Field(default=4.5, ge=0.0)
    wave_period_tp_s: float = Field(default=8.5, gt=0.0)
    water_depth_m: float = Field(default=100.0, gt=0.0)
    deep_current_u_m_s: float = 0.08
    deep_current_v_m_s: float = -0.04
    archival_storm: Optional[ArchivalStormSpec] = None


class DownstreamEvidenceSpec(BaseModel):
    """Independent post-loss observation (floating debris, lifeboat, survivor landing)."""

    description: str
    lat: float = Field(..., ge=-90.0, le=90.0)
    lon: float = Field(..., ge=-180.0, le=180.0)
    hours_after_sink: float = Field(..., gt=0.0)
    uncertainty_m: float = Field(default=5000.0, gt=0.0)


class GroundTruthSpec(BaseModel):
    """Optional confirmed archaeological coordinates (present only on known validation wrecks)."""

    lat: float = Field(..., ge=-90.0, le=90.0)
    lon: float = Field(..., ge=-180.0, le=180.0)


class SourceCitationSpec(BaseModel):
    """Weighted archival source citation with provenance credibility tier."""

    citation: str
    credibility_tier: Literal[1, 2, 3] = 2
    weight: float = Field(default=1.0, gt=0.0)
    notes: str = ""


class NegativeSurveySpec(BaseModel):
    """Prior side-scan sonar / magnetometer survey area with negative wreck detection."""

    survey_name: str
    year: Optional[int] = None
    detection_probability: float = Field(default=0.80, gt=0.0, le=0.99)
    bbox_lon_lat: Optional[List[float]] = None  # [lon_min, lat_min, lon_max, lat_max]
    polygon_lon_lat: Optional[List[List[float]]] = None  # [[lon, lat], ...]
    notes: str = ""


class AlternativeHypothesisSpec(BaseModel):
    """Alternative candidate LKP, drift duration, or wind/storm scenario for multi-hypothesis mixture search."""

    hypothesis_id: str
    label: str
    weight: float = Field(default=0.35, gt=0.0)
    lkp_lat: float = Field(..., ge=-90.0, le=90.0)
    lkp_lon: float = Field(..., ge=-180.0, le=180.0)
    drift_duration_hours: Optional[float] = Field(default=None, gt=0.0)
    spatial_std_nmi: Optional[float] = Field(default=None, gt=0.0)
    u10_wind_m_s: Optional[float] = None
    v10_wind_m_s: Optional[float] = None
    source_citation: str = ""


class CrewPsychologySpec(BaseModel):
    """Experimental human & captain decision-making parameters for YAML case dossiers."""

    mode: Literal["off", "on", "compare"] = "off"
    flag: Optional[str] = None
    service_type: Optional[str] = None
    persona_preset: Optional[str] = None
    captain_name: Optional[str] = None
    loss_frame_risk_seeking: Optional[float] = None
    local_shoal_familiarity: Optional[float] = None
    plan_continuation_bias: Optional[float] = None
    crisis_composure: Optional[float] = None
    tactical_beaching_affinity: Optional[float] = None
    delta_w_crew: float = 0.0
    delta_w_plunder_cargo: float = 0.0
    delta_w_evasion: float = 0.0
    delta_w_duty: float = 0.0
    helm_survival_prior: float = Field(default=0.65, ge=0.05, le=0.95)
    evidence_citations: List[str] = Field(default_factory=list)


class WreckCaseDossier(BaseModel):
    """Complete, human-auditable YAML case dossier for missing or benchmark shipwreck search."""

    case_id: str
    vessel_name: str
    year: int
    loss_date_iso: Optional[str] = None
    is_missing_target: bool = True
    description: str = ""
    sources: List[str] = Field(default_factory=list)
    source_citations: List[SourceCitationSpec] = Field(default_factory=list)
    primary_hypothesis_weight: float = Field(default=1.0, gt=0.0)
    alternative_hypotheses: List[AlternativeHypothesisSpec] = Field(default_factory=list)
    negative_surveys: List[NegativeSurveySpec] = Field(default_factory=list)
    vessel: VesselDimensionsSpec = Field(default_factory=VesselDimensionsSpec)
    lkp: LKPSpec
    environment: EnvironmentSpec = Field(default_factory=EnvironmentSpec)
    downstream_evidence: Optional[DownstreamEvidenceSpec] = None
    ground_truth: Optional[GroundTruthSpec] = None
    crew_psychology: Optional[CrewPsychologySpec] = None

    def to_historical_wreck_target(self) -> "HistoricalWreckTarget":
        """Convert dossier into a HistoricalWreckTarget ready for HistoricalBenchmarkRunner."""
        from src.models.bidirectional_search import (
            DownstreamEvidence,
            NegativeSurveyZone,
            SearchHypothesis,
        )
        from src.models.validation import HistoricalWreckTarget

        profile = self.vessel.to_vessel_profile(class_name=self.case_id)
        prior: EpistemicPrior = build_era_anisotropic_prior(
            year=self.year,
            credibility_tier=self.lkp.credibility_tier,
            provenance_type=self.lkp.provenance_type,
            base_std_nmi=self.lkp.spatial_std_nmi,
            temporal_std_hours=max(0.1, self.lkp.temporal_std_hours),
            anchor_type=self.lkp.anchor_type,
            lat_std_nmi=self.lkp.lat_std_nmi,
            lon_std_nmi=self.lkp.lon_std_nmi,
            east_bias_nmi=self.lkp.east_bias_nmi,
            north_bias_nmi=self.lkp.north_bias_nmi,
        )
        ev = None
        if self.downstream_evidence is not None:
            ev = DownstreamEvidence(
                description=self.downstream_evidence.description,
                lat=self.downstream_evidence.lat,
                lon=self.downstream_evidence.lon,
                hours_after_sink=self.downstream_evidence.hours_after_sink,
                uncertainty_m=self.downstream_evidence.uncertainty_m,
                evidence_profile=FLOATING_DEBRIS_PROFILE,
            )
        storm = self.environment.archival_storm.to_cyclone() if self.environment.archival_storm else None
        neg_zones = tuple(
            NegativeSurveyZone.from_bbox_or_polygon(
                survey_name=ns.survey_name,
                detection_probability=ns.detection_probability,
                bbox_lon_lat=ns.bbox_lon_lat,
                polygon_lon_lat=ns.polygon_lon_lat,
                year=ns.year,
                notes=ns.notes,
            )
            for ns in self.negative_surveys
        )
        alt_hyps = tuple(
            SearchHypothesis(
                hypothesis_id=ah.hypothesis_id,
                label=ah.label,
                weight=ah.weight,
                lkp_lat=ah.lkp_lat,
                lkp_lon=ah.lkp_lon,
                drift_duration_hours=ah.drift_duration_hours,
                prior=build_era_anisotropic_prior(
                    year=self.year,
                    credibility_tier=self.lkp.credibility_tier,
                    provenance_type=self.lkp.provenance_type,
                    base_std_nmi=ah.spatial_std_nmi if ah.spatial_std_nmi is not None else self.lkp.spatial_std_nmi,
                    temporal_std_hours=max(0.1, self.lkp.temporal_std_hours),
                    anchor_type=self.lkp.anchor_type,
                ),
                u10_wind_m_s=ah.u10_wind_m_s,
                v10_wind_m_s=ah.v10_wind_m_s,
                source_citation=ah.source_citation,
            )
            for ah in self.alternative_hypotheses
        )
        citations = tuple(
            {
                "citation": sc.citation,
                "credibility_tier": int(sc.credibility_tier),
                "weight": float(sc.weight),
                "notes": sc.notes,
            }
            for sc in self.source_citations
        )
        psych_cfg = None
        if self.crew_psychology is not None:
            from src.psychology.persona import CaptainPersonaProfile, resolve_captain_persona
            from src.psychology.policy import CrewPsychologyConfig

            cp = self.crew_psychology
            base_p = resolve_captain_persona(cp.persona_preset or cp.captain_name, vessel_name=self.vessel_name, year=self.year)
            if any(
                v is not None
                for v in (
                    cp.captain_name,
                    cp.loss_frame_risk_seeking,
                    cp.local_shoal_familiarity,
                    cp.plan_continuation_bias,
                    cp.crisis_composure,
                    cp.tactical_beaching_affinity,
                )
            ):
                persona = CaptainPersonaProfile(
                    captain_name=cp.captain_name or base_p.captain_name,
                    loss_frame_risk_seeking=(
                        cp.loss_frame_risk_seeking if cp.loss_frame_risk_seeking is not None else base_p.loss_frame_risk_seeking
                    ),
                    local_shoal_familiarity=(
                        cp.local_shoal_familiarity if cp.local_shoal_familiarity is not None else base_p.local_shoal_familiarity
                    ),
                    plan_continuation_bias=(
                        cp.plan_continuation_bias if cp.plan_continuation_bias is not None else base_p.plan_continuation_bias
                    ),
                    crisis_composure=cp.crisis_composure if cp.crisis_composure is not None else base_p.crisis_composure,
                    tactical_beaching_affinity=(
                        cp.tactical_beaching_affinity
                        if cp.tactical_beaching_affinity is not None
                        else base_p.tactical_beaching_affinity
                    ),
                    delta_w_crew=cp.delta_w_crew if cp.delta_w_crew != 0.0 else base_p.delta_w_crew,
                    delta_w_plunder_cargo=(
                        cp.delta_w_plunder_cargo if cp.delta_w_plunder_cargo != 0.0 else base_p.delta_w_plunder_cargo
                    ),
                    delta_w_evasion=cp.delta_w_evasion if cp.delta_w_evasion != 0.0 else base_p.delta_w_evasion,
                    delta_w_duty=cp.delta_w_duty if cp.delta_w_duty != 0.0 else base_p.delta_w_duty,
                    evidence_citations=cp.evidence_citations or list(base_p.evidence_citations),
                )
            else:
                persona = base_p
            psych_cfg = CrewPsychologyConfig.build(
                mode=cp.mode,
                year=self.year,
                vessel_name=self.vessel_name,
                description=self.description,
                flag=cp.flag,
                service_type=cp.service_type,
                captain_persona=persona,
                helm_survival_prior=cp.helm_survival_prior,
            )

        return HistoricalWreckTarget(
            name=self.vessel_name,
            year=self.year,
            loss_date_iso=self.loss_date_iso,
            profile=profile,
            lkp_lat=self.lkp.lat,
            lkp_lon=self.lkp.lon,
            ground_truth_lat=self.ground_truth.lat if self.ground_truth else None,
            ground_truth_lon=self.ground_truth.lon if self.ground_truth else None,
            water_depth_m=self.environment.water_depth_m,
            drift_duration_hours=self.lkp.drift_duration_hours,
            naive_uncertainty_radius_nmi=self.lkp.naive_radius_nmi,
            u10_wind_m_s=self.environment.u10_wind_m_s,
            v10_wind_m_s=self.environment.v10_wind_m_s,
            u_ocean_current_m_s=self.environment.u_ocean_current_m_s,
            v_ocean_current_m_s=self.environment.v_ocean_current_m_s,
            wave_height_hs_m=self.environment.wave_height_hs_m,
            wave_period_tp_s=self.environment.wave_period_tp_s,
            deep_current_u_m_s=self.environment.deep_current_u_m_s,
            deep_current_v_m_s=self.environment.deep_current_v_m_s,
            initial_damage_fraction=self.lkp.initial_damage_fraction,
            historical_storm=storm,
            epistemic_prior=prior,
            downstream_evidence=ev,
            is_missing_target=self.is_missing_target,
            description=self.description,
            negative_surveys=neg_zones,
            alternative_hypotheses=alt_hyps,
            primary_hypothesis_weight=self.primary_hypothesis_weight,
            source_citations=citations,
            psychology_config=psych_cfg,
        )


def resolve_dossier_path(path: str | Path) -> Path:
    """Resolve a dossier file path, per-case folder (`<case_id>/dossier.yaml`), or legacy `<case_id>.yaml` path."""
    p = Path(path)
    if p.is_dir():
        cand = p / "dossier.yaml"
        if cand.exists():
            return cand
        yamls = sorted(p.glob("*.yaml"))
        if yamls:
            return yamls[0]
    if p.exists():
        return p
    if p.suffix in (".yaml", ".yml"):
        nested = p.with_suffix("") / "dossier.yaml"
        if nested.exists():
            return nested
    return p


def discover_dossiers(directory: str | Path) -> List[Path]:
    """Discover all canonical YAML dossiers inside `directory` (both `<dir>/*.yaml` and `<dir>/*/dossier.yaml`)."""
    d = Path(directory)
    if not d.exists():
        return []
    found: Dict[str, Path] = {}
    for flat in sorted(d.glob("*.yaml")):
        found[flat.stem] = flat
    for sub in sorted(d.iterdir()):
        if sub.is_dir():
            cand = sub / "dossier.yaml"
            if cand.exists():
                found[sub.name] = cand
    return [found[k] for k in sorted(found.keys())]


def load_dossier(path: str | Path) -> WreckCaseDossier:
    """Load and validate a YAML case dossier from disk (accepting file or per-case folder paths)."""
    p = resolve_dossier_path(path)
    raw: Dict[str, Any] = yaml.safe_load(p.read_text(encoding="utf-8"))
    return WreckCaseDossier.model_validate(raw)


def save_dossier(dossier: WreckCaseDossier, path: str | Path) -> Path:
    """Serialize a WreckCaseDossier to readable YAML."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    data = dossier.model_dump(mode="json", exclude_none=True)
    p.write_text(yaml.safe_dump(data, sort_keys=False, allow_unicode=True), encoding="utf-8")
    return p
