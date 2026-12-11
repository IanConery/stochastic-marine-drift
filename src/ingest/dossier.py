"""Auditable YAML case dossier schema connecting archival records to the bi-directional search engine."""

from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field
import yaml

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


class WreckCaseDossier(BaseModel):
    """Complete, human-auditable YAML case dossier for missing or benchmark shipwreck search."""

    case_id: str
    vessel_name: str
    year: int
    loss_date_iso: Optional[str] = None
    is_missing_target: bool = True
    description: str = ""
    sources: List[str] = Field(default_factory=list)
    vessel: VesselDimensionsSpec = Field(default_factory=VesselDimensionsSpec)
    lkp: LKPSpec
    environment: EnvironmentSpec = Field(default_factory=EnvironmentSpec)
    downstream_evidence: Optional[DownstreamEvidenceSpec] = None
    ground_truth: Optional[GroundTruthSpec] = None

    def to_historical_wreck_target(self) -> "HistoricalWreckTarget":
        """Convert dossier into a HistoricalWreckTarget ready for HistoricalBenchmarkRunner."""
        from src.models.bidirectional_search import DownstreamEvidence
        from src.models.validation import HistoricalWreckTarget

        profile = self.vessel.to_vessel_profile(class_name=self.case_id)
        prior = EpistemicPrior(
            source_credibility_tier=self.lkp.credibility_tier,
            provenance_type=self.lkp.provenance_type,
            spatial_prior_std_nmi=self.lkp.spatial_std_nmi,
            temporal_prior_std_hours=max(0.1, self.lkp.temporal_std_hours),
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
        )


def load_dossier(path: str | Path) -> WreckCaseDossier:
    """Load and validate a YAML case dossier from disk."""
    p = Path(path)
    raw: Dict[str, Any] = yaml.safe_load(p.read_text(encoding="utf-8"))
    return WreckCaseDossier.model_validate(raw)


def save_dossier(dossier: WreckCaseDossier, path: str | Path) -> Path:
    """Serialize a WreckCaseDossier to readable YAML."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    data = dossier.model_dump(mode="json", exclude_none=True)
    p.write_text(yaml.safe_dump(data, sort_keys=False, allow_unicode=True), encoding="utf-8")
    return p
