"""Pydantic data schemas for archival text extraction, epistemic priors, and judge evaluations."""

from dataclasses import replace
from typing import Any, List, Literal, Optional, Tuple
import numpy as np
from pydantic import BaseModel, Field

from src.profiles.presets import profile_from_masts_and_rig
from src.profiles.vessel_class import RigType, VesselProfile
from src.utils.geo import meters_to_lat_lon_offsets

# Conversion constant: 1 nautical mile in meters
METERS_PER_NAUTICAL_MILE = 1852.0


class VesselExtractionRecord(BaseModel):
    """Structured parameters extracted from historical logbooks and wreck registries."""

    vessel_name: str = Field(description="Name or identifier of the ship")
    wreck_year: Optional[int] = Field(default=None, description="Year of loss")
    mast_count: int = Field(default=3, ge=0, description="Number of masts (0 for modern powered)")
    rig_type: RigType = Field(default=RigType.SQUARE, description="Sail plan orientation")
    is_modern: bool = Field(default=False, description="Modern steel vs historical wooden hull")
    tonnage: Optional[float] = Field(default=None, ge=0, description="Displacement tonnage")
    cargo_mass_category: Literal["light", "medium", "heavy", "precious_metals"] = Field(
        default="medium", description="Cargo weight class"
    )
    buoyancy_factor: float = Field(default=0.35, ge=0.0, le=1.0, description="Reserve buoyancy ratio")
    draft_meters: Optional[float] = Field(default=None, gt=0, description="Draft in meters")
    length_m: Optional[float] = Field(default=None, gt=0, description="Hull length in meters")
    beam_m: Optional[float] = Field(default=None, gt=0, description="Hull beam in meters")
    lkp_lat: Optional[float] = Field(default=None, ge=-90.0, le=90.0, description="LKP latitude")
    lkp_lon: Optional[float] = Field(default=None, ge=-180.0, le=180.0, description="LKP longitude")
    loss_narrative: str = Field(default="", description="Source narrative text")

    def to_vessel_profile(self) -> VesselProfile:
        """Instantiate a calibrated physics VesselProfile preserving all tonnage-scaled dimensions."""
        profile = profile_from_masts_and_rig(
            mast_count=self.mast_count,
            rig_type=self.rig_type,
            is_modern=self.is_modern,
            tonnage=self.tonnage,
            class_name=self.vessel_name.lower().replace(" ", "_"),
        )
        overrides = {}
        if self.draft_meters is not None:
            overrides["draft_meters"] = self.draft_meters
        if self.length_m is not None:
            overrides["length_m"] = self.length_m
        if self.beam_m is not None:
            overrides["beam_m"] = self.beam_m

        if overrides:
            updated = replace(profile, **overrides)
            scaled_slope = round(max(0.008, min(0.065, 0.025 * updated.windage_ratio)), 4)
            return replace(
                updated,
                downwind_leeway_slope=scaled_slope,
                crosswind_leeway_slope=round(scaled_slope * 0.12, 4),
            )
        return profile


class EpistemicPrior(BaseModel):
    """Calibrated statistical prior covariance derived from archival provenance tiers.

    Supports both isotropic position uncertainty (`spatial_prior_std_nmi`) and era-specific
    anisotropic navigation ellipses (`lat_prior_std_nmi` vs. `lon_prior_std_nmi` plus optional
    east/north dead-reckoning current bias in nautical miles). Note that index 0 of
    `spatial_covariance_matrix_m2` corresponds to East-West (`dx_m`, longitude) and index 1
    corresponds to North-South (`dy_m`, latitude).
    """

    source_credibility_tier: Literal[1, 2, 3] = Field(
        default=2, description="Archival reliability tier (1=highest, 3=lowest)"
    )
    provenance_type: str = Field(default="convoy_sighting")
    spatial_prior_std_nmi: float = Field(default=8.0, gt=0)
    lat_prior_std_nmi: Optional[float] = Field(default=None, gt=0)
    lon_prior_std_nmi: Optional[float] = Field(default=None, gt=0)
    east_bias_nmi: float = Field(default=0.0)
    north_bias_nmi: float = Field(default=0.0)
    temporal_prior_std_hours: float = Field(default=6.0, gt=0)
    spatial_covariance_matrix_m2: List[List[float]] = Field(default_factory=list)

    @property
    def effective_lat_std_nmi(self) -> float:
        """Return effective 1-sigma North-South (latitude) uncertainty in nautical miles."""
        if self.lat_prior_std_nmi is not None:
            return float(self.lat_prior_std_nmi)
        if len(self.spatial_covariance_matrix_m2) == 2 and len(self.spatial_covariance_matrix_m2[1]) == 2:
            val = float(self.spatial_covariance_matrix_m2[1][1])
            if val > 0.0:
                return (val**0.5) / METERS_PER_NAUTICAL_MILE
        return float(self.spatial_prior_std_nmi)

    @property
    def effective_lon_std_nmi(self) -> float:
        """Return effective 1-sigma East-West (longitude) uncertainty in nautical miles."""
        if self.lon_prior_std_nmi is not None:
            return float(self.lon_prior_std_nmi)
        if len(self.spatial_covariance_matrix_m2) == 2 and len(self.spatial_covariance_matrix_m2[0]) == 2:
            val = float(self.spatial_covariance_matrix_m2[0][0])
            if val > 0.0:
                return (val**0.5) / METERS_PER_NAUTICAL_MILE
        return float(self.spatial_prior_std_nmi)

    def model_post_init(self, __context: Any) -> None:
        """Compute 2x2 [East, North] spatial covariance matrix in m^2 if not explicitly supplied."""
        if not self.spatial_covariance_matrix_m2:
            lon_std_m = (
                self.lon_prior_std_nmi if self.lon_prior_std_nmi is not None else self.spatial_prior_std_nmi
            ) * METERS_PER_NAUTICAL_MILE
            lat_std_m = (
                self.lat_prior_std_nmi if self.lat_prior_std_nmi is not None else self.spatial_prior_std_nmi
            ) * METERS_PER_NAUTICAL_MILE
            self.spatial_covariance_matrix_m2 = [
                [lon_std_m**2, 0.0],
                [0.0, lat_std_m**2],
            ]

    def sample_initial_position(
        self, lkp_lat: float, lkp_lon: float, rng: Optional[np.random.Generator] = None
    ) -> Tuple[float, float]:
        """Sample a perturbed initial particle position around LKP using anisotropic covariance and bias."""
        gen = rng if rng is not None else np.random.default_rng()
        mean_dx_m = self.east_bias_nmi * METERS_PER_NAUTICAL_MILE
        mean_dy_m = self.north_bias_nmi * METERS_PER_NAUTICAL_MILE
        if self.spatial_covariance_matrix_m2:
            cov = np.asarray(self.spatial_covariance_matrix_m2, dtype=np.float64)
            if cov.shape == (2, 2) and np.all(np.isfinite(cov)):
                sym_cov = 0.5 * (cov + cov.T)
                try:
                    eigvals = np.linalg.eigvalsh(sym_cov)
                    if float(eigvals.min()) >= -1e-6:
                        sample = gen.multivariate_normal(
                            [mean_dx_m, mean_dy_m],
                            np.maximum(sym_cov, 0.0) if float(eigvals.min()) < 0 else sym_cov,
                        )
                        d_lat, d_lon = meters_to_lat_lon_offsets(float(sample[0]), float(sample[1]), lkp_lat)
                        return lkp_lat + d_lat, lkp_lon + d_lon
                except np.linalg.LinAlgError:
                    pass

        lon_std_m = self.effective_lon_std_nmi * METERS_PER_NAUTICAL_MILE
        lat_std_m = self.effective_lat_std_nmi * METERS_PER_NAUTICAL_MILE
        dx_m = float(gen.normal(loc=mean_dx_m, scale=lon_std_m))
        dy_m = float(gen.normal(loc=mean_dy_m, scale=lat_std_m))
        d_lat, d_lon = meters_to_lat_lon_offsets(dx_m, dy_m, lkp_lat)
        return lkp_lat + d_lat, lkp_lon + d_lon

    def sample_temporal_offset_hours(
        self,
        rng: Optional[np.random.Generator] = None,
        max_abs_hours: Optional[float] = None,
    ) -> float:
        """Sample archival LKP timing uncertainty offset in hours."""
        if self.temporal_prior_std_hours <= 0.0:
            return 0.0
        gen = rng if rng is not None else np.random.default_rng()
        bound = max_abs_hours if max_abs_hours is not None else (2.5 * self.temporal_prior_std_hours)
        return float(np.clip(gen.normal(0.0, self.temporal_prior_std_hours), -bound, bound))


class JudgeEvaluationRecord(BaseModel):
    """Quality evaluation output produced by Kev / Jev System-One or heuristic verifier."""

    is_factual: bool = True
    confidence_score: float = Field(default=1.0, ge=0.0, le=1.0)
    assigned_tier: Literal[1, 2, 3] = 2
    hallucination_detected: bool = False
    evaluator_name: str = "kev"
    notes: str = ""
