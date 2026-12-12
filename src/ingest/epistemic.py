"""Epistemic uncertainty prior calibration mapping archival credibility to spatial covariance matrices."""

from typing import Optional
from src.ingest.judge import evaluate_extraction_quality
from src.ingest.schemas import EpistemicPrior, VesselExtractionRecord

# Tier-to-uncertainty calibration table (1-sigma standard deviations in nautical miles and hours)
TIER_CALIBRATION_TABLE = {
    1: {
        "provenance_type": "eyewitness_captain_log",
        "spatial_std_nmi": 2.0,
        "temporal_std_hours": 1.0,
    },
    2: {
        "provenance_type": "escort_convoy_sighting",
        "spatial_std_nmi": 8.0,
        "temporal_std_hours": 6.0,
    },
    3: {
        "provenance_type": "colonial_inquest_rumor",
        "spatial_std_nmi": 30.0,
        "temporal_std_hours": 48.0,
    },
}


def calibrate_epistemic_prior(
    credibility_tier: int,
    custom_spatial_std_nmi: Optional[float] = None,
    custom_temporal_std_hours: Optional[float] = None,
    year: Optional[int] = None,
    anchor_type: str = "lkp",
) -> EpistemicPrior:
    """Instantiate a calibrated EpistemicPrior from an assigned credibility tier (1, 2, or 3)."""
    tier = 2 if credibility_tier not in (1, 2, 3) else credibility_tier
    config = TIER_CALIBRATION_TABLE[tier]

    spatial_std = custom_spatial_std_nmi if custom_spatial_std_nmi is not None else config["spatial_std_nmi"]
    temporal_std = custom_temporal_std_hours if custom_temporal_std_hours is not None else config["temporal_std_hours"]

    if year is not None:
        return build_era_anisotropic_prior(
            year=year,
            credibility_tier=tier,
            provenance_type=config["provenance_type"],
            base_std_nmi=spatial_std,
            temporal_std_hours=temporal_std,
            anchor_type=anchor_type,
        )

    return EpistemicPrior(
        source_credibility_tier=tier,  # type: ignore[arg-type]
        provenance_type=config["provenance_type"],
        spatial_prior_std_nmi=spatial_std,
        temporal_prior_std_hours=temporal_std,
    )


def build_era_anisotropic_prior(
    year: int,
    credibility_tier: int = 2,
    provenance_type: str = "archival_record",
    base_std_nmi: float = 6.0,
    temporal_std_hours: float = 4.0,
    anchor_type: str = "lkp",
    lat_std_nmi: Optional[float] = None,
    lon_std_nmi: Optional[float] = None,
    east_bias_nmi: float = 0.0,
    north_bias_nmi: float = 0.0,
) -> EpistemicPrior:
    """Construct an era-calibrated anisotropic navigation prior (tight celestial lat vs. wide DR lon).

    Before marine chronometers became widespread (~1780), navigators measured latitude via solar or
    Polaris altitude to within ~5-15 nmi, whereas longitude relied on dead-reckoning log-chip speed
    and unmeasured boundary currents, elongating uncertainty east-west.
    """
    tier = 2 if credibility_tier not in (1, 2, 3) else credibility_tier
    eff_lat = lat_std_nmi
    eff_lon = lon_std_nmi

    if eff_lat is None or eff_lon is None:
        if anchor_type == "sps" or year >= 1914:
            lat_mult, lon_mult = 1.0, 1.0
        elif year >= 1780:
            # Chronometer & lunar-distance era: mild residual east-west dead-reckoning elongation
            if tier == 3:
                lat_mult, lon_mult = 0.84, 1.24
            else:
                lat_mult, lon_mult = 0.90, 1.12
        else:
            # Pre-chronometer (<1780): tight astrolabe/backstaff latitude vs. wide DR longitude
            if tier == 1:
                lat_mult, lon_mult = 0.85, 1.18
            elif tier == 2:
                lat_mult, lon_mult = 0.74, 1.36
            else:
                lat_mult, lon_mult = 0.62, 1.64
        if eff_lat is None:
            eff_lat = round(max(0.25, base_std_nmi * lat_mult), 4)
        if eff_lon is None:
            eff_lon = round(max(0.25, base_std_nmi * lon_mult), 4)

    geom_std = round((eff_lat * eff_lon) ** 0.5, 4)
    return EpistemicPrior(
        source_credibility_tier=tier,  # type: ignore[arg-type]
        provenance_type=provenance_type,
        spatial_prior_std_nmi=geom_std,
        lat_prior_std_nmi=eff_lat,
        lon_prior_std_nmi=eff_lon,
        east_bias_nmi=east_bias_nmi,
        north_bias_nmi=north_bias_nmi,
        temporal_prior_std_hours=max(0.1, temporal_std_hours),
    )


def derive_prior_from_text(
    raw_text: str,
    record: Optional[VesselExtractionRecord] = None,
    use_remote_judge: bool = True,
) -> EpistemicPrior:
    """Derive an epistemic prior directly from text using Kev/Jev or heuristic decision evaluation."""
    dummy_record = record or VesselExtractionRecord(
        vessel_name="Evaluation Target", loss_narrative=raw_text
    )
    judge_eval = evaluate_extraction_quality(raw_text, dummy_record, use_remote_judge=use_remote_judge)
    return calibrate_epistemic_prior(credibility_tier=judge_eval.assigned_tier)
