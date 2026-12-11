"""Backward-compatible re-export shim for canonical epistemic priors in `src.ingest.epistemic`."""

from src.ingest.epistemic import (
    TIER_CALIBRATION_TABLE,
    calibrate_epistemic_prior,
    derive_prior_from_text,
)

__all__ = [
    "TIER_CALIBRATION_TABLE",
    "calibrate_epistemic_prior",
    "derive_prior_from_text",
]
