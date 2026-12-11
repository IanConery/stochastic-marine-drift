"""Backward-compatible re-export shim for canonical schemas in `src.ingest.schemas`."""

from src.ingest.schemas import (
    METERS_PER_NAUTICAL_MILE,
    EpistemicPrior,
    JudgeEvaluationRecord,
    VesselExtractionRecord,
)

__all__ = [
    "METERS_PER_NAUTICAL_MILE",
    "EpistemicPrior",
    "JudgeEvaluationRecord",
    "VesselExtractionRecord",
]
