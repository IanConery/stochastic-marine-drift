"""Archival intake and YAML case dossier management for historical shipwreck search."""

from src.ingest.archival_intake import (
    draft_dossier_from_name,
    draft_dossier_from_text,
    draft_dossier_from_url,
)
from src.ingest.dossier import (
    ArchivalStormSpec,
    DownstreamEvidenceSpec,
    EnvironmentSpec,
    LKPSpec,
    VesselDimensionsSpec,
    WreckCaseDossier,
    load_dossier,
    save_dossier,
)

__all__ = [
    "ArchivalStormSpec",
    "DownstreamEvidenceSpec",
    "EnvironmentSpec",
    "LKPSpec",
    "VesselDimensionsSpec",
    "WreckCaseDossier",
    "load_dossier",
    "save_dossier",
    "draft_dossier_from_name",
    "draft_dossier_from_text",
    "draft_dossier_from_url",
]
