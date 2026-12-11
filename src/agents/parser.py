"""Backward-compatible re-export shim for canonical archival parser in `src.ingest.parser`."""

from src.ingest.parser import (
    extract_coords_from_text,
    extract_vessel_record,
    heuristic_text_parser,
    query_llm_host,
    strip_llm_json,
)

__all__ = [
    "extract_coords_from_text",
    "extract_vessel_record",
    "heuristic_text_parser",
    "query_llm_host",
    "strip_llm_json",
]
