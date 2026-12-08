"""Hybrid BM25 and radio-beacon telemetry cosine retriever with scale-invariant RRF fusion."""

from .contracts import (
    ClauseCandidate,
    ClauseFusionResult,
    FusedClauseHit,
)
from .service import BeaconClauseFuserService, tokenize_maritime_text

__all__ = [
    "BeaconClauseFuserService",
    "ClauseCandidate",
    "ClauseFusionResult",
    "FusedClauseHit",
    "tokenize_maritime_text",
]
