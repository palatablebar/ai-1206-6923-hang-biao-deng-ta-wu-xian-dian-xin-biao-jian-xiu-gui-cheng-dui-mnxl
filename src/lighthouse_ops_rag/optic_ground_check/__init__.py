"""Sentence-level citation grounding verifier and Helmholtz free-energy OOD abstainer."""

from __future__ import annotations

from .contracts import (
    ChecklistClaim,
    EvidenceAnchor,
    GroundingReport,
    OodDiagnostics,
    SupportingClause,
)
from .service import OpticGroundCheckService, helmholtz_free_energy, shifted_logsumexp, shifted_softmax

__all__ = [
    "ChecklistClaim",
    "EvidenceAnchor",
    "GroundingReport",
    "OodDiagnostics",
    "OpticGroundCheckService",
    "SupportingClause",
    "helmholtz_free_energy",
    "shifted_logsumexp",
    "shifted_softmax",
]
