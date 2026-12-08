"""Data contracts for sentence-level evidence grounding and Helmholtz OOD abstention."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class SupportingClause:
    """Authorized active clause candidate passed into grounding verification."""

    doc_id: str
    clause_id: str
    title: str
    body: str
    rrf_score: float
    bm25_score: float
    cosine_score: float


@dataclass(frozen=True)
class EvidenceAnchor:
    """Exact character span anchor linking a checklist sentence to an active clause."""

    doc_id: str
    clause_id: str
    char_start: int
    char_end: int
    quoted_snippet: str
    support_score: float


@dataclass(frozen=True)
class ChecklistClaim:
    """Single maintenance checklist sentence with grounding verdict and evidence anchor."""

    sentence_index: int
    statement: str
    grounded: bool
    anchor: EvidenceAnchor | None
    reason_code: str


@dataclass(frozen=True)
class OodDiagnostics:
    """Calibrated probability and Helmholtz free-energy telemetry for OOD detection."""

    free_energy: float
    free_energy_max: float
    max_calibrated_prob: float
    min_calibrated_prob: float
    domain_overlap: float
    min_domain_overlap: float
    is_ood: bool
    reason_code: str


@dataclass(frozen=True)
class GroundingReport:
    """Final checklist verification outcome with abstention status and zero-revoked guarantee."""

    status: str
    reason_code: str
    claims: tuple[ChecklistClaim, ...]
    grounding_ratio: float
    cited_doc_ids: tuple[str, ...]
    cited_clause_ids: tuple[str, ...]
    blocked_revoked_doc_ids: tuple[str, ...]
    ood_diagnostics: OodDiagnostics
