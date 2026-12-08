"""Data contracts for BM25 + telemetry vector RRF multi-path clause fusion."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ClauseCandidate:
    """Authorized and non-revoked clause ready for hybrid lexical-telemetry scoring."""

    doc_id: str
    clause_id: str
    title: str
    body: str
    beacon_type: str
    signal_profile: tuple[float, ...]


@dataclass(frozen=True)
class FusedClauseHit:
    """Ranked clause hit with channel scores, ranks, RRF score, and IPS debiasing weight."""

    doc_id: str
    clause_id: str
    title: str
    body: str
    bm25_score: float
    cosine_score: float
    bm25_rank: int
    cosine_rank: int
    rrf_score: float
    ips_weight: float
    final_rank: int
    matched_terms: tuple[str, ...]


@dataclass(frozen=True)
class ClauseFusionResult:
    """Output of scale-invariant multi-path clause fusion."""

    hits: tuple[FusedClauseHit, ...]
    total_candidates: int
    fusion_mode: str
    bm25_scale_factor: float
    vector_scale_factor: float
    empty_pool_code: str | None = None
