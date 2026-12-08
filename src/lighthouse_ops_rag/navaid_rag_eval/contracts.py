"""Data contracts for maritime RAG recall, grounding, and ACL zero-leakage evaluation."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class EvalProbeCase:
    """Single evaluation query trace comparing retrieved/cited docs against ground truth."""

    query_id: str
    query_text: str
    expected_doc_ids: tuple[str, ...]
    forbidden_doc_ids: tuple[str, ...]
    revoked_doc_ids: tuple[str, ...]
    retrieved_doc_ids: tuple[str, ...]
    cited_doc_ids: tuple[str, ...]
    grounded_claim_count: int
    total_claim_count: int
    is_ood_truth: bool = False
    abstained_pred: bool = False
    confidence_prob: float = 0.0
    k: int = 5


@dataclass(frozen=True)
class QueryEvalOutcome:
    """Per-query evaluation result with explicit degraded/empty status codes."""

    query_id: str
    recall_at_k: float | None
    mrr: float | None
    grounding_rate: float | None
    acl_leak_count: int
    revoked_cite_count: int
    status_codes: tuple[str, ...]


@dataclass(frozen=True)
class EvalSummaryReport:
    """Aggregated offline/online RAG safety and quality metrics."""

    total_queries: int
    evaluated_recall_queries: int
    empty_retrieval_count: int
    no_relevant_count: int
    no_claims_count: int
    mean_recall_at_k: float
    mean_mrr: float
    citation_grounding_rate: float
    unauthorized_leak_rate: float
    zero_leakage_rate: float
    revoked_citation_rate: float
    ood_abstention_f1: float
    ece: float
    per_query: tuple[QueryEvalOutcome, ...]
    summary_status: str
