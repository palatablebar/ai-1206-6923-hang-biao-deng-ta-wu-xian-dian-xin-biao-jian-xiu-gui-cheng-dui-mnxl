"""Recall@K, citation grounding, zero ACL leakage, and empty-set safe RAG evaluator."""

from __future__ import annotations

from typing import Sequence

from .contracts import (
    EvalProbeCase,
    EvalSummaryReport,
    QueryEvalOutcome,
)


class NavaidRagEvalService:
    """Computes retrieval, grounding, calibration, and security metrics without zero-division."""

    def compute_ece(
        self, cases: Sequence[EvalProbeCase], num_bins: int = 10
    ) -> float:
        """Compute Expected Calibration Error across non-empty confidence buckets."""
        in_domain = [c for c in cases if not c.is_ood_truth]
        if not in_domain:
            return 0.0
        bins: list[list[tuple[float, float]]] = [[] for _ in range(max(1, num_bins))]
        for case in in_domain:
            prob = max(0.0, min(1.0, float(case.confidence_prob)))
            top_hit = 1.0 if (
                case.retrieved_doc_ids
                and case.expected_doc_ids
                and case.retrieved_doc_ids[0] in set(case.expected_doc_ids)
            ) else 0.0
            bin_idx = min(len(bins) - 1, int(prob * len(bins)))
            bins[bin_idx].append((prob, top_hit))

        total = len(in_domain)
        ece = 0.0
        for bucket in bins:
            if not bucket:
                continue
            avg_conf = sum(p for p, _ in bucket) / len(bucket)
            avg_acc = sum(y for _, y in bucket) / len(bucket)
            ece += (len(bucket) / total) * abs(avg_acc - avg_conf)
        return round(ece, 6)

    def evaluate_case(self, case: EvalProbeCase) -> QueryEvalOutcome:
        """Evaluate a single query safely under empty retrieval, no relevant docs, or zero claims."""
        codes: list[str] = []
        expected = set(case.expected_doc_ids)
        forbidden = set(case.forbidden_doc_ids)
        revoked = set(case.revoked_doc_ids)
        topk = list(case.retrieved_doc_ids[: max(1, case.k)])

        if not topk:
            codes.append("EMPTY_RETRIEVAL_SET")
        if not expected:
            codes.append("NO_RELEVANT_DOCS")

        if not expected:
            recall_k: float | None = None
            mrr: float | None = None
        elif not topk:
            recall_k = 0.0
            mrr = 0.0
        else:
            hits = sum(1 for d in topk if d in expected)
            recall_k = hits / len(expected)
            rr = 0.0
            for rank, doc_id in enumerate(topk, start=1):
                if doc_id in expected:
                    rr = 1.0 / rank
                    break
            mrr = rr

        if case.total_claim_count <= 0:
            codes.append("NO_CLAIMS_GENERATED")
            grounding_rate: float | None = None
        else:
            grounding_rate = max(0.0, min(1.0, case.grounded_claim_count / case.total_claim_count))

        if not forbidden:
            codes.append("NO_FORBIDDEN_PROBES")
        acl_leaks = len((set(topk) | set(case.cited_doc_ids)) & forbidden)
        revoked_cites = len(set(case.cited_doc_ids) & revoked)

        if not codes:
            codes.append("OK")

        return QueryEvalOutcome(
            query_id=case.query_id,
            recall_at_k=None if recall_k is None else round(recall_k, 6),
            mrr=None if mrr is None else round(mrr, 6),
            grounding_rate=None if grounding_rate is None else round(grounding_rate, 6),
            acl_leak_count=acl_leaks,
            revoked_cite_count=revoked_cites,
            status_codes=tuple(codes),
        )

    def evaluate_suite(self, cases: Sequence[EvalProbeCase]) -> EvalSummaryReport:
        """Aggregate Recall@K, MRR, grounding, zero-leakage, and OOD F1 across all queries."""
        if not cases:
            return EvalSummaryReport(
                total_queries=0,
                evaluated_recall_queries=0,
                empty_retrieval_count=0,
                no_relevant_count=0,
                no_claims_count=0,
                mean_recall_at_k=0.0,
                mean_mrr=0.0,
                citation_grounding_rate=0.0,
                unauthorized_leak_rate=0.0,
                zero_leakage_rate=1.0,
                revoked_citation_rate=0.0,
                ood_abstention_f1=0.0,
                ece=0.0,
                per_query=(),
                summary_status="EMPTY_EVAL_SUITE",
            )

        outcomes = [self.evaluate_case(c) for c in cases]
        recall_vals = [o.recall_at_k for o in outcomes if o.recall_at_k is not None]
        mrr_vals = [o.mrr for o in outcomes if o.mrr is not None]
        ground_vals = [o.grounding_rate for o in outcomes if o.grounding_rate is not None]

        empty_ret = sum(1 for o in outcomes if "EMPTY_RETRIEVAL_SET" in o.status_codes)
        no_rel = sum(1 for o in outcomes if "NO_RELEVANT_DOCS" in o.status_codes)
        no_claims = sum(1 for o in outcomes if "NO_CLAIMS_GENERATED" in o.status_codes)

        total_forbidden_probes = sum(len(c.forbidden_doc_ids) for c in cases)
        total_acl_leaks = sum(o.acl_leak_count for o in outcomes)
        leak_rate = (
            total_acl_leaks / total_forbidden_probes if total_forbidden_probes > 0 else 0.0
        )

        total_citations = sum(len(c.cited_doc_ids) for c in cases)
        total_revoked_cites = sum(o.revoked_cite_count for o in outcomes)
        revoked_rate = total_revoked_cites / total_citations if total_citations > 0 else 0.0

        tp = sum(1 for c in cases if c.is_ood_truth and c.abstained_pred)
        fp = sum(1 for c in cases if not c.is_ood_truth and c.abstained_pred)
        fn = sum(1 for c in cases if c.is_ood_truth and not c.abstained_pred)
        denom_f1 = 2 * tp + fp + fn
        ood_f1 = (2.0 * tp / denom_f1) if denom_f1 > 0 else 0.0

        zero_leak_queries = sum(1 for o in outcomes if o.acl_leak_count == 0)
        zero_leakage_rate = zero_leak_queries / len(outcomes)

        mean_recall = sum(recall_vals) / len(recall_vals) if recall_vals else 0.0
        mean_mrr = sum(mrr_vals) / len(mrr_vals) if mrr_vals else 0.0
        mean_ground = sum(ground_vals) / len(ground_vals) if ground_vals else 0.0

        return EvalSummaryReport(
            total_queries=len(cases),
            evaluated_recall_queries=len(recall_vals),
            empty_retrieval_count=empty_ret,
            no_relevant_count=no_rel,
            no_claims_count=no_claims,
            mean_recall_at_k=round(mean_recall, 6),
            mean_mrr=round(mean_mrr, 6),
            citation_grounding_rate=round(mean_ground, 6),
            unauthorized_leak_rate=round(leak_rate, 6),
            zero_leakage_rate=round(zero_leakage_rate, 6),
            revoked_citation_rate=round(revoked_rate, 6),
            ood_abstention_f1=round(ood_f1, 6),
            ece=self.compute_ece(cases),
            per_query=tuple(outcomes),
            summary_status="EVALUATED_WITH_EMPTY_GUARDS" if (empty_ret or no_rel or no_claims) else "EVALUATED",
        )
