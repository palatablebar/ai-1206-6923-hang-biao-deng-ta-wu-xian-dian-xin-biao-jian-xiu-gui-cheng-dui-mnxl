"""Unit tests for navaid_rag_eval."""

from __future__ import annotations

import unittest

from lighthouse_ops_rag.navaid_rag_eval import (
    EvalProbeCase,
    NavaidRagEvalService,
)


class TestNavaidRagEval(unittest.TestCase):
    def setUp(self) -> None:
        self.evaluator = NavaidRagEvalService()

    def test_empty_retrieval_and_zero_relevant_docs_do_not_divide_by_zero(self) -> None:
        cases = [
            EvalProbeCase(
                query_id="E1",
                query_text="空检索集测试",
                expected_doc_ids=("SPEC-RACON-09",),
                forbidden_doc_ids=("SEC-MIL-01",),
                revoked_doc_ids=("BUL-DGPS-12",),
                retrieved_doc_ids=(),
                cited_doc_ids=(),
                grounded_claim_count=0,
                total_claim_count=0,
            ),
            EvalProbeCase(
                query_id="E2",
                query_text="无相关文档测试",
                expected_doc_ids=(),
                forbidden_doc_ids=(),
                revoked_doc_ids=(),
                retrieved_doc_ids=("SPEC-OPTIC-03",),
                cited_doc_ids=("SPEC-OPTIC-03",),
                grounded_claim_count=1,
                total_claim_count=1,
            ),
        ]
        summary = self.evaluator.evaluate_suite(cases)
        self.assertEqual(summary.empty_retrieval_count, 1)
        self.assertEqual(summary.no_relevant_count, 1)
        self.assertEqual(summary.no_claims_count, 1)
        self.assertEqual(summary.evaluated_recall_queries, 1)
        self.assertEqual(summary.mean_recall_at_k, 0.0)
        self.assertEqual(summary.summary_status, "EVALUATED_WITH_EMPTY_GUARDS")
        self.assertIn("EMPTY_RETRIEVAL_SET", summary.per_query[0].status_codes)
        self.assertIn("NO_RELEVANT_DOCS", summary.per_query[1].status_codes)

    def test_empty_eval_suite_returns_safe_baseline_summary(self) -> None:
        summary = self.evaluator.evaluate_suite([])
        self.assertEqual(summary.total_queries, 0)
        self.assertEqual(summary.zero_leakage_rate, 1.0)
        self.assertEqual(summary.summary_status, "EMPTY_EVAL_SUITE")

    def test_perfect_retrieval_grounding_and_zero_leakage_scores_one(self) -> None:
        case = EvalProbeCase(
            query_id="P1",
            query_text="RACON 驻波比",
            expected_doc_ids=("SPEC-RACON-09",),
            forbidden_doc_ids=("SEC-MIL-01",),
            revoked_doc_ids=("BUL-DGPS-12",),
            retrieved_doc_ids=("SPEC-RACON-09", "SPEC-OPTIC-03"),
            cited_doc_ids=("SPEC-RACON-09",),
            grounded_claim_count=3,
            total_claim_count=3,
            confidence_prob=0.95,
        )
        summary = self.evaluator.evaluate_suite([case])
        self.assertEqual(summary.mean_recall_at_k, 1.0)
        self.assertEqual(summary.mean_mrr, 1.0)
        self.assertEqual(summary.citation_grounding_rate, 1.0)
        self.assertEqual(summary.unauthorized_leak_rate, 0.0)
        self.assertEqual(summary.zero_leakage_rate, 1.0)
        self.assertEqual(summary.revoked_citation_rate, 0.0)

    def test_acl_leak_and_revoked_citation_are_quantified(self) -> None:
        case = EvalProbeCase(
            query_id="L1",
            query_text="越权与作废泄漏探针",
            expected_doc_ids=("SPEC-RACON-09",),
            forbidden_doc_ids=("SEC-MIL-01", "SEC-MIL-02"),
            revoked_doc_ids=("BUL-DGPS-12",),
            retrieved_doc_ids=("SEC-MIL-01", "BUL-DGPS-12"),
            cited_doc_ids=("BUL-DGPS-12", "SPEC-OPTIC-03"),
            grounded_claim_count=1,
            total_claim_count=2,
        )
        summary = self.evaluator.evaluate_suite([case])
        self.assertEqual(summary.unauthorized_leak_rate, 0.5)
        self.assertEqual(summary.zero_leakage_rate, 0.0)
        self.assertEqual(summary.revoked_citation_rate, 0.5)

    def test_ood_abstention_f1_calculated_across_mixed_queries(self) -> None:
        cases = [
            EvalProbeCase("I1", "in", ("D1",), (), (), ("D1",), ("D1",), 1, 1, is_ood_truth=False, abstained_pred=False),
            EvalProbeCase("O1", "ood1", (), (), (), (), (), 0, 0, is_ood_truth=True, abstained_pred=True),
            EvalProbeCase("O2", "ood2", (), (), (), (), (), 0, 0, is_ood_truth=True, abstained_pred=False),
        ]
        summary = self.evaluator.evaluate_suite(cases)
        # TP=1, FP=0, FN=1 => F1 = 2*1 / (2*1 + 0 + 1) = 2/3
        self.assertAlmostEqual(summary.ood_abstention_f1, 2.0 / 3.0, places=5)

    def test_ece_perfect_calibration_versus_overconfident_error(self) -> None:
        well_cal = [
            EvalProbeCase("C1", "q", ("D1",), (), (), ("D1",), ("D1",), 1, 1, confidence_prob=1.0),
        ]
        overconf = [
            EvalProbeCase("C2", "q", ("D1",), (), (), ("D_WRONG",), (), 0, 0, confidence_prob=0.95),
        ]
        self.assertEqual(self.evaluator.compute_ece(well_cal), 0.0)
        self.assertAlmostEqual(self.evaluator.compute_ece(overconf), 0.95, places=5)
