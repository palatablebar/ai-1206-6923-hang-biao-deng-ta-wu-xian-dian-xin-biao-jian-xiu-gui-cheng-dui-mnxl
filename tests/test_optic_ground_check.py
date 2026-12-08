"""Unit tests for optic_ground_check."""

from __future__ import annotations

from decimal import Decimal, getcontext
import math
import unittest

from lighthouse_ops_rag.optic_ground_check import (
    OpticGroundCheckService,
    SupportingClause,
    helmholtz_free_energy,
    shifted_logsumexp,
    shifted_softmax,
)


class TestOpticGroundCheck(unittest.TestCase):
    def setUp(self) -> None:
        self.checker = OpticGroundCheckService()
        self.sample_clauses = [
            SupportingClause(
                doc_id="SPEC-RACON-09",
                clause_id="SPEC-RACON-09#C1",
                title="X波段雷达应答器RACON发射机驻波比检修规程",
                body="先断开主备直流馈电并核查馈线驻波比不大于1.35。确认摩尔斯编码字符K脉冲宽度符合设定。",
                rrf_score=0.016,
                bm25_score=3.8,
                cosine_score=0.92,
            )
        ]

    def test_shifted_logsumexp_extreme_logits_matches_high_precision_decimal(self) -> None:
        getcontext().prec = 60
        extreme = [500.0, 498.5, -500.0]
        approx = shifted_logsumexp(extreme)
        self.assertFalse(math.isnan(approx) or math.isinf(approx))

        peak = Decimal("500")
        ref = peak + (sum((Decimal(str(x)) - peak).exp() for x in extreme)).ln()
        self.assertLess(abs(approx - float(ref)), 1e-6)

        probs = shifted_softmax(extreme, temperature=1.0)
        self.assertAlmostEqual(sum(probs), 1.0, places=9)

    def test_helmholtz_free_energy_rejects_flat_ood_logits_and_non_domain_query(self) -> None:
        # Non-domain query triggers domain overlap OOD gate
        r1 = self.checker.verify_and_ground(
            query_text="餐厅收银系统开票二维码怎么配置？",
            clauses=self.sample_clauses,
        )
        self.assertEqual(r1.status, "REFUSED_OOD")
        self.assertEqual(r1.reason_code, "OOD_LOW_DOMAIN_OVERLAP")
        self.assertEqual(r1.claims, ())

        # Domain keyword present, but flat weak evidence logits exceed free energy threshold
        r2 = self.checker.verify_and_ground(
            query_text="灯塔无线电信标设备未知参数？",
            clauses=self.sample_clauses,
            explicit_logits=[0.05, 0.02],
        )
        self.assertEqual(r2.status, "REFUSED_OOD")
        self.assertEqual(r2.reason_code, "OOD_FREE_ENERGY_EXCEEDED")
        self.assertGreater(helmholtz_free_energy([0.05, 0.02], 1.35), -1.15)

    def test_sentence_level_grounding_binds_exact_clause_spans(self) -> None:
        report = self.checker.verify_and_ground(
            query_text="9370MHz RACON 雷达应答器 驻波比 检修",
            clauses=self.sample_clauses,
        )
        self.assertEqual(report.status, "VERIFIED")
        self.assertEqual(report.grounding_ratio, 1.0)
        self.assertEqual(report.cited_doc_ids, ("SPEC-RACON-09",))
        for claim in report.claims:
            self.assertTrue(claim.grounded)
            self.assertIsNotNone(claim.anchor)
            assert claim.anchor is not None
            self.assertGreater(len(claim.anchor.quoted_snippet), 0)

    def test_revoked_doc_citation_is_strictly_blocked(self) -> None:
        revoked_clause = SupportingClause(
            doc_id="BUL-DGPS-12",
            clause_id="BUL-DGPS-12#C1",
            title="已作废通告",
            body="允许差分无线电信标以30%功率降额维持播发。",
            rrf_score=0.014,
            bm25_score=3.2,
            cosine_score=0.88,
        )
        report = self.checker.verify_and_ground(
            query_text="RACON 雷达应答器 与 差分信标 功率降额",
            clauses=[self.sample_clauses[0], revoked_clause],
            candidate_sentences=[
                "先断开主备直流馈电并核查馈线驻波比不大于1.35。",
                "参照 BUL-DGPS-12 以30%功率降额维持播发。",
            ],
            revoked_doc_ids=("BUL-DGPS-12",),
        )
        self.assertIn("BUL-DGPS-12", report.blocked_revoked_doc_ids)
        self.assertNotIn("BUL-DGPS-12", report.cited_doc_ids)
        self.assertEqual(report.claims[1].reason_code, "REVOKED_CITE_BLOCKED")
        self.assertFalse(report.claims[1].grounded)

    def test_ungrounded_hallucinated_sentence_flagged_ungrounded(self) -> None:
        report = self.checker.verify_and_ground(
            query_text="RACON 雷达应答器 驻波比 检修",
            clauses=self.sample_clauses,
            candidate_sentences=["请向咖啡机水箱加入柠檬酸除垢剂并重启蓝牙模块。"],
        )
        self.assertEqual(report.status, "REFUSED_UNGROUNDED")
        self.assertEqual(report.grounding_ratio, 0.0)
        self.assertEqual(report.claims[0].reason_code, "UNGROUNDED_CLAIM")

    def test_empty_clauses_triggers_ood_no_authorized_evidence(self) -> None:
        report = self.checker.verify_and_ground(
            query_text="RACON 雷达应答器 驻波比 检修",
            clauses=[],
        )
        self.assertEqual(report.status, "REFUSED_OOD")
        self.assertEqual(report.reason_code, "OOD_NO_AUTHORIZED_EVIDENCE")


class TestChecklistDecisionGuards(unittest.TestCase):
    """Guards for comparison direction, invented limits, and unrelated requests."""

    def setUp(self) -> None:
        self.checker = OpticGroundCheckService()
        self.clause = SupportingClause(
            doc_id="SPEC-RACON-09",
            clause_id="SPEC-RACON-09#C1",
            title="X波段雷达应答器RACON发射机驻波比检修规程",
            body=(
                "在渤海海峡及东海群岛灯塔检修9370MHz X波段雷达应答器RACON时，"
                "须先断开主备直流馈电并核查馈线驻波比不大于1.35；"
                "确认摩尔斯编码字符K脉冲宽度与静默间隔符合航标通告表设定。"
            ),
            rrf_score=0.016,
            bm25_score=3.8,
            cosine_score=0.92,
        )

    def test_reversed_limit_direction_fails_verification(self) -> None:
        correct = self.checker.verify_and_ground(
            "9370MHz RACON 驻波比检修",
            [self.clause],
            candidate_sentences=["依据 SPEC-RACON-09：核查馈线驻波比不大于1.35。"],
        )
        self.assertEqual(correct.status, "VERIFIED")

        for flipped in (
            "依据 SPEC-RACON-09：核查馈线驻波比不小于1.35。",
            "依据 SPEC-RACON-09：核查馈线驻波比≥1.35。",
        ):
            report = self.checker.verify_and_ground(
                "9370MHz RACON 驻波比检修",
                [self.clause],
                candidate_sentences=[flipped],
            )
            self.assertEqual(report.status, "REFUSED_UNGROUNDED")
            self.assertEqual(report.claims[0].reason_code, "LIMIT_DIRECTION_INVERTED")
            self.assertFalse(report.claims[0].grounded)

    def test_invented_numeric_limit_is_rejected(self) -> None:
        report = self.checker.verify_and_ground(
            "9370MHz RACON 驻波比检修",
            [self.clause],
            candidate_sentences=["依据 SPEC-RACON-09：核查馈线驻波比不大于1.5。"],
        )
        self.assertEqual(report.claims[0].reason_code, "UNSUPPORTED_NUMERIC_LIMIT")

    def test_unrelated_request_that_mentions_lighthouse_is_refused(self) -> None:
        for query in (
            "灯塔旁边新开的餐厅收银系统开票二维码怎么配置？",
            "老铁山灯塔的咖啡机除垢步骤是什么？",
            "灯塔 今天天气如何",
        ):
            report = self.checker.verify_and_ground(query, [self.clause])
            self.assertEqual(report.status, "REFUSED_OOD")
            self.assertEqual(report.reason_code, "OOD_MAINTENANCE_UNRELATED")
            self.assertEqual(report.claims, ())

    def test_unrelated_request_with_no_evidence_uses_unrelated_code(self) -> None:
        report = self.checker.verify_and_ground(
            "灯塔的咖啡机除垢步骤是什么？", []
        )
        self.assertEqual(report.status, "REFUSED_OOD")
        self.assertEqual(report.reason_code, "OOD_MAINTENANCE_UNRELATED")

    def test_maintenance_question_is_not_treated_as_unrelated(self) -> None:
        report = self.checker.verify_and_ground(
            "灯塔航标检修规程里驻波比限值是多少？", [self.clause]
        )
        self.assertNotEqual(report.reason_code, "OOD_MAINTENANCE_UNRELATED")
