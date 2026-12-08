"""Unit tests for beacon_clause_fuser."""

from __future__ import annotations

import unittest

from lighthouse_ops_rag.beacon_clause_fuser import (
    BeaconClauseFuserService,
    ClauseCandidate,
)


def _sample_candidates() -> list[ClauseCandidate]:
    return [
        ClauseCandidate(
            doc_id="SPEC-RACON-09",
            clause_id="SPEC-RACON-09#C1",
            title="X波段雷达应答器RACON发射机驻波比检修规程",
            body="检修9370MHz X波段雷达应答器RACON须核查馈线驻波比不大于1.35及摩尔斯编码K。",
            beacon_type="RACON",
            signal_profile=(0.95, 0.80, 0.45, 0.70, 0.65, 0.90),
        ),
        ClauseCandidate(
            doc_id="SPEC-OPTIC-03",
            clause_id="SPEC-OPTIC-03#C1",
            title="灯塔旋转牛眼透镜碳刷与蓄电池浮充巡检规程",
            body="核查24V主用蓄电池组浮充电压维持在27.6V并测量碳刷磨损余量。",
            beacon_type="ROTATING_OPTIC",
            signal_profile=(0.20, 0.55, 0.92, 0.74, 0.96, 0.85),
        ),
        ClauseCandidate(
            doc_id="NTM-2026-041",
            clause_id="NTM-2026-041#C2",
            title="DGPS差分无线电信标305.5kHz台站接地检修通告",
            body="巡检DGPS差分信标天调室地网接地电阻小于2.5欧姆并校验RTCM帧。",
            beacon_type="DGPS_BEACON",
            signal_profile=(0.60, 0.85, 0.55, 0.88, 0.70, 0.82),
        ),
    ]


class TestBeaconClauseFuser(unittest.TestCase):
    def setUp(self) -> None:
        self.fuser = BeaconClauseFuserService()

    def test_rrf_ranking_is_invariant_to_arbitrary_bm25_and_vector_scaling(self) -> None:
        cands = _sample_candidates()
        q = "9370MHz RACON 雷达应答器 驻波比 检修"
        base = self.fuser.fuse(q, cands, top_k=3, bm25_scale_factor=1.0, vector_scale_factor=1.0)
        scaled_bm25 = self.fuser.fuse(q, cands, top_k=3, bm25_scale_factor=500.0, vector_scale_factor=1.0)
        scaled_vec = self.fuser.fuse(q, cands, top_k=3, bm25_scale_factor=1.0, vector_scale_factor=0.001)

        base_order = [h.clause_id for h in base.hits]
        self.assertEqual(base_order[0], "SPEC-RACON-09#C1")
        self.assertEqual([h.clause_id for h in scaled_bm25.hits], base_order)
        self.assertEqual([h.clause_id for h in scaled_vec.hits], base_order)
        self.assertEqual(
            [h.rrf_score for h in base.hits],
            [h.rrf_score for h in scaled_bm25.hits],
        )

    def test_empty_candidate_pool_returns_explicit_empty_code(self) -> None:
        res = self.fuser.fuse("RACON 检修", [], top_k=5)
        self.assertEqual(res.hits, ())
        self.assertEqual(res.total_candidates, 0)
        self.assertEqual(res.empty_pool_code, "EMPTY_AUTHORIZED_POOL")

    def test_ips_weight_increases_monotonically_with_rank(self) -> None:
        res = self.fuser.fuse("灯塔 蓄电池 浮充 碳刷", _sample_candidates(), top_k=3)
        weights = [h.ips_weight for h in res.hits]
        self.assertEqual(len(weights), 3)
        self.assertTrue(weights[0] < weights[1] < weights[2])

    def test_optic_telemetry_profile_lifts_rotating_optic_clause(self) -> None:
        cands = _sample_candidates()
        optic_vec = (0.15, 0.50, 0.95, 0.70, 0.98, 0.85)
        res = self.fuser.fuse("蓄电池 浮充 27.6V 碳刷", cands, query_signal_profile=optic_vec, top_k=3)
        self.assertEqual(res.hits[0].doc_id, "SPEC-OPTIC-03")

    def test_zero_norm_query_vector_does_not_raise_zero_division(self) -> None:
        res = self.fuser.fuse(
            "RACON",
            _sample_candidates(),
            query_signal_profile=(0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
            top_k=3,
        )
        self.assertEqual(len(res.hits), 3)
        self.assertTrue(all(h.cosine_score == 0.0 for h in res.hits))

    def test_matched_terms_captured_for_chinese_and_alnum_tokens(self) -> None:
        res = self.fuser.fuse("305.5kHz DGPS 接地电阻", _sample_candidates(), top_k=3)
        dgps_hit = next(h for h in res.hits if h.doc_id == "NTM-2026-041")
        self.assertIn("dgps", dgps_hit.matched_terms)
        self.assertIn("305.5khz", dgps_hit.matched_terms)
