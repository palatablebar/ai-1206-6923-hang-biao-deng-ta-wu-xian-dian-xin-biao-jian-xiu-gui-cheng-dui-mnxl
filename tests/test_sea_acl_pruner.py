"""Unit tests for sea_acl_pruner."""

from __future__ import annotations

import unittest

from lighthouse_ops_rag.sea_acl_pruner import (
    InspectorContext,
    NavaidClauseRecord,
    SeaAclPrunerService,
    is_within_half_open,
    parse_utc_epoch,
)


def _make_clause(
    doc_id: str,
    sea_zone: str = "BOHAI_STRAIT",
    station_ids: tuple[str, ...] = ("LH-BH-04",),
    required_tier: str = "REGIONAL_CREW",
    beacon_type: str = "RACON",
    start_utc: str = "2026-01-01T00:00:00Z",
    end_utc: str = "2027-01-01T00:00:00Z",
) -> NavaidClauseRecord:
    return NavaidClauseRecord(
        doc_id=doc_id,
        clause_id=f"{doc_id}#C1",
        title=f"Title {doc_id}",
        body=f"Body {doc_id}",
        sea_zone=sea_zone,
        station_ids=station_ids,
        required_tier=required_tier,
        beacon_type=beacon_type,
        effective_start_utc=start_utc,
        effective_end_utc=end_utc,
    )


class TestSeaAclPruner(unittest.TestCase):
    def setUp(self) -> None:
        self.pruner = SeaAclPrunerService(initial_config_hash="cfg-v1")

    def test_pre_retrieval_acl_blocks_unauthorized_zone_and_higher_tier(self) -> None:
        clauses = [
            _make_clause("DOC-OK", sea_zone="BOHAI_STRAIT", required_tier="REGIONAL_CREW"),
            _make_clause("DOC-OTHER-ZONE", sea_zone="SOUTH_REEF_SECTOR", required_tier="PUBLIC_COASTAL"),
            _make_clause("DOC-HIGH-TIER", sea_zone="BOHAI_STRAIT", required_tier="RESTRICTED_COMMAND"),
        ]
        inspector = InspectorContext(
            inspector_id="INS-01",
            allowed_sea_zones=("BOHAI_STRAIT",),
            clearance_tier="REGIONAL_CREW",
            query_utc="2026-06-01T00:00:00Z",
        )
        report = self.pruner.prune_before_retrieval(clauses, inspector)
        self.assertEqual([c.doc_id for c in report.authorized_clauses], ["DOC-OK"])
        self.assertEqual(report.pruned_acl_count, 2)
        self.assertEqual(report.leaked_unauthorized_ids, ())
        self.assertEqual(set(report.pruned_acl_doc_ids), {"DOC-OTHER-ZONE", "DOC-HIGH-TIER"})

    def test_station_allowlist_prunes_mismatched_stations(self) -> None:
        clauses = [
            _make_clause("DOC-S4", station_ids=("LH-BH-04",)),
            _make_clause("DOC-S9", station_ids=("LH-BH-09",)),
        ]
        inspector = InspectorContext(
            inspector_id="INS-02",
            allowed_sea_zones=("BOHAI_STRAIT",),
            allowed_stations=("LH-BH-04",),
            clearance_tier="SENIOR_INSPECTOR",
            query_utc="2026-06-01T00:00:00Z",
        )
        report = self.pruner.prune_before_retrieval(clauses, inspector)
        self.assertEqual([c.doc_id for c in report.authorized_clauses], ["DOC-S4"])
        self.assertEqual(report.pruned_acl_doc_ids, ("DOC-S9",))

    def test_half_open_utc_window_and_timezone_normalization(self) -> None:
        # 2026-06-01T08:00:00+08:00 == 2026-06-01T00:00:00Z
        c_old = _make_clause(
            "DOC-OLD",
            start_utc="2026-01-01T00:00:00Z",
            end_utc="2026-06-01T08:00:00+08:00",
        )
        c_new = _make_clause(
            "DOC-NEW",
            start_utc="2026-06-01T00:00:00Z",
            end_utc="2026-12-31T00:00:00Z",
        )
        inspector = InspectorContext(
            inspector_id="INS-TZ",
            allowed_sea_zones=("BOHAI_STRAIT",),
            clearance_tier="REGIONAL_CREW",
            query_utc="2026-06-01T00:00:00Z",
        )
        report = self.pruner.prune_before_retrieval([c_old, c_new], inspector)
        self.assertEqual([c.doc_id for c in report.authorized_clauses], ["DOC-NEW"])
        self.assertEqual(report.pruned_window_doc_ids, ("DOC-OLD",))
        self.assertEqual(report.overlap_diagnostics, ())

    def test_window_overlap_detection_flags_overlapping_active_notices(self) -> None:
        c1 = _make_clause("NTM-A", start_utc="2026-03-01T00:00:00Z", end_utc="2026-09-01T00:00:00Z")
        c2 = _make_clause("NTM-B", start_utc="2026-07-01T00:00:00Z", end_utc="2026-11-01T00:00:00Z")
        inspector = InspectorContext(
            inspector_id="INS-OV",
            allowed_sea_zones=("BOHAI_STRAIT",),
            clearance_tier="REGIONAL_CREW",
            query_utc="2026-08-01T00:00:00Z",
        )
        report = self.pruner.prune_before_retrieval([c1, c2], inspector)
        self.assertEqual(len(report.overlap_diagnostics), 1)
        diag = report.overlap_diagnostics[0]
        self.assertEqual(diag.reason_code, "TIME_WINDOW_OVERLAP")
        self.assertEqual({diag.doc_a, diag.doc_b}, {"NTM-A", "NTM-B"})

    def test_cache_hit_and_config_hash_invalidation(self) -> None:
        clauses = [_make_clause("DOC-CACHE")]
        inspector = InspectorContext(
            inspector_id="INS-C",
            allowed_sea_zones=("BOHAI_STRAIT",),
            clearance_tier="REGIONAL_CREW",
            query_utc="2026-06-01T00:00:00Z",
        )
        r1 = self.pruner.prune_before_retrieval(clauses, inspector, config_hash="cfg-v1")
        r2 = self.pruner.prune_before_retrieval(clauses, inspector, config_hash="cfg-v1")
        self.assertFalse(r1.cache_hit)
        self.assertTrue(r2.cache_hit)

        receipt = self.pruner.invalidate_cache("cfg-v2")
        self.assertEqual(receipt["evicted_entries"], 1)
        r3 = self.pruner.prune_before_retrieval(clauses, inspector, config_hash="cfg-v2")
        self.assertFalse(r3.cache_hit)
        self.assertEqual(r3.config_hash, "cfg-v2")

    def test_degenerate_empty_interval_is_always_rejected(self) -> None:
        ep = parse_utc_epoch("2026-06-01T00:00:00Z")
        self.assertFalse(is_within_half_open(ep, ep, ep))
        self.assertFalse(is_within_half_open(ep, ep + 10, ep))
