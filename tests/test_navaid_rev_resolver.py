"""Unit tests for navaid_rev_resolver."""

from __future__ import annotations

import unittest

from lighthouse_ops_rag.navaid_rev_resolver import (
    NavaidRevResolverService,
    RevisionNode,
)


class TestNavaidRevResolver(unittest.TestCase):
    def setUp(self) -> None:
        self.resolver = NavaidRevResolverService(initial_config_hash="cfg-1")

    def test_tarjan_scc_detects_two_node_cycle_and_isolates_nodes(self) -> None:
        nodes = [
            RevisionNode("NTM-A", "ACTIVE", 2, supersedes=("NTM-B",)),
            RevisionNode("NTM-B", "ACTIVE", 1, supersedes=("NTM-A",)),
            RevisionNode("NTM-CLEAN", "ACTIVE", 1),
        ]
        res = self.resolver.resolve_lineage(nodes)
        self.assertEqual(res.effective_doc_ids, ("NTM-CLEAN",))
        self.assertEqual(res.quarantined_cycle_ids, ("NTM-A", "NTM-B"))
        self.assertEqual(len(res.cycle_diagnostics), 1)
        self.assertEqual(res.cycle_diagnostics[0].reason_code, "REVISION_CYCLE_DETECTED")

    def test_tarjan_scc_detects_self_loop_and_tainted_downstream(self) -> None:
        nodes = [
            RevisionNode("NTM-SELF", "ACTIVE", 1, supersedes=("NTM-SELF",)),
            RevisionNode("NTM-CHILD", "ACTIVE", 2, supersedes=("NTM-SELF",)),
            RevisionNode("NTM-OK", "ACTIVE", 1),
        ]
        res = self.resolver.resolve_lineage(nodes)
        self.assertEqual(res.effective_doc_ids, ("NTM-OK",))
        self.assertEqual(set(res.quarantined_cycle_ids), {"NTM-SELF", "NTM-CHILD"})

    def test_revoked_and_superseded_notices_strictly_suppressed(self) -> None:
        nodes = [
            RevisionNode("SPEC-08", "SUPERSEDED", 1, superseded_by="SPEC-09"),
            RevisionNode("SPEC-09", "ACTIVE", 2, supersedes=("SPEC-08",)),
            RevisionNode("BUL-REV", "REVOKED", 1),
            RevisionNode("NTM-OVERRIDE", "ACTIVE", 1),
        ]
        res = self.resolver.resolve_lineage(nodes, revoked_override_ids=("NTM-OVERRIDE",))
        self.assertEqual(res.effective_doc_ids, ("SPEC-09",))
        self.assertEqual(set(res.suppressed_revoked_ids), {"BUL-REV", "NTM-OVERRIDE"})
        self.assertEqual(res.suppressed_superseded_ids, ("SPEC-08",))

    def test_implicit_supersession_edge_suppresses_older_active_doc(self) -> None:
        nodes = [
            RevisionNode("SPEC-OLD", "ACTIVE", 1),
            RevisionNode("SPEC-NEW", "ACTIVE", 2, supersedes=("SPEC-OLD",)),
        ]
        res = self.resolver.resolve_lineage(nodes)
        self.assertEqual(res.effective_doc_ids, ("SPEC-NEW",))
        self.assertEqual(res.suppressed_superseded_ids, ("SPEC-OLD",))

    def test_draft_notice_never_enters_effective_set(self) -> None:
        nodes = [
            RevisionNode("NTM-DRAFT", "DRAFT", 1, supersedes=("SPEC-LIVE",)),
            RevisionNode("SPEC-LIVE", "ACTIVE", 1),
        ]
        res = self.resolver.resolve_lineage(nodes)
        self.assertEqual(res.effective_doc_ids, ("SPEC-LIVE",))
        self.assertNotIn("NTM-DRAFT", res.effective_doc_ids)

    def test_cache_invalidation_clears_lineage_cache_on_config_hash_change(self) -> None:
        nodes = [RevisionNode("SPEC-01", "ACTIVE", 1)]
        r1 = self.resolver.resolve_lineage(nodes, config_hash="cfg-1")
        r2 = self.resolver.resolve_lineage(nodes, config_hash="cfg-1")
        self.assertFalse(r1.cache_hit)
        self.assertTrue(r2.cache_hit)

        receipt = self.resolver.invalidate_cache("cfg-2")
        self.assertEqual(receipt["evicted_entries"], 1)
        r3 = self.resolver.resolve_lineage(nodes, config_hash="cfg-2")
        self.assertFalse(r3.cache_hit)
        self.assertEqual(r3.config_hash, "cfg-2")
