"""Unit tests for marine_edition_vault."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

from lighthouse_ops_rag.beacon_cite_ledger import BeaconCiteLedgerService
from lighthouse_ops_rag.marine_edition_vault import (
    MarineEditionVaultService,
    StaleEditionError,
)
from lighthouse_ops_rag.navaid_rev_resolver import NavaidRevResolverService
from lighthouse_ops_rag.sea_acl_pruner import SeaAclPrunerService


class TestMarineEditionVault(unittest.TestCase):
    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        self.db_path = Path(self._tmpdir.name) / "vault.sqlite3"
        self.acl = SeaAclPrunerService()
        self.rev = NavaidRevResolverService()
        self.ledger = BeaconCiteLedgerService(self.db_path)
        self.vault = MarineEditionVaultService(
            db_path=self.db_path,
            initial_policy={"retrieval": {"top_k": 5}},
            initial_edition_id="2026-Q4-01",
            acl_pruner=self.acl,
            rev_resolver=self.rev,
            cite_ledger=self.ledger,
        )

    def tearDown(self) -> None:
        self._tmpdir.cleanup()

    def test_bootstrap_sets_version_one_and_syncs_downstream_hash(self) -> None:
        snap = self.vault.get_active_state()
        self.assertEqual(snap.active_version, 1)
        self.assertEqual(snap.active_edition_id, "2026-Q4-01")
        self.assertEqual(self.acl.active_config_hash, snap.config_hash)
        self.assertEqual(self.rev.active_config_hash, snap.config_hash)
        self.assertEqual(self.ledger.active_config_hash, snap.config_hash)

    def test_wal_optimistic_lock_rejects_stale_expected_version(self) -> None:
        r1 = self.vault.publish_edition("2026-Q4-02", expected_version=1)
        self.assertEqual(r1.snapshot.active_version, 2)

        with self.assertRaises(StaleEditionError) as ctx:
            self.vault.publish_edition("2026-Q4-STALE", expected_version=1)
        self.assertEqual(ctx.exception.reason_code, "STALE_EDITION_CONFLICT")
        self.assertEqual(ctx.exception.actual_version, 2)
        self.assertEqual(self.vault.get_active_state().active_edition_id, "2026-Q4-02")

    def test_publish_broadcasts_config_hash_invalidation_to_three_modules(self) -> None:
        before_acl = self.acl.invalidation_count
        before_rev = self.rev.invalidation_count
        before_led = self.ledger.invalidation_count

        receipt = self.vault.publish_edition(
            "2026-Q4-03",
            expected_version=1,
            policy_patch={"retrieval": {"top_k": 3}},
        )
        modules = {r.module for r in receipt.invalidation_receipts}
        self.assertEqual(modules, {"sea_acl_pruner", "navaid_rev_resolver", "beacon_cite_ledger"})
        self.assertEqual(self.acl.invalidation_count, before_acl + 1)
        self.assertEqual(self.rev.invalidation_count, before_rev + 1)
        self.assertEqual(self.ledger.invalidation_count, before_led + 1)
        self.assertEqual(self.acl.active_config_hash, receipt.snapshot.config_hash)

    def test_revoke_notice_persists_revocation_and_records_invalidation_logs(self) -> None:
        receipt = self.vault.revoke_notice("NTM-2026-041", expected_version=1, reason="superseded")
        self.assertEqual(receipt.action, "REVOKE")
        self.assertIn("NTM-2026-041", receipt.snapshot.revoked_doc_ids)

        logs = self.vault.list_invalidation_logs()
        self.assertEqual(len(logs), 3)
        self.assertTrue(all(log["config_hash"] == receipt.snapshot.config_hash for log in logs))

    def test_rollback_restores_prior_policy_and_revocations_monotonically(self) -> None:
        r2 = self.vault.publish_edition(
            "2026-Q4-02",
            expected_version=1,
            policy_patch={"retrieval": {"top_k": 8}},
            revoked_doc_ids=("BUL-X",),
        )
        r3 = self.vault.rollback_edition(target_version=1, expected_version=r2.snapshot.active_version)
        self.assertEqual(r3.action, "ROLLBACK")
        self.assertEqual(r3.snapshot.active_version, 3)
        self.assertEqual(r3.snapshot.active_edition_id, "2026-Q4-01")
        self.assertEqual(r3.snapshot.revoked_doc_ids, ())
        self.assertEqual(r3.snapshot.policy["retrieval"]["top_k"], 5)

    def test_rollback_missing_version_raises_key_error_without_mutation(self) -> None:
        with self.assertRaises(KeyError):
            self.vault.rollback_edition(target_version=99, expected_version=1)
        self.assertEqual(self.vault.get_active_state().active_version, 1)
