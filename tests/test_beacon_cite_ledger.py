"""Unit tests for beacon_cite_ledger."""

from __future__ import annotations

import json
from pathlib import Path
import sqlite3
import tempfile
import threading
import unittest

from lighthouse_ops_rag.beacon_cite_ledger import (
    GENESIS_HASH,
    BeaconCiteLedgerService,
)


class TestBeaconCiteLedger(unittest.TestCase):
    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        self.db_path = Path(self._tmpdir.name) / "ledger.sqlite3"
        self.ledger = BeaconCiteLedgerService(self.db_path, initial_config_hash="cfg-v1")

    def tearDown(self) -> None:
        self._tmpdir.cleanup()

    def test_append_builds_linked_sha256_hash_chain_from_genesis(self) -> None:
        e1 = self.ledger.append_entry(
            entry_id="CHK-01",
            inspector_id="INS-1",
            sea_zone="BOHAI_STRAIT",
            decision_status="VERIFIED",
            cited_clauses=("SPEC-RACON-09#C1",),
            revoked_cite_count=0,
            payload={"grounding_ratio": 1.0},
        )
        e2 = self.ledger.append_entry(
            entry_id="CHK-02",
            inspector_id="INS-1",
            sea_zone="BOHAI_STRAIT",
            decision_status="REFUSED_OOD",
            cited_clauses=(),
            revoked_cite_count=0,
            payload={"grounding_ratio": 0.0},
        )
        self.assertEqual(e1.prev_hash, GENESIS_HASH)
        self.assertEqual(e2.prev_hash, e1.entry_hash)
        check = self.ledger.verify_chain()
        self.assertTrue(check.valid)
        self.assertEqual(check.total_entries, 2)
        self.assertEqual(check.head_hash, e2.entry_hash)

    def test_tampered_row_is_detected_by_verify_chain(self) -> None:
        self.ledger.append_entry(
            entry_id="CHK-T1",
            inspector_id="INS-2",
            sea_zone="EAST_CHINA_ARCHIPELAGO",
            decision_status="VERIFIED",
            cited_clauses=("SPEC-AIS-05#C2",),
            revoked_cite_count=0,
            payload={"step": 1},
        )
        conn = sqlite3.connect(str(self.db_path))
        conn.execute("UPDATE cite_ledger SET revoked_cite_count = 3 WHERE entry_id = 'CHK-T1';")
        conn.commit()
        conn.close()

        check = self.ledger.verify_chain()
        self.assertFalse(check.valid)
        self.assertEqual(check.reason_code, "CHAIN_TAMPERED")
        self.assertEqual(check.broken_seq_ids, (1,))

    def test_atomic_os_replace_export_writes_valid_json_snapshot(self) -> None:
        self.ledger.append_entry(
            entry_id="CHK-EXP",
            inspector_id="INS-3",
            sea_zone="BOHAI_STRAIT",
            decision_status="VERIFIED",
            cited_clauses=("SPEC-OPTIC-03#C1",),
            revoked_cite_count=0,
            payload={"voltage": "27.6V"},
        )
        export_file = Path(self._tmpdir.name) / "snapshot.json"
        receipt = self.ledger.export_atomic_snapshot(export_file)
        self.assertTrue(receipt.chain_valid)
        self.assertEqual(receipt.entry_count, 1)
        self.assertTrue(export_file.is_file())
        data = json.loads(export_file.read_text(encoding="utf-8"))
        self.assertEqual(data["total_entries"], 1)
        self.assertEqual(data["entries"][0]["entry_id"], "CHK-EXP")
        leftovers = [p.name for p in Path(self._tmpdir.name).iterdir() if p.name.endswith(".tmp")]
        self.assertEqual(leftovers, [])

    def test_invalidate_cache_clears_cached_snapshot_and_updates_hash(self) -> None:
        export_file = Path(self._tmpdir.name) / "snap2.json"
        self.ledger.export_atomic_snapshot(export_file)
        self.assertTrue(self.ledger.get_cache_stats()["has_cached_snapshot"])

        rec = self.ledger.invalidate_cache("cfg-v2")
        self.assertEqual(rec["evicted_entries"], 1)
        self.assertEqual(self.ledger.active_config_hash, "cfg-v2")
        self.assertFalse(self.ledger.get_cache_stats()["has_cached_snapshot"])

    def test_empty_ledger_verification_is_valid_at_genesis(self) -> None:
        check = self.ledger.verify_chain()
        self.assertTrue(check.valid)
        self.assertEqual(check.total_entries, 0)
        self.assertEqual(check.head_hash, GENESIS_HASH)

    def test_duplicate_entry_id_rejected_by_unique_constraint(self) -> None:
        self.ledger.append_entry(
            entry_id="CHK-DUP",
            inspector_id="INS-4",
            sea_zone="BOHAI_STRAIT",
            decision_status="VERIFIED",
            cited_clauses=(),
            revoked_cite_count=0,
            payload={},
        )
        with self.assertRaises(sqlite3.IntegrityError):
            self.ledger.append_entry(
                entry_id="CHK-DUP",
                inspector_id="INS-4",
                sea_zone="BOHAI_STRAIT",
                decision_status="VERIFIED",
                cited_clauses=(),
                revoked_cite_count=0,
                payload={},
            )


class TestConcurrentLedgerConsistency(unittest.TestCase):
    """Export receipts and archived JSON must describe the same batch of records."""

    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        self.db_path = Path(self._tmpdir.name) / "ledger-concurrent.sqlite3"
        self.ledger = BeaconCiteLedgerService(self.db_path, initial_config_hash="cfg-v1")

    def tearDown(self) -> None:
        self._tmpdir.cleanup()

    def test_export_receipt_matches_snapshot_under_concurrent_appends(self) -> None:
        export_file = Path(self._tmpdir.name) / "snapshot-concurrent.json"
        stop = threading.Event()
        appended: list[str] = []
        append_lock = threading.Lock()

        def writer() -> None:
            idx = 0
            while not stop.is_set():
                idx += 1
                entry_id = f"CHK-W-{idx}"
                self.ledger.append_entry(
                    entry_id=entry_id,
                    inspector_id="INS-W",
                    sea_zone="BOHAI_STRAIT",
                    decision_status="VERIFIED",
                    cited_clauses=(),
                    revoked_cite_count=0,
                    payload={"idx": idx},
                )
                with append_lock:
                    appended.append(entry_id)

        thread = threading.Thread(target=writer, daemon=True)
        thread.start()
        try:
            for _ in range(20):
                receipt = self.ledger.export_atomic_snapshot(export_file)
                # The written JSON must describe exactly the same batch whose
                # head hash and count the receipt reports.
                data = json.loads(export_file.read_text(encoding="utf-8"))
                self.assertEqual(receipt.entry_count, data["total_entries"])
                self.assertEqual(receipt.entry_count, len(data["entries"]))
                self.assertEqual(receipt.head_hash, data["head_hash"])
                if receipt.entry_count:
                    self.assertEqual(data["entries"][-1]["entry_hash"], receipt.head_hash)
                else:
                    self.assertEqual(receipt.head_hash, GENESIS_HASH)
        finally:
            stop.set()
            thread.join(timeout=5)

        self.assertTrue(self.ledger.verify_chain().valid)
