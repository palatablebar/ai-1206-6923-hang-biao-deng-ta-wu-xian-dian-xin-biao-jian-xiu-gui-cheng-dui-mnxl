"""SHA-256 hash-chained inspection checklist ledger with config_hash sync and os.replace export."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

from lighthouse_ops_rag.wal_vault import (
    atomic_write_json,
    initialize_vault_schema,
    open_wal_connection,
    utc_now_iso,
)

from .contracts import (
    ChainVerificationResult,
    LedgerEntryRecord,
    LedgerExportReceipt,
)

GENESIS_HASH = "0" * 64


class BeaconCiteLedgerService:
    """Appends, verifies, invalidates, and atomically exports SHA-256 chained audit records."""

    def __init__(self, db_path: str | Path, initial_config_hash: str = "seed-v1") -> None:
        self._db_path = Path(db_path)
        self._active_config_hash = initial_config_hash
        self._cached_snapshot: dict[str, Any] | None = None
        self._invalidation_count = 0
        conn = open_wal_connection(self._db_path)
        try:
            initialize_vault_schema(conn)
        finally:
            conn.close()

    @property
    def active_config_hash(self) -> str:
        """Return currently bound configuration digest."""
        return self._active_config_hash

    @property
    def invalidation_count(self) -> int:
        """Return number of upstream invalidation notifications received."""
        return self._invalidation_count

    def invalidate_cache(self, new_config_hash: str) -> dict[str, object]:
        """Evict cached ledger snapshot view and sync active config_hash watermark."""
        had_cache = 1 if self._cached_snapshot is not None else 0
        self._cached_snapshot = None
        previous = self._active_config_hash
        self._active_config_hash = new_config_hash
        self._invalidation_count += 1
        return {
            "module": "beacon_cite_ledger",
            "previous_config_hash": previous,
            "new_config_hash": new_config_hash,
            "evicted_entries": had_cache,
            "invalidation_count": self._invalidation_count,
        }

    def get_cache_stats(self) -> dict[str, object]:
        """Return cache status for audit inspection."""
        return {
            "active_config_hash": self._active_config_hash,
            "has_cached_snapshot": self._cached_snapshot is not None,
            "invalidation_count": self._invalidation_count,
        }

    def _compute_entry_hash(
        self,
        prev_hash: str,
        entry_id: str,
        config_hash: str,
        inspector_id: str,
        sea_zone: str,
        decision_status: str,
        cited_clauses: Sequence[str],
        revoked_cite_count: int,
        payload_json: str,
    ) -> str:
        canonical = json.dumps(
            {
                "prev_hash": prev_hash,
                "entry_id": entry_id,
                "config_hash": config_hash,
                "inspector_id": inspector_id,
                "sea_zone": sea_zone,
                "decision_status": decision_status,
                "cited_clauses": list(cited_clauses),
                "revoked_cite_count": int(revoked_cite_count),
                "payload_json": payload_json,
            },
            sort_keys=True,
            ensure_ascii=False,
            separators=(",", ":"),
        )
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    def append_entry(
        self,
        entry_id: str,
        inspector_id: str,
        sea_zone: str,
        decision_status: str,
        cited_clauses: Sequence[str],
        revoked_cite_count: int,
        payload: Mapping[str, Any],
        config_hash: str | None = None,
    ) -> LedgerEntryRecord:
        """Append a signed SHA-256 hash-chained record inside SQLite BEGIN IMMEDIATE."""
        effective_hash = config_hash or self._active_config_hash
        payload_json = json.dumps(dict(payload), sort_keys=True, ensure_ascii=False, separators=(",", ":"))
        cited_json = json.dumps(list(cited_clauses), ensure_ascii=False)
        now = utc_now_iso()

        conn = open_wal_connection(self._db_path)
        try:
            conn.execute("BEGIN IMMEDIATE;")
            last = conn.execute(
                "SELECT entry_hash FROM cite_ledger ORDER BY seq_id DESC LIMIT 1;"
            ).fetchone()
            prev_hash = str(last["entry_hash"]) if last is not None else GENESIS_HASH
            entry_hash = self._compute_entry_hash(
                prev_hash=prev_hash,
                entry_id=entry_id,
                config_hash=effective_hash,
                inspector_id=inspector_id,
                sea_zone=sea_zone,
                decision_status=decision_status,
                cited_clauses=cited_clauses,
                revoked_cite_count=revoked_cite_count,
                payload_json=payload_json,
            )
            cursor = conn.execute(
                """
                INSERT INTO cite_ledger
                (entry_id, prev_hash, entry_hash, config_hash, inspector_id, sea_zone,
                 decision_status, cited_clauses_json, revoked_cite_count, payload_json, created_at_utc)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                """,
                (
                    entry_id,
                    prev_hash,
                    entry_hash,
                    effective_hash,
                    inspector_id,
                    sea_zone,
                    decision_status,
                    cited_json,
                    int(revoked_cite_count),
                    payload_json,
                    now,
                ),
            )
            seq_id = int(cursor.lastrowid)
            conn.execute("COMMIT;")
        except Exception:
            conn.execute("ROLLBACK;")
            raise
        finally:
            conn.close()

        self._cached_snapshot = None
        return LedgerEntryRecord(
            seq_id=seq_id,
            entry_id=entry_id,
            prev_hash=prev_hash,
            entry_hash=entry_hash,
            config_hash=effective_hash,
            inspector_id=inspector_id,
            sea_zone=sea_zone,
            decision_status=decision_status,
            cited_clauses=tuple(cited_clauses),
            revoked_cite_count=int(revoked_cite_count),
            payload=json.loads(payload_json),
            created_at_utc=now,
        )

    def _read_rows_snapshot(self) -> list[Any]:
        """Read the entire ledger in one WAL read transaction.

        A concurrent append may commit between two independent SELECTs.  Opening one
        deferred transaction pins a consistent snapshot so the exported rows, the
        entry count, and the head hash all describe the same batch of records.
        """
        conn = open_wal_connection(self._db_path)
        try:
            conn.execute("BEGIN;")
            rows = conn.execute("SELECT * FROM cite_ledger ORDER BY seq_id ASC;").fetchall()
            conn.execute("COMMIT;")
            return rows
        except Exception:
            conn.execute("ROLLBACK;")
            raise
        finally:
            conn.close()

    def _rows_to_entries(self, rows: Sequence[Any]) -> list[LedgerEntryRecord]:
        return [
            LedgerEntryRecord(
                seq_id=int(r["seq_id"]),
                entry_id=str(r["entry_id"]),
                prev_hash=str(r["prev_hash"]),
                entry_hash=str(r["entry_hash"]),
                config_hash=str(r["config_hash"]),
                inspector_id=str(r["inspector_id"]),
                sea_zone=str(r["sea_zone"]),
                decision_status=str(r["decision_status"]),
                cited_clauses=tuple(json.loads(r["cited_clauses_json"])),
                revoked_cite_count=int(r["revoked_cite_count"]),
                payload=json.loads(r["payload_json"]),
                created_at_utc=str(r["created_at_utc"]),
            )
            for r in rows
        ]

    def _verify_rows(self, rows: Sequence[Any]) -> ChainVerificationResult:
        expected_prev = GENESIS_HASH
        broken: list[int] = []
        head_hash = GENESIS_HASH

        for row in rows:
            seq_id = int(row["seq_id"])
            cited = json.loads(row["cited_clauses_json"])
            recomputed = self._compute_entry_hash(
                prev_hash=str(row["prev_hash"]),
                entry_id=str(row["entry_id"]),
                config_hash=str(row["config_hash"]),
                inspector_id=str(row["inspector_id"]),
                sea_zone=str(row["sea_zone"]),
                decision_status=str(row["decision_status"]),
                cited_clauses=cited,
                revoked_cite_count=int(row["revoked_cite_count"]),
                payload_json=str(row["payload_json"]),
            )
            if str(row["prev_hash"]) != expected_prev or str(row["entry_hash"]) != recomputed:
                broken.append(seq_id)
            expected_prev = str(row["entry_hash"])
            head_hash = expected_prev

        valid = len(broken) == 0
        return ChainVerificationResult(
            valid=valid,
            total_entries=len(rows),
            broken_seq_ids=tuple(broken),
            head_hash=head_hash,
            reason_code="CHAIN_INTACT" if valid else "CHAIN_TAMPERED",
        )

    def list_entries(self) -> list[LedgerEntryRecord]:
        """Fetch all ledger entries in append order."""
        return self._rows_to_entries(self._read_rows_snapshot())

    def verify_chain(self) -> ChainVerificationResult:
        """Recompute every entry hash from genesis to detect tampering or broken links."""
        return self._verify_rows(self._read_rows_snapshot())

    def export_atomic_snapshot(self, export_path: str | Path) -> LedgerExportReceipt:
        """Verify chain integrity and export snapshot JSON atomically via os.replace.

        The receipt and the archived JSON are derived from a single read snapshot so
        that concurrent appends cannot make them describe different record batches.
        """
        rows = self._read_rows_snapshot()
        verification = self._verify_rows(rows)
        entries = self._rows_to_entries(rows)
        snapshot_doc = {
            "active_config_hash": self._active_config_hash,
            "chain_valid": verification.valid,
            "head_hash": verification.head_hash,
            "total_entries": len(entries),
            "entries": [
                {
                    "seq_id": e.seq_id,
                    "entry_id": e.entry_id,
                    "prev_hash": e.prev_hash,
                    "entry_hash": e.entry_hash,
                    "config_hash": e.config_hash,
                    "inspector_id": e.inspector_id,
                    "sea_zone": e.sea_zone,
                    "decision_status": e.decision_status,
                    "cited_clauses": list(e.cited_clauses),
                    "revoked_cite_count": e.revoked_cite_count,
                    "payload": e.payload,
                    "created_at_utc": e.created_at_utc,
                }
                for e in entries
            ],
        }
        written_path = atomic_write_json(export_path, snapshot_doc)
        self._cached_snapshot = snapshot_doc
        return LedgerExportReceipt(
            export_path=written_path,
            entry_count=len(entries),
            head_hash=verification.head_hash,
            config_hash=self._active_config_hash,
            chain_valid=verification.valid,
        )
