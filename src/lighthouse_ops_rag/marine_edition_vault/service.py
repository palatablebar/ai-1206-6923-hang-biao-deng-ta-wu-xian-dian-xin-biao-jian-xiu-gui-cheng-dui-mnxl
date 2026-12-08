"""SQLite WAL BEGIN IMMEDIATE edition vault with downstream config_hash invalidation broadcast."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable, Mapping

from lighthouse_ops_rag.beacon_cite_ledger.service import BeaconCiteLedgerService
from lighthouse_ops_rag.navaid_rev_resolver.service import NavaidRevResolverService
from lighthouse_ops_rag.sea_acl_pruner.service import SeaAclPrunerService
from lighthouse_ops_rag.wal_vault import (
    compute_config_hash,
    initialize_vault_schema,
    open_wal_connection,
    utc_now_iso,
)

from .contracts import (
    EditionMutationReceipt,
    EditionSnapshot,
    InvalidationReceipt,
    StaleEditionError,
)


class MarineEditionVaultService:
    """Manages regulation editions, notice revocations, rollbacks, and downstream cache invalidation."""

    def __init__(
        self,
        db_path: str | Path,
        initial_policy: Mapping[str, Any],
        initial_edition_id: str = "2026-Q4-NAVAID-01",
        initial_revoked_docs: Iterable[str] = (),
        acl_pruner: SeaAclPrunerService | None = None,
        rev_resolver: NavaidRevResolverService | None = None,
        cite_ledger: BeaconCiteLedgerService | None = None,
    ) -> None:
        self._db_path = Path(db_path)
        self._acl_pruner = acl_pruner
        self._rev_resolver = rev_resolver
        self._cite_ledger = cite_ledger
        self._bootstrap(dict(initial_policy), initial_edition_id, tuple(initial_revoked_docs))

    def bind_downstream(
        self,
        acl_pruner: SeaAclPrunerService | None = None,
        rev_resolver: NavaidRevResolverService | None = None,
        cite_ledger: BeaconCiteLedgerService | None = None,
    ) -> None:
        """Bind downstream services that must be invalidated whenever config_hash changes."""
        if acl_pruner is not None:
            self._acl_pruner = acl_pruner
        if rev_resolver is not None:
            self._rev_resolver = rev_resolver
        if cite_ledger is not None:
            self._cite_ledger = cite_ledger

    def _bootstrap(
        self,
        policy: dict[str, Any],
        edition_id: str,
        revoked_docs: tuple[str, ...],
    ) -> None:
        conn = open_wal_connection(self._db_path)
        try:
            initialize_vault_schema(conn)
            conn.execute("BEGIN IMMEDIATE;")
            row = conn.execute("SELECT * FROM edition_state WHERE id = 1;").fetchone()
            if row is None:
                cfg_hash = compute_config_hash(policy, edition_id, 1, revoked_docs)
                now = utc_now_iso()
                rev_json = json.dumps(sorted(set(revoked_docs)), ensure_ascii=False)
                pol_json = json.dumps(policy, ensure_ascii=False, sort_keys=True)
                conn.execute(
                    """
                    INSERT INTO edition_state
                    (id, active_version, active_edition_id, config_hash, revoked_docs_json, policy_json, updated_at_utc)
                    VALUES (1, ?, ?, ?, ?, ?, ?);
                    """,
                    (1, edition_id, cfg_hash, rev_json, pol_json, now),
                )
                conn.execute(
                    """
                    INSERT INTO edition_history
                    (version, edition_id, action, config_hash, revoked_docs_json, policy_json, operator_id, reason, created_at_utc)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?);
                    """,
                    (1, edition_id, "BOOTSTRAP", cfg_hash, rev_json, pol_json, "system", "initial seed", now),
                )
            conn.execute("COMMIT;")
        except Exception:
            conn.execute("ROLLBACK;")
            raise
        finally:
            conn.close()

        snap = self.get_active_state()
        self._broadcast_invalidation(snap.config_hash, snap.active_version, persist_log=False)

    def _row_to_snapshot(self, row: Any) -> EditionSnapshot:
        return EditionSnapshot(
            active_version=int(row["active_version"]),
            active_edition_id=str(row["active_edition_id"]),
            config_hash=str(row["config_hash"]),
            revoked_doc_ids=tuple(json.loads(row["revoked_docs_json"])),
            policy=json.loads(row["policy_json"]),
            updated_at_utc=str(row["updated_at_utc"]),
        )

    def get_active_state(self) -> EditionSnapshot:
        """Read currently committed regulation edition snapshot."""
        conn = open_wal_connection(self._db_path)
        try:
            row = conn.execute("SELECT * FROM edition_state WHERE id = 1;").fetchone()
            if row is None:
                raise RuntimeError("Edition state row missing")
            return self._row_to_snapshot(row)
        finally:
            conn.close()

    def _broadcast_invalidation(
        self, new_config_hash: str, edition_version: int, persist_log: bool = True
    ) -> tuple[InvalidationReceipt, ...]:
        receipts: list[InvalidationReceipt] = []
        for service in (self._acl_pruner, self._rev_resolver, self._cite_ledger):
            if service is None:
                continue
            raw = service.invalidate_cache(new_config_hash)
            receipts.append(
                InvalidationReceipt(
                    module=str(raw["module"]),
                    previous_config_hash=str(raw["previous_config_hash"]),
                    new_config_hash=str(raw["new_config_hash"]),
                    evicted_entries=int(raw["evicted_entries"]),
                    invalidation_count=int(raw["invalidation_count"]),
                )
            )
        if persist_log and receipts:
            conn = open_wal_connection(self._db_path)
            try:
                now = utc_now_iso()
                conn.execute("BEGIN IMMEDIATE;")
                for rec in receipts:
                    conn.execute(
                        """
                        INSERT INTO invalidation_log
                        (edition_version, config_hash, target_module, evicted_entries, recorded_at_utc)
                        VALUES (?, ?, ?, ?, ?);
                        """,
                        (edition_version, new_config_hash, rec.module, rec.evicted_entries, now),
                    )
                conn.execute("COMMIT;")
            except Exception:
                conn.execute("ROLLBACK;")
                raise
            finally:
                conn.close()
        return tuple(receipts)

    def _commit_mutation(
        self,
        *,
        expected_version: int,
        action: str,
        next_edition_id: str,
        next_revoked: tuple[str, ...],
        next_policy: dict[str, Any],
        operator_id: str,
        reason: str,
    ) -> EditionMutationReceipt:
        conn = open_wal_connection(self._db_path)
        try:
            conn.execute("BEGIN IMMEDIATE;")
            row = conn.execute("SELECT * FROM edition_state WHERE id = 1;").fetchone()
            if row is None:
                raise RuntimeError("Edition state uninitialized")
            actual_version = int(row["active_version"])
            if int(expected_version) != actual_version:
                conn.execute("ROLLBACK;")
                raise StaleEditionError(int(expected_version), actual_version)

            next_version = actual_version + 1
            dedup_revoked = tuple(sorted(set(next_revoked)))
            new_hash = compute_config_hash(next_policy, next_edition_id, next_version, dedup_revoked)
            now = utc_now_iso()
            rev_json = json.dumps(list(dedup_revoked), ensure_ascii=False)
            pol_json = json.dumps(next_policy, ensure_ascii=False, sort_keys=True)

            conn.execute(
                """
                UPDATE edition_state
                SET active_version = ?, active_edition_id = ?, config_hash = ?,
                    revoked_docs_json = ?, policy_json = ?, updated_at_utc = ?
                WHERE id = 1;
                """,
                (next_version, next_edition_id, new_hash, rev_json, pol_json, now),
            )
            conn.execute(
                """
                INSERT INTO edition_history
                (version, edition_id, action, config_hash, revoked_docs_json, policy_json, operator_id, reason, created_at_utc)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?);
                """,
                (next_version, next_edition_id, action, new_hash, rev_json, pol_json, operator_id, reason, now),
            )
            conn.execute("COMMIT;")
        except StaleEditionError:
            raise
        except Exception:
            conn.execute("ROLLBACK;")
            raise
        finally:
            conn.close()

        snapshot = EditionSnapshot(
            active_version=next_version,
            active_edition_id=next_edition_id,
            config_hash=new_hash,
            revoked_doc_ids=dedup_revoked,
            policy=next_policy,
            updated_at_utc=now,
        )
        receipts = self._broadcast_invalidation(new_hash, next_version, persist_log=True)
        return EditionMutationReceipt(
            action=action,
            snapshot=snapshot,
            invalidation_receipts=receipts,
        )

    def publish_edition(
        self,
        edition_id: str,
        expected_version: int,
        policy_patch: Mapping[str, Any] | None = None,
        revoked_doc_ids: Iterable[str] | None = None,
        operator_id: str = "chief_editor",
        reason: str = "publish regulation edition",
    ) -> EditionMutationReceipt:
        """Atomically publish a new regulation edition under BEGIN IMMEDIATE optimistic locking."""
        current = self.get_active_state()
        merged_policy = dict(current.policy)
        if policy_patch:
            for k, v in policy_patch.items():
                if isinstance(v, Mapping) and isinstance(merged_policy.get(k), Mapping):
                    nested = dict(merged_policy[k])
                    nested.update(v)
                    merged_policy[k] = nested
                else:
                    merged_policy[k] = v
        next_revoked = (
            tuple(revoked_doc_ids) if revoked_doc_ids is not None else current.revoked_doc_ids
        )
        return self._commit_mutation(
            expected_version=expected_version,
            action="PUBLISH",
            next_edition_id=edition_id,
            next_revoked=next_revoked,
            next_policy=merged_policy,
            operator_id=operator_id,
            reason=reason,
        )

    def revoke_notice(
        self,
        doc_id: str,
        expected_version: int,
        operator_id: str = "safety_officer",
        reason: str = "notice revoked",
    ) -> EditionMutationReceipt:
        """Atomically add a Notice to Mariners to the revoked set and broadcast cache invalidation."""
        current = self.get_active_state()
        next_revoked = tuple(sorted(set(current.revoked_doc_ids) | {doc_id}))
        return self._commit_mutation(
            expected_version=expected_version,
            action="REVOKE",
            next_edition_id=f"{current.active_edition_id}-REV-{doc_id}",
            next_revoked=next_revoked,
            next_policy=dict(current.policy),
            operator_id=operator_id,
            reason=reason,
        )

    def rollback_edition(
        self,
        target_version: int,
        expected_version: int,
        operator_id: str = "duty_commander",
        reason: str = "rollback edition",
    ) -> EditionMutationReceipt:
        """Rollback active edition state to a prior committed historical version."""
        conn = open_wal_connection(self._db_path)
        try:
            hist = conn.execute(
                "SELECT * FROM edition_history WHERE version = ?;", (int(target_version),)
            ).fetchone()
            if hist is None:
                raise KeyError(f"Target version {target_version} not found in history")
            target_edition_id = str(hist["edition_id"])
            target_revoked = tuple(json.loads(hist["revoked_docs_json"]))
            target_policy = json.loads(hist["policy_json"])
        finally:
            conn.close()

        return self._commit_mutation(
            expected_version=expected_version,
            action="ROLLBACK",
            next_edition_id=target_edition_id,
            next_revoked=target_revoked,
            next_policy=target_policy,
            operator_id=operator_id,
            reason=reason,
        )

    def list_history(self) -> list[dict[str, Any]]:
        """List chronological regulation edition history."""
        conn = open_wal_connection(self._db_path)
        try:
            rows = conn.execute("SELECT * FROM edition_history ORDER BY version ASC;").fetchall()
            return [
                {
                    "version": int(r["version"]),
                    "edition_id": str(r["edition_id"]),
                    "action": str(r["action"]),
                    "config_hash": str(r["config_hash"]),
                    "revoked_doc_ids": json.loads(r["revoked_docs_json"]),
                    "operator_id": str(r["operator_id"]),
                    "reason": str(r["reason"]),
                    "created_at_utc": str(r["created_at_utc"]),
                }
                for r in rows
            ]
        finally:
            conn.close()

    def list_invalidation_logs(self) -> list[dict[str, Any]]:
        """Return persisted downstream cache invalidation receipts."""
        conn = open_wal_connection(self._db_path)
        try:
            rows = conn.execute("SELECT * FROM invalidation_log ORDER BY id ASC;").fetchall()
            return [
                {
                    "id": int(r["id"]),
                    "edition_version": int(r["edition_version"]),
                    "config_hash": str(r["config_hash"]),
                    "target_module": str(r["target_module"]),
                    "evicted_entries": int(r["evicted_entries"]),
                    "recorded_at_utc": str(r["recorded_at_utc"]),
                }
                for r in rows
            ]
        finally:
            conn.close()
