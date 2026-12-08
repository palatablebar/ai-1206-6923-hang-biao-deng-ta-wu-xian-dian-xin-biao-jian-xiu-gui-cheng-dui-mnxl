"""SQLite WAL persistence primitives, optimistic lock helpers, and atomic JSON snapshot IO."""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sqlite3
from typing import Iterable, Mapping


def utc_now_iso() -> str:
    """Return current UTC timestamp in ISO-8601 Z format."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def open_wal_connection(db_path: str | Path) -> sqlite3.Connection:
    """Open a SQLite connection configured with WAL mode and busy timeout."""
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path), isolation_level=None, timeout=10.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA synchronous=NORMAL;")
    conn.execute("PRAGMA foreign_keys=ON;")
    conn.execute("PRAGMA busy_timeout=5000;")
    return conn


def initialize_vault_schema(conn: sqlite3.Connection) -> None:
    """Create schema tables for edition state, history, cache invalidation logs, and cite ledger."""
    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS edition_state (
            id INTEGER PRIMARY KEY CHECK (id = 1),
            active_version INTEGER NOT NULL,
            active_edition_id TEXT NOT NULL,
            config_hash TEXT NOT NULL,
            revoked_docs_json TEXT NOT NULL,
            policy_json TEXT NOT NULL,
            updated_at_utc TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS edition_history (
            version INTEGER PRIMARY KEY,
            edition_id TEXT NOT NULL,
            action TEXT NOT NULL,
            config_hash TEXT NOT NULL,
            revoked_docs_json TEXT NOT NULL,
            policy_json TEXT NOT NULL,
            operator_id TEXT NOT NULL,
            reason TEXT NOT NULL,
            created_at_utc TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS invalidation_log (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            edition_version INTEGER NOT NULL,
            config_hash TEXT NOT NULL,
            target_module TEXT NOT NULL,
            evicted_entries INTEGER NOT NULL,
            recorded_at_utc TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS cite_ledger (
            seq_id INTEGER PRIMARY KEY AUTOINCREMENT,
            entry_id TEXT NOT NULL UNIQUE,
            prev_hash TEXT NOT NULL,
            entry_hash TEXT NOT NULL,
            config_hash TEXT NOT NULL,
            inspector_id TEXT NOT NULL,
            sea_zone TEXT NOT NULL,
            decision_status TEXT NOT NULL,
            cited_clauses_json TEXT NOT NULL,
            revoked_cite_count INTEGER NOT NULL,
            payload_json TEXT NOT NULL,
            created_at_utc TEXT NOT NULL
        );
        """
    )


def compute_config_hash(
    policy: Mapping[str, object],
    edition_id: str,
    edition_version: int,
    revoked_doc_ids: Iterable[str],
) -> str:
    """Compute deterministic SHA-256 configuration digest across policy, edition, and revocations."""
    canonical_payload = {
        "edition_id": edition_id,
        "edition_version": int(edition_version),
        "revoked_doc_ids": sorted({str(d) for d in revoked_doc_ids}),
        "policy": policy,
    }
    encoded = json.dumps(canonical_payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()[:24]


def atomic_write_json(target_path: str | Path, payload: object) -> str:
    """Atomically write JSON via a same-directory temp file, fsync, and os.replace."""
    target = Path(target_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target.parent / f".{target.name}.{os.getpid()}.tmp"
    serialized = json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=False) + "\n"
    try:
        with open(tmp_path, "w", encoding="utf-8") as handle:
            handle.write(serialized)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, target)
    finally:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
    return str(target)
