"""Data contracts for SHA-256 hash-chained beacon maintenance citation ledger."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class LedgerEntryRecord:
    """Single immutable audit entry in the lighthouse maintenance citation hash chain."""

    seq_id: int
    entry_id: str
    prev_hash: str
    entry_hash: str
    config_hash: str
    inspector_id: str
    sea_zone: str
    decision_status: str
    cited_clauses: tuple[str, ...]
    revoked_cite_count: int
    payload: dict[str, object]
    created_at_utc: str


@dataclass(frozen=True)
class ChainVerificationResult:
    """Integrity audit report across all persisted ledger entries."""

    valid: bool
    total_entries: int
    broken_seq_ids: tuple[int, ...]
    head_hash: str
    reason_code: str


@dataclass(frozen=True)
class LedgerExportReceipt:
    """Confirmation of atomic os.replace JSON snapshot export."""

    export_path: str
    entry_count: int
    head_hash: str
    config_hash: str
    chain_valid: bool
