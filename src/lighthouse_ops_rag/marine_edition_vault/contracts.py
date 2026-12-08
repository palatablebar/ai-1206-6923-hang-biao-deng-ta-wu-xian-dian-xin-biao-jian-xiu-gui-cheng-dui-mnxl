"""Contracts for maritime regulation edition vault and optimistic locking."""

from __future__ import annotations

from dataclasses import dataclass


class StaleEditionError(RuntimeError):
    """Raised when an edition publish, revoke, or rollback uses a stale expected_version."""

    def __init__(self, expected_version: int, actual_version: int) -> None:
        self.expected_version = expected_version
        self.actual_version = actual_version
        self.reason_code = "STALE_EDITION_CONFLICT"
        super().__init__(
            f"Stale edition expected_version={expected_version}, active_version={actual_version}"
        )


@dataclass(frozen=True)
class InvalidationReceipt:
    """Cache invalidation confirmation emitted by a downstream module."""

    module: str
    previous_config_hash: str
    new_config_hash: str
    evicted_entries: int
    invalidation_count: int


@dataclass(frozen=True)
class EditionSnapshot:
    """Active persisted regulation edition state."""

    active_version: int
    active_edition_id: str
    config_hash: str
    revoked_doc_ids: tuple[str, ...]
    policy: dict[str, object]
    updated_at_utc: str


@dataclass(frozen=True)
class EditionMutationReceipt:
    """Result of an atomic edition publish, revocation, or rollback transaction."""

    action: str
    snapshot: EditionSnapshot
    invalidation_receipts: tuple[InvalidationReceipt, ...]
    reason_code: str = "EDITION_COMMITTED"
