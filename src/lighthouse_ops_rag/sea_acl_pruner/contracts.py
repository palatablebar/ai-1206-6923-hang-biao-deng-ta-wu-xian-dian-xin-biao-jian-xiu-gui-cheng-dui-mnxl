"""Contracts for sea-area ACL pruning and Notice-to-Mariners effective window verification."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class InspectorContext:
    """Maritime aids-to-navigation inspector credentials and query timestamp."""

    inspector_id: str
    allowed_sea_zones: tuple[str, ...]
    allowed_stations: tuple[str, ...] = ()
    clearance_tier: str = "PUBLIC_COASTAL"
    query_utc: str = "2026-08-15T12:00:00Z"


@dataclass(frozen=True)
class NavaidClauseRecord:
    """Single lighthouse or radio-beacon regulation clause with ACL and effective window."""

    doc_id: str
    clause_id: str
    title: str
    body: str
    sea_zone: str
    station_ids: tuple[str, ...]
    required_tier: str
    beacon_type: str
    effective_start_utc: str
    effective_end_utc: str
    status: str = "ACTIVE"
    supersedes: tuple[str, ...] = ()
    superseded_by: str | None = None
    edition_version: int = 1
    signal_profile: tuple[float, ...] = (0.5, 0.5, 0.5, 0.5, 0.5, 0.5)

    @classmethod
    def from_dict(cls, payload: dict) -> NavaidClauseRecord:
        """Construct a clause record from a policy/corpus JSON object."""
        return cls(
            doc_id=str(payload["doc_id"]),
            clause_id=str(payload["clause_id"]),
            title=str(payload.get("title", "")),
            body=str(payload.get("body", "")),
            sea_zone=str(payload["sea_zone"]),
            station_ids=tuple(str(s) for s in payload.get("station_ids", ())),
            required_tier=str(payload.get("required_tier", "PUBLIC_COASTAL")),
            beacon_type=str(payload.get("beacon_type", "RACON")),
            effective_start_utc=str(payload["effective_start_utc"]),
            effective_end_utc=str(payload["effective_end_utc"]),
            status=str(payload.get("status", "ACTIVE")),
            supersedes=tuple(str(s) for s in payload.get("supersedes", ())),
            superseded_by=payload.get("superseded_by"),
            edition_version=int(payload.get("edition_version", 1)),
            signal_profile=tuple(float(x) for x in payload.get("signal_profile", (0.5,) * 6)),
        )


@dataclass(frozen=True)
class WindowOverlapDiagnostic:
    """Diagnostic emitted when two active notices overlap in [start, end) within the same scope."""

    doc_a: str
    doc_b: str
    scope_key: str
    overlap_start_epoch: int
    overlap_end_epoch: int
    reason_code: str = "TIME_WINDOW_OVERLAP"


@dataclass(frozen=True)
class AclPruneReport:
    """Result of pre-retrieval sea-area ACL and half-open effective window pruning."""

    authorized_clauses: tuple[NavaidClauseRecord, ...]
    pruned_acl_count: int
    pruned_window_count: int
    pruned_acl_doc_ids: tuple[str, ...]
    pruned_window_doc_ids: tuple[str, ...]
    overlap_diagnostics: tuple[WindowOverlapDiagnostic, ...]
    config_hash: str
    cache_hit: bool
    leaked_unauthorized_ids: tuple[str, ...] = field(default=())
