"""Pre-retrieval sea-area ACL pruning, UTC half-open [start, end) validation, and cache control."""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
from typing import Mapping, Sequence

from .contracts import (
    AclPruneReport,
    InspectorContext,
    NavaidClauseRecord,
    WindowOverlapDiagnostic,
)

DEFAULT_CLEARANCE_HIERARCHY: dict[str, int] = {
    "PUBLIC_COASTAL": 1,
    "REGIONAL_CREW": 2,
    "SENIOR_INSPECTOR": 3,
    "RESTRICTED_COMMAND": 4,
}


def parse_utc_epoch(ts: str | int | float) -> int:
    """Parse an ISO-8601 timestamp (Z or offset) or numeric epoch into UTC integer seconds."""
    if isinstance(ts, (int, float)):
        return int(ts)
    raw = str(ts).strip()
    if raw.endswith("Z"):
        raw = raw[:-1] + "+00:00"
    dt = datetime.fromisoformat(raw)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    else:
        dt = dt.astimezone(timezone.utc)
    return int(dt.timestamp())


def is_within_half_open(query_epoch: int, start_epoch: int, end_epoch: int) -> bool:
    """Check strict half-open membership start_epoch <= query_epoch < end_epoch."""
    if end_epoch <= start_epoch:
        return False
    return start_epoch <= query_epoch < end_epoch


class SeaAclPrunerService:
    """Enforces sea-zone/station ACL and notice effective windows strictly prior to retrieval."""

    def __init__(
        self,
        clearance_hierarchy: Mapping[str, int] | None = None,
        initial_config_hash: str = "seed-v1",
    ) -> None:
        self._clearance = dict(clearance_hierarchy or DEFAULT_CLEARANCE_HIERARCHY)
        self._active_config_hash = initial_config_hash
        self._pruned_cache: dict[tuple[str, str, int, str], AclPruneReport] = {}
        self._invalidation_count = 0

    @property
    def active_config_hash(self) -> str:
        """Return currently bound configuration digest."""
        return self._active_config_hash

    @property
    def invalidation_count(self) -> int:
        """Return number of cache invalidations triggered by upstream policy/edition updates."""
        return self._invalidation_count

    def invalidate_cache(self, new_config_hash: str) -> dict[str, object]:
        """Clear cached pre-pruned ACL views and bind the new config_hash."""
        evicted = len(self._pruned_cache)
        self._pruned_cache.clear()
        previous = self._active_config_hash
        self._active_config_hash = new_config_hash
        self._invalidation_count += 1
        return {
            "module": "sea_acl_pruner",
            "previous_config_hash": previous,
            "new_config_hash": new_config_hash,
            "evicted_entries": evicted,
            "invalidation_count": self._invalidation_count,
        }

    def get_cache_stats(self) -> dict[str, object]:
        """Return cache telemetry for auditing and cache-invalidation verification."""
        return {
            "active_config_hash": self._active_config_hash,
            "cached_views": len(self._pruned_cache),
            "invalidation_count": self._invalidation_count,
        }

    def _inspector_rank(self, tier: str) -> int:
        return self._clearance.get(tier, 0)

    def _is_acl_authorized(
        self, clause: NavaidClauseRecord, inspector: InspectorContext
    ) -> bool:
        if clause.sea_zone not in inspector.allowed_sea_zones:
            return False
        if self._inspector_rank(inspector.clearance_tier) < self._inspector_rank(
            clause.required_tier
        ):
            return False
        if inspector.allowed_stations:
            if not set(clause.station_ids).intersection(inspector.allowed_stations):
                return False
        return True

    def detect_window_overlaps(
        self, clauses: Sequence[NavaidClauseRecord]
    ) -> tuple[WindowOverlapDiagnostic, ...]:
        """Detect strictly overlapping [start, end) intervals among active notices in the same scope."""
        by_scope: dict[tuple[str, str], list[tuple[str, int, int]]] = {}
        for clause in clauses:
            if clause.status != "ACTIVE":
                continue
            start_ep = parse_utc_epoch(clause.effective_start_utc)
            end_ep = parse_utc_epoch(clause.effective_end_utc)
            if end_ep <= start_ep:
                continue
            key = (clause.sea_zone, clause.beacon_type)
            by_scope.setdefault(key, []).append((clause.doc_id, start_ep, end_ep))

        diagnostics: list[WindowOverlapDiagnostic] = []
        for (sea_zone, beacon_type), entries in sorted(by_scope.items()):
            entries_sorted = sorted(entries, key=lambda item: (item[1], item[2], item[0]))
            for i in range(len(entries_sorted)):
                doc_a, s_a, e_a = entries_sorted[i]
                for j in range(i + 1, len(entries_sorted)):
                    doc_b, s_b, e_b = entries_sorted[j]
                    if doc_a == doc_b:
                        continue
                    ov_start = max(s_a, s_b)
                    ov_end = min(e_a, e_b)
                    if ov_start < ov_end:
                        diagnostics.append(
                            WindowOverlapDiagnostic(
                                doc_a=doc_a,
                                doc_b=doc_b,
                                scope_key=f"{sea_zone}:{beacon_type}",
                                overlap_start_epoch=ov_start,
                                overlap_end_epoch=ov_end,
                            )
                        )
        return tuple(diagnostics)

    def _corpus_fingerprint(self, clauses: Sequence[NavaidClauseRecord]) -> str:
        raw = "|".join(
            f"{c.clause_id}:{c.status}:{c.sea_zone}:{c.required_tier}:{c.effective_start_utc}:{c.effective_end_utc}"
            for c in sorted(clauses, key=lambda item: item.clause_id)
        )
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]

    def _inspector_fingerprint(self, inspector: InspectorContext) -> str:
        zones = ",".join(sorted(inspector.allowed_sea_zones))
        stations = ",".join(sorted(inspector.allowed_stations))
        raw = f"{inspector.inspector_id}|{inspector.clearance_tier}|{zones}|{stations}"
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]

    def prune_before_retrieval(
        self,
        clauses: Sequence[NavaidClauseRecord],
        inspector: InspectorContext,
        config_hash: str | None = None,
    ) -> AclPruneReport:
        """Filter corpus by ACL and strict [start, end) window before any scoring occurs."""
        effective_hash = config_hash or self._active_config_hash
        if effective_hash != self._active_config_hash:
            self.invalidate_cache(effective_hash)

        query_epoch = parse_utc_epoch(inspector.query_utc)
        cache_key = (
            effective_hash,
            self._inspector_fingerprint(inspector),
            query_epoch,
            self._corpus_fingerprint(clauses),
        )
        cached = self._pruned_cache.get(cache_key)
        if cached is not None:
            return AclPruneReport(
                authorized_clauses=cached.authorized_clauses,
                pruned_acl_count=cached.pruned_acl_count,
                pruned_window_count=cached.pruned_window_count,
                pruned_acl_doc_ids=cached.pruned_acl_doc_ids,
                pruned_window_doc_ids=cached.pruned_window_doc_ids,
                overlap_diagnostics=cached.overlap_diagnostics,
                config_hash=cached.config_hash,
                cache_hit=True,
                leaked_unauthorized_ids=cached.leaked_unauthorized_ids,
            )

        authorized: list[NavaidClauseRecord] = []
        pruned_acl_docs: list[str] = []
        pruned_win_docs: list[str] = []

        for clause in clauses:
            if not self._is_acl_authorized(clause, inspector):
                pruned_acl_docs.append(clause.doc_id)
                continue
            start_ep = parse_utc_epoch(clause.effective_start_utc)
            end_ep = parse_utc_epoch(clause.effective_end_utc)
            if not is_within_half_open(query_epoch, start_ep, end_ep):
                pruned_win_docs.append(clause.doc_id)
                continue
            authorized.append(clause)

        overlaps = self.detect_window_overlaps(authorized)
        leaked = tuple(
            c.doc_id for c in authorized if not self._is_acl_authorized(c, inspector)
        )
        report = AclPruneReport(
            authorized_clauses=tuple(authorized),
            pruned_acl_count=len(pruned_acl_docs),
            pruned_window_count=len(pruned_win_docs),
            pruned_acl_doc_ids=tuple(pruned_acl_docs),
            pruned_window_doc_ids=tuple(pruned_win_docs),
            overlap_diagnostics=overlaps,
            config_hash=effective_hash,
            cache_hit=False,
            leaked_unauthorized_ids=leaked,
        )
        self._pruned_cache[cache_key] = report
        return report
