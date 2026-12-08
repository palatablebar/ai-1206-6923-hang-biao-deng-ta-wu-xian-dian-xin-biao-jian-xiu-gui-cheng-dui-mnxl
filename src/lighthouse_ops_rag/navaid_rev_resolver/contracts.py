"""Contracts for regulation revision inheritance resolution and Tarjan cycle diagnostics."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class RevisionNode:
    """Revision graph node representing a lighthouse regulation or Notice to Mariners."""

    doc_id: str
    status: str
    edition_version: int = 1
    supersedes: tuple[str, ...] = ()
    superseded_by: str | None = None


@dataclass(frozen=True)
class CycleDiagnostic:
    """Cycle or self-loop detected in regulation revision inheritance edges."""

    cycle_nodes: tuple[str, ...]
    edge_path: tuple[str, ...]
    reason_code: str = "REVISION_CYCLE_DETECTED"


@dataclass(frozen=True)
class RevisionResolutionResult:
    """Resolved active document lineage after cycle isolation and revocation suppression."""

    effective_doc_ids: tuple[str, ...]
    suppressed_revoked_ids: tuple[str, ...]
    suppressed_superseded_ids: tuple[str, ...]
    quarantined_cycle_ids: tuple[str, ...]
    cycle_diagnostics: tuple[CycleDiagnostic, ...]
    topological_order: tuple[str, ...]
    config_hash: str
    cache_hit: bool
