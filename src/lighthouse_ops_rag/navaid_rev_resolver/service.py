"""Tarjan SCC revision cycle resolver and strict revocation/supersession suppression."""

from __future__ import annotations

import hashlib
from typing import Iterable, Sequence

from .contracts import (
    CycleDiagnostic,
    RevisionNode,
    RevisionResolutionResult,
)


class NavaidRevResolverService:
    """Resolves active navaid regulations via Tarjan SCC cycle isolation and revocation filtering."""

    def __init__(self, initial_config_hash: str = "seed-v1") -> None:
        self._active_config_hash = initial_config_hash
        self._lineage_cache: dict[tuple[str, str], RevisionResolutionResult] = {}
        self._invalidation_count = 0

    @property
    def active_config_hash(self) -> str:
        """Return currently bound configuration digest."""
        return self._active_config_hash

    @property
    def invalidation_count(self) -> int:
        """Return number of cache invalidations triggered."""
        return self._invalidation_count

    def invalidate_cache(self, new_config_hash: str) -> dict[str, object]:
        """Clear cached revision lineage graphs and update active config_hash."""
        evicted = len(self._lineage_cache)
        self._lineage_cache.clear()
        previous = self._active_config_hash
        self._active_config_hash = new_config_hash
        self._invalidation_count += 1
        return {
            "module": "navaid_rev_resolver",
            "previous_config_hash": previous,
            "new_config_hash": new_config_hash,
            "evicted_entries": evicted,
            "invalidation_count": self._invalidation_count,
        }

    def get_cache_stats(self) -> dict[str, object]:
        """Return cache telemetry for auditing."""
        return {
            "active_config_hash": self._active_config_hash,
            "cached_lineages": len(self._lineage_cache),
            "invalidation_count": self._invalidation_count,
        }

    def _build_adjacency(
        self, nodes: Sequence[RevisionNode]
    ) -> tuple[dict[str, RevisionNode], dict[str, set[str]]]:
        node_map: dict[str, RevisionNode] = {}
        adj: dict[str, set[str]] = {}
        for node in nodes:
            node_map[node.doc_id] = node
            adj.setdefault(node.doc_id, set())

        for node in nodes:
            for older_id in node.supersedes:
                adj.setdefault(node.doc_id, set()).add(older_id)
                adj.setdefault(older_id, set())
            if node.superseded_by:
                adj.setdefault(node.superseded_by, set()).add(node.doc_id)
                adj.setdefault(node.doc_id, set())
        return node_map, adj

    def _tarjan_scc(self, adj: dict[str, set[str]]) -> list[list[str]]:
        """Iterative Tarjan's strongly connected components algorithm (stack-overflow safe)."""
        index_counter = 0
        indices: dict[str, int] = {}
        lowlink: dict[str, int] = {}
        on_stack: set[str] = set()
        tarjan_stack: list[str] = []
        sccs: list[list[str]] = []

        for start in sorted(adj):
            if start in indices:
                continue
            call_stack: list[tuple[str, list[str], int]] = [
                (start, sorted(adj.get(start, ())), 0)
            ]
            indices[start] = index_counter
            lowlink[start] = index_counter
            index_counter += 1
            tarjan_stack.append(start)
            on_stack.add(start)

            while call_stack:
                v, neighbors, n_idx = call_stack[-1]
                if n_idx < len(neighbors):
                    w = neighbors[n_idx]
                    call_stack[-1] = (v, neighbors, n_idx + 1)
                    if w not in indices:
                        indices[w] = index_counter
                        lowlink[w] = index_counter
                        index_counter += 1
                        tarjan_stack.append(w)
                        on_stack.add(w)
                        call_stack.append((w, sorted(adj.get(w, ())), 0))
                    elif w in on_stack:
                        lowlink[v] = min(lowlink[v], indices[w])
                else:
                    call_stack.pop()
                    if call_stack:
                        parent = call_stack[-1][0]
                        lowlink[parent] = min(lowlink[parent], lowlink[v])
                    if lowlink[v] == indices[v]:
                        comp: list[str] = []
                        while True:
                            member = tarjan_stack.pop()
                            on_stack.remove(member)
                            comp.append(member)
                            if member == v:
                                break
                        sccs.append(sorted(comp))
        return sccs

    def _extract_cycle_path(self, comp: Sequence[str], adj: dict[str, set[str]]) -> tuple[str, ...]:
        comp_set = set(comp)
        if len(comp) == 1:
            node = comp[0]
            return (node, node)
        start = comp[0]
        path = [start]
        visited = {start}
        curr = start
        for _ in range(len(comp) + 1):
            candidates = sorted(adj.get(curr, ()) & comp_set)
            if not candidates:
                break
            if start in candidates and len(path) > 1:
                path.append(start)
                break
            nxt = next((c for c in candidates if c not in visited), candidates[0])
            path.append(nxt)
            if nxt == start:
                break
            visited.add(nxt)
            curr = nxt
        return tuple(path)

    def _kahn_topological_order(
        self, valid_ids: Iterable[str], adj: dict[str, set[str]]
    ) -> tuple[str, ...]:
        valid_set = set(valid_ids)
        indegree: dict[str, int] = {nid: 0 for nid in valid_set}
        for u in valid_set:
            for v in adj.get(u, ()):
                if v in valid_set and u != v:
                    indegree[v] += 1
        queue = sorted(nid for nid, deg in indegree.items() if deg == 0)
        order: list[str] = []
        while queue:
            u = queue.pop(0)
            order.append(u)
            for v in sorted(adj.get(u, ())):
                if v in valid_set and u != v:
                    indegree[v] -= 1
                    if indegree[v] == 0:
                        queue.append(v)
            queue.sort()
        return tuple(order)

    def _fingerprint(
        self, nodes: Sequence[RevisionNode], revoked_overrides: set[str]
    ) -> str:
        part_nodes = "|".join(
            f"{n.doc_id}:{n.status}:{n.edition_version}:{','.join(n.supersedes)}:{n.superseded_by}"
            for n in sorted(nodes, key=lambda item: item.doc_id)
        )
        part_rev = ",".join(sorted(revoked_overrides))
        return hashlib.sha256(f"{part_nodes}#{part_rev}".encode("utf-8")).hexdigest()[:16]

    def resolve_lineage(
        self,
        nodes: Sequence[RevisionNode],
        revoked_override_ids: Iterable[str] = (),
        config_hash: str | None = None,
    ) -> RevisionResolutionResult:
        """Detect cycles via Tarjan SCC and filter out revoked, superseded, and cyclic docs."""
        effective_hash = config_hash or self._active_config_hash
        if effective_hash != self._active_config_hash:
            self.invalidate_cache(effective_hash)

        revoked_set = set(revoked_override_ids)
        cache_key = (effective_hash, self._fingerprint(nodes, revoked_set))
        cached = self._lineage_cache.get(cache_key)
        if cached is not None:
            return RevisionResolutionResult(
                effective_doc_ids=cached.effective_doc_ids,
                suppressed_revoked_ids=cached.suppressed_revoked_ids,
                suppressed_superseded_ids=cached.suppressed_superseded_ids,
                quarantined_cycle_ids=cached.quarantined_cycle_ids,
                cycle_diagnostics=cached.cycle_diagnostics,
                topological_order=cached.topological_order,
                config_hash=cached.config_hash,
                cache_hit=True,
            )

        node_map, adj = self._build_adjacency(nodes)
        sccs = self._tarjan_scc(adj)

        cycle_diagnostics: list[CycleDiagnostic] = []
        quarantined_cycles: set[str] = set()
        for comp in sccs:
            is_self_loop = len(comp) == 1 and comp[0] in adj.get(comp[0], ())
            if len(comp) > 1 or is_self_loop:
                quarantined_cycles.update(comp)
                cycle_diagnostics.append(
                    CycleDiagnostic(
                        cycle_nodes=tuple(comp),
                        edge_path=self._extract_cycle_path(comp, adj),
                    )
                )

        # Also isolate any node whose supersedes target is inside a cycle
        changed = True
        while changed:
            changed = False
            for doc_id, targets in adj.items():
                if doc_id not in quarantined_cycles and (targets & quarantined_cycles):
                    quarantined_cycles.add(doc_id)
                    changed = True

        superseded_targets: set[str] = set()
        for doc_id, targets in adj.items():
            if doc_id in quarantined_cycles:
                continue
            node = node_map.get(doc_id)
            if node and node.status not in {"REVOKED", "DRAFT"} and doc_id not in revoked_set:
                superseded_targets.update(targets)

        effective_docs: list[str] = []
        suppressed_revoked: list[str] = []
        suppressed_superseded: list[str] = []

        for doc_id in sorted(node_map):
            node = node_map[doc_id]
            if doc_id in quarantined_cycles:
                continue
            if node.status == "REVOKED" or doc_id in revoked_set:
                suppressed_revoked.append(doc_id)
                continue
            if (
                node.status == "SUPERSEDED"
                or node.superseded_by is not None
                or doc_id in superseded_targets
            ):
                suppressed_superseded.append(doc_id)
                continue
            if node.status == "ACTIVE":
                effective_docs.append(doc_id)

        topo = self._kahn_topological_order(effective_docs, adj)
        result = RevisionResolutionResult(
            effective_doc_ids=tuple(effective_docs),
            suppressed_revoked_ids=tuple(sorted(suppressed_revoked)),
            suppressed_superseded_ids=tuple(sorted(suppressed_superseded)),
            quarantined_cycle_ids=tuple(sorted(quarantined_cycles)),
            cycle_diagnostics=tuple(cycle_diagnostics),
            topological_order=topo,
            config_hash=effective_hash,
            cache_hit=False,
        )
        self._lineage_cache[cache_key] = result
        return result
