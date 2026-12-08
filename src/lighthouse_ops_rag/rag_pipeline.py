"""End-to-end orchestration pipeline wiring all eight lighthouse RAG subpackages."""

from __future__ import annotations

from dataclasses import asdict, replace
import json
import os
from pathlib import Path
import tempfile
from typing import Any, Mapping, Sequence
import uuid

from lighthouse_ops_rag.beacon_cite_ledger import BeaconCiteLedgerService
from lighthouse_ops_rag.beacon_clause_fuser import (
    BeaconClauseFuserService,
    ClauseCandidate,
)
from lighthouse_ops_rag.beacon_dialog_lexer import (
    BeaconDialogLexerService,
    RawDialogTurn,
)
from lighthouse_ops_rag.marine_edition_vault import (
    EditionMutationReceipt,
    MarineEditionVaultService,
)
from lighthouse_ops_rag.navaid_rag_eval import (
    EvalProbeCase,
    NavaidRagEvalService,
)
from lighthouse_ops_rag.navaid_rev_resolver import (
    NavaidRevResolverService,
    RevisionNode,
)
from lighthouse_ops_rag.optic_ground_check import (
    GroundingReport,
    OpticGroundCheckService,
    SupportingClause,
)
from lighthouse_ops_rag.sea_acl_pruner import (
    InspectorContext,
    NavaidClauseRecord,
    SeaAclPrunerService,
)


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def load_json_file(path: str | Path) -> dict[str, Any]:
    """Load UTF-8 JSON file from disk."""
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


class LighthouseOpsRagPipeline:
    """Coordinates dialog lexing, pre-retrieval ACL pruning, revision DAG, RRF, grounding, and ledger."""

    def __init__(
        self,
        db_path: str | Path | None = None,
        policy_path: str | Path | None = None,
        corpus_path: str | Path | None = None,
        export_path: str | Path | None = None,
    ) -> None:
        root = _repo_root()
        resolved_policy_path = Path(
            policy_path or os.environ.get("LIGHTHOUSE_RAG_POLICY_PATH") or (root / "configs" / "beacon_rag_policy.json")
        )
        resolved_corpus_path = Path(
            corpus_path or os.environ.get("LIGHTHOUSE_RAG_CORPUS_PATH") or (root / "configs" / "navaid_corpus_seed.json")
        )
        default_db = Path(tempfile.gettempdir()) / "lighthouse_ops_rag.sqlite3"
        default_export = Path(tempfile.gettempdir()) / "lighthouse_ledger_snapshot.json"
        self.db_path = Path(db_path or os.environ.get("LIGHTHOUSE_RAG_DB_PATH") or default_db)
        self.export_path = Path(
            export_path or os.environ.get("LIGHTHOUSE_RAG_LEDGER_EXPORT_PATH") or default_export
        )

        self.policy: dict[str, Any] = load_json_file(resolved_policy_path)
        corpus_payload = load_json_file(resolved_corpus_path)
        self.corpus_edition: str = str(corpus_payload.get("corpus_edition", "2026-Q4-NAVAID-01"))
        self.clauses: list[NavaidClauseRecord] = [
            NavaidClauseRecord.from_dict(item) for item in corpus_payload.get("documents", [])
        ]

        ret_cfg = self.policy.get("retrieval", {})
        grd_cfg = self.policy.get("grounding", {})

        self.dialog_lexer = BeaconDialogLexerService()
        self.acl_pruner = SeaAclPrunerService(
            clearance_hierarchy=self.policy.get("clearance_hierarchy")
        )
        self.rev_resolver = NavaidRevResolverService()
        self.clause_fuser = BeaconClauseFuserService(
            bm25_k1=float(ret_cfg.get("bm25_k1", 1.45)),
            bm25_b=float(ret_cfg.get("bm25_b", 0.72)),
            rrf_k=float(ret_cfg.get("rrf_k", 60.0)),
            bm25_weight=float(ret_cfg.get("bm25_weight", 0.58)),
            vector_weight=float(ret_cfg.get("vector_weight", 0.42)),
            ips_decay_gamma=float(ret_cfg.get("ips_decay_gamma", 0.68)),
        )
        self.ground_check = OpticGroundCheckService(
            temperature=float(grd_cfg.get("temperature", 1.35)),
            free_energy_max=float(grd_cfg.get("free_energy_max", -1.15)),
            min_calibrated_prob=float(grd_cfg.get("min_calibrated_prob", 0.36)),
            min_domain_overlap=float(grd_cfg.get("min_domain_overlap", 0.12)),
            min_sentence_support=float(grd_cfg.get("min_sentence_support", 0.22)),
            domain_terms=self.policy.get("domain_keywords"),
        )
        self.cite_ledger = BeaconCiteLedgerService(self.db_path)
        self.edition_vault = MarineEditionVaultService(
            db_path=self.db_path,
            initial_policy=self.policy,
            initial_edition_id=self.corpus_edition,
            initial_revoked_docs=(),
            acl_pruner=self.acl_pruner,
            rev_resolver=self.rev_resolver,
            cite_ledger=self.cite_ledger,
        )
        self.evaluator = NavaidRagEvalService()

    def run_inspection_query(
        self,
        session_id: str,
        turns: Sequence[RawDialogTurn],
        inspector: InspectorContext,
        extra_clauses: Sequence[NavaidClauseRecord] = (),
        candidate_sentences: Sequence[str] | None = None,
        query_signal_profile: Sequence[float] | None = None,
        top_k: int | None = None,
        entry_id: str | None = None,
    ) -> dict[str, Any]:
        """Execute full pre-pruned RAG pipeline and record tamper-evident citation ledger entry."""
        if not turns:
            raise ValueError("At least one dialog turn is required")

        _, lexed_turns = self.dialog_lexer.lex_conversation(session_id, turns)
        final_turn = lexed_turns[-1]
        active_snap = self.edition_vault.get_active_state()

        all_clauses = list(self.clauses) + list(extra_clauses)

        decision = "EMIT_CHECKLIST"
        clarification: dict[str, Any] | None = None

        # A colloquial device name that can denote several beacon families must be
        # pinned down before retrieval, otherwise the checklist cites the wrong
        # readings.  Unique antecedents from earlier turns or the authorized scope
        # let the follow-up skip the question.
        if final_turn.clarification_required:
            unresolved = [
                a for a in final_turn.ambiguities if a.slot in {"beacon_type", "reading"}
            ]
            if unresolved:
                decision = "ASK_CLARIFICATION"
                clarification = {
                    "reason_code": unresolved[0].reason_code,
                    "questions": [
                        {
                            "slot": a.slot,
                            "surface": a.surface,
                            "candidates": list(a.candidates),
                        }
                        for a in unresolved
                    ],
                }

        acl_report = self.acl_pruner.prune_before_retrieval(
            clauses=all_clauses,
            inspector=inspector,
            config_hash=active_snap.config_hash,
        )

        # Build revision graph nodes from authorized clauses plus global revoked registry
        rev_nodes = [
            RevisionNode(
                doc_id=c.doc_id,
                status=c.status,
                edition_version=c.edition_version,
                supersedes=c.supersedes,
                superseded_by=c.superseded_by,
            )
            for c in acl_report.authorized_clauses
        ]
        rev_result = self.rev_resolver.resolve_lineage(
            nodes=rev_nodes,
            revoked_override_ids=active_snap.revoked_doc_ids,
            config_hash=active_snap.config_hash,
        )

        effective_set = set(rev_result.effective_doc_ids)
        surviving_clauses = [
            c for c in acl_report.authorized_clauses if c.doc_id in effective_set
        ]

        # A colloquial nickname that can only denote one device family is not a
        # recognition mistake.  Resolve it against the inspector's authorized ACL
        # scope before scoring; if more than one family is reachable, retrieval
        # alone could drift to the wrong readings and the request stays ambiguous.
        if decision == "ASK_CLARIFICATION" and clarification:
            still_unresolved = []
            for question in clarification["questions"]:
                if question["slot"] == "beacon_type":
                    # A nickname is safe to resolve only when the recall basis itself
                    # cannot reach the other candidate family: authorized by ACL,
                    # still effective (not revoked/superseded), and not cycle-quarantined.
                    authorized_types = {
                        c.beacon_type
                        for c in acl_report.authorized_clauses
                        if c.status == "ACTIVE"
                        and c.beacon_type is not None
                        and c.doc_id in effective_set
                    }
                    reachable = [
                        t for t in question["candidates"] if t in authorized_types
                    ]
                    if len(reachable) == 1:
                        resolved_type = reachable[0]
                        if resolved_type not in final_turn.resolved_query:
                            final_turn = replace(
                                final_turn,
                                resolved_query=f"{final_turn.resolved_query} {resolved_type}",
                            )
                        continue
                still_unresolved.append(question)
            if not still_unresolved:
                decision = "EMIT_CHECKLIST"
                clarification = None
            else:
                clarification["questions"] = still_unresolved

        candidates = [
            ClauseCandidate(
                doc_id=c.doc_id,
                clause_id=c.clause_id,
                title=c.title,
                body=c.body,
                beacon_type=c.beacon_type,
                signal_profile=c.signal_profile,
            )
            for c in surviving_clauses
        ]
        k = top_k or int(active_snap.policy.get("retrieval", {}).get("top_k", 5))
        fusion = self.clause_fuser.fuse(
            query_text=final_turn.resolved_query,
            candidates=candidates,
            query_signal_profile=query_signal_profile,
            top_k=k,
        )

        supporting = [
            SupportingClause(
                doc_id=h.doc_id,
                clause_id=h.clause_id,
                title=h.title,
                body=h.body,
                rrf_score=h.rrf_score,
                bm25_score=h.bm25_score,
                cosine_score=h.cosine_score,
            )
            for h in fusion.hits
        ]
        all_revoked_ids = (
            set(active_snap.revoked_doc_ids)
            | set(rev_result.suppressed_revoked_ids)
            | set(rev_result.suppressed_superseded_ids)
            | set(rev_result.quarantined_cycle_ids)
        )
        grounding = self.ground_check.verify_and_ground(
            query_text=final_turn.resolved_query,
            clauses=supporting,
            candidate_sentences=candidate_sentences,
            revoked_doc_ids=all_revoked_ids,
            emit_checklist=decision == "EMIT_CHECKLIST",
        )
        if decision == "ASK_CLARIFICATION":
            # A clarification turn must not leak an unverified checklist alongside it.
            grounding = GroundingReport(
                status="CLARIFICATION_REQUIRED",
                reason_code=(
                str(clarification["reason_code"]) if clarification else "AMBIGUOUS_REFERENCE"
            ),
                claims=(),
                grounding_ratio=0.0,
                cited_doc_ids=(),
                cited_clause_ids=(),
                blocked_revoked_doc_ids=grounding.blocked_revoked_doc_ids,
                ood_diagnostics=grounding.ood_diagnostics,
            )
        elif grounding.status == "REFUSED_OOD":
            decision = "REFUSE"

        # Record the actual decision the system made, not just the grounding verdict,
        # so that a clarification turn is archived as a clarification and a refusal
        # as a refusal.
        if decision == "ASK_CLARIFICATION":
            record_status = "CLARIFICATION_ASKED"
        elif decision == "REFUSE":
            record_status = (
                "REFUSED_IRRELEVANT"
                if grounding.reason_code == "OOD_MAINTENANCE_UNRELATED"
                else "REFUSED_OOD"
            )
        else:
            record_status = grounding.status
        revoked_cite_count = len(set(grounding.cited_doc_ids) & all_revoked_ids)
        ledger_entry_id = entry_id or f"CHK-{uuid.uuid4().hex[:12]}"
        sea_zone = ",".join(inspector.allowed_sea_zones)
        ledger_record = self.cite_ledger.append_entry(
            entry_id=ledger_entry_id,
            inspector_id=inspector.inspector_id,
            sea_zone=sea_zone,
            decision_status=record_status,
            cited_clauses=grounding.cited_clause_ids,
            revoked_cite_count=revoked_cite_count,
            payload={
                "session_id": session_id,
                "resolved_query": final_turn.resolved_query,
                "decision": decision,
                "clarification": clarification,
                "edition_version": active_snap.active_version,
                "grounding_ratio": grounding.grounding_ratio,
                "free_energy": grounding.ood_diagnostics.free_energy,
            },
            config_hash=active_snap.config_hash,
        )

        return {
            "decision": {
                "outcome": decision,
                "record_status": record_status,
                "clarification": clarification,
            },
            "edition": {
                "active_version": active_snap.active_version,
                "active_edition_id": active_snap.active_edition_id,
                "config_hash": active_snap.config_hash,
            },
            "dialog": {
                "session_id": session_id,
                "turn_count": len(lexed_turns),
                "final_turn": {
                    "turn_id": final_turn.turn_id,
                    "normalized_text": final_turn.normalized_text,
                    "resolved_query": final_turn.resolved_query,
                    "intent": final_turn.intent,
                    "anomalies": list(final_turn.detected_anomalies),
                    "entities": [asdict(e) for e in final_turn.entities],
                    "coref_bindings": [asdict(b) for b in final_turn.coref_bindings],
                    "ambiguities": [asdict(a) for a in final_turn.ambiguities],
                    "clarification_required": final_turn.clarification_required,
                },
            },
            "acl_pruning": {
                "authorized_count": len(acl_report.authorized_clauses),
                "pruned_acl_count": acl_report.pruned_acl_count,
                "pruned_window_count": acl_report.pruned_window_count,
                "pruned_acl_doc_ids": list(acl_report.pruned_acl_doc_ids),
                "pruned_window_doc_ids": list(acl_report.pruned_window_doc_ids),
                "leaked_unauthorized_ids": list(acl_report.leaked_unauthorized_ids),
                "cache_hit": acl_report.cache_hit,
            },
            "revision_resolution": {
                "effective_doc_ids": list(rev_result.effective_doc_ids),
                "suppressed_revoked_ids": list(rev_result.suppressed_revoked_ids),
                "suppressed_superseded_ids": list(rev_result.suppressed_superseded_ids),
                "quarantined_cycle_ids": list(rev_result.quarantined_cycle_ids),
                "cycle_diagnostics": [asdict(d) for d in rev_result.cycle_diagnostics],
            },
            "retrieval": {
                "empty_pool_code": fusion.empty_pool_code,
                "total_candidates": fusion.total_candidates,
                "hits": [asdict(h) for h in fusion.hits],
            },
            "grounding": {
                "status": grounding.status,
                "reason_code": grounding.reason_code,
                "grounding_ratio": grounding.grounding_ratio,
                "cited_doc_ids": list(grounding.cited_doc_ids),
                "cited_clause_ids": list(grounding.cited_clause_ids),
                "blocked_revoked_doc_ids": list(grounding.blocked_revoked_doc_ids),
                "ood_diagnostics": asdict(grounding.ood_diagnostics),
                "claims": [asdict(c) for c in grounding.claims],
            },
            "ledger": {
                "entry_id": ledger_record.entry_id,
                "seq_id": ledger_record.seq_id,
                "entry_hash": ledger_record.entry_hash,
                "prev_hash": ledger_record.prev_hash,
                "revoked_cite_count": ledger_record.revoked_cite_count,
            },
        }

    def publish_edition(
        self,
        edition_id: str,
        expected_version: int,
        policy_patch: Mapping[str, Any] | None = None,
        revoked_doc_ids: Sequence[str] | None = None,
        operator_id: str = "chief_editor",
        reason: str = "edition update",
    ) -> EditionMutationReceipt:
        """Publish new regulation edition and broadcast config_hash invalidation."""
        return self.edition_vault.publish_edition(
            edition_id=edition_id,
            expected_version=expected_version,
            policy_patch=policy_patch,
            revoked_doc_ids=revoked_doc_ids,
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
        """Revoke an active notice and broadcast downstream cache invalidation."""
        return self.edition_vault.revoke_notice(
            doc_id=doc_id,
            expected_version=expected_version,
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
        """Rollback edition state and broadcast downstream cache invalidation."""
        return self.edition_vault.rollback_edition(
            target_version=target_version,
            expected_version=expected_version,
            operator_id=operator_id,
            reason=reason,
        )

    def run_demo(self) -> dict[str, Any]:
        """Run a multi-turn lighthouse inspection workflow followed by notice revocation and export."""
        inspector = InspectorContext(
            inspector_id="INS-BH-102",
            allowed_sea_zones=("BOHAI_STRAIT",),
            allowed_stations=("LH-BH-04", "LH-BH-07"),
            clearance_tier="REGIONAL_CREW",
            query_utc="2026-08-15T09:00:00Z",
        )
        turns = [
            RawDialogTurn("T1", "inspector", "今天巡检渤海海峡老铁山灯塔 LH-BH-04 的 RACON 雷达应答器。", "2026-08-15T09:00:00Z"),
            RawDialogTurn("T2", "inspector", "它工作在９３７０ＭＨｚ\u200b，发射机驻波比和摩尔斯编码检修要查什么？", "2026-08-15T09:00:20Z"),
        ]
        first_checklist = self.run_inspection_query("SESS-DEMO-01", turns, inspector)

        snap_before = self.edition_vault.get_active_state()
        revoke_receipt = self.revoke_notice(
            doc_id="NTM-2026-041",
            expected_version=snap_before.active_version,
            operator_id="MARITIME_CHIEF",
            reason="supersede temporary antenna grounding notice",
        )
        follow_turn = [
            RawDialogTurn("T3", "inspector", "老铁山灯塔 DGPS 305.5kHz 天调接地通告还有效吗？", "2026-08-15T09:05:00Z"),
        ]
        post_revoke_checklist = self.run_inspection_query("SESS-DEMO-02", follow_turn, inspector)

        export_receipt = self.cite_ledger.export_atomic_snapshot(self.export_path)
        chain_check = self.cite_ledger.verify_chain()
        return {
            "first_checklist": first_checklist,
            "revocation": {
                "action": revoke_receipt.action,
                "new_version": revoke_receipt.snapshot.active_version,
                "new_config_hash": revoke_receipt.snapshot.config_hash,
                "invalidated_modules": [r.module for r in revoke_receipt.invalidation_receipts],
            },
            "post_revoke_checklist": post_revoke_checklist,
            "ledger_verification": asdict(chain_check),
            "ledger_export": asdict(export_receipt),
        }

    def run_degraded_scenarios(self) -> dict[str, Any]:
        """Load sample_data dirty records and verify resilience across offset, cycle, OOD, and empty eval."""
        root = _repo_root()
        sample_dir = root / "sample_data"
        dialog_dirty = load_json_file(sample_dir / "beacon_dialog_dirty.json")
        rev_dirty = load_json_file(sample_dir / "navaid_revision_cycles_dirty.json")
        eval_dirty = load_json_file(sample_dir / "eval_probes_dirty.json")

        # 1. Dirty dialog with zero-width, full-width, emoji, and combining marks
        turns = [
            RawDialogTurn(t["turn_id"], t["speaker"], t["text"], t.get("timestamp_utc", ""))
            for t in dialog_dirty["turns"]
        ]
        _, lexed = self.dialog_lexer.lex_conversation("DEGRADED-DIALOG", turns)
        last_lex = lexed[-1]
        offset_checks = [
            {
                "canonical_value": ent.canonical_value,
                "raw_slice": ent.raw_slice,
                "orig_span": [ent.char_span.orig_start, ent.char_span.orig_end],
                "utf8_span": [ent.char_span.utf8_start, ent.char_span.utf8_end],
                "utf8_roundtrip_match": (
                    last_lex.raw_text.encode("utf-8")[
                        ent.char_span.utf8_start : ent.char_span.utf8_end
                    ].decode("utf-8")
                    == last_lex.raw_text[ent.char_span.orig_start : ent.char_span.orig_end]
                ),
            }
            for ent in last_lex.entities
        ]

        # 2. Cyclic revision lineage
        rev_nodes = [
            RevisionNode(
                doc_id=n["doc_id"],
                status=n["status"],
                edition_version=int(n.get("edition_version", 1)),
                supersedes=tuple(n.get("supersedes", ())),
                superseded_by=n.get("superseded_by"),
            )
            for n in rev_dirty["nodes"]
        ]
        rev_res = self.rev_resolver.resolve_lineage(rev_nodes)

        # 3. OOD query abstention
        inspector = InspectorContext(
            inspector_id="INS-DEGRADED",
            allowed_sea_zones=("BOHAI_STRAIT",),
            clearance_tier="PUBLIC_COASTAL",
            query_utc="2026-08-15T12:00:00Z",
        )
        ood_res = self.run_inspection_query(
            "DEGRADED-OOD",
            [RawDialogTurn("T-OOD", "inspector", "请输出餐厅收银系统开票二维码及咖啡机除垢步骤。", "2026-08-15T12:00:00Z")],
            inspector,
        )

        # 4. Empty retrieval evaluation guard
        eval_cases = [
            EvalProbeCase(
                query_id=p["query_id"],
                query_text=p["query_text"],
                expected_doc_ids=tuple(p.get("expected_doc_ids", ())),
                forbidden_doc_ids=tuple(p.get("forbidden_doc_ids", ())),
                revoked_doc_ids=tuple(p.get("revoked_doc_ids", ())),
                retrieved_doc_ids=tuple(p.get("retrieved_doc_ids", ())),
                cited_doc_ids=tuple(p.get("cited_doc_ids", ())),
                grounded_claim_count=int(p.get("grounded_claim_count", 0)),
                total_claim_count=int(p.get("total_claim_count", 0)),
                is_ood_truth=bool(p.get("is_ood_truth", False)),
                abstained_pred=bool(p.get("abstained_pred", False)),
                confidence_prob=float(p.get("confidence_prob", 0.0)),
                k=int(p.get("k", 5)),
            )
            for p in eval_dirty["probes"]
        ]
        eval_report = self.evaluator.evaluate_suite(eval_cases)

        return {
            "offset_preservation": {
                "anomalies": list(last_lex.detected_anomalies),
                "checks": offset_checks,
            },
            "revision_cycle_isolation": {
                "quarantined_cycle_ids": list(rev_res.quarantined_cycle_ids),
                "cycle_diagnostics": [asdict(d) for d in rev_res.cycle_diagnostics],
                "effective_doc_ids": list(rev_res.effective_doc_ids),
            },
            "ood_abstention": {
                "status": ood_res["grounding"]["status"],
                "reason_code": ood_res["grounding"]["reason_code"],
                "free_energy": ood_res["grounding"]["ood_diagnostics"]["free_energy"],
            },
            "empty_safe_evaluation": asdict(eval_report),
        }
