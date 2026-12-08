"""Pure standard-library ThreadingHTTPServer JSON API for lighthouse_ops_rag."""

from __future__ import annotations

from dataclasses import asdict
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from typing import Any

from lighthouse_ops_rag.beacon_clause_fuser import ClauseCandidate
from lighthouse_ops_rag.beacon_dialog_lexer import RawDialogTurn
from lighthouse_ops_rag.marine_edition_vault import StaleEditionError
from lighthouse_ops_rag.navaid_rag_eval import EvalProbeCase
from lighthouse_ops_rag.navaid_rev_resolver import RevisionNode
from lighthouse_ops_rag.optic_ground_check import SupportingClause
from lighthouse_ops_rag.rag_pipeline import LighthouseOpsRagPipeline
from lighthouse_ops_rag.sea_acl_pruner import InspectorContext, NavaidClauseRecord

ROUTES_MANIFEST: tuple[dict[str, str], ...] = (
    {"method": "GET", "path": "/healthz", "summary": "Service health and active edition digest"},
    {"method": "GET", "path": "/routes", "summary": "Available HTTP JSON API endpoints"},
    {"method": "POST", "path": "/api/dialog/parse", "summary": "Multi-turn dialog normalization and offset alignment"},
    {"method": "POST", "path": "/api/acl/prune", "summary": "Pre-retrieval sea-area ACL and half-open window pruning"},
    {"method": "POST", "path": "/api/revisions/resolve", "summary": "Tarjan SCC cycle detection and revocation filter"},
    {"method": "POST", "path": "/api/rag/retrieve", "summary": "BM25 + telemetry cosine scale-invariant RRF retrieval"},
    {"method": "POST", "path": "/api/rag/ground", "summary": "Sentence-level grounding and Helmholtz OOD abstention"},
    {"method": "POST", "path": "/api/rag/query", "summary": "Full pre-pruned RAG checklist generation and ledger audit"},
    {"method": "POST", "path": "/api/editions/publish", "summary": "Optimistic-lock edition publish with cache broadcast"},
    {"method": "POST", "path": "/api/editions/revoke", "summary": "Notice revocation with downstream cache invalidation"},
    {"method": "POST", "path": "/api/editions/rollback", "summary": "Rollback regulation edition to historical version"},
    {"method": "GET", "path": "/api/ledger/entries", "summary": "Read SHA-256 hash-chained citation ledger entries"},
    {"method": "POST", "path": "/api/ledger/export", "summary": "Atomic os.replace JSON snapshot export"},
    {"method": "POST", "path": "/api/eval/run", "summary": "Evaluate Recall@K, grounding, and zero ACL leakage"},
)


def create_handler(pipeline: LighthouseOpsRagPipeline) -> type[BaseHTTPRequestHandler]:
    """Build a request handler class bound to a pipeline instance."""

    class LighthouseRequestHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def _send_json(self, status: int, payload: object) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _read_json(self) -> dict[str, Any]:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            if not raw.strip():
                return {}
            data = json.loads(raw.decode("utf-8"))
            if not isinstance(data, dict):
                raise ValueError("JSON request body must be an object")
            return data

        def do_GET(self) -> None:  # noqa: N802
            path = self.path.split("?", 1)[0]
            if path == "/healthz":
                snap = pipeline.edition_vault.get_active_state()
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "status": "ok",
                        "service": "lighthouse_ops_rag",
                        "active_version": snap.active_version,
                        "active_edition_id": snap.active_edition_id,
                        "config_hash": snap.config_hash,
                    },
                )
                return
            if path == "/routes":
                self._send_json(HTTPStatus.OK, {"routes": list(ROUTES_MANIFEST)})
                return
            if path == "/api/ledger/entries":
                entries = pipeline.cite_ledger.list_entries()
                chain = pipeline.cite_ledger.verify_chain()
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "chain_verification": asdict(chain),
                        "entries": [asdict(e) for e in entries],
                    },
                )
                return
            self._send_json(HTTPStatus.NOT_FOUND, {"error": "route_not_found", "path": path})

        def do_POST(self) -> None:  # noqa: N802
            path = self.path.split("?", 1)[0]
            try:
                body = self._read_json()
                status, payload = _dispatch_post(pipeline, path, body)
                self._send_json(status, payload)
            except StaleEditionError as exc:
                self._send_json(
                    HTTPStatus.CONFLICT,
                    {
                        "error": exc.reason_code,
                        "expected_version": exc.expected_version,
                        "actual_version": exc.actual_version,
                        "detail": str(exc),
                    },
                )
            except (KeyError, ValueError, json.JSONDecodeError) as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "invalid_request", "detail": str(exc)})

    return LighthouseRequestHandler


def _parse_inspector(payload: dict[str, Any]) -> InspectorContext:
    zones = tuple(str(z) for z in payload.get("allowed_sea_zones", ("BOHAI_STRAIT",)))
    stations = tuple(str(s) for s in payload.get("allowed_stations", ()))
    return InspectorContext(
        inspector_id=str(payload.get("inspector_id", "INS-API")),
        allowed_sea_zones=zones,
        allowed_stations=stations,
        clearance_tier=str(payload.get("clearance_tier", "PUBLIC_COASTAL")),
        query_utc=str(payload.get("query_utc", "2026-08-15T12:00:00Z")),
    )


def _dispatch_post(
    pipeline: LighthouseOpsRagPipeline, path: str, body: dict[str, Any]
) -> tuple[int, dict[str, Any]]:
    if path == "/api/dialog/parse":
        turns = [
            RawDialogTurn(
                turn_id=str(t.get("turn_id", f"T{idx + 1}")),
                speaker=str(t.get("speaker", "inspector")),
                text=str(t["text"]),
                timestamp_utc=str(t.get("timestamp_utc", "")),
            )
            for idx, t in enumerate(body.get("turns", []))
        ]
        state, results = pipeline.dialog_lexer.lex_conversation(
            str(body.get("session_id", "API-SESS")), turns
        )
        return HTTPStatus.OK, {
            "session_state": asdict(state),
            "turns": [asdict(r) for r in results],
        }

    if path == "/api/acl/prune":
        inspector = _parse_inspector(body.get("inspector", {}))
        custom = body.get("clauses")
        clauses = (
            [NavaidClauseRecord.from_dict(c) for c in custom]
            if isinstance(custom, list)
            else pipeline.clauses
        )
        snap = pipeline.edition_vault.get_active_state()
        report = pipeline.acl_pruner.prune_before_retrieval(
            clauses=clauses, inspector=inspector, config_hash=snap.config_hash
        )
        return HTTPStatus.OK, asdict(report)

    if path == "/api/revisions/resolve":
        raw_nodes = body.get("nodes")
        if isinstance(raw_nodes, list):
            nodes = [
                RevisionNode(
                    doc_id=str(n["doc_id"]),
                    status=str(n.get("status", "ACTIVE")),
                    edition_version=int(n.get("edition_version", 1)),
                    supersedes=tuple(str(s) for s in n.get("supersedes", ())),
                    superseded_by=n.get("superseded_by"),
                )
                for n in raw_nodes
            ]
        else:
            nodes = [
                RevisionNode(c.doc_id, c.status, c.edition_version, c.supersedes, c.superseded_by)
                for c in pipeline.clauses
            ]
        snap = pipeline.edition_vault.get_active_state()
        revoked = tuple(body.get("revoked_override_ids", snap.revoked_doc_ids))
        res = pipeline.rev_resolver.resolve_lineage(
            nodes=nodes, revoked_override_ids=revoked, config_hash=snap.config_hash
        )
        return HTTPStatus.OK, asdict(res)

    if path == "/api/rag/retrieve":
        raw_cands = body.get("candidates")
        if isinstance(raw_cands, list):
            candidates = [
                ClauseCandidate(
                    doc_id=str(c["doc_id"]),
                    clause_id=str(c["clause_id"]),
                    title=str(c.get("title", "")),
                    body=str(c.get("body", "")),
                    beacon_type=str(c.get("beacon_type", "RACON")),
                    signal_profile=tuple(float(x) for x in c.get("signal_profile", (0.5,) * 6)),
                )
                for c in raw_cands
            ]
        else:
            candidates = [
                ClauseCandidate(c.doc_id, c.clause_id, c.title, c.body, c.beacon_type, c.signal_profile)
                for c in pipeline.clauses
                if c.status == "ACTIVE"
            ]
        fusion = pipeline.clause_fuser.fuse(
            query_text=str(body.get("query_text", "")),
            candidates=candidates,
            query_signal_profile=body.get("query_signal_profile"),
            top_k=int(body.get("top_k", 5)),
            bm25_scale_factor=float(body.get("bm25_scale_factor", 1.0)),
            vector_scale_factor=float(body.get("vector_scale_factor", 1.0)),
        )
        return HTTPStatus.OK, asdict(fusion)

    if path == "/api/rag/ground":
        clauses = [
            SupportingClause(
                doc_id=str(c["doc_id"]),
                clause_id=str(c["clause_id"]),
                title=str(c.get("title", "")),
                body=str(c.get("body", "")),
                rrf_score=float(c.get("rrf_score", 0.02)),
                bm25_score=float(c.get("bm25_score", 1.5)),
                cosine_score=float(c.get("cosine_score", 0.85)),
            )
            for c in body.get("clauses", [])
        ]
        report = pipeline.ground_check.verify_and_ground(
            query_text=str(body.get("query_text", "")),
            clauses=clauses,
            candidate_sentences=body.get("candidate_sentences"),
            revoked_doc_ids=body.get("revoked_doc_ids", ()),
            explicit_logits=body.get("explicit_logits"),
        )
        return HTTPStatus.OK, asdict(report)

    if path == "/api/rag/query":
        inspector = _parse_inspector(body.get("inspector", {}))
        turns = [
            RawDialogTurn(
                turn_id=str(t.get("turn_id", f"T{idx + 1}")),
                speaker=str(t.get("speaker", "inspector")),
                text=str(t["text"]),
                timestamp_utc=str(t.get("timestamp_utc", "")),
            )
            for idx, t in enumerate(body.get("turns", []))
        ]
        extra = [NavaidClauseRecord.from_dict(c) for c in body.get("extra_clauses", [])]
        result = pipeline.run_inspection_query(
            session_id=str(body.get("session_id", "API-QUERY")),
            turns=turns,
            inspector=inspector,
            extra_clauses=extra,
            candidate_sentences=body.get("candidate_sentences"),
            query_signal_profile=body.get("query_signal_profile"),
            top_k=body.get("top_k"),
        )
        return HTTPStatus.OK, result

    if path == "/api/editions/publish":
        receipt = pipeline.publish_edition(
            edition_id=str(body["edition_id"]),
            expected_version=int(body["expected_version"]),
            policy_patch=body.get("policy_patch"),
            revoked_doc_ids=body.get("revoked_doc_ids"),
            operator_id=str(body.get("operator_id", "api_operator")),
            reason=str(body.get("reason", "api publish")),
        )
        return HTTPStatus.OK, asdict(receipt)

    if path == "/api/editions/revoke":
        receipt = pipeline.revoke_notice(
            doc_id=str(body["doc_id"]),
            expected_version=int(body["expected_version"]),
            operator_id=str(body.get("operator_id", "api_safety_officer")),
            reason=str(body.get("reason", "api revoke")),
        )
        return HTTPStatus.OK, asdict(receipt)

    if path == "/api/editions/rollback":
        receipt = pipeline.rollback_edition(
            target_version=int(body["target_version"]),
            expected_version=int(body["expected_version"]),
            operator_id=str(body.get("operator_id", "api_commander")),
            reason=str(body.get("reason", "api rollback")),
        )
        return HTTPStatus.OK, asdict(receipt)

    if path == "/api/ledger/export":
        export_target = body.get("export_path") or pipeline.export_path
        receipt = pipeline.cite_ledger.export_atomic_snapshot(export_target)
        return HTTPStatus.OK, asdict(receipt)

    if path == "/api/eval/run":
        cases = [
            EvalProbeCase(
                query_id=str(p["query_id"]),
                query_text=str(p.get("query_text", "")),
                expected_doc_ids=tuple(str(x) for x in p.get("expected_doc_ids", ())),
                forbidden_doc_ids=tuple(str(x) for x in p.get("forbidden_doc_ids", ())),
                revoked_doc_ids=tuple(str(x) for x in p.get("revoked_doc_ids", ())),
                retrieved_doc_ids=tuple(str(x) for x in p.get("retrieved_doc_ids", ())),
                cited_doc_ids=tuple(str(x) for x in p.get("cited_doc_ids", ())),
                grounded_claim_count=int(p.get("grounded_claim_count", 0)),
                total_claim_count=int(p.get("total_claim_count", 0)),
                is_ood_truth=bool(p.get("is_ood_truth", False)),
                abstained_pred=bool(p.get("abstained_pred", False)),
                confidence_prob=float(p.get("confidence_prob", 0.0)),
                k=int(p.get("k", 5)),
            )
            for p in body.get("probes", [])
        ]
        summary = pipeline.evaluator.evaluate_suite(cases)
        return HTTPStatus.OK, asdict(summary)

    return HTTPStatus.NOT_FOUND, {"error": "route_not_found", "path": path}


def serve_http(
    host: str = "0.0.0.0",
    port: int = 8000,
    pipeline: LighthouseOpsRagPipeline | None = None,
) -> ThreadingHTTPServer:
    """Instantiate and return a running ThreadingHTTPServer (caller calls serve_forever)."""
    active_pipeline = pipeline or LighthouseOpsRagPipeline()
    handler_cls = create_handler(active_pipeline)
    return ThreadingHTTPServer((host, port), handler_cls)
