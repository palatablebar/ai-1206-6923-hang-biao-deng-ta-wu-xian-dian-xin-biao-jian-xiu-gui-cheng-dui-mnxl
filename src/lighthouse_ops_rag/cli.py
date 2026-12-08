"""Command-line interface for lighthouse_ops_rag inspection queries, editions, eval, and HTTP API."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import os
from pathlib import Path
import sys
import tempfile

from lighthouse_ops_rag.beacon_dialog_lexer import RawDialogTurn
from lighthouse_ops_rag.http_server import serve_http
from lighthouse_ops_rag.navaid_rag_eval import EvalProbeCase
from lighthouse_ops_rag.rag_pipeline import LighthouseOpsRagPipeline, load_json_file
from lighthouse_ops_rag.sea_acl_pruner import InspectorContext


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="lighthouse-ops-rag",
        description="Maritime lighthouse & radio-beacon maintenance RAG engine CLI",
    )
    parser.add_argument("--db-path", help="SQLite WAL vault database path")
    parser.add_argument("--policy-path", help="Policy JSON path")
    parser.add_argument("--corpus-path", help="Seed corpus JSON path")
    parser.add_argument("--export-path", help="Atomic ledger snapshot export path")

    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("demo", help="Run full multi-turn beacon inspection and revocation demo")
    sub.add_parser("degraded", help="Run dirty offset, cycle, OOD, and empty-eval resilience checks")

    q_cmd = sub.add_parser("query", help="Execute a single inspection RAG query")
    q_cmd.add_argument("--inspector-id", default="INS-CLI-01")
    q_cmd.add_argument("--sea-zone", default="BOHAI_STRAIT")
    q_cmd.add_argument("--station", action="append", default=[])
    q_cmd.add_argument("--tier", default="REGIONAL_CREW")
    q_cmd.add_argument("--query-utc", default="2026-08-15T12:00:00Z")
    q_cmd.add_argument("--text", required=True)

    rev_cmd = sub.add_parser("revoke", help="Revoke a Notice to Mariners with optimistic lock")
    rev_cmd.add_argument("--doc-id", required=True)
    rev_cmd.add_argument("--expected-version", type=int, required=True)
    rev_cmd.add_argument("--reason", default="cli revocation")

    pub_cmd = sub.add_parser("publish", help="Publish a new regulation edition")
    pub_cmd.add_argument("--edition-id", required=True)
    pub_cmd.add_argument("--expected-version", type=int, required=True)
    pub_cmd.add_argument("--reason", default="cli publish")

    eval_cmd = sub.add_parser("eval", help="Run evaluation probes from a JSON dataset")
    eval_cmd.add_argument("--dataset", default="sample_data/eval_probes_dirty.json")

    srv_cmd = sub.add_parser("serve", help="Start pure-stdlib ThreadingHTTPServer JSON API")
    srv_cmd.add_argument("--host", default=os.environ.get("LIGHTHOUSE_RAG_HOST", "0.0.0.0"))
    srv_cmd.add_argument("--port", type=int, default=int(os.environ.get("LIGHTHOUSE_RAG_PORT", "8000")))
    return parser


def main(argv: list[str] | None = None) -> int:
    """Entry point for CLI commands."""
    parser = _build_parser()
    args = parser.parse_args(argv)

    # Use isolated temp DB for demo/degraded if caller did not specify one
    db_path = args.db_path
    if not db_path and args.command in {"demo", "degraded"}:
        db_path = str(Path(tempfile.gettempdir()) / f"lighthouse_ops_{args.command}_{os.getpid()}.sqlite3")

    pipeline = LighthouseOpsRagPipeline(
        db_path=db_path,
        policy_path=args.policy_path,
        corpus_path=args.corpus_path,
        export_path=args.export_path,
    )

    if args.command == "demo":
        print(json.dumps(pipeline.run_demo(), ensure_ascii=False, indent=2))
        return 0

    if args.command == "degraded":
        print(json.dumps(pipeline.run_degraded_scenarios(), ensure_ascii=False, indent=2))
        return 0

    if args.command == "query":
        inspector = InspectorContext(
            inspector_id=args.inspector_id,
            allowed_sea_zones=(args.sea_zone,),
            allowed_stations=tuple(args.station),
            clearance_tier=args.tier,
            query_utc=args.query_utc,
        )
        res = pipeline.run_inspection_query(
            session_id="CLI-SESS",
            turns=[RawDialogTurn("T1", "inspector", args.text, args.query_utc)],
            inspector=inspector,
        )
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return 0

    if args.command == "revoke":
        receipt = pipeline.revoke_notice(
            doc_id=args.doc_id,
            expected_version=args.expected_version,
            reason=args.reason,
        )
        print(json.dumps(asdict(receipt), ensure_ascii=False, indent=2))
        return 0

    if args.command == "publish":
        receipt = pipeline.publish_edition(
            edition_id=args.edition_id,
            expected_version=args.expected_version,
            reason=args.reason,
        )
        print(json.dumps(asdict(receipt), ensure_ascii=False, indent=2))
        return 0

    if args.command == "eval":
        payload = load_json_file(args.dataset)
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
            for p in payload.get("probes", [])
        ]
        summary = pipeline.evaluator.evaluate_suite(cases)
        print(json.dumps(asdict(summary), ensure_ascii=False, indent=2))
        return 0

    if args.command == "serve":
        server = serve_http(host=args.host, port=args.port, pipeline=pipeline)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            server.server_close()
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
