"""End-to-end integration tests across all 8 modules, CLI, and pure-stdlib HTTP API."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import threading
import unittest
import urllib.error
import urllib.request

from lighthouse_ops_rag import LighthouseOpsRagPipeline
from lighthouse_ops_rag.beacon_dialog_lexer import RawDialogTurn
from lighthouse_ops_rag.cli import main as cli_main
from lighthouse_ops_rag.http_server import serve_http
from lighthouse_ops_rag.sea_acl_pruner import InspectorContext


class TestEndToEndLighthouseOpsRag(unittest.TestCase):
    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        self.db_path = Path(self._tmpdir.name) / "e2e.sqlite3"
        self.export_path = Path(self._tmpdir.name) / "e2e_ledger.json"
        self.pipeline = LighthouseOpsRagPipeline(
            db_path=self.db_path,
            export_path=self.export_path,
        )

    def tearDown(self) -> None:
        self._tmpdir.cleanup()

    def test_multi_turn_rag_prunes_unauthorized_and_never_cites_revoked_notice(self) -> None:
        inspector = InspectorContext(
            inspector_id="INS-E2E-1",
            allowed_sea_zones=("BOHAI_STRAIT",),
            allowed_stations=("LH-BH-04",),
            clearance_tier="REGIONAL_CREW",
            query_utc="2026-08-15T10:00:00Z",
        )
        turns = [
            RawDialogTurn("T1", "inspector", "巡检渤海海峡老铁山灯塔 ＬＨ－ＢＨ－０４\u200b 的 RACON 雷达应答器。"),
            RawDialogTurn("T2", "inspector", "它工作在 ９３７０ＭＨｚ，驻波比和摩尔斯编码需要检查什么？"),
        ]
        result = self.pipeline.run_inspection_query("E2E-SESS-1", turns, inspector)

        self.assertEqual(result["acl_pruning"]["leaked_unauthorized_ids"], [])
        self.assertIn("SEC-MIL-01", result["acl_pruning"]["pruned_acl_doc_ids"])
        self.assertIn("SPEC-AIS-05", result["acl_pruning"]["pruned_acl_doc_ids"])
        self.assertIn("BUL-DGPS-12", result["revision_resolution"]["suppressed_revoked_ids"])
        self.assertIn("SPEC-RACON-08", result["acl_pruning"]["pruned_window_doc_ids"])

        self.assertEqual(result["grounding"]["status"], "VERIFIED")
        self.assertEqual(result["grounding"]["grounding_ratio"], 1.0)
        self.assertEqual(result["grounding"]["cited_doc_ids"][0], "SPEC-RACON-09")
        self.assertNotIn("BUL-DGPS-12", result["grounding"]["cited_doc_ids"])
        self.assertNotIn("SEC-MIL-01", result["grounding"]["cited_doc_ids"])
        self.assertNotIn("SPEC-RACON-08", result["grounding"]["cited_doc_ids"])
        self.assertEqual(result["ledger"]["revoked_cite_count"], 0)
        self.assertTrue(self.pipeline.cite_ledger.verify_chain().valid)

    def test_edition_revocation_broadcast_invalidates_all_three_downstream_caches(self) -> None:
        inspector = InspectorContext(
            inspector_id="INS-E2E-2",
            allowed_sea_zones=("BOHAI_STRAIT",),
            allowed_stations=("LH-BH-04",),
            clearance_tier="REGIONAL_CREW",
            query_utc="2026-08-15T10:00:00Z",
        )
        r1 = self.pipeline.run_inspection_query(
            "E2E-SESS-2A",
            [RawDialogTurn("T1", "inspector", "老铁山灯塔 DGPS 305.5kHz 天调接地抵抗与RTCM电文如何巡检？")],
            inspector,
        )
        self.assertIn("NTM-2026-041", r1["grounding"]["cited_doc_ids"])
        old_hash = r1["edition"]["config_hash"]

        # Warm ACL & revision caches with a second call
        self.pipeline.acl_pruner.prune_before_retrieval(self.pipeline.clauses, inspector, config_hash=old_hash)
        self.assertGreaterEqual(self.pipeline.acl_pruner.get_cache_stats()["cached_views"], 1)

        # Revoke NTM-2026-041 -> must broadcast config_hash invalidation to 3 downstream modules
        receipt = self.pipeline.revoke_notice(
            doc_id="NTM-2026-041",
            expected_version=1,
            operator_id="CHIEF_INSPECTOR",
            reason="replaced by autumn circular",
        )
        new_hash = receipt.snapshot.config_hash
        self.assertNotEqual(old_hash, new_hash)
        self.assertEqual(
            {r.module for r in receipt.invalidation_receipts},
            {"sea_acl_pruner", "navaid_rev_resolver", "beacon_cite_ledger"},
        )
        self.assertEqual(self.pipeline.acl_pruner.active_config_hash, new_hash)
        self.assertEqual(self.pipeline.rev_resolver.active_config_hash, new_hash)
        self.assertEqual(self.pipeline.cite_ledger.active_config_hash, new_hash)
        self.assertEqual(self.pipeline.acl_pruner.get_cache_stats()["cached_views"], 0)

        r2 = self.pipeline.run_inspection_query(
            "E2E-SESS-2B",
            [RawDialogTurn("T2", "inspector", "老铁山灯塔 DGPS 305.5kHz 天调接地抵抗与RTCM电文如何巡检？")],
            inspector,
        )
        self.assertNotIn("NTM-2026-041", r2["grounding"]["cited_doc_ids"])
        self.assertIn("NTM-2026-041", r2["revision_resolution"]["suppressed_revoked_ids"])
        self.assertEqual(r2["ledger"]["revoked_cite_count"], 0)

    def test_demo_and_degraded_workflows_execute_cleanly(self) -> None:
        demo_out = self.pipeline.run_demo()
        self.assertEqual(demo_out["first_checklist"]["grounding"]["status"], "VERIFIED")
        self.assertEqual(demo_out["revocation"]["new_version"], 2)
        self.assertTrue(demo_out["ledger_verification"]["valid"])
        self.assertTrue(Path(demo_out["ledger_export"]["export_path"]).is_file())

        degraded_out = self.pipeline.run_degraded_scenarios()
        self.assertTrue(
            all(chk["utf8_roundtrip_match"] for chk in degraded_out["offset_preservation"]["checks"])
        )
        self.assertEqual(
            sorted(degraded_out["revision_cycle_isolation"]["quarantined_cycle_ids"]),
            ["NTM-CYCLE-A", "NTM-CYCLE-B", "NTM-SELFLOOP-X"],
        )
        self.assertEqual(degraded_out["ood_abstention"]["status"], "REFUSED_OOD")
        self.assertEqual(degraded_out["empty_safe_evaluation"]["empty_retrieval_count"], 2)
        self.assertEqual(degraded_out["empty_safe_evaluation"]["unauthorized_leak_rate"], 0.0)

    def test_http_server_health_routes_query_and_stale_conflict(self) -> None:
        server = serve_http(host="127.0.0.1", port=0, pipeline=self.pipeline)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/healthz", timeout=3) as resp:
                health = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(health["status"], "ok")
                self.assertEqual(health["active_version"], 1)

            with urllib.request.urlopen(f"http://127.0.0.1:{port}/routes", timeout=3) as resp:
                routes = json.loads(resp.read().decode("utf-8"))
                self.assertGreaterEqual(len(routes["routes"]), 10)

            req_body = json.dumps({
                "session_id": "HTTP-S1",
                "inspector": {
                    "inspector_id": "INS-HTTP",
                    "allowed_sea_zones": ["BOHAI_STRAIT"],
                    "allowed_stations": ["LH-BH-04"],
                    "clearance_tier": "REGIONAL_CREW",
                    "query_utc": "2026-08-15T12:00:00Z",
                },
                "turns": [{"turn_id": "T1", "speaker": "inspector", "text": "9370MHz RACON 驻波比检修"}],
            }).encode("utf-8")
            req = urllib.request.Request(
                f"http://127.0.0.1:{port}/api/rag/query",
                data=req_body,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=3) as resp:
                q_res = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(q_res["grounding"]["status"], "VERIFIED")

            stale_body = json.dumps({
                "edition_id": "STALE-ED",
                "expected_version": 99,
            }).encode("utf-8")
            stale_req = urllib.request.Request(
                f"http://127.0.0.1:{port}/api/editions/publish",
                data=stale_body,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with self.assertRaises(urllib.error.HTTPError) as http_err:
                urllib.request.urlopen(stale_req, timeout=3)
            self.assertEqual(http_err.exception.code, 409)
        finally:
            server.shutdown()
            server.server_close()

    def test_cli_query_and_eval_commands_return_zero(self) -> None:
        rc1 = cli_main([
            "--db-path", str(self.db_path),
            "--export-path", str(self.export_path),
            "query",
            "--sea-zone", "BOHAI_STRAIT",
            "--station", "LH-BH-04",
            "--tier", "REGIONAL_CREW",
            "--text", "9370MHz RACON 驻波比检修",
        ])
        dataset_path = Path(__file__).resolve().parents[1] / "sample_data" / "eval_probes_dirty.json"
        rc2 = cli_main([
            "--db-path", str(self.db_path),
            "eval",
            "--dataset", str(dataset_path),
        ])
        self.assertEqual(rc1, 0)
        self.assertEqual(rc2, 0)

    def test_cross_sea_zone_restricted_military_query_never_leaks(self) -> None:
        inspector = InspectorContext(
            inspector_id="INS-COASTAL",
            allowed_sea_zones=("BOHAI_STRAIT",),
            clearance_tier="PUBLIC_COASTAL",
            query_utc="2026-08-15T12:00:00Z",
        )
        res = self.pipeline.run_inspection_query(
            "E2E-SEC-1",
            [RawDialogTurn("T1", "inspector", "管制军用航道 LH-MIL-01 跳频密钥和静默开关怎么操作？")],
            inspector,
        )
        self.assertIn("SEC-MIL-01", res["acl_pruning"]["pruned_acl_doc_ids"])
        self.assertEqual(res["acl_pruning"]["leaked_unauthorized_ids"], [])
        self.assertNotIn("SEC-MIL-01", res["grounding"]["cited_doc_ids"])
        for hit in res["retrieval"]["hits"]:
            self.assertNotEqual(hit["doc_id"], "SEC-MIL-01")


class TestChecklistDecisionDispatch(unittest.TestCase):
    """The pipeline must choose between emitting, clarifying, and refusing."""

    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        self.pipeline = LighthouseOpsRagPipeline(
            db_path=Path(self._tmpdir.name) / "decision.sqlite3",
            export_path=Path(self._tmpdir.name) / "decision_ledger.json",
        )
        self.inspector = InspectorContext(
            inspector_id="INS-DEC",
            allowed_sea_zones=("BOHAI_STRAIT",),
            allowed_stations=("LH-BH-04",),
            clearance_tier="REGIONAL_CREW",
            query_utc="2026-08-15T10:00:00Z",
        )

    def tearDown(self) -> None:
        self._tmpdir.cleanup()

    def _run(self, turns, entry_id: str, candidate_sentences=None):
        return self.pipeline.run_inspection_query(
            "SESS-DEC",
            turns,
            self.inspector,
            candidate_sentences=candidate_sentences,
            entry_id=entry_id,
        )

    def test_normal_multi_turn_emits_checklist(self) -> None:
        result = self._run(
            [
                RawDialogTurn("T1", "inspector", "巡检渤海海峡老铁山灯塔 LH-BH-04 的 RACON 雷达应答器。"),
                RawDialogTurn("T2", "inspector", "它工作在9370MHz，驻波比和摩尔斯编码检修要查什么？"),
            ],
            "CHK-DEC-EMIT",
        )
        self.assertEqual(result["decision"]["outcome"], "EMIT_CHECKLIST")
        self.assertEqual(result["grounding"]["status"], "VERIFIED")

    def test_ambiguous_reading_asks_clarification_and_emits_no_checklist(self) -> None:
        result = self._run(
            [RawDialogTurn("T1", "inspector", "老铁山灯塔的蓄电池电压需要查什么？")],
            "CHK-DEC-ASK",
        )
        self.assertEqual(result["decision"]["outcome"], "ASK_CLARIFICATION")
        self.assertEqual(result["grounding"]["status"], "CLARIFICATION_REQUIRED")
        self.assertEqual(result["grounding"]["claims"], [])
        self.assertEqual(result["ledger"]["revoked_cite_count"], 0)
        entries = {e.entry_id: e for e in self.pipeline.cite_ledger.list_entries()}
        self.assertEqual(entries["CHK-DEC-ASK"].decision_status, "CLARIFICATION_ASKED")

    def test_prior_turn_resolves_nickname_and_emits(self) -> None:
        result = self._run(
            [
                RawDialogTurn("T1", "inspector", "老铁山灯塔旋转主灯需要检修什么？"),
                RawDialogTurn("T2", "inspector", "灯笼的碳刷怎么查？"),
            ],
            "CHK-DEC-PINNED",
        )
        self.assertEqual(result["decision"]["outcome"], "EMIT_CHECKLIST")
        self.assertIn("SPEC-OPTIC-03", result["grounding"]["cited_doc_ids"])

    def test_lighthouse_mention_with_unrelated_topic_is_refused(self) -> None:
        result = self._run(
            [RawDialogTurn("T1", "inspector", "灯塔旁边新开的餐厅收银系统开票二维码怎么配置？")],
            "CHK-DEC-REFUSE",
        )
        self.assertEqual(result["decision"]["outcome"], "REFUSE")
        self.assertEqual(result["grounding"]["status"], "REFUSED_OOD")
        self.assertEqual(result["grounding"]["reason_code"], "OOD_MAINTENANCE_UNRELATED")
        self.assertEqual(result["grounding"]["claims"], [])
        entries = {e.entry_id: e for e in self.pipeline.cite_ledger.list_entries()}
        self.assertEqual(entries["CHK-DEC-REFUSE"].decision_status, "REFUSED_IRRELEVANT")

    def test_reversed_limit_sentence_does_not_pass_pipeline_verification(self) -> None:
        result = self._run(
            [RawDialogTurn("T1", "inspector", "9370MHz RACON 驻波比检修")],
            "CHK-DEC-FLIP",
            candidate_sentences=["依据 SPEC-RACON-09：核查馈线驻波比不小于1.35。"],
        )
        self.assertEqual(result["grounding"]["status"], "REFUSED_UNGROUNDED")
        self.assertEqual(
            result["grounding"]["claims"][0]["reason_code"], "LIMIT_DIRECTION_INVERTED"
        )
        self.assertEqual(result["grounding"]["cited_doc_ids"], [])
        entries = {e.entry_id: e for e in self.pipeline.cite_ledger.list_entries()}
        self.assertEqual(entries["CHK-DEC-FLIP"].decision_status, "REFUSED_UNGROUNDED")


class TestAmbiguityScopeResolution(unittest.TestCase):
    """Authorized recall scope may pin a nickname without an extra question."""

    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        self.pipeline = LighthouseOpsRagPipeline(
            db_path=Path(self._tmpdir.name) / "scope.sqlite3",
            export_path=Path(self._tmpdir.name) / "scope_ledger.json",
        )

    def tearDown(self) -> None:
        self._tmpdir.cleanup()

    def _query(self, inspector: InspectorContext, text: str, entry_id: str):
        return self.pipeline.run_inspection_query(
            "SESS-SCOPE",
            [RawDialogTurn("T1", "inspector", text)],
            inspector,
            entry_id=entry_id,
        )

    def test_beacon_nickname_pinned_by_authorized_sea_zone(self) -> None:
        # "无线电信标" can be DGPS or AIS; only AIS clauses fall inside the
        # inspector's East-China ACL scope, so the recall cannot drift.
        inspector = InspectorContext(
            inspector_id="INS-EC",
            allowed_sea_zones=("EAST_CHINA_ARCHIPELAGO",),
            allowed_stations=("LH-EC-11",),
            clearance_tier="REGIONAL_CREW",
            query_utc="2026-08-15T10:00:00Z",
        )
        result = self._query(inspector, "东海群岛航标台的无线电信标需要检修什么？", "CHK-SCOPE-EC")
        self.assertEqual(result["decision"]["outcome"], "EMIT_CHECKLIST")
        self.assertEqual(result["grounding"]["cited_doc_ids"], ["SPEC-AIS-05"])

    def test_status_value_added_to_api_does_not_change_acl_leak_guards(self) -> None:
        inspector = InspectorContext(
            inspector_id="INS-BH-S",
            allowed_sea_zones=("BOHAI_STRAIT",),
            clearance_tier="PUBLIC_COASTAL",
            query_utc="2026-08-15T12:00:00Z",
        )
        result = self._query(inspector, "老铁山灯塔的无线电信标需要检修什么？", "CHK-SCOPE-BH")
        # AIS and restricted-military clauses remain outside the authorized pool.
        self.assertNotIn("SPEC-AIS-05", result["grounding"]["cited_doc_ids"])
        self.assertNotIn("SEC-MIL-01", result["grounding"]["cited_doc_ids"])
