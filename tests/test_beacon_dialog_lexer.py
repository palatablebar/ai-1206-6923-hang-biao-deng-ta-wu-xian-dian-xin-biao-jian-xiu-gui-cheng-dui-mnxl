"""Unit tests for beacon_dialog_lexer."""

from __future__ import annotations

import unittest

from lighthouse_ops_rag.beacon_dialog_lexer import (
    BeaconDialogLexerService,
    DialogSessionState,
    RawDialogTurn,
)


class TestBeaconDialogLexer(unittest.TestCase):
    def setUp(self) -> None:
        self.lexer = BeaconDialogLexerService()

    def test_nfkc_emoji_combining_char_and_utf8_offset_mapping(self) -> None:
        raw = "🚢 cafe\u0301 值守 ＬＨ－ＢＨ－０４\u200b 发射机 ９３７０ＭＨｚ\u200c RACON"
        turn = RawDialogTurn("T1", "inspector", raw, "2026-08-15T08:00:00Z")
        state = DialogSessionState("S1")
        result = self.lexer.lex_turn(turn, state)

        self.assertIn("ZERO_WIDTH_STRIPPED", result.detected_anomalies)
        self.assertIn("NFKC_NORMALIZED", result.detected_anomalies)
        self.assertIn("ASTRAL_SYMBOL_PRESENT", result.detected_anomalies)
        self.assertIn("COMBINING_MARK_ATTACHED", result.detected_anomalies)

        by_type = {e.entity_type: e for e in result.entities}
        station = by_type["station_id"]
        freq = by_type["frequency"]

        self.assertEqual(station.canonical_value, "LH-BH-04")
        self.assertEqual(raw[station.char_span.orig_start : station.char_span.orig_end], "ＬＨ－ＢＨ－０４")
        self.assertEqual(
            raw.encode("utf-8")[station.char_span.utf8_start : station.char_span.utf8_end].decode("utf-8"),
            "ＬＨ－ＢＨ－０４",
        )
        self.assertEqual(freq.canonical_value, "9370MHZ")
        self.assertEqual(raw[freq.char_span.orig_start : freq.char_span.orig_end], "９３７０ＭＨｚ")
        self.assertEqual(
            raw.encode("utf-8")[freq.char_span.utf8_start : freq.char_span.utf8_end].decode("utf-8"),
            "９３７０ＭＨｚ",
        )

    def test_multi_turn_coreference_resolution_carries_station_and_beacon(self) -> None:
        turns = [
            RawDialogTurn("T1", "inspector", "今天检查渤海海峡 LH-BH-04 的 RACON 应答器。"),
            RawDialogTurn("T2", "inspector", "它还需要核查驻波比吗？"),
        ]
        state, results = self.lexer.lex_conversation("S-COREF", turns)
        self.assertEqual(state.active_station_id, "LH-BH-04")
        self.assertEqual(state.active_beacon_type, "RACON")
        self.assertEqual(state.active_sea_zone, "BOHAI_STRAIT")

        t2 = results[1]
        self.assertTrue(any(b.pronoun == "它" and b.resolved_value == "RACON" for b in t2.coref_bindings))
        self.assertIn("LH-BH-04", t2.resolved_query)
        self.assertIn("RACON", t2.resolved_query)

    def test_vswr_and_voltage_extraction_preserves_fullwidth_slice(self) -> None:
        raw = "电源 ２７．６Ｖ，测量 驻波比：１．３２ 是否越限？"
        res = self.lexer.lex_turn(RawDialogTurn("T3", "inspector", raw), DialogSessionState("S3"))
        types = {e.entity_type: e for e in res.entities}
        self.assertEqual(types["voltage"].canonical_value, "27.6V")
        self.assertEqual(types["voltage"].raw_slice, "２７．６Ｖ")
        self.assertEqual(types["vswr_limit"].canonical_value, "1.32")
        self.assertEqual(types["vswr_limit"].raw_slice, "１．３２")

    def test_intent_classification_distinguishes_validity_fault_and_checklist(self) -> None:
        t_val = self.lexer.lex_turn(
            RawDialogTurn("T1", "inspector", "该航标通告是否已经作废？"), DialogSessionState("S4")
        )
        t_flt = self.lexer.lex_turn(
            RawDialogTurn("T2", "inspector", "发射机驻波比告警故障如何排查？"), DialogSessionState("S4")
        )
        t_chk = self.lexer.lex_turn(
            RawDialogTurn("T3", "inspector", "牛眼透镜旋转电机检修步骤有哪些？"), DialogSessionState("S4")
        )
        self.assertEqual(t_val.intent, "notice_validity")
        self.assertEqual(t_flt.intent, "fault_troubleshoot")
        self.assertEqual(t_chk.intent, "inspection_checklist")

    def test_zero_width_only_utterance_returns_safe_empty_normalized(self) -> None:
        raw = "\u200b\ufeff\u200d"
        res = self.lexer.lex_turn(RawDialogTurn("T4", "inspector", raw), DialogSessionState("S5"))
        self.assertEqual(res.normalized_text, "")
        self.assertEqual(res.entities, ())
        self.assertIn("ZERO_WIDTH_STRIPPED", res.detected_anomalies)

    def test_out_of_bounds_span_request_returns_empty_safe_span(self) -> None:
        norm, cmap, u8, _ = self.lexer.normalize_with_alignment("RACON")
        span = self.lexer.build_span("RACON", cmap, u8, 3, 2)
        self.assertEqual(span.surface_text, "")
        self.assertEqual(span.orig_start, 0)
        self.assertEqual(span.orig_end, 0)


class TestDialogAmbiguityGuards(unittest.TestCase):
    """A colloquial term may denote different devices/readings across beacon families."""

    def setUp(self) -> None:
        self.lexer = BeaconDialogLexerService()

    def _last(self, turns: list[RawDialogTurn]):
        _, results = self.lexer.lex_conversation("S-AMB", turns)
        return results[-1]

    def test_unpinned_nickname_requires_clarification(self) -> None:
        res = self._last([RawDialogTurn("T1", "inspector", "老铁山灯塔的灯笼需要检修什么？")])
        self.assertTrue(res.clarification_required)
        self.assertEqual(res.ambiguities[0].slot, "beacon_type")
        self.assertEqual(res.ambiguities[0].reason_code, "AMBIGUOUS_DEVICE_NICKNAME")
        self.assertEqual(
            set(res.ambiguities[0].candidates), {"ROTATING_OPTIC", "SOLAR_LED_LANTERN"}
        )

    def test_prior_turn_pins_nickname_without_extra_question(self) -> None:
        res = self._last([
            RawDialogTurn("T1", "inspector", "老铁山灯塔旋转主灯需要检修什么？"),
            RawDialogTurn("T2", "inspector", "灯笼的碳刷怎么查？"),
        ])
        self.assertFalse(res.clarification_required)
        self.assertIn("ROTATING_OPTIC", res.resolved_query)

    def test_unpinned_reading_shorthand_requires_clarification(self) -> None:
        res = self._last([RawDialogTurn("T1", "inspector", "老铁山灯塔的蓄电池电压需要查什么？")])
        self.assertTrue(res.clarification_required)
        self.assertEqual(res.ambiguities[0].slot, "reading")
        self.assertEqual(res.ambiguities[0].reason_code, "AMBIGUOUS_READING_NAME")

    def test_reading_pinned_in_prior_turn_needs_no_question(self) -> None:
        res = self._last([
            RawDialogTurn("T1", "inspector", "老铁山灯塔的蓄电池浮充电压需要查什么？"),
            RawDialogTurn("T2", "inspector", "电压多久复核一次？"),
        ])
        self.assertFalse(any(a.slot == "reading" for a in res.ambiguities))

    def test_explicit_device_type_is_not_reopened_as_nickname(self) -> None:
        res = self._last([
            RawDialogTurn("T1", "inspector", "老铁山灯塔 RACON 雷达应答器检修什么？"),
        ])
        self.assertFalse(res.clarification_required)
