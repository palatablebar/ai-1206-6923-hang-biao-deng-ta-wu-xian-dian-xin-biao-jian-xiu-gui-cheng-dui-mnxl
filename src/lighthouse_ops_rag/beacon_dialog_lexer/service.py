"""Service for zero-width cleaning, NFKC alignment, and multi-turn coreference resolution."""

from __future__ import annotations

import re
import unicodedata
from typing import Sequence

from .contracts import (
    AmbiguityDiagnostic,
    CharOffsetSpan,
    CorefBinding,
    DialogSessionState,
    ExtractedEntity,
    LexedTurnResult,
    RawDialogTurn,
)

ZERO_WIDTH_SET = frozenset({
    "\u200b", "\u200c", "\u200d", "\u200e", "\u200f", "\ufeff", "\u2060", "\u00ad",
})

STATION_RE = re.compile(r"\blh-[a-z]{2,4}-\d{2,3}\b", re.IGNORECASE)
FREQ_RE = re.compile(r"\b\d+(?:\.\d+)?\s*(?:mhz|khz|ghz|hz)\b", re.IGNORECASE)
VOLTAGE_RE = re.compile(r"\b\d+(?:\.\d+)?\s*v\b", re.IGNORECASE)
VSWR_RE = re.compile(r"(?:驻波比|vswr)\s*[:：<=≤]?\s*(\d+(?:\.\d+)?)", re.IGNORECASE)

BEACON_TYPE_ALIASES: dict[str, tuple[str, ...]] = {
    "RACON": ("racon", "雷达应答器", "x波段应答器"),
    "DGPS_BEACON": ("dgps", "差分信标", "差分无线电信标", "rtcm"),
    "AIS_ATON": ("ais", "ais航标", "21号电文", "实体航标台"),
    "ROTATING_OPTIC": ("牛眼透镜", "旋转主灯", "旋转灯器", "闪光周期"),
    "SOLAR_LED_LANTERN": ("led灯笼", "光伏", "太阳能灯器", "北斗短报文"),
}

SEA_ZONE_ALIASES: dict[str, tuple[str, ...]] = {
    "BOHAI_STRAIT": ("渤海海峡", "老铁山", "bohai_strait"),
    "EAST_CHINA_ARCHIPELAGO": ("东海群岛", "east_china_archipelago"),
    "SOUTH_REEF_SECTOR": ("南海岛礁", "south_reef_sector"),
    "TAIWAN_STRAIT_NORTH": ("台湾海峡北区", "taiwan_strait_north"),
    "RESTRICTED_MILITARY_CHANNEL": ("管制军用航道", "军用航道", "restricted_military_channel"),
}

# Colloquial device nicknames whose surface form alone can denote more than one
# equipment family.  They resolve only when the dialog (or the known equipment
# scope) has already pinned one of the candidate families; otherwise a checklist
# built on the guess would recall the wrong readings, so the system must ask.
COLLOQUIAL_BEACON_TERMS: dict[str, tuple[str, ...]] = {
    "灯笼": ("ROTATING_OPTIC", "SOLAR_LED_LANTERN"),
    "灯器": ("ROTATING_OPTIC", "SOLAR_LED_LANTERN"),
    "信标": ("DGPS_BEACON", "AIS_ATON"),
    "无线电信标": ("DGPS_BEACON", "AIS_ATON"),
    "应答器": ("RACON", "AIS_ATON"),
    "航标台": ("AIS_ATON", "DGPS_BEACON"),
}

# Reading names that are shared by physically different indicators.  Asking for
# "电压" or "频点" without a unit/context can match several clause readings, so a
# unique clause bearing the exact reading name is required before emitting.
AMBIGUOUS_READING_TERMS: dict[str, tuple[str, ...]] = {
    "电压": ("浮充电压", "发射管阴极电压", "蓄电池端电压"),
    "频点": ("工作频点", "本振频点", "中频频点"),
    "功率": ("发射功率", "功放输出功率", "降额功率"),
    "周期": ("闪光周期", "心跳周期", "巡检周期"),
}

PRONOUN_SPECS: tuple[tuple[str, str], ...] = (
    ("这座灯塔", "station"),
    ("该灯塔", "station"),
    ("该台站", "station"),
    ("那个台站", "station"),
    ("上述应答器", "beacon_type"),
    ("该应答器", "beacon_type"),
    ("该信标", "beacon_type"),
    ("它", "beacon_or_station"),
    ("那个频点", "frequency"),
    ("该频点", "frequency"),
)

INTENT_KEYWORDS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("notice_validity", ("作废", "有效", "航标通告", "替代", "废止", "版本")),
    ("fault_troubleshoot", ("故障", "告警", "失锁", "漂移", "降额", "异常", "中断", "损坏", "排查")),
    ("parameter_limit", ("多少", "阈值", "上限", "电压", "驻波比", "欧姆", "电阻", "频点", "偏差")),
    ("inspection_checklist", ("检修", "巡检", "核对", "步骤", "规程", "检查", "测试")),
)


class BeaconDialogLexerService:
    """Normalizes maritime maintenance utterances while preserving exact char and byte offsets."""

    def normalize_with_alignment(
        self, raw_text: str
    ) -> tuple[str, tuple[tuple[int, int], ...], tuple[int, ...], tuple[str, ...]]:
        """Normalize zero-width and full-width characters while retaining original char/UTF-8 maps."""
        utf8_offsets: list[int] = [0]
        running_bytes = 0
        for ch in raw_text:
            running_bytes += len(ch.encode("utf-8"))
            utf8_offsets.append(running_bytes)

        norm_chars: list[str] = []
        char_map: list[tuple[int, int]] = []
        anomalies: set[str] = set()

        for idx, ch in enumerate(raw_text):
            if ch in ZERO_WIDTH_SET:
                anomalies.add("ZERO_WIDTH_STRIPPED")
                continue
            if unicodedata.category(ch).startswith("M"):
                anomalies.add("COMBINING_MARK_ATTACHED")
                if char_map:
                    prev_start, _ = char_map[-1]
                    char_map[-1] = (prev_start, idx + 1)
                continue
            nfkc = unicodedata.normalize("NFKC", ch)
            if nfkc != ch:
                anomalies.add("NFKC_NORMALIZED")
            if ord(ch) > 0xFFFF:
                anomalies.add("ASTRAL_SYMBOL_PRESENT")
            lowered = nfkc.lower()
            for sub in lowered:
                norm_chars.append(sub)
                char_map.append((idx, idx + 1))

        return "".join(norm_chars), tuple(char_map), tuple(utf8_offsets), tuple(sorted(anomalies))

    def build_span(
        self,
        raw_text: str,
        char_map: Sequence[tuple[int, int]],
        utf8_offsets: Sequence[int],
        norm_start: int,
        norm_end: int,
    ) -> CharOffsetSpan:
        """Convert normalized [norm_start, norm_end) indices to raw char and UTF-8 byte offsets."""
        if norm_start < 0 or norm_end > len(char_map) or norm_start >= norm_end:
            return CharOffsetSpan(
                norm_start=norm_start,
                norm_end=norm_end,
                orig_start=0,
                orig_end=0,
                utf8_start=0,
                utf8_end=0,
                surface_text="",
            )
        orig_start = char_map[norm_start][0]
        orig_end = char_map[norm_end - 1][1]
        utf8_start = utf8_offsets[orig_start]
        utf8_end = utf8_offsets[orig_end]
        return CharOffsetSpan(
            norm_start=norm_start,
            norm_end=norm_end,
            orig_start=orig_start,
            orig_end=orig_end,
            utf8_start=utf8_start,
            utf8_end=utf8_end,
            surface_text=raw_text[orig_start:orig_end],
        )

    def _classify_intent(self, normalized_text: str) -> str:
        for intent, keywords in INTENT_KEYWORDS:
            if any(kw in normalized_text for kw in keywords):
                return intent
        return "general_ops"

    def _covered_by_span(
        self, start: int, end: int, spans: Sequence[tuple[int, int]]
    ) -> bool:
        return any(s <= start and end <= e for s, e in spans)

    def _detect_ambiguities(
        self,
        norm_text: str,
        explicit_type_spans: Sequence[tuple[int, int]],
        pronoun_spans: Sequence[tuple[int, int]],
        established_types: Sequence[str],
        established_readings: Sequence[str] = (),
    ) -> tuple[list[AmbiguityDiagnostic], set[str]]:
        """Detect colloquial device names and shared reading names that cannot be pinned down.

        Returns unresolved diagnostics plus device types that the earlier conversation
        already fixed (so a follow-up needs no extra question).
        """
        ambiguities: list[AmbiguityDiagnostic] = []
        resolved_types: set[str] = set()

        for term, candidates in COLLOQUIAL_BEACON_TERMS.items():
            start = norm_text.find(term)
            if start == -1 or self._covered_by_span(start, start + len(term), explicit_type_spans):
                continue
            if self._covered_by_span(start, start + len(term), pronoun_spans):
                continue
            matched = [c for c in candidates if c in established_types]
            if len(matched) == 1:
                resolved_types.add(matched[0])
                continue
            ambiguities.append(
                AmbiguityDiagnostic(
                    slot="beacon_type",
                    surface=term,
                    candidates=tuple(matched or candidates),
                    reason_code="AMBIGUOUS_DEVICE_NICKNAME",
                )
            )

        for term, readings in AMBIGUOUS_READING_TERMS.items():
            start = norm_text.find(term)
            if start == -1:
                continue
            present = [r for r in readings if r in norm_text]
            if len(present) == 1:
                continue
            # If the conversation already asked about exactly one of these readings,
            # the follow-up shorthand ("电压") means that reading; no extra question.
            established = [r for r in readings if r in established_readings]
            if len(established) == 1:
                continue
            # Report the readings seen in this dialog when there is more than one,
            # otherwise the full canonical set for that shorthand.
            pool = established or present or list(readings)
            ambiguities.append(
                AmbiguityDiagnostic(
                    slot="reading",
                    surface=term,
                    candidates=tuple(pool),
                    reason_code="AMBIGUOUS_READING_NAME",
                )
            )
        return ambiguities, resolved_types

    def lex_turn(self, turn: RawDialogTurn, state: DialogSessionState) -> LexedTurnResult:
        """Clean utterance, extract beacon entities with exact offsets, and resolve coreferences."""
        norm_text, char_map, utf8_offsets, anomalies = self.normalize_with_alignment(turn.text)
        entities: list[ExtractedEntity] = []

        for match in STATION_RE.finditer(norm_text):
            span = self.build_span(turn.text, char_map, utf8_offsets, match.start(), match.end())
            canonical = match.group(0).upper()
            entities.append(
                ExtractedEntity("station_id", canonical, span.surface_text, span, turn.turn_id)
            )
            state.active_station_id = canonical
            if canonical not in state.mentioned_station_ids:
                state.mentioned_station_ids.append(canonical)

        for match in FREQ_RE.finditer(norm_text):
            span = self.build_span(turn.text, char_map, utf8_offsets, match.start(), match.end())
            canonical = re.sub(r"\s+", "", match.group(0)).upper()
            entities.append(
                ExtractedEntity("frequency", canonical, span.surface_text, span, turn.turn_id)
            )
            state.active_frequency = canonical

        for match in VOLTAGE_RE.finditer(norm_text):
            span = self.build_span(turn.text, char_map, utf8_offsets, match.start(), match.end())
            canonical = re.sub(r"\s+", "", match.group(0)).upper()
            entities.append(
                ExtractedEntity("voltage", canonical, span.surface_text, span, turn.turn_id)
            )

        for match in VSWR_RE.finditer(norm_text):
            span = self.build_span(turn.text, char_map, utf8_offsets, match.start(1), match.end(1))
            entities.append(
                ExtractedEntity("vswr_limit", match.group(1), span.surface_text, span, turn.turn_id)
            )

        explicit_type_spans: list[tuple[int, int]] = []
        hit_types: set[str] = set()
        for beacon_type, aliases in BEACON_TYPE_ALIASES.items():
            if any(alias in norm_text for alias in aliases):
                hit_types.add(beacon_type)
            for alias in aliases:
                idx = norm_text.find(alias)
                if idx != -1:
                    span = self.build_span(
                        turn.text, char_map, utf8_offsets, idx, idx + len(alias)
                    )
                    entities.append(
                        ExtractedEntity(
                            "beacon_type", beacon_type, span.surface_text, span, turn.turn_id
                        )
                    )
                    state.active_beacon_type = beacon_type
                    if beacon_type not in state.mentioned_beacon_types:
                        state.mentioned_beacon_types.append(beacon_type)
                    break
            # Record every occurrence of every explicit alias, including aliases that
            # nest inside a longer one ("应答器" inside "雷达应答器"), so a nickname
            # search never re-opens an already explicit device mention.
            for alias in aliases:
                start = norm_text.find(alias)
                while start != -1:
                    explicit_type_spans.append((start, start + len(alias)))
                    start = norm_text.find(alias, start + 1)
            # A nickname nested inside an explicit alias that was found (e.g.
            # "应答器" inside "雷达应答器") is already pinned by that alias.
        for readings in AMBIGUOUS_READING_TERMS.values():
            for reading in readings:
                if reading in norm_text and reading not in state.mentioned_readings:
                    state.mentioned_readings.append(reading)

        for sea_zone, aliases in SEA_ZONE_ALIASES.items():
            for alias in aliases:
                idx = norm_text.find(alias)
                if idx != -1:
                    span = self.build_span(
                        turn.text, char_map, utf8_offsets, idx, idx + len(alias)
                    )
                    entities.append(
                        ExtractedEntity("sea_zone", sea_zone, span.surface_text, span, turn.turn_id)
                    )
                    state.active_sea_zone = sea_zone
                    break

        bindings: list[CorefBinding] = []
        supplemental_tokens: list[str] = []
        pronoun_spans: list[tuple[int, int]] = []
        pending_pronouns: list[tuple[str, str, tuple[int, int]]] = []
        for pronoun, target_kind in PRONOUN_SPECS:
            start = norm_text.find(pronoun)
            if start == -1:
                continue
            pronoun_spans.append((start, start + len(pronoun)))
            pending_pronouns.append((pronoun, target_kind, (start, start + len(pronoun))))

        # Device families named before this turn, plus any explicitly named now.
        # A type mentioned *now* must not "resolve" a nickname in the same utterance
        # when another family is also named (e.g. "RACON 的灯笼"), which stays ambiguous.
        prior_types = [
            t for t in state.mentioned_beacon_types if t not in hit_types
        ]
        supplemental_family: list[str] = []
        ambiguities, conversation_resolved_types = self._detect_ambiguities(
            norm_text=norm_text,
            explicit_type_spans=explicit_type_spans,
            pronoun_spans=pronoun_spans,
            established_types=prior_types,
            established_readings=list(state.mentioned_readings),
        )
        if conversation_resolved_types and not state.active_beacon_type:
            only = next(iter(conversation_resolved_types))
            state.active_beacon_type = only
            # Carry the disambiguated family into the recall query so the nickname
            # itself cannot pull clauses from the other candidate family.
            if only.lower() not in norm_text:
                supplemental_family.append(only)

        for pronoun, target_kind, (start, end) in pending_pronouns:
            span = self.build_span(turn.text, char_map, utf8_offsets, start, end)
            resolved_val = None
            resolved_kind = target_kind
            if target_kind == "station" and state.active_station_id:
                resolved_val = state.active_station_id
            elif target_kind == "beacon_type" and state.active_beacon_type:
                resolved_val = state.active_beacon_type
            elif target_kind == "frequency" and state.active_frequency:
                resolved_val = state.active_frequency
            elif target_kind == "beacon_or_station":
                if state.active_beacon_type:
                    resolved_val = state.active_beacon_type
                    resolved_kind = "beacon_type"
                elif state.active_station_id:
                    resolved_val = state.active_station_id
                    resolved_kind = "station"
            if resolved_val:
                bindings.append(CorefBinding(pronoun, resolved_kind, resolved_val, span))
                if resolved_val.lower() not in norm_text:
                    supplemental_tokens.append(resolved_val)

        if state.active_station_id and state.active_station_id.lower() not in norm_text:
            supplemental_tokens.append(state.active_station_id)
        if state.active_beacon_type and not any(e.entity_type == "beacon_type" for e in entities):
            if not any(a.slot == "beacon_type" for a in ambiguities):
                supplemental_tokens.append(state.active_beacon_type)
        if state.active_sea_zone and not any(e.entity_type == "sea_zone" for e in entities):
            supplemental_tokens.append(state.active_sea_zone)

        supplemental_tokens.extend(supplemental_family)

        dedup_supplements = list(dict.fromkeys(supplemental_tokens))
        resolved_query = norm_text if not dedup_supplements else f"{norm_text} {' '.join(dedup_supplements)}"
        state.turn_history.append(turn.turn_id)

        return LexedTurnResult(
            turn_id=turn.turn_id,
            raw_text=turn.text,
            normalized_text=norm_text,
            char_to_orig_map=char_map,
            utf8_byte_offsets=utf8_offsets,
            entities=tuple(entities),
            coref_bindings=tuple(bindings),
            resolved_query=resolved_query.strip(),
            intent=self._classify_intent(norm_text),
            detected_anomalies=anomalies,
            ambiguities=tuple(ambiguities),
            clarification_required=bool(ambiguities),
        )

    def lex_conversation(
        self, session_id: str, turns: Sequence[RawDialogTurn]
    ) -> tuple[DialogSessionState, list[LexedTurnResult]]:
        """Process an entire multi-turn dialog sequence and return final state plus turn results."""
        state = DialogSessionState(session_id=session_id)
        results = [self.lex_turn(turn, state) for turn in turns]
        return state, results
