"""Data contracts for maritime beacon multi-turn dialog parsing and offset mapping."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class RawDialogTurn:
    """Single turn submitted by a maritime aids-to-navigation inspector."""

    turn_id: str
    speaker: str
    text: str
    timestamp_utc: str = ""


@dataclass(frozen=True)
class CharOffsetSpan:
    """Bijective span mapping normalized indices back to raw string and UTF-8 byte offsets."""

    norm_start: int
    norm_end: int
    orig_start: int
    orig_end: int
    utf8_start: int
    utf8_end: int
    surface_text: str


@dataclass(frozen=True)
class ExtractedEntity:
    """Domain entity extracted from a dialog turn with original text span."""

    entity_type: str
    canonical_value: str
    raw_slice: str
    char_span: CharOffsetSpan
    turn_id: str
    resolved_from_pronoun: bool = False


@dataclass(frozen=True)
class CorefBinding:
    """Anaphora resolution binding a pronoun to a prior active beacon or station."""

    pronoun: str
    target_type: str
    resolved_value: str
    char_span: CharOffsetSpan


@dataclass(frozen=True)
class AmbiguityDiagnostic:
    """A slot whose colloquial surface form can map to more than one equipment/reading family."""

    slot: str
    surface: str
    candidates: tuple[str, ...]
    reason_code: str


@dataclass
class DialogSessionState:
    """Mutable session context carried across multi-turn beacon inspection follow-ups."""

    session_id: str
    active_station_id: str | None = None
    active_beacon_type: str | None = None
    active_sea_zone: str | None = None
    active_frequency: str | None = None
    turn_history: list[str] = field(default_factory=list)
    # Every distinct antecedent mentioned in the session.  Used to tell whether a
    # follow-up pronoun can be resolved silently or must be clarified.
    mentioned_beacon_types: list[str] = field(default_factory=list)
    mentioned_station_ids: list[str] = field(default_factory=list)
    mentioned_readings: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class LexedTurnResult:
    """Normalized turn output with exact character/byte maps, entities, and coreference."""

    turn_id: str
    raw_text: str
    normalized_text: str
    char_to_orig_map: tuple[tuple[int, int], ...]
    utf8_byte_offsets: tuple[int, ...]
    entities: tuple[ExtractedEntity, ...]
    coref_bindings: tuple[CorefBinding, ...]
    resolved_query: str
    intent: str
    detected_anomalies: tuple[str, ...]
    ambiguities: tuple[AmbiguityDiagnostic, ...] = ()
    clarification_required: bool = False
