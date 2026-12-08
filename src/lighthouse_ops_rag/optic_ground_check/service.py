"""Helmholtz free-energy OOD gate and sentence-level evidence anchor verifier."""

from __future__ import annotations

import math
import re
from typing import Iterable, Sequence

from .contracts import (
    ChecklistClaim,
    EvidenceAnchor,
    GroundingReport,
    OodDiagnostics,
    SupportingClause,
)

DEFAULT_DOMAIN_TERMS: tuple[str, ...] = (
    "灯塔", "航标", "信标", "无线电", "雷达应答器", "racon", "dgps", "ais",
    "差分", "莫尔斯", "摩尔斯", "旋转", "灯笼", "牛眼透镜", "蓄电池", "浮充",
    "光伏", "避雷", "接地", "海区", "航道", "发射机", "天线", "驻波比", "射频",
    "频点", "9370mhz", "305.5khz", "航标通告", "闪光周期", "灯质", "碳刷", "电文",
)

SENTENCE_SPLIT_RE = re.compile(r"[。；;！!\n]+")
TOKEN_RE = re.compile(r"[a-z0-9]+(?:[._-][a-z0-9]+)*|[一-鿿]{1,2}", re.IGNORECASE)
# Unigram CJK characters complement the bigram tokenizer: a checklist sentence that
# reuses the clause wording would otherwise share few 2-char windows with the body.
CJK_CHAR_RE = re.compile(r"[一-鿿]")

NUMBER_PATTERN = r"[0-9]+(?:\.[0-9]+)?"
LIMIT_DIRECTION_RE = re.compile(
    rf"(?P<reading>[^，,。；;：:!?！？]{{0,16}}?)"
    rf"(?P<direction>不得大于|不得小于|不大于|不小于|不超过|不高于|不低于|"
    rf"少于|大于|小于|高于|低于|超过|≥|≤|>=|<=|＞|＜|>|<|以上|以下|之内|以内)"
    rf"\s*(?P<limit>{NUMBER_PATTERN})\s*(?P<unit>[A-Za-zΩ欧姆赫兹分贝伏安瓦%‰]+)?"
)

POSTFIX_LIMIT_RE = re.compile(
    rf"(?P<limit>{NUMBER_PATTERN})\s*(?P<unit>[A-Za-zΩ欧姆赫兹分贝伏安瓦%‰]+)?\s*"
    rf"(?P<direction>以上|以内|之内|以下)"
)

DIRECTION_GROUP: dict[str, str] = {
    "不得大于": "upper",
    "不大于": "upper",
    "不超过": "upper",
    "不高于": "upper",
    "少于": "upper",
    "小于": "upper",
    "低于": "upper",
    "≤": "upper",
    "＜": "upper",
    "<": "upper",
    "超过": "upper",
    "以下": "upper",
    "之内": "upper",
    "以内": "upper",
    "不得小于": "lower",
    "不小于": "lower",
    "不低于": "lower",
    "大于": "lower",
    "高于": "lower",
    "以上": "lower",
    "≥": "lower",
    "＞": "lower",
    ">": "lower",
}

def _extract_limit_directives(text: str) -> list[tuple[str, str, str, str]]:
    """Return (reading, direction, limit, unit) for every numeric limit phrase in text."""
    found: list[tuple[str, str, str, str]] = []
    for match in LIMIT_DIRECTION_RE.finditer(text):
        direction = DIRECTION_GROUP.get(match.group("direction"))
        if direction is None:
            continue
        reading = re.sub(r"^[依据\s，,。；;：:]+", "", match.group("reading")).strip()
        found.append((reading, direction, match.group("limit"), match.group("unit") or ""))
    for match in POSTFIX_LIMIT_RE.finditer(text):
        direction = DIRECTION_GROUP.get(match.group("direction"))
        if direction is None:
            continue
        found.append(("", direction, match.group("limit"), match.group("unit") or ""))
    return found


def shifted_logsumexp(values: Sequence[float]) -> float:
    """Compute log(sum(exp(x))) safely without overflow or underflow on extreme logits."""
    if not values:
        return -1e9
    peak = max(values)
    total = sum(math.exp(v - peak) for v in values)
    return peak + math.log(max(1e-300, total))


def shifted_softmax(logits: Sequence[float], temperature: float = 1.0) -> tuple[float, ...]:
    """Compute temperature-scaled softmax probabilities stably via max-shift."""
    if not logits:
        return ()
    temp = max(1e-6, float(temperature))
    scaled = [float(z) / temp for z in logits]
    peak = max(scaled)
    exps = [math.exp(s - peak) for s in scaled]
    denom = sum(exps)
    if denom <= 0.0:
        uniform = 1.0 / len(logits)
        return tuple(uniform for _ in logits)
    return tuple(val / denom for val in exps)


def helmholtz_free_energy(logits: Sequence[float], temperature: float = 1.0) -> float:
    """Compute Helmholtz free energy F(x) = -T * logsumexp(logits / T)."""
    if not logits:
        return 1e6
    temp = max(1e-6, float(temperature))
    scaled = [float(z) / temp for z in logits]
    return -temp * shifted_logsumexp(scaled)


class OpticGroundCheckService:
    """Verifies domain membership via Helmholtz free energy and binds claims to active spans."""

    def __init__(
        self,
        temperature: float = 1.35,
        free_energy_max: float = -1.15,
        min_calibrated_prob: float = 0.36,
        min_domain_overlap: float = 0.12,
        min_sentence_support: float = 0.22,
        domain_terms: Sequence[str] | None = None,
    ) -> None:
        self._temperature = temperature
        self._free_energy_max = free_energy_max
        self._min_calibrated_prob = min_calibrated_prob
        self._min_domain_overlap = min_domain_overlap
        self._min_sentence_support = min_sentence_support
        self._domain_terms = tuple(t.lower() for t in (domain_terms or DEFAULT_DOMAIN_TERMS))

    def _tokens(self, text: str) -> set[str]:
        tokens = {m.group(0).lower() for m in TOKEN_RE.finditer(text)}
        tokens.update(CJK_CHAR_RE.findall(text))
        return tokens

    def compute_domain_overlap(self, query_text: str) -> float:
        """Compute fraction of maritime beacon vocabulary matched against query tokens/substrings."""
        q_lower = query_text.lower()
        hits = sum(1 for term in self._domain_terms if term in q_lower)
        if hits == 0:
            return 0.0
        return min(1.0, hits / 3.0)

    def build_evidence_logits(self, clauses: Sequence[SupportingClause]) -> list[float]:
        """Convert multi-path retrieval scores into evidence logits for calibration and OOD gating."""
        if not clauses:
            return []
        logits: list[float] = []
        for idx, clause in enumerate(clauses):
            lexical_signal = max(0.0, clause.bm25_score) * 0.95
            semantic_signal = max(0.0, clause.cosine_score) * 3.20
            rank_bonus = max(0.0, 1.2 - 0.35 * idx)
            logits.append(round(lexical_signal + semantic_signal + rank_bonus, 6))
        return logits

    def evaluate_ood(
        self,
        query_text: str,
        clauses: Sequence[SupportingClause],
        explicit_logits: Sequence[float] | None = None,
    ) -> OodDiagnostics:
        """Run Helmholtz free energy + calibrated confidence + domain-overlap OOD gate."""
        domain_overlap = self.compute_domain_overlap(query_text)
        logits = list(explicit_logits) if explicit_logits is not None else self.build_evidence_logits(clauses)

        if not logits and self._is_maintenance_irrelevant(
            query_text, in_domain=domain_overlap >= self._min_domain_overlap
        ):
            return OodDiagnostics(
                free_energy=1e6,
                free_energy_max=self._free_energy_max,
                max_calibrated_prob=0.0,
                min_calibrated_prob=self._min_calibrated_prob,
                domain_overlap=round(domain_overlap, 6),
                min_domain_overlap=self._min_domain_overlap,
                is_ood=True,
                reason_code="OOD_MAINTENANCE_UNRELATED",
            )

        if not logits:
            return OodDiagnostics(
                free_energy=1e6,
                free_energy_max=self._free_energy_max,
                max_calibrated_prob=0.0,
                min_calibrated_prob=self._min_calibrated_prob,
                domain_overlap=domain_overlap,
                min_domain_overlap=self._min_domain_overlap,
                is_ood=True,
                reason_code="OOD_NO_AUTHORIZED_EVIDENCE",
            )

        probs = shifted_softmax(logits, self._temperature)
        max_prob = max(probs) if probs else 0.0
        free_e = helmholtz_free_energy(logits, self._temperature)

        if domain_overlap < self._min_domain_overlap:
            return OodDiagnostics(
                free_energy=round(free_e, 6),
                free_energy_max=self._free_energy_max,
                max_calibrated_prob=round(max_prob, 6),
                min_calibrated_prob=self._min_calibrated_prob,
                domain_overlap=round(domain_overlap, 6),
                min_domain_overlap=self._min_domain_overlap,
                is_ood=True,
                reason_code="OOD_LOW_DOMAIN_OVERLAP",
            )

        if free_e > self._free_energy_max:
            return OodDiagnostics(
                free_energy=round(free_e, 6),
                free_energy_max=self._free_energy_max,
                max_calibrated_prob=round(max_prob, 6),
                min_calibrated_prob=self._min_calibrated_prob,
                domain_overlap=round(domain_overlap, 6),
                min_domain_overlap=self._min_domain_overlap,
                is_ood=True,
                reason_code="OOD_FREE_ENERGY_EXCEEDED",
            )

        if max_prob < self._min_calibrated_prob and len(logits) > 1:
            return OodDiagnostics(
                free_energy=round(free_e, 6),
                free_energy_max=self._free_energy_max,
                max_calibrated_prob=round(max_prob, 6),
                min_calibrated_prob=self._min_calibrated_prob,
                domain_overlap=round(domain_overlap, 6),
                min_domain_overlap=self._min_domain_overlap,
                is_ood=True,
                reason_code="OOD_LOW_CALIBRATED_CONFIDENCE",
            )

        return OodDiagnostics(
            free_energy=round(free_e, 6),
            free_energy_max=self._free_energy_max,
            max_calibrated_prob=round(max_prob, 6),
            min_calibrated_prob=self._min_calibrated_prob,
            domain_overlap=round(domain_overlap, 6),
            min_domain_overlap=self._min_domain_overlap,
            is_ood=False,
            reason_code="IN_DOMAIN_VERIFIED",
        )

    def _is_maintenance_irrelevant(self, query_text: str, in_domain: bool) -> bool:
        """Return True when the utterance is not a lighthouse/beacon maintenance request.

        A query that merely mentions a lighthouse word but asks about something else
        (unrelated topic words) must be refused, not answered with beacon steps.
        """
        if not in_domain:
            return False
        q_lower = query_text.lower()
        mentions_device = any(term in q_lower for term in self._domain_terms)
        if not mentions_device:
            return False
        # Strip out the maintenance vocabulary itself; whatever remains is the real topic.
        remainder = q_lower
        for term in sorted(self._domain_terms, key=len, reverse=True):
            remainder = remainder.replace(term, " ")
        remainder = re.sub(r"[\s\d.,;:!?、，。；：！？()（）\-]", "", remainder)
        # An explicit non-maintenance topic wins even when generic checklist words
        # ("步骤", "怎么配置") also appear: the device word was only name-dropped.
        # ("天气" inside "天气预报" is harmless because the suffix never occurs in
        # a beacon/auxiliary maintenance question.)
        foreign_cues = (
            "餐厅", "收银", "咖啡", "开票", "二维码", "点餐", "外卖", "菜单", "菜谱",
            "股票", "彩票", "星座", "旅游", "机票", "酒店", "快递", "购物",
            "电影", "音乐", "游戏", "翻译", "聊天", "笑话", "新闻", "邮件", "简历",
            "日历", "天气", "气温", "面试",
        )
        if any(cue in q_lower for cue in foreign_cues):
            return True
        maintenance_cues = (
            "检修", "巡检", "核对", "检查", "测试", "排查", "校核", "测量", "维护",
            "查", "故障", "告警", "超标", "越限", "阈值", "限值", "上限", "下限",
            "步骤", "规程", "通告", "有效", "作废", "版本", "参数", "读数", "整定",
            "更换", "怎么", "如何", "多少",
        )
        if any(cue in q_lower for cue in maintenance_cues):
            return False
        equipment_cues = (
            "碳刷", "透镜", "灯器", "驻波比", "电压", "电流", "频点", "频率", "接地",
            "电阻", "天调", "发射机", "天线", "蓄电池", "浮充", "周期", "编码", "电文",
            "功率", "电源", "馈线", "灯质", "密封", "遥测", "脉冲", "信道", "时隙",
        )
        if any(cue in q_lower for cue in equipment_cues):
            return False
        # A beacon word with a substantial unrelated remainder is off-topic.
        return len(remainder) >= 8

    def _verify_limit_directions(self, statement: str, clause: SupportingClause) -> tuple[bool, list[str]]:
        """Cross-check numeric limit comparison directions in statement against the clause.

        A sentence that flips "不大于" into "不小于" (or an ordering symbol the other
        way round) must not pass verification even if its token overlap is high.
        """
        stmt_limits = _extract_limit_directives(statement)
        body_limits = _extract_limit_directives(clause.body)
        body_by_limit: dict[str, tuple[str, str, str]] = {}
        for reading, direction, limit, unit in body_limits:
            body_by_limit[limit] = (reading, direction, unit)
        issues: list[str] = []
        for reading, direction, limit, unit in stmt_limits:
            source = body_by_limit.get(limit)
            if source is None:
                # A numeric limit that no supporting clause states is not verified
                # evidence; it must be flagged rather than silently anchored.
                issues.append(f"LIMIT_VALUE_UNSUPPORTED:{limit}")
                continue
            source_reading, source_direction, source_unit = source
            if source_unit and unit and source_unit.lower() != unit.lower():
                issues.append(f"LIMIT_UNIT_MISMATCH:{limit}")
                continue
            if direction != source_direction:
                issues.append(f"LIMIT_DIRECTION_MISMATCH:{limit}:{direction}!={source_direction}")
                continue
            # Reading names may legitimately be shortened in a checklist sentence;
            # only the comparison direction and the unit are authoritative.
        return (len(issues) == 0, issues)

    def synthesize_checklist_sentences(self, clauses: Sequence[SupportingClause]) -> list[str]:
        """Synthesize concise inspection sentences directly from active authorized clause bodies."""
        sentences: list[str] = []
        for clause in clauses[:3]:
            parts = [p.strip() for p in SENTENCE_SPLIT_RE.split(clause.body) if p.strip()]
            for part in parts[:2]:
                sentences.append(f"依据 {clause.clause_id}：{part}。")
        return sentences

    def _find_best_anchor(
        self,
        statement: str,
        clauses: Sequence[SupportingClause],
        forbidden_ids: set[str],
    ) -> tuple[EvidenceAnchor | None, str]:
        stmt_tokens = self._tokens(statement)
        if not stmt_tokens:
            return None, "UNGROUNDED_EMPTY_CLAIM"

        best_clause: SupportingClause | None = None
        best_score = 0.0
        for clause in clauses:
            if clause.doc_id in forbidden_ids or clause.clause_id in forbidden_ids:
                continue
            clause_tokens = self._tokens(f"{clause.title} {clause.body}")
            if not clause_tokens:
                continue
            overlap = len(stmt_tokens & clause_tokens) / max(1, len(stmt_tokens))
            if overlap > best_score:
                best_score = overlap
                best_clause = clause

        if best_clause is None or best_score < self._min_sentence_support:
            return None, "UNGROUNDED_CLAIM"

        # Locate tightest span inside clause.body
        body = best_clause.body
        segments = [seg.strip() for seg in SENTENCE_SPLIT_RE.split(body) if seg.strip()]
        best_seg = segments[0] if segments else body[:80]
        best_seg_score = -1.0
        for seg in segments:
            seg_tokens = self._tokens(seg)
            sc = len(stmt_tokens & seg_tokens) / max(1, len(stmt_tokens))
            if sc > best_seg_score:
                best_seg_score = sc
                best_seg = seg

        pos = body.find(best_seg)
        char_start = pos if pos >= 0 else 0
        char_end = char_start + len(best_seg)
        return (
            EvidenceAnchor(
                doc_id=best_clause.doc_id,
                clause_id=best_clause.clause_id,
                char_start=char_start,
                char_end=char_end,
                quoted_snippet=body[char_start:char_end],
                support_score=round(best_score, 4),
            ),
            "GROUNDED",
        )

    def verify_and_ground(
        self,
        query_text: str,
        clauses: Sequence[SupportingClause],
        candidate_sentences: Sequence[str] | None = None,
        revoked_doc_ids: Iterable[str] = (),
        explicit_logits: Sequence[float] | None = None,
        emit_checklist: bool = True,
    ) -> GroundingReport:
        """Gate OOD queries via Helmholtz free energy, then verify sentence-level anchors."""
        revoked_set = set(revoked_doc_ids)
        blocked_revoked = tuple(sorted(c.doc_id for c in clauses if c.doc_id in revoked_set))
        active_clauses = [c for c in clauses if c.doc_id not in revoked_set]

        ood = self.evaluate_ood(query_text, active_clauses, explicit_logits=explicit_logits)
        if not ood.is_ood and self._is_maintenance_irrelevant(
            query_text, in_domain=ood.domain_overlap >= self._min_domain_overlap
        ):
            # Merely naming a lighthouse does not make an unrelated request an
            # inspection checklist; refuse it explicitly instead of emitting steps.
            return GroundingReport(
                status="REFUSED_OOD",
                reason_code="OOD_MAINTENANCE_UNRELATED",
                claims=(),
                grounding_ratio=0.0,
                cited_doc_ids=(),
                cited_clause_ids=(),
                blocked_revoked_doc_ids=blocked_revoked,
                ood_diagnostics=OodDiagnostics(
                    free_energy=ood.free_energy,
                    free_energy_max=ood.free_energy_max,
                    max_calibrated_prob=ood.max_calibrated_prob,
                    min_calibrated_prob=ood.min_calibrated_prob,
                    domain_overlap=ood.domain_overlap,
                    min_domain_overlap=ood.min_domain_overlap,
                    is_ood=True,
                    reason_code="OOD_MAINTENANCE_UNRELATED",
                ),
            )
        if ood.is_ood:
            return GroundingReport(
                status="REFUSED_OOD",
                reason_code=ood.reason_code,
                claims=(),
                grounding_ratio=0.0,
                cited_doc_ids=(),
                cited_clause_ids=(),
                blocked_revoked_doc_ids=blocked_revoked,
                ood_diagnostics=ood,
            )

        sentences = (
            list(candidate_sentences)
            if candidate_sentences is not None
            else (
                self.synthesize_checklist_sentences(active_clauses) if emit_checklist else []
            )
        )
        claims: list[ChecklistClaim] = []
        cited_docs: list[str] = []
        cited_clauses: list[str] = []

        for idx, stmt in enumerate(sentences):
            # Explicitly block if sentence tries to cite a revoked doc ID directly
            direct_revoked_hit = next((rid for rid in revoked_set if rid in stmt), None)
            if direct_revoked_hit:
                claims.append(
                    ChecklistClaim(
                        sentence_index=idx,
                        statement=stmt,
                        grounded=False,
                        anchor=None,
                        reason_code="REVOKED_CITE_BLOCKED",
                    )
                )
                continue

            # Check comparison directions first: a sentence whose numeric limit is
            # reversed against every clause bearing that limit must not pass, even
            # if paraphrase differences would otherwise hide the mismatch.
            stmt_limits = _extract_limit_directives(stmt)
            if stmt_limits:
                limit_clauses = [
                    c
                    for c in active_clauses
                    if c.doc_id not in revoked_set
                    and {lim for _, _, lim, _ in _extract_limit_directives(c.body)}
                    & {lim for _, _, lim, _ in stmt_limits}
                ]
                compatible = any(
                    self._verify_limit_directions(stmt, c)[0] for c in limit_clauses
                )
                if limit_clauses and not compatible:
                    claims.append(
                        ChecklistClaim(
                            sentence_index=idx,
                            statement=stmt,
                            grounded=False,
                            anchor=None,
                            reason_code="LIMIT_DIRECTION_INVERTED",
                        )
                    )
                    continue

            # Any bare numeric value in the sentence that the matched clause never
            # states is an invented limit, even if no comparison word precedes it.
            # Ignore digits embedded in identifiers such as "SPEC-RACON-09".
            bare_numbers = [
                m.group(0)
                for m in re.finditer(r"(?<![A-Za-z0-9._-])" + NUMBER_PATTERN, stmt)
                if not any(m.group(0) == lim for _, _, lim, _ in stmt_limits)
            ]
            if bare_numbers:
                candidates_with_numbers = [
                    c
                    for c in active_clauses
                    if c.doc_id not in revoked_set
                    and all(num in c.body for num in bare_numbers)
                ]
                if not candidates_with_numbers:
                    claims.append(
                        ChecklistClaim(
                            sentence_index=idx,
                            statement=stmt,
                            grounded=False,
                            anchor=None,
                            reason_code="UNSUPPORTED_NUMERIC_LIMIT",
                        )
                    )
                    continue

            anchor, reason = self._find_best_anchor(stmt, active_clauses, revoked_set)
            if anchor is not None:
                anchor_clause = next(
                    (c for c in active_clauses if c.clause_id == anchor.clause_id), None
                )
                directions_ok = True
                direction_issues: list[str] = []
                if anchor_clause is not None:
                    directions_ok, direction_issues = self._verify_limit_directions(
                        stmt, anchor_clause
                    )
                if not directions_ok:
                    # A reversed "≤ / ≥" or "不大于 / 不小于" phrase must never pass;
                    # neither may a numeric value the clause never states.
                    reversed_direction = any(
                        issue.startswith(("LIMIT_DIRECTION_MISMATCH", "LIMIT_UNIT_MISMATCH"))
                        for issue in direction_issues
                    )
                    claims.append(
                        ChecklistClaim(
                            sentence_index=idx,
                            statement=stmt,
                            grounded=False,
                            anchor=None,
                            reason_code=(
                                "LIMIT_DIRECTION_INVERTED"
                                if reversed_direction
                                else "UNSUPPORTED_NUMERIC_LIMIT"
                            ),
                        )
                    )
                    continue
                claims.append(
                    ChecklistClaim(
                        sentence_index=idx,
                        statement=stmt,
                        grounded=True,
                        anchor=anchor,
                        reason_code=reason,
                    )
                )
                if anchor.doc_id not in cited_docs:
                    cited_docs.append(anchor.doc_id)
                if anchor.clause_id not in cited_clauses:
                    cited_clauses.append(anchor.clause_id)
            else:
                claims.append(
                    ChecklistClaim(
                        sentence_index=idx,
                        statement=stmt,
                        grounded=False,
                        anchor=None,
                        reason_code=reason,
                    )
                )

        grounded_count = sum(1 for c in claims if c.grounded)
        ratio = grounded_count / max(1, len(claims)) if claims else 0.0
        status = "VERIFIED" if grounded_count > 0 and grounded_count == len(claims) else "PARTIAL_GROUNDED"
        if grounded_count == 0:
            status = "REFUSED_UNGROUNDED"
        return GroundingReport(
            status=status,
            reason_code="GROUNDED_CHECKLIST_READY" if status == "VERIFIED" else "PARTIAL_OR_UNGROUNDED",
            claims=tuple(claims),
            grounding_ratio=round(ratio, 4),
            cited_doc_ids=tuple(cited_docs),
            cited_clause_ids=tuple(cited_clauses),
            blocked_revoked_doc_ids=blocked_revoked,
            ood_diagnostics=ood,
        )
