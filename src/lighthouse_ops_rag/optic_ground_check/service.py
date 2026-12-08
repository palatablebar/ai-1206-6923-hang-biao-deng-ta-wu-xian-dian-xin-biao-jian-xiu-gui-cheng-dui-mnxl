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
TOKEN_RE = re.compile(r"[a-z0-9]+(?:[._-][a-z0-9]+)*|[\u4e00-\u9fff]{1,2}", re.IGNORECASE)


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
        return {m.group(0).lower() for m in TOKEN_RE.finditer(text)}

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
    ) -> GroundingReport:
        """Gate OOD queries via Helmholtz free energy, then verify sentence-level anchors."""
        revoked_set = set(revoked_doc_ids)
        blocked_revoked = tuple(sorted(c.doc_id for c in clauses if c.doc_id in revoked_set))
        active_clauses = [c for c in clauses if c.doc_id not in revoked_set]

        ood = self.evaluate_ood(query_text, active_clauses, explicit_logits=explicit_logits)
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
            else self.synthesize_checklist_sentences(active_clauses)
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

            anchor, reason = self._find_best_anchor(stmt, active_clauses, revoked_set)
            if anchor is not None:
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
