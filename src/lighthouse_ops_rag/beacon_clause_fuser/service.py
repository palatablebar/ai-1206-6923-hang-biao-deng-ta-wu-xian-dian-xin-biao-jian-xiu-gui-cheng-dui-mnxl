"""BM25 + beacon telemetry cosine retrieval with scale-invariant RRF and IPS debiasing."""

from __future__ import annotations

from collections import Counter
import math
import re
from typing import Sequence

from .contracts import (
    ClauseCandidate,
    ClauseFusionResult,
    FusedClauseHit,
)

ALNUM_TOKEN_RE = re.compile(r"[a-z0-9]+(?:[._-][a-z0-9]+)*", re.IGNORECASE)
CJK_SEQ_RE = re.compile(r"[\u4e00-\u9fff]+")


def tokenize_maritime_text(text: str) -> list[str]:
    """Tokenize mixed Chinese/English maritime beacon text into alphanumeric terms and CJK grams."""
    lowered = text.lower()
    tokens: list[str] = []
    for m in ALNUM_TOKEN_RE.finditer(lowered):
        tokens.append(m.group(0))
    for m in CJK_SEQ_RE.finditer(lowered):
        seg = m.group(0)
        for ch in seg:
            tokens.append(ch)
        for idx in range(len(seg) - 1):
            tokens.append(seg[idx : idx + 2])
    return tokens


class BeaconClauseFuserService:
    """Performs BM25 + operating-condition cosine retrieval and scale-invariant RRF fusion."""

    def __init__(
        self,
        bm25_k1: float = 1.45,
        bm25_b: float = 0.72,
        rrf_k: float = 60.0,
        bm25_weight: float = 0.58,
        vector_weight: float = 0.42,
        ips_decay_gamma: float = 0.68,
    ) -> None:
        self._k1 = bm25_k1
        self._b = bm25_b
        self._rrf_k = rrf_k
        self._bm25_weight = bm25_weight
        self._vector_weight = vector_weight
        self._ips_gamma = ips_decay_gamma

    def infer_query_signal_profile(self, query_text: str) -> tuple[float, ...]:
        """Derive a 6D beacon operating-condition vector from query keywords when telemetry is omitted."""
        q = query_text.lower()
        rf_band = 0.90 if any(k in q for k in ("racon", "9370", "雷达", "ais", "305.5", "dgps")) else 0.40
        tx_power = 0.85 if any(k in q for k in ("发射机", "功放", "驻波比", "天调", "接地")) else 0.45
        battery = 0.92 if any(k in q for k in ("蓄电池", "浮充", "光伏", "27.6v", "mppt", "续航")) else 0.45
        weather = 0.90 if any(k in q for k in ("台风", "雷暴", "盐雾", "密封", "防雷")) else 0.65
        optic = 0.95 if any(k in q for k in ("灯笼", "牛眼透镜", "碳刷", "闪光", "灯质", "旋转")) else 0.55
        redundancy = 0.88 if any(k in q for k in ("双驱动", "主备", "双信道", "冗余", "心跳")) else 0.72
        return (rf_band, tx_power, battery, weather, optic, redundancy)

    def _cosine_similarity(self, vec_a: Sequence[float], vec_b: Sequence[float]) -> float:
        dim = min(len(vec_a), len(vec_b))
        if dim == 0:
            return 0.0
        dot = sum(vec_a[i] * vec_b[i] for i in range(dim))
        norm_a = math.sqrt(sum(vec_a[i] * vec_a[i] for i in range(dim)))
        norm_b = math.sqrt(sum(vec_b[i] * vec_b[i] for i in range(dim)))
        if norm_a <= 1e-12 or norm_b <= 1e-12:
            return 0.0
        return max(-1.0, min(1.0, dot / (norm_a * norm_b)))

    def _compute_bm25_scores(
        self, query_tokens: Sequence[str], candidates: Sequence[ClauseCandidate]
    ) -> tuple[list[float], list[tuple[str, ...]]]:
        doc_tokens_list = [tokenize_maritime_text(f"{c.title} {c.body}") for c in candidates]
        n_docs = len(candidates)
        if n_docs == 0:
            return [], []
        avg_dl = sum(len(toks) for toks in doc_tokens_list) / max(1, n_docs)
        if avg_dl <= 0.0:
            avg_dl = 1.0

        unique_q = list(dict.fromkeys(query_tokens))
        df: dict[str, int] = {}
        doc_counters = [Counter(toks) for toks in doc_tokens_list]
        for term in unique_q:
            df[term] = sum(1 for cnt in doc_counters if cnt.get(term, 0) > 0)

        scores: list[float] = []
        matched_list: list[tuple[str, ...]] = []
        for idx, cnt in enumerate(doc_counters):
            dl = len(doc_tokens_list[idx])
            score = 0.0
            matched: list[str] = []
            for term in unique_q:
                tf = cnt.get(term, 0)
                if tf <= 0:
                    continue
                matched.append(term)
                term_df = df[term]
                idf = math.log(((n_docs - term_df + 0.5) / (term_df + 0.5)) + 1.0)
                denom = tf + self._k1 * (1.0 - self._b + self._b * (dl / avg_dl))
                score += idf * ((tf * (self._k1 + 1.0)) / max(1e-9, denom))
            scores.append(score)
            matched_list.append(tuple(matched))
        return scores, matched_list

    def fuse(
        self,
        query_text: str,
        candidates: Sequence[ClauseCandidate],
        query_signal_profile: Sequence[float] | None = None,
        top_k: int = 5,
        bm25_scale_factor: float = 1.0,
        vector_scale_factor: float = 1.0,
    ) -> ClauseFusionResult:
        """Score candidates with BM25 and telemetry cosine, then fuse via scale-invariant RRF."""
        if not candidates:
            return ClauseFusionResult(
                hits=(),
                total_candidates=0,
                fusion_mode="rrf",
                bm25_scale_factor=bm25_scale_factor,
                vector_scale_factor=vector_scale_factor,
                empty_pool_code="EMPTY_AUTHORIZED_POOL",
            )

        q_tokens = tokenize_maritime_text(query_text)
        raw_bm25, matched_terms = self._compute_bm25_scores(q_tokens, candidates)
        scaled_bm25 = [score * bm25_scale_factor for score in raw_bm25]

        q_vec = (
            tuple(float(x) for x in query_signal_profile)
            if query_signal_profile is not None
            else self.infer_query_signal_profile(query_text)
        )
        scaled_cos = [
            self._cosine_similarity(q_vec, cand.signal_profile) * vector_scale_factor
            for cand in candidates
        ]

        bm25_order = sorted(
            range(len(candidates)),
            key=lambda i: (-scaled_bm25[i], candidates[i].clause_id),
        )
        cos_order = sorted(
            range(len(candidates)),
            key=lambda i: (-scaled_cos[i], candidates[i].clause_id),
        )

        bm25_ranks = [0] * len(candidates)
        cos_ranks = [0] * len(candidates)
        for rank_idx, cand_idx in enumerate(bm25_order, start=1):
            bm25_ranks[cand_idx] = rank_idx
        for rank_idx, cand_idx in enumerate(cos_order, start=1):
            cos_ranks[cand_idx] = rank_idx

        rrf_scores: list[float] = []
        for idx in range(len(candidates)):
            rrf = (
                self._bm25_weight / (self._rrf_k + bm25_ranks[idx])
                + self._vector_weight / (self._rrf_k + cos_ranks[idx])
            )
            rrf_scores.append(rrf)

        fused_order = sorted(
            range(len(candidates)),
            key=lambda i: (-rrf_scores[i], bm25_ranks[i], cos_ranks[i], candidates[i].clause_id),
        )

        hits: list[FusedClauseHit] = []
        for final_rank, idx in enumerate(fused_order[: max(1, top_k)], start=1):
            cand = candidates[idx]
            propensity = 1.0 / (final_rank ** self._ips_gamma)
            ips_weight = 1.0 / max(1e-6, propensity)
            hits.append(
                FusedClauseHit(
                    doc_id=cand.doc_id,
                    clause_id=cand.clause_id,
                    title=cand.title,
                    body=cand.body,
                    bm25_score=round(scaled_bm25[idx], 6),
                    cosine_score=round(scaled_cos[idx], 6),
                    bm25_rank=bm25_ranks[idx],
                    cosine_rank=cos_ranks[idx],
                    rrf_score=round(rrf_scores[idx], 8),
                    ips_weight=round(ips_weight, 6),
                    final_rank=final_rank,
                    matched_terms=matched_terms[idx],
                )
            )

        return ClauseFusionResult(
            hits=tuple(hits),
            total_candidates=len(candidates),
            fusion_mode="rrf",
            bm25_scale_factor=bm25_scale_factor,
            vector_scale_factor=vector_scale_factor,
            empty_pool_code=None,
        )
