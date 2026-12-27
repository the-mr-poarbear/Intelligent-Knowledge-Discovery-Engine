"""Standard IR evaluation metrics supporting both Strict (binary) and Discovery (graded) modes."""

from __future__ import annotations

import math
from dataclasses import dataclass

STRICT_MODE = "strict"
DISCOVERY_MODE = "discovery"
VALID_RELEVANCE_MODES = frozenset({STRICT_MODE, DISCOVERY_MODE})


@dataclass(frozen=True, slots=True)
class QueryMetrics:
    recall: float
    precision: float
    rr: float
    ndcg: float


def effective_grade(raw_relevance: int, relevance_mode: str) -> int:
    """
    Map stored qrel relevance ({2=exact/positive, 1=related/negative, 0=irrelevant})
    to the active evaluation mode:
    - strict:    only grade >= 2 counts as relevant (mapped to 1); others become 0.
    - discovery: grade >= 2 stays 2 (full credit); grade == 1 stays 1 (partial credit).
    """
    if raw_relevance <= 0:
        return 0
    if relevance_mode == DISCOVERY_MODE:
        return min(2, int(raw_relevance))
    # Strict QA mode: only exact positives (grade >= 2) are considered hits.
    return 1 if raw_relevance >= 2 else 0


def dcg_at_k(gains: list[int], k: int) -> float:
    total = 0.0
    for idx, gain in enumerate(gains[:k], start=1):
        if gain > 0:
            total += ((2.0 ** gain) - 1.0) / math.log2(idx + 1.0)
    return total


def evaluate_query(
    ranked_doc_refs: list[str],
    raw_qrels: dict[str, int],
    *,
    k: int = 10,
    relevance_mode: str = STRICT_MODE,
) -> QueryMetrics | None:
    """
    Compute Recall@K, Precision@K, Reciprocal Rank (MRR component), and NDCG@K
    for a single query over deduplicated ranked document references.

    Returns None when the query has zero relevant documents under the active mode.
    """
    effective_k = max(1, int(k))
    graded: dict[str, int] = {}
    for doc_ref, raw_rel in raw_qrels.items():
        g = effective_grade(int(raw_rel), relevance_mode)
        if g > 0:
            graded[doc_ref] = g

    if not graded:
        return None

    top_k = ranked_doc_refs[:effective_k]
    gains = [graded.get(ref, 0) for ref in top_k]
    hits = sum(1 for g in gains if g > 0)

    recall = hits / float(len(graded))
    precision = hits / float(effective_k)

    # First relevant hit position across the ranked list returned up to K.
    rr = 0.0
    for idx, g in enumerate(gains, start=1):
        if g > 0:
            rr = 1.0 / float(idx)
            break

    dcg = dcg_at_k(gains, effective_k)
    ideal_gains = sorted(graded.values(), reverse=True)
    idcg = dcg_at_k(ideal_gains, effective_k)
    ndcg = (dcg / idcg) if idcg > 0.0 else 0.0

    return QueryMetrics(
        recall=recall,
        precision=precision,
        rr=rr,
        ndcg=ndcg,
    )


def percentile(values: list[float], p: float) -> float:
    """Linear-interpolated percentile in [0, 100]."""
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    rank = (max(0.0, min(100.0, p)) / 100.0) * (len(ordered) - 1)
    lo = int(math.floor(rank))
    hi = min(len(ordered) - 1, lo + 1)
    frac = rank - lo
    return ordered[lo] + (ordered[hi] - ordered[lo]) * frac
