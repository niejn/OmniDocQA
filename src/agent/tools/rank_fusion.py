"""Shared reciprocal rank fusion for offline manuals and the legacy retriever."""

from __future__ import annotations

from collections import defaultdict
from typing import Any, TypeVar

# Application-level RRF smoothing constant, shared by rrf_scores/rrf_fuse/
# reciprocal_rank_fusion and by the Milvus sink path (RRFRanker(k=60)). Fixed,
# independent of any backend's BM25 k1/b or HNSW hnsw_ef tuning knobs.
RRF_K = 60

_K = TypeVar("_K")


def rrf_scores(ranked_lists: list[list[_K]], k: int = RRF_K) -> dict[_K, float]:
    """Pure RRF score accumulation (Milvus RRFRanker formula).

    ``score(key) = Σ_over_lists 1 / (k + rank)`` with ``rank`` starting at 1
    within each list (pymilvus RRFRanker / Milvus docs semantics, k=60 here).
    Keys missing from a list simply contribute nothing from that list.
    """
    scores: dict[_K, float] = defaultdict(float)
    for ranked in ranked_lists:
        for index, key in enumerate(ranked):
            scores[key] += 1.0 / (k + index + 1)
    return scores


def rrf_fuse(ranked_lists: list[list[_K]], k: int = RRF_K) -> list[_K]:
    """Fuse ranked keys into one ordering by descending RRF score.

    Pure function over hashable keys (node ids in practice). Ties (identical
    fused scores) keep first-appearance order across the ranked lists — the
    same stable convention the item-level wrapper relies on when its own
    ``(score, level)`` sort keys tie. Unit-tested for ordering consistency
    against the Milvus RRFRanker formula (tests/test_rrf_fusion.py).
    """
    scores = rrf_scores(ranked_lists, k=k)
    first_seen: dict[_K, int] = {}

    def _visit(ranked: list[_K]) -> None:
        for key in ranked:
            if key not in first_seen:
                first_seen[key] = len(first_seen)

    for ranked in ranked_lists:
        _visit(ranked)
    return sorted(scores, key=lambda key: (-scores[key], first_seen[key]))


def reciprocal_rank_fusion(
    ranked_lists: list[list[dict[str, Any]]],
    *,
    limit: int,
    score_keys: list[str],
) -> list[dict[str, Any]]:
    # Application-level RRF; this is not Milvus RRFRanker (but rrf_scores above
    # implements the same Σ 1/(k+rank) formula, k=60 — see the 1C sink tests).
    node_lists = [[item["node_id"] for item in ranked] for ranked in ranked_lists]
    scores = rrf_scores(node_lists)
    merged: dict[str, dict[str, Any]] = {}
    for ranked in ranked_lists:
        for item in ranked:
            node_id = item["node_id"]
            merged.setdefault(node_id, dict(item))
            for score_key in score_keys:
                if score_key in item:
                    merged[node_id][score_key] = item[score_key]
    ordered = sorted(
        merged.values(),
        key=lambda item: (scores[item["node_id"]], item.get("level", 0)),
        reverse=True,
    )
    for item in ordered:
        item["fusion_score"] = scores[item["node_id"]]
    return ordered[:limit]
