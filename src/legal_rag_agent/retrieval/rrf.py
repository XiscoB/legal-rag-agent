"""Reciprocal Rank Fusion (RRF) for combining dense vector and Spanish lexical rankings."""

from __future__ import annotations

from collections.abc import Sequence

from legal_rag_agent.schemas import RetrievalResult


def fuse_rrf(
    *,
    vector_hits: Sequence[RetrievalResult],
    lexical_hits: Sequence[RetrievalResult],
    top_k: int = 8,
    rrf_k: int = 60,
) -> list[RetrievalResult]:
    """Fuse ranked vector and lexical candidate lists via standard Reciprocal Rank Fusion.

    Formula: `rrf_score(doc) = sum(1.0 / (rrf_k + rank))` over each ranking list (1-indexed).
    Preserves individual `vector_score` and `lexical_score` for retrieval transparency.
    """
    if top_k <= 0:
        return []
    k = max(1, rrf_k)
    by_chunk_id: dict[int, RetrievalResult] = {}
    rrf_scores: dict[int, float] = {}

    for rank, item in enumerate(vector_hits, start=1):
        cid = item.chunk_id
        rrf_scores[cid] = rrf_scores.get(cid, 0.0) + (1.0 / (k + rank))
        if cid not in by_chunk_id:
            by_chunk_id[cid] = item.model_copy(deep=True)
        else:
            by_chunk_id[cid].vector_score = max(by_chunk_id[cid].vector_score, item.vector_score)

    for rank, item in enumerate(lexical_hits, start=1):
        cid = item.chunk_id
        rrf_scores[cid] = rrf_scores.get(cid, 0.0) + (1.0 / (k + rank))
        if cid not in by_chunk_id:
            by_chunk_id[cid] = item.model_copy(deep=True)
        else:
            by_chunk_id[cid].lexical_score = max(by_chunk_id[cid].lexical_score, item.lexical_score)

    fused: list[RetrievalResult] = []
    for cid, result in by_chunk_id.items():
        result.rrf_score = round(rrf_scores[cid], 6)
        fused.append(result)

    fused.sort(
        key=lambda r: (r.rrf_score, r.vector_score, r.lexical_score, -r.chunk_id),
        reverse=True,
    )
    return fused[:top_k]
