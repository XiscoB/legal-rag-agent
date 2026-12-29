"""Reciprocal Rank Fusion (RRF) for combining dense vector and Spanish lexical rankings."""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Sequence

from legal_rag_agent.schemas import RetrievalResult

_ES_STOPWORDS: frozenset[str] = frozenset(
    {
        "el", "la", "los", "las", "un", "una", "unos", "unas", "de", "del", "al", "a", "en",
        "con", "sin", "por", "para", "sobre", "entre", "contra", "segun", "conforme", "como",
        "igual", "que", "cual", "cuales", "cuando", "donde", "quien", "quienes", "cuanto",
        "este", "esta", "estos", "estas", "ese", "esa", "esos", "esas", "aquel", "aquella",
        "su", "sus", "se", "si", "no", "ni", "o", "u", "y", "e", "pero", "sino", "mas", "muy",
        "es", "son", "ser", "sera", "sean", "fue", "ha", "han", "hay", "puede", "pueden",
        "podra", "podran", "debe", "deben", "tiene", "tienen", "tener", "entienden", "entiende",
        "considera", "considerado", "cuyo", "cuya", "cuyos", "cuyas", "sea", "especificar",
        "ley", "lcsp", "lpacap", "lrjsp", "trebep", "lgp", "articulo", "art", "euros", "caso",
        "supuesto", "materia", "objeto",
    }
)


def _norm_tokens(text: str) -> list[str]:
    decomposed = unicodedata.normalize("NFKD", text or "")
    stripped = "".join(ch for ch in decomposed if not unicodedata.combining(ch)).lower()
    raw = re.findall(r"[a-z0-9]+", stripped)
    return [tok for tok in raw if len(tok) >= 3 and tok not in _ES_STOPWORDS]


def _stem(token: str) -> str:
    """Lightweight Spanish stem prefix so singular/plural variants match (menor/menores)."""
    if token.isdigit():
        return token
    if len(token) >= 7:
        return token[:6]
    if len(token) >= 5:
        return token[:5]
    return token


def extract_query_phrases(query: str, *, max_phrases: int = 5) -> list[str]:
    """Extract adjacent 2-word Spanish content-word phrases for GIN `phraseto_tsquery` search.

    Automatically surfaces compound statutory concepts such as 'contrato menor',
    'recurso especial', 'días naturales', 'silencio administrativo', or 'encomienda gestión'
    without hardcoding a fixed dictionary.
    """
    decomposed = unicodedata.normalize("NFKD", query or "")
    stripped = "".join(ch for ch in decomposed if not unicodedata.combining(ch)).lower()
    raw_words = re.findall(r"[a-z]+", stripped)
    phrases: list[str] = []
    seen: set[str] = set()
    for i in range(len(raw_words) - 1):
        w1, w2 = raw_words[i], raw_words[i + 1]
        if len(w1) < 4 or len(w2) < 4:
            continue
        if w1 in _ES_STOPWORDS or w2 in _ES_STOPWORDS:
            continue
        if w1 == w2:
            continue
        phrase = f"{w1} {w2}"
        if phrase not in seen:
            seen.add(phrase)
            phrases.append(phrase)
            if len(phrases) >= max_phrases:
                break
    return phrases


def rerank_legal_candidates(
    query: str,
    candidates: Sequence[RetrievalResult],
    *,
    top_k: int = 6,
    max_per_article: int = 2,
) -> list[RetrievalResult]:
    """Deterministically rerank an expanded RRF pool using semantic strength, legal phrases,
    heading matches, and per-article diversity (zero external ML dependencies).

    Mitigates lexical hijacking in multi-hundred-page statutes (e.g. LCSP `art. 101` repeating
    'valor estimado' across 6 chunks and burying `art. 118` 'contratos menores' or `art. 29.8`
    'prórroga', or rank-only RRF burying high-cosine `Disposición adicional duodécima`).
    """
    pool = list(candidates)
    if not pool or top_k <= 0:
        return []

    q_tokens = _norm_tokens(query)
    q_stems = [_stem(t) for t in q_tokens]
    unique_q_stems = list(dict.fromkeys(q_stems))
    q_bigrams = [
        (q_stems[i], q_stems[i + 1])
        for i in range(len(q_stems) - 1)
        if q_stems[i] != q_stems[i + 1]
    ]

    max_rrf = max((c.rrf_score for c in pool), default=1.0) or 1.0
    scored: list[tuple[float, int, RetrievalResult]] = []

    for idx, item in enumerate(pool):
        norm_rrf = item.rrf_score / max_rrf
        vec = max(0.0, min(1.0, item.vector_score))

        # Heading + opening 260 chars captures statutory titles ("Artículo 118. ... contratos
        # menores", "Artículo 44. Recurso especial...", "Disposición adicional duodécima. Cómputo
        # de plazos.")
        heading_text = f"{item.citation_label} {item.hierarchy_path} {item.content[:260]}"
        heading_stems = [_stem(t) for t in _norm_tokens(heading_text)]
        heading_set = set(heading_stems)
        heading_bigrams = {
            (heading_stems[i], heading_stems[i + 1]) for i in range(len(heading_stems) - 1)
        }

        body_stems = [_stem(t) for t in _norm_tokens(item.content)]
        body_set = set(body_stems)
        body_bigrams = {(body_stems[i], body_stems[i + 1]) for i in range(len(body_stems) - 1)}

        heading_score = 0.0
        body_score = 0.0
        if unique_q_stems:
            h_term_cov = sum(1 for s in unique_q_stems if s in heading_set) / len(unique_q_stems)
            b_term_cov = sum(1 for s in unique_q_stems if s in body_set) / len(unique_q_stems)
            heading_score += 0.45 * h_term_cov
            body_score += 0.45 * b_term_cov

        if q_bigrams:
            h_bi_cov = sum(1 for bg in q_bigrams if bg in heading_bigrams) / len(q_bigrams)
            b_bi_cov = sum(1 for bg in q_bigrams if bg in body_bigrams) / len(q_bigrams)
            heading_score += 0.55 * min(1.0, h_bi_cov * 3.0)
            body_score += 0.55 * min(1.0, b_bi_cov * 2.5)

        combined = (
            0.34 * norm_rrf
            + 0.36 * vec
            + 0.18 * heading_score
            + 0.12 * body_score
        )
        scored.append((combined, -idx, item))

    scored.sort(key=lambda t: (t[0], t[1]), reverse=True)

    # Greedy aspect-coverage + per-article diversity selection:
    # 1) Caps each `(law_code, article_number)` at `max_per_article` so giant multi-chunk
    #    articles (e.g. art. 101) cannot monopolize top-K.
    # 2) Gives a lightweight coverage bonus to candidates that cover query terms not yet
    #    present in already-selected chunks (naturally surfacing the second clause of
    #    multi-part questions such as "...contrato menor, y puede ser objeto de prórroga?").
    stems_by_cid: dict[int, set[str]] = {}
    for item in pool:
        stems_by_cid[item.chunk_id] = {_stem(t) for t in _norm_tokens(item.content)}

    remaining = list(scored)
    selected: list[RetrievalResult] = []
    overflow: list[RetrievalResult] = []
    article_counts: dict[tuple[str, str], int] = {}
    covered_q_stems: set[str] = set()
    q_stem_set = set(unique_q_stems)

    while remaining and len(selected) < top_k:
        uncovered = q_stem_set - covered_q_stems
        best_pos = -1
        best_key: tuple[float, int] = (-1.0, 0)

        for pos, (base_score, neg_idx, item) in enumerate(remaining):
            art_key = (item.law_code, (item.article_number or item.citation_label).strip().lower())
            if article_counts.get(art_key, 0) >= max_per_article:
                continue
            cov_bonus = 0.0
            if uncovered and selected:
                hits_uncovered = len(uncovered & stems_by_cid[item.chunk_id])
                if hits_uncovered > 0:
                    cov_bonus = 0.14 * (hits_uncovered / len(uncovered))
            key = (base_score + cov_bonus, neg_idx)
            if best_pos == -1 or key > best_key:
                best_pos = pos
                best_key = key

        if best_pos == -1:
            break

        _, _, chosen = remaining.pop(best_pos)
        chosen_art = (chosen.article_number or chosen.citation_label).strip().lower()
        art_key = (chosen.law_code, chosen_art)
        article_counts[art_key] = article_counts.get(art_key, 0) + 1
        selected.append(chosen)
        covered_q_stems.update(q_stem_set & stems_by_cid[chosen.chunk_id])

    if len(selected) < top_k:
        overflow = [item for _, _, item in remaining]
        selected.extend(overflow[: top_k - len(selected)])

    return selected[:top_k]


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
