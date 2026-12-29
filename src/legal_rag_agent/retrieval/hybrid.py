"""PostgreSQL 16 hybrid vector (pgvector HNSW) + Spanish lexical (unaccent GIN) retriever."""

from __future__ import annotations

import re
from typing import Any

import psycopg
from pgvector.psycopg import register_vector
from psycopg.rows import dict_row

from legal_rag_agent.models.base import EmbeddingClient
from legal_rag_agent.retrieval.rrf import (
    extract_query_phrases,
    fuse_rrf,
    rerank_legal_candidates,
)
from legal_rag_agent.schemas import RetrievalResult, SourceType

_EXPLICIT_ARTICLE_RE = re.compile(
    r"\bart(?:[íi]culo|\.)\s*(\d+(?:\s*(?:bis|ter|quater|quinquies))?)\b",
    re.IGNORECASE,
)
_EXPLICIT_LAW_RE = re.compile(
    r"\b(?:ley(?:\s+org[áa]nica)?|real\s+decreto(?:\s+legislativo)?|rdl?|lo)\s+(\d+/\d{4})\b",
    re.IGNORECASE,
)
_ACRONYM_TO_LAW_NUMBER: tuple[tuple[str, str], ...] = (
    ("TREBEP", "5/2015"),
    ("EBEP", "5/2015"),
    ("LPACAP", "39/2015"),
    ("LPAC", "39/2015"),
    ("LRJSP", "40/2015"),
    ("LCSP", "9/2017"),
    ("LGP", "47/2003"),
    ("LOPDGDD", "3/2018"),
    ("LOPD", "3/2018"),
    ("LTAIBG", "19/2013"),
    ("RGPD", "2016/679"),
    ("CE", "CE 1978"),
)


class HybridRetriever:
    """Executes filtered vector + Spanish accent-insensitive lexical search with RRF fusion."""

    def __init__(
        self,
        *,
        database_url: str,
        embedding_client: EmbeddingClient,
        default_top_k: int = 8,
        default_rrf_k: int = 60,
    ) -> None:
        self._database_url = database_url
        self._embedder = embedding_client
        self._default_top_k = default_top_k
        self._default_rrf_k = default_rrf_k

    def _connect(self) -> psycopg.Connection[dict[str, Any]]:
        conn = psycopg.connect(self._database_url, row_factory=dict_row, autocommit=True)
        register_vector(conn)
        return conn

    def search(
        self,
        query: str,
        *,
        top_k: int | None = None,
        block: str | None = None,
        law_code: str | None = None,
        source_type: SourceType | None = None,
        include_historical: bool = False,
        exclude_alcance: bool = False,
        rrf_k: int | None = None,
    ) -> list[RetrievalResult]:
        """Run hybrid retrieval filtered by `vigente = TRUE` (unless historical is enabled)."""
        cleaned_query = query.strip()
        if not cleaned_query:
            return []

        effective_top_k = max(1, top_k or self._default_top_k)
        effective_rrf_k = max(1, rrf_k or self._default_rrf_k)
        pool_limit = max(effective_top_k * 3, 20)
        candidate_limit = max(effective_top_k * 4, 30)

        query_embedding = self._embedder.embed_query(cleaned_query)

        where_clauses, filter_params = self._build_filters(
            block=block,
            law_code=law_code,
            source_type=source_type,
            include_historical=include_historical,
            exclude_alcance=exclude_alcance,
        )
        where_sql = f"WHERE {' AND '.join(where_clauses)}" if where_clauses else ""

        with self._connect() as conn, conn.cursor() as cur:
            vector_hits = self._search_vector(
                cur,
                query_embedding=query_embedding,
                where_sql=where_sql,
                filter_params=filter_params,
                limit=candidate_limit,
            )
            lexical_hits = self._search_lexical(
                cur,
                query=cleaned_query,
                where_sql=where_sql,
                filter_params=filter_params,
                limit=candidate_limit,
            )

        fused_pool = fuse_rrf(
            vector_hits=vector_hits,
            lexical_hits=lexical_hits,
            top_k=pool_limit,
            rrf_k=effective_rrf_k,
        )
        return rerank_legal_candidates(
            cleaned_query,
            fused_pool,
            top_k=effective_top_k,
        )

    @staticmethod
    def _build_filters(
        *,
        block: str | None,
        law_code: str | None,
        source_type: SourceType | None,
        include_historical: bool,
        exclude_alcance: bool = False,
    ) -> tuple[list[str], list[Any]]:
        clauses: list[str] = []
        params: list[Any] = []
        if not include_historical:
            clauses.append("d.vigente = TRUE")
        if exclude_alcance and source_type != "syllabus_scope":
            clauses.append("c.unit_type <> 'alcance'")
            clauses.append("d.source_type <> 'syllabus_scope'")
        if block and block.strip():
            clauses.append("%s = ANY(d.blocks)")
            params.append(block.strip())
        if law_code and law_code.strip():
            clauses.append("d.law_code = %s")
            params.append(law_code.strip().upper())
        if source_type is not None:
            clauses.append("d.source_type = %s")
            params.append(source_type)
        return clauses, params

    def _search_vector(
        self,
        cur: psycopg.Cursor[dict[str, Any]],
        *,
        query_embedding: list[float],
        where_sql: str,
        filter_params: list[Any],
        limit: int,
    ) -> list[RetrievalResult]:
        sql = f"""
            SELECT
                c.id AS chunk_id,
                c.document_id,
                d.law_code,
                d.title AS law_title,
                c.unit_type,
                c.article_number,
                c.citation_label,
                c.hierarchy_path,
                d.source_type,
                d.blocks,
                c.page_start,
                c.page_end,
                c.content,
                d.vigente,
                GREATEST(0.0, 1.0 - (c.embedding <=> %s::vector)) AS vector_score
            FROM legal_chunks c
            JOIN legal_documents d ON d.id = c.document_id
            {where_sql}
            ORDER BY c.embedding <=> %s::vector ASC
            LIMIT %s;
        """
        params = [query_embedding, *filter_params, query_embedding, limit]
        cur.execute(sql, params)
        return [
            self._row_to_result(row, vector_score=float(row["vector_score"]), lexical_score=0.0)
            for row in cur.fetchall()
        ]

    def _search_lexical(
        self,
        cur: psycopg.Cursor[dict[str, Any]],
        *,
        query: str,
        where_sql: str,
        filter_params: list[Any],
        limit: int,
    ) -> list[RetrievalResult]:
        extra_and = "AND" if where_sql else "WHERE"
        art_match = _EXPLICIT_ARTICLE_RE.search(query)
        law_match = _EXPLICIT_LAW_RE.search(query)
        target_article = art_match.group(1).strip().lower() if art_match else None
        target_law_pattern = f"%{law_match.group(1).strip()}%" if law_match else None
        if target_law_pattern is None:
            for acronym, law_token in _ACRONYM_TO_LAW_NUMBER:
                pat = rf"\b{re.escape(acronym)}\b"
                if re.search(pat, query):
                    target_law_pattern = f"%{law_token}%"
                    break

        # 1) Strict AND query first (sharp precision for concise queries)
        strict_sql = f"""
            WITH q AS (
                SELECT
                    websearch_to_tsquery('spanish', public.boe_unaccent(%s)) AS wq,
                    plainto_tsquery('spanish', public.boe_unaccent(%s)) AS pq
            ),
            eff AS (
                SELECT CASE WHEN wq IS NOT NULL AND wq::text <> '' THEN wq ELSE pq END AS tsq
                FROM q
            )
            SELECT
                c.id AS chunk_id,
                c.document_id,
                d.law_code,
                d.title AS law_title,
                c.unit_type,
                c.article_number,
                c.citation_label,
                c.hierarchy_path,
                d.source_type,
                d.blocks,
                c.page_start,
                c.page_end,
                c.content,
                d.vigente,
                (
                    ts_rank_cd(c.tsv, eff.tsq, 32)
                    + CASE
                        WHEN %s::text IS NOT NULL
                         AND lower(COALESCE(c.article_number, '')) = %s::text
                        THEN 1.0 ELSE 0.0
                      END
                    + CASE
                        WHEN %s::text IS NOT NULL AND c.citation_label ILIKE %s::text
                        THEN 0.75 ELSE 0.0
                      END
                ) AS lexical_score
            FROM legal_chunks c
            JOIN legal_documents d ON d.id = c.document_id
            CROSS JOIN eff
            {where_sql}
            {extra_and} eff.tsq IS NOT NULL
            AND c.tsv @@ eff.tsq
            ORDER BY lexical_score DESC, c.id ASC
            LIMIT %s;
        """
        strict_params = [
            query,
            query,
            target_article,
            target_article,
            target_law_pattern,
            target_law_pattern,
            *filter_params,
            limit,
        ]
        cur.execute(strict_sql, strict_params)
        hits = [
            self._row_to_result(row, vector_score=0.0, lexical_score=float(row["lexical_score"]))
            for row in cur.fetchall()
        ]

        # 2) Phrase / collocation GIN match for compound Spanish legal concepts
        #    (e.g. 'contrato menor', 'recurso especial', 'días naturales') before broad unigram OR.
        if len(hits) < limit:
            phrases = extract_query_phrases(query, max_phrases=5)
            if phrases:
                phrase_parts = [
                    "phraseto_tsquery('spanish', public.boe_unaccent(%s))" for _ in phrases
                ]
                phrase_expr = " || ".join(phrase_parts)
                # Sum per-phrase ranks + unigram OR rank so chunks matching rarer/multiple
                # concepts (e.g. 'contrato menor' + 'prórroga') beat generic 'valor estimado' hits.
                phrase_rank_sum = " + ".join(
                    f"ts_rank_cd(c.tsv, {part}, 32)" for part in phrase_parts
                )
                phrase_sql = f"""
                    WITH base AS (
                        SELECT plainto_tsquery('spanish', public.boe_unaccent(%s))::text AS raw_tsq
                    ),
                    eff AS (
                        SELECT
                            ({phrase_expr}) AS tsq,
                            CASE
                                WHEN raw_tsq IS NOT NULL AND raw_tsq <> ''
                                THEN replace(raw_tsq, ' & ', ' | ')::tsquery
                                ELSE NULL
                            END AS or_tsq
                        FROM base
                    )
                    SELECT
                        c.id AS chunk_id,
                        c.document_id,
                        d.law_code,
                        d.title AS law_title,
                        c.unit_type,
                        c.article_number,
                        c.citation_label,
                        c.hierarchy_path,
                        d.source_type,
                        d.blocks,
                        c.page_start,
                        c.page_end,
                        c.content,
                        d.vigente,
                        (
                            0.4
                            + ({phrase_rank_sum})
                            + COALESCE(ts_rank_cd(c.tsv, eff.or_tsq, 32), 0.0)
                            + CASE
                                WHEN %s::text IS NOT NULL
                                 AND lower(COALESCE(c.article_number, '')) = %s::text
                                THEN 1.0 ELSE 0.0
                              END
                            + CASE
                                WHEN %s::text IS NOT NULL AND c.citation_label ILIKE %s::text
                                THEN 0.75 ELSE 0.0
                              END
                        ) AS lexical_score
                    FROM legal_chunks c
                    JOIN legal_documents d ON d.id = c.document_id
                    CROSS JOIN eff
                    {where_sql}
                    {extra_and} eff.tsq IS NOT NULL
                    AND c.tsv @@ eff.tsq
                    ORDER BY lexical_score DESC, c.id ASC
                    LIMIT %s;
                """
                phrase_params = [
                    query,
                    *phrases,
                    *phrases,
                    target_article,
                    target_article,
                    target_law_pattern,
                    target_law_pattern,
                    *filter_params,
                    limit,
                ]
                cur.execute(phrase_sql, phrase_params)
                seen_ids = {h.chunk_id for h in hits}
                for row in cur.fetchall():
                    cid = int(row["chunk_id"])
                    if cid not in seen_ids:
                        hits.append(
                            self._row_to_result(
                                row,
                                vector_score=0.0,
                                lexical_score=float(row["lexical_score"]),
                            )
                        )
                        seen_ids.add(cid)
                        if len(hits) >= limit:
                            break

        # 3) Length-normalized OR fallback for long natural-language / exam-style questions
        if len(hits) < max(3, limit // 4):
            or_sql = f"""
                WITH base AS (
                    SELECT plainto_tsquery('spanish', public.boe_unaccent(%s))::text AS raw_tsq
                ),
                eff AS (
                    SELECT CASE
                        WHEN raw_tsq IS NOT NULL AND raw_tsq <> ''
                        THEN replace(raw_tsq, ' & ', ' | ')::tsquery
                        ELSE NULL
                    END AS tsq
                    FROM base
                )
                SELECT
                    c.id AS chunk_id,
                    c.document_id,
                    d.law_code,
                    d.title AS law_title,
                    c.unit_type,
                    c.article_number,
                    c.citation_label,
                    c.hierarchy_path,
                    d.source_type,
                    d.blocks,
                    c.page_start,
                    c.page_end,
                    c.content,
                    d.vigente,
                    (
                        ts_rank_cd(c.tsv, eff.tsq, 32)
                        + CASE
                            WHEN %s::text IS NOT NULL
                             AND lower(COALESCE(c.article_number, '')) = %s::text
                            THEN 1.0 ELSE 0.0
                          END
                        + CASE
                            WHEN %s::text IS NOT NULL AND c.citation_label ILIKE %s::text
                            THEN 0.75 ELSE 0.0
                          END
                    ) AS lexical_score
                FROM legal_chunks c
                JOIN legal_documents d ON d.id = c.document_id
                CROSS JOIN eff
                {where_sql}
                {extra_and} eff.tsq IS NOT NULL
                AND c.tsv @@ eff.tsq
                ORDER BY lexical_score DESC, c.id ASC
                LIMIT %s;
            """
            or_params = [
                query,
                target_article,
                target_article,
                target_law_pattern,
                target_law_pattern,
                *filter_params,
                limit,
            ]
            cur.execute(or_sql, or_params)
            seen_ids = {h.chunk_id for h in hits}
            for row in cur.fetchall():
                cid = int(row["chunk_id"])
                if cid not in seen_ids:
                    hits.append(
                        self._row_to_result(
                            row,
                            vector_score=0.0,
                            lexical_score=float(row["lexical_score"]),
                        )
                    )
                    seen_ids.add(cid)
                    if len(hits) >= limit:
                        break

        return hits

    @staticmethod
    def _row_to_result(
        row: dict[str, Any],
        *,
        vector_score: float,
        lexical_score: float,
    ) -> RetrievalResult:
        return RetrievalResult(
            chunk_id=int(row["chunk_id"]),
            document_id=int(row["document_id"]),
            law_code=str(row["law_code"]),
            law_title=str(row["law_title"]),
            unit_type=row["unit_type"],
            article_number=row.get("article_number"),
            citation_label=str(row["citation_label"]),
            hierarchy_path=str(row["hierarchy_path"]),
            source_type=row["source_type"],
            blocks=list(row["blocks"] or []),
            page_start=int(row["page_start"]),
            page_end=int(row["page_end"]),
            content=str(row["content"]),
            vector_score=round(vector_score, 6),
            lexical_score=round(lexical_score, 6),
            rrf_score=0.0,
            vigente=bool(row["vigente"]),
        )
