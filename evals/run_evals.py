"""Automated evaluation harness measuring real retrieval, citation, abstention, and exam metrics."""

from __future__ import annotations

import argparse
import json
import os
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.parse import urlparse, urlunparse

import psycopg

from legal_rag_agent.config import Settings
from legal_rag_agent.db.exam_repository import ExamRepository
from legal_rag_agent.db.repository import LegalCorpusRepository
from legal_rag_agent.db.runs_repository import AgentRunsRepository
from legal_rag_agent.db.schema import drop_schema, ensure_schema
from legal_rag_agent.exam.service import ExamStudyService
from legal_rag_agent.graph.checkpointer import CheckpointerManager
from legal_rag_agent.graph.workflow import TutorAgentService
from legal_rag_agent.ingestion.parsers.pymupdf_parser import PyMuPDFParser
from legal_rag_agent.ingestion.service import IngestionService
from legal_rag_agent.models.factory import create_chat_client, create_embedding_client
from legal_rag_agent.retrieval.hybrid import HybridRetriever

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATASET_PATH = REPO_ROOT / "evals" / "golden_dataset.json"
DEFAULT_OUTPUT_PATH = REPO_ROOT / "evals" / "results" / "latest_eval.json"


def compute_retrieval_metrics(
    ranks: list[int | None],
) -> dict[str, float]:
    """Compute exact `recall_at_1`, `recall_at_5`, and `mrr` from 1-based match ranks."""
    if not ranks:
        return {"recall_at_1": 0.0, "recall_at_5": 0.0, "mrr": 0.0}
    n = len(ranks)
    r1 = sum(1 for r in ranks if r is not None and r <= 1) / n
    r5 = sum(1 for r in ranks if r is not None and r <= 5) / n
    mrr = sum((1.0 / r) for r in ranks if r is not None and r >= 1) / n
    return {
        "recall_at_1": round(r1, 4),
        "recall_at_5": round(r5, 4),
        "mrr": round(mrr, 4),
    }


def _ensure_eval_database(db_url: str) -> None:
    parsed = urlparse(db_url)
    db_name = parsed.path.lstrip("/")
    if not db_name or db_name == "postgres":
        return
    admin_url = urlunparse(parsed._replace(path="/postgres"))
    with (
        psycopg.connect(admin_url, autocommit=True, connect_timeout=5) as conn,
        conn.cursor() as cur,
    ):
        cur.execute("SELECT 1 FROM pg_database WHERE datname = %s;", (db_name,))
        if cur.fetchone() is None:
            cur.execute(f'CREATE DATABASE "{db_name}";')


def run_evaluation(
    *,
    dataset_path: Path = DEFAULT_DATASET_PATH,
    output_path: Path = DEFAULT_OUTPUT_PATH,
    database_url: str | None = None,
    use_mock: bool = False,
    run_exam_check: bool = True,
) -> dict[str, Any]:
    """Execute full reproducible evaluation over `sample_docs/` in isolated `boe_study_eval` DB."""
    dataset = json.loads(dataset_path.read_text(encoding="utf-8"))
    eval_db_url = database_url or os.environ.get(
        "EVAL_DATABASE_URL",
        "postgresql://boe:boe@localhost:5435/boe_study_eval",
    )
    _ensure_eval_database(eval_db_url)

    settings = Settings(
        DATABASE_URL=eval_db_url,
        EMBEDDING_PROVIDER="mock" if use_mock else "ollama",
        EMBEDDING_DIMENSIONS=64 if use_mock else 1024,
        LLM_PROVIDER="mock" if use_mock else "ollama",
    )

    drop_schema(eval_db_url)
    ensure_schema(eval_db_url, embedding_dimensions=settings.embedding_dimensions)

    corpus_repo = LegalCorpusRepository(eval_db_url)
    runs_repo = AgentRunsRepository(eval_db_url)
    exam_repo = ExamRepository(eval_db_url)
    embedder = create_embedding_client(settings, force_mock=use_mock)
    chat_client = create_chat_client(settings, force_mock=use_mock)

    ing = IngestionService(
        repository=corpus_repo,
        parser=PyMuPDFParser(),
        embedding_client=embedder,
        settings=settings,
    )
    ing_job = ing.ingest_path(REPO_ROOT / "sample_docs")

    retriever = HybridRetriever(
        database_url=eval_db_url,
        embedding_client=embedder,
        default_top_k=5,
        default_rrf_k=settings.rag_rrf_k,
    )

    cp = CheckpointerManager.create_postgres(eval_db_url)
    try:
        tutor = TutorAgentService(
            retriever=retriever,
            chat_client=chat_client,
            runs_store=runs_repo,
            settings=settings,
            checkpointer=cp.saver,
            corpus_source=corpus_repo,
            exam_store=exam_repo,
        )
        exam_svc = ExamStudyService(
            tutor_service=tutor,
            exam_store=exam_repo,
            runs_store=runs_repo,
            settings=settings,
        )

        # 1. In-corpus Retrieval & Grounded Tutor Evaluation
        ranks: list[int | None] = []
        in_corpus_details: list[dict[str, Any]] = []
        grounded_hits = 0
        valid_citation_hits = 0
        expected_citation_hits = 0

        for case in dataset["in_corpus_cases"]:
            hits = retriever.search(case["query"], top_k=5, block=case.get("block"))
            match_rank: int | None = None
            for idx, h in enumerate(hits, start=1):
                if (
                    h.law_code == case["expected_law_code"]
                    and str(h.article_number or "") == str(case["expected_article"])
                ):
                    match_rank = idx
                    break
            ranks.append(match_rank)

            run = tutor.ask(
                case["query"],
                thread_id=f"eval-{case['id']}",
                block=case.get("block"),
                top_k=5,
            )
            retrieved_ids = {c.chunk_id for c in run.retrieved_chunks}
            all_citations_valid = bool(run.citations) and all(
                c.chunk_id in retrieved_ids for c in run.citations
            )
            cited_expected = any(
                c.law_code == case["expected_law_code"]
                and str(case["expected_article"]) in c.citation_label
                for c in run.citations
            )
            if not run.abstained:
                grounded_hits += 1
            if all_citations_valid:
                valid_citation_hits += 1
            if cited_expected:
                expected_citation_hits += 1

            in_corpus_details.append(
                {
                    "id": case["id"],
                    "retrieval_rank": match_rank,
                    "abstained": run.abstained,
                    "citations_valid": all_citations_valid,
                    "cited_expected_article": cited_expected,
                    "citations": [c.citation_label for c in run.citations],
                    "latency_ms": run.total_latency_ms,
                }
            )

        # 2. Out-of-corpus & Unloaded-law Abstention Evaluation
        abstention_details: list[dict[str, Any]] = []
        abstention_correct = 0
        for case in dataset["abstention_cases"]:
            run = tutor.ask(case["query"], thread_id=f"eval-{case['id']}", top_k=5)
            passed = bool(run.abstained and len(run.citations) == 0)
            if passed:
                abstention_correct += 1
            abstention_details.append(
                {
                    "id": case["id"],
                    "category": case["category"],
                    "abstained": run.abstained,
                    "citation_count": len(run.citations),
                    "passed": passed,
                    "reason": run.abstention_reason,
                    "latency_ms": run.total_latency_ms,
                }
            )

        # 3. Grounded Exam + Supuesto Práctico Structural Validity Check
        exam_metrics: dict[str, Any] = {"skipped": not run_exam_check}
        if run_exam_check and not use_mock:
            practice = exam_svc.create_exam_session(
                session_type="practice",
                num_questions=3,
                difficulty="medio",
                block="B3",
            )
            case_study = exam_svc.create_exam_session(
                session_type="supuesto_practico",
                num_questions=2,
                difficulty="medio",
            )
            exam_metrics = {
                "practice_requested": 3,
                "practice_verified": len(practice.questions),
                "supuesto_requested": 2,
                "supuesto_verified": len(case_study.questions),
                "supuesto_has_narrative": bool(
                    case_study.case_scenario and len(case_study.case_scenario) >= 120
                ),
                "supuesto_excludes_b1_b6": all(
                    "B1" not in q.blocks and "B6" not in q.blocks for q in case_study.questions
                ),
            }
    finally:
        cp.close()

    retrieval_metrics = compute_retrieval_metrics(ranks)
    n_in = len(dataset["in_corpus_cases"])
    n_abs = len(dataset["abstention_cases"])

    report = {
        "dataset": dataset["dataset_name"],
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "models": {
            "embedding": f"{embedder.provider_name}/{embedder.model_name}",
            "llm": f"{chat_client.provider_name}/{chat_client.model_name}",
        },
        "corpus": {
            "source": "sample_docs",
            "processed_files": ing_job.processed_files,
            "total_chunks": ing_job.total_chunks,
        },
        "metrics": {
            **retrieval_metrics,
            "grounded_answer_rate": round(grounded_hits / n_in, 4) if n_in else 0.0,
            "verified_citation_rate": round(valid_citation_hits / max(1, grounded_hits), 4),
            "expected_article_citation_rate": (
                round(expected_citation_hits / n_in, 4) if n_in else 0.0
            ),
            "abstention_accuracy": round(abstention_correct / n_abs, 4) if n_abs else 0.0,
            "in_corpus_count": n_in,
            "abstention_count": n_abs,
        },
        "exam_verification": exam_metrics,
        "in_corpus_details": in_corpus_details,
        "abstention_details": abstention_details,
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Run automated Legal RAG Agent evaluation suite.")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET_PATH)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PATH)
    parser.add_argument("--mock", action="store_true", help="Run with offline mock models.")
    parser.add_argument("--skip-exam", action="store_true", help="Skip live MCQ/case generation.")
    args = parser.parse_args()

    report = run_evaluation(
        dataset_path=args.dataset,
        output_path=args.output,
        use_mock=args.mock,
        run_exam_check=not args.skip_exam,
    )
    print(json.dumps(report["metrics"], indent=2))
    print("Exam verification:", json.dumps(report["exam_verification"], indent=2))
    print(f"Saved full report to {args.output}")


if __name__ == "__main__":
    main()
