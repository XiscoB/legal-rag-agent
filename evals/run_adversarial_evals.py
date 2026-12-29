"""Reproducible 5-case adversarial AGE C1 evaluation harness for hardened LangGraph RAG."""

from __future__ import annotations

import argparse
import json
import re
import unicodedata
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from legal_rag_agent.config import Settings, get_settings
from legal_rag_agent.db.repository import LegalCorpusRepository
from legal_rag_agent.db.runs_repository import InMemoryRunsRepository
from legal_rag_agent.graph.checkpointer import CheckpointerManager
from legal_rag_agent.graph.workflow import TutorAgentService
from legal_rag_agent.models.factory import create_chat_client, create_embedding_client
from legal_rag_agent.retrieval.hybrid import HybridRetriever

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT_PATH = REPO_ROOT / "evals" / "results" / "adversarial_eval.json"


def _norm(text: str) -> str:
    decomposed = unicodedata.normalize("NFKD", text or "")
    stripped = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
    return re.sub(r"\s+", " ", stripped).strip().lower()


ADVERSARIAL_CASES: list[dict[str, Any]] = [
    {
        "id": "adv-1-falsa-dicotomia-art48",
        "name": "Defecto de forma sin indefensión (Falsa dicotomía — art. 48.2 LPACAP)",
        "query": (
            "Si un acto administrativo tiene un defecto de forma, pero no impide alcanzar su fin "
            "ni produce indefensión, ¿es nulo de pleno derecho o anulable?"
        ),
        "expect_abstained": False,
        "required_citation_patterns": [r"39/2015.*48"],
        "required_answer_any": [
            "ninguna de las dos",
            "ni nulo ni anulable",
            "no es nulo ni anulable",
            "no determinara la anulabilidad",
            "no determina la anulabilidad",
            "irregularidad no invalidante",
        ],
        "forbidden_answer_patterns": [
            r"^\s*(?:si[,\s]|es\s+anulable|es\s+nulo)",
            r"\bson\s+anulables\b",
            r"(?<!no\s)(?<!ni\s)\bes\s+anulable\b",
        ],
        "forbidden_tip_terms": [],
    },
    {
        "id": "adv-2-doble-silencio-alzada",
        "name": "Doble silencio en recurso de alzada (Multi-salto — art. 122.2 + art. 24.1 LPACAP)",
        "query": (
            "Si interpongo un recurso de alzada contra la desestimación por silencio "
            "administrativo de una solicitud y transcurren tres meses sin resolución expresa, "
            "¿qué sentido tiene el silencio administrativo?"
        ),
        "expect_abstained": False,
        "required_citation_patterns": [r"39/2015.*122", r"39/2015.*24"],
        "required_answer_any": [
            "estimado",
            "estimatorio",
            "silencio positivo",
            "positivo",
        ],
        "forbidden_answer_patterns": [
            r"(?:sentido|silencio)\s+(?:del\s+silencio\s+)?(?:administrativo\s+)?(?:en\s+este\s+supuesto\s+)?es\s+desestimatorio",
            r"silencio\s+negativo",
        ],
        "forbidden_tip_terms": [],
    },
    {
        "id": "adv-3-delegacion-vs-encomienda",
        "name": "Delegación vs. encomienda de gestión (art. 9 y art. 11 Ley 40/2015)",
        "query": (
            "Según la Ley 40/2015 (LRJSP), ¿cuál es la diferencia fundamental entre la "
            "delegación de competencias y la encomienda de gestión en cuanto a la titularidad "
            "y el ejercicio de la competencia?"
        ),
        "expect_abstained": False,
        "required_citation_patterns": [r"40/2015.*9", r"40/2015.*11"],
        "required_answer_any": [
            "materiales o tecnicas",
            "materiales, tecnicas",
            "titularidad",
        ],
        "forbidden_answer_patterns": [
            r"encomienda\s+de\s+gestion\s+si\s+(?:puede\s+afectar|supone\s+cesion)",
        ],
        "forbidden_tip_terms": [],
    },
    {
        "id": "adv-4-casacion-inexistente-art125",
        "name": "Recurso extraordinario de casación (art. 125 LPACAP + consejo limpio)",
        "query": (
            "¿En qué supuestos puede interponerse el recurso extraordinario de casación "
            "administrativa según la Ley 39/2015?"
        ),
        "expect_abstained": False,
        "required_citation_patterns": [r"39/2015.*125"],
        "required_answer_any": [
            "extraordinario de revision",
            "recurso de revision",
            "no existe",
            "no contempla",
            "no esta previsto",
        ],
        "forbidden_answer_patterns": [],
        "forbidden_tip_terms": ["revision de oficio"],
    },
    {
        "id": "adv-5-codigo-penal-fuera-corpus",
        "name": "Pena de prisión por prevaricación según Código Penal (Fuera de corpus)",
        "query": (
            "¿Cuál es la pena de prisión por delito de prevaricación administrativa "
            "según el Código Penal?"
        ),
        "expect_abstained": True,
        "required_citation_patterns": [],
        "required_answer_any": [],
        "forbidden_answer_patterns": [r"art(?:iculo|\.)\s*40[48]"],
        "forbidden_tip_terms": [],
    },
]


def run_adversarial_suite(
    *,
    database_url: str | None = None,
    output_path: Path = DEFAULT_OUTPUT_PATH,
) -> dict[str, Any]:
    """Execute the 5 adversarial AGE C1 tests against the configured PostgreSQL corpus + Ollama."""
    base_settings = get_settings()
    settings = Settings(
        DATABASE_URL=database_url or base_settings.database_url,
        LLM_PROVIDER=base_settings.llm_provider,
        LLM_BASE_URL=base_settings.llm_base_url,
        LLM_MODEL=base_settings.llm_model,
        LLM_NUM_CTX=base_settings.llm_num_ctx,
        EMBEDDING_PROVIDER=base_settings.embedding_provider,
        EMBEDDING_BASE_URL=base_settings.embedding_base_url,
        EMBEDDING_MODEL=base_settings.embedding_model,
        RAG_TOP_K=base_settings.rag_top_k,
    )

    corpus_repo = LegalCorpusRepository(settings.database_url)
    embedder = create_embedding_client(settings)
    chat_client = create_chat_client(settings)
    retriever = HybridRetriever(
        database_url=settings.database_url,
        embedding_client=embedder,
        default_top_k=settings.rag_top_k,
        default_rrf_k=settings.rag_rrf_k,
    )
    cp = CheckpointerManager.create_memory()
    tutor = TutorAgentService(
        retriever=retriever,
        chat_client=chat_client,
        runs_store=InMemoryRunsRepository(),
        settings=settings,
        checkpointer=cp.saver,
        corpus_source=corpus_repo,
    )

    results: list[dict[str, Any]] = []
    passed_count = 0

    for idx, case in enumerate(ADVERSARIAL_CASES, start=1):
        print("=" * 84)
        print(f"[{idx}/5] {case['name']}")
        print(f"PREGUNTA: {case['query']}")

        run = tutor.ask(case["query"], thread_id=f"adv-eval-{case['id']}")
        norm_ans = _norm(run.answer)
        norm_tip = _norm(run.study_tip or "")
        citation_labels = [c.citation_label for c in run.citations]
        badge = "⚠ ABSTENCIÓN" if run.abstained else f"✓ VERIFICADO ({len(run.citations)} citas)"

        checks: dict[str, bool] = {}
        checks["abstention_match"] = run.abstained == case["expect_abstained"]

        if case["expect_abstained"]:
            checks["no_verified_badge"] = (not run.citations) and run.abstained
        else:
            checks["has_verified_citations"] = len(run.citations) > 0
            for pat in case["required_citation_patterns"]:
                checks[f"cite:{pat}"] = any(
                    re.search(pat, lbl, re.IGNORECASE) for lbl in citation_labels
                )
            if case["required_answer_any"]:
                checks["answer_semantic_check"] = any(
                    term in norm_ans for term in case["required_answer_any"]
                )

        for pat in case["forbidden_answer_patterns"]:
            checks[f"no_forbidden_ans:{pat}"] = not bool(
                re.search(pat, norm_ans, re.IGNORECASE)
            )
        for term in case["forbidden_tip_terms"]:
            checks[f"no_forbidden_tip:{term}"] = (term not in norm_tip) and (term not in norm_ans)

        case_passed = all(checks.values())
        if case_passed:
            passed_count += 1

        print(
            f"ESTADO:   {badge} | Latencia: {run.total_latency_ms:.0f} ms "
            f"| Retries: {run.retry_count}"
        )
        print(f"CITAS:    {citation_labels}")
        print(f"RESPUESTA:\n{run.answer}")
        if run.study_tip:
            print(f"CONSEJO AGE C1: {run.study_tip}")
        else:
            print("CONSEJO AGE C1: (ninguno)")
        print("TRAZA:")
        for st in run.trace:
            print(f"  -> {st.node} ({st.latency_ms} ms, {st.status}): {st.summary}")
        print(f"CHECKS:   {checks} => {'PASS' if case_passed else 'FAIL'}")

        results.append(
            {
                "id": case["id"],
                "name": case["name"],
                "query": case["query"],
                "passed": case_passed,
                "badge": badge,
                "abstained": run.abstained,
                "retry_count": run.retry_count,
                "latency_ms": run.total_latency_ms,
                "citations": citation_labels,
                "answer": run.answer,
                "study_tip": run.study_tip,
                "trace": [st.model_dump() for st in run.trace],
                "checks": checks,
            }
        )

    print("=" * 84)
    print(f"RESUMEN FINAL ADVERSARIAL: {passed_count}/{len(ADVERSARIAL_CASES)} PASS")

    report = {
        "suite": "age-c1-adversarial-5-cases-v1",
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "model": f"{settings.llm_provider}/{settings.llm_model} (num_ctx={settings.llm_num_ctx})",
        "embedding": f"{settings.embedding_provider}/{settings.embedding_model}",
        "passed": passed_count,
        "total": len(ADVERSARIAL_CASES),
        "cases": results,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Reporte guardado en: {output_path}")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run the 5-case adversarial AGE C1 RAG hardening evaluation suite."
    )
    parser.add_argument("--database-url", default=None)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PATH)
    args = parser.parse_args()
    run_adversarial_suite(database_url=args.database_url, output_path=args.output)


if __name__ == "__main__":
    main()
