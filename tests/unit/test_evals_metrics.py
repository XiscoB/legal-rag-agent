"""Offline unit tests validating the golden dataset and evaluation metric calculations."""

from __future__ import annotations

import json
from pathlib import Path

from evals.run_evals import compute_retrieval_metrics

DATASET_PATH = Path(__file__).resolve().parents[2] / "evals" / "golden_dataset.json"


def test_golden_dataset_structure_and_coverage() -> None:
    data = json.loads(DATASET_PATH.read_text(encoding="utf-8"))
    assert len(data["in_corpus_cases"]) >= 10
    assert len(data["abstention_cases"]) >= 5

    ids = [c["id"] for c in data["in_corpus_cases"]] + [c["id"] for c in data["abstention_cases"]]
    assert len(ids) == len(set(ids)), "Duplicate eval case IDs found"

    categories = {c["category"] for c in data["abstention_cases"]}
    assert "off_topic" in categories
    assert "unloaded_law" in categories


def test_compute_retrieval_metrics_exact_values() -> None:
    metrics = compute_retrieval_metrics([1, 2, 5, None])
    assert metrics["recall_at_1"] == 0.25
    assert metrics["recall_at_5"] == 0.75
    assert metrics["mrr"] == round((1.0 + 0.5 + 0.2) / 4.0, 4)

    empty = compute_retrieval_metrics([])
    assert empty == {"recall_at_1": 0.0, "recall_at_5": 0.0, "mrr": 0.0}
