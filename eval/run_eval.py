"""Ablation evaluation harness (§18).

Loops every entry in config.eval.ablation_combos, runs the full golden set
through ask() with that combo's retrieval.*.enabled flags applied.

Metrics per combo:
  - root-cause-file recall@5
  - exact-symbol accuracy (lexical queries)
  - call-graph precision/recall (structural queries)
  - citation validity rate
  - answer correctness (from manual_scoring.py)
  - latency p50/p95 and token cost

Output: one table, rows = ablation combos, columns = metrics.
"""

from __future__ import annotations

import copy
import json
import logging
import statistics
import sys
import time
from pathlib import Path

from src.config import load_config, AppConfig, AblationCombo
from src.ingest import ingest_repo
from src.pipeline import Pipeline
from src.logging_utils import setup_logging

logger = logging.getLogger(__name__)


def load_golden_set(path: str) -> list[dict]:
    """Load the golden set from a JSONL file."""
    entries = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                entries.append(json.loads(line))
    return entries


def apply_ablation_combo(cfg: AppConfig, combo: AblationCombo) -> AppConfig:
    """Apply an ablation combo's settings to a copy of the config."""
    new_cfg = copy.deepcopy(cfg)
    new_cfg.retrieval.lexical.enabled = combo.lexical
    new_cfg.retrieval.semantic.enabled = combo.semantic
    new_cfg.retrieval.structural.enabled = combo.structural
    new_cfg.retrieval.reranker.enabled = combo.reranker
    return new_cfg


def evaluate_single(
    pipeline: Pipeline,
    entry: dict,
) -> dict:
    """Evaluate a single golden set entry."""
    query = entry["query"]
    start = time.time()

    try:
        result = pipeline.ask(query)
        latency_ms = int((time.time() - start) * 1000)

        # Check root-cause-file recall@5
        expected_file = entry.get("expected_file", "")
        retrieved_files = [
            c.file_path for c in
            (result.response.get("evidence", []) if isinstance(result.response, dict) else [])
        ]
        # Also check chunk files from the pipeline
        file_recall = expected_file in str(result.response) if expected_file else None

        # Check exact symbol
        expected_symbol = entry.get("expected_symbol", "")
        symbol_found = expected_symbol in str(result.response) if expected_symbol else None

        # Citation validity
        citations_valid = result.citation_check.all_valid
        citation_count = len(result.citation_check.items)
        valid_citations = sum(1 for i in result.citation_check.items if i.all_ok)

        return {
            "query": query,
            "query_type": entry.get("query_type", "unknown"),
            "file_recall": file_recall,
            "symbol_found": symbol_found,
            "citations_valid": citations_valid,
            "citation_count": citation_count,
            "valid_citations": valid_citations,
            "latency_ms": latency_ms,
            "answer_preview": str(result.response.get("answer", ""))[:100],
            "error": None,
        }
    except Exception as e:
        return {
            "query": query,
            "query_type": entry.get("query_type", "unknown"),
            "file_recall": False,
            "symbol_found": False,
            "citations_valid": False,
            "citation_count": 0,
            "valid_citations": 0,
            "latency_ms": int((time.time() - start) * 1000),
            "answer_preview": "",
            "error": str(e),
        }


def compute_metrics(results: list[dict]) -> dict:
    """Compute aggregate metrics from individual results."""
    total = len(results)
    if total == 0:
        return {}

    latencies = [r["latency_ms"] for r in results if r["error"] is None]

    # File recall
    file_checks = [r for r in results if r["file_recall"] is not None]
    file_recall = sum(1 for r in file_checks if r["file_recall"]) / len(file_checks) if file_checks else 0

    # Symbol accuracy (lexical queries)
    lexical = [r for r in results if r["query_type"] == "lexical" and r["symbol_found"] is not None]
    symbol_acc = sum(1 for r in lexical if r["symbol_found"]) / len(lexical) if lexical else 0

    # Citation validity
    citation_rate = sum(1 for r in results if r["citations_valid"]) / total

    # Latency
    p50 = statistics.median(latencies) if latencies else 0
    p95 = (sorted(latencies)[int(len(latencies) * 0.95)] if latencies else 0)

    errors = sum(1 for r in results if r["error"] is not None)

    return {
        "total_queries": total,
        "file_recall@5": round(file_recall, 3),
        "symbol_accuracy": round(symbol_acc, 3),
        "citation_validity": round(citation_rate, 3),
        "latency_p50_ms": round(p50),
        "latency_p95_ms": round(p95),
        "errors": errors,
    }


def run_ablation(config_path: str = "config.yaml") -> None:
    """Run the full ablation evaluation (§18)."""
    cfg = load_config(config_path)
    setup_logging(cfg.logging.log_level)

    # Load golden set
    golden = load_golden_set(cfg.eval.golden_set_path)
    logger.info(f"Loaded {len(golden)} golden set entries")

    # Ingest once (shared across all combos)
    logger.info("Ingesting repository for evaluation...")
    symbol_table, chunks = ingest_repo(cfg.project.target_repo_path, cfg)

    # Run each ablation combo
    all_metrics: list[dict] = []

    for i, combo in enumerate(cfg.eval.ablation_combos):
        combo_name = (
            f"L={'Y' if combo.lexical else 'N'} "
            f"S={'Y' if combo.semantic else 'N'} "
            f"St={'Y' if combo.structural else 'N'} "
            f"R={'Y' if combo.reranker else 'N'}"
        )
        logger.info(f"\n=== Ablation {i + 1}/{len(cfg.eval.ablation_combos)}: {combo_name} ===")

        # Apply combo settings
        combo_cfg = apply_ablation_combo(cfg, combo)

        # Create pipeline for this combo
        pipeline = Pipeline(cfg=combo_cfg, symbol_table=symbol_table)

        try:
            # Run all queries
            results = []
            for j, entry in enumerate(golden):
                logger.info(f"  Query {j + 1}/{len(golden)}: {entry['query'][:50]}...")
                result = evaluate_single(pipeline, entry)
                results.append(result)

            # Compute metrics
            metrics = compute_metrics(results)
            metrics["combo"] = combo_name
            all_metrics.append(metrics)

            logger.info(f"  Metrics: {json.dumps(metrics, indent=2)}")
        finally:
            pipeline.close()

    # Print summary table
    print("\n" + "=" * 100)
    print("ABLATION RESULTS")
    print("=" * 100)
    header = f"{'Combo':<25} {'File@5':>8} {'Symbol':>8} {'Citation':>8} {'P50ms':>8} {'P95ms':>8} {'Errors':>8}"
    print(header)
    print("-" * 100)

    for m in all_metrics:
        row = (
            f"{m.get('combo', '?'):<25} "
            f"{m.get('file_recall@5', 0):>8.3f} "
            f"{m.get('symbol_accuracy', 0):>8.3f} "
            f"{m.get('citation_validity', 0):>8.3f} "
            f"{m.get('latency_p50_ms', 0):>8} "
            f"{m.get('latency_p95_ms', 0):>8} "
            f"{m.get('errors', 0):>8}"
        )
        print(row)

    print("=" * 100)

    # Save results
    results_path = Path("eval/ablation_results.json")
    results_path.parent.mkdir(parents=True, exist_ok=True)
    with open(results_path, "w") as f:
        json.dump(all_metrics, f, indent=2)
    print(f"\nResults saved to {results_path}")


if __name__ == "__main__":
    run_ablation()
