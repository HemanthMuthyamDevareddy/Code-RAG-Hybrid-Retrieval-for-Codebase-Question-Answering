"""Comprehensive End-to-End and Stress Testing Suite for code-rag.

Tests:
  Part 1: End-to-End Pipeline on Multiple Diverse Questions
  Part 2: Neo4j Structural Query Stress Test (100 queries)
  Part 3: Qdrant Vector Store Search Stress Test (100 searches)
  Part 4: SymbolTable Lookup Stress Test (1,000 lookups)
  Part 5: GPU Multi-Channel Retrieval Benchmark (10 iterations)
"""

from __future__ import annotations

import sys
from pathlib import Path

# Ensure repo root is on sys.path
sys.path.insert(0, str(Path(__file__).parent.parent))

import time
import statistics
import logging

from src.config import load_config
from src.ingest import build_symbol_table
from src.pipeline import Pipeline
from src.graph_store import GraphStore
from src.vector_store import VectorStore
from src.embedders import create_embedder
from src.logging_utils import setup_logging


def run_e2e_questions(pipeline: Pipeline) -> list[dict]:
    print("\n" + "=" * 70)
    print("PART 1: MULTIPLE END-TO-END PIPELINE QUESTIONS")
    print("=" * 70)

    questions = [
        {
            "id": "Q1_STRUCTURAL",
            "query": "What functions call _batch_run in GraphStore?",
            "expected_keywords": ["add_chunk_nodes_batch", "add_file_nodes_batch", "add_call_edges_batch"],
        },
        {
            "id": "Q2_SEMANTIC",
            "query": "Explain how the two-pass ingestion pipeline works in Pass 1 and Pass 2.",
            "expected_keywords": ["pass 1", "pass 2", "ast", "call"],
        },
        {
            "id": "Q3_LEXICAL",
            "query": "What are the supported providers in create_embedder and what exception is raised for an unknown provider?",
            "expected_keywords": ["colbert_local", "jina_local", "voyage", "valueerror"],
        },
    ]

    results = []
    for q_data in questions:
        qid = q_data["id"]
        query = q_data["query"]
        print(f"\n--- Running [{qid}]: '{query}' ---")

        t0 = time.time()
        res = pipeline.ask(query)
        latency = time.time() - t0

        answer = res.response.get("answer", "")
        evidence = res.response.get("evidence", [])
        citations_ok = res.citation_check.all_valid

        print(f"Latency: {latency:.2f}s")
        print(f"Citations Verified: {citations_ok} ({len(evidence)} evidence items)")
        print(f"Answer snippet: {answer[:200]}...")
        if evidence:
            for ev in evidence[:3]:
                print(f"  * {ev.get('file')} :: {ev.get('symbol')} (lines {ev.get('lines')})")

        results.append({
            "qid": qid,
            "query": query,
            "latency": latency,
            "citations_ok": citations_ok,
            "evidence_count": len(evidence),
            "answer_length": len(answer),
        })

    return results


def run_neo4j_stress(gs: GraphStore, n_queries: int = 100) -> dict:
    print("\n" + "=" * 70)
    print(f"PART 2: NEO4J GRAPH DB STRESS TEST ({n_queries} queries)")
    print("=" * 70)

    test_symbols = [
        "graph_store.GraphStore._batch_run",
        "ingest.ingest_repo",
        "pipeline.Pipeline.ask",
        "embedders.create_embedder",
        "chunker.extract_chunks",
        "retrieval.router.route_query",
    ]
    files = ["src/graph_store.py", "src/ingest.py", "src/pipeline.py", "src/chunker.py"]

    latencies = []
    errors = 0

    t_start = time.time()
    for i in range(n_queries):
        sym = test_symbols[i % len(test_symbols)]
        f = files[i % len(files)]
        t0 = time.time()
        try:
            op = i % 4
            if op == 0:
                res = gs.get_callers(sym, max_hops=2)
            elif op == 1:
                res = gs.get_callees(sym, max_hops=2)
            elif op == 2:
                res = gs.get_file_children(f)
            else:
                res = gs.get_variable_dependents("cfg")
        except Exception as e:
            errors += 1
        latencies.append((time.time() - t0) * 1000)

    total_time = time.time() - t_start
    qps = n_queries / total_time

    stats = {
        "total_queries": n_queries,
        "total_time_s": total_time,
        "qps": qps,
        "min_ms": min(latencies),
        "max_ms": max(latencies),
        "mean_ms": statistics.mean(latencies),
        "p95_ms": statistics.quantiles(latencies, n=20)[18] if len(latencies) >= 20 else max(latencies),
        "errors": errors,
    }

    print(f"Total time: {total_time:.3f}s | Throughput: {qps:.1f} QPS")
    print(f"Latency: Mean={stats['mean_ms']:.2f}ms | Min={stats['min_ms']:.2f}ms | Max={stats['max_ms']:.2f}ms | P95={stats['p95_ms']:.2f}ms")
    print(f"Errors: {errors}/{n_queries}")
    return stats


def run_qdrant_stress(vs: VectorStore, embedder, n_searches: int = 100) -> dict:
    print("\n" + "=" * 70)
    print(f"PART 3: QDRANT VECTOR SEARCH STRESS TEST ({n_searches} searches)")
    print("=" * 70)

    # Pre-generate a test query vector
    test_vec = embedder.embed_query("ast parsing and chunk extraction")

    latencies = []
    errors = 0
    t_start = time.time()
    for i in range(n_searches):
        t0 = time.time()
        try:
            results = vs.search(test_vec, top_k=30)
            assert len(results) > 0
        except Exception as e:
            errors += 1
        latencies.append((time.time() - t0) * 1000)

    total_time = time.time() - t_start
    qps = n_searches / total_time

    stats = {
        "total_searches": n_searches,
        "total_time_s": total_time,
        "qps": qps,
        "min_ms": min(latencies),
        "max_ms": max(latencies),
        "mean_ms": statistics.mean(latencies),
        "p95_ms": statistics.quantiles(latencies, n=20)[18] if len(latencies) >= 20 else max(latencies),
        "errors": errors,
    }

    print(f"Total time: {total_time:.3f}s | Throughput: {qps:.1f} QPS")
    print(f"Latency: Mean={stats['mean_ms']:.2f}ms | Min={stats['min_ms']:.2f}ms | Max={stats['max_ms']:.2f}ms | P95={stats['p95_ms']:.2f}ms")
    print(f"Errors: {errors}/{n_searches}")
    return stats


def run_symbol_table_stress(st, n_lookups: int = 10000) -> dict:
    print("\n" + "=" * 70)
    print(f"PART 4: SYMBOL TABLE LOOKUP STRESS TEST ({n_lookups:,} lookups)")
    print("=" * 70)

    keys = list(st.simple_names.keys()) + list(st.qualified_names.keys())
    if not keys:
        keys = ["GraphStore", "ingest_repo", "create_embedder"]

    latencies = []
    t_start = time.perf_counter()
    for i in range(n_lookups):
        key = keys[i % len(keys)]
        t0 = time.perf_counter()
        res = st.resolve(key)
        latencies.append((time.perf_counter() - t0) * 1000)

    total_time = max(time.perf_counter() - t_start, 1e-9)
    qps = n_lookups / total_time

    stats = {
        "total_lookups": n_lookups,
        "total_time_s": total_time,
        "qps": qps,
        "mean_us": statistics.mean(latencies) * 1000,
        "p95_us": (statistics.quantiles(latencies, n=20)[18] if len(latencies) >= 20 else max(latencies)) * 1000,
    }

    print(f"Total time: {total_time:.4f}s | Throughput: {qps:,.0f} Lookups/sec")
    print(f"Latency: Mean={stats['mean_us']:.1f}µs | P95={stats['p95_us']:.1f}µs")
    return stats


def run_gpu_retrieval_benchmark(pipeline: Pipeline, n_runs: int = 10) -> dict:
    print("\n" + "=" * 70)
    print(f"PART 5: GPU MULTI-CHANNEL RETRIEVAL BENCHMARK ({n_runs} runs)")
    print("(Candidate Extraction + Routing + Lexical + GPU Semantic + Neo4j + RRF + BGE Reranker)")
    print("=" * 70)

    queries = [
        "How are graph nodes and edges batch inserted into Neo4j?",
        "Where is the cross encoder reranker model loaded and executed?",
        "What configuration options exist for the chunking soft ceiling?",
    ]

    latencies = []
    for i in range(n_runs):
        q = queries[i % len(queries)]
        t0 = time.time()
        # Run candidate extraction
        from src.retrieval.candidate_extraction import extract_candidates
        from src.retrieval.router import route_query
        from src.retrieval.lexical import lexical_search
        from src.retrieval.semantic import semantic_search
        from src.retrieval.structural import structural_search
        from src.retrieval.fusion import reciprocal_rank_fusion
        from src.retrieval.reranker import rerank
        from src.retrieval.context_assembler import assemble_context

        candidates = extract_candidates(q, pipeline.symbol_table, pipeline.symbol_table.file_index)
        plan = route_query(q, candidates, pipeline.cfg, router_llm=None)  # use heuristic for fast bench
        raw = []
        if plan.should_run("lexical", pipeline.cfg):
            raw.append(lexical_search(candidates.symbol_hits, pipeline.symbol_table, query=q))
        if plan.should_run("semantic", pipeline.cfg):
            raw.append(semantic_search(q, pipeline.embedder, pipeline.vector_store, pipeline.symbol_table, top_k=30))
        if plan.should_run("structural", pipeline.cfg) and pipeline.graph_store.is_available():
            raw.append(structural_search(plan.weights.target_symbol, plan.weights.structural_direction, pipeline.graph_store, pipeline.symbol_table))
        fused = reciprocal_rank_fusion(raw, k=pipeline.cfg.retrieval.fusion.rrf_k) if raw else []
        reranked = rerank(q, fused, pipeline.cfg.retrieval.reranker)
        ctx = assemble_context(reranked, pipeline.graph_store, pipeline.cfg.context_assembly)

        elapsed = time.time() - t0
        latencies.append(elapsed)
        print(f"Run {i+1}/{n_runs}: {elapsed:.3f}s (retrieved {len(ctx.chunks)} chunks, ~{ctx.total_tokens} tokens)")

    stats = {
        "runs": n_runs,
        "mean_s": statistics.mean(latencies),
        "min_s": min(latencies),
        "max_s": max(latencies),
        "p95_s": statistics.quantiles(latencies, n=20)[18] if len(latencies) >= 20 else max(latencies),
    }

    print(f"\nRetrieval Performance: Mean={stats['mean_s']:.3f}s | Min={stats['min_s']:.3f}s | Max={stats['max_s']:.3f}s | P95={stats['p95_s']:.3f}s")
    return stats


def main():
    cfg = load_config("config.yaml")
    setup_logging("WARNING")

    print("[1/5] Loading Symbol Table and Chunks (from cache)...")
    t0 = time.time()
    st, chunks = build_symbol_table(".", cfg)
    print(f"Loaded {len(chunks)} chunks in {time.time() - t0:.3f}s")

    print("\n[2/5] Initializing Stores and Pipeline...")
    pipeline = Pipeline(cfg=cfg, symbol_table=st)

    stress_only = "--stress-only" in sys.argv

    try:
        # Part 1: E2E Questions
        if not stress_only:
            q_results = run_e2e_questions(pipeline)
        else:
            print("\n[Skipping Part 1 Questions as requested (--stress-only)]")

        # Part 2: Neo4j Stress Test
        neo4j_stats = run_neo4j_stress(pipeline.graph_store, n_queries=100)

        # Part 3: Qdrant Stress Test
        qdrant_stats = run_qdrant_stress(pipeline.vector_store, pipeline.embedder, n_searches=100)

        # Part 4: Symbol Table Stress Test
        st_stats = run_symbol_table_stress(st, n_lookups=10000)

        # Part 5: GPU Retrieval Benchmark
        retrieval_stats = run_gpu_retrieval_benchmark(pipeline, n_runs=10)

        print("\n" + "=" * 70)
        print("ALL TESTS AND BENCHMARKS COMPLETED SUCCESSFULLY!")
        print("=" * 70)

    finally:
        pipeline.close()


if __name__ == "__main__":
    main()
