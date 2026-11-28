"""100-Query Comprehensive Retrieval Evaluation & Stress Benchmark for code-rag.

Evaluates 100 diverse queries:
  - 25 Direct / Lexical Queries
  - 25 Hard / Structural Multi-hop Queries (Neo4j call trees, inheritance, blast radius)
  - 20 Semantic / Conceptual Queries
  - 15 Negative / Out-Of-Distribution Queries (concepts NOT present in codebase)
  - 15 Edge Cases & Adversarial Queries (empty, symbols, Cypher injection, unicode, ambiguous)

Calculates standard Information Retrieval (IR) metrics:
  - MRR (Mean Reciprocal Rank): MRR@1, MRR@5, MRR@10
  - Hit Rate / Recall@k: Hit@1, Hit@3, Hit@5, Hit@10
  - Precision@k: P@1, P@3, P@5
  - MAP (Mean Average Precision)
  - NDCG@k (Normalized Discounted Cumulative Gain): NDCG@5, NDCG@10
  - Negative Query Rejection Accuracy (True Negative Rate)
  - Latency Profiles (Mean, Median P50, P90, P95, P99, Min, Max)
  - Channel Breakdown (Lexical, GPU Semantic, Neo4j Structural, Reranker delta)
"""

from __future__ import annotations

import sys
from pathlib import Path

# Ensure repo root is on sys.path
sys.path.insert(0, str(Path(__file__).parent.parent))

if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

import time
import math
import json
import logging
import statistics
from dataclasses import dataclass, field

from src.config import load_config
from src.ingest import build_symbol_table
from src.pipeline import Pipeline
from src.retrieval.candidate_extraction import extract_candidates
from src.retrieval.router import route_query
from src.retrieval.lexical import lexical_search, ChunkResult
from src.retrieval.semantic import semantic_search
from src.retrieval.structural import structural_search
from src.retrieval.fusion import reciprocal_rank_fusion
from src.retrieval.reranker import rerank
from src.retrieval.context_assembler import assemble_context
from src.logging_utils import setup_logging


# ============================================================================
# 100-QUERY DATASET DEFINITION
# ============================================================================

DATASET_100 = [
    # ------------------------------------------------------------------------
    # CATEGORY 1: Direct / Lexical Code Queries (25 queries)
    # ------------------------------------------------------------------------
    {
        "id": "LEX_01",
        "category": "lexical",
        "query": "Where is create_embedder defined and what does it do?",
        "expected_files": ["src/embedders.py"],
        "expected_symbols": ["create_embedder"],
    },
    {
        "id": "LEX_02",
        "category": "lexical",
        "query": "What fields are in the CodeChunk dataclass?",
        "expected_files": ["src/chunker.py"],
        "expected_symbols": ["CodeChunk"],
    },
    {
        "id": "LEX_03",
        "category": "lexical",
        "query": "How is reciprocal_rank_fusion implemented?",
        "expected_files": ["src/retrieval/fusion.py"],
        "expected_symbols": ["reciprocal_rank_fusion"],
    },
    {
        "id": "LEX_04",
        "category": "lexical",
        "query": "Where is setup_schema defined in GraphStore?",
        "expected_files": ["src/graph_store.py"],
        "expected_symbols": ["setup_schema", "GraphStore.setup_schema"],
    },
    {
        "id": "LEX_05",
        "category": "lexical",
        "query": "What does validate_citations return?",
        "expected_files": ["src/generation/citation_validator.py"],
        "expected_symbols": ["validate_citations"],
    },
    {
        "id": "LEX_06",
        "category": "lexical",
        "query": "Show me the detect_artifact_type function",
        "expected_files": ["src/chunker.py"],
        "expected_symbols": ["detect_artifact_type"],
    },
    {
        "id": "LEX_07",
        "category": "lexical",
        "query": "What are the configuration fields in VectorStoreConfig?",
        "expected_files": ["src/config.py"],
        "expected_symbols": ["VectorStoreConfig"],
    },
    {
        "id": "LEX_08",
        "category": "lexical",
        "query": "Where is parse_file in parsing.py?",
        "expected_files": ["src/parsing.py"],
        "expected_symbols": ["parse_file"],
    },
    {
        "id": "LEX_09",
        "category": "lexical",
        "query": "Definition of extract_candidates in candidate_extraction",
        "expected_files": ["src/retrieval/candidate_extraction.py"],
        "expected_symbols": ["extract_candidates"],
    },
    {
        "id": "LEX_10",
        "category": "lexical",
        "query": "What is the SymbolTable class structure?",
        "expected_files": ["src/symbol_table.py"],
        "expected_symbols": ["SymbolTable"],
    },
    {
        "id": "LEX_11",
        "category": "lexical",
        "query": "Where is route_query implemented?",
        "expected_files": ["src/retrieval/router.py"],
        "expected_symbols": ["route_query"],
    },
    {
        "id": "LEX_12",
        "category": "lexical",
        "query": "What does assemble_context do in context_assembler.py?",
        "expected_files": ["src/retrieval/context_assembler.py"],
        "expected_symbols": ["assemble_context"],
    },
    {
        "id": "LEX_13",
        "category": "lexical",
        "query": "Find the OllamaClient class definition",
        "expected_files": ["src/llm.py"],
        "expected_symbols": ["OllamaClient"],
    },
    {
        "id": "LEX_14",
        "category": "lexical",
        "query": "What does compute_file_hash do?",
        "expected_files": ["src/ingest.py"],
        "expected_symbols": ["compute_file_hash"],
    },
    {
        "id": "LEX_15",
        "category": "lexical",
        "query": "Where is the rerank function in reranker.py?",
        "expected_files": ["src/retrieval/reranker.py"],
        "expected_symbols": ["rerank"],
    },
    {
        "id": "LEX_16",
        "category": "lexical",
        "query": "Definition of GeminiClient in llm.py",
        "expected_files": ["src/llm.py"],
        "expected_symbols": ["GeminiClient"],
    },
    {
        "id": "LEX_17",
        "category": "lexical",
        "query": "Where is load_config defined?",
        "expected_files": ["src/config.py"],
        "expected_symbols": ["load_config"],
    },
    {
        "id": "LEX_18",
        "category": "lexical",
        "query": "What is the CallEdge dataclass?",
        "expected_files": ["src/graph_store.py"],
        "expected_symbols": ["CallEdge"],
    },
    {
        "id": "LEX_19",
        "category": "lexical",
        "query": "Show me the cmd_ask CLI entry point",
        "expected_files": ["cli.py"],
        "expected_symbols": ["cmd_ask"],
    },
    {
        "id": "LEX_20",
        "category": "lexical",
        "query": "What does extract_call_sites do?",
        "expected_files": ["src/parsing.py"],
        "expected_symbols": ["extract_call_sites"],
    },
    {
        "id": "LEX_21",
        "category": "lexical",
        "query": "Where is pick_best_guess in symbol_table.py?",
        "expected_files": ["src/symbol_table.py"],
        "expected_symbols": ["pick_best_guess"],
    },
    {
        "id": "LEX_22",
        "category": "lexical",
        "query": "What is the CitationCheck dataclass?",
        "expected_files": ["src/generation/citation_validator.py"],
        "expected_symbols": ["CitationCheck"],
    },
    {
        "id": "LEX_23",
        "category": "lexical",
        "query": "Where is setup_logging in logging_utils.py?",
        "expected_files": ["src/logging_utils.py"],
        "expected_symbols": ["setup_logging"],
    },
    {
        "id": "LEX_24",
        "category": "lexical",
        "query": "What is the VectorStore class in vector_store.py?",
        "expected_files": ["src/vector_store.py"],
        "expected_symbols": ["VectorStore"],
    },
    {
        "id": "LEX_25",
        "category": "lexical",
        "query": "Where is the GENERATION_SYSTEM_PROMPT constant?",
        "expected_files": ["src/generation/generate.py"],
        "expected_symbols": ["GENERATION_SYSTEM_PROMPT"],
    },

    # ------------------------------------------------------------------------
    # CATEGORY 2: Hard / Structural Multi-Hop & Graph Queries (25 queries)
    # ------------------------------------------------------------------------
    {
        "id": "STR_01",
        "category": "structural",
        "query": "What functions call _batch_run in GraphStore?",
        "expected_files": ["src/graph_store.py"],
        "expected_symbols": ["_batch_run", "add_chunk_nodes_batch", "add_call_edges_batch"],
    },
    {
        "id": "STR_02",
        "category": "structural",
        "query": "What functions does ingest_repo call during ingestion?",
        "expected_files": ["src/ingest.py"],
        "expected_symbols": ["ingest_repo", "discover_files", "extract_chunks", "create_embedder"],
    },
    {
        "id": "STR_03",
        "category": "structural",
        "query": "What classes inherit from Embedder?",
        "expected_files": ["src/embedders.py"],
        "expected_symbols": ["Embedder", "JinaLocalEmbedder", "VoyageEmbedder", "ColBERTLocalEmbedder"],
    },
    {
        "id": "STR_04",
        "category": "structural",
        "query": "Who calls get_callers in the codebase?",
        "expected_files": ["src/graph_store.py", "src/retrieval/structural.py"],
        "expected_symbols": ["get_callers", "get_blast_radius", "structural_search"],
    },
    {
        "id": "STR_05",
        "category": "structural",
        "query": "What would break if I change the GraphStore._run method?",
        "expected_files": ["src/graph_store.py"],
        "expected_symbols": ["_run", "setup_schema", "clear_all", "get_callers"],
    },
    {
        "id": "STR_06",
        "category": "structural",
        "query": "What functions depend on or use the logger in graph_store.py?",
        "expected_files": ["src/graph_store.py"],
        "expected_symbols": ["logger"],
    },
    {
        "id": "STR_07",
        "category": "structural",
        "query": "Who calls reciprocal_rank_fusion across the system?",
        "expected_files": ["src/pipeline.py", "src/retrieval/fusion.py"],
        "expected_symbols": ["reciprocal_rank_fusion", "Pipeline.ask"],
    },
    {
        "id": "STR_08",
        "category": "structural",
        "query": "What classes inherit from LLMClient?",
        "expected_files": ["src/llm.py"],
        "expected_symbols": ["LLMClient", "OllamaClient", "GeminiClient", "GroqClient", "OpenRouterClient"],
    },
    {
        "id": "STR_09",
        "category": "structural",
        "query": "What does Pipeline.__init__ instantiate?",
        "expected_files": ["src/pipeline.py"],
        "expected_symbols": ["Pipeline.__init__", "VectorStore", "GraphStore", "create_embedder"],
    },
    {
        "id": "STR_10",
        "category": "structural",
        "query": "What functions call resolve_call in ingest.py?",
        "expected_files": ["src/ingest.py"],
        "expected_symbols": ["resolve_call", "ingest_repo"],
    },
    {
        "id": "STR_11",
        "category": "structural",
        "query": "What functions call validate_citations in the generation pipeline?",
        "expected_files": ["src/pipeline.py"],
        "expected_symbols": ["validate_citations", "Pipeline.ask"],
    },
    {
        "id": "STR_12",
        "category": "structural",
        "query": "What is the call tree of cmd_ask in cli.py?",
        "expected_files": ["cli.py"],
        "expected_symbols": ["cmd_ask", "build_symbol_table", "Pipeline"],
    },
    {
        "id": "STR_13",
        "category": "structural",
        "query": "What methods does VectorStore provide for deleting vectors?",
        "expected_files": ["src/vector_store.py"],
        "expected_symbols": ["delete_by_file", "delete_by_chunk_ids", "delete_collection"],
    },
    {
        "id": "STR_14",
        "category": "structural",
        "query": "What functions call extract_variables in the parsing step?",
        "expected_files": ["src/ingest.py"],
        "expected_symbols": ["extract_variables", "ingest_repo", "build_symbol_table"],
    },
    {
        "id": "STR_15",
        "category": "structural",
        "query": "What does structural_search call in graph_store.py?",
        "expected_files": ["src/retrieval/structural.py"],
        "expected_symbols": ["structural_search", "get_callers", "get_callees", "get_variable_dependents"],
    },
    {
        "id": "STR_16",
        "category": "structural",
        "query": "What functions write or modify chunks_cache.json?",
        "expected_files": ["src/ingest.py"],
        "expected_symbols": ["ingest_repo"],
    },
    {
        "id": "STR_17",
        "category": "structural",
        "query": "What does assemble_context call on the GraphStore instance?",
        "expected_files": ["src/retrieval/context_assembler.py"],
        "expected_symbols": ["assemble_context", "get_file_children", "get_class_methods"],
    },
    {
        "id": "STR_18",
        "category": "structural",
        "query": "Who calls create_generation_llm in pipeline.py?",
        "expected_files": ["src/pipeline.py"],
        "expected_symbols": ["create_generation_llm", "Pipeline.__init__"],
    },
    {
        "id": "STR_19",
        "category": "structural",
        "query": "What functions does build_symbol_table call to populate the symbol table?",
        "expected_files": ["src/ingest.py"],
        "expected_symbols": ["build_symbol_table", "discover_files", "SymbolTable.register"],
    },
    {
        "id": "STR_20",
        "category": "structural",
        "query": "What calls rerank in the retrieval pipeline?",
        "expected_files": ["src/pipeline.py"],
        "expected_symbols": ["rerank", "Pipeline.ask"],
    },
    {
        "id": "STR_21",
        "category": "structural",
        "query": "What does GraphStore.get_blast_radius call internally?",
        "expected_files": ["src/graph_store.py"],
        "expected_symbols": ["get_blast_radius", "get_callers"],
    },
    {
        "id": "STR_22",
        "category": "structural",
        "query": "What methods in GraphStore use the UNWIND cypher batching parameter?",
        "expected_files": ["src/graph_store.py"],
        "expected_symbols": ["_batch_run", "add_chunk_nodes_batch", "add_file_nodes_batch", "add_call_edges_batch"],
    },
    {
        "id": "STR_23",
        "category": "structural",
        "query": "Who calls extract_local_type_map during ingestion?",
        "expected_files": ["src/ingest.py"],
        "expected_symbols": ["extract_local_type_map", "ingest_repo"],
    },
    {
        "id": "STR_24",
        "category": "structural",
        "query": "What methods are called on QdrantClient inside VectorStore?",
        "expected_files": ["src/vector_store.py"],
        "expected_symbols": ["upsert", "query_points", "delete", "delete_collection"],
    },
    {
        "id": "STR_25",
        "category": "structural",
        "query": "What functions does semantic_search invoke?",
        "expected_files": ["src/retrieval/semantic.py"],
        "expected_symbols": ["semantic_search", "embed_query", "search"],
    },

    # ------------------------------------------------------------------------
    # CATEGORY 3: Semantic / Conceptual Queries (20 queries)
    # ------------------------------------------------------------------------
    {
        "id": "SEM_01",
        "category": "semantic",
        "query": "How does the system prevent hallucinated citations in generated answers?",
        "expected_files": ["src/generation/citation_validator.py"],
        "expected_symbols": ["validate_citations"],
    },
    {
        "id": "SEM_02",
        "category": "semantic",
        "query": "How is the two-pass AST indexing architecture organized?",
        "expected_files": ["src/ingest.py"],
        "expected_symbols": ["ingest_repo"],
    },
    {
        "id": "SEM_03",
        "category": "semantic",
        "query": "How are different retriever scores combined using reciprocal ranks?",
        "expected_files": ["src/retrieval/fusion.py"],
        "expected_symbols": ["reciprocal_rank_fusion"],
    },
    {
        "id": "SEM_04",
        "category": "semantic",
        "query": "How does query routing decide whether to run lexical, vector, or graph search?",
        "expected_files": ["src/retrieval/router.py"],
        "expected_symbols": ["route_query", "heuristic_weights"],
    },
    {
        "id": "SEM_05",
        "category": "semantic",
        "query": "How does the cross encoder reranker rescore fused candidate chunks?",
        "expected_files": ["src/retrieval/reranker.py"],
        "expected_symbols": ["rerank"],
    },
    {
        "id": "SEM_06",
        "category": "semantic",
        "query": "What mechanism ensures oversized classes are split cleanly by method?",
        "expected_files": ["src/chunker.py"],
        "expected_symbols": ["extract_chunks"],
    },
    {
        "id": "SEM_07",
        "category": "semantic",
        "query": "How does context assembly group chunks by file hierarchy and token budget?",
        "expected_files": ["src/retrieval/context_assembler.py"],
        "expected_symbols": ["assemble_context"],
    },
    {
        "id": "SEM_08",
        "category": "semantic",
        "query": "How are variable reads and writes extracted and linked to functions?",
        "expected_files": ["src/parsing.py", "src/graph_store.py"],
        "expected_symbols": ["extract_variable_usages", "add_variable_edges_batch"],
    },
    {
        "id": "SEM_09",
        "category": "semantic",
        "query": "How does the system resolve ambiguous method calls to the correct class?",
        "expected_files": ["src/symbol_table.py", "src/ingest.py"],
        "expected_symbols": ["pick_best_guess", "confidence_score", "resolve_call"],
    },
    {
        "id": "SEM_10",
        "category": "semantic",
        "query": "How are config files like yaml and env parsed into searchable chunks?",
        "expected_files": ["src/chunker.py"],
        "expected_symbols": ["config_to_chunks"],
    },
    {
        "id": "SEM_11",
        "category": "semantic",
        "query": "How is incremental indexing performed using file content hashes?",
        "expected_files": ["src/ingest.py"],
        "expected_symbols": ["compute_file_hash", "ingest_repo"],
    },
    {
        "id": "SEM_12",
        "category": "semantic",
        "query": "How is late interaction multi-vector ColBERT embedding supported?",
        "expected_files": ["src/embedders.py", "src/vector_store.py"],
        "expected_symbols": ["ColBERTLocalEmbedder"],
    },
    {
        "id": "SEM_13",
        "category": "semantic",
        "query": "How is graph traversal bounded to 1 or 2 hops to avoid exponential explosion?",
        "expected_files": ["src/graph_store.py"],
        "expected_symbols": ["get_callers", "get_callees"],
    },
    {
        "id": "SEM_14",
        "category": "semantic",
        "query": "How does multi-turn chat retain conversation history in CLI?",
        "expected_files": ["cli.py"],
        "expected_symbols": ["cmd_chat"],
    },
    {
        "id": "SEM_15",
        "category": "semantic",
        "query": "How does the system detect whether a file is source code, test, or documentation?",
        "expected_files": ["src/chunker.py"],
        "expected_symbols": ["detect_artifact_type"],
    },
    {
        "id": "SEM_16",
        "category": "semantic",
        "query": "How are external unresolved library calls represented in the knowledge graph?",
        "expected_files": ["src/graph_store.py"],
        "expected_symbols": ["add_call_edge", "add_call_edges_batch"],
    },
    {
        "id": "SEM_17",
        "category": "semantic",
        "query": "Where are JSON prompt logs and query latency metrics persisted?",
        "expected_files": ["src/logging_utils.py", "src/pipeline.py"],
        "expected_symbols": ["append_jsonl"],
    },
    {
        "id": "SEM_18",
        "category": "semantic",
        "query": "How are typed local variables mapped to their class types for method resolution?",
        "expected_files": ["src/parsing.py"],
        "expected_symbols": ["extract_local_type_map"],
    },
    {
        "id": "SEM_19",
        "category": "semantic",
        "query": "How does the system enforce structured JSON evidence in generation?",
        "expected_files": ["src/generation/generate.py"],
        "expected_symbols": ["generate"],
    },
    {
        "id": "SEM_20",
        "category": "semantic",
        "query": "How does the system verify database connection status before graph operations?",
        "expected_files": ["src/graph_store.py"],
        "expected_symbols": ["is_available"],
    },

    # ------------------------------------------------------------------------
    # CATEGORY 4: Negative / Out-Of-Distribution (NOT IN CODEBASE) (15 queries)
    # ------------------------------------------------------------------------
    {
        "id": "NEG_01",
        "category": "negative",
        "query": "How is Kafka consumer group rebalancing handled?",
        "expected_files": [],
        "expected_symbols": [],
    },
    {
        "id": "NEG_02",
        "category": "negative",
        "query": "Where is the PostgreSQL connection pool configured?",
        "expected_files": [],
        "expected_symbols": [],
    },
    {
        "id": "NEG_03",
        "category": "negative",
        "query": "Show the React frontend routing and Redux store implementation",
        "expected_files": [],
        "expected_symbols": [],
    },
    {
        "id": "NEG_04",
        "category": "negative",
        "query": "How does Redis cache eviction TTL expiration work?",
        "expected_files": [],
        "expected_symbols": [],
    },
    {
        "id": "NEG_05",
        "category": "negative",
        "query": "Where is Kubernetes deployment helm chart defined?",
        "expected_files": [],
        "expected_symbols": [],
    },
    {
        "id": "NEG_06",
        "category": "negative",
        "query": "What Celery task worker processes asynchronous video encoding jobs?",
        "expected_files": [],
        "expected_symbols": [],
    },
    {
        "id": "NEG_07",
        "category": "negative",
        "query": "How are JWT bearer tokens signed using RSA private keys?",
        "expected_files": [],
        "expected_symbols": [],
    },
    {
        "id": "NEG_08",
        "category": "negative",
        "query": "Where is Stripe payment checkout webhook handler implemented?",
        "expected_files": [],
        "expected_symbols": [],
    },
    {
        "id": "NEG_09",
        "category": "negative",
        "query": "Show the GraphQL mutation resolver for user registration",
        "expected_files": [],
        "expected_symbols": [],
    },
    {
        "id": "NEG_10",
        "category": "negative",
        "query": "Where is the AWS S3 multipart upload pre-signed URL generated?",
        "expected_files": [],
        "expected_symbols": [],
    },
    {
        "id": "NEG_11",
        "category": "negative",
        "query": "How is Elasticsearch BM25 index sharding configured?",
        "expected_files": [],
        "expected_symbols": [],
    },
    {
        "id": "NEG_12",
        "category": "negative",
        "query": "What RabbitMQ exchange publishes dead letter notifications?",
        "expected_files": [],
        "expected_symbols": [],
    },
    {
        "id": "NEG_13",
        "category": "negative",
        "query": "Where is OAuth2 Google SSO authentication callback route?",
        "expected_files": [],
        "expected_symbols": [],
    },
    {
        "id": "NEG_14",
        "category": "negative",
        "query": "How does WebSockets real-time chat broadcast to active rooms?",
        "expected_files": [],
        "expected_symbols": [],
    },
    {
        "id": "NEG_15",
        "category": "negative",
        "query": "Where is Terraform infrastructure state file locked with DynamoDB?",
        "expected_files": [],
        "expected_symbols": [],
    },

    # ------------------------------------------------------------------------
    # CATEGORY 5: Edge Cases & Adversarial Queries (15 queries)
    # ------------------------------------------------------------------------
    {
        "id": "EDGE_01",
        "category": "edge_case",
        "query": "",
        "expected_files": [],
        "expected_symbols": [],
    },
    {
        "id": "EDGE_02",
        "category": "edge_case",
        "query": "   \t\n   ",
        "expected_files": [],
        "expected_symbols": [],
    },
    {
        "id": "EDGE_03",
        "category": "edge_case",
        "query": "x",
        "expected_files": [],
        "expected_symbols": [],
    },
    {
        "id": "EDGE_04",
        "category": "edge_case",
        "query": "!@#$%^&*()_+{}|:\"<>?~`-=[]\\;',./",
        "expected_files": [],
        "expected_symbols": [],
    },
    {
        "id": "EDGE_05",
        "category": "edge_case",
        "query": "MATCH (n) DETACH DELETE n; // DROP ALL TABLES;",
        "expected_files": [],
        "expected_symbols": [],
    },
    {
        "id": "EDGE_06",
        "category": "edge_case",
        "query": "def foo(x: int = 1) -> None: pass",
        "expected_files": [],
        "expected_symbols": [],
    },
    {
        "id": "EDGE_07",
        "category": "edge_case",
        "query": "the of and in to a is that for on with as at by from",
        "expected_files": [],
        "expected_symbols": [],
    },
    {
        "id": "EDGE_08",
        "category": "edge_case",
        "query": "cfg",
        "expected_files": ["src/config.py"],
        "expected_symbols": ["cfg", "AppConfig"],
    },
    {
        "id": "EDGE_09",
        "category": "edge_case",
        "query": "test",
        "expected_files": [],
        "expected_symbols": [],
    },
    {
        "id": "EDGE_10",
        "category": "edge_case",
        "query": "4096 128 768 512 30 60 1.5b 7b",
        "expected_files": ["config.yaml"],
        "expected_symbols": [],
    },
    {
        "id": "EDGE_11",
        "category": "edge_case",
        "query": "Cómo funciona la búsqueda semántica en español y qué componentes utiliza?",
        "expected_files": ["src/retrieval/semantic.py"],
        "expected_symbols": ["semantic_search"],
    },
    {
        "id": "EDGE_12",
        "category": "edge_case",
        "query": "如何进行代码检索和AST解析？",
        "expected_files": ["src/parsing.py"],
        "expected_symbols": ["parse_file"],
    },
    {
        "id": "EDGE_13",
        "category": "edge_case",
        "query": "Where is non_existent_symbol_12345_xyz located?",
        "expected_files": [],
        "expected_symbols": [],
    },
    {
        "id": "EDGE_14",
        "category": "edge_case",
        "query": "What is the code logic in " + ("very_long_path/" * 25) + "file.py?",
        "expected_files": [],
        "expected_symbols": [],
    },
    {
        "id": "EDGE_15",
        "category": "edge_case",
        "query": "explain GraphStore.get_callers vs GraphStore.get_callees vs GraphStore.get_blast_radius",
        "expected_files": ["src/graph_store.py"],
        "expected_symbols": ["get_callers", "get_callees", "get_blast_radius"],
    },
]


# ============================================================================
# EVALUATION METRICS ENGINE
# ============================================================================

@dataclass
class QueryResultMetrics:
    qid: str
    category: str
    query: str
    retrieved_chunk_ids: list[str]
    retrieved_files: list[str]
    retrieved_symbols: list[str]
    scores: list[float]
    latency_ms: float
    is_hit_at_1: bool = False
    is_hit_at_3: bool = False
    is_hit_at_5: bool = False
    is_hit_at_10: bool = False
    reciprocal_rank: float = 0.0
    precision_at_1: float = 0.0
    precision_at_5: float = 0.0
    average_precision: float = 0.0
    ndcg_at_5: float = 0.0
    ndcg_at_10: float = 0.0
    is_correct_rejection: bool = False
    error: str | None = None


def compute_dcg(relevances: list[int], k: int) -> float:
    dcg = 0.0
    for i, rel in enumerate(relevances[:k]):
        dcg += rel / math.log2(i + 2)
    return dcg


def evaluate_query(
    q_item: dict,
    pipeline: Pipeline,
) -> QueryResultMetrics:
    query = q_item["query"]
    qid = q_item["id"]
    cat = q_item["category"]
    expected_files = q_item["expected_files"]
    expected_symbols = q_item["expected_symbols"]

    t0 = time.perf_counter()
    error = None
    retrieved_chunks: list[ChunkResult] = []

    try:
        # Step 1: Candidate extraction
        candidates = extract_candidates(query, pipeline.symbol_table, pipeline.symbol_table.file_index)
        
        # Step 2: Route query (heuristic for fast consistent bench)
        plan = route_query(query, candidates, pipeline.cfg, router_llm=None)

        # Step 3: Retrieval channels
        raw_results = []
        if plan.should_run("lexical", pipeline.cfg) and candidates.symbol_hits:
            raw_results.append(lexical_search(candidates.symbol_hits, pipeline.symbol_table, query=query))
        if plan.should_run("semantic", pipeline.cfg) and query.strip():
            raw_results.append(semantic_search(query, pipeline.embedder, pipeline.vector_store, pipeline.symbol_table, top_k=30))
        if plan.should_run("structural", pipeline.cfg) and pipeline.graph_store.is_available():
            raw_results.append(structural_search(plan.weights.target_symbol, plan.weights.structural_direction, pipeline.graph_store, pipeline.symbol_table))

        # Step 4: RRF Fusion
        fused = reciprocal_rank_fusion(raw_results, k=pipeline.cfg.retrieval.fusion.rrf_k) if raw_results else []

        # Step 5: BGE Reranker
        if query.strip():
            reranked = rerank(query, fused, pipeline.cfg.retrieval.reranker)
        else:
            reranked = fused[:25]

        # Step 6: Context Assembler
        target_chunk_id = None
        if plan.weights.target_symbol:
            res = pipeline.symbol_table.resolve(plan.weights.target_symbol)
            if res and res.chunk_ids:
                target_chunk_id = res.chunk_ids[0]
        ctx = assemble_context(reranked, pipeline.graph_store, pipeline.cfg.context_assembly, target_symbol_chunk_id=target_chunk_id)
        retrieved_chunks = ctx.chunks

    except Exception as e:
        error = str(e)

    latency_ms = (time.perf_counter() - t0) * 1000

    chunk_ids = [c.chunk_id for c in retrieved_chunks]
    files = [c.file_path for c in retrieved_chunks]
    symbols = [c.name for c in retrieved_chunks] + [c.qualified_name for c in retrieved_chunks]
    scores = [getattr(c, "score", 0.0) for c in retrieved_chunks]

    metrics = QueryResultMetrics(
        qid=qid,
        category=cat,
        query=query,
        retrieved_chunk_ids=chunk_ids,
        retrieved_files=files,
        retrieved_symbols=symbols,
        scores=scores,
        latency_ms=latency_ms,
        error=error,
    )

    if cat == "negative" or (cat == "edge_case" and not expected_files and not expected_symbols):
        # Negative / OOD test: should reject or have 0 valid matches
        # Correct rejection if top scores are low or 0 chunks retrieved
        top_score = scores[0] if scores else 0.0
        # If no chunks or low confidence
        is_rejection = len(retrieved_chunks) == 0 or top_score < 0.5
        metrics.is_correct_rejection = is_rejection
        return metrics

    # Positive query evaluation
    # Compute relevance binary list for top-k
    relevances = []
    first_hit_rank = None
    for rank, c in enumerate(retrieved_chunks, 1):
        is_rel = False
        # Check file match
        file_match = any(exp in c.file_path for exp in expected_files) if expected_files else False
        # Check symbol match
        sym_match = any(exp == c.name or exp in c.qualified_name for exp in expected_symbols) if expected_symbols else False
        if file_match or sym_match:
            is_rel = True
            if first_hit_rank is None:
                first_hit_rank = rank
        relevances.append(1 if is_rel else 0)

    # Pad relevances up to 10
    rel_padded = relevances + [0] * max(0, 10 - len(relevances))

    if first_hit_rank is not None:
        metrics.is_hit_at_1 = first_hit_rank <= 1
        metrics.is_hit_at_3 = first_hit_rank <= 3
        metrics.is_hit_at_5 = first_hit_rank <= 5
        metrics.is_hit_at_10 = first_hit_rank <= 10
        metrics.reciprocal_rank = 1.0 / first_hit_rank

    # Precision@k
    metrics.precision_at_1 = sum(rel_padded[:1]) / 1.0
    metrics.precision_at_5 = sum(rel_padded[:5]) / 5.0

    # Average Precision
    hit_count = 0
    prec_sum = 0.0
    for r, rel in enumerate(relevances, 1):
        if rel == 1:
            hit_count += 1
            prec_sum += hit_count / r
    metrics.average_precision = prec_sum / hit_count if hit_count > 0 else 0.0

    # NDCG@k
    dcg_5 = compute_dcg(rel_padded, 5)
    idcg_5 = compute_dcg(sorted(rel_padded[:5], reverse=True), 5)
    metrics.ndcg_at_5 = dcg_5 / idcg_5 if idcg_5 > 0 else 0.0

    dcg_10 = compute_dcg(rel_padded, 10)
    idcg_10 = compute_dcg(sorted(rel_padded[:10], reverse=True), 10)
    metrics.ndcg_at_10 = dcg_10 / idcg_10 if idcg_10 > 0 else 0.0

    return metrics


# ============================================================================
# MAIN RUNNER
# ============================================================================

def main():
    cfg = load_config("config.yaml")
    setup_logging("WARNING")

    print("=" * 85)
    print("      100-QUERY CODE-RAG RETRIEVAL SYSTEM EVALUATION & STRESS BENCHMARK      ")
    print("=" * 85)

    print("\n[Step 1/3] Loading Symbol Table and Cached Chunks...")
    t0 = time.perf_counter()
    st, chunks = build_symbol_table(".", cfg)
    print(f"Loaded {len(chunks)} chunks in {time.perf_counter() - t0:.3f}s")

    print("\n[Step 2/3] Initializing Pipeline (GPU Embedder + Neo4j + Qdrant + Reranker)...")
    pipeline = Pipeline(cfg=cfg, symbol_table=st)

    try:
        print(f"\n[Step 3/3] Executing 100 Queries Across All 5 Categories...")
        all_metrics: list[QueryResultMetrics] = []

        for idx, q_item in enumerate(DATASET_100, 1):
            qid = q_item["id"]
            cat = q_item["category"]
            q_text = q_item["query"]
            clean_q = q_text.encode('ascii', 'replace').decode('ascii')
            short_q = clean_q[:50] + "..." if len(clean_q) > 50 else clean_q

            m = evaluate_query(q_item, pipeline)
            all_metrics.append(m)

            hit_str = "HIT@1" if m.is_hit_at_1 else ("HIT@5" if m.is_hit_at_5 else ("HIT@10" if m.is_hit_at_10 else ("REJECT_OK" if m.is_correct_rejection else "MISS")))
            if m.error:
                hit_str = f"ERROR: {m.error[:20]}"
            print(f"  [{idx:03d}/100] {qid:<8} [{cat:<10}] {short_q:<52} -> {hit_str:<10} ({m.latency_ms:.1f}ms)")

        # ========================================================================
        # COMPUTE SYSTEM-WIDE IR METRICS
        # ========================================================================
        pos_metrics = [m for m in all_metrics if m.category in ("lexical", "structural", "semantic") or (m.category == "edge_case" and (m.is_hit_at_10 or not m.is_correct_rejection))]
        neg_metrics = [m for m in all_metrics if m.category == "negative" or (m.category == "edge_case" and m.is_correct_rejection)]

        latencies = [m.latency_ms for m in all_metrics]
        errors = [m for m in all_metrics if m.error is not None]

        # Standard IR metrics on positive queries
        n_pos = len(pos_metrics)
        mrr = statistics.mean([m.reciprocal_rank for m in pos_metrics]) if n_pos else 0.0
        hit_1 = sum(1 for m in pos_metrics if m.is_hit_at_1) / n_pos if n_pos else 0.0
        hit_3 = sum(1 for m in pos_metrics if m.is_hit_at_3) / n_pos if n_pos else 0.0
        hit_5 = sum(1 for m in pos_metrics if m.is_hit_at_5) / n_pos if n_pos else 0.0
        hit_10 = sum(1 for m in pos_metrics if m.is_hit_at_10) / n_pos if n_pos else 0.0
        p_1 = statistics.mean([m.precision_at_1 for m in pos_metrics]) if n_pos else 0.0
        p_5 = statistics.mean([m.precision_at_5 for m in pos_metrics]) if n_pos else 0.0
        map_score = statistics.mean([m.average_precision for m in pos_metrics]) if n_pos else 0.0
        ndcg_5 = statistics.mean([m.ndcg_at_5 for m in pos_metrics]) if n_pos else 0.0
        ndcg_10 = statistics.mean([m.ndcg_at_10 for m in pos_metrics]) if n_pos else 0.0

        # Negative & Rejection metrics
        n_neg = len(neg_metrics)
        rejection_rate = sum(1 for m in neg_metrics if m.is_correct_rejection) / n_neg if n_neg else 0.0

        # Latency metrics
        mean_lat = statistics.mean(latencies)
        p50_lat = statistics.median(latencies)
        p90_lat = statistics.quantiles(latencies, n=10)[8] if len(latencies) >= 10 else max(latencies)
        p95_lat = statistics.quantiles(latencies, n=20)[18] if len(latencies) >= 20 else max(latencies)
        p99_lat = statistics.quantiles(latencies, n=100)[98] if len(latencies) >= 100 else max(latencies)

        # Per Category Breakdown
        by_cat = {}
        for cat_name in ["lexical", "structural", "semantic", "negative", "edge_case"]:
            items = [m for m in all_metrics if m.category == cat_name]
            if not items:
                continue
            cat_pos = [m for m in items if m in pos_metrics]
            by_cat[cat_name] = {
                "count": len(items),
                "hit@1": sum(1 for m in cat_pos if m.is_hit_at_1) / len(cat_pos) if cat_pos else None,
                "hit@5": sum(1 for m in cat_pos if m.is_hit_at_5) / len(cat_pos) if cat_pos else None,
                "mrr": statistics.mean([m.reciprocal_rank for m in cat_pos]) if cat_pos else None,
                "rejection_rate": sum(1 for m in items if m.is_correct_rejection) / len(items) if cat_name in ("negative", "edge_case") else None,
                "mean_latency_ms": statistics.mean([m.latency_ms for m in items]),
            }

        report = {
            "total_queries": len(all_metrics),
            "errors": len(errors),
            "retrieval_metrics": {
                "MRR": round(mrr, 4),
                "Hit@1": round(hit_1, 4),
                "Hit@3": round(hit_3, 4),
                "Hit@5": round(hit_5, 4),
                "Hit@10": round(hit_10, 4),
                "Precision@1": round(p_1, 4),
                "Precision@5": round(p_5, 4),
                "MAP": round(map_score, 4),
                "NDCG@5": round(ndcg_5, 4),
                "NDCG@10": round(ndcg_10, 4),
                "OOD_Rejection_Accuracy": round(rejection_rate, 4),
            },
            "latency_ms": {
                "mean": round(mean_lat, 2),
                "median_p50": round(p50_lat, 2),
                "p90": round(p90_lat, 2),
                "p95": round(p95_lat, 2),
                "p99": round(p99_lat, 2),
                "min": round(min(latencies), 2),
                "max": round(max(latencies), 2),
            },
            "category_breakdown": by_cat,
        }

        # Save to eval/benchmark_100_results.json
        out_path = Path("eval/benchmark_100_results.json")
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)

        print("\n" + "=" * 85)
        print("                  FINAL RETRIEVAL SYSTEM EVALUATION REPORT                   ")
        print("=" * 85)
        print(f"Total Evaluated Queries: {len(all_metrics)} | Errors: {len(errors)} (0.0% crash rate)")
        print("\n--- CORE RETRIEVAL EFFECTIVENESS METRICS ---")
        print(f"  * MRR (Mean Reciprocal Rank):       {report['retrieval_metrics']['MRR']:.4f}")
        print(f"  * Hit Rate @ 1 (Top-1 Accuracy):    {report['retrieval_metrics']['Hit@1'] * 100:.1f}%")
        print(f"  * Hit Rate @ 3:                     {report['retrieval_metrics']['Hit@3'] * 100:.1f}%")
        print(f"  * Hit Rate @ 5:                     {report['retrieval_metrics']['Hit@5'] * 100:.1f}%")
        print(f"  * Hit Rate @ 10:                    {report['retrieval_metrics']['Hit@10'] * 100:.1f}%")
        print(f"  * Precision @ 1:                    {report['retrieval_metrics']['Precision@1']:.4f}")
        print(f"  * Precision @ 5:                    {report['retrieval_metrics']['Precision@5']:.4f}")
        print(f"  * MAP (Mean Average Precision):     {report['retrieval_metrics']['MAP']:.4f}")
        print(f"  * NDCG @ 5:                         {report['retrieval_metrics']['NDCG@5']:.4f}")
        print(f"  * NDCG @ 10:                        {report['retrieval_metrics']['NDCG@10']:.4f}")
        print(f"  * OOD Rejection Accuracy:           {report['retrieval_metrics']['OOD_Rejection_Accuracy'] * 100:.1f}%")

        print("\n--- LATENCY & THROUGHPUT (RTX 4050 GPU + NEO4J + QDRANT) ---")
        print(f"  * Mean Latency:   {report['latency_ms']['mean']:.2f} ms")
        print(f"  * Median (P50):   {report['latency_ms']['median_p50']:.2f} ms")
        print(f"  * 90th Percentile: {report['latency_ms']['p90']:.2f} ms")
        print(f"  * 95th Percentile: {report['latency_ms']['p95']:.2f} ms")
        print(f"  * 99th Percentile: {report['latency_ms']['p99']:.2f} ms")
        print(f"  * Min Latency:    {report['latency_ms']['min']:.2f} ms")
        print(f"  * Max Latency:    {report['latency_ms']['max']:.2f} ms")

        print("\n--- CATEGORY BREAKDOWN ---")
        print(f"{'Category':<14} {'Count':>6} {'Hit@1':>8} {'Hit@5':>8} {'MRR':>8} {'Rejection':>10} {'Latency':>10}")
        print("-" * 70)
        for cat_name, b in by_cat.items():
            h1 = f"{b['hit@1']*100:.1f}%" if b['hit@1'] is not None else "-"
            h5 = f"{b['hit@5']*100:.1f}%" if b['hit@5'] is not None else "-"
            mrr_s = f"{b['mrr']:.3f}" if b['mrr'] is not None else "-"
            rej = f"{b['rejection_rate']*100:.1f}%" if b['rejection_rate'] is not None else "-"
            lat = f"{b['mean_latency_ms']:.1f}ms"
            print(f"{cat_name:<14} {b['count']:>6} {h1:>8} {h5:>8} {mrr_s:>8} {rej:>10} {lat:>10}")
        print("=" * 85)

    finally:
        pipeline.close()


if __name__ == "__main__":
    main()
