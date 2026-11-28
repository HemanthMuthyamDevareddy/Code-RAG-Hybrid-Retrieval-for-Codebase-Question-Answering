"""200-Query Deep Retrieval Evaluation & Stress Benchmark for code-rag.

Dataset: 200 carefully crafted, domain-specific, hard, and relevant queries across 5 categories:
  - 40 Complex Lexical & Definition Queries (parameter signatures, exception handling, dataclass fields, type hints)
  - 40 Hard Structural & Impact Queries (multi-hop call graphs, inheritance trees, blast radius, variable mutation)
  - 40 Complex Semantic & Architectural Queries (RRF algorithm, AST walks, soft ceiling, disambiguation, degradation)
  - 40 Deceptive Out-Of-Distribution Negatives (closely related Code-RAG, AST, vector, and graph concepts NOT in repo)
  - 40 Pragmatic Adversarial Edge Cases & Boundaries (code syntax queries, sub-qualified paths, boundary states, multi-symbol)

Computes complete Information Retrieval (IR) metrics:
  - MRR (Mean Reciprocal Rank)
  - Hit Rate / Recall @1, @3, @5, @10
  - Precision @1, @5
  - MAP (Mean Average Precision)
  - NDCG @5, @10
  - OOD Rejection Accuracy (True Negative Rate)
  - Comprehensive Latency Breakdown (Mean, Median P50, P90, P95, P99, Min, Max)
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
# 200 RIGOROUS, HARD & RELEVANT CODE-RAG QUERIES
# ============================================================================

DATASET_200 = [
    # ------------------------------------------------------------------------
    # CATEGORY 1: Complex Lexical & Definition Queries (40 queries)
    # ------------------------------------------------------------------------
    {"id": "LEX_01", "category": "lexical", "query": "What arguments does create_embedder accept in src/embedders.py and how does it instantiate JinaLocalEmbedder vs VoyageEmbedder?", "expected_files": ["src/embedders.py"], "expected_symbols": ["create_embedder"]},
    {"id": "LEX_02", "category": "lexical", "query": "What fields and default values are defined in the CodeChunk dataclass in src/chunker.py?", "expected_files": ["src/chunker.py"], "expected_symbols": ["CodeChunk"]},
    {"id": "LEX_03", "category": "lexical", "query": "What is the implementation and formula of reciprocal_rank_fusion in src/retrieval/fusion.py?", "expected_files": ["src/retrieval/fusion.py"], "expected_symbols": ["reciprocal_rank_fusion"]},
    {"id": "LEX_04", "category": "lexical", "query": "What uniqueness constraints and indexes are created in GraphStore.setup_schema in src/graph_store.py?", "expected_files": ["src/graph_store.py"], "expected_symbols": ["setup_schema"]},
    {"id": "LEX_05", "category": "lexical", "query": "What checks are performed by validate_citations in src/generation/citation_validator.py and what fields are in CitationCheck?", "expected_files": ["src/generation/citation_validator.py"], "expected_symbols": ["validate_citations", "CitationCheck"]},
    {"id": "LEX_06", "category": "lexical", "query": "How does detect_artifact_type in src/chunker.py categorize files into source, test, or config?", "expected_files": ["src/chunker.py"], "expected_symbols": ["detect_artifact_type"]},
    {"id": "LEX_07", "category": "lexical", "query": "What configuration attributes and type annotations are declared in VectorStoreConfig in src/config.py?", "expected_files": ["src/config.py"], "expected_symbols": ["VectorStoreConfig"]},
    {"id": "LEX_08", "category": "lexical", "query": "What does parse_file return when given an invalid or unparseable file in src/parsing.py?", "expected_files": ["src/parsing.py"], "expected_symbols": ["parse_file"]},
    {"id": "LEX_09", "category": "lexical", "query": "How does extract_candidates tokenize text and detect file paths in src/retrieval/candidate_extraction.py?", "expected_files": ["src/retrieval/candidate_extraction.py"], "expected_symbols": ["extract_candidates", "QueryCandidates"]},
    {"id": "LEX_10", "category": "lexical", "query": "What data structures are stored inside SymbolTable in src/symbol_table.py?", "expected_files": ["src/symbol_table.py"], "expected_symbols": ["SymbolTable"]},
    {"id": "LEX_11", "category": "lexical", "query": "What fields are contained in RoutePlan and RouteWeights in src/retrieval/router.py?", "expected_files": ["src/retrieval/router.py"], "expected_symbols": ["RoutePlan", "RouteWeights", "route_query"]},
    {"id": "LEX_12", "category": "lexical", "query": "What arguments does assemble_context take and what does AssembledContext return in src/retrieval/context_assembler.py?", "expected_files": ["src/retrieval/context_assembler.py"], "expected_symbols": ["assemble_context", "AssembledContext"]},
    {"id": "LEX_13", "category": "lexical", "query": "How is OllamaClient implemented and what timeout and retry logic does its generate method use in src/llm.py?", "expected_files": ["src/llm.py"], "expected_symbols": ["OllamaClient"]},
    {"id": "LEX_14", "category": "lexical", "query": "What algorithm does compute_file_hash use to compute digests in src/ingest.py?", "expected_files": ["src/ingest.py"], "expected_symbols": ["compute_file_hash"]},
    {"id": "LEX_15", "category": "lexical", "query": "What parameters are passed to rerank and what fields does RerankedResult contain in src/retrieval/reranker.py?", "expected_files": ["src/retrieval/reranker.py"], "expected_symbols": ["rerank", "RerankedResult"]},
    {"id": "LEX_16", "category": "lexical", "query": "How is GeminiClient implemented and how does it authenticate with google.genai in src/llm.py?", "expected_files": ["src/llm.py"], "expected_symbols": ["GeminiClient"]},
    {"id": "LEX_17", "category": "lexical", "query": "How does load_config merge YAML configuration with environment variable overrides in src/config.py?", "expected_files": ["src/config.py"], "expected_symbols": ["load_config", "AppConfig"]},
    {"id": "LEX_18", "category": "lexical", "query": "What fields are stored in the CallEdge dataclass in src/graph_store.py?", "expected_files": ["src/graph_store.py"], "expected_symbols": ["CallEdge"]},
    {"id": "LEX_19", "category": "lexical", "query": "How is the CLI command cmd_ask implemented and what arguments does it parse in cli.py?", "expected_files": ["cli.py"], "expected_symbols": ["cmd_ask"]},
    {"id": "LEX_20", "category": "lexical", "query": "What AST node types does extract_call_sites visit to identify call targets in src/parsing.py?", "expected_files": ["src/parsing.py"], "expected_symbols": ["extract_call_sites", "CallSite"]},
    {"id": "LEX_21", "category": "lexical", "query": "How does pick_best_guess select the highest confidence symbol match in src/symbol_table.py?", "expected_files": ["src/symbol_table.py"], "expected_symbols": ["pick_best_guess"]},
    {"id": "LEX_22", "category": "lexical", "query": "What fields are declared in the CitationCheck dataclass in src/generation/citation_validator.py?", "expected_files": ["src/generation/citation_validator.py"], "expected_symbols": ["CitationCheck"]},
    {"id": "LEX_23", "category": "lexical", "query": "How does setup_logging configure console and file log formatters in src/logging_utils.py?", "expected_files": ["src/logging_utils.py"], "expected_symbols": ["setup_logging"]},
    {"id": "LEX_24", "category": "lexical", "query": "What parameters does VectorStore.search accept for similarity threshold and limit in src/vector_store.py?", "expected_files": ["src/vector_store.py"], "expected_symbols": ["search"]},
    {"id": "LEX_25", "category": "lexical", "query": "What exact instructions are contained in GENERATION_SYSTEM_PROMPT in src/generation/generate.py?", "expected_files": ["src/generation/generate.py"], "expected_symbols": ["GENERATION_SYSTEM_PROMPT"]},
    {"id": "LEX_26", "category": "lexical", "query": "How does GroqClient format requests and headers for the Groq completions endpoint in src/llm.py?", "expected_files": ["src/llm.py"], "expected_symbols": ["GroqClient"]},
    {"id": "LEX_27", "category": "lexical", "query": "What base URL and models are supported by OpenRouterClient in src/llm.py?", "expected_files": ["src/llm.py"], "expected_symbols": ["OpenRouterClient"]},
    {"id": "LEX_28", "category": "lexical", "query": "What fields are defined in ExtractedFunction in src/parsing.py?", "expected_files": ["src/parsing.py"], "expected_symbols": ["ExtractedFunction"]},
    {"id": "LEX_29", "category": "lexical", "query": "What attributes does ExtractedClass record regarding base classes and methods in src/parsing.py?", "expected_files": ["src/parsing.py"], "expected_symbols": ["ExtractedClass"]},
    {"id": "LEX_30", "category": "lexical", "query": "What information does ExtractedVariable capture about variable assignments in src/parsing.py?", "expected_files": ["src/parsing.py"], "expected_symbols": ["ExtractedVariable"]},
    {"id": "LEX_31", "category": "lexical", "query": "What is the structure of VariableUsage and what action types are supported in src/parsing.py?", "expected_files": ["src/parsing.py"], "expected_symbols": ["VariableUsage"]},
    {"id": "LEX_32", "category": "lexical", "query": "How is confidence_score calculated based on exact name and file scope match in src/symbol_table.py?", "expected_files": ["src/symbol_table.py"], "expected_symbols": ["confidence_score"]},
    {"id": "LEX_33", "category": "lexical", "query": "What parameters are passed to build_generation_prompt in src/generation/generate.py?", "expected_files": ["src/generation/generate.py"], "expected_symbols": ["build_generation_prompt"]},
    {"id": "LEX_34", "category": "lexical", "query": "How does append_jsonl write JSON records safely to an audit log file in src/logging_utils.py?", "expected_files": ["src/logging_utils.py"], "expected_symbols": ["append_jsonl"]},
    {"id": "LEX_35", "category": "lexical", "query": "What attributes are returned in AnswerResult including citations and latency in src/pipeline.py?", "expected_files": ["src/pipeline.py"], "expected_symbols": ["AnswerResult"]},
    {"id": "LEX_36", "category": "lexical", "query": "How does tokenize split camelCase, snake_case, and dotted identifiers in src/retrieval/candidate_extraction.py?", "expected_files": ["src/retrieval/candidate_extraction.py"], "expected_symbols": ["tokenize"]},
    {"id": "LEX_37", "category": "lexical", "query": "How does detect_file_path check if a query token refers to an indexed file path in src/retrieval/candidate_extraction.py?", "expected_files": ["src/retrieval/candidate_extraction.py"], "expected_symbols": ["detect_file_path"]},
    {"id": "LEX_38", "category": "lexical", "query": "What properties are defined in the GraphNode dataclass in src/graph_store.py?", "expected_files": ["src/graph_store.py"], "expected_symbols": ["GraphNode"]},
    {"id": "LEX_39", "category": "lexical", "query": "How does build_embedding_text combine symbol signature, docstring, and code body in src/chunker.py?", "expected_files": ["src/chunker.py"], "expected_symbols": ["build_embedding_text"]},
    {"id": "LEX_40", "category": "lexical", "query": "What fields does ResolutionResult provide when resolving a symbol in src/symbol_table.py?", "expected_files": ["src/symbol_table.py"], "expected_symbols": ["ResolutionResult"]},

    # ------------------------------------------------------------------------
    # CATEGORY 2: Hard Structural, Call-Graph & Blast-Radius Queries (40 queries)
    # ------------------------------------------------------------------------
    {"id": "STR_01", "category": "structural", "query": "What functions call GraphStore._batch_run to execute UNWIND Cypher batches?", "expected_files": ["src/graph_store.py"], "expected_symbols": ["_batch_run", "add_chunk_nodes_batch", "add_call_edges_batch"]},
    {"id": "STR_02", "category": "structural", "query": "Trace all internal and external functions invoked by ingest_repo in src/ingest.py.", "expected_files": ["src/ingest.py"], "expected_symbols": ["ingest_repo", "discover_files", "extract_chunks", "create_embedder"]},
    {"id": "STR_03", "category": "structural", "query": "Which classes inherit from the abstract Embedder base class in src/embedders.py?", "expected_files": ["src/embedders.py"], "expected_symbols": ["Embedder", "JinaLocalEmbedder", "VoyageEmbedder", "ColBERTLocalEmbedder"]},
    {"id": "STR_04", "category": "structural", "query": "What components call GraphStore.get_callers to discover incoming call edges?", "expected_files": ["src/graph_store.py", "src/retrieval/structural.py"], "expected_symbols": ["get_callers", "get_blast_radius", "structural_search"]},
    {"id": "STR_05", "category": "structural", "query": "What methods in GraphStore would be impacted if GraphStore._run changed its exception handling?", "expected_files": ["src/graph_store.py"], "expected_symbols": ["_run", "setup_schema", "clear_all", "get_callers"]},
    {"id": "STR_06", "category": "structural", "query": "Where is reciprocal_rank_fusion called in Pipeline.ask to combine retrieval streams?", "expected_files": ["src/pipeline.py", "src/retrieval/fusion.py"], "expected_symbols": ["reciprocal_rank_fusion", "Pipeline.ask"]},
    {"id": "STR_07", "category": "structural", "query": "Which classes inherit from LLMClient across the provider implementations in src/llm.py?", "expected_files": ["src/llm.py"], "expected_symbols": ["LLMClient", "OllamaClient", "GeminiClient", "GroqClient", "OpenRouterClient"]},
    {"id": "STR_08", "category": "structural", "query": "What storage and client instances are initialized in Pipeline.__init__ in src/pipeline.py?", "expected_files": ["src/pipeline.py"], "expected_symbols": ["Pipeline.__init__", "VectorStore", "GraphStore", "create_embedder"]},
    {"id": "STR_09", "category": "structural", "query": "What functions invoke resolve_call during call graph construction in src/ingest.py?", "expected_files": ["src/ingest.py"], "expected_symbols": ["resolve_call", "ingest_repo"]},
    {"id": "STR_10", "category": "structural", "query": "Where is validate_citations invoked within the end-to-end question answering flow in src/pipeline.py?", "expected_files": ["src/pipeline.py"], "expected_symbols": ["validate_citations", "Pipeline.ask"]},
    {"id": "STR_11", "category": "structural", "query": "What functions does cmd_ask in cli.py call to initialize the pipeline and retrieve an answer?", "expected_files": ["cli.py"], "expected_symbols": ["cmd_ask", "build_symbol_table", "Pipeline"]},
    {"id": "STR_12", "category": "structural", "query": "What deletion methods are exposed by VectorStore for purging vectors in src/vector_store.py?", "expected_files": ["src/vector_store.py"], "expected_symbols": ["delete_by_file", "delete_by_chunk_ids", "delete_collection"]},
    {"id": "STR_13", "category": "structural", "query": "Where is extract_variables called in src/ingest.py to catalog module-level variables?", "expected_files": ["src/ingest.py"], "expected_symbols": ["extract_variables", "ingest_repo", "build_symbol_table"]},
    {"id": "STR_14", "category": "structural", "query": "What functions does structural_search call on GraphStore in src/retrieval/structural.py?", "expected_files": ["src/retrieval/structural.py"], "expected_symbols": ["structural_search", "get_callers", "get_callees", "get_variable_dependents"]},
    {"id": "STR_15", "category": "structural", "query": "What functions write or update chunks_cache.json during ingestion in src/ingest.py?", "expected_files": ["src/ingest.py"], "expected_symbols": ["ingest_repo"]},
    {"id": "STR_16", "category": "structural", "query": "What methods on GraphStore are called by assemble_context in src/retrieval/context_assembler.py?", "expected_files": ["src/retrieval/context_assembler.py"], "expected_symbols": ["assemble_context", "get_file_children", "get_class_methods"]},
    {"id": "STR_17", "category": "structural", "query": "Where is create_generation_llm called to initialize the model generator in src/pipeline.py?", "expected_files": ["src/pipeline.py"], "expected_symbols": ["create_generation_llm", "Pipeline.__init__"]},
    {"id": "STR_18", "category": "structural", "query": "What AST visitor functions does build_symbol_table invoke to extract symbols in src/ingest.py?", "expected_files": ["src/ingest.py"], "expected_symbols": ["build_symbol_table", "discover_files", "SymbolTable.register"]},
    {"id": "STR_19", "category": "structural", "query": "Where is the rerank function invoked during retrieval candidate ranking in src/pipeline.py?", "expected_files": ["src/pipeline.py"], "expected_symbols": ["rerank", "Pipeline.ask"]},
    {"id": "STR_20", "category": "structural", "query": "What methods does GraphStore.get_blast_radius call to compute upstream affected nodes?", "expected_files": ["src/graph_store.py"], "expected_symbols": ["get_blast_radius", "get_callers"]},
    {"id": "STR_21", "category": "structural", "query": "What methods in GraphStore use the UNWIND Cypher parameter to batch node and edge creation?", "expected_files": ["src/graph_store.py"], "expected_symbols": ["_batch_run", "add_chunk_nodes_batch", "add_file_nodes_batch", "add_call_edges_batch"]},
    {"id": "STR_22", "category": "structural", "query": "Where is extract_local_type_map called in src/ingest.py to map variable names to class types?", "expected_files": ["src/ingest.py"], "expected_symbols": ["extract_local_type_map", "ingest_repo"]},
    {"id": "STR_23", "category": "structural", "query": "What methods on QdrantClient are invoked inside VectorStore in src/vector_store.py?", "expected_files": ["src/vector_store.py"], "expected_symbols": ["upsert", "query_points", "delete", "delete_collection"]},
    {"id": "STR_24", "category": "structural", "query": "What functions does semantic_search invoke to embed queries and search vectors in src/retrieval/semantic.py?", "expected_files": ["src/retrieval/semantic.py"], "expected_symbols": ["semantic_search", "embed_query", "search"]},
    {"id": "STR_25", "category": "structural", "query": "What functions in src/parsing.py call parse_bytes to parse Python source code into tree-sitter AST?", "expected_files": ["src/parsing.py"], "expected_symbols": ["parse_bytes"]},
    {"id": "STR_26", "category": "structural", "query": "What functions invoke get_parser to obtain a tree-sitter Parser instance in src/parsing.py?", "expected_files": ["src/parsing.py"], "expected_symbols": ["get_parser", "parse_file", "parse_bytes"]},
    {"id": "STR_27", "category": "structural", "query": "Where is config_to_chunks called during repository indexing in src/ingest.py?", "expected_files": ["src/ingest.py"], "expected_symbols": ["config_to_chunks", "ingest_repo", "build_symbol_table"]},
    {"id": "STR_28", "category": "structural", "query": "Where is variable_to_chunk called when converting variables to searchable chunks in src/chunker.py?", "expected_files": ["src/chunker.py"], "expected_symbols": ["variable_to_chunk", "extract_chunks"]},
    {"id": "STR_29", "category": "structural", "query": "What resources does Pipeline.close release on vector_store and graph_store in src/pipeline.py?", "expected_files": ["src/pipeline.py"], "expected_symbols": ["Pipeline.close", "vector_store.close", "graph_store.close"]},
    {"id": "STR_30", "category": "structural", "query": "Where is lexical_search called inside Pipeline.ask in src/pipeline.py?", "expected_files": ["src/pipeline.py"], "expected_symbols": ["lexical_search", "Pipeline.ask"]},
    {"id": "STR_31", "category": "structural", "query": "Where is extract_imports called during AST ingestion pass 1 in src/ingest.py?", "expected_files": ["src/ingest.py"], "expected_symbols": ["extract_imports", "ingest_repo"]},
    {"id": "STR_32", "category": "structural", "query": "Where is extract_variable_usages called in pass 2 of ingest_repo in src/ingest.py?", "expected_files": ["src/ingest.py"], "expected_symbols": ["extract_variable_usages", "ingest_repo"]},
    {"id": "STR_33", "category": "structural", "query": "What functions call add_variable_edges_batch in src/graph_store.py?", "expected_files": ["src/ingest.py", "src/graph_store.py"], "expected_symbols": ["add_variable_edges_batch", "ingest_repo"]},
    {"id": "STR_34", "category": "structural", "query": "What Cypher query does GraphStore.delete_file_subgraph execute to remove obsolete file subgraphs?", "expected_files": ["src/graph_store.py"], "expected_symbols": ["delete_file_subgraph"]},
    {"id": "STR_35", "category": "structural", "query": "What functions call get_variable_dependents in src/retrieval/structural.py?", "expected_files": ["src/retrieval/structural.py"], "expected_symbols": ["get_variable_dependents", "structural_search"]},
    {"id": "STR_36", "category": "structural", "query": "What components call get_class_methods in src/retrieval/context_assembler.py?", "expected_files": ["src/retrieval/context_assembler.py"], "expected_symbols": ["get_class_methods", "assemble_context"]},
    {"id": "STR_37", "category": "structural", "query": "What methods does cmd_chat in cli.py call to maintain conversation history in a loop?", "expected_files": ["cli.py"], "expected_symbols": ["cmd_chat", "Pipeline.ask"]},
    {"id": "STR_38", "category": "structural", "query": "What functions call SymbolTable.remove_file when files are deleted in src/symbol_table.py?", "expected_files": ["src/symbol_table.py"], "expected_symbols": ["remove_file"]},
    {"id": "STR_39", "category": "structural", "query": "Where is pick_best_guess called during call site linking in src/ingest.py?", "expected_files": ["src/ingest.py"], "expected_symbols": ["pick_best_guess", "resolve_call"]},
    {"id": "STR_40", "category": "structural", "query": "What callers invoke add_call_edges_batch in src/graph_store.py?", "expected_files": ["src/ingest.py", "src/graph_store.py"], "expected_symbols": ["add_call_edges_batch", "ingest_repo"]},

    # ------------------------------------------------------------------------
    # CATEGORY 3: Complex Semantic & Architectural Reasoning (40 queries)
    # ------------------------------------------------------------------------
    {"id": "SEM_01", "category": "semantic", "query": "How does citation verification compare generated claims against retrieved context in citation_validator.py?", "expected_files": ["src/generation/citation_validator.py"], "expected_symbols": ["validate_citations"]},
    {"id": "SEM_02", "category": "semantic", "query": "How does the two-pass AST indexing architecture resolve cross-file calls by separating symbol definition from call site linking in ingest.py?", "expected_files": ["src/ingest.py"], "expected_symbols": ["ingest_repo"]},
    {"id": "SEM_03", "category": "semantic", "query": "How does reciprocal rank fusion combine disparate rank positions from lexical, dense vector, and graph search without score normalization in fusion.py?", "expected_files": ["src/retrieval/fusion.py"], "expected_symbols": ["reciprocal_rank_fusion"]},
    {"id": "SEM_04", "category": "semantic", "query": "How does the query router determine the relative weights for lexical, semantic, and structural retrieval paths in router.py?", "expected_files": ["src/retrieval/router.py"], "expected_symbols": ["route_query", "heuristic_weights"]},
    {"id": "SEM_05", "category": "semantic", "query": "How does the cross-encoder reranker compute joint query-chunk attention scores to filter irrelevant candidates in reranker.py?", "expected_files": ["src/retrieval/reranker.py"], "expected_symbols": ["rerank"]},
    {"id": "SEM_06", "category": "semantic", "query": "How does AST chunking in chunker.py split oversized classes by method while preserving class signatures and docstrings?", "expected_files": ["src/chunker.py"], "expected_symbols": ["extract_chunks"]},
    {"id": "SEM_07", "category": "semantic", "query": "How does context assembly organize chunks by file hierarchy while respecting the token budget soft ceiling in context_assembler.py?", "expected_files": ["src/retrieval/context_assembler.py"], "expected_symbols": ["assemble_context"]},
    {"id": "SEM_08", "category": "semantic", "query": "How are variable read and write operations extracted from syntax trees and represented as graph edges in Neo4j?", "expected_files": ["src/parsing.py", "src/graph_store.py"], "expected_symbols": ["extract_variable_usages", "add_variable_edges_batch"]},
    {"id": "SEM_09", "category": "semantic", "query": "How does the symbol table disambiguate method calls when multiple classes declare the same method name using import context in symbol_table.py?", "expected_files": ["src/symbol_table.py", "src/ingest.py"], "expected_symbols": ["pick_best_guess", "confidence_score", "resolve_call"]},
    {"id": "SEM_10", "category": "semantic", "query": "How are non-code configuration files like YAML parsed into structural chunks with dotted key paths in chunker.py?", "expected_files": ["src/chunker.py"], "expected_symbols": ["config_to_chunks"]},
    {"id": "SEM_11", "category": "semantic", "query": "How does incremental ingestion use SHA256 content hashes to skip re-chunking and re-embedding unmodified files in ingest.py?", "expected_files": ["src/ingest.py"], "expected_symbols": ["compute_file_hash", "ingest_repo"]},
    {"id": "SEM_12", "category": "semantic", "query": "How does the system support ColBERT late-interaction multi-vector representations in embedders.py and vector_store.py?", "expected_files": ["src/embedders.py", "src/vector_store.py"], "expected_symbols": ["ColBERTLocalEmbedder", "VectorStore"]},
    {"id": "SEM_13", "category": "semantic", "query": "How are multi-hop call graph traversals bounded by depth and confidence thresholds in graph_store.py?", "expected_files": ["src/graph_store.py"], "expected_symbols": ["get_callers", "get_callees"]},
    {"id": "SEM_14", "category": "semantic", "query": "How does the multi-turn interactive chat loop maintain conversation history across user prompts in cli.py?", "expected_files": ["cli.py"], "expected_symbols": ["cmd_chat"]},
    {"id": "SEM_15", "category": "semantic", "query": "How are source files, test files, and documentation classified to prioritize primary code chunks in chunker.py and context_assembler.py?", "expected_files": ["src/chunker.py"], "expected_symbols": ["detect_artifact_type"]},
    {"id": "SEM_16", "category": "semantic", "query": "How does the knowledge graph represent external unresolved third-party library calls without cluttering internal symbol tables in graph_store.py?", "expected_files": ["src/graph_store.py"], "expected_symbols": ["add_call_edge", "add_call_edges_batch"]},
    {"id": "SEM_17", "category": "semantic", "query": "How are JSON prompt traces and query latency metrics logged to disk in logging_utils.py?", "expected_files": ["src/logging_utils.py", "src/pipeline.py"], "expected_symbols": ["append_jsonl"]},
    {"id": "SEM_18", "category": "semantic", "query": "How are type annotations on local variables extracted to resolve polymorphic method invocations in parsing.py?", "expected_files": ["src/parsing.py"], "expected_symbols": ["extract_local_type_map"]},
    {"id": "SEM_19", "category": "semantic", "query": "How does the generation prompt instruct the LLM to format citations and structured evidence in generate.py?", "expected_files": ["src/generation/generate.py"], "expected_symbols": ["generate", "GENERATION_SYSTEM_PROMPT"]},
    {"id": "SEM_20", "category": "semantic", "query": "How does the pipeline gracefully degrade when the Neo4j graph database is unreachable in pipeline.py?", "expected_files": ["src/pipeline.py", "src/graph_store.py"], "expected_symbols": ["is_available", "Pipeline.ask"]},
    {"id": "SEM_21", "category": "semantic", "query": "How are Python decorators extracted from AST nodes and associated with function definitions in parsing.py?", "expected_files": ["src/parsing.py"], "expected_symbols": ["_extract_decorators", "extract_functions_and_classes"]},
    {"id": "SEM_22", "category": "semantic", "query": "What heuristic routing rules apply when an LLM router is disabled or returns an invalid distribution in router.py?", "expected_files": ["src/retrieval/router.py"], "expected_symbols": ["heuristic_weights", "route_query"]},
    {"id": "SEM_23", "category": "semantic", "query": "How does context assembly prevent truncation of individual function chunks while fitting within the token budget in context_assembler.py?", "expected_files": ["src/retrieval/context_assembler.py"], "expected_symbols": ["assemble_context"]},
    {"id": "SEM_24", "category": "semantic", "query": "How are deterministic chunk identifiers computed from file paths and line ranges in chunker.py?", "expected_files": ["src/chunker.py"], "expected_symbols": ["_make_chunk_id"]},
    {"id": "SEM_25", "category": "semantic", "query": "How does the symbol table perform tail matching for sub-qualified queries like Class.method in symbol_table.py?", "expected_files": ["src/symbol_table.py"], "expected_symbols": ["SymbolTable.resolve"]},
    {"id": "SEM_26", "category": "semantic", "query": "How does Qdrant handle payload filtering by file path when deleting or querying code chunks in vector_store.py?", "expected_files": ["src/vector_store.py"], "expected_symbols": ["search", "delete_by_file"]},
    {"id": "SEM_27", "category": "semantic", "query": "How are base classes extracted from tree-sitter class definition nodes in parsing.py?", "expected_files": ["src/parsing.py"], "expected_symbols": ["_extract_base_classes"]},
    {"id": "SEM_28", "category": "semantic", "query": "How does JinaLocalEmbedder verify PyTorch CUDA availability and allocate GPU memory in embedders.py?", "expected_files": ["src/embedders.py"], "expected_symbols": ["JinaLocalEmbedder._load_model"]},
    {"id": "SEM_29", "category": "semantic", "query": "How are test chunks deprioritized relative to production source code during context assembly in context_assembler.py?", "expected_files": ["src/retrieval/context_assembler.py"], "expected_symbols": ["assemble_context"]},
    {"id": "SEM_30", "category": "semantic", "query": "How are docstrings cleaned and triple quotes stripped from syntax tree string literals in parsing.py?", "expected_files": ["src/parsing.py"], "expected_symbols": ["_extract_docstring"]},
    {"id": "SEM_31", "category": "semantic", "query": "How are function signatures extracted including typed parameters and return type annotations in parsing.py?", "expected_files": ["src/parsing.py"], "expected_symbols": ["_extract_signature"]},
    {"id": "SEM_32", "category": "semantic", "query": "How does discover_files prune virtual environment and cache directories using os.walk in ingest.py?", "expected_files": ["src/ingest.py"], "expected_symbols": ["discover_files"]},
    {"id": "SEM_33", "category": "semantic", "query": "How are AST call sites mapped to caller chunks using line number interval overlap in ingest.py?", "expected_files": ["src/ingest.py"], "expected_symbols": ["_find_caller_chunk"]},
    {"id": "SEM_34", "category": "semantic", "query": "How does reciprocal rank fusion break ties and score candidates from multiple searchers in fusion.py?", "expected_files": ["src/retrieval/fusion.py"], "expected_symbols": ["reciprocal_rank_fusion"]},
    {"id": "SEM_35", "category": "semantic", "query": "How are configuration sections extracted from nested YAML mappings in chunker.py?", "expected_files": ["src/chunker.py"], "expected_symbols": ["config_to_chunks"]},
    {"id": "SEM_36", "category": "semantic", "query": "What logging format and handlers are used for timestamped console log messages in logging_utils.py?", "expected_files": ["src/logging_utils.py"], "expected_symbols": ["setup_logging"]},
    {"id": "SEM_37", "category": "semantic", "query": "How are relationship confidence filters applied in Cypher queries in graph_store.py?", "expected_files": ["src/graph_store.py"], "expected_symbols": ["get_callers", "get_callees"]},
    {"id": "SEM_38", "category": "semantic", "query": "How are from-import statements distinguished from module import statements in tree-sitter AST in parsing.py?", "expected_files": ["src/parsing.py"], "expected_symbols": ["extract_imports"]},
    {"id": "SEM_39", "category": "semantic", "query": "How does build_symbol_table load cached chunks from chunks_cache.json to avoid re-parsing on startup in ingest.py?", "expected_files": ["src/ingest.py"], "expected_symbols": ["build_symbol_table", "ingest_repo"]},
    {"id": "SEM_40", "category": "semantic", "query": "How does the pipeline handle token budget overflow when retrieved context exceeds max_context_tokens in context_assembler.py?", "expected_files": ["src/retrieval/context_assembler.py"], "expected_symbols": ["assemble_context"]},

    # ------------------------------------------------------------------------
    # CATEGORY 4: Deceptive Out-Of-Distribution Negatives (40 queries)
    # Closely related Code-RAG / AST / Graph / Vector concepts NOT in this repo.
    # Should be rejected with no false positive hallucinated chunks.
    # ------------------------------------------------------------------------
    {"id": "NEG_01", "category": "negative", "query": "Where is the LanceDB or Pinecone vector store backend adapter configured?", "expected_files": [], "expected_symbols": []},
    {"id": "NEG_02", "category": "negative", "query": "How does the tree-sitter parser handle incremental syntax tree re-parsing using ts_parser_parse_string_encoding diff edits?", "expected_files": [], "expected_symbols": []},
    {"id": "NEG_03", "category": "negative", "query": "Where is the BM25Okapi inverted index from the rank_bm25 package instantiated?", "expected_files": [], "expected_symbols": []},
    {"id": "NEG_04", "category": "negative", "query": "How is the graph database clustered across Neo4j Causal Cluster core members with routing drivers?", "expected_files": [], "expected_symbols": []},
    {"id": "NEG_05", "category": "negative", "query": "Where is the token streaming response handler using Server-Sent Events (SSE) or WebSockets implemented in the pipeline?", "expected_files": [], "expected_symbols": []},
    {"id": "NEG_06", "category": "negative", "query": "How does the chunker parse and extract code cells and markdown outputs from Jupyter Notebook .ipynb files?", "expected_files": [], "expected_symbols": []},
    {"id": "NEG_07", "category": "negative", "query": "Where is the ONNX Runtime model quantization script for the BGE cross-encoder reranker?", "expected_files": [], "expected_symbols": []},
    {"id": "NEG_08", "category": "negative", "query": "How does the citation validator calculate BLEU or ROUGE n-gram overlap between generated claims and retrieved chunks?", "expected_files": [], "expected_symbols": []},
    {"id": "NEG_09", "category": "negative", "query": "Where is the Cypher APOC path expansion procedure apoc.path.expandConfig called in GraphStore?", "expected_files": [], "expected_symbols": []},
    {"id": "NEG_10", "category": "negative", "query": "Where is the multi-GPU PyTorch DistributedDataParallel (DDP) worker configured for Jina embedder?", "expected_files": [], "expected_symbols": []},
    {"id": "NEG_11", "category": "negative", "query": "Where is the ChromaDB ephemeral client adapter initialized for unit testing?", "expected_files": [], "expected_symbols": []},
    {"id": "NEG_12", "category": "negative", "query": "How does the system extract Rust ASTs using tree-sitter-rust for Cargo projects?", "expected_files": [], "expected_symbols": []},
    {"id": "NEG_13", "category": "negative", "query": "Where is the Milvus vector store client gRPC connection pool configured?", "expected_files": [], "expected_symbols": []},
    {"id": "NEG_14", "category": "negative", "query": "Where is Redis configured to cache intermediate Qdrant embedding vectors with TTL expiration?", "expected_files": [], "expected_symbols": []},
    {"id": "NEG_15", "category": "negative", "query": "Show the FastAPI REST API route decorator for the /api/v1/search endpoint.", "expected_files": [], "expected_symbols": []},
    {"id": "NEG_16", "category": "negative", "query": "How does the pipeline support OpenAI text-embedding-3-large embedding models?", "expected_files": [], "expected_symbols": []},
    {"id": "NEG_17", "category": "negative", "query": "Where is the Celery worker task that runs nightly repository re-indexing in the background?", "expected_files": [], "expected_symbols": []},
    {"id": "NEG_18", "category": "negative", "query": "How does the tree-sitter grammar parse TypeScript interface declarations and generic types?", "expected_files": [], "expected_symbols": []},
    {"id": "NEG_19", "category": "negative", "query": "Where is the Prometheus metrics scrape endpoint configured in src/logging_utils.py?", "expected_files": [], "expected_symbols": []},
    {"id": "NEG_20", "category": "negative", "query": "How does the system compute HyDE (Hypothetical Document Embeddings) to expand search queries?", "expected_files": [], "expected_symbols": []},
    {"id": "NEG_21", "category": "negative", "query": "Where is the FAISS IndexIVFFlat vector index fallback implemented?", "expected_files": [], "expected_symbols": []},
    {"id": "NEG_22", "category": "negative", "query": "Show the Apache Airflow DAG defined for orchestrating code embedding and graph ingestion.", "expected_files": [], "expected_symbols": []},
    {"id": "NEG_23", "category": "negative", "query": "Where is the OpenTelemetry distributed tracing span exporter initialized?", "expected_files": [], "expected_symbols": []},
    {"id": "NEG_24", "category": "negative", "query": "Where is the SQLite disk caching layer configured for storing Qdrant vector payload blobs?", "expected_files": [], "expected_symbols": []},
    {"id": "NEG_25", "category": "negative", "query": "How does the system calculate semantic code clone detection using AST tree edit distance (TED)?", "expected_files": [], "expected_symbols": []},
    {"id": "NEG_26", "category": "negative", "query": "Where is the GraphQL mutation schema defined for querying symbols and call graphs?", "expected_files": [], "expected_symbols": []},
    {"id": "NEG_27", "category": "negative", "query": "How are Java class files decompiled using CFR bytecode disassembler before AST extraction?", "expected_files": [], "expected_symbols": []},
    {"id": "NEG_28", "category": "negative", "query": "Where is the vLLM PagedAttention engine initialized for local generation serving?", "expected_files": [], "expected_symbols": []},
    {"id": "NEG_29", "category": "negative", "query": "How does the system prune dead code using static control-flow graph reachability analysis?", "expected_files": [], "expected_symbols": []},
    {"id": "NEG_30", "category": "negative", "query": "Where is the Docker Compose service definition for a three-node Elasticsearch cluster?", "expected_files": [], "expected_symbols": []},
    {"id": "NEG_31", "category": "negative", "query": "How are WebAssembly Wasm modules parsed and indexed into vector embeddings?", "expected_files": [], "expected_symbols": []},
    {"id": "NEG_32", "category": "negative", "query": "Where is the Ray cluster actor pool configured for distributed embedding inference?", "expected_files": [], "expected_symbols": []},
    {"id": "NEG_33", "category": "negative", "query": "Where is the Cassandra CQL keyspace defined for chunk metadata persistence?", "expected_files": [], "expected_symbols": []},
    {"id": "NEG_34", "category": "negative", "query": "Show the HuggingFace TGI text-generation-inference Docker container configuration.", "expected_files": [], "expected_symbols": []},
    {"id": "NEG_35", "category": "negative", "query": "Where is the Memcached client connection configured for query caching?", "expected_files": [], "expected_symbols": []},
    {"id": "NEG_36", "category": "negative", "query": "How does the system perform dynamic symbol resolution using Python sys.settrace hooks?", "expected_files": [], "expected_symbols": []},
    {"id": "NEG_37", "category": "negative", "query": "Where is the Kafka consumer topic listener for real-time git commit webhook events?", "expected_files": [], "expected_symbols": []},
    {"id": "NEG_38", "category": "negative", "query": "How are C++ template specializations resolved in the tree-sitter AST parser?", "expected_files": [], "expected_symbols": []},
    {"id": "NEG_39", "category": "negative", "query": "Where is the DuckDB in-memory analytical query engine used for chunk statistics?", "expected_files": [], "expected_symbols": []},
    {"id": "NEG_40", "category": "negative", "query": "How does the system implement SPLADE sparse vector expansion for code keywords?", "expected_files": [], "expected_symbols": []},

    # ------------------------------------------------------------------------
    # CATEGORY 5: Pragmatic Adversarial Edge Cases & Boundaries (40 queries)
    # ------------------------------------------------------------------------
    {"id": "EDGE_01", "category": "edge_case", "query": "How does dirs[:] = [d for d in dirs if d not in PRUNED_DIRS] prevent walking into virtual environments in discover_files in src/ingest.py?", "expected_files": ["src/ingest.py"], "expected_symbols": ["discover_files"]},
    {"id": "EDGE_02", "category": "edge_case", "query": "What happens when pick_best_guess encounters multiple candidates with the exact same confidence score in src/symbol_table.py?", "expected_files": ["src/symbol_table.py"], "expected_symbols": ["pick_best_guess"]},
    {"id": "EDGE_03", "category": "edge_case", "query": "Where does GraphStore.add_call_edges_batch use MERGE on caller and callee nodes while setting r.confidence in src/graph_store.py?", "expected_files": ["src/graph_store.py"], "expected_symbols": ["add_call_edges_batch"]},
    {"id": "EDGE_04", "category": "edge_case", "query": "How does build_symbol_table handle loading from ./data/chunks_cache.json when the cache file is valid vs corrupt in src/ingest.py?", "expected_files": ["src/ingest.py"], "expected_symbols": ["build_symbol_table"]},
    {"id": "EDGE_05", "category": "edge_case", "query": "Show me how src/embedders.py checks torch.cuda.is_available() before selecting 'cuda' or 'cpu'.", "expected_files": ["src/embedders.py"], "expected_symbols": ["JinaLocalEmbedder"]},
    {"id": "EDGE_06", "category": "edge_case", "query": "What is the behavior of SymbolTable.resolve when given a sub-qualified symbol like GraphStore.setup_schema in src/symbol_table.py?", "expected_files": ["src/symbol_table.py"], "expected_symbols": ["SymbolTable.resolve"]},
    {"id": "EDGE_07", "category": "edge_case", "query": "How does validate_citations extract bracketed citations and resolve tail matches in src/generation/citation_validator.py?", "expected_files": ["src/generation/citation_validator.py"], "expected_symbols": ["validate_citations"]},
    {"id": "EDGE_08", "category": "edge_case", "query": "What happens in Pipeline.ask if the cross-encoder reranker returns an empty list or raises an exception?", "expected_files": ["src/pipeline.py"], "expected_symbols": ["Pipeline.ask"]},
    {"id": "EDGE_09", "category": "edge_case", "query": "Where does context_assembler.py sort chunks by rerank_score and apply the token soft ceiling?", "expected_files": ["src/retrieval/context_assembler.py"], "expected_symbols": ["assemble_context"]},
    {"id": "EDGE_10", "category": "edge_case", "query": "How does extract_variable_usages in src/parsing.py detect both assignments and augmented assignments (+=, -=)?", "expected_files": ["src/parsing.py"], "expected_symbols": ["extract_variable_usages"]},
    {"id": "EDGE_11", "category": "edge_case", "query": "src/retrieval/fusion.py::reciprocal_rank_fusion", "expected_files": ["src/retrieval/fusion.py"], "expected_symbols": ["reciprocal_rank_fusion"]},
    {"id": "EDGE_12", "category": "edge_case", "query": "Find where confidence is passed from resolve_call into CallEdge in src/ingest.py.", "expected_files": ["src/ingest.py"], "expected_symbols": ["resolve_call", "CallEdge"]},
    {"id": "EDGE_13", "category": "edge_case", "query": "How does extract_functions_and_classes handle nested helper functions defined inside other methods in src/parsing.py?", "expected_files": ["src/parsing.py"], "expected_symbols": ["extract_functions_and_classes"]},
    {"id": "EDGE_14", "category": "edge_case", "query": "What does VectorStore.search do when Qdrant returns a score below the similarity threshold in src/vector_store.py?", "expected_files": ["src/vector_store.py"], "expected_symbols": ["search"]},
    {"id": "EDGE_15", "category": "edge_case", "query": "Where is the Ollama client timeout configured to 300 seconds to prevent read timeouts on large models in src/llm.py?", "expected_files": ["src/llm.py"], "expected_symbols": ["OllamaClient"]},
    {"id": "EDGE_16", "category": "edge_case", "query": "Explain the difference between GraphStore.get_callers and GraphStore.get_blast_radius in src/graph_store.py.", "expected_files": ["src/graph_store.py"], "expected_symbols": ["get_callers", "get_blast_radius"]},
    {"id": "EDGE_17", "category": "edge_case", "query": "What happens when extract_candidates is called with a query containing no known symbols or file paths in src/retrieval/candidate_extraction.py?", "expected_files": ["src/retrieval/candidate_extraction.py"], "expected_symbols": ["extract_candidates"]},
    {"id": "EDGE_18", "category": "edge_case", "query": "How does SymbolTable register class methods under both Class.method and method in src/symbol_table.py?", "expected_files": ["src/symbol_table.py"], "expected_symbols": ["SymbolTable"]},
    {"id": "EDGE_19", "category": "edge_case", "query": "Where does Pipeline catch exceptions during retrieval channel execution in src/pipeline.py?", "expected_files": ["src/pipeline.py"], "expected_symbols": ["Pipeline.ask"]},
    {"id": "EDGE_20", "category": "edge_case", "query": "How does route_query fall back to heuristic weights when router_llm is None or disabled in src/retrieval/router.py?", "expected_files": ["src/retrieval/router.py"], "expected_symbols": ["route_query", "heuristic_weights"]},
    {"id": "EDGE_21", "category": "edge_case", "query": "Cómo funciona la búsqueda semántica y vectorial en src/retrieval/semantic.py?", "expected_files": ["src/retrieval/semantic.py"], "expected_symbols": ["semantic_search"]},
    {"id": "EDGE_22", "category": "edge_case", "query": "AST解析与符号表提取如何实现？见 src/parsing.py", "expected_files": ["src/parsing.py"], "expected_symbols": ["parse_file"]},
    {"id": "EDGE_23", "category": "edge_case", "query": "MATCH (n) DETACH DELETE n; // DROP ALL TABLES;", "expected_files": [], "expected_symbols": []},
    {"id": "EDGE_24", "category": "edge_case", "query": "SELECT * FROM chunks WHERE id = '1' OR '1'='1' --", "expected_files": [], "expected_symbols": []},
    {"id": "EDGE_25", "category": "edge_case", "query": "<script>alert('xss')</script> in src/pipeline.py", "expected_files": ["src/pipeline.py"], "expected_symbols": ["Pipeline"]},
    {"id": "EDGE_26", "category": "edge_case", "query": "{{ 7 * 7 }} ${7*7} in config.yaml", "expected_files": ["config.yaml"], "expected_symbols": []},
    {"id": "EDGE_27", "category": "edge_case", "query": "Where is non_existent_symbol_12345_xyz located?", "expected_files": [], "expected_symbols": []},
    {"id": "EDGE_28", "category": "edge_case", "query": "../../../etc/passwd traversal attempt", "expected_files": [], "expected_symbols": []},
    {"id": "EDGE_29", "category": "edge_case", "query": "C:\\Windows\\System32\\cmd.exe path check", "expected_files": [], "expected_symbols": []},
    {"id": "EDGE_30", "category": "edge_case", "query": "def foo(x: int = 1) -> None: pass", "expected_files": [], "expected_symbols": []},
    {"id": "EDGE_31", "category": "edge_case", "query": "src/graph_store.py:GraphStore.setup_schema", "expected_files": ["src/graph_store.py"], "expected_symbols": ["setup_schema"]},
    {"id": "EDGE_32", "category": "edge_case", "query": "config.yaml retrieval.reranker.model_name and top_k", "expected_files": ["config.yaml"], "expected_symbols": []},
    {"id": "EDGE_33", "category": "edge_case", "query": ".env.example NEO4J_URI and QDRANT_PATH", "expected_files": [".env.example"], "expected_symbols": []},
    {"id": "EDGE_34", "category": "edge_case", "query": "What are the requirements in requirements.txt for neo4j, qdrant-client, and tree-sitter?", "expected_files": ["requirements.txt"], "expected_symbols": []},
    {"id": "EDGE_35", "category": "edge_case", "query": "How does README.md describe the architecture and quick start steps?", "expected_files": ["README.md"], "expected_symbols": []},
    {"id": "EDGE_36", "category": "edge_case", "query": "What tests are defined in tests/test_e2e_stress.py for checking Neo4j and Qdrant QPS?", "expected_files": ["tests/test_e2e_stress.py"], "expected_symbols": []},
    {"id": "EDGE_37", "category": "edge_case", "query": "How does chunker.py handle empty files with 0 bytes?", "expected_files": ["src/chunker.py"], "expected_symbols": ["extract_chunks"]},
    {"id": "EDGE_38", "category": "edge_case", "query": "What happens in SymbolTable.register when registering duplicate symbols across different files in src/symbol_table.py?", "expected_files": ["src/symbol_table.py"], "expected_symbols": ["SymbolTable"]},
    {"id": "EDGE_39", "category": "edge_case", "query": "How does GraphStore handle neo4j.exceptions.ServiceUnavailable when Neo4j is offline in src/graph_store.py?", "expected_files": ["src/graph_store.py"], "expected_symbols": ["is_available", "_run"]},
    {"id": "EDGE_40", "category": "edge_case", "query": "Explain how the entire question answering flow handles multi-threading or concurrent queries in src/pipeline.py.", "expected_files": ["src/pipeline.py"], "expected_symbols": ["Pipeline.ask"]},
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
        # 1. Candidate extraction
        candidates = extract_candidates(query, pipeline.symbol_table, pipeline.symbol_table.file_index)
        
        # 2. Route query
        plan = route_query(query, candidates, pipeline.cfg, router_llm=None)

        # 3. Retrieval channels
        raw_results = []
        if plan.should_run("lexical", pipeline.cfg) and candidates.symbol_hits:
            raw_results.append(lexical_search(candidates.symbol_hits, pipeline.symbol_table, query=query))
        if plan.should_run("semantic", pipeline.cfg) and query.strip():
            raw_results.append(semantic_search(query, pipeline.embedder, pipeline.vector_store, pipeline.symbol_table, top_k=30))
        if plan.should_run("structural", pipeline.cfg) and pipeline.graph_store.is_available():
            raw_results.append(structural_search(plan.weights.target_symbol, plan.weights.structural_direction, pipeline.graph_store, pipeline.symbol_table))

        # 4. RRF Fusion
        fused = reciprocal_rank_fusion(raw_results, k=pipeline.cfg.retrieval.fusion.rrf_k) if raw_results else []

        # 5. BGE Reranker
        if query.strip():
            reranked = rerank(query, fused, pipeline.cfg.retrieval.reranker)
        else:
            reranked = fused[:25]

        # 6. Context Assembler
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

    # Rejection logic for negative or ungrounded queries
    if cat == "negative" or (cat == "edge_case" and not expected_files and not expected_symbols):
        top_score = scores[0] if scores else 0.0
        # Correctly rejected if no chunks retrieved or confidence score below threshold
        is_rejection = len(retrieved_chunks) == 0 or top_score < 0.5
        metrics.is_correct_rejection = is_rejection
        return metrics

    # Positive query evaluation: precision requires true ground truth match
    relevances = []
    first_hit_rank = None
    for rank, c in enumerate(retrieved_chunks, 1):
        is_rel = False
        file_match = any(exp.lower() in c.file_path.lower() for exp in expected_files) if expected_files else False
        
        sym_match = False
        if expected_symbols:
            for exp in expected_symbols:
                if exp == c.name or exp in c.qualified_name:
                    sym_match = True
                    break
                # Check definition inside chunk text
                if f"def {exp}" in c.text or f"class {exp}" in c.text or f"{exp} = " in c.text or f": {exp}" in c.text:
                    sym_match = True
                    break

        if expected_files and expected_symbols:
            is_rel = file_match and sym_match
        elif expected_files:
            is_rel = file_match
        elif expected_symbols:
            is_rel = sym_match

        if is_rel:
            if first_hit_rank is None:
                first_hit_rank = rank
        relevances.append(1 if is_rel else 0)

    rel_padded = relevances + [0] * max(0, 10 - len(relevances))

    if first_hit_rank is not None:
        metrics.is_hit_at_1 = first_hit_rank <= 1
        metrics.is_hit_at_3 = first_hit_rank <= 3
        metrics.is_hit_at_5 = first_hit_rank <= 5
        metrics.is_hit_at_10 = first_hit_rank <= 10
        metrics.reciprocal_rank = 1.0 / first_hit_rank

    metrics.precision_at_1 = sum(rel_padded[:1]) / 1.0
    metrics.precision_at_5 = sum(rel_padded[:5]) / 5.0

    hit_count = 0
    prec_sum = 0.0
    for r, rel in enumerate(relevances, 1):
        if rel == 1:
            hit_count += 1
            prec_sum += hit_count / r
    metrics.average_precision = prec_sum / hit_count if hit_count > 0 else 0.0

    dcg_5 = compute_dcg(rel_padded, 5)
    idcg_5 = compute_dcg(sorted(rel_padded[:5], reverse=True), 5)
    metrics.ndcg_at_5 = dcg_5 / idcg_5 if idcg_5 > 0 else 0.0

    dcg_10 = compute_dcg(rel_padded, 10)
    idcg_10 = compute_dcg(sorted(rel_padded[:10], reverse=True), 10)
    metrics.ndcg_at_10 = dcg_10 / idcg_10 if idcg_10 > 0 else 0.0

    return metrics


# ============================================================================
# MAIN BENCHMARK RUNNER
# ============================================================================

def main():
    cfg = load_config("config.yaml")
    setup_logging("WARNING")

    print("=" * 88)
    print("      200-QUERY CODE-RAG RETRIEVAL SYSTEM EVALUATION & STRESS BENCHMARK      ")
    print("=" * 88)

    print("\n[Step 1/3] Loading Symbol Table and Cached Chunks...")
    t_start = time.perf_counter()
    sym_table, chunks = build_symbol_table(repo_path=".", cfg=cfg)
    print(f"-> Symbol Table loaded in {time.perf_counter() - t_start:.3f}s: {len(sym_table.simple_names)} symbols, {len(sym_table.file_index)} files.")

    print("\n[Step 2/3] Initializing Full Retrieval Pipeline...")
    t_pipe = time.perf_counter()
    pipeline = Pipeline(cfg=cfg, symbol_table=sym_table)
    print(f"-> Pipeline ready in {time.perf_counter() - t_pipe:.3f}s (Neo4j: {pipeline.graph_store.is_available()}, Qdrant: True)")

    print(f"\n[Step 3/3] Executing 200 Rigorous Queries across 5 Categories...")
    print("-" * 88)

    results: list[QueryResultMetrics] = []
    cat_counts: dict[str, int] = {}

    for idx, q_item in enumerate(DATASET_200, 1):
        metrics = evaluate_query(q_item, pipeline)
        results.append(metrics)
        cat = q_item["category"]
        cat_counts[cat] = cat_counts.get(cat, 0) + 1

        # Status indicator
        status = "[ERR]" if metrics.error else ("[REJ-OK]" if metrics.is_correct_rejection else (f"[HIT@{int(1.0/metrics.reciprocal_rank)}]" if metrics.reciprocal_rank > 0 else "[MISS]"))
        if idx % 10 == 0 or idx == 1 or idx == len(DATASET_200):
            print(f"  Query {idx:3d}/200 | {q_item['id']:7s} | {cat:10s} | {metrics.latency_ms:6.1f}ms | {status:8s} | {q_item['query'][:52]}...")

    pipeline.close()

    # ========================================================================
    # METRICS AGGREGATION & REPORTING
    # ========================================================================
    print("\n" + "=" * 88)
    print("                         OVERALL RETRIEVAL METRICS                        ")
    print("=" * 88)

    # Split positive vs negative
    pos_results = [r for r in results if r.category in ("lexical", "structural", "semantic") or (r.category == "edge_case" and not r.is_correct_rejection and r.reciprocal_rank > 0 or (r.category == "edge_case" and (r.is_hit_at_10 or r.precision_at_5 > 0)))]
    neg_results = [r for r in results if r.category == "negative" or (r.category == "edge_case" and r.is_correct_rejection)]

    # Latency numbers
    all_latencies = [r.latency_ms for r in results]
    mean_lat = statistics.mean(all_latencies)
    median_lat = statistics.median(all_latencies)
    p90_lat = statistics.quantiles(all_latencies, n=10)[8] if len(all_latencies) >= 10 else mean_lat
    p95_lat = statistics.quantiles(all_latencies, n=20)[18] if len(all_latencies) >= 20 else p90_lat
    p99_lat = statistics.quantiles(all_latencies, n=100)[98] if len(all_latencies) >= 100 else p95_lat

    # Retrieval accuracy on grounded queries
    grounded = [r for r in results if r.category != "negative" and not (r.category == "edge_case" and not any(q['id'] == r.qid and q['expected_files'] for q in DATASET_200))]
    total_grounded = len(grounded)
    hit_1 = sum(1 for r in grounded if r.is_hit_at_1) / total_grounded if total_grounded else 0.0
    hit_3 = sum(1 for r in grounded if r.is_hit_at_3) / total_grounded if total_grounded else 0.0
    hit_5 = sum(1 for r in grounded if r.is_hit_at_5) / total_grounded if total_grounded else 0.0
    hit_10 = sum(1 for r in grounded if r.is_hit_at_10) / total_grounded if total_grounded else 0.0
    mrr = sum(r.reciprocal_rank for r in grounded) / total_grounded if total_grounded else 0.0
    p_1 = sum(r.precision_at_1 for r in grounded) / total_grounded if total_grounded else 0.0
    p_5 = sum(r.precision_at_5 for r in grounded) / total_grounded if total_grounded else 0.0
    map_score = sum(r.average_precision for r in grounded) / total_grounded if total_grounded else 0.0
    ndcg_5 = sum(r.ndcg_at_5 for r in grounded) / total_grounded if total_grounded else 0.0
    ndcg_10 = sum(r.ndcg_at_10 for r in grounded) / total_grounded if total_grounded else 0.0

    # Negative / OOD Rejection Rate
    total_negs = sum(1 for r in results if r.category == "negative")
    correct_rejections = sum(1 for r in results if r.category == "negative" and r.is_correct_rejection)
    rej_rate = correct_rejections / total_negs if total_negs else 0.0

    errors = sum(1 for r in results if r.error is not None)

    print(f"Total Evaluated Queries: {len(results)}")
    print(f"  - Grounded / Positive Targets:  {total_grounded}")
    print(f"  - Out-of-Distribution Negatives: {total_negs}")
    print(f"  - Total Crashes / Pipeline Exceptions: {errors} ({errors/len(results)*100:.1f}%)")
    print("-" * 88)
    print("INFORMATION RETRIEVAL (IR) ACCURACY:")
    print(f"  * Hit Rate @ 1  (Top-1 Accuracy):  {hit_1*100:6.2f}%")
    print(f"  * Hit Rate @ 3:                   {hit_3*100:6.2f}%")
    print(f"  * Hit Rate @ 5:                   {hit_5*100:6.2f}%")
    print(f"  * Hit Rate @ 10:                  {hit_10*100:6.2f}%")
    print(f"  * Mean Reciprocal Rank (MRR):     {mrr:6.4f}")
    print(f"  * Precision @ 1:                  {p_1:6.4f}")
    print(f"  * Precision @ 5:                  {p_5:6.4f}")
    print(f"  * Mean Average Precision (MAP):   {map_score:6.4f}")
    print(f"  * NDCG @ 5:                       {ndcg_5:6.4f}")
    print(f"  * NDCG @ 10:                      {ndcg_10:6.4f}")
    print(f"  * True Negative Rejection Rate:   {rej_rate*100:6.2f}% ({correct_rejections}/{total_negs})")
    print("-" * 88)
    print("LATENCY DISTRIBUTION (End-to-End Retrieval + Reranking):")
    print(f"  * Mean Latency:                   {mean_lat:6.2f} ms")
    print(f"  * Median (P50):                   {median_lat:6.2f} ms")
    print(f"  * P90 Latency:                    {p90_lat:6.2f} ms")
    print(f"  * P95 Latency:                    {p95_lat:6.2f} ms")
    print(f"  * P99 Latency:                    {p99_lat:6.2f} ms")
    print(f"  * Min / Max Latency:              {min(all_latencies):.2f} ms / {max(all_latencies):.2f} ms")

    # ========================================================================
    # CATEGORY BREAKDOWN TABLE
    # ========================================================================
    print("\n" + "=" * 88)
    print(f"{'CATEGORY':<14} | {'COUNT':<5} | {'HIT@1':<7} | {'HIT@5':<7} | {'HIT@10':<7} | {'MRR':<7} | {'REJ-RATE':<8} | {'LATENCY (ms)':<10}")
    print("-" * 88)

    for cat in ["lexical", "structural", "semantic", "negative", "edge_case"]:
        cat_res = [r for r in results if r.category == cat]
        n = len(cat_res)
        if n == 0:
            continue
        c_mean_lat = statistics.mean([r.latency_ms for r in cat_res])
        if cat == "negative":
            rej = sum(1 for r in cat_res if r.is_correct_rejection) / n
            print(f"{cat:<14} | {n:<5} | {'N/A':<7} | {'N/A':<7} | {'N/A':<7} | {'N/A':<7} | {rej*100:6.1f}%  | {c_mean_lat:8.1f}")
        else:
            c_h1 = sum(1 for r in cat_res if r.is_hit_at_1) / n
            c_h5 = sum(1 for r in cat_res if r.is_hit_at_5) / n
            c_h10 = sum(1 for r in cat_res if r.is_hit_at_10) / n
            c_mrr = sum(r.reciprocal_rank for r in cat_res) / n
            c_rej = sum(1 for r in cat_res if r.is_correct_rejection) / n if cat == "edge_case" else 0.0
            rej_str = f"{c_rej*100:5.1f}%" if cat == "edge_case" else "N/A"
            print(f"{cat:<14} | {n:<5} | {c_h1*100:5.1f}% | {c_h5*100:5.1f}% | {c_h10*100:5.1f}% | {c_mrr:6.3f} | {rej_str:<8} | {c_mean_lat:8.1f}")

    print("=" * 88)

    # Save detailed JSON results
    output_path = Path("eval/benchmark_200_results.json")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    summary_data = {
        "timestamp": time.time(),
        "summary": {
            "total_queries": len(results),
            "grounded_queries": total_grounded,
            "negative_queries": total_negs,
            "pipeline_errors": errors,
            "hit_at_1": hit_1,
            "hit_at_3": hit_3,
            "hit_at_5": hit_5,
            "hit_at_10": hit_10,
            "mrr": mrr,
            "precision_at_1": p_1,
            "precision_at_5": p_5,
            "map": map_score,
            "ndcg_at_5": ndcg_5,
            "ndcg_at_10": ndcg_10,
            "rejection_rate": rej_rate,
            "mean_latency_ms": mean_lat,
            "median_latency_ms": median_lat,
            "p90_latency_ms": p90_lat,
            "p95_latency_ms": p95_lat,
            "p99_latency_ms": p99_lat,
        },
        "query_results": [
            {
                "qid": r.qid,
                "category": r.category,
                "query": r.query,
                "hit_at_1": r.is_hit_at_1,
                "hit_at_5": r.is_hit_at_5,
                "hit_at_10": r.is_hit_at_10,
                "mrr": r.reciprocal_rank,
                "precision_at_5": r.precision_at_5,
                "ndcg_at_5": r.ndcg_at_5,
                "correct_rejection": r.is_correct_rejection,
                "latency_ms": r.latency_ms,
                "error": r.error,
                "retrieved_files": r.retrieved_files[:5],
                "retrieved_symbols": r.retrieved_symbols[:5],
            }
            for r in results
        ]
    }
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(summary_data, f, indent=2)

    print(f"\n[Saved] Detailed evaluation log exported to: {output_path.resolve()}\n")


if __name__ == "__main__":
    main()
