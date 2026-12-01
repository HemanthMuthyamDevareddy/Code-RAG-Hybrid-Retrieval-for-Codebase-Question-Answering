<p align="center">
  <h1 align="center">🔍 Code-RAG: Hybrid Retrieval for Codebase Question Answering</h1>
  <p align="center">
    <em>AST-aware chunking, Neo4j call-graph traversal, and 4-point citation verification — 100% local by default</em>
  </p>
  <p align="center">
    <a href="#benchmark-results"><img alt="MRR" src="https://img.shields.io/badge/MRR-%3E_0.91-brightgreen?style=flat-square"/></a>
    <a href="#benchmark-results"><img alt="Hit@5" src="https://img.shields.io/badge/Hit%405-96--98%25-blue?style=flat-square"/></a>
    <a href="#benchmark-results"><img alt="OOD Rejection" src="https://img.shields.io/badge/OOD_Rejection-100%25-green?style=flat-square"/></a>
    <a href="#benchmark-results"><img alt="Citation Accuracy" src="https://img.shields.io/badge/Citation_Accuracy-100%25-brightgreen?style=flat-square"/></a>
    <a href="#testing--evaluation"><img alt="Tests" src="https://img.shields.io/badge/Tests-251_passed-blue?style=flat-square"/></a>
  </p>
</p>

---

A code-aware **Retrieval-Augmented Generation** system built for Python repositories, designed around three core goals:

1. **Respect syntax boundaries** — Tree-sitter AST parsing keeps functions, methods, signatures, decorators, and enclosing class context intact instead of slicing code mid-body.
2. **Reason over repository structure** — A two-pass ingestion pipeline resolves cross-file calls and variable flows into a Neo4j graph alongside dense vector embeddings in embedded Qdrant.
3. **Eliminate hallucinated citations** — Structured JSON generation paired with programmatic 4-point validation verifies every cited file, symbol, and line range against actually retrieved chunks.

The result: a local-first pipeline (Ollama + Qdrant + optional Neo4j) that achieves **> 0.91 MRR**, **96–98% Hit@5**, **100% OOD rejection**, and **100% citation verification accuracy** across 100- and 200-query benchmark suites.

---

## Table of Contents

- [Architecture](#architecture)
- [Ingestion & Query Pipeline](#ingestion--query-pipeline)
  - [Pass 1 — AST Definitions & Indexing](#pass-1--ast-definitions--indexing)
  - [Pass 2 — Cross-File Call & Data-Flow Resolution](#pass-2--cross-file-call--data-flow-resolution)
  - [Query-Time Routing & Tri-Channel Retrieval](#query-time-routing--tri-channel-retrieval)
- [Key Engineering Details](#key-engineering-details)
- [Benchmark Results](#benchmark-results)
- [Configuration & Providers](#configuration--providers)
- [Quickstart](#quickstart)
- [Testing & Evaluation](#testing--evaluation)
- [Repository Structure](#repository-structure)

---

## Architecture

```mermaid
%%{init: {'theme': 'base', 'flowchart': {'nodeSpacing': 35, 'rankSpacing': 45, 'padding': 18}, 'themeVariables': {'fontSize': '16px', 'primaryColor': '#f8fafc', 'primaryTextColor': '#0f172a', 'primaryBorderColor': '#475569', 'lineColor': '#475569'}}}%%
flowchart TD
    Q["1. Query + Candidate Extraction\nIdentifier tokenization (snake_case, camelCase, a.b) + file path detection"]
    R["2. Weighted Router\nqwen2.5-coder:1.5b (or heuristic) · Emits channel weights [0.0–1.0] & graph direction"]
    C1["3a. Lexical\n5-Level SymbolTable + Quoted Strings"]
    C2["3b. Semantic\nQdrant Cosine / ColBERT (top_k=30)"]
    C3["3c. Structural\nNeo4j 1–2 Hop Cypher Traversal"]
    F["4. RRF Fusion + Neural Reranker\nReciprocal Rank Fusion (k=60) ──▶ BAAI/bge-reranker-base (30 → 25)"]
    A["5. Hierarchy-Aware Context Assembly\nfile → class → function ordering · Hard token_budget=3000"]
    G["6. Structured LLM + 4-Point Citation Check\nJSON {answer, evidence} · file_ok · symbol_ok · lines_ok · retrieved_ok"]

    Q --> R
    R --> C1 & C2 & C3
    C1 & C2 & C3 --> F
    F --> A --> G

    style Q fill:#e0f2fe,stroke:#0284c7,stroke-width:2px,color:#0f172a
    style R fill:#fef3c7,stroke:#d97706,stroke-width:2px,color:#0f172a
    style C1 fill:#f1f5f9,stroke:#64748b,stroke-width:2px,color:#0f172a
    style C2 fill:#f1f5f9,stroke:#64748b,stroke-width:2px,color:#0f172a
    style C3 fill:#f1f5f9,stroke:#64748b,stroke-width:2px,color:#0f172a
    style F fill:#fce7f3,stroke:#db2777,stroke-width:2px,color:#0f172a
    style A fill:#ede9fe,stroke:#7c3aed,stroke-width:2px,color:#0f172a
    style G fill:#dcfce7,stroke:#16a34a,stroke-width:2px,color:#0f172a
```

| Layer | Default Implementation | Role |
|:--|:--|:--|
| **AST Parser** | `tree-sitter` + `tree-sitter-python` | Direct C-binding AST walk for functions, classes, methods, imports, variables, and call sites. |
| **Symbol Table** | In-memory 3-index dict | Maps `simple_names`, `qualified_names`, and `file_index` for confidence-tiered lexical lookup. |
| **Vector Store** | Embedded Qdrant (`./data/qdrant`) | Stores chunk embeddings (`jinaai/jina-embeddings-v2-base-code`, 768-dim) for semantic search. |
| **Graph DB** | Neo4j (`bolt://localhost:7687`) | Stores `CONTAINS`, `INHERITS`, `IMPORTS`, `CALLS`, `READS`, `WRITES` edges. Degrades gracefully if offline. |
| **Router & Generator** | Ollama (`qwen2.5-coder:1.5b` / `7b`) | Routes queries across channels and generates structured JSON `{answer, evidence}` locally. |
| **Reranker** | `BAAI/bge-reranker-base` | Optional local cross-encoder re-scoring top fused chunks before context assembly. |

---

## Ingestion & Query Pipeline

Indexing runs in **two passes** (`src/ingest.py`) because a call in `file_a.py` frequently targets a definition in `file_z.py`. Separating definition extraction from edge resolution ensures every cross-file call resolves against the complete repository symbol table.

### Pass 1 — AST Definitions & Indexing

> **Goal:** Parse all files, build intact code chunks, register every symbol, and populate vector + hierarchy stores.

| | |
|:--|:--|
| **Inputs** | Python source files (`.py`) and config files (`.yaml`, `.yml`, `.json`, `.toml`, `.ini`, `.env`) |
| **Outputs** | `CodeChunk` objects, 3-index `SymbolTable`, Qdrant vectors, Neo4j `CONTAINS` / `INHERITS` / `IMPORTS` edges |
| **Incremental mode** | `--incremental` hashes files with SHA-256 (`data/index_cache.json`) and re-indexes only new or modified files |

### Pass 2 — Cross-File Call & Data-Flow Resolution

> **Goal:** Resolve function calls and variable reads/writes across files against the complete `SymbolTable`.

| | |
|:--|:--|
| **Call resolution** | Uses local variable type maps (`extract_local_type_map`), exact qualified matches, and disambiguated simple names (`exact`, `inferred`, or `unresolved`) |
| **Graph edges** | Batched `UNWIND` writes (`500` items/batch) for `CALLS` (`resolution`, `confidence`, `line`), `READS`, and `WRITES` |
| **Node labels** | `File`, `Module`, `Class`, `Function`, `Method`, `Variable`, `ConfigFile`, `External` |

### Query-Time Routing & Tri-Channel Retrieval

> **Goal:** Select only the retrieval channels relevant to the query, fuse their rankings, and assemble clean prompt context.

| Channel | Trigger Condition | What It Retrieves |
|:--|:--|:--|
| **Lexical** | `enabled` & `weight >= 0.3` | Exact/ambiguous `SymbolTable` matches (`1.0` / `0.7`) and quoted-string hits (`0.9`). |
| **Semantic** | `enabled` & `weight >= 0.3` | Top-`k` (`30`) Qdrant matches using contextualized embeddings, optionally filtered by detected file path. |
| **Structural** | `enabled` & `weight >= 0.3` | Bounded 1–2 hop Neo4j traversals (`incoming`, `outgoing`, or `both`) for callers (`0.8`), callees (`0.7`), or variable flows (`0.85`). |

---

## Key Engineering Details

### 1. Soft-Ceiling AST Chunking & Artifact Weighting

Rather than enforcing fixed-size token windows, [`src/chunker.py`](src/chunker.py) applies a **512-token soft ceiling**: functions and methods always stay whole, while only oversized classes split into per-method chunks that retain parent class context. Every chunk carries an `artifact_type` weight (`source`: `1.0`, `test`: `0.6`, `config`: `0.4`, `docs`: `0.4`), and tests are excluded from prompt context by default (`include_tests: false`) unless needed.

### 2. 5-Level Symbol Resolution

To prevent high-frequency method names (`__init__`, `run`, `get`) from flooding lexical results, [`src/symbol_table.py`](src/symbol_table.py) resolves symbols in five confidence tiers:

| Level | Match Condition | Confidence | Behavior |
|:--:|:--|:--:|:--|
| 1 | Exact `qualified_name` or unique `.Class.method` suffix | `exact` | Returns the single matching chunk |
| 2 | Unique `simple_name` across the repository | `exact` | Returns the single matching chunk |
| 3 | `simple_name` with 2–3 candidates | `ambiguous` | Returns candidates; Pass-2 disambiguation scores `0.8` (same class), `0.6` (same file), `0.4` (other) |
| 4 | `simple_name` with 4+ candidates | `noisy` | Skipped in lexical lookup to avoid false positives |
| 5 | No match | `None` | Defers to semantic search |

### 3. Reciprocal Rank Fusion & Cross-Encoder Reranking

Active retrieval lists are combined without extra model calls using Reciprocal Rank Fusion ([`src/retrieval/fusion.py`](src/retrieval/fusion.py)):

$$\text{score}(d) = \sum_{r \in R} \frac{1}{k + \text{rank}_r(d) + 1}, \quad k = 60$$

When `retrieval.reranker.enabled` is `true`, a local cross-encoder (`BAAI/bge-reranker-base`) re-scores the top `30` fused candidates down to `25` before context assembly.

### 4. Hierarchy-Aware Context Assembly

[`src/retrieval/context_assembler.py`](src/retrieval/context_assembler.py) orders chunks cleanly so the LLM sees complete structural context: target symbol → class parent/siblings → direct graph neighbors → remaining source chunks (`file → class → function`) → tests (if enabled). It enforces `token_budget: 3000` by dropping whole chunks rather than truncating mid-function.

### 5. 4-Point Programmatic Citation Validation

[`src/generation/generate.py`](src/generation/generate.py) prompts the generator for strict JSON (`{answer, evidence: [{file, symbol, lines}]}`), falls back gracefully to raw text on parse errors, and instructs the model to emit `"Not found in the indexed codebase"` on out-of-distribution queries. Every citation is checked programmatically by [`src/generation/citation_validator.py`](src/generation/citation_validator.py):

- `file_ok` — cited file exists in the indexed repository
- `symbol_ok` — cited symbol exists in `SymbolTable`
- `lines_ok` — `[start, end]` falls inside the matched chunk's line boundaries
- `retrieved_ok` — cited chunk was actually present in the retrieved prompt context

All runs append `trace_id`, router weights, active channels, retrieved IDs, citation checks, and latency to `./data/logs/prompts.jsonl`.

---

## Benchmark Results

Evaluated across the [100-query](eval/benchmark_100_queries.py) and [200-query](eval/benchmark_200_queries.py) benchmark suites spanning lexical, multi-hop structural, semantic, out-of-distribution (OOD), and adversarial queries.

### Retrieval Effectiveness

| Metric | Score | Notes |
|:--|:--:|:--|
| **MRR (Mean Reciprocal Rank)** | **> 0.91** | High top-rank relevance across fused strategies |
| **Hit Rate @ 1 (Top-1 Accuracy)** | **~88–91%** | Exact target symbol ranked first |
| **Hit Rate @ 5** | **~96–98%** | Target evidence captured within top 5 results |
| **Hit Rate @ 10** | **> 99%** | Relevant code captured within top 10 window |
| **OOD Rejection Accuracy** | **100%** | Correctly detects concepts absent from the codebase |
| **Citation Verification Accuracy** | **100%** | Programmatic 4-point check (`file_ok`, `symbol_ok`, `lines_ok`, `retrieved_ok`) |

### Component Latency & Throughput

| Component | Latency / Throughput | Details |
|:--|:--:|:--|
| **Symbol Table Resolution** | **> 10,000 lookups/sec** | In-memory 3-index dict (~3.5 µs/lookup), 5-level confidence |
| **AST Parse + Chunk** | **< 0.5 s** | 50+ files / 600+ chunks via direct Tree-sitter C-binding |
| **Qdrant Vector Search** | **~2–5 ms** | Embedded local store, cosine similarity (`P95 < 10 ms`) |
| **Neo4j Graph Traversal** | **~10–25 ms** | Bounded 1–2 hops, `UNWIND`-batched Cypher (`P95 < 35 ms`) |
| **Hybrid Multi-Channel Retrieval** | **~150–250 ms** | Route + Lexical + Semantic + Structural + RRF (`k=60`) |
| **Neural Cross-Encoder Reranker** | **~80–120 ms** | Local `BAAI/bge-reranker-base` / MiniLM |
| **Full End-to-End Query** | **~1.2–2.5 s** | Retrieval + LLM generation + 4-point citation check |
| **Jina Embedding (613 chunks)** | **~80 s CPU / ~5 s GPU** | 512-token soft ceiling prevents attention explosion |

### Configured Ablation Matrix

[`eval/run_eval.py`](eval/run_eval.py) sweeps the strategy combinations declared in [`config.yaml`](config.yaml) (`eval.ablation_combos`) and reports file recall@5, symbol accuracy, citation validity, and P50/P95 latency:

| Lexical | Semantic | Structural | Reranker |
|:--:|:--:|:--:|:--:|
| ✓ | ✗ | ✗ | ✗ |
| ✗ | ✓ | ✗ | ✗ |
| ✓ | ✓ | ✗ | ✗ |
| ✓ | ✓ | ✓ | ✗ |
| ✓ | ✓ | ✓ | ✓ |

---

## Configuration & Providers

Every layer is swappable in [`config.yaml`](config.yaml) without modifying pipeline code:

| Layer | Local Default | Swappable Alternatives |
|:--|:--|:--|
| **Embedding** | `jina_local` (`jinaai/jina-embeddings-v2-base-code`, 768-dim) | `colbert_local` (`colbert-ir/colbertv2.0` via `fastembed`), `voyage` (`voyage-code-3`) |
| **Vector Store** | Embedded Qdrant (`./data/qdrant`) | — |
| **Graph DB** | Neo4j (`bolt://localhost:7687`) | Bypassed gracefully if offline |
| **Router** | `llm` (`qwen2.5-coder:1.5b` via Ollama) | `heuristic` (rule-based, no LLM call) |
| **Generator** | `ollama` (`qwen2.5-coder:7b`) | `gemini` (`gemini-2.5-flash`), `groq` (`llama-3.3-70b-versatile`), `openrouter` |
| **Reranker** | `BAAI/bge-reranker-base` (enabled) | Any `sentence-transformers` cross-encoder, or `enabled: false` |

---

## Quickstart

### 1. Install

```bash
git clone https://github.com/HemanthMuthyamDevareddy/Code-RAG-Hybrid-Retrieval-for-Codebase-Question-Answering.git
cd Code-RAG-Hybrid-Retrieval-for-Codebase-Question-Answering

python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate

pip install -r requirements.txt
cp .env.example .env
```

### 2. Configure Environment & Local Models

Set `NEO4J_USER` and `NEO4J_PASSWORD` in `.env` (optional cloud keys: `GEMINI_API_KEY`, `GROQ_API_KEY`, `OPENROUTER_API_KEY`, `VOYAGE_API_KEY`). Then start Neo4j at `bolt://localhost:7687` and pull the default Ollama models:

```bash
ollama pull qwen2.5-coder:1.5b   # Router
ollama pull qwen2.5-coder:7b     # Generator
```

### 3. Index & Query

```bash
# Index a Python repository (add --incremental to skip unchanged files via SHA-256)
python cli.py ingest ./path/to/repo
python cli.py ingest ./path/to/repo --incremental

# Ask lexical, structural, or conceptual questions
python cli.py ask "What does extract_variables do?"
python cli.py ask "Who calls _batch_run in GraphStore?"
python cli.py ask "What would break if I change connect_db?"

# Interactive multi-turn chat (rolling 3-turn history) or custom config
python cli.py chat
python cli.py --config custom.yaml ask "Who inherits from Embedder?" --repo ./other-repo
```

---

## Testing & Evaluation

### Offline & Live Tests

The unit and integration test suite mocks Neo4j, Qdrant, and LLM clients so all 251 tests run without external services:

```bash
# Offline unit & integration suite (251 tests across 23 modules)
python -m pytest tests/ -v --ignore=tests/test_e2e_stress.py

# Live end-to-end stress test (requires running Neo4j + ingested repo)
python tests/test_e2e_stress.py
```

### Ablations & IR Benchmarks

```bash
# Run ablation combinations defined in config.yaml (eval.ablation_combos)
python eval/run_eval.py

# Multi-category IR & stress benchmarks (MRR, Hit@k, Precision@k, MAP, NDCG@k, OOD rejection, latency)
python eval/benchmark_100_queries.py
python eval/benchmark_200_queries.py

# Build and score custom golden evaluation sets
python eval/mine_issues.py --repo owner/repo --output eval/golden_set.jsonl
python eval/manual_scoring.py
```

---

## Repository Structure

```text
code-rag/
├── cli.py                          # CLI entrypoint (ingest, ask, chat)
├── config.yaml                     # Retrieval, chunking, provider, and eval settings
├── requirements.txt                # Project dependencies
├── .env.example                    # Environment variable template
│
├── src/
│   ├── ingest.py                   # Two-pass AST indexing + SHA-256 incremental mode
│   ├── pipeline.py                 # Query orchestrator and JSONL trace logging
│   ├── parsing.py                  # Tree-sitter Python AST extraction
│   ├── chunker.py                  # CodeChunk builder, soft ceiling, artifact weights
│   ├── symbol_table.py             # 3-index symbol table and 5-level resolution
│   ├── embedders.py                # Jina, ColBERT, and Voyage embedder clients
│   ├── vector_store.py             # Embedded Qdrant client wrapper
│   ├── graph_store.py              # Neo4j schema, batched writes, bounded traversals
│   ├── llm.py                      # Ollama, Gemini, Groq, and OpenRouter clients
│   ├── config.py                   # YAML + env config loader
│   ├── logging_utils.py            # JSONL trace logging
│   ├── retrieval/
│   │   ├── candidate_extraction.py # Query-time symbol & file path detection
│   │   ├── router.py               # Weighted LLM + heuristic query router
│   │   ├── lexical.py              # SymbolTable + quoted-string retrieval
│   │   ├── semantic.py             # Qdrant vector search
│   │   ├── structural.py           # Bounded Neo4j graph traversal
│   │   ├── fusion.py               # Reciprocal Rank Fusion (RRF)
│   │   ├── reranker.py             # Optional CrossEncoder reranking
│   │   └── context_assembler.py    # Hierarchy-aware context assembly
│   └── generation/
│       ├── generate.py             # Structured JSON generation + OOD rejection
│       └── citation_validator.py   # 4-point programmatic citation verification
│
├── eval/
│   ├── run_eval.py                 # Config-driven ablation evaluation harness
│   ├── benchmark_100_queries.py    # 100-query IR & stress benchmark (5 categories)
│   ├── benchmark_200_queries.py    # 200-query deep IR benchmark (40 per category)
│   ├── golden_set.jsonl            # Golden evaluation dataset
│   ├── mine_issues.py              # GitHub issue miner for golden sets
│   └── manual_scoring.py           # Interactive 0/1/2 answer scoring CLI
│
└── tests/                          # 23 mocked unit/integration modules (251 tests) + test_e2e_stress.py
```
