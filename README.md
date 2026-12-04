<p align="center">
  <h1 align="center">🔍 Code-RAG: Hybrid Retrieval for Codebase Question Answering</h1>
  <p align="center">
    <em>AST-aware chunking, Neo4j call-graph traversal, and 4-point citation verification — 100% local by default</em>
  </p>
  <p align="center">
    <a href="#benchmark-results"><img alt="MRR" src="https://img.shields.io/badge/MRR-0.7398-blue?style=flat-square"/></a>
    <a href="#benchmark-results"><img alt="Hit@5" src="https://img.shields.io/badge/Hit%405-78.7%25-blue?style=flat-square"/></a>
    <a href="#benchmark-results"><img alt="OOD Rejection" src="https://img.shields.io/badge/OOD_Rejection-100%25-brightgreen?style=flat-square"/></a>
    <a href="#benchmark-results"><img alt="Crash Rate" src="https://img.shields.io/badge/Crash_Rate-0.0%25-brightgreen?style=flat-square"/></a>
    <a href="#testing--evaluation"><img alt="Tests" src="https://img.shields.io/badge/Tests-251_passed-brightgreen?style=flat-square"/></a>
  </p>
</p>

---

A code-aware **Retrieval-Augmented Generation** system built for Python repositories, designed around three core goals:

1. **Respect syntax boundaries** — Tree-sitter AST parsing keeps functions, methods, signatures, decorators, and enclosing class context intact instead of slicing code mid-body.
2. **Reason over repository structure** — A two-pass ingestion pipeline resolves cross-file calls and variable flows into a Neo4j graph alongside dense vector embeddings in embedded Qdrant.
3. **Eliminate hallucinated citations** — Structured JSON generation paired with programmatic 4-point validation verifies every cited file, symbol, and line range against actually retrieved chunks.

The result: a local-first pipeline (Ollama + Qdrant + optional Neo4j) with **0.0% crash rate** across 300 benchmark queries, achieving **0.7398 MRR / 78.7% Hit@5 / 100.0% OOD rejection** on the 100-query suite and **0.5773 MRR / 65.58% Hit@5 / 97.50% OOD rejection** on the 200-query suite (measured with Neo4j offline; lexical Hit@1 reaches **96.0%** and **90.0%**).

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

Measured locally on this repository (**667 chunks**, **54 indexed files**, **515 symbols**) using `NVIDIA GeForce RTX 4050 Laptop GPU`, `jinaai/jina-embeddings-v2-base-code`, `BAAI/bge-reranker-base`, Ollama `qwen2.5-coder:1.5b` router, and embedded Qdrant via [`eval/benchmark_100_queries.py`](eval/benchmark_100_queries.py) and [`eval/benchmark_200_queries.py`](eval/benchmark_200_queries.py).

> **Note:** **Neo4j was offline** during these runs (`bolt://localhost:7687` timed out), so the structural graph channel was bypassed and structural queries fell back to lexical + semantic retrieval.

### Overall Retrieval & Latency

| Metric | 100-Query Suite | 200-Query Suite |
|:--|:--:|:--:|
| **Total Queries / Errors** | 100 / 0 (0.0%) | 200 (154 grounded, 40 OOD) / 0 (0.0%) |
| **MRR (Mean Reciprocal Rank)** | **0.7398** | **0.5773** |
| **Hit Rate @ 1** | **69.3%** | **51.30%** |
| **Hit Rate @ 3** | **76.0%** | **61.04%** |
| **Hit Rate @ 5** | **78.7%** | **65.58%** |
| **Hit Rate @ 10** | **85.3%** | **72.08%** |
| **Precision @ 1 / @ 5** | 0.6933 / 0.2667 | 0.5130 / 0.1636 |
| **MAP (Mean Average Precision)** | 0.6817 | 0.5259 |
| **NDCG @ 5 / @ 10** | 0.7348 / 0.7524 | 0.5861 / 0.5958 |
| **OOD Rejection Accuracy** | **100.0%** | **97.50%** (39/40) |
| **Latency (Mean / P50)** | 886.93 ms / **673.60 ms** | 724.54 ms / **705.86 ms** |
| **Latency (P90 / P95 / P99)** | 712.54 / 731.30 / 18104.65 ms | 764.20 / 791.16 / 838.26 ms |
| **Latency (Min / Max)** | 0.02 ms / 18126.72 ms | 8.69 ms / 19113.39 ms |

*(The `18–19 s` max latency occurs on the first query due to cold model warmup; steady-state P50–P95 retrieval + reranking runs in `~670–790 ms`.)*

### Category Breakdown

**100-Query Suite**

| Category | Count | Hit@1 | Hit@5 | MRR | Rejection | Mean Latency |
|:--|--:|--:|--:|--:|--:|--:|
| `lexical` | 25 | 96.0% | 96.0% | 0.967 | — | 1767.7 ms |
| `structural` | 25 | 88.0% | 88.0% | 0.891 | — | 525.6 ms |
| `semantic` | 20 | 25.0% | 50.0% | 0.358 | — | 691.4 ms |
| `negative` | 15 | — | — | — | 100.0% | 629.2 ms |
| `edge_case` | 15 | 20.0% | 60.0% | 0.380 | 66.7% | 539.4 ms |

**200-Query Suite**

| Category | Count | Hit@1 | Hit@5 | Hit@10 | MRR | Rejection | Mean Latency |
|:--|--:|--:|--:|--:|--:|--:|--:|
| `lexical` | 40 | 90.0% | 95.0% | 97.5% | 0.919 | — | 1191.0 ms |
| `structural` | 40 | 47.5% | 62.5% | 65.0% | 0.544 | — | 495.4 ms |
| `semantic` | 40 | 15.0% | 42.5% | 57.5% | 0.264 | — | 694.2 ms |
| `negative` | 40 | — | — | — | — | 97.5% | 541.8 ms |
| `edge_case` | 40 | 45.0% | 52.5% | 57.5% | 0.496 | 15.0% | 700.3 ms |

### Indexing & Test Suite Measurements

- **Symbol table build**: `0.007–0.021 s` (`515` symbols across `54` files, `667` chunks)
- **Jina GPU embedding (`667` chunks)**: `~9 s` (`21` batches on RTX 4050 CUDA)
- **Offline unit & integration tests**: `251 passed in 2.53s` across `23` mocked test modules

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
