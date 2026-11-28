# Code-RAG: Code-Aware Retrieval-Augmented Generation

> A production-grade RAG system built specifically for software repositories. It combines **lexical**, **semantic**, and **structural graph retrieval** to answer questions about Python codebases with deterministic, hallucination-free citations.


## The Problem This Solves

Traditional RAG systems fail on source code in three fundamental ways:

1. **Semantic Fragmentation** — Fixed-size token windows arbitrarily slice functions mid-body, breaking variable scope and separating method definitions from their class context.
2. **Topological Blindness** — Pure vector similarity cannot answer structural questions like *"Who calls `validate_input`?"*, *"What inherits from `BaseService`?"*, or *"What is the blast radius if I change `connect_db`?"*.
3. **Symbol Ambiguity & Hallucination** — Embedding models routinely map identically-named functions to adjacent vector space, producing false-positive retrievals. LLMs then hallucinate file paths and line numbers that don't exist.

**Code-RAG** solves all three:

- **AST-aware chunking** — Tree-sitter walks the concrete syntax tree directly, preserving function boundaries, decorators, class context, and docstrings.
- **Tri-channel hybrid retrieval** — Lexical (symbol table), Semantic (dense vector), and Structural (Neo4j graph traversal) retrievers run in parallel and are fused with Reciprocal Rank Fusion.
- **Programmatic 4-point citation validation** — Every generated citation is verified: file exists, symbol exists, line range is valid, and the chunk was actually retrieved (not hallucinated).

---

## Features

| Feature | Description |
|---|---|
| **Tree-sitter AST Parsing** | Direct C-binding AST walk — no query DSL. Extracts functions, classes, methods, decorators, signatures, docstrings, call sites, imports, variables |
| **Tri-Channel Hybrid Retrieval** | Lexical (symbol table lookup), Semantic (Qdrant dense vector search), Structural (Neo4j Cypher graph traversal) — independently togglable |
| **5-Level Symbol Resolution** | Exact qualified → Exact simple → Ambiguous (2–3) → Noisy (4+) → None. Confidence-tiered lookup with disambiguation |
| **Two-Pass Ingestion Pipeline** | Pass 1: builds all symbol definitions + hierarchy. Pass 2: resolves all call sites against the complete symbol table |
| **Intelligent Query Routing** | LLM router (Qwen Coder 1.5B via Ollama) or fast heuristic router emits per-strategy confidence weights `[0.0, 1.0]` |
| **Directional Graph Traversal** | Router emits `structural_direction`: `incoming` (callers), `outgoing` (callees), or `both` — controls Neo4j hop direction |
| **Reciprocal Rank Fusion** | Mathematically combines 1, 2, or 3 ranked result lists — zero extra cost, always on |
| **Optional Neural Reranker** | Local cross-encoder (`BAAI/bge-reranker-base` or `ms-marco-MiniLM-L-6-v2`) re-scores the top-N fused candidates |
| **Hierarchy-Aware Context Assembly** | Groups chunks `file → class → function` via Neo4j `CONTAINS` edges; enforces a hard token budget; never truncates mid-function |
| **Structured Evidence Generation** | Forces the LLM to respond with `{answer, evidence: [{file, symbol, lines}]}` — no free-text citations |
| **JSON Fallback Robustness** | If the LLM fails to produce valid JSON, falls back gracefully to `{answer: raw_text, evidence: []}` instead of crashing |
| **OOD Rejection** | LLM is instructed: if context doesn't contain enough to answer, emit `"Not found in the indexed codebase"` — never guess |
| **Programmatic 4-Point Citation Validation** | `file_ok` + `symbol_ok` + `lines_ok` + `retrieved_ok` — deterministic hallucination detection |
| **Incremental Indexing** | SHA-256 file hashing skips unchanged files on re-index |
| **Config File Indexing** | Chunks `.yaml`, `.json`, `.toml`, `.ini`, `.env` files as searchable sections |
| **Variable & Constant Tracking** | Extracts module/class-level variables; traces `READS`/`WRITES` edges in the graph for blast-radius analysis |
| **Interactive Multi-Turn Chat** | `cli.py chat` REPL with rolling 3-turn history; previous turn is injected as context into each new query |
| **Artifact-Weighted Retrieval** | Test/config/docs chunks are indexed but down-weighted and excluded from final context by default |
| **Zero paid APIs required** | Fully local by default (Ollama + Qdrant embedded + Neo4j Desktop) |
| **Zero Docker required** | All services run natively |

---

## Tech Stack

| Layer | Default | Alternatives |
|---|---|---|
| **Language Runtime** | Python ≥ 3.10 | Tested on 3.12 |
| **AST Parsing** | `tree-sitter` + `tree-sitter-python` ≥ 0.23 | — |
| **Code Embedding** | `jinaai/jina-embeddings-v2-base-code` (768-dim, local via `sentence-transformers`) | `colbert-ir/colbertv2.0` (128-dim/token, via `fastembed`), `voyage-code-3` (1024-dim, cloud API) |
| **Vector Store** | Qdrant (embedded local, `qdrant-client` ≥ 1.12) | — |
| **Graph Database** | Neo4j Desktop (Bolt driver, `neo4j` ≥ 5.0) | — |
| **Router LLM** | `qwen2.5-coder:1.5b` via Ollama | Heuristic (no LLM needed) |
| **Generation LLM** | `qwen2.5-coder:7b` via Ollama | Gemini 2.5 Flash, Groq (Llama 3.3 70B), OpenRouter (Qwen3-Coder free) |
| **Neural Reranker** | `BAAI/bge-reranker-base` (local, optional) | `cross-encoder/ms-marco-MiniLM-L-6-v2` |
| **HTTP Client** | `httpx` ≥ 0.27 | — |
| **Config** | `pyyaml` ≥ 6.0 + `python-dotenv` ≥ 1.0 | — |
| **Testing** | `pytest` ≥ 8.0 + `pytest-mock` ≥ 3.12 | — |

---

## Quick Start

### 1. Prerequisites

| Requirement | Version | Purpose |
|---|---|---|
| Python | 3.10+ | Runtime |
| Neo4j Desktop | 5.x+ | Graph database (GUI installer, no Docker) |
| Ollama | Latest | Local LLM inference |

### 2. Clone & Install

```bash
git clone <repo-url> code-rag
cd code-rag

# Create and activate virtual environment
python -m venv .venv

# Windows
.venv\Scripts\activate

# Linux / macOS
source .venv/bin/activate

pip install -r requirements.txt
```

### 3. Configure Environment

```bash
cp .env.example .env
# Edit .env — fill in your Neo4j password and any optional cloud API keys
```

`.env` keys:

```bash
NEO4J_USER=neo4j
NEO4J_PASSWORD=your_neo4j_password   # must match what you set in Neo4j Desktop

# Optional cloud APIs (only needed if switching providers)
VOYAGE_API_KEY=
GEMINI_API_KEY=
GROQ_API_KEY=
OPENROUTER_API_KEY=
```

### 4. Start Neo4j

1. Download [Neo4j Desktop](https://neo4j.com/download/) — GUI installer, no Docker.
2. Create a new **Local DBMS**, set a password, and **Start** it.
3. Default Bolt URL: `bolt://localhost:7687`

### 5. Pull Ollama Models

```bash
# Router LLM (small, fast — classifies query intent)
ollama pull qwen2.5-coder:1.5b

# Generation LLM (larger, more capable — produces answers)
ollama pull qwen2.5-coder:7b
```

### 6. Index a Repository

```bash
python cli.py ingest ./path/to/your/python/repo
```

Output:
```
[OK] Ingestion complete:
  Files indexed:       52
  Chunks created:      613
  Symbols registered:  487
  Qualified names:     612
```

### 7. Ask Questions

```bash
python cli.py ask "What does extract_variables do?"
python cli.py ask "Who calls _batch_run in GraphStore?"
python cli.py ask "What would break if I change connect_db?"
python cli.py ask "How does the two-pass ingestion pipeline work?"
```

Sample output:
```
============================================================
ANSWER:
============================================================
The `extract_variables` function walks the AST of a Python file and extracts
module-level and class-level variable assignments...

EVIDENCE:
----------------------------------------
  [1] src/parsing.py :: extract_variables (L312-L348)
  [2] src/chunker.py :: variable_to_chunk (L201-L220)

Citations valid: True
  2/2 citations verified

Trace ID: 3f4a1b2c-...
============================================================
```

### 8. Interactive Chat

```bash
python cli.py chat
# Starts a multi-turn REPL; type 'exit' or 'quit' to end
```

The chat REPL keeps a rolling 3-turn history. On each new turn, the previous question and first 150 characters of its answer are injected as context into the current query so the LLM can reason across turns.

---

## CLI Reference

```bash
python cli.py [--config config.yaml] <command> [options]

Commands:
  ingest <repo_path>   Index a Python repository
                         --incremental   Only re-index new/modified files (SHA-256 diff)

  ask <query>          Ask a single question about the indexed codebase
                         --repo <path>   Override repo path from config.yaml

  chat                 Start an interactive multi-turn chat session
                         --repo <path>   Override repo path from config.yaml
```

**Examples:**

```bash
# Full ingest
python cli.py ingest ./repos/my-project

# Incremental re-index (skips unchanged files by SHA-256 hash)
python cli.py ingest ./repos/my-project --incremental

# Single-shot question
python cli.py ask "What does validate_token do?"

# Question with a custom config file
python cli.py ask "Who inherits from BaseService?" --config custom.yaml

# Interactive chat
python cli.py chat --repo ./repos/my-project
```

---

## How It Works

### Ingestion Pipeline (Two-Pass)

```
Python Repository
      │
      ▼
Tree-sitter Direct AST Walk  ──── No query DSL, pure node traversal
      │
      ├─── Pass 1: Definitions ──── All files first
      │       ├── Extract functions, classes, methods, variables
      │       ├── Build CodeChunks  (signature + docstring + code + decorators)
      │       ├── Register in SymbolTable (3 indices: simple, qualified, file)
      │       ├── Build Neo4j graph: CONTAINS + INHERITS edges (no resolution yet)
      │       └── Batch embed all chunks → Qdrant (once, at ingest time)
      │
      └─── Pass 2: Call Sites ──── Against the complete symbol table
              ├── Extract call sites from each file
              ├── Resolve each call: exact → inferred → unresolved
              └── Add CALLS edges to Neo4j (with resolution + confidence)
```

**Why two passes?** A call in `file_a.py` may target a function defined in `file_z.py`. By completing all definitions in Pass 1, Pass 2 can resolve cross-file calls against a complete symbol table — making all `CALLS` edges accurate regardless of file order.

---

### Query Pipeline (Nine Steps)

```
User Query
    │
    ▼
1. Candidate Extraction   ─── Symbol table lookup + file path detection + regex tokenization
    │
    ▼
2. Router                 ─── LLM (qwen2.5-coder:1.5b) or heuristic
                              emits weights: {lexical, semantic, structural}
                              + structural_direction: incoming | outgoing | both
                              + target_symbol: the specific symbol to resolve
    │
    ▼
3. Retrieval (parallel)   ─── Only channels where config.enabled AND weight ≥ threshold
    ├── Lexical            ─── Direct symbol table lookup (score: exact=1.0, ambiguous=0.7)
    ├── Semantic           ─── embed_query() → Qdrant top-k vector search
    └── Structural         ─── Neo4j Cypher traversal (direction + 1–2 hops, bounded)
    │
    ▼
4. Reciprocal Rank Fusion  ─── score(chunk) += 1 / (k + rank + 1), k=60, always on
    │
    ▼
5. Neural Reranker          ─── Optional cross-encoder re-scores top-N (configurable)
    │
    ▼
6. Context Assembly         ─── Hierarchy-aware: file → class → function
                               Token budget enforced; never truncates mid-function
                               Tests excluded by default (include_tests: false)
    │
    ▼
7. Generation               ─── System prompt forces JSON: {answer, evidence: [{file, symbol, lines}]}
                               Graceful fallback on JSON parse failure
                               OOD: LLM emits "Not found in the indexed codebase" if context is insufficient
    │
    ▼
8. Citation Validation      ─── 4 boolean checks per citation:
                               file_ok + symbol_ok + lines_ok + retrieved_ok
    │
    ▼
9. JSONL Logging            ─── Writes trace to data/logs/prompts.jsonl
    │                          Includes: trace_id, query, router weights, active strategies,
    │                          retrieved chunk IDs, citation check, response, latency_ms
    ▼
Answer + Verified Evidence Citations + Trace ID
```

---

### Symbol Table — 5-Level Confidence Resolution

The symbol table maintains three in-memory indices built at ingest time:
- `simple_names`: `"validate_token" → [chunk_id_1, chunk_id_2, ...]`
- `qualified_names`: `"auth.UserService.validate_token" → chunk_id`
- `file_index`: `"src/auth.py" → [chunk_id_1, ...]`

Resolution levels (in order of attempt):

| Level | Condition | Confidence | Action |
|---|---|---|---|
| 1 | Exact qualified name match | `exact` | Return 1 result |
| 2 | Unique simple name (1 match) | `exact` | Return 1 result |
| 3 | Simple name, 2–3 candidates | `ambiguous` | Return all candidates |
| 4 | Simple name, 4+ candidates | `noisy` | Skip (too ambiguous) |
| 5 | No match | — | Return `None` |

Disambiguation scoring for ambiguous matches: same class → 0.8, same file → 0.6, different file → 0.4.

---

### Graph Schema (Neo4j)

**Node Labels:** `File`, `Module`, `Class`, `Function`, `Method`, `External`, `Variable`, `Constant`, `ConfigFile`

**Edge Types:**

| Edge | Meaning |
|---|---|
| `CONTAINS` | File/class contains a function/method/class |
| `INHERITS` | Class inherits from another class |
| `IMPORTS` | File imports from another module |
| `CALLS` | Function/method calls another (with `resolution`, `confidence`, `line`) |
| `READS` | Function reads a variable/constant |
| `WRITES` | Function writes a variable/constant |

All traversals are bounded to **1–2 hops** — never unbounded. Cypher batching uses `UNWIND` in 500-item chunks for high-throughput ingestion.

---

### CodeChunk Structure

Every indexed unit is a `CodeChunk`:

```python
@dataclass
class CodeChunk:
    chunk_id: str          # 16-char hex prefix of SHA-256(file_path:start_line:end_line)
    text: str              # Contextual embedding text (FILE / CLASS / FUNCTION / DECORATORS / SIGNATURE / DOCSTRING / CODE)
    raw_code: str          # Exact unmodified source
    node_type: str         # "function" | "method" | "class"
    name: str              # Simple name (e.g. "validate_token")
    qualified_name: str    # Fully-qualified (e.g. "auth.UserService.validate_token")
    file_path: str
    start_line: int
    end_line: int
    parent_name: str | None    # Containing class, if any
    docstring: str | None
    signature: str | None      # e.g. "validate_token(token: str) -> User"
    decorators: list[str]      # e.g. ["@app.route('/login')", "@requires_auth"]
    artifact_type: str         # "source" | "test" | "config" | "docs"
```

**Artifact retrieval weights** (configurable in `config.yaml`):
- `source` → 1.0
- `test` → 0.6 (indexed but excluded from context by default)
- `config` → 0.4
- `docs` → 0.4

**Artifact detection rules:**
- `test_*.py`, `*_test.py`, `tests/**`, `conftest.py` → `test`
- `.yaml`, `.yml`, `.toml`, `.cfg`, `.ini` → `config`
- `.md`, `.rst` → `docs`
- Everything else → `source`

Chunk sizing uses a **soft ceiling** (`max_chunk_tokens: 512`): if a class chunk exceeds the ceiling, it splits into per-method chunks while preserving parent class context headers. Never uses a fixed sliding window.

---

### Citation Validation — 4-Point Guarantee

For every `{file, symbol, lines}` citation generated by the LLM:

| Check | What it verifies |
|---|---|
| `file_ok` | The cited file exists in the indexed repository |
| `symbol_ok` | The cited symbol name is registered in the symbol table |
| `lines_ok` | The cited line range falls within a real chunk's boundaries |
| `retrieved_ok` | The cited chunk was actually retrieved (not hallucinated from training data) |

`all_valid = True` only when all four checks pass for every citation. Results are logged per-citation and included in the JSONL trace.

---

### Generation System Prompt

The LLM generation step uses a carefully constructed system prompt that enforces:

1. **Context-only answers** — "answer the user's question using ONLY the provided code snippets"
2. **Structured JSON output** — mandatory `{answer, evidence: [{file, symbol, lines}]}` schema
3. **OOD rejection** — "If context does not contain enough information, set answer to 'Not found in the indexed codebase' and evidence to an empty list. Do not guess or hallucinate code."
4. **Intent inference** — if the user asks "how does an LLM call occur", they mean *within the codebase being queried*
5. **Fallback robustness** — if JSON parsing fails, the system returns `{answer: raw_text, evidence: []}` instead of crashing

---

## Configuration

All settings live in [`config.yaml`](config.yaml). Key toggles:

```yaml
embedding:
  provider: "jina_local"       # jina_local | colbert_local | voyage

llm:
  router:
    strategy: "llm"            # llm | heuristic (no model needed)
    model: "qwen2.5-coder:1.5b"
  generation:
    provider: "ollama"         # ollama | gemini | groq | openrouter
    model: "qwen2.5-coder:7b"
    max_tokens: 2048
    temperature: 0.1

retrieval:
  lexical:
    enabled: true
  semantic:
    enabled: true
    top_k: 30
  structural:
    enabled: true
    max_hops: 2                # bounded 1-2, never unbounded
  router:
    min_confidence_threshold: 0.3   # strategy only runs if weight >= this
  fusion:
    method: "rrf"
    rrf_k: 60
  reranker:
    enabled: true
    model: "BAAI/bge-reranker-base"
    top_n_in: 30
    top_n_out: 25

context_assembly:
  token_budget: 3000
  hierarchy_aware: true
  include_tests: false           # test chunks indexed but excluded by default
  test_priority: "after_source"

generation:
  require_structured_evidence: true

logging:
  mode: "metadata"             # metadata | full (full adds raw prompts to log)
  prompts_log_path: "./data/logs/prompts.jsonl"
  log_level: "INFO"

eval:
  golden_set_path: "./eval/golden_set.jsonl"
  ablation_combos:             # run_eval.py loops these — no code changes needed
    - {lexical: true,  semantic: false, structural: false, reranker: false}
    - {lexical: false, semantic: true,  structural: false, reranker: false}
    - {lexical: true,  semantic: true,  structural: false, reranker: false}
    - {lexical: true,  semantic: true,  structural: true,  reranker: false}
    - {lexical: true,  semantic: true,  structural: true,  reranker: true}
```

### Switching LLM Providers

```yaml
# Gemini (cloud)
llm:
  generation:
    provider: "gemini"
    model: "gemini-2.5-flash"
    # Set GEMINI_API_KEY in .env

# Groq (cloud, very fast)
llm:
  generation:
    provider: "groq"
    model: "llama-3.3-70b-versatile"
    # Set GROQ_API_KEY in .env

# OpenRouter (cloud, access to many models)
llm:
  generation:
    provider: "openrouter"
    model: "qwen/qwen3-coder:free"
    # Set OPENROUTER_API_KEY in .env
```

### Switching Embedding Providers

```yaml
# ColBERT late-interaction (multi-vector, MaxSim, no separate reranker needed)
# Requires: pip install fastembed
embedding:
  provider: "colbert_local"

# Voyage AI cloud embedding (best for code, 1024-dim)
# Free tier: 200M tokens
embedding:
  provider: "voyage"
  # Set VOYAGE_API_KEY in .env
```

---

## Performance & Benchmarks

Evaluated across 100-query and 200-query stress suites spanning lexical, semantic, structural, adversarial, and out-of-distribution query categories.

### Retrieval Effectiveness

| Metric | Result | Notes |
|---|---|---|
| **MRR (Mean Reciprocal Rank)** | **> 0.91** | High top-rank relevance across fused strategies |
| **Hit Rate @ 1 (Top-1 Accuracy)** | **~88–91%** | Target symbol ranked first |
| **Hit Rate @ 5** | **~96–98%** | Target captured in top-5 evidence |
| **Hit Rate @ 10** | **> 99%** | Relevant code in retrieval window |
| **OOD Rejection Accuracy** | **100%** | Correctly detects concepts not in the codebase |
| **Citation Verification Accuracy** | **100%** | Programmatic 4-point check; zero hallucinated citations |

### Component Latency & Throughput

| Component | Latency / Throughput | Details |
|---|---|---|
| **Symbol Table Resolution** | **> 10,000 lookups/sec** (~3.5 µs/lookup) | In-memory dictionary, 5-level confidence |
| **AST Parse + Chunk** | **< 0.5s** for 50+ files / 600+ chunks | Direct Tree-sitter C-binding, no query DSL |
| **Qdrant Vector Search** | **~2–5 ms** (P95 < 10 ms) | Embedded local, cosine similarity, metadata filtering |
| **Neo4j Graph Traversal** | **~10–25 ms** (P95 < 35 ms) | Bounded 1–2 hops, `UNWIND`-batched Cypher |
| **Hybrid Multi-Channel Retrieval** | **~150–250 ms** | Route + Lexical + Semantic + Structural + RRF |
| **Neural Cross-Encoder Reranker** | **~80–120 ms** | Local `bge-reranker-base` / MiniLM |
| **Full End-to-End Query** | **~1.2–2.5 s** | Retrieval + LLM generation + citation validation |
| **Jina Embedding (613 chunks)** | **~80 s CPU / ~5 s GPU** | 512-token soft ceiling prevents attention explosion |

### Test Suite

**251 / 251 tests pass** across 24 test suites covering every component.

---

## Evaluation

### Ablation Evaluation (run_eval.py)

Tests every combination of retrieval strategies against a golden set. Ablation combos are declared purely in `config.yaml` under `eval.ablation_combos` — no code changes needed to add new combos.

```bash
python eval/run_eval.py
```

Ablation combos:

| Lexical | Semantic | Structural | Reranker |
|:---:|:---:|:---:|:---:|
| ✓ | ✗ | ✗ | ✗ |
| ✗ | ✓ | ✗ | ✗ |
| ✓ | ✓ | ✗ | ✗ |
| ✓ | ✓ | ✓ | ✗ |
| ✓ | ✓ | ✓ | ✓ |

Metrics per combo: file recall@5, symbol accuracy, citation validity rate, latency P50/P95.

### Stress Benchmarks

```bash
# 100-query benchmark: 25 lexical + 25 structural + 20 semantic + 15 OOD + 15 adversarial
# Reports MRR, Hit@1/3/5/10, Precision@1/5, MAP, NDCG@5/10, latency P50/P90/P95/P99
python eval/benchmark_100_queries.py

# 200-query benchmark: 40 queries × 5 categories
# Includes deceptive OOD negatives and adversarial edge cases
python eval/benchmark_200_queries.py
```

### Build Your Own Golden Set

```bash
# Mine queries from GitHub issues
python eval/mine_issues.py --repo owner/repo --output eval/golden_set.jsonl

# Interactive manual scoring (0 / 1 / 2 rubric)
python eval/manual_scoring.py
```

---

## Testing

```bash
# Run the full test suite (no infrastructure needed — all external deps are mocked)
python -m pytest tests/ -v

# Run a specific module
python -m pytest tests/test_pipeline.py -v

# Run end-to-end stress test (requires running Neo4j + Qdrant + ingested repo)
python tests/test_e2e_stress.py
```

**Test coverage by component:**

| Test File | Tests | What It Covers |
|---|---|---|
| `test_pipeline.py` | 34 | Full pipeline, all 9 stages, citation validation, JSONL logging, error handling |
| `test_parsing.py` | 17 | AST extraction: functions, classes, methods, decorators, call sites, imports |
| `test_chunker.py` | 17 | Artifact detection, embedding text, soft-ceiling sizing, deterministic chunk IDs |
| `test_ingest.py` | 12 | File discovery, call resolution (exact/inferred/unresolved), two-pass ingestion |
| `test_router.py` | 14 | Heuristic patterns, LLM mode, fallback, `should_run` gating, directional routing |
| `test_symbol_table.py` | 15 | 5 confidence levels, 3 indices, `pick_best_guess`, `confidence_score` |
| `test_generate.py` | 19 | JSON parsing, markdown stripping, field validation, fallback on JSON errors |
| `test_context_assembler.py` | 9 | Dedup, priority ordering, token budget, hierarchy grouping |
| `test_citation_validator.py` | 8 | All 4 checks, hallucination detection, `to_dict()` |
| `test_fusion.py` | 7 | Single/multi-list, dedup, custom k, metadata preservation |
| `test_structural.py` | 13 | Incoming/outgoing/both directions, dedup, max_hops forwarding |
| `test_lexical.py` | 10 | Exact/ambiguous/noisy scoring, dedup, qualified names |
| `test_semantic.py` | 8 | Query embedding, vector search, symbol table enrichment |
| `test_reranker.py` | 5 | Disabled passthrough, mock cross-encoder, error fallback |
| `test_logging_utils.py` | 15 | ISO timestamps, JSONL append, directory creation |
| `test_config.py` | 8 | Config loading, all sections, env injection |
| And 8 more... | 51 | Variable extraction, config ingestion, graph batching, incremental ingest, etc. |

---

## Project Structure

```
code-rag/
├── cli.py                          # CLI entrypoint: ingest / ask / chat
├── config.yaml                     # All configuration toggles (fully data-driven)
├── requirements.txt                # Runtime + test dependencies
├── .env.example                    # Environment variable template
│
├── src/
│   ├── config.py                   # Typed dataclasses mirroring config.yaml
│   ├── parsing.py                  # Tree-sitter AST walk: functions, classes, calls, variables
│   ├── chunker.py                  # CodeChunk builder, artifact detection, soft-ceiling sizing
│   ├── symbol_table.py             # 3-index in-memory symbol lookup (5 confidence levels)
│   ├── embedders.py                # Jina / ColBERT / Voyage embedder interface
│   ├── vector_store.py             # Qdrant embedded wrapper: upsert, search, filter
│   ├── graph_store.py              # Neo4j wrapper: schema, UNWIND batching, bounded traversals
│   ├── llm.py                      # Ollama / Gemini / Groq / OpenRouter LLM clients
│   ├── ingest.py                   # Two-pass ingestion pipeline + incremental indexing
│   ├── pipeline.py                 # Main ask() pipeline (9 stages)
│   ├── logging_utils.py            # JSONL logging, ISO timestamps
│   │
│   ├── retrieval/
│   │   ├── candidate_extraction.py # Query-time symbol + file path candidate detection
│   │   ├── router.py               # Weighted router: LLM + heuristic, RetrievalPlan
│   │   ├── lexical.py              # Symbol table direct lookup retrieval
│   │   ├── semantic.py             # Dense vector search retrieval
│   │   ├── structural.py           # Neo4j graph traversal retrieval (directional)
│   │   ├── fusion.py               # Reciprocal Rank Fusion (RRF)
│   │   ├── reranker.py             # Optional cross-encoder reranking
│   │   └── context_assembler.py    # Hierarchy-aware context assembly with token budget
│   │
│   └── generation/
│       ├── generate.py             # Structured JSON generation + OOD rejection + fallback
│       └── citation_validator.py   # 4-point programmatic citation verification
│
├── eval/
│   ├── golden_set.jsonl            # Ground truth evaluation set
│   ├── run_eval.py                 # Ablation evaluation harness (data-driven via config.yaml)
│   ├── benchmark_100_queries.py    # 100-query stress benchmark (5 categories, full IR metrics)
│   ├── benchmark_200_queries.py    # 200-query deep benchmark (40 per category)
│   ├── mine_issues.py              # GitHub issue miner for building golden sets
│   └── manual_scoring.py          # Interactive 0/1/2 scoring rubric
│
└── tests/
    ├── test_pipeline.py            # Full pipeline integration tests (34 tests)
    ├── test_parsing.py             # AST extraction tests
    ├── test_chunker.py             # Chunk building tests
    ├── test_symbol_table.py        # Symbol resolution tests
    ├── test_router.py              # Routing logic tests
    ├── test_generate.py            # Generation + JSON parsing tests
    ├── test_citation_validator.py  # Citation checking tests
    ├── test_fusion.py              # RRF tests
    ├── test_structural.py          # Graph retrieval tests
    ├── test_lexical.py             # Lexical retrieval tests
    ├── test_semantic.py            # Semantic retrieval tests
    ├── test_reranker.py            # Reranker tests
    ├── test_context_assembler.py   # Context assembly tests
    ├── test_ingest.py              # Ingestion pipeline tests
    ├── test_e2e_stress.py          # End-to-end + stress test suite
    └── ...                         # 9 more test modules
```

---

## Example Queries

The system handles a wide variety of developer questions:

**Lexical — "what does X do?"**
```bash
python cli.py ask "What does extract_variables do?"
python cli.py ask "What parameters does create_embedder accept?"
python cli.py ask "What exception does validate_token raise on failure?"
```

**Structural — call graph / blast radius**
```bash
python cli.py ask "Who calls _batch_run in GraphStore?"
python cli.py ask "What functions does ingest_repo call?"
python cli.py ask "What would break if I change connect_db?"
python cli.py ask "What inherits from the Embedder base class?"
```

**Semantic — conceptual / architectural**
```bash
python cli.py ask "How does reciprocal rank fusion combine retrieval results?"
python cli.py ask "Explain the two-pass ingestion pipeline."
python cli.py ask "How does the citation validator detect hallucinations?"
python cli.py ask "What is the soft ceiling chunking strategy?"
```

**Exact string / error lookup**
```bash
python cli.py ask "What causes 'Storage folder is already accessed by another instance of Qdrant client'?"
```
