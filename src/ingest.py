"""Two-pass ingestion pipeline (§6).

Pass 1: definitions + hierarchy across ALL files first
  - Parse each file, extract chunks, register in symbol table
  - Add CONTAINS/INHERITS edges to graph (direct from AST, no resolution)
  - Batch embed ALL chunks once into Qdrant

Pass 2: call sites, resolved against the COMPLETE symbol table
  - Re-parse each file, extract call sites
  - Resolve each call (exact/inferred/unresolved, §7)
  - Add CALLS edges to graph
"""

from __future__ import annotations

import fnmatch
import hashlib
import json
import logging
from dataclasses import asdict
from pathlib import Path

from src.config import AppConfig
from src.parsing import (
    parse_file,
    extract_functions_and_classes,
    extract_call_sites,
    extract_imports,
    extract_variables,
    extract_variable_usages,
    extract_local_type_map,
    CallSite,
    ExtractedVariable,
    VariableUsage,
)
from src.chunker import (
    CodeChunk,
    extract_chunks,
    detect_artifact_type,
    config_to_chunks,
    variable_to_chunk,
)
from src.symbol_table import SymbolTable, pick_best_guess, confidence_score
from src.embedders import create_embedder
from src.vector_store import VectorStore
from src.graph_store import GraphStore

logger = logging.getLogger(__name__)


def compute_file_hash(path: str) -> str:
    """Compute sha256 hash of a file for incremental indexing."""
    hasher = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(65536):
            hasher.update(chunk)
    return hasher.hexdigest()


import os


def discover_files(repo_path: str, ignore_patterns: list[str], include_configs: bool = False) -> list[str]:
    """Discover files in the repository, applying ignore patterns.
    
    If include_configs is True, discovers both Python and config files (.yaml, .yml, .json, .toml, .ini, .env).
    """
    repo = Path(repo_path).resolve()
    files = []

    valid_extensions = {".py"}
    if include_configs:
        valid_extensions.update({".yaml", ".yml", ".json", ".toml", ".ini"})

    for root, dirs, filenames in os.walk(str(repo)):
        # Compute relative root for directory pruning
        try:
            rel_root = Path(root).relative_to(repo).as_posix()
        except ValueError:
            rel_root = ""
        if rel_root == ".":
            rel_root = ""

        # Prune ignored directories in-place for high-performance scanning
        pruned_dirs = []
        for d in dirs:
            dir_rel = f"{rel_root}/{d}" if rel_root else d
            dir_abs = (Path(root) / d).as_posix()
            ignored = False
            for pattern in ignore_patterns:
                pat_clean = pattern.strip("*/")
                if (fnmatch.fnmatch(dir_rel, pattern) or fnmatch.fnmatch(dir_abs, pattern) or
                    fnmatch.fnmatch(f"{dir_rel}/", pattern) or fnmatch.fnmatch(f"{dir_abs}/", pattern) or
                    d == pat_clean):
                    ignored = True
                    break
            if not ignored:
                pruned_dirs.append(d)
        dirs[:] = pruned_dirs

        for fname in filenames:
            file_path = Path(root) / fname
            is_config_name = fname.lower() in (".env", ".env.example")
            if file_path.suffix.lower() not in valid_extensions and not is_config_name:
                continue

            rel_path = str(file_path.relative_to(repo)).replace("\\", "/")
            abs_path = str(file_path).replace("\\", "/")

            # Check against ignore patterns
            ignored = False
            for pattern in ignore_patterns:
                if fnmatch.fnmatch(rel_path, pattern) or fnmatch.fnmatch(abs_path, pattern):
                    ignored = True
                    break

            if not ignored:
                files.append(rel_path)

    logger.info(f"Discovered {len(files)} files in {repo_path} (include_configs={include_configs})")
    return sorted(files)


def _find_caller_chunk(call: CallSite, chunks: list[CodeChunk]) -> str | None:
    """Find which chunk a call site belongs to (by line number overlap)."""
    for chunk in chunks:
        if chunk.file_path == call.file_path and \
           chunk.start_line <= call.line_number <= chunk.end_line:
            return chunk.chunk_id
    return None


def resolve_call(
    call: CallSite,
    symbol_table: SymbolTable,
    caller_file: str,
    caller_class: str | None,
    type_map: dict[str, str] | None = None,
) -> tuple[str, str, float | None]:
    """Resolve a call site to a target chunk (§7).

    Returns (resolution, target_id, confidence):
      - ("exact", chunk_id, None) — unambiguous match
      - ("inferred", chunk_id, float) — best guess among 2-3 candidates
      - ("unresolved", "external::name", None) — builtin, library, or too many matches
    """
    callee_name = call.callee_name
    simple_name = callee_name.split(".")[-1] if "." in callee_name else callee_name

    # Check typed resolution if caller instance variable type is known
    if "." in callee_name and type_map:
        obj_name = callee_name.split(".")[0]
        method_name = callee_name.split(".")[-1]
        if obj_name in type_map:
            inferred_class = type_map[obj_name]
            typed_qname = f"{inferred_class}.{method_name}"
            typed_res = symbol_table.resolve(typed_qname)
            if typed_res and typed_res.confidence in ("exact", "ambiguous"):
                return "exact", typed_res.chunk_ids[0], 1.0

    # Try full name first, then simple name
    result = symbol_table.resolve(callee_name)
    if result is None:
        result = symbol_table.resolve(simple_name)

    if result is None:
        return "unresolved", f"external::{callee_name}", None

    if result.confidence == "exact" and len(result.chunk_ids) == 1:
        return "exact", result.chunk_ids[0], None

    if result.confidence == "ambiguous":
        best_id = pick_best_guess(caller_file, caller_class, result.chunk_ids, symbol_table)
        best_chunk = symbol_table.get_chunk(best_id)
        if best_chunk:
            conf = confidence_score(caller_file, caller_class, best_chunk)
            return "inferred", best_id, conf
        return "inferred", best_id, 0.4

    # noisy (>3 candidates) — treat as unresolved
    return "unresolved", f"external::{callee_name}", None


def ingest_repo(
    repo_path: str,
    cfg: AppConfig,
    incremental: bool = False,
) -> tuple[SymbolTable, list[CodeChunk]]:
    """Run the two-pass ingestion pipeline (§6) with batching and optional incremental update."""
    repo = Path(repo_path).resolve()
    files = discover_files(str(repo), cfg.project.ignore_patterns, include_configs=True)

    # Initialize stores
    embedder = create_embedder(cfg.embedding)
    vector_store = VectorStore(cfg.vector_store, embedder.dimensions)
    graph_store = GraphStore(cfg.graph_db)
    symbol_table = SymbolTable()

    # Setup graph schema
    if graph_store.is_available():
        graph_store.setup_schema()
    else:
        logger.warning("Neo4j is offline; proceeding with vector store and symbol table indexing only.")

    # Index cache for incremental mode
    cache_dir = Path(cfg.vector_store.path).parent
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = cache_dir / "index_cache.json"

    files_to_process = files
    old_hashes: dict[str, str] = {}
    current_hashes = {f: compute_file_hash(str(repo / f)) for f in files}

    if incremental and cache_path.exists():
        logger.info("Running incremental ingestion...")
        try:
            with open(cache_path, "r", encoding="utf-8") as f:
                old_hashes = json.load(f)
        except Exception:
            old_hashes = {}

        deleted_files = [f for f in old_hashes if f not in current_hashes]
        modified_files = [f for f, h in current_hashes.items() if f in old_hashes and old_hashes[f] != h]
        new_files = [f for f in current_hashes if f not in old_hashes]

        for df in deleted_files + modified_files:
            vector_store.delete_by_file(df)
            if graph_store.is_available():
                graph_store.delete_file_subgraph(df)

        files_to_process = new_files + modified_files
        logger.info(f"Incremental delta: {len(new_files)} new, {len(modified_files)} modified, {len(deleted_files)} deleted")
        if not files_to_process and not deleted_files:
            logger.info("No files modified. Incremental ingestion complete.")
            vector_store.close()
            graph_store.close()
            return symbol_table, []
    else:
        # Full clean ingestion
        if graph_store.is_available():
            graph_store.clear_all()
        vector_store.delete_collection()

    # ---- PASS 1: definitions + hierarchy, across ALL files first ----
    logger.info(f"=== PASS 1: Extracting definitions and hierarchy for {len(files_to_process)} files ===")
    all_chunks: list[CodeChunk] = []
    hierarchy_edges: list[dict] = []
    inherits_edges: list[dict] = []
    imports_edges: list[dict] = []
    modules: list[dict] = []
    all_extracted_vars: set[str] = set()

    for file_rel in files_to_process:
        file_abs = str(repo / file_rel)
        file_path = file_rel

        if file_rel.endswith(".py"):
            try:
                root = parse_file(file_abs)
                source = Path(file_abs).read_bytes()
            except Exception as e:
                logger.warning(f"Failed to parse {file_path}: {e}")
                continue

            functions, classes = extract_functions_and_classes(root, source, file_path)
            variables = extract_variables(root, source, file_path)
            for v in variables:
                all_extracted_vars.add(v.name)

            chunks = extract_chunks(
                functions, classes, file_path,
                max_chunk_tokens=cfg.chunking.max_chunk_tokens,
                variables=variables,
            )
            all_chunks.extend(chunks)
            symbol_table.register(chunks)

            # Build hierarchy edges
            for c in chunks:
                if c.node_type in ("function", "class", "variable", "constant"):
                    hierarchy_edges.append({
                        "type": "file",
                        "file_path": file_path,
                        "child_id": c.chunk_id,
                    })
                elif c.node_type == "method" and c.parent_name:
                    hierarchy_edges.append({
                        "type": "class",
                        "file_path": file_path,
                        "class_name": c.parent_name,
                        "child_id": c.chunk_id,
                    })

            # Build inheritance edges
            for cls in classes:
                for base in cls.base_classes:
                    inherits_edges.append({
                        "child": cls.name,
                        "parent": base,
                        "path": file_path,
                    })

            # Build imports & modules
            imports = extract_imports(root, source, file_path)
            module_name = Path(file_path).stem
            modules.append({"name": module_name, "path": file_path})
            for imp in imports:
                imports_edges.append({"from_mod": module_name, "to_mod": imp.module})

        else:
            # Config file (.yaml, .json, .toml, .ini, .env)
            try:
                content = Path(file_abs).read_text(encoding="utf-8", errors="replace")
                chunks = config_to_chunks(file_path, content, max_chunk_tokens=cfg.chunking.max_chunk_tokens)
                all_chunks.extend(chunks)
                symbol_table.register(chunks)
                for c in chunks:
                    hierarchy_edges.append({
                        "type": "file",
                        "file_path": file_path,
                        "child_id": c.chunk_id,
                    })
            except Exception as e:
                logger.warning(f"Failed to parse config file {file_path}: {e}")

    # Batched insertion into Neo4j
    if graph_store.is_available():
        logger.info("Batch inserting graph nodes and edges into Neo4j...")
        graph_store.add_file_nodes_batch(files_to_process)
        if modules:
            graph_store.add_module_nodes_batch(modules)
        if all_chunks:
            graph_store.add_chunk_nodes_batch(all_chunks)
        if hierarchy_edges:
            graph_store.add_hierarchy_edges_batch(hierarchy_edges)
        if inherits_edges:
            graph_store.add_inherits_edges_batch(inherits_edges)
        if imports_edges:
            graph_store.add_imports_edges_batch(imports_edges)
    else:
        logger.warning("Neo4j is offline; skipping graph batch insertion.")

    # Batch embed ALL chunks into Qdrant
    logger.info(f"Embedding {len(all_chunks)} chunks...")
    if all_chunks:
        texts = [c.text for c in all_chunks]
        embeddings = embedder.embed_texts(texts)

        chunk_ids = [c.chunk_id for c in all_chunks]
        payloads = [
            {
                "name": c.name,
                "qualified_name": c.qualified_name,
                "file_path": c.file_path,
                "node_type": c.node_type,
                "artifact_type": c.artifact_type,
                "start_line": c.start_line,
                "end_line": c.end_line,
                "text": c.text,
            }
            for c in all_chunks
        ]

        vector_store.upsert_chunks(chunk_ids, embeddings, payloads)

    # ---- PASS 2: call sites and variable usages resolved against the COMPLETE symbol table ----
    logger.info("=== PASS 2: Resolving call sites and variable usages ===")
    call_records: list[dict] = []
    variable_usages_records: list[dict] = []

    for file_rel in files_to_process:
        if not file_rel.endswith(".py"):
            continue

        file_abs = str(repo / file_rel)
        file_path = file_rel

        try:
            root = parse_file(file_abs)
            source = Path(file_abs).read_bytes()
        except Exception:
            continue

        call_sites = extract_call_sites(root, source, file_path)
        file_chunks = symbol_table.get_file_chunks(file_path)

        # Build local type maps per function/method
        functions, classes = extract_functions_and_classes(root, source, file_path)
        type_maps_by_chunk: dict[str, dict[str, str]] = {}
        for func in functions:
            tmap = extract_local_type_map(func.node, source)
            for c in file_chunks:
                if c.file_path == file_path and c.start_line == func.start_line:
                    type_maps_by_chunk[c.chunk_id] = tmap
                    break
        for cls in classes:
            for method in cls.methods:
                tmap = extract_local_type_map(method.node, source)
                for c in file_chunks:
                    if c.file_path == file_path and c.start_line == method.start_line:
                        type_maps_by_chunk[c.chunk_id] = tmap
                        break

        for call in call_sites:
            caller_id = _find_caller_chunk(call, file_chunks)
            if caller_id is None:
                continue

            caller_chunk = symbol_table.get_chunk(caller_id)
            caller_class = caller_chunk.parent_name if caller_chunk else None
            tmap = type_maps_by_chunk.get(caller_id)

            resolution, target_id, conf = resolve_call(
                call, symbol_table, file_path, caller_class, type_map=tmap,
            )
            callee_ext = target_id.replace("external::", "") if resolution == "unresolved" else None
            call_records.append({
                "caller": caller_id,
                "callee": target_id if resolution != "unresolved" else None,
                "ext_name": callee_ext,
                "resolution": resolution,
                "confidence": conf,
                "line": call.line_number,
            })

        # Variable usages
        usages = extract_variable_usages(root, source, all_extracted_vars, file_path)
        for u in usages:
            for c in file_chunks:
                if c.start_line <= u.line_number <= c.end_line:
                    variable_usages_records.append({
                        "caller_id": c.chunk_id,
                        "var_name": u.variable_name,
                        "file_path": file_path,
                        "usage_type": u.usage_type,
                    })
                    break

    if graph_store.is_available():
        if call_records:
            graph_store.add_call_edges_batch(call_records)
        if variable_usages_records:
            graph_store.add_variable_edges_batch(variable_usages_records)

    # Save hash cache and chunks cache
    with open(cache_path, "w", encoding="utf-8") as f:
        json.dump(current_hashes, f, indent=2)

    chunks_cache_path = cache_dir / "chunks_cache.json"
    with open(chunks_cache_path, "w", encoding="utf-8") as f:
        json.dump([asdict(c) for c in all_chunks], f, indent=2)

    # Cleanup
    vector_store.close()
    graph_store.close()

    logger.info(f"Ingestion complete: {len(all_chunks)} chunks from {len(files_to_process)} files")
    return symbol_table, all_chunks


def build_symbol_table(repo_path: str, cfg: AppConfig) -> tuple[SymbolTable, list[CodeChunk]]:
    """Build the symbol table. Uses chunks cache if available to avoid re-parsing AST."""
    cache_dir = Path(cfg.vector_store.path).parent
    chunks_cache_path = cache_dir / "chunks_cache.json"

    if chunks_cache_path.exists():
        try:
            logger.info(f"Loading symbol table from cache: {chunks_cache_path}")
            with open(chunks_cache_path, "r", encoding="utf-8") as f:
                raw_chunks = json.load(f)
            chunks = [CodeChunk(**c) for c in raw_chunks]
            symbol_table = SymbolTable()
            symbol_table.register(chunks)
            logger.info(f"Symbol table loaded from cache: {len(chunks)} chunks")
            return symbol_table, chunks
        except Exception as e:
            logger.warning(f"Failed to load chunks cache ({e}), falling back to AST parsing...")

    repo = Path(repo_path).resolve()
    files = discover_files(str(repo), cfg.project.ignore_patterns, include_configs=True)

    symbol_table = SymbolTable()
    all_chunks: list[CodeChunk] = []

    logger.info("Building symbol table from AST...")
    for file_rel in files:
        file_abs = str(repo / file_rel)
        file_path = file_rel

        if file_rel.endswith(".py"):
            try:
                root = parse_file(file_abs)
                source = Path(file_abs).read_bytes()
            except Exception:
                continue

            functions, classes = extract_functions_and_classes(root, source, file_path)
            variables = extract_variables(root, source, file_path)
            chunks = extract_chunks(
                functions, classes, file_path,
                max_chunk_tokens=cfg.chunking.max_chunk_tokens,
                variables=variables,
            )
            all_chunks.extend(chunks)
            symbol_table.register(chunks)
        else:
            try:
                content = Path(file_abs).read_text(encoding="utf-8", errors="replace")
                chunks = config_to_chunks(file_path, content, max_chunk_tokens=cfg.chunking.max_chunk_tokens)
                all_chunks.extend(chunks)
                symbol_table.register(chunks)
            except Exception:
                continue

    logger.info(f"Symbol table built: {len(all_chunks)} chunks from {len(files)} files")
    return symbol_table, all_chunks

