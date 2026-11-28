"""CLI — `python cli.py ingest ./repo`, `python cli.py ask "..."` 

Two commands:
  - ingest: index a Python repository
  - ask: ask a question about the indexed codebase
"""

from __future__ import annotations

import argparse
import json
import sys
import logging

from src.config import load_config
from src.logging_utils import setup_logging


def cmd_ingest(args) -> None:
    """Run the ingestion pipeline on a repository."""
    from src.ingest import ingest_repo

    cfg = load_config(args.config)
    setup_logging(cfg.logging.log_level)

    logger = logging.getLogger(__name__)
    incremental = getattr(args, "incremental", False)
    logger.info(f"Ingesting repository: {args.repo_path} (incremental={incremental})")

    symbol_table, chunks = ingest_repo(args.repo_path, cfg, incremental=incremental)

    print(f"\n[OK] Ingestion complete:")
    print(f"  Files indexed: {len(symbol_table.get_all_files())}")
    print(f"  Chunks created: {len(chunks)}")
    print(f"  Symbols registered: {len(symbol_table.simple_names)}")
    print(f"  Qualified names: {len(symbol_table.qualified_names)}")


def cmd_ask(args) -> None:
    """Ask a question about the indexed codebase."""
    from src.config import load_config
    from src.ingest import build_symbol_table
    from src.pipeline import Pipeline

    cfg = load_config(args.config)
    setup_logging(cfg.logging.log_level)

    logger = logging.getLogger(__name__)

    # Build symbol table from AST for current query
    repo_path = cfg.project.target_repo_path
    if args.repo:
        repo_path = args.repo

    logger.info(f"Loading repository: {repo_path}")
    symbol_table, chunks = build_symbol_table(repo_path, cfg)

    # Create pipeline
    pipeline = Pipeline(cfg=cfg, symbol_table=symbol_table)

    try:
        # Ask the question
        result = pipeline.ask(args.query)

        # Display the answer
        print("\n" + "=" * 60)
        print("ANSWER:")
        print("=" * 60)
        print(result.response.get("answer", "No answer generated"))

        # Display evidence
        evidence = result.response.get("evidence", [])
        if evidence:
            print("\nEVIDENCE:")
            print("-" * 40)
            for i, ev in enumerate(evidence, 1):
                print(f"  [{i}] {ev.get('file', '?')} :: {ev.get('symbol', '?')} "
                      f"(L{ev.get('lines', [0, 0])[0]}-{ev.get('lines', [0, 0])[1]})")

        # Display citation validity
        print(f"\nCitations valid: {result.citation_check.all_valid}")
        if result.citation_check.items:
            valid = sum(1 for i in result.citation_check.items if i.all_ok)
            total = len(result.citation_check.items)
            print(f"  {valid}/{total} citations verified")

        print(f"\nTrace ID: {result.trace_id}")
        print("=" * 60)

    finally:
        pipeline.close()


def cmd_chat(args) -> None:
    """Start an interactive multi-turn chat session with repository context."""
    from src.config import load_config
    from src.ingest import build_symbol_table
    from src.pipeline import Pipeline

    cfg = load_config(args.config)
    setup_logging("WARNING")

    repo_path = args.repo or cfg.project.target_repo_path
    print(f"\n[code-rag] Loading repository context from {repo_path}...")
    symbol_table, chunks = build_symbol_table(repo_path, cfg)
    pipeline = Pipeline(cfg=cfg, symbol_table=symbol_table)

    print(f"[code-rag] Ready ({len(chunks)} chunks, {len(symbol_table.simple_names)} symbols).")
    print("Type your questions below. Type 'exit' or 'quit' to end.\n" + "=" * 60)

    history: list[tuple[str, str]] = []
    try:
        while True:
            try:
                query = input("\ncode-rag > ").strip()
            except (EOFError, KeyboardInterrupt):
                print("\nGoodbye!")
                break

            if not query:
                continue
            if query.lower() in ("exit", "quit", "q"):
                print("Goodbye!")
                break

            effective_query = query
            if history:
                last_q, last_a = history[-1]
                effective_query = f"Previous context: User asked '{last_q}' and got '{last_a[:150]}...'. Current question: {query}"

            result = pipeline.ask(effective_query)
            answer = result.response.get("answer", "No answer generated")
            print(f"\n{answer}")

            evidence = result.response.get("evidence", [])
            if evidence:
                print("\nEvidence:")
                for ev in evidence:
                    print(f"  * {ev.get('file', '?')} :: {ev.get('symbol', '?')} (L{ev.get('lines', [0, 0])[0]}-{ev.get('lines', [0, 0])[1]})")

            history.append((query, answer))
            if len(history) > 3:
                history.pop(0)
    finally:
        pipeline.close()


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="code-rag",
        description="Code-Aware RAG Assistant — ask questions about Python codebases",
    )
    parser.add_argument(
        "--config", default="config.yaml",
        help="Path to config.yaml (default: config.yaml)",
    )

    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    # ingest command
    ingest_parser = subparsers.add_parser("ingest", help="Index a repository")
    ingest_parser.add_argument("repo_path", help="Path to the repository to index")
    ingest_parser.add_argument(
        "--incremental", action="store_true",
        help="Only re-index new or modified files",
    )
    ingest_parser.set_defaults(func=cmd_ingest)

    # ask command
    ask_parser = subparsers.add_parser("ask", help="Ask a question about the codebase")
    ask_parser.add_argument("query", help="The question to ask")
    ask_parser.add_argument("--repo", default=None, help="Override repo path from config")
    ask_parser.set_defaults(func=cmd_ask)

    # chat command
    chat_parser = subparsers.add_parser("chat", help="Start an interactive multi-turn chat session")
    chat_parser.add_argument("--repo", default=None, help="Override repo path from config")
    chat_parser.set_defaults(func=cmd_chat)

    args = parser.parse_args()

    if args.command is None:
        parser.print_help()
        sys.exit(1)

    args.func(args)


if __name__ == "__main__":
    main()
