"""Manual scoring tool — answer correctness rubric (§18).

Provides a CLI for manually scoring generated answers on a 0/1/2 scale:
  0 = Wrong or irrelevant answer
  1 = Partially correct, misses key details
  2 = Fully correct and well-evidenced

Since retrieval-only metrics can't catch a generated answer that
misrepresents correctly-retrieved code, this human evaluation is essential.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def load_log_entries(log_path: str) -> list[dict]:
    """Load entries from the prompts.jsonl log."""
    entries = []
    with open(log_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                entries.append(json.loads(line))
    return entries


def score_entry(entry: dict, index: int, total: int) -> dict:
    """Interactively score a single entry."""
    print(f"\n{'=' * 60}")
    print(f"Entry {index + 1}/{total}")
    print(f"{'=' * 60}")
    print(f"\nQuery: {entry.get('query', '?')}")
    print(f"\nAnswer: {entry.get('response', {}).get('answer', '?')}")

    evidence = entry.get("response", {}).get("evidence", [])
    if evidence:
        print(f"\nEvidence:")
        for i, ev in enumerate(evidence, 1):
            print(f"  [{i}] {ev.get('file', '?')} :: {ev.get('symbol', '?')} "
                  f"(L{ev.get('lines', [0,0])[0]}-{ev.get('lines', [0,0])[1]})")

    citation_check = entry.get("citation_check", {})
    print(f"\nCitations valid: {citation_check.get('all_valid', '?')}")
    print(f"Strategies used: {entry.get('active_strategies', [])}")

    while True:
        try:
            score = int(input("\nScore (0=wrong, 1=partial, 2=correct): "))
            if score in (0, 1, 2):
                break
            print("Please enter 0, 1, or 2")
        except (ValueError, EOFError):
            print("Please enter 0, 1, or 2")

    notes = input("Notes (optional): ").strip()

    return {
        "trace_id": entry.get("id", ""),
        "query": entry.get("query", ""),
        "score": score,
        "notes": notes,
    }


def run_scoring(log_path: str, output_path: str, start_from: int = 0) -> None:
    """Run interactive manual scoring session."""
    entries = load_log_entries(log_path)

    if not entries:
        print("No entries to score.")
        return

    print(f"Loaded {len(entries)} entries from {log_path}")
    print(f"Starting from entry {start_from + 1}")
    print("\nScoring rubric:")
    print("  0 = Wrong or irrelevant answer")
    print("  1 = Partially correct, misses key details")
    print("  2 = Fully correct and well-evidenced")

    scores = []
    output = Path(output_path)

    # Load existing scores
    if output.exists():
        with open(output, "r") as f:
            for line in f:
                if line.strip():
                    scores.append(json.loads(line))
        print(f"Loaded {len(scores)} existing scores")

    try:
        for i in range(start_from, len(entries)):
            result = score_entry(entries[i], i, len(entries))
            scores.append(result)

            # Save after each entry
            with open(output, "w", encoding="utf-8") as f:
                for s in scores:
                    f.write(json.dumps(s) + "\n")

            print(f"✓ Saved (score={result['score']})")

            # Option to quit
            if i < len(entries) - 1:
                cont = input("\nContinue? (y/n/q): ").strip().lower()
                if cont in ("n", "q"):
                    break
    except KeyboardInterrupt:
        print("\n\nScoring interrupted.")

    # Print summary
    if scores:
        avg = sum(s["score"] for s in scores) / len(scores)
        dist = {0: 0, 1: 0, 2: 0}
        for s in scores:
            dist[s["score"]] += 1

        print(f"\n{'=' * 40}")
        print(f"Scoring Summary")
        print(f"{'=' * 40}")
        print(f"Total scored: {len(scores)}")
        print(f"Average: {avg:.2f}")
        print(f"Distribution: 0={dist[0]}, 1={dist[1]}, 2={dist[2]}")
        print(f"Saved to: {output_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Manual answer scoring")
    parser.add_argument(
        "--log", default="data/logs/prompts.jsonl",
        help="Path to prompts.jsonl log",
    )
    parser.add_argument(
        "--output", default="eval/manual_scores.jsonl",
        help="Output path for scores",
    )
    parser.add_argument(
        "--start", type=int, default=0,
        help="Start from entry N (0-indexed)",
    )

    args = parser.parse_args()
    run_scoring(args.log, args.output, args.start)


if __name__ == "__main__":
    main()
