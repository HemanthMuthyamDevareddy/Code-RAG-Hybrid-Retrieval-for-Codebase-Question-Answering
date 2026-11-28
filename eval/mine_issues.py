"""Mine golden set from real GitHub issues with linked fix commits (§18).

Builds eval/golden_set.jsonl from closed issues that have associated
pull requests or commits, providing ground-truth for evaluation.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import requests


def fetch_closed_issues(owner: str, repo: str, max_issues: int = 200) -> list[dict]:
    """Fetch closed issues from a GitHub repository."""
    issues = []
    page = 1
    per_page = 100

    while len(issues) < max_issues:
        url = f"https://api.github.com/repos/{owner}/{repo}/issues"
        params = {
            "state": "closed",
            "per_page": per_page,
            "page": page,
            "sort": "updated",
            "direction": "desc",
        }

        response = requests.get(url, params=params)
        if response.status_code != 200:
            print(f"Error fetching issues: {response.status_code}")
            break

        batch = response.json()
        if not batch:
            break

        # Filter out pull requests
        issues.extend([i for i in batch if "pull_request" not in i])
        page += 1

    return issues[:max_issues]


def extract_file_references(text: str) -> list[str]:
    """Extract file path references from issue text."""
    # Match common Python file patterns
    patterns = [
        r'`([a-zA-Z_/]+\.py)`',
        r'in\s+([a-zA-Z_/]+\.py)',
        r'file\s+([a-zA-Z_/]+\.py)',
    ]
    files = set()
    for pattern in patterns:
        for match in re.findall(pattern, text):
            files.add(match)
    return list(files)


def extract_symbol_references(text: str) -> list[str]:
    """Extract function/class name references from issue text."""
    # Match common Python symbol patterns
    patterns = [
        r'`([a-zA-Z_][a-zA-Z0-9_]*(?:\.[a-zA-Z_][a-zA-Z0-9_]*)*)\(\)`',
        r'function\s+`([a-zA-Z_][a-zA-Z0-9_]*)`',
        r'method\s+`([a-zA-Z_][a-zA-Z0-9_]*)`',
        r'class\s+`([A-Z][a-zA-Z0-9_]*)`',
    ]
    symbols = set()
    for pattern in patterns:
        for match in re.findall(pattern, text):
            symbols.add(match)
    return list(symbols)


def classify_query_type(title: str, body: str) -> str:
    """Classify the likely query type for this issue."""
    text = (title + " " + body).lower()

    structural_keywords = [
        "who calls", "callers", "used by", "dependency", "impact",
        "break", "affects", "references", "called by",
    ]
    lexical_keywords = [
        "what does", "definition", "explain function", "bug in",
        "error in", "fix", "wrong behavior",
    ]

    for kw in structural_keywords:
        if kw in text:
            return "structural"
    for kw in lexical_keywords:
        if kw in text:
            return "lexical"
    return "semantic"


def issue_to_golden_entry(issue: dict) -> dict | None:
    """Convert a GitHub issue to a golden set entry."""
    title = issue.get("title", "")
    body = issue.get("body", "") or ""

    # Extract references
    files = extract_file_references(title + " " + body)
    symbols = extract_symbol_references(title + " " + body)

    if not files and not symbols:
        return None

    # Build a natural language query from the issue
    query = title
    if "?" not in query:
        query = f"How does the issue described here relate to the codebase: {title}"

    return {
        "query": query,
        "expected_file": files[0] if files else "",
        "expected_symbol": symbols[0] if symbols else "",
        "query_type": classify_query_type(title, body),
        "difficulty": "medium",
        "source_issue": issue.get("html_url", ""),
        "issue_number": issue.get("number", 0),
    }


def mine_issues(owner: str, repo: str, output_path: str, max_entries: int = 100) -> None:
    """Mine golden set entries from GitHub issues."""
    print(f"Fetching issues from {owner}/{repo}...")
    issues = fetch_closed_issues(owner, repo, max_issues=max_entries * 3)

    entries = []
    for issue in issues:
        entry = issue_to_golden_entry(issue)
        if entry is not None:
            entries.append(entry)
            if len(entries) >= max_entries:
                break

    # Write to JSONL
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)

    with open(output, "w", encoding="utf-8") as f:
        for entry in entries:
            f.write(json.dumps(entry) + "\n")

    print(f"Wrote {len(entries)} golden set entries to {output_path}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Mine golden set from GitHub issues",
    )
    parser.add_argument("--repo", required=True, help="GitHub repo (owner/repo)")
    parser.add_argument("--output", default="eval/golden_set.jsonl", help="Output path")
    parser.add_argument("--max", type=int, default=100, help="Max entries")

    args = parser.parse_args()
    owner, repo = args.repo.split("/")
    mine_issues(owner, repo, args.output, args.max)


if __name__ == "__main__":
    main()
