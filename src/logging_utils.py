"""JSONL logging utilities (§17).

Supports metadata and full logging modes.
Metadata mode: logs query, weights, strategies, chunk IDs, citations, latency.
Full mode: additionally logs the complete system and user prompts.
"""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path

logger = logging.getLogger(__name__)


def now_iso() -> str:
    """Return current UTC time in ISO format."""
    return datetime.now(timezone.utc).isoformat()


def append_jsonl(file_path: str, record: dict) -> None:
    """Append a JSON record to a JSONL file.

    Creates the file and parent directories if they don't exist.
    """
    path = Path(file_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, default=str) + "\n")


def setup_logging(log_level: str = "INFO") -> None:
    """Configure logging for the application."""
    level = getattr(logging, log_level.upper(), logging.INFO)
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
