"""Tests for src/logging_utils.py — JSONL logging, ISO timestamps, log setup."""

import json
import os
import pytest
from datetime import datetime, timezone
from pathlib import Path

from src.logging_utils import now_iso, append_jsonl, setup_logging


class TestNowISO:
    def test_returns_string(self):
        result = now_iso()
        assert isinstance(result, str)

    def test_valid_iso_format(self):
        result = now_iso()
        # Should be parseable as ISO datetime
        parsed = datetime.fromisoformat(result)
        assert parsed is not None

    def test_utc_timezone(self):
        result = now_iso()
        parsed = datetime.fromisoformat(result)
        assert parsed.tzinfo == timezone.utc

    def test_roughly_current_time(self):
        before = datetime.now(timezone.utc)
        result = now_iso()
        after = datetime.now(timezone.utc)
        parsed = datetime.fromisoformat(result)
        assert before <= parsed <= after


class TestAppendJSONL:
    def test_creates_file(self, tmp_path):
        file_path = str(tmp_path / "test.jsonl")
        record = {"key": "value", "number": 42}
        append_jsonl(file_path, record)

        assert Path(file_path).exists()
        with open(file_path) as f:
            line = f.readline()
            data = json.loads(line)
            assert data["key"] == "value"
            assert data["number"] == 42

    def test_appends_multiple_records(self, tmp_path):
        file_path = str(tmp_path / "test.jsonl")
        append_jsonl(file_path, {"a": 1})
        append_jsonl(file_path, {"b": 2})
        append_jsonl(file_path, {"c": 3})

        with open(file_path) as f:
            lines = f.readlines()
            assert len(lines) == 3
            assert json.loads(lines[0])["a"] == 1
            assert json.loads(lines[1])["b"] == 2
            assert json.loads(lines[2])["c"] == 3

    def test_creates_parent_directories(self, tmp_path):
        file_path = str(tmp_path / "deep" / "nested" / "dir" / "test.jsonl")
        append_jsonl(file_path, {"key": "value"})
        assert Path(file_path).exists()

    def test_handles_non_serializable_with_default_str(self, tmp_path):
        """Non-serializable values should be converted to strings via default=str."""
        file_path = str(tmp_path / "test.jsonl")
        record = {"time": datetime(2025, 1, 1, tzinfo=timezone.utc), "data": "hello"}
        append_jsonl(file_path, record)

        with open(file_path) as f:
            data = json.loads(f.readline())
            assert isinstance(data["time"], str)
            assert data["data"] == "hello"

    def test_each_line_ends_with_newline(self, tmp_path):
        file_path = str(tmp_path / "test.jsonl")
        append_jsonl(file_path, {"key": "value"})

        with open(file_path) as f:
            content = f.read()
            assert content.endswith("\n")

    def test_empty_record(self, tmp_path):
        file_path = str(tmp_path / "test.jsonl")
        append_jsonl(file_path, {})

        with open(file_path) as f:
            data = json.loads(f.readline())
            assert data == {}

    def test_nested_record(self, tmp_path):
        file_path = str(tmp_path / "test.jsonl")
        record = {
            "outer": {"inner": {"deep": [1, 2, 3]}},
            "list": [{"a": 1}, {"b": 2}],
        }
        append_jsonl(file_path, record)

        with open(file_path) as f:
            data = json.loads(f.readline())
            assert data["outer"]["inner"]["deep"] == [1, 2, 3]


class TestSetupLogging:
    def test_sets_info_level(self):
        """Should not raise with valid log level."""
        setup_logging("INFO")

    def test_sets_debug_level(self):
        setup_logging("DEBUG")

    def test_case_insensitive(self):
        setup_logging("info")
        setup_logging("debug")
        setup_logging("WARNING")

    def test_invalid_level_defaults_to_info(self):
        """Invalid log level should not crash — defaults to INFO."""
        setup_logging("NONEXISTENT")
