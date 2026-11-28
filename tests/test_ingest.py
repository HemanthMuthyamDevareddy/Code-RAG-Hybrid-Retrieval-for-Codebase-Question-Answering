"""Tests for src/ingest.py — ingestion pipeline logic."""

import os
import tempfile
import pytest
from pathlib import Path
from unittest.mock import MagicMock, patch

from src.ingest import (
    discover_files,
    resolve_call,
    _find_caller_chunk,
)
from src.chunker import CodeChunk
from src.symbol_table import SymbolTable
from src.parsing import CallSite


def _make_chunk(
    chunk_id: str,
    name: str,
    qualified_name: str,
    file_path: str,
    start_line: int = 1,
    end_line: int = 10,
    parent_name: str | None = None,
) -> CodeChunk:
    return CodeChunk(
        chunk_id=chunk_id,
        text="",
        raw_code=f"def {name}(): pass",
        node_type="method" if parent_name else "function",
        name=name,
        qualified_name=qualified_name,
        file_path=file_path,
        start_line=start_line,
        end_line=end_line,
        parent_name=parent_name,
        docstring=None,
        signature=f"{name}()",
        decorators=[],
        artifact_type="source",
    )


class TestDiscoverFiles:
    def test_discovers_python_files(self, tmp_path):
        (tmp_path / "main.py").write_text("# main")
        (tmp_path / "utils.py").write_text("# utils")
        (tmp_path / "readme.md").write_text("# readme")

        files = discover_files(str(tmp_path), [])
        assert "main.py" in files
        assert "utils.py" in files
        # .md files are not .py
        assert "readme.md" not in files

    def test_ignores_patterns(self, tmp_path):
        (tmp_path / "main.py").write_text("# main")
        venv = tmp_path / "venv" / "lib"
        venv.mkdir(parents=True)
        (venv / "something.py").write_text("# venv")

        files = discover_files(str(tmp_path), ["**/venv/**"])
        assert "main.py" in files
        py_in_venv = [f for f in files if "venv" in f]
        assert len(py_in_venv) == 0

    def test_empty_directory(self, tmp_path):
        files = discover_files(str(tmp_path), [])
        assert files == []

    def test_nested_files(self, tmp_path):
        subdir = tmp_path / "src" / "package"
        subdir.mkdir(parents=True)
        (subdir / "module.py").write_text("# module")

        files = discover_files(str(tmp_path), [])
        assert any("module.py" in f for f in files)


class TestResolveCall:
    def test_exact_resolution(self):
        st = SymbolTable()
        st.register([_make_chunk("c1", "foo", "mod.foo", "src/mod.py")])

        call = CallSite(callee_name="foo", caller_chunk_id=None, line_number=5, file_path="src/other.py")
        resolution, target, conf = resolve_call(call, st, "src/other.py", None)

        assert resolution == "exact"
        assert target == "c1"
        assert conf is None

    def test_ambiguous_resolution(self):
        st = SymbolTable()
        st.register([
            _make_chunk("c1", "process", "auth.process", "src/auth.py"),
            _make_chunk("c2", "process", "api.process", "src/api.py"),
        ])

        call = CallSite(callee_name="process", caller_chunk_id=None, line_number=5, file_path="src/auth.py")
        resolution, target, conf = resolve_call(call, st, "src/auth.py", None)

        assert resolution == "inferred"
        assert conf is not None
        assert target == "c1"  # Same file preferred

    def test_unresolved(self):
        st = SymbolTable()
        st.register([_make_chunk("c1", "foo", "mod.foo", "src/mod.py")])

        call = CallSite(callee_name="unknown_func", caller_chunk_id=None, line_number=5, file_path="src/mod.py")
        resolution, target, conf = resolve_call(call, st, "src/mod.py", None)

        assert resolution == "unresolved"
        assert "external::" in target
        assert conf is None

    def test_method_call_resolution(self):
        st = SymbolTable()
        st.register([_make_chunk("c1", "validate", "auth.Service.validate", "src/auth.py", parent_name="Service")])

        call = CallSite(callee_name="self.validate", caller_chunk_id=None, line_number=5, file_path="src/auth.py")
        resolution, target, conf = resolve_call(call, st, "src/auth.py", "Service")

        assert resolution == "exact"
        assert target == "c1"

    def test_noisy_treated_as_unresolved(self):
        """Names with >3 matches should be treated as unresolved."""
        st = SymbolTable()
        st.register([
            _make_chunk(f"c{i}", "get", f"mod{i}.get", f"src/mod{i}.py")
            for i in range(5)
        ])

        call = CallSite(callee_name="get", caller_chunk_id=None, line_number=5, file_path="src/other.py")
        resolution, target, conf = resolve_call(call, st, "src/other.py", None)

        assert resolution == "unresolved"


class TestFindCallerChunk:
    def test_finds_enclosing_chunk(self):
        chunks = [
            _make_chunk("c1", "foo", "mod.foo", "test.py", 1, 10),
            _make_chunk("c2", "bar", "mod.bar", "test.py", 15, 25),
        ]

        call = CallSite(callee_name="x", caller_chunk_id=None, line_number=5, file_path="test.py")
        result = _find_caller_chunk(call, chunks)
        assert result == "c1"

    def test_no_enclosing_chunk(self):
        chunks = [
            _make_chunk("c1", "foo", "mod.foo", "test.py", 10, 20),
        ]

        call = CallSite(callee_name="x", caller_chunk_id=None, line_number=5, file_path="test.py")
        result = _find_caller_chunk(call, chunks)
        assert result is None

    def test_different_file(self):
        chunks = [
            _make_chunk("c1", "foo", "mod.foo", "other.py", 1, 10),
        ]

        call = CallSite(callee_name="x", caller_chunk_id=None, line_number=5, file_path="test.py")
        result = _find_caller_chunk(call, chunks)
        assert result is None
