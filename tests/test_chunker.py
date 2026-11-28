"""Tests for src/chunker.py — chunk construction, artifact detection, sizing."""

import pytest

from src.parsing import parse_bytes, extract_functions_and_classes
from src.chunker import (
    CodeChunk,
    detect_artifact_type,
    build_embedding_text,
    extract_chunks,
    function_to_chunk,
    class_to_chunks,
    _estimate_tokens,
)


SAMPLE_CODE = b'''
def simple_function(x: int) -> str:
    """A simple function."""
    return str(x)

class SmallClass:
    """A small class."""
    def method_a(self):
        pass
    def method_b(self):
        pass
'''


class TestDetectArtifactType:
    def test_source(self):
        assert detect_artifact_type("src/main.py") == "source"
        assert detect_artifact_type("app/views.py") == "source"

    def test_test_prefix(self):
        assert detect_artifact_type("test_main.py") == "test"

    def test_test_suffix(self):
        assert detect_artifact_type("main_test.py") == "test"

    def test_tests_directory(self):
        assert detect_artifact_type("tests/test_something.py") == "test"
        assert detect_artifact_type("tests/unit/test_foo.py") == "test"

    def test_conftest(self):
        assert detect_artifact_type("conftest.py") == "test"

    def test_config_yaml(self):
        assert detect_artifact_type("config.yaml") == "config"
        assert detect_artifact_type("settings.toml") == "config"
        assert detect_artifact_type("setup.cfg") == "config"

    def test_docs(self):
        assert detect_artifact_type("README.md") == "docs"
        assert detect_artifact_type("docs/guide.rst") == "docs"


class TestBuildEmbeddingText:
    def test_contains_all_fields(self):
        chunk = CodeChunk(
            chunk_id="test123",
            text="",
            raw_code="def foo(): pass",
            node_type="function",
            name="foo",
            qualified_name="module.foo",
            file_path="src/module.py",
            start_line=1,
            end_line=1,
            parent_name=None,
            docstring="A function",
            signature="foo()",
            decorators=["@cached"],
            artifact_type="source",
        )
        text = build_embedding_text(chunk)
        assert "FILE: src/module.py" in text
        assert "CLASS: N/A" in text
        assert "FUNCTION: foo" in text
        assert "DECORATORS: @cached" in text
        assert "SIGNATURE: foo()" in text
        assert "DOCSTRING: A function" in text
        assert "CODE:\ndef foo(): pass" in text

    def test_with_parent_class(self):
        chunk = CodeChunk(
            chunk_id="test456",
            text="",
            raw_code="def bar(self): pass",
            node_type="method",
            name="bar",
            qualified_name="module.MyClass.bar",
            file_path="src/module.py",
            start_line=5,
            end_line=5,
            parent_name="MyClass",
            docstring=None,
            signature="bar(self)",
            decorators=[],
            artifact_type="source",
        )
        text = build_embedding_text(chunk)
        assert "CLASS: MyClass" in text
        assert "DECORATORS: none" in text
        assert "DOCSTRING: " in text


class TestExtractChunks:
    def test_basic_extraction(self):
        root = parse_bytes(SAMPLE_CODE)
        functions, classes = extract_functions_and_classes(root, SAMPLE_CODE, "test.py")
        chunks = extract_chunks(functions, classes, "test.py")
        assert len(chunks) > 0

    def test_chunk_has_required_fields(self):
        root = parse_bytes(SAMPLE_CODE)
        functions, classes = extract_functions_and_classes(root, SAMPLE_CODE, "test.py")
        chunks = extract_chunks(functions, classes, "test.py")
        for chunk in chunks:
            assert chunk.chunk_id
            assert chunk.text
            assert chunk.raw_code
            assert chunk.node_type in ("function", "method", "class")
            assert chunk.name
            assert chunk.qualified_name
            assert chunk.file_path == "test.py"
            assert chunk.start_line > 0
            assert chunk.end_line >= chunk.start_line

    def test_artifact_type_assigned(self):
        root = parse_bytes(SAMPLE_CODE)
        functions, classes = extract_functions_and_classes(root, SAMPLE_CODE, "test_foo.py")
        chunks = extract_chunks(functions, classes, "test_foo.py")
        for chunk in chunks:
            assert chunk.artifact_type == "test"


class TestChunkSizing:
    def test_small_class_single_chunk(self):
        root = parse_bytes(SAMPLE_CODE)
        functions, classes = extract_functions_and_classes(root, SAMPLE_CODE, "test.py")
        cls = classes[0]
        chunks = class_to_chunks(cls, "test.py", "source", max_chunk_tokens=9999)
        # Small class should be a single chunk
        assert len(chunks) == 1
        assert chunks[0].node_type == "class"

    def test_oversized_class_split(self):
        root = parse_bytes(SAMPLE_CODE)
        functions, classes = extract_functions_and_classes(root, SAMPLE_CODE, "test.py")
        cls = classes[0]
        # Force split with tiny token limit
        chunks = class_to_chunks(cls, "test.py", "source", max_chunk_tokens=10)
        # Should split into per-method chunks
        assert len(chunks) >= 2
        for chunk in chunks:
            assert chunk.node_type == "method"
            assert chunk.parent_name == "SmallClass"

    def test_token_estimate(self):
        assert _estimate_tokens("hello world") > 0
        assert _estimate_tokens("a" * 400) == 100


class TestChunkIDs:
    def test_deterministic(self):
        root = parse_bytes(SAMPLE_CODE)
        functions, classes = extract_functions_and_classes(root, SAMPLE_CODE, "test.py")
        chunks1 = extract_chunks(functions, classes, "test.py")
        chunks2 = extract_chunks(functions, classes, "test.py")
        ids1 = [c.chunk_id for c in chunks1]
        ids2 = [c.chunk_id for c in chunks2]
        assert ids1 == ids2

    def test_unique_ids(self):
        root = parse_bytes(SAMPLE_CODE)
        functions, classes = extract_functions_and_classes(root, SAMPLE_CODE, "test.py")
        chunks = extract_chunks(functions, classes, "test.py")
        ids = [c.chunk_id for c in chunks]
        assert len(ids) == len(set(ids))
