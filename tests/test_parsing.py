"""Tests for src/parsing.py — tree-sitter AST extraction."""

import pytest

from src.parsing import (
    parse_bytes,
    extract_functions_and_classes,
    extract_call_sites,
    extract_imports,
)


SAMPLE_CODE = b'''
"""Module docstring."""

import os
from pathlib import Path

def top_level_function(x: int, y: str = "hello") -> bool:
    """A top-level function with type hints."""
    return True

@some_decorator
def decorated_function():
    """A decorated function."""
    pass

class MyClass(BaseClass):
    """A sample class."""

    def __init__(self, name: str):
        """Initialize."""
        self.name = name

    @staticmethod
    def static_method():
        """A static method."""
        return 42

    def regular_method(self, x: int) -> str:
        """A regular method."""
        result = top_level_function(x, "test")
        return str(result)
'''


@pytest.fixture
def parsed():
    root = parse_bytes(SAMPLE_CODE)
    return root, SAMPLE_CODE


class TestExtractFunctionsAndClasses:
    def test_extracts_top_level_functions(self, parsed):
        root, source = parsed
        functions, classes = extract_functions_and_classes(root, source, "test.py")
        func_names = [f.name for f in functions]
        assert "top_level_function" in func_names
        assert "decorated_function" in func_names

    def test_extracts_classes(self, parsed):
        root, source = parsed
        functions, classes = extract_functions_and_classes(root, source, "test.py")
        assert len(classes) == 1
        assert classes[0].name == "MyClass"

    def test_class_methods(self, parsed):
        root, source = parsed
        functions, classes = extract_functions_and_classes(root, source, "test.py")
        cls = classes[0]
        method_names = [m.name for m in cls.methods]
        assert "__init__" in method_names
        assert "static_method" in method_names
        assert "regular_method" in method_names

    def test_function_signature(self, parsed):
        root, source = parsed
        functions, classes = extract_functions_and_classes(root, source, "test.py")
        top_func = next(f for f in functions if f.name == "top_level_function")
        assert top_func.signature is not None
        assert "x: int" in top_func.signature
        assert "-> bool" in top_func.signature

    def test_docstring_extraction(self, parsed):
        root, source = parsed
        functions, classes = extract_functions_and_classes(root, source, "test.py")
        top_func = next(f for f in functions if f.name == "top_level_function")
        assert top_func.docstring is not None
        assert "top-level function" in top_func.docstring

    def test_class_docstring(self, parsed):
        root, source = parsed
        functions, classes = extract_functions_and_classes(root, source, "test.py")
        cls = classes[0]
        assert cls.docstring is not None
        assert "sample class" in cls.docstring

    def test_base_classes(self, parsed):
        root, source = parsed
        functions, classes = extract_functions_and_classes(root, source, "test.py")
        cls = classes[0]
        assert "BaseClass" in cls.base_classes

    def test_decorator_extraction(self, parsed):
        root, source = parsed
        functions, classes = extract_functions_and_classes(root, source, "test.py")
        dec_func = next(f for f in functions if f.name == "decorated_function")
        assert len(dec_func.decorators) > 0
        assert any("some_decorator" in d for d in dec_func.decorators)

    def test_method_decorator(self, parsed):
        root, source = parsed
        functions, classes = extract_functions_and_classes(root, source, "test.py")
        cls = classes[0]
        static = next(m for m in cls.methods if m.name == "static_method")
        assert len(static.decorators) > 0
        assert any("staticmethod" in d for d in static.decorators)

    def test_node_types(self, parsed):
        root, source = parsed
        functions, classes = extract_functions_and_classes(root, source, "test.py")
        for f in functions:
            assert f.node_type == "function"
        cls = classes[0]
        for m in cls.methods:
            assert m.node_type == "method"
            assert m.parent_class == "MyClass"

    def test_line_numbers(self, parsed):
        root, source = parsed
        functions, classes = extract_functions_and_classes(root, source, "test.py")
        for f in functions:
            assert f.start_line > 0
            assert f.end_line >= f.start_line


class TestExtractCallSites:
    def test_extracts_calls(self, parsed):
        root, source = parsed
        calls = extract_call_sites(root, source, "test.py")
        callee_names = [c.callee_name for c in calls]
        assert "top_level_function" in callee_names
        assert "str" in callee_names

    def test_call_line_numbers(self, parsed):
        root, source = parsed
        calls = extract_call_sites(root, source, "test.py")
        for call in calls:
            assert call.line_number > 0
            assert call.file_path == "test.py"


class TestExtractImports:
    def test_extracts_import(self, parsed):
        root, source = parsed
        imports = extract_imports(root, source, "test.py")
        modules = [i.module for i in imports]
        assert "os" in modules

    def test_extracts_from_import(self, parsed):
        root, source = parsed
        imports = extract_imports(root, source, "test.py")
        pathlib_import = next((i for i in imports if i.module == "pathlib"), None)
        assert pathlib_import is not None
        assert "Path" in pathlib_import.names


class TestEmptyInput:
    def test_empty_file(self):
        root = parse_bytes(b"")
        functions, classes = extract_functions_and_classes(root, b"", "empty.py")
        assert functions == []
        assert classes == []

    def test_comments_only(self):
        source = b"# Just a comment\n# Another comment\n"
        root = parse_bytes(source)
        functions, classes = extract_functions_and_classes(root, source, "comments.py")
        assert functions == []
        assert classes == []
