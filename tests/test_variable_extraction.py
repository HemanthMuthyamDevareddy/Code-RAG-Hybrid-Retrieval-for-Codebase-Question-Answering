"""Tests for variable extraction, variable usages, and variable chunking."""

import pytest
from src.parsing import (
    parse_bytes,
    extract_variables,
    extract_variable_usages,
    extract_local_type_map,
    ExtractedVariable,
)
from src.chunker import variable_to_chunk


def test_extract_module_constants_and_variables():
    source = b'''
MAX_RETRIES = 5
api_timeout = 30.0
BASE_URL: str = "https://api.example.com"
'''
    root = parse_bytes(source)
    vars = extract_variables(root, source, "src/config.py")

    assert len(vars) == 3
    names = {v.name: v for v in vars}
    
    assert "MAX_RETRIES" in names
    assert names["MAX_RETRIES"].node_type == "constant"
    assert names["MAX_RETRIES"].value_preview == "5"

    assert "api_timeout" in names
    assert names["api_timeout"].node_type == "variable"
    assert names["api_timeout"].value_preview == "30.0"

    assert "BASE_URL" in names
    assert names["BASE_URL"].node_type == "constant"


def test_extract_class_level_attributes():
    source = b'''
class ServiceConfig:
    PORT = 8080
    host = "0.0.0.0"

    def run(self):
        pass
'''
    root = parse_bytes(source)
    vars = extract_variables(root, source, "src/service.py")

    assert len(vars) == 2
    names = {v.name: v for v in vars}

    assert "PORT" in names
    assert names["PORT"].parent_class == "ServiceConfig"
    assert names["PORT"].node_type == "constant"

    assert "host" in names
    assert names["host"].parent_class == "ServiceConfig"
    assert names["host"].node_type == "variable"


def test_extract_variable_usages_read_and_write():
    source = b'''
MAX_COUNT = 100
current_count = 0

def increment():
    current_count = 1
    total = MAX_COUNT + current_count
'''
    root = parse_bytes(source)
    known = {"MAX_COUNT", "current_count"}
    usages = extract_variable_usages(root, source, known, "src/counter.py")

    assert len(usages) >= 3
    writes = [u for u in usages if u.usage_type == "write"]
    reads = [u for u in usages if u.usage_type == "read"]

    write_names = [w.variable_name for w in writes]
    read_names = [r.variable_name for r in reads]

    assert "current_count" in write_names
    assert "MAX_COUNT" in read_names


def test_extract_local_type_map():
    source = b'''
def handle_request(client: LLMClient, req: Request):
    service = UserService()
    res = client.generate()
'''
    root = parse_bytes(source)
    func_node = root.children[0]
    tmap = extract_local_type_map(func_node, source)

    assert tmap.get("client") == "LLMClient"
    assert tmap.get("req") == "Request"
    assert tmap.get("service") == "UserService"


def test_variable_to_chunk():
    source = b'TIMEOUT = 120'
    root = parse_bytes(source)
    vars = extract_variables(root, source, "src/net.py")
    assert len(vars) == 1

    chunk = variable_to_chunk(vars[0], "src/net.py", "source")
    assert chunk.name == "TIMEOUT"
    assert chunk.node_type == "constant"
    assert "VARIABLE: TIMEOUT" in chunk.text
    assert "VALUE: 120" in chunk.text
