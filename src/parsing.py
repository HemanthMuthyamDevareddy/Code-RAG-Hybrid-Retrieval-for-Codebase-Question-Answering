"""Tree-sitter setup and direct AST walk for Python.

Direct AST walk (no query files) — walks function_definition,
class_definition, and decorated_definition nodes via tree-sitter-python.
Extracts decorators, signatures, docstrings, call sites, imports,
and inheritance from the AST (§4, §5 of the spec).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import tree_sitter_python as tspython
from tree_sitter import Language, Parser, Node


# ---------------------------------------------------------------------------
# Language / parser singleton
# ---------------------------------------------------------------------------

PY_LANGUAGE = Language(tspython.language())

_parser: Parser | None = None


def get_parser() -> Parser:
    """Return a cached tree-sitter parser for Python."""
    global _parser
    if _parser is None:
        _parser = Parser(PY_LANGUAGE)
    return _parser


def parse_file(file_path: str) -> Node:
    """Parse a Python file and return the root node."""
    source = Path(file_path).read_bytes()
    parser = get_parser()
    tree = parser.parse(source)
    return tree.root_node


def parse_bytes(source: bytes) -> Node:
    """Parse Python source bytes and return the root node."""
    parser = get_parser()
    tree = parser.parse(source)
    return tree.root_node


# ---------------------------------------------------------------------------
# AST extraction helpers
# ---------------------------------------------------------------------------

@dataclass
class ExtractedFunction:
    """A function/method extracted from the AST."""
    name: str
    node: Node
    start_line: int
    end_line: int
    signature: str | None
    docstring: str | None
    decorators: list[str]
    parent_class: str | None  # None for top-level functions
    raw_code: str
    node_type: str  # "function" | "method"


@dataclass
class ExtractedClass:
    """A class extracted from the AST."""
    name: str
    node: Node
    start_line: int
    end_line: int
    docstring: str | None
    decorators: list[str]
    base_classes: list[str]
    methods: list[ExtractedFunction]
    raw_code: str


@dataclass
class ExtractedVariable:
    """A module-level or class-level variable/constant."""
    name: str
    node: Node
    start_line: int
    end_line: int
    parent_class: str | None  # None for module-level variables
    raw_code: str
    value_preview: str | None
    node_type: str  # "constant" | "variable"


@dataclass
class VariableUsage:
    """A read or write of a variable."""
    variable_name: str
    usage_type: str  # "read" | "write"
    caller_chunk_id: str | None  # set during ingestion pass 2
    line_number: int
    file_path: str


@dataclass
class CallSite:
    """A function/method call found in source code."""
    callee_name: str
    caller_chunk_id: str | None  # set during ingestion pass 2
    line_number: int
    file_path: str


@dataclass
class ImportInfo:
    """An import statement."""
    module: str
    names: list[str]  # empty for "import X", populated for "from X import a, b"
    file_path: str


def _node_text(node: Node, source: bytes) -> str:
    """Extract text from a node."""
    return source[node.start_byte:node.end_byte].decode("utf-8", errors="replace")


def _extract_docstring(body_node: Node, source: bytes) -> str | None:
    """Extract the docstring from the first expression_statement > string in a body."""
    if body_node is None:
        return None
    for child in body_node.children:
        if child.type == "expression_statement":
            for sub in child.children:
                if sub.type == "string":
                    text = _node_text(sub, source)
                    # Strip quotes
                    for q in ('"""', "'''", '"', "'"):
                        if text.startswith(q) and text.endswith(q):
                            return text[len(q):-len(q)].strip()
                    return text
            break  # Only check first expression_statement
        elif child.type == "comment":
            continue
        else:
            break
    return None


def _extract_signature(node: Node, source: bytes) -> str | None:
    """Extract function signature: name(params) -> return_type."""
    name_node = node.child_by_field_name("name")
    params_node = node.child_by_field_name("parameters")
    return_type_node = node.child_by_field_name("return_type")

    if name_node is None or params_node is None:
        return None

    name = _node_text(name_node, source)
    params = _node_text(params_node, source)
    sig = f"{name}{params}"

    if return_type_node is not None:
        ret = _node_text(return_type_node, source)
        sig += f" -> {ret}"

    return sig


def _extract_decorators(node: Node, source: bytes) -> list[str]:
    """Extract decorator strings from a decorated_definition or direct decorator children."""
    decorators = []

    # If the parent is a decorated_definition, get decorators from there
    parent = node.parent
    if parent is not None and parent.type == "decorated_definition":
        for child in parent.children:
            if child.type == "decorator":
                decorators.append(_node_text(child, source))
    return decorators


def _extract_base_classes(node: Node, source: bytes) -> list[str]:
    """Extract base class names from a class_definition's argument_list."""
    bases = []
    arg_list = node.child_by_field_name("superclasses")
    if arg_list is not None:
        for child in arg_list.children:
            if child.type in ("identifier", "attribute"):
                bases.append(_node_text(child, source))
    return bases


def _get_body_node(node: Node) -> Node | None:
    """Get the block/body child of a function/class definition."""
    return node.child_by_field_name("body")


def extract_functions_and_classes(
    root: Node, source: bytes, file_path: str
) -> tuple[list[ExtractedFunction], list[ExtractedClass]]:
    """Walk the AST and extract all functions, methods, and classes.

    This is a direct walk — no query files. Handles:
    - Top-level functions (node_type="function")
    - Classes and their methods (node_type="method")
    - Decorated definitions (unwraps to get the inner definition)
    """
    functions: list[ExtractedFunction] = []
    classes: list[ExtractedClass] = []

    def _process_function(node: Node, parent_class: str | None = None) -> ExtractedFunction:
        name_node = node.child_by_field_name("name")
        name = _node_text(name_node, source) if name_node else "<anonymous>"
        body = _get_body_node(node)

        return ExtractedFunction(
            name=name,
            node=node,
            start_line=node.start_point[0] + 1,
            end_line=node.end_point[0] + 1,
            signature=_extract_signature(node, source),
            docstring=_extract_docstring(body, source),
            decorators=_extract_decorators(node, source),
            parent_class=parent_class,
            raw_code=_node_text(node, source),
            node_type="method" if parent_class else "function",
        )

    def _process_class(node: Node) -> ExtractedClass:
        name_node = node.child_by_field_name("name")
        name = _node_text(name_node, source) if name_node else "<anonymous>"
        body = _get_body_node(node)

        methods: list[ExtractedFunction] = []
        if body:
            for child in body.children:
                actual = child
                if child.type == "decorated_definition":
                    for sub in child.children:
                        if sub.type == "function_definition":
                            actual = sub
                            break
                if actual.type == "function_definition":
                    func = _process_function(actual, parent_class=name)
                    # If decorated, adjust start line to include decorators
                    if child.type == "decorated_definition":
                        func = ExtractedFunction(
                            name=func.name,
                            node=func.node,
                            start_line=child.start_point[0] + 1,
                            end_line=func.end_line,
                            signature=func.signature,
                            docstring=func.docstring,
                            decorators=_extract_decorators(actual, source),
                            parent_class=func.parent_class,
                            raw_code=_node_text(child, source),
                            node_type=func.node_type,
                        )
                    methods.append(func)

        return ExtractedClass(
            name=name,
            node=node,
            start_line=node.start_point[0] + 1,
            end_line=node.end_point[0] + 1,
            docstring=_extract_docstring(body, source),
            decorators=_extract_decorators(node, source),
            base_classes=_extract_base_classes(node, source),
            methods=methods,
            raw_code=_node_text(node, source),
        )

    def walk(node: Node) -> None:
        for child in node.children:
            actual = child
            if child.type == "decorated_definition":
                for sub in child.children:
                    if sub.type in ("function_definition", "class_definition"):
                        actual = sub
                        break

            if actual.type == "function_definition" and actual.parent and actual.parent.type != "block":
                # Top-level function (not inside a class body block)
                func = _process_function(actual)
                if child.type == "decorated_definition":
                    func = ExtractedFunction(
                        name=func.name,
                        node=func.node,
                        start_line=child.start_point[0] + 1,
                        end_line=func.end_line,
                        signature=func.signature,
                        docstring=func.docstring,
                        decorators=_extract_decorators(actual, source),
                        parent_class=func.parent_class,
                        raw_code=_node_text(child, source),
                        node_type=func.node_type,
                    )
                functions.append(func)

            elif actual.type == "class_definition":
                cls = _process_class(actual)
                if child.type == "decorated_definition":
                    cls = ExtractedClass(
                        name=cls.name,
                        node=cls.node,
                        start_line=child.start_point[0] + 1,
                        end_line=cls.end_line,
                        docstring=cls.docstring,
                        decorators=_extract_decorators(actual, source),
                        base_classes=cls.base_classes,
                        methods=cls.methods,
                        raw_code=_node_text(child, source),
                    )
                classes.append(cls)
                # Methods already extracted inside _process_class

    walk(root)
    return functions, classes


def extract_call_sites(root: Node, source: bytes, file_path: str) -> list[CallSite]:
    """Extract all function/method call sites from the AST.

    Walks the tree looking for `call` nodes, extracts the callee name.
    """
    calls: list[CallSite] = []

    def walk(node: Node) -> None:
        if node.type == "call":
            func_node = node.child_by_field_name("function")
            if func_node is not None:
                callee = _node_text(func_node, source)
                # For attribute access like obj.method(), extract just the method name
                # but keep the full form for resolution
                calls.append(CallSite(
                    callee_name=callee,
                    caller_chunk_id=None,  # Set in pass 2
                    line_number=node.start_point[0] + 1,
                    file_path=file_path,
                ))
        for child in node.children:
            walk(child)

    walk(root)
    return calls


def extract_imports(root: Node, source: bytes, file_path: str) -> list[ImportInfo]:
    """Extract import statements from the AST."""
    imports: list[ImportInfo] = []

    for child in root.children:
        if child.type == "import_statement":
            # import X, Y
            names = []
            for sub in child.children:
                if sub.type == "dotted_name":
                    names.append(_node_text(sub, source))
            for name in names:
                imports.append(ImportInfo(module=name, names=[], file_path=file_path))

        elif child.type == "import_from_statement":
            # from X import a, b
            module = None
            names = []
            for sub in child.children:
                if sub.type == "dotted_name" and module is None:
                    module = _node_text(sub, source)
                elif sub.type == "dotted_name":
                    names.append(_node_text(sub, source))
                elif sub.type == "import_from_specifier" or sub.type == "aliased_import":
                    name_node = sub.child_by_field_name("name")
                    if name_node:
                        names.append(_node_text(name_node, source))
                    elif sub.type == "import_from_specifier":
                        names.append(_node_text(sub, source))
            if module:
                imports.append(ImportInfo(module=module, names=names, file_path=file_path))

    return imports


def extract_variables(root: Node, source: bytes, file_path: str) -> list[ExtractedVariable]:
    """Extract module-level and class-level variables/constants from the AST."""
    variables: list[ExtractedVariable] = []

    def _extract_from_assignment(assign_node: Node, parent_class: str | None = None) -> None:
        left = assign_node.child_by_field_name("left")
        right = assign_node.child_by_field_name("right")
        if left is not None and left.type == "identifier":
            name = _node_text(left, source)
            val_preview = _node_text(right, source)[:100] if right is not None else None
            is_const = name.isupper() and len(name) > 1
            variables.append(ExtractedVariable(
                name=name,
                node=assign_node,
                start_line=assign_node.start_point[0] + 1,
                end_line=assign_node.end_point[0] + 1,
                parent_class=parent_class,
                raw_code=_node_text(assign_node, source),
                value_preview=val_preview,
                node_type="constant" if is_const else "variable",
            ))

    for child in root.children:
        actual = child
        if child.type == "decorated_definition":
            for sub in child.children:
                if sub.type in ("function_definition", "class_definition"):
                    actual = sub
                    break

        if actual.type == "expression_statement":
            for sub in actual.children:
                if sub.type in ("assignment", "augmented_assignment"):
                    _extract_from_assignment(sub, parent_class=None)

        elif actual.type == "class_definition":
            cls_name_node = actual.child_by_field_name("name")
            cls_name = _node_text(cls_name_node, source) if cls_name_node else "UnknownClass"
            body = _get_body_node(actual)
            if body:
                for b_child in body.children:
                    if b_child.type == "expression_statement":
                        for sub in b_child.children:
                            if sub.type in ("assignment", "augmented_assignment"):
                                _extract_from_assignment(sub, parent_class=cls_name)

    return variables


def extract_variable_usages(
    root: Node,
    source: bytes,
    known_variables: set[str],
    file_path: str,
) -> list[VariableUsage]:
    """Extract reads and writes of known variables."""
    usages: list[VariableUsage] = []
    if not known_variables:
        return usages

    def walk(node: Node) -> None:
        if node.type == "identifier":
            name = _node_text(node, source)
            if name in known_variables:
                parent = node.parent
                if parent is not None:
                    # Skip definitions / declarations
                    if parent.type in ("function_definition", "class_definition") and parent.child_by_field_name("name") == node:
                        pass
                    elif parent.type in ("parameters", "typed_parameter", "default_parameter"):
                        pass
                    elif parent.type == "attribute" and parent.child_by_field_name("attribute") == node:
                        pass
                    elif parent.type == "keyword_argument":
                        pass
                    elif parent.type in ("import_statement", "import_from_statement", "dotted_name"):
                        pass
                    else:
                        is_write = (
                            parent.type in ("assignment", "augmented_assignment") and
                            parent.child_by_field_name("left") == node
                        )
                        usages.append(VariableUsage(
                            variable_name=name,
                            usage_type="write" if is_write else "read",
                            caller_chunk_id=None,
                            line_number=node.start_point[0] + 1,
                            file_path=file_path,
                        ))

        for child in node.children:
            walk(child)

    walk(root)
    return usages


def extract_local_type_map(func_node: Node, source: bytes) -> dict[str, str]:
    """Extract local variable name -> type name mappings from parameter annotations and assignments."""
    type_map: dict[str, str] = {}

    params_node = func_node.child_by_field_name("parameters")
    if params_node:
        for child in params_node.children:
            if child.type == "typed_parameter":
                name_node = child.child_by_field_name("name") or (child.children[0] if child.children else None)
                type_node = child.child_by_field_name("type")
                if name_node and type_node:
                    var_name = _node_text(name_node, source)
                    type_name = _node_text(type_node, source).strip()
                    type_map[var_name] = type_name

    body_node = _get_body_node(func_node)
    if body_node:
        def walk_body(node: Node) -> None:
            if node.type == "assignment":
                left = node.child_by_field_name("left")
                right = node.child_by_field_name("right")
                if left and left.type == "identifier" and right and right.type == "call":
                    fn = right.child_by_field_name("function")
                    if fn and fn.type == "identifier":
                        type_map[_node_text(left, source)] = _node_text(fn, source)
            for ch in node.children:
                walk_body(ch)

        walk_body(body_node)

    return type_map

