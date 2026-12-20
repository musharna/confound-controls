#!/usr/bin/env python3
"""AST-based house-rule hooks (things a line regex cannot see).

bare-replace: a statement consisting of `x.replace(<str literal>, <str literal>)`
whose result is discarded. Strings are immutable, so this is a silent no-op.
Two literals alone do not make it str.replace: a receiver bound by `import`
is a module (`os.replace("a.tmp", "a")` renames), and a keyword str.replace
does not take (`df.replace("NA", "", inplace=True)` mutates) means another
method, so neither is flagged.

defused-parseerror: a module that imports defusedxml but still catches only
`ParseError`. defusedxml signals an attack (entity expansion, DTD, external
reference) with DefusedXmlException, a ValueError subclass, NOT ParseError,
so `except ET.ParseError` lets the attack path escape unwrapped. The handler
must also name ValueError, DefusedXmlException, or Exception. A name caught
under an import alias (`from ... import ParseError as E`) is judged by the
name it was imported as.
"""

import ast
import sys
from pathlib import Path

N_REPLACE_ARGS = 2  # str.replace(old, new); the receiver and keywords decide the rest
STR_REPLACE_KWARGS = {"count"}  # the only keyword str.replace accepts (3.13+)
COVERS_DEFUSED = {"ValueError", "DefusedXmlException", "Exception", "BaseException"}


def _is_str_literal(node):
    return isinstance(node, ast.Constant) and isinstance(node.value, str)


def _module_names(tree):
    """Names bound by `import m` / `import m as a`: modules, never str values."""
    out = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            out.update((a.asname or a.name.split(".")[0]) for a in node.names)
    return out


def _can_be_str_replace(call, modules):
    recv = call.func.value
    if isinstance(recv, ast.Name) and recv.id in modules:
        return False  # os.replace(src, dst): a module function, a rename
    # A keyword str.replace rejects (inplace=, **opts) means another method.
    return all(k.arg in STR_REPLACE_KWARGS for k in call.keywords)


def bare_replace(tree):
    modules = _module_names(tree)
    for node in ast.walk(tree):
        if not isinstance(node, ast.Expr) or not isinstance(node.value, ast.Call):
            continue
        call = node.value
        if not (isinstance(call.func, ast.Attribute) and call.func.attr == "replace"):
            continue
        old_new = call.args[:2]
        literal = len(old_new) == N_REPLACE_ARGS and all(map(_is_str_literal, old_new))
        if literal and _can_be_str_replace(call, modules):
            yield node.lineno, "bare str.replace() discards its result (silent no-op)"


def _imports_defusedxml(tree):
    # Short lines on purpose: synced repos format-check at 88 AND at 100.
    for node in ast.walk(tree):
        modules = []
        if isinstance(node, ast.Import):
            modules = [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom):
            modules = [node.module or ""]
        if any(m.split(".")[0] == "defusedxml" for m in modules):
            return True
    return False


def _import_aliases(tree):
    """`from m import name as alias` -> {alias: name}."""
    out = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            out.update({a.asname: a.name for a in node.names if a.asname})
    return out


def _exc_names(handler_type, aliases):
    """Trailing names of the exception(s) an `except` clause catches, as imported."""
    nodes = handler_type.elts if isinstance(handler_type, ast.Tuple) else [handler_type]
    out = []
    for n in nodes:
        if isinstance(n, ast.Name):
            out.append(aliases.get(n.id, n.id))
        elif isinstance(n, ast.Attribute):
            out.append(n.attr)
    return out


def defused_parseerror(tree):
    if not _imports_defusedxml(tree):
        return
    aliases = _import_aliases(tree)
    for node in ast.walk(tree):
        if not isinstance(node, ast.ExceptHandler) or node.type is None:
            continue
        names = _exc_names(node.type, aliases)
        if "ParseError" in names and not COVERS_DEFUSED.intersection(names):
            msg = (
                "except ParseError with defusedxml imported: DefusedXmlException is a "
                "ValueError, not a ParseError; the attack path escapes unwrapped"
            )
            yield node.lineno, msg


CHECKS = (bare_replace, defused_parseerror)


def check_files(paths):
    rc = 0
    for p in paths:
        try:
            # Bytes, not text: ast.parse then decodes as the importer does (a
            # UTF-8 BOM, a PEP 263 coding cookie); an undecodable file is a SyntaxError.
            tree = ast.parse(Path(p).read_bytes(), filename=p)
        except SyntaxError as e:  # let ruff report syntax; do not mask it as a rule hit
            print(f"{p}: skipped (SyntaxError: {e.msg})", file=sys.stderr)
            continue
        for check in CHECKS:
            for line, msg in check(tree):
                print(f"{p}:{line}: {msg}")
                rc = 1
    return rc


if __name__ == "__main__":
    sys.exit(check_files(sys.argv[1:]))
