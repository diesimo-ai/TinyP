"""Enforce TinyP's architectural invariants.

Run locally or in CI:

    python scripts/check_invariants.py

Checks are AST-based rather than grep-based on purpose: several docstrings quote
the very patterns being banned in order to explain why they were dropped, and a
textual search cannot tell prose from code.

Invariants:

1. **Offline-first** — only ``scripts/`` may perform network I/O. Nothing
   reachable from ``import tinyp`` is allowed to download anything.
2. **Security patterns stay dropped** — the source notebook disables TLS
   verification globally and relies on permissive unpickling. Neither may
   come back.
"""
import ast
import pathlib
import sys
from typing import List, Tuple

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent

# Names that reach the network. `download=True` is torchvision's dataset flag.
NETWORK_NAMES = {"urlretrieve", "urlopen", "urlopen2", "get", "post"}
NETWORK_MODULES = {"requests", "urllib", "httpx"}

# Attribute whose assignment disables certificate verification process-wide.
TLS_BYPASS_ATTR = "_create_default_https_context"

# Directories allowed to touch the network.
NETWORK_ALLOWED = ("scripts",)

# Build artefacts, plus `references/` and `resources/`, which hold upstream
# course material rather than TinyP source and are not expected to parse.
SKIP_DIRS = {
    ".venv", ".git", "build", "dist", "__pycache__", "node_modules",
    "references", "resources",
}


def _python_files() -> List[pathlib.Path]:
    return [
        path for path in REPO_ROOT.rglob("*.py")
        if not SKIP_DIRS & set(path.relative_to(REPO_ROOT).parts)
    ]


def _rel(path: pathlib.Path) -> str:
    return str(path.relative_to(REPO_ROOT))


def _is_network_allowed(path: pathlib.Path) -> bool:
    return path.relative_to(REPO_ROOT).parts[0] in NETWORK_ALLOWED


def check_offline_first(path: pathlib.Path, tree: ast.AST) -> List[Tuple[int, str]]:
    """Flag network calls in modules that must stay offline."""
    if _is_network_allowed(path):
        return []

    problems = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            func = node.func
            # bare urlretrieve(...) / urlopen(...)
            if isinstance(func, ast.Name) and func.id in NETWORK_NAMES:
                problems.append((node.lineno, f"calls {func.id}()"))
            # requests.get(...) / urllib.request.urlretrieve(...)
            elif isinstance(func, ast.Attribute):
                root = func
                while isinstance(root, ast.Attribute):
                    root = root.value
                if isinstance(root, ast.Name) and root.id in NETWORK_MODULES:
                    problems.append((node.lineno, f"calls {root.id}.{func.attr}()"))
            # torchvision dataset download
            for keyword in node.keywords:
                if keyword.arg == "download" and \
                        isinstance(keyword.value, ast.Constant) and \
                        keyword.value.value is True:
                    problems.append((node.lineno, "passes download=True"))
    return problems


def check_dropped_security_patterns(path: pathlib.Path,
                                    tree: ast.AST) -> List[Tuple[int, str]]:
    """Flag the two lab patterns deliberately not carried over."""
    problems = []
    for node in ast.walk(tree):
        # ssl._create_default_https_context = ssl._create_unverified_context
        if isinstance(node, ast.Attribute) and node.attr == TLS_BYPASS_ATTR:
            problems.append((node.lineno, "disables TLS verification globally"))
        if isinstance(node, ast.Call):
            for keyword in node.keywords:
                if keyword.arg == "weights_only" and \
                        isinstance(keyword.value, ast.Constant) and \
                        keyword.value.value is False:
                    problems.append((node.lineno, "passes weights_only=False"))
    return problems


CHECKS = (
    ("offline-first", check_offline_first),
    ("dropped security patterns", check_dropped_security_patterns),
)


Parsed = List[Tuple[pathlib.Path, ast.AST]]
Broken = List[Tuple[pathlib.Path, str]]


def _parse_all() -> Tuple[Parsed, Broken]:
    """Parse every source file. Unparseable source is a failure, not a skip —
    silently ignoring it would let a violation hide behind a syntax error."""
    parsed, broken = [], []
    for path in _python_files():
        try:
            parsed.append(
                (path, ast.parse(path.read_text(encoding="utf-8"), filename=str(path)))
            )
        except SyntaxError as exc:
            broken.append((path, f"line {exc.lineno}: {exc.msg}"))
    return parsed, broken


def main() -> int:
    parsed, broken = _parse_all()

    failures = len(broken)
    for path, why in broken:
        print(f"::error file={_rel(path)}::cannot parse {_rel(path)} — {why}")

    for name, check in CHECKS:
        found = []
        for path, tree in parsed:
            found.extend((path, lineno, why) for lineno, why in check(path, tree))
        if found:
            failures += len(found)
            for path, lineno, why in found:
                print(f"::error file={_rel(path)},line={lineno}::"
                      f"{name}: {_rel(path)}:{lineno} {why}")
        else:
            print(f"  ok  {name}")
    if failures:
        print(f"\n{failures} invariant violation(s)")
        return 1
    print("\nall invariants hold")
    return 0


if __name__ == "__main__":
    sys.exit(main())
