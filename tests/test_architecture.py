"""Executable form of the AGENTS.md dependency rules."""

from __future__ import annotations

import ast
import subprocess
import sys
from pathlib import Path

import pytest

from ragdoll import paths

PACKAGE = paths.REPO_ROOT / "src" / "ragdoll"
PARTS = ("ragdoll.dataset", "ragdoll.finetune", "ragdoll.engine")

#: Module prefix -> package prefixes it must not import.
FORBIDDEN = {
    "ragdoll.engine": ("ragdoll.dataset", "ragdoll.finetune"),
    "ragdoll.finetune": ("ragdoll.dataset",),
}


def module_name(path: Path) -> str:
    parts = path.relative_to(PACKAGE.parent).with_suffix("").parts
    return ".".join(parts[:-1] if parts[-1] == "__init__" else parts)


def imported_modules(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(), filename=str(path))
    names = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            names.add(node.module)
            names.update(f"{node.module}.{alias.name}" for alias in node.names)
    return names


def under(name: str, prefix: str) -> bool:
    return name == prefix or name.startswith(prefix + ".")


MODULES = sorted(PACKAGE.rglob("*.py"))


@pytest.mark.parametrize("path", MODULES, ids=lambda p: module_name(p))
def test_dependency_direction(path):
    name = module_name(path)
    imports = imported_modules(path)
    forbidden = [f for prefix, banned in FORBIDDEN.items() if under(name, prefix) for f in banned]
    if not any(under(name, part) for part in PARTS):
        forbidden = list(PARTS)  # shared modules import no part at all
    bad = sorted(i for i in imports for f in forbidden if under(i, f))
    assert not bad, f"{name} must not import {bad}"


def test_heavy_libraries_are_not_imported_eagerly():
    modules = [module_name(p) for p in MODULES if module_name(p) != "ragdoll.smoke"]
    code = (
        "import importlib, sys\n"
        f"for m in {modules!r}: importlib.import_module(m)\n"
        "heavy = {'llama_cpp', 'torch', 'transformers'} & set(sys.modules)\n"
        "assert not heavy, heavy\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True)
