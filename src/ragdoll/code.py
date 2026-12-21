"""Code in answers: fenced blocks, and running a function against its tests.

Coding is a skill trained into the weights; what the code must do (its
signature, example calls, the mistakes to avoid) comes from the graph. This
module checks the skill: :func:`code_blocks` finds the code an answer gives,
:func:`run_tests` runs it with ``assert`` statements in a separate Python
process and counts the ones that pass.

**Not a sandbox.** :func:`run_tests` executes the code it is given. It runs
in a child interpreter in isolated mode (``-I``: no user site, no current
directory on the path, no ``PYTHON*`` variables), in an empty temporary
directory, with an empty environment, a wall-clock timeout and (on POSIX) CPU
and memory limits; it does not stop file or network access. Run it only on
code you are willing to execute: your own model's answers or dataset
solutions you chose to trust. Every caller makes it opt-in
(``[[dataset.imports]] execute``, ``[eval] execute_code``).

Shared by ``ragdoll.dataset`` (checking reference solutions) and
``ragdoll.finetune`` (scoring answers); imports no part of ragdoll.
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
import tempfile
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from typing import Any

#: Version of the runner below; recorded with every result.
RUNNER_VERSION = "1"
#: Default seconds a whole test run may take.
DEFAULT_TIMEOUT = 10.0
#: Default address-space limit of the child (POSIX only).
DEFAULT_MEMORY_MB = 1024
#: Languages whose fenced blocks count as Python.
PYTHON_TAGS = frozenset({"", "python", "py", "python3"})

_INLINE_RE = re.compile(r"`[^`\n]+`")
_FENCE_RE = re.compile(r"^```[ \t]*([\w+.-]*)[^\n]*\n(.*?)^```[ \t]*$", re.DOTALL | re.MULTILINE)

# Runs in the child: reads {"code", "tests"} as JSON on stdin, executes the code,
# then each test in the same namespace, and prints one JSON result line.
_RUNNER = r"""
import json, sys
data = json.loads(sys.stdin.read())
out = {"load_error": None, "results": []}
namespace = {"__name__": "__ragdoll_code__"}
try:
    exec(compile(data["code"], "<answer>", "exec"), namespace)
except BaseException as exc:
    out["load_error"] = f"{type(exc).__name__}: {exc}"[:500]
else:
    for test in data["tests"]:
        try:
            exec(compile(test, "<test>", "exec"), namespace)
        except AssertionError:
            out["results"].append("failed")
        except BaseException as exc:
            out["results"].append(f"error: {type(exc).__name__}: {exc}"[:300])
        else:
            out["results"].append("passed")
sys.stdout.write("\n" + json.dumps(out) + "\n")
"""


@dataclass(frozen=True)
class CodeBlock:
    language: str
    text: str


def code_blocks(text: str) -> list[CodeBlock]:
    """Fenced code blocks (```lang ... ```) of ``text``, in order."""
    return [
        CodeBlock(m.group(1).strip().lower(), m.group(2)) for m in _FENCE_RE.finditer(text or "")
    ]


def python_code(text: str) -> str | None:
    """The Python an answer gives: its Python (or untagged) fenced blocks joined, else None."""
    blocks = [b.text for b in code_blocks(text) if b.language in PYTHON_TAGS]
    return "\n\n".join(blocks) if blocks else None


def strip_code(text: str) -> str:
    """``text`` without its fenced code blocks and inline code spans (prose only)."""
    return _INLINE_RE.sub(" ", _FENCE_RE.sub(" ", text or ""))


@dataclass(frozen=True)
class TestRun:
    """Outcome of :func:`run_tests`."""

    __test__ = False  # not a pytest test class

    tests: int
    passed: int
    #: Per test: ``passed``, ``failed`` (assertion) or ``error: <type>: <message>``.
    results: tuple[str, ...]
    #: The code itself raised before any test ran (syntax error, failing import).
    load_error: str | None = None
    timed_out: bool = False
    runner_version: str = RUNNER_VERSION

    @property
    def all_passed(self) -> bool:
        return self.tests > 0 and self.passed == self.tests

    @property
    def share(self) -> float:
        return self.passed / self.tests if self.tests else 0.0

    def to_dict(self) -> dict[str, Any]:
        return {**asdict(self), "all_passed": self.all_passed}


def _limits(memory_mb: int, cpu_seconds: int):  # pragma: no cover - runs in the child
    def apply() -> None:
        try:
            import resource
        except ImportError:
            return
        for name, value in (
            ("RLIMIT_CPU", cpu_seconds),
            ("RLIMIT_AS", memory_mb * 1024 * 1024),
            ("RLIMIT_CORE", 0),
        ):
            limit = getattr(resource, name, None)
            if limit is None:
                continue
            try:
                resource.setrlimit(limit, (value, value))
            except (ValueError, OSError):
                pass  # macOS refuses RLIMIT_AS; the timeout still applies

    return apply


def run_tests(
    code: str,
    tests: Sequence[str],
    *,
    timeout: float = DEFAULT_TIMEOUT,
    memory_mb: int = DEFAULT_MEMORY_MB,
    python: str | None = None,
) -> TestRun:
    """Run ``code`` then each test statement (e.g. ``assert f(1) == 2``) in a child Python.

    See the module docstring: this executes ``code``. A timeout fails every
    test that had not reported; so does a crash of the child.
    """
    payload = json.dumps({"code": code, "tests": list(tests)})
    with tempfile.TemporaryDirectory(prefix="ragdoll-code-") as workdir:
        try:
            proc = subprocess.run(
                [python or sys.executable, "-I", "-c", _RUNNER],
                input=payload,
                check=False,
                capture_output=True,
                text=True,
                timeout=timeout,
                cwd=workdir,
                env={},
                preexec_fn=_limits(memory_mb, max(1, int(timeout) + 1))
                if sys.platform != "win32"
                else None,
            )
        except subprocess.TimeoutExpired:
            return TestRun(len(tests), 0, ("timeout",) * len(tests), timed_out=True)
    last = proc.stdout.rstrip().rsplit("\n", 1)[-1] if proc.stdout.strip() else ""
    try:
        out = json.loads(last)
    except ValueError:
        reason = (proc.stderr.strip().splitlines() or [f"exit status {proc.returncode}"])[-1]
        return TestRun(len(tests), 0, (f"error: crashed: {reason[:200]}",) * len(tests))
    results = tuple(str(r) for r in out.get("results", ()))
    load_error = out.get("load_error")
    if load_error is not None:
        results = (f"error: {load_error}",) * len(tests)
    return TestRun(
        tests=len(tests),
        passed=sum(1 for r in results if r == "passed"),
        results=results,
        load_error=load_error,
    )
