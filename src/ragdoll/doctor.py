"""What this checkout can run: an inventory of the environment (reads only).

    python -m ragdoll.doctor [--json]

Checks, without importing heavy libraries, loading a model or touching the
network, the pieces each part of ragdoll needs and reports them as a table
(or JSON with ``--json``):

``python``        the interpreter (>= 3.11)
``runs``          the run-output directory (``RAGDOLL_RUNS_DIR``) is writable
``git``           ragdoll is a SHA-1 repository (the cheetah submodule needs it)
``dev``           pytest and ruff
``gguf``          llama-cpp-python (local inference, evaluation, the engine)
``ml``            torch, transformers, peft, accelerate (training, export)
``reference-gguf`` the quantized reference model file, its size and clone commit
``base-model``    the BF16 checkpoint: config and every weight shard downloaded
``cheetah``       the cheetah submodule, its built server and the Python client
``llama.cpp``     ``convert_hf_to_gguf.py`` and a built ``llama-quantize`` (export)
``go``            the Go toolchain (to build the cheetah server)
``imports``       downloaded source datasets under ``thirds/datasets/``
``releases``      committed dataset releases under ``datasets/``

Each check is ``ok``, ``missing`` (optional piece not there: what needs it is
named) or ``error`` (something present but broken, e.g. a Git LFS pointer
where a model file should be, or an unusable interpreter or run directory).
Every check says how to fix it. Exit status: 0 no ``error``, 1 otherwise.
"""

from __future__ import annotations

import argparse
import importlib.metadata
import importlib.util
import json
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path

from ragdoll import paths

OK, MISSING, ERROR = "ok", "missing", "error"
#: First bytes of a Git LFS pointer file (a download that did not happen).
LFS_POINTER = b"version https://git-lfs.github.com/spec/v1"
#: Downloaded source dataset files ragdoll's importers read (docs/DATASETS_NEXT.md).
IMPORT_FILES = {
    "musique": ("musique_ans_v1.0_train.jsonl", "musique_ans_v1.0_dev.jsonl"),
    "kqapro": ("kb.json", "train.json", "val.json"),
    "opc-sft-stage2": ("educational_instruct/train-00000-of-00001.parquet",),
}
SETUP = "scripts/setup_env.sh"


@dataclass(frozen=True)
class Check:
    name: str
    status: str
    detail: str
    #: What the piece is needed for.
    needed_for: str
    #: How to get or repair it (empty when ``ok``).
    fix: str = ""


def is_lfs_pointer(path: Path) -> bool:
    try:
        with path.open("rb") as handle:
            return handle.read(len(LFS_POINTER)) == LFS_POINTER
    except OSError:
        return False


def _version(dist: str) -> str | None:
    try:
        return importlib.metadata.version(dist)
    except importlib.metadata.PackageNotFoundError:
        return None


def _packages(name: str, needed_for: str, modules: dict[str, str], fix: str) -> Check:
    """``modules``: import name → distribution name."""
    found, absent = [], []
    for module, dist in modules.items():
        if importlib.util.find_spec(module) is None:
            absent.append(dist)
        else:
            found.append(f"{dist} {_version(dist) or '?'}")
    if absent:
        return Check(name, MISSING, f"not installed: {', '.join(absent)}", needed_for, fix)
    return Check(name, OK, ", ".join(found), needed_for)


def _git(repo: Path, *args: str) -> str | None:
    try:
        result = subprocess.run(
            ["git", "-C", str(repo), *args], capture_output=True, text=True, check=False
        )
    except OSError:
        return None
    return result.stdout.strip() if result.returncode == 0 else None


def check_python() -> Check:
    version = ".".join(map(str, sys.version_info[:3]))
    ok = sys.version_info >= (3, 11)
    return Check(
        "python",
        OK if ok else ERROR,
        f"{version} ({sys.executable})",
        "everything",
        "" if ok else f"use Python >= 3.11 ({SETUP} --python python3.12)",
    )


def check_runs() -> Check:
    root = paths.runs_dir()
    try:
        root.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryFile(dir=root):
            pass
    except OSError as exc:
        return Check(
            "runs",
            ERROR,
            f"{root}: {exc}",
            "every run",
            f"fix permissions or set {paths.RUNS_DIR_ENV}",
        )
    return Check("runs", OK, str(root), "every run")


def check_git() -> Check:
    fmt = _git(paths.REPO_ROOT, "rev-parse", "--show-object-format")
    if fmt is None:
        return Check(
            "git", MISSING, "not a git checkout", "provenance in run.json", "clone ragdoll"
        )
    if fmt != "sha1":
        return Check(
            "git", ERROR, f"object format {fmt}", "the cheetah submodule", "ragdoll must stay SHA-1"
        )
    commit = _git(paths.REPO_ROOT, "rev-parse", "--short", "HEAD") or "?"
    dirty = bool(_git(paths.REPO_ROOT, "status", "--porcelain", "--untracked-files=no"))
    return Check("git", OK, f"sha1, HEAD {commit}{' (dirty)' if dirty else ''}", "provenance")


def check_reference_gguf() -> Check:
    path = paths.reference_gguf_path()
    needed = "inference, evaluation, the engine, SFT export"
    fix = f"{SETUP} --skip-venv (or set {paths.REFERENCE_GGUF_ENV})"
    if not path.is_file():
        return Check("reference-gguf", MISSING, f"{path} not found", needed, fix)
    if is_lfs_pointer(path):
        return Check("reference-gguf", ERROR, f"{path} is a Git LFS pointer", needed, fix)
    size = path.stat().st_size / 1e9
    commit = None
    if _git(path.parent, "ls-files", "--error-unmatch", "--", path.name) is not None:
        commit = _git(path.parent, "rev-parse", "--short", "HEAD")
    detail = f"{path.name}, {size:.2f} GB" + (f", clone {commit}" if commit else "")
    return Check("reference-gguf", OK, detail, needed)


def check_base_model() -> Check:
    root = paths.reference_model_dir()
    needed = "training and export"
    fix = f"{SETUP} --skip-venv --with-base (or set {paths.REFERENCE_MODEL_DIR_ENV})"
    if not (root / "config.json").is_file():
        return Check("base-model", MISSING, f"{root}/config.json not found", needed, fix)
    index = root / "model.safetensors.index.json"
    if index.is_file():
        shards = sorted(set(json.loads(index.read_text(encoding="utf-8"))["weight_map"].values()))
    else:
        shards = sorted(p.name for p in root.glob("*.safetensors"))
    if not shards:
        return Check("base-model", MISSING, "no weight files", needed, fix)
    absent = [s for s in shards if not (root / s).is_file()]
    pointers = [s for s in shards if (root / s).is_file() and is_lfs_pointer(root / s)]
    if len(pointers) == len(shards):
        # A metadata-only clone (tokenizer and config): fine for SFT parity checks.
        return Check(
            "base-model", MISSING, "config and tokenizer only, weights not downloaded", needed, fix
        )
    if absent or pointers:
        return Check(
            "base-model",
            ERROR,
            f"incomplete: {len(absent)} shard(s) missing, {len(pointers)} still LFS pointers",
            needed,
            fix,
        )
    size = sum((root / s).stat().st_size for s in shards) / 1e9
    return Check("base-model", OK, f"{len(shards)} shards, {size:.1f} GB", needed)


def check_cheetah() -> Check:
    needed = "fresh training resets, the cheetah graph store and --run-cheetah tests"
    if not (paths.CHEETAH_DIR / ".git").exists():
        return Check("cheetah", MISSING, "submodule not checked out", needed, SETUP)
    server = paths.cheetah_server_path()
    client = importlib.util.find_spec("cheetah_db") is not None
    commit = _git(paths.CHEETAH_DIR, "rev-parse", "--short", "HEAD") or "?"
    absent = [
        n for n, ok in (("server binary", server.is_file()), ("cheetah_db", client)) if not ok
    ]
    if absent:
        return Check(
            "cheetah",
            MISSING,
            f"checkout {commit}; not built/installed: {', '.join(absent)}",
            needed,
            f"{SETUP} --skip-model (needs Go >= 1.24)",
        )
    return Check("cheetah", OK, f"checkout {commit}, {server.name}, cheetah_db", needed)


def check_llama_cpp() -> Check:
    root = paths.LLAMA_CPP_DIR
    needed = "GGUF export of trained models"
    fix = f"{SETUP} --skip-model --with-llama-cpp"
    convert = (root / "convert_hf_to_gguf.py").is_file()
    quantize = any(
        p.is_file()
        for p in (
            root / "build" / "bin" / "llama-quantize",
            root / "build" / "bin" / "Release" / "llama-quantize.exe",
            root / "llama-quantize",
        )
    )
    if not (convert and quantize):
        what = [
            n for n, ok in (("convert script", convert), ("llama-quantize", quantize)) if not ok
        ]
        return Check("llama.cpp", MISSING, f"{root}: no {', '.join(what)}", needed, fix)
    commit = _git(root, "rev-parse", "--short", "HEAD") or "?"
    return Check("llama.cpp", OK, f"checkout {commit}, llama-quantize built", needed)


def check_go() -> Check:
    go = shutil.which("go")
    if go is None:
        return Check(
            "go", MISSING, "not on PATH", "building the cheetah server", "install Go >= 1.24"
        )
    try:
        out = subprocess.run([go, "version"], capture_output=True, text=True, check=False).stdout
    except OSError as exc:
        return Check("go", ERROR, str(exc), "building the cheetah server", "reinstall Go")
    return Check("go", OK, out.strip().removeprefix("go version "), "building the cheetah server")


def check_words() -> Check:
    path = paths.THIRDS_DIR / "datasets" / "words" / "words.sqlite3"
    needed = "synonyms and translations in searches ([retrieval] words_file), adapter-export.toml"
    if not path.is_file():
        return Check("words", MISSING, f"no {path.name}", needed, f"{SETUP} --with-words")
    return Check("words", OK, f"{path.name}, {path.stat().st_size / 1e6:.0f} MB", needed)


def check_imports() -> Check:
    root = paths.THIRDS_DIR / "datasets"
    have, lack = [], []
    for name, files in IMPORT_FILES.items():
        (have if all((root / name / f).is_file() for f in files) else lack).append(name)
    needed = "rebuilding agentic-mix / kqapro / opc-sft datasets (releases need nothing)"
    if lack:
        return Check(
            "imports",
            MISSING,
            f"have: {', '.join(have) or 'none'}; missing: {', '.join(lack)}",
            needed,
            "download them as docs/DATASETS_NEXT.md describes "
            "(opc-sft-stage2: scripts/setup_env.sh --with-opc-sft)",
        )
    return Check("imports", OK, ", ".join(have), needed)


def check_releases() -> Check:
    root = paths.REPO_ROOT / "datasets"
    names = sorted(p.parent.name for p in root.glob("*/release.json"))
    if not names:
        return Check(
            "releases", MISSING, "none", "training and evaluation", "git checkout datasets/"
        )
    return Check("releases", OK, ", ".join(names), "training and evaluation")


CHECKS: tuple[Callable[[], Check], ...] = (
    check_python,
    check_runs,
    check_git,
    lambda: _packages("dev", "tests and lint", {"pytest": "pytest", "ruff": "ruff"}, SETUP),
    lambda: _packages(
        "gguf",
        "inference, evaluation, the engine",
        {"llama_cpp": "llama-cpp-python"},
        f"{SETUP} --skip-model --extras dev,gguf",
    ),
    lambda: _packages(
        "ml",
        "training and export",
        {
            "torch": "torch",
            "transformers": "transformers",
            "peft": "peft",
            "accelerate": "accelerate",
        },
        f"{SETUP} --skip-model --extras dev,ml,gguf",
    ),
    lambda: _packages(
        "code",
        "reading Parquet imports (opc-sft)",
        {"pyarrow": "pyarrow"},
        f"{SETUP} --skip-model --extras dev,code",
    ),
    check_reference_gguf,
    check_base_model,
    check_cheetah,
    check_llama_cpp,
    check_go,
    check_words,
    check_imports,
    check_releases,
)


def run_checks() -> list[Check]:
    return [check() for check in CHECKS]


def format_checks(checks: list[Check]) -> str:
    width = max(len(c.name) for c in checks)
    lines = []
    for c in checks:
        lines.append(f"{c.name:<{width}}  {c.status:<7}  {c.detail}")
        if c.status != OK:
            lines.append(f"{'':<{width}}           needed for {c.needed_for}; fix: {c.fix}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m ragdoll.doctor", description="Report what this checkout can run."
    )
    parser.add_argument("--json", action="store_true", help="print the checks as JSON")
    args = parser.parse_args(argv)
    checks = run_checks()
    if args.json:
        print(json.dumps([asdict(c) for c in checks], indent=2))
    else:
        print(format_checks(checks))
    return 1 if any(c.status == ERROR for c in checks) else 0


if __name__ == "__main__":
    sys.exit(main())
