"""Canonical filesystem locations shared by every subpackage.

All code that needs the repository root, the third-party directory or the
reference model files MUST go through this module instead of building paths by
hand, so the layout can change in one place. The constants below MUST match
scripts/setup_env.sh (enforced by tests/test_paths.py).
"""

from __future__ import annotations

import os
from pathlib import Path

#: Hugging Face id of the reference base model (full precision, BF16).
REFERENCE_MODEL_ID = "Qwen/Qwen3.5-9B"

#: Hugging Face repo holding GGUF quantizations of the reference model.
#: Qwen publishes no official GGUF; this is a third-party (Unsloth) repack.
REFERENCE_GGUF_REPO = "unsloth/Qwen3.5-9B-GGUF"

#: Default quantization used for inference.
REFERENCE_GGUF_QUANT = "Q4_K_M"

#: Environment variable overriding the full path of the GGUF file.
REFERENCE_GGUF_ENV = "RAGDOLL_REFERENCE_GGUF"

#: Environment variable overriding the directory of the BF16 base model.
REFERENCE_MODEL_DIR_ENV = "RAGDOLL_REFERENCE_MODEL_DIR"

# src/ragdoll/paths.py -> parents[2] is the repository root. Valid for a source
# checkout or an editable install only; a built wheel has no repository root.
REPO_ROOT = Path(__file__).resolve().parents[2]

#: Untracked directory for third-party checkouts such as model weights.
THIRDS_DIR = REPO_ROOT / "thirds"

#: Clone of the cheetah graph database (github.com/Geckos-Ink/cheetah), kept in
#: sync by scripts/setup_env.sh. Its Python client is in binders/python.
CHEETAH_DIR = THIRDS_DIR / "cheetah"
#: llama.cpp checkout used to convert and quantize exported models.
LLAMA_CPP_DIR = THIRDS_DIR / "llama.cpp"

#: Environment variable overriding the cheetah-server binary.
CHEETAH_SERVER_ENV = "RAGDOLL_CHEETAH_SERVER"

#: Environment variable overriding the root of run outputs.
RUNS_DIR_ENV = "RAGDOLL_RUNS_DIR"

#: Default root of run outputs (one subdirectory per run, see ragdoll.runs).
#: Ignored by git: runs hold generated data, checkpoints and reports.
RUNS_DIR = REPO_ROOT / "runs"


def _repo_name(repo_id: str) -> str:
    return repo_id.split("/", 1)[1]


def reference_gguf_path() -> Path:
    """Return the quantized (GGUF) reference model file used for inference.

    Uses ``$RAGDOLL_REFERENCE_GGUF`` when set, otherwise
    ``thirds/Qwen3.5-9B-GGUF/Qwen3.5-9B-Q4_K_M.gguf`` as created by
    ``scripts/setup_env.sh``.
    """
    override = os.environ.get(REFERENCE_GGUF_ENV)
    if override:
        return Path(override).expanduser().resolve()
    filename = f"{_repo_name(REFERENCE_MODEL_ID)}-{REFERENCE_GGUF_QUANT}.gguf"
    return THIRDS_DIR / _repo_name(REFERENCE_GGUF_REPO) / filename


def reference_model_dir() -> Path:
    """Return the directory of the full-precision base model (for fine-tuning).

    Uses ``$RAGDOLL_REFERENCE_MODEL_DIR`` when set, otherwise
    ``thirds/Qwen3.5-9B`` as created by ``scripts/setup_env.sh --with-base``.
    """
    override = os.environ.get(REFERENCE_MODEL_DIR_ENV)
    if override:
        return Path(override).expanduser().resolve()
    return THIRDS_DIR / _repo_name(REFERENCE_MODEL_ID)


def runs_dir() -> Path:
    """Return the root directory for run outputs.

    Uses ``$RAGDOLL_RUNS_DIR`` when set, otherwise ``runs/`` in the repository.
    """
    override = os.environ.get(RUNS_DIR_ENV)
    if override:
        return Path(override).expanduser().resolve()
    return RUNS_DIR


def cheetah_server_path() -> Path:
    """Return the cheetah-server binary the engine starts for a private local server.

    Uses ``$RAGDOLL_CHEETAH_SERVER`` when set, otherwise
    ``thirds/cheetah/cheetah-server`` as built by ``scripts/setup_env.sh``
    (``cheetah-server.exe`` on Windows, matching the cheetah launcher).
    """
    override = os.environ.get(CHEETAH_SERVER_ENV)
    if override:
        return Path(override).expanduser().resolve()
    name = "cheetah-server.exe" if os.name == "nt" else "cheetah-server"
    return CHEETAH_DIR / name
