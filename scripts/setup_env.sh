#!/usr/bin/env bash
# Prepare the ragdoll development environment and fetch the reference model.
#
#   1. Find a Python >= 3.11 and create a virtualenv (default: .venv).
#   2. Install the project in editable mode with the requested extras.
#   3. Clone the quantized reference model (GGUF, default Q4_K_M) into thirds/,
#      downloading only the selected quantization file.
#   4. Optionally (--with-base) clone the full BF16 base model, which is what
#      fine-tuning needs: GGUF files are inference-only.
#   5. Clone cheetah (graph database, github.com/Geckos-Ink/cheetah) into
#      thirds/cheetah, or pull it if already cloned: it is pulled on every run.
#
# Run from anywhere: paths are resolved against the repository root.
# Model steps contact huggingface.co. Q4_K_M is ~5.7 GB; the base is ~19.3 GB.

set -euo pipefail

# Keep these in sync with src/ragdoll/paths.py (tests/test_paths.py checks it).
MODEL_ID="Qwen/Qwen3.5-9B"
GGUF_REPO="unsloth/Qwen3.5-9B-GGUF"
GGUF_QUANT="Q4_K_M"
CHEETAH_URL="https://github.com/Geckos-Ink/cheetah.git"

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VENV_DIR="${REPO_ROOT}/.venv"
GGUF_DIR="${REPO_ROOT}/thirds/${GGUF_REPO#*/}"
BASE_DIR="${REPO_ROOT}/thirds/${MODEL_ID#*/}"
CHEETAH_DIR="${REPO_ROOT}/thirds/cheetah"
# Tracked: the cheetah commit ragdoll was last verified against.
CHEETAH_PIN_FILE="${REPO_ROOT}/thirds/cheetah.pin"
EXTRAS="dev"
PYTHON_BIN=""
DO_VENV=1
DO_GGUF=1
DO_BASE=0
DO_UPDATE=0
DO_CHEETAH=1
DO_PIN_CHEETAH=0

usage() {
  cat <<EOF
Usage: scripts/setup_env.sh [options]

Environment:
  --python PATH     Python interpreter (default: first of python3.12, python3.13,
                    python3.14, python3.11, python3 that is >= 3.11)
  --venv DIR        Virtualenv directory (default: .venv)
  --extras LIST     Comma-separated extras to install (default: dev; e.g. dev,ml)
  --skip-venv       Do not create the virtualenv or install packages

Quantized model (default, from ${GGUF_REPO}):
  --quant NAME      GGUF quantization to download (default: ${GGUF_QUANT};
                    e.g. Q4_K_S, Q5_K_M, Q8_0)
  --gguf-dest DIR   Checkout directory (default: thirds/${GGUF_REPO#*/})
  --skip-gguf       Do not clone or update the quantized model

Full-precision base model (${MODEL_ID}, needed for fine-tuning):
  --with-base       Also clone the BF16 base model (~19.3 GB)
  --base-dest DIR   Checkout directory (default: thirds/${MODEL_ID#*/})

Graph database (cheetah, ${CHEETAH_URL}):
  --skip-cheetah    Do not clone or pull thirds/cheetah
  --pin-cheetah     Record the current cheetah HEAD in thirds/cheetah.pin
                    (do this after verifying ragdoll against a new cheetah commit)

Other:
  --skip-model      Same as --skip-gguf and no --with-base
  --update          Fast-forward existing model clones before downloading
                    (cheetah is always pulled, with or without this flag)
  -h, --help        Show this help

Non-default locations or quantizations: export RAGDOLL_REFERENCE_GGUF=<file>
and/or RAGDOLL_REFERENCE_MODEL_DIR=<dir> so ragdoll.paths finds them.
EOF
}

log() { printf '==> %s\n' "$*"; }
warn() { printf 'warning: %s\n' "$*" >&2; }
die() { printf 'error: %s\n' "$*" >&2; exit 1; }

abspath() {
  case "$1" in
    /*) printf '%s\n' "$1" ;;
    *) printf '%s/%s\n' "$PWD" "$1" ;;
  esac
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --python) PYTHON_BIN="${2:?--python needs a value}"; shift 2 ;;
    --venv) VENV_DIR="$(abspath "${2:?--venv needs a value}")"; shift 2 ;;
    --extras) EXTRAS="${2?--extras needs a value}"; shift 2 ;;
    --skip-venv) DO_VENV=0; shift ;;
    --quant) GGUF_QUANT="${2:?--quant needs a value}"; shift 2 ;;
    --gguf-dest) GGUF_DIR="$(abspath "${2:?--gguf-dest needs a value}")"; shift 2 ;;
    --skip-gguf) DO_GGUF=0; shift ;;
    --with-base) DO_BASE=1; shift ;;
    --base-dest) BASE_DIR="$(abspath "${2:?--base-dest needs a value}")"; shift 2 ;;
    --skip-model) DO_GGUF=0; DO_BASE=0; shift ;;
    --skip-cheetah) DO_CHEETAH=0; shift ;;
    --pin-cheetah) DO_PIN_CHEETAH=1; shift ;;
    --update) DO_UPDATE=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) usage >&2; die "unknown option: $1" ;;
  esac
done

GGUF_FILE="${MODEL_ID#*/}-${GGUF_QUANT}.gguf"

# --- Python environment -------------------------------------------------------

python_ok() {
  "$1" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 11) else 1)' 2>/dev/null
}

find_python() {
  if [[ -n "$PYTHON_BIN" ]]; then
    command -v "$PYTHON_BIN" >/dev/null 2>&1 || die "python not found: $PYTHON_BIN"
    python_ok "$PYTHON_BIN" || die "$PYTHON_BIN is older than 3.11"
    printf '%s\n' "$PYTHON_BIN"
    return
  fi
  # 3.12/3.13 first: ML wheels (torch) usually lag the newest CPython release.
  local candidate
  for candidate in python3.12 python3.13 python3.14 python3.11 python3; do
    if command -v "$candidate" >/dev/null 2>&1 && python_ok "$candidate"; then
      command -v "$candidate"
      return
    fi
  done
  die "no Python >= 3.11 found; install one (e.g. 'brew install python@3.12') or pass --python"
}

setup_venv() {
  local py
  py="$(find_python)"
  log "Using $("$py" --version 2>&1) at $py"

  if [[ -x "${VENV_DIR}/bin/python" ]]; then
    python_ok "${VENV_DIR}/bin/python" \
      || die "${VENV_DIR} uses Python < 3.11; remove it and re-run"
    log "Reusing virtualenv ${VENV_DIR}"
  else
    log "Creating virtualenv ${VENV_DIR}"
    "$py" -m venv "$VENV_DIR"
  fi

  local vpy="${VENV_DIR}/bin/python"
  "$vpy" -m pip install --upgrade pip
  local target="${REPO_ROOT}"
  [[ -n "$EXTRAS" ]] && target="${REPO_ROOT}[${EXTRAS}]"
  log "Installing ragdoll (editable) with extras: ${EXTRAS:-none}"
  "$vpy" -m pip install -e "$target"
  log "Activate with: source ${VENV_DIR#"${REPO_ROOT}/"}/bin/activate"
}

# --- Hugging Face clones ------------------------------------------------------

free_gb() {
  # Free space (GiB) on the filesystem holding $1.
  df -Pk "$1" | awk 'NR == 2 { printf "%d\n", $4 / 1048576 }'
}

require_git_lfs() {
  command -v git >/dev/null 2>&1 || die "git is required"
  git lfs version >/dev/null 2>&1 \
    || die "git-lfs is required (e.g. 'brew install git-lfs')"
}

# hf_clone <repo id> <dest dir> <min free GiB> [lfs include pattern]
#
# Clones without smudging (metadata only), then downloads LFS objects with
# 'git lfs pull', restricted to the include pattern when one is given. Re-running
# resumes an interrupted download. LFS hooks are installed in the clone only;
# the user's global git config is not modified.
hf_clone() {
  local repo="$1" dest="$2" min_gb="$3" include="${4:-}"
  local url="https://huggingface.co/${repo}"

  mkdir -p "$(dirname "$dest")"

  if [[ -d "${dest}/.git" ]]; then
    log "Clone of ${repo} found at ${dest}"
    if [[ "$DO_UPDATE" -eq 1 ]]; then
      log "Updating ${repo}"
      GIT_LFS_SKIP_SMUDGE=1 git -C "$dest" pull --ff-only
    fi
  elif [[ -e "$dest" ]]; then
    die "${dest} exists but is not a git clone; move it away first"
  else
    local free
    free="$(free_gb "$(dirname "$dest")")"
    (( free >= min_gb )) \
      || die "only ${free} GiB free under $(dirname "$dest"); need ~${min_gb} GiB"
    log "Cloning ${url} (metadata only) into ${dest}"
    GIT_LFS_SKIP_SMUDGE=1 git clone "$url" "$dest"
  fi

  git -C "$dest" lfs install --local >/dev/null

  if [[ -n "$include" ]]; then
    # Capture first: piping into 'grep -q' lets grep exit early, git gets SIGPIPE,
    # and with pipefail the pipeline fails even when the file is present.
    local lfs_files
    lfs_files="$(git -C "$dest" lfs ls-files --name-only)"
    grep -qxF -- "$include" <<<"$lfs_files" \
      || die "${include} is not in ${repo}; check --quant against the repo file list"
    log "Downloading ${include}"
    git -C "$dest" lfs pull --include="$include" --exclude=""
  else
    log "Downloading all LFS objects of ${repo}"
    git -C "$dest" lfs pull
  fi

  # 'git lfs ls-files' marks downloaded objects with '*' and pointers with '-'.
  local missing
  missing="$(git -C "$dest" lfs ls-files | awk -v want="$include" \
    '$2 == "-" && (want == "" || $3 == want) { n++ } END { print n + 0 }')"
  [[ "$missing" -eq 0 ]] || die "${missing} LFS file(s) still missing in ${dest}; re-run to resume"

  log "${repo} ready: ${dest} @ $(git -C "$dest" rev-parse HEAD)"
}

fetch_gguf() {
  # ~2x the file size: git-lfs keeps the object in .git/lfs plus the checkout.
  hf_clone "$GGUF_REPO" "$GGUF_DIR" 12 "$GGUF_FILE"
  local default="${REPO_ROOT}/thirds/${GGUF_REPO#*/}/${MODEL_ID#*/}-Q4_K_M.gguf"
  if [[ "${GGUF_DIR}/${GGUF_FILE}" != "$default" ]]; then
    log "Non-default GGUF: export RAGDOLL_REFERENCE_GGUF=${GGUF_DIR}/${GGUF_FILE}"
  fi
}

fetch_base() {
  hf_clone "$MODEL_ID" "$BASE_DIR" 40
  if [[ "$BASE_DIR" != "${REPO_ROOT}/thirds/${MODEL_ID#*/}" ]]; then
    log "Non-default base location: export RAGDOLL_REFERENCE_MODEL_DIR=${BASE_DIR}"
  fi
}

# --- cheetah (nested clone, not a submodule) ---------------------------------
#
# ragdoll's repository uses SHA-256 object ids and cheetah uses SHA-1; git cannot
# record a submodule across hash algorithms, so cheetah is a plain clone ignored
# by ragdoll, with the verified commit tracked in thirds/cheetah.pin.

sync_cheetah() {
  if [[ -d "${CHEETAH_DIR}/.git" ]]; then
    local branch
    branch="$(git -C "$CHEETAH_DIR" symbolic-ref --quiet --short HEAD || true)"
    if [[ -z "$branch" ]]; then
      warn "thirds/cheetah is on a detached HEAD; not pulling"
    else
      log "Pulling cheetah (${branch})"
      # --ff-only never rewrites local commits: on divergence it stops and the
      # user rebases or merges by hand. Uncommitted changes are kept unless the
      # pull would overwrite them, in which case git refuses.
      git -C "$CHEETAH_DIR" pull --ff-only \
        || warn "could not fast-forward thirds/cheetah; resolve it there by hand"
    fi
  elif [[ -e "$CHEETAH_DIR" ]]; then
    die "${CHEETAH_DIR} exists but is not a git clone; move it away first"
  else
    log "Cloning ${CHEETAH_URL} into ${CHEETAH_DIR}"
    git clone "$CHEETAH_URL" "$CHEETAH_DIR"
  fi

  local head pin
  head="$(git -C "$CHEETAH_DIR" rev-parse HEAD)"
  if [[ "$DO_PIN_CHEETAH" -eq 1 ]]; then
    printf '%s\n' "$head" > "$CHEETAH_PIN_FILE"
    log "Pinned cheetah ${head} in thirds/cheetah.pin (commit it in ragdoll)"
  elif [[ -f "$CHEETAH_PIN_FILE" ]]; then
    pin="$(tr -d '[:space:]' < "$CHEETAH_PIN_FILE")"
    if ! git -C "$CHEETAH_DIR" merge-base --is-ancestor "$pin" HEAD 2>/dev/null; then
      warn "cheetah HEAD ${head} does not contain pinned commit ${pin}"
    fi
  fi
  log "cheetah ready: ${CHEETAH_DIR} @ ${head}"
}

# --- Main ---------------------------------------------------------------------

if [[ "$DO_VENV" -eq 1 ]]; then setup_venv; fi
if [[ "$DO_CHEETAH" -eq 1 ]]; then
  command -v git >/dev/null 2>&1 || die "git is required"
  sync_cheetah
elif [[ "$DO_PIN_CHEETAH" -eq 1 ]]; then
  die "--pin-cheetah cannot be combined with --skip-cheetah"
fi
if [[ "$DO_GGUF" -eq 1 || "$DO_BASE" -eq 1 ]]; then require_git_lfs; fi
if [[ "$DO_GGUF" -eq 1 ]]; then fetch_gguf; fi
if [[ "$DO_BASE" -eq 1 ]]; then fetch_base; fi
log "Done"
