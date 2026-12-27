#!/usr/bin/env bash
# Prepare the RAGdoll development environment and fetch model weights.
#
#   1. Find a Python >= 3.11 and create a virtualenv (default: .venv).
#   2. Install the project in editable mode with the requested extras.
#   3. Clone the quantized reference model (GGUF, default Q4_K_M) into thirds/,
#      downloading only the selected quantization file.
#   4. Optionally (--with-base) clone the full BF16 base model, which is what
#      fine-tuning needs: GGUF files are inference-only.
#      --with-pretrained downloads the fine-tuned GGUF for inference.
#      --with-opc-sft downloads two parts of the OpenCoder SFT dataset (code tasks)
#      into thirds/datasets/opc-sft-stage2 for the opc-sft importer.
#   5. Check out the cheetah submodule (graph database) in thirds/cheetah if it
#      is not checked out yet (--update also fast-forwards an existing one),
#      build its server (thirds/cheetah/cheetah-server, needs Go >= 1.24) when
#      the binary is missing or older than its sources, and install its Python
#      client (cheetah_db) into the virtualenv in editable mode.
#      Fresh training runs require cheetah for RESET_DB ragdoll_finetune.
#      Setup itself never resets databases. Resumes and --check skip the reset.
#
# Run from anywhere: paths are resolved against the repository root.
# Model steps contact huggingface.co. Q4_K_M is ~5.7 GB; the base is ~19.3 GB.

set -euo pipefail

# Keep these in sync with src/ragdoll/paths.py (tests/test_paths.py checks it).
MODEL_ID="Qwen/Qwen3.5-9B"
GGUF_REPO="unsloth/Qwen3.5-9B-GGUF"
GGUF_QUANT="Q4_K_M"

# Published inference artifact, independent of the reference quantization option.
PRETRAINED_REPO="rikicecchi/ragdoll"
PRETRAINED_REVISION="c865d075e32352e9af9247be9850f011076f3f58"
PRETRAINED_FILE="best-qwen-3.5-fine-tuned/RAGdoll-Qwen3.5-9B-Q4_K_M.gguf"
PRETRAINED_SHA256="ac13907dbf87fd5df613780d2a9377da97e5ecbd42930dbb801f3984155e1b50"

# OpenCoder SFT stage-2 data (MIT), read by the opc-sft importer: educational_instruct
# (tasks with tests) and package_instruct (Python package tasks). The other two parts
# copy third-party datasets with their own terms and are not downloaded.
OPC_REPO="OpenCoder-LLM/opc-sft-stage2"
OPC_REVISION="7d28f40d579edd7c24402d17d0c7639f991e6f8d"
OPC_FILES=(
  "educational_instruct/train-00000-of-00001.parquet 59cc262e240140ca265655a8d14d2a0f28139164a8e532294308692408095759"
  "package_instruct/train-00000-of-00002.parquet 61a371eb5097af4ecba948e3610b8efda32cde3f67cf819dfdf0304f4f0879d8"
  "package_instruct/train-00001-of-00002.parquet 0ca80957524d41676243250d1dc6b42af470f20b51e2e0d93a813d61b6d44af4"
)

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VENV_DIR="${REPO_ROOT}/.venv"
GGUF_DIR="${REPO_ROOT}/thirds/${GGUF_REPO#*/}"
BASE_DIR="${REPO_ROOT}/thirds/${MODEL_ID#*/}"
PRETRAINED_DIR="${REPO_ROOT}/thirds/${PRETRAINED_REPO#*/}"
OPC_DIR="${REPO_ROOT}/thirds/datasets/${OPC_REPO#*/}"
CHEETAH_DIR="${REPO_ROOT}/thirds/cheetah"
CHEETAH_SERVER="${CHEETAH_DIR}/cheetah-server"
LLAMA_CPP_DIR="${REPO_ROOT}/thirds/llama.cpp"
LLAMA_CPP_URL="https://github.com/ggml-org/llama.cpp"
TORCH_INDEX=""
TORCH_SPEC=""
DO_LLAMA_CPP=0
EXTRAS="dev"
PYTHON_BIN=""
DO_VENV=1
DO_GGUF=1
DO_BASE=0
DO_PRETRAINED=0
DO_OPC=0
DO_WORDNET=0
DO_WORDS=0
DO_UPDATE=0
DO_CHEETAH=1
DO_CHEETAH_BUILD=1

usage() {
  cat <<EOF
Usage: scripts/setup_env.sh [options]

Environment:
  --python PATH     Python interpreter (default: first of python3.12, python3.13,
                    python3.14, python3.11, python3 that is >= 3.11)
  --venv DIR        Virtualenv directory (default: .venv)
  --extras LIST     Comma-separated extras to install (default: dev; e.g. dev,ml)
  --skip-venv       Do not create the virtualenv or install packages
  --torch-index URL Install torch from this wheel index first (e.g. ROCm:
                    https://download.pytorch.org/whl/rocm6.4); use with --extras dev,ml
  --torch-spec SPEC Package requirement at --torch-index (default: torch), e.g.
                    'torch[device-gfx1102]==2.14.0+rocm10.1.0'

Quantized model (default, from ${GGUF_REPO}):
  --quant NAME      GGUF quantization to download (default: ${GGUF_QUANT};
                    e.g. Q4_K_S, Q5_K_M, Q8_0)
  --gguf-dest DIR   Checkout directory (default: thirds/${GGUF_REPO#*/})
  --skip-gguf       Do not clone or update the quantized model

Fine-tuned model (inference GGUF from ${PRETRAINED_REPO}):
  --with-pretrained Download the evaluated fine-tuned model (~5.7 GB, requires hf).
                    Use --skip-gguf to skip the reference GGUF; with --update,
                    a file left by an earlier release is downloaded again.

Datasets (into thirds/datasets/, git-ignored):
  --with-wordnet    Download WordNet 3.0 and OMW 1.4 archives (~37 MB, checksummed).
  --with-words      Build the word file (synonyms, translations, inflected forms) from
                    Wiktionary and WordNet. Streams 3 GB from kaikki.org, keeps ~300 MB.
  --with-opc-sft    Download OpenCoder ${OPC_REPO} (educational_instruct and
                    package_instruct, ~340 MB, MIT, pinned and checksummed; requires hf).
                    Read the Parquet files with --extras dev,code (pyarrow).

Full-precision base model (${MODEL_ID}, needed for fine-tuning):
  --with-base       Also clone the BF16 base model (~19.3 GB)
  --base-dest DIR   Checkout directory (default: thirds/${MODEL_ID#*/})

Graph database (cheetah, git submodule at thirds/cheetah):
  New training runs reset the dedicated ragdoll_finetune database.
  Keep the client and a server available. Setup never resets a database.
  --skip-cheetah    Do not initialize, update, build or install cheetah
  --skip-cheetah-build
                    Initialize/update the submodule and install the client,
                    but do not build the server (no Go toolchain needed)

Fine-tuning export (llama.cpp, for ragdoll.finetune.export):
  --with-llama-cpp  Clone llama.cpp into thirds/llama.cpp (or fast-forward with --update),
                    build llama-quantize (cmake) and install its gguf-py into the venv

Other:
  --skip-model      Skip reference, BF16 base and fine-tuned model downloads
  --update          Fast-forward existing clones (models and cheetah)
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
    --torch-index) TORCH_INDEX="${2:?--torch-index needs a value}"; shift 2 ;;
    --torch-spec) TORCH_SPEC="${2:?--torch-spec needs a value}"; shift 2 ;;
    --with-llama-cpp) DO_LLAMA_CPP=1; shift ;;
    --quant) GGUF_QUANT="${2:?--quant needs a value}"; shift 2 ;;
    --gguf-dest) GGUF_DIR="$(abspath "${2:?--gguf-dest needs a value}")"; shift 2 ;;
    --skip-gguf) DO_GGUF=0; shift ;;
    --with-base) DO_BASE=1; shift ;;
    --base-dest) BASE_DIR="$(abspath "${2:?--base-dest needs a value}")"; shift 2 ;;
    --with-pretrained) DO_PRETRAINED=1; shift ;;
    --with-wordnet) DO_WORDNET=1; shift ;;
    --with-words) DO_WORDNET=1; DO_WORDS=1; shift ;;
    --with-opc-sft) DO_OPC=1; shift ;;
    --skip-model) DO_GGUF=0; DO_BASE=0; DO_PRETRAINED=0; shift ;;
    --skip-cheetah) DO_CHEETAH=0; shift ;;
    --skip-cheetah-build) DO_CHEETAH_BUILD=0; shift ;;
    --update) DO_UPDATE=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) usage >&2; die "unknown option: $1" ;;
  esac
done

[[ -z "$TORCH_SPEC" || -n "$TORCH_INDEX" ]] || die "--torch-spec requires --torch-index"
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
  if [[ -n "$TORCH_INDEX" ]]; then
    log "Installing ${TORCH_SPEC:-torch} from ${TORCH_INDEX}"
    "$vpy" -m pip install --index-url "$TORCH_INDEX" "${TORCH_SPEC:-torch}"
  fi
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

sha256_of() {
  if command -v sha256sum >/dev/null 2>&1; then
    sha256sum < "$1"
  else
    shasum -a 256 < "$1"
  fi
}

# The file name is stable across releases: a new release changes only
# PRETRAINED_REVISION and PRETRAINED_SHA256, so a file from an earlier release
# fails the checksum and is downloaded again with --update.
fetch_pretrained() {
  local file="${PRETRAINED_DIR}/${PRETRAINED_FILE}" digest
  if [[ -e "$file" && "$DO_UPDATE" -eq 1 ]]; then
    digest="$(sha256_of "$file")"
    if [[ "${digest%% *}" != "$PRETRAINED_SHA256" ]]; then
      log "Replacing ${file} (an earlier release) with revision ${PRETRAINED_REVISION:0:12}"
      rm -f -- "$file"
    fi
  fi
  if [[ ! -e "$file" ]]; then
    command -v hf >/dev/null 2>&1 || die "--with-pretrained requires the Hugging Face hf CLI"
    log "Downloading ${PRETRAINED_FILE} from ${PRETRAINED_REPO}"
    hf download "$PRETRAINED_REPO" "$PRETRAINED_FILE" \
      --revision "$PRETRAINED_REVISION" --local-dir "$PRETRAINED_DIR"
  fi
  digest="$(sha256_of "$file")"
  [[ "${digest%% *}" == "$PRETRAINED_SHA256" ]] \
    || die "checksum mismatch for ${file} (an earlier release?); rerun with --update"
  log "Verified fine-tuned GGUF at ${file}"
  printf '    export RAGDOLL_REFERENCE_GGUF=%q\n' "$file"
}

hf_cli() {
  if [[ -x "${VENV_DIR}/bin/hf" ]]; then
    printf '%s\n' "${VENV_DIR}/bin/hf"
  elif command -v hf >/dev/null 2>&1; then
    command -v hf
  else
    return 1
  fi
}

# Keep the original ZIPs, including each wordnet’s licence and attribution.
fetch_wordnet() {
  local dir="${REPO_ROOT}/thirds/datasets/wordnet" name="$1" expected="$2" file digest tmp
  mkdir -p "$dir"
  file="$dir/$name"
  if [[ ! -e "$file" ]]; then
    tmp="$(mktemp "$dir/.download.XXXXXX")"
    curl -fLsS "https://raw.githubusercontent.com/nltk/nltk_data/gh-pages/packages/corpora/$name" -o "$tmp" || die "download failed for $name"
    digest="$(sha256_of "$tmp")"
    [[ "${digest%% *}" == "$expected" ]] || die "checksum mismatch for $tmp"
    mv -n "$tmp" "$file"
  fi
  digest="$(sha256_of "$file")"
  [[ "${digest%% *}" == "$expected" ]] || die "checksum mismatch for $file"
  log "Verified $file"
}

# Wiktionary changes, so there is no fixed checksum: the file records the source
# and the SHA-256 of the extract it was built from.
build_words() {
  local dir="${REPO_ROOT}/thirds/datasets/words" python="${VENV_DIR}/bin/python" extract
  extract="$dir/wiktionary-en-it-es.jsonl.gz"
  if [[ -e "$dir/words.sqlite3" ]]; then log "Keeping $dir/words.sqlite3"; return; fi
  [[ -x "$python" ]] || die "--with-words needs the virtual environment"
  mkdir -p "$dir"
  if [[ ! -e "$extract" ]]; then
    log "Reading Wiktionary (3 GB, a few minutes)"
    curl -fLsS https://kaikki.org/dictionary/raw-wiktextract-data.jsonl.gz | gunzip -c \
      | "$python" -m ragdoll.engine.wordpack extract --out "$extract" || die "reading Wiktionary failed"
  fi
  "$python" -m ragdoll.engine.wordpack build --wiktionary "$extract" \
    --wordnet "${REPO_ROOT}/thirds/datasets/wordnet" --out "$dir/words.sqlite3" || die "building the word file failed"
}

# Downloads only the files listed in OPC_FILES at OPC_REVISION and checks each
# SHA-256; files already present with the right checksum are kept.
fetch_opc_sft() {
  local entry rel want file digest hf missing=()
  for entry in "${OPC_FILES[@]}"; do
    rel="${entry% *}"; want="${entry#* }"; file="${OPC_DIR}/${rel}"
    if [[ -e "$file" ]]; then
      digest="$(sha256_of "$file")"
      [[ "${digest%% *}" == "$want" ]] && continue
      log "Replacing ${file} (checksum mismatch)"
      rm -f -- "$file"
    fi
    missing+=("$rel")
  done
  if [[ ${#missing[@]} -gt 0 ]]; then
    hf="$(hf_cli)" || die "--with-opc-sft requires the Hugging Face hf CLI (pip install huggingface_hub)"
    log "Downloading ${#missing[@]} file(s) of ${OPC_REPO} at ${OPC_REVISION:0:12}"
    "$hf" download "$OPC_REPO" "${missing[@]}" README.md --repo-type dataset \
      --revision "$OPC_REVISION" --local-dir "$OPC_DIR"
  fi
  for entry in "${OPC_FILES[@]}"; do
    rel="${entry% *}"; want="${entry#* }"; file="${OPC_DIR}/${rel}"
    digest="$(sha256_of "$file")"
    [[ "${digest%% *}" == "$want" ]] || die "checksum mismatch for ${file}"
  done
  log "Verified ${OPC_REPO} in ${OPC_DIR}"
}

# --- cheetah (git submodule) -------------------------------------------------
#
# The recorded commit lives in ragdoll's index; .gitmodules tracks branch main.
# A fresh checkout is moved from the detached recorded commit onto main so that
# commits made in thirds/cheetah land on a branch.

sync_cheetah() {
  if [[ ! -e "${CHEETAH_DIR}/.git" ]]; then
    log "Initializing submodule thirds/cheetah"
    git -C "$REPO_ROOT" submodule update --init thirds/cheetah
    git -C "$CHEETAH_DIR" checkout --quiet main
    git -C "$CHEETAH_DIR" pull --ff-only --quiet
  elif [[ "$DO_UPDATE" -eq 1 ]]; then
    if git -C "$CHEETAH_DIR" symbolic-ref --quiet HEAD >/dev/null; then
      log "Updating thirds/cheetah"
      # --ff-only never rewrites local commits; on divergence fix it by hand.
      git -C "$CHEETAH_DIR" pull --ff-only \
        || warn "could not fast-forward thirds/cheetah; resolve it there by hand"
    else
      warn "thirds/cheetah is on a detached HEAD; not updating"
    fi
  fi
  log "cheetah ready: ${CHEETAH_DIR} @ $(git -C "$CHEETAH_DIR" rev-parse --short HEAD)"
}

# Rebuild only when the binary is missing or a Go source / go.mod is newer, so
# re-running the script is cheap. A failed build stops the script: a stale
# binary would silently serve an older protocol.
build_cheetah() {
  if ! command -v go >/dev/null 2>&1; then
    warn "Go not found: cheetah-server not built (install Go >= 1.24, or use the memory store)"
    return
  fi
  local newer=""
  if [[ -x "$CHEETAH_SERVER" ]]; then
    newer="$(find "${CHEETAH_DIR}/src" "${CHEETAH_DIR}/go.mod" -newer "$CHEETAH_SERVER" \
      \( -name '*.go' -o -name 'go.mod' \) -print 2>/dev/null)"
    if [[ -z "$newer" ]]; then
      log "cheetah-server is up to date"
      return
    fi
  fi
  log "Building cheetah-server with $(go env GOVERSION)"
  (cd "$CHEETAH_DIR" && go build -o "$CHEETAH_SERVER" ./src) || die "cheetah-server build failed"
}

install_cheetah_client() {
  local vpy="${VENV_DIR}/bin/python"
  if [[ ! -x "$vpy" ]]; then
    warn "no virtualenv at ${VENV_DIR}: cheetah_db client not installed"
    return
  fi
  log "Installing the cheetah_db client (editable) into ${VENV_DIR#"${REPO_ROOT}/"}"
  "$vpy" -m pip install --quiet -e "${CHEETAH_DIR}/binders/python"
}

# --- llama.cpp (GGUF conversion and quantization) ---------------------------

setup_llama_cpp() {
  command -v git >/dev/null 2>&1 || die "git is required"
  if [[ ! -d "${LLAMA_CPP_DIR}/.git" ]]; then
    log "Cloning llama.cpp into ${LLAMA_CPP_DIR#"${REPO_ROOT}/"}"
    git clone --depth 1 "$LLAMA_CPP_URL" "$LLAMA_CPP_DIR"
  elif [[ "$DO_UPDATE" -eq 1 ]]; then
    log "Updating llama.cpp"
    git -C "$LLAMA_CPP_DIR" pull --ff-only || warn "llama.cpp: fast-forward failed, left as is"
  fi
  command -v cmake >/dev/null 2>&1 || die "cmake is required to build llama-quantize"
  log "Building llama-quantize and llama-imatrix (CPU build; quantization needs no GPU)"
  cmake -S "$LLAMA_CPP_DIR" -B "${LLAMA_CPP_DIR}/build" -DCMAKE_BUILD_TYPE=Release \
    -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=OFF >/dev/null
  cmake --build "${LLAMA_CPP_DIR}/build" --target llama-quantize llama-imatrix -j 8 >/dev/null \
    || die "llama-quantize / llama-imatrix build failed"
  local vpy="${VENV_DIR}/bin/python"
  if [[ -x "$vpy" ]]; then
    log "Installing llama.cpp gguf-py (editable) and sentencepiece into the venv"
    "$vpy" -m pip install --quiet -e "${LLAMA_CPP_DIR}/gguf-py" sentencepiece
  else
    warn "no virtualenv at ${VENV_DIR}: gguf-py not installed"
  fi
  log "llama.cpp at $(git -C "$LLAMA_CPP_DIR" rev-parse --short HEAD)"
}

# --- Main ---------------------------------------------------------------------

if [[ "$DO_VENV" -eq 1 ]]; then setup_venv; fi
if [[ "$DO_CHEETAH" -eq 1 ]]; then
  command -v git >/dev/null 2>&1 || die "git is required"
  sync_cheetah
  if [[ "$DO_CHEETAH_BUILD" -eq 1 ]]; then build_cheetah; fi
  install_cheetah_client
fi
if [[ "$DO_GGUF" -eq 1 || "$DO_BASE" -eq 1 ]]; then require_git_lfs; fi
if [[ "$DO_GGUF" -eq 1 ]]; then fetch_gguf; fi
if [[ "$DO_BASE" -eq 1 ]]; then fetch_base; fi
if [[ "$DO_PRETRAINED" -eq 1 ]]; then fetch_pretrained; fi
if [[ "$DO_WORDNET" -eq 1 ]]; then
  fetch_wordnet wordnet.zip cbda5ea6eef7f36a97a43d4a75f85e07fccbb4f23657d27b4ccbc93e2646ab59
  fetch_wordnet omw-1.4.zip 3b941e664852f3297b6040236626065796a2aaf7d7f9eec8779a3beaa1096c2d
fi
if [[ "$DO_WORDS" -eq 1 ]]; then build_words; fi
if [[ "$DO_OPC" -eq 1 ]]; then fetch_opc_sft; fi
if [[ "$DO_LLAMA_CPP" -eq 1 ]]; then setup_llama_cpp; fi
log "Done"
