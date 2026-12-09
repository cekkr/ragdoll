# ragdoll — AI Agent Reference

ragdoll builds a purpose-made retrieval-augmented generation (RAG) system: a relatively small large language model (LLM) is fine-tuned to answer questions and carry out multi-step procedures by querying a knowledge graph, instead of relying on what a large general model happens to memorize. The project is a Python package under [`src/`](src) split into three parts: **dataset** generation/validation, **fine-tuning** and evaluation, and the **engine** (graph store, graph queries, and the request interface that drives the resulting model).

**Status: scaffold.** The repository contains the package layout, the canonical path module, the environment/model/dependency setup script and its tests. No dataset, training, retrieval or serving code exists yet; everything beyond setup is `Planned` in [`ROADMAP.md`](ROADMAP.md).

**This project is not:** a general chatbot, a wrapper around a hosted LLM API, a vector-store-only RAG demo, or a model-training framework. Teacher LLMs may help *generate data*; they are never the runtime answer path.

Vocabulary used below:

- **Reference model** — the base LLM the project currently targets: `Qwen/Qwen3.5-9B`. Constants live in [`src/ragdoll/paths.py`](src/ragdoll/paths.py).
- **Quantized reference model** — the default model file for local inference: the GGUF (llama.cpp file format) `Q4_K_M` (4-bit "K-quant", medium) file from the third-party repo `unsloth/Qwen3.5-9B-GGUF`, ~5.7 GB. It is **inference-only**.
- **Base model** — the full-precision BF16 Hugging Face checkpoint `Qwen/Qwen3.5-9B` (~19.3 GB). Required for fine-tuning; fetched only on request.
- **Teacher LLM** — any external model used to generate or grade training data.
- **Knowledge graph (KG)** — the engine's store of entities, relations, documents and procedures that retrieval queries.
- **Procedure** — an ordered, possibly branching set of steps the model must retrieve and execute or explain faithfully.
- **cheetah** (`cheetah-db`) — a sibling project by the same author: a single-binary Go key/value + graph + prediction database server with a newline-delimited TCP text protocol, graph queries and associative recall (`GRAPH_RECALL`), and a dependency-free Python client (`cheetah_db`, in `binders/python/`). MIT licence. Cloned into `thirds/cheetah/`; the leading candidate KG backend (decision open in [`ROADMAP.md`](ROADMAP.md)).
- **`thirds/`** — untracked directory for third-party checkouts (model weights, cheetah).

## Read This First

Source-of-truth order (higher wins; report and resolve conflicts rather than silently picking a side):

1. [`LICENSE`](LICENSE) — Apache-2.0 for this repository. Model and dataset licences are separate (see *Data, Security, Privacy, and Compatibility Boundaries*).
2. This file's *Essential Project Principles* and *Critical Implementation Contracts*.
3. Tests in [`tests/`](tests) — executable contracts (currently only path/setup consistency).
4. Source in [`src/ragdoll/`](src/ragdoll), [`scripts/setup_env.sh`](scripts/setup_env.sh) and [`pyproject.toml`](pyproject.toml).
5. [`README.md`](README.md) — short human-facing overview and quick start.
6. [`ROADMAP.md`](ROADMAP.md) — planned work, open decisions, and phase exit criteria. A roadmap item does not prove a feature exists.
7. Git history.

[`CLAUDE.md`](CLAUDE.md) only imports this file for Claude Code; do not put separate rules there. There are no nested `AGENTS.md` files in ragdoll. `thirds/cheetah/AGENTS.md` (untracked by ragdoll, owned by the cheetah repository) governs all work inside `thirds/cheetah/`; read it completely before editing cheetah.

## Collaboration and Maintenance Rules

- **Keep this file true at every commit.** Any change that adds, moves, renames or deletes a file, symbol, command, extra, environment variable or feature status updates the matching section here in the same commit. Follow the edit-by-edit table in the bootstrap protocol this file was built from (summarized in *Task Start and Handoff Checklist*).
- **Roadmap discipline.** New ideas, optimizations and open questions go into [`ROADMAP.md`](ROADMAP.md). Move an item to *Shipped* here only after it is implemented and verified by a test or a recorded evaluation run.
- **Tests with code.** Every new module under `src/ragdoll/` ships with focused tests under `tests/` mirroring its path (`src/ragdoll/dataset/foo.py` → `tests/dataset/test_foo.py`). Tests MUST NOT download models or call teacher LLMs by default; gate such tests behind an explicit pytest marker and document it here when added.
- **Generated and runtime data is never committed.** Model weights, generated datasets, checkpoints, adapters, graph databases, caches and `.venv/` stay out of git. `thirds/*` is ignored except [`thirds/README.md`](thirds/README.md). When adding a new output directory, add it to [`.gitignore`](.gitignore) and document it here.
- **Preserve the user's work.** Never reset, clean or overwrite untracked files, `thirds/` clones or `.venv/` to make a task easier.
- **Style.** Python ≥ 3.11, `ruff` for lint and formatting (line length 100, configured in [`pyproject.toml`](pyproject.toml)). Use `pathlib`, type hints and `from __future__ import annotations`.
- **ragdoll commits.** Work is committed directly on `main`. Commit-message and release conventions are not yet defined — ask before introducing one.
- **cheetah commits — direct on `main` allowed.** When work on ragdoll reveals a *general* fix, improvement or feature for cheetah (useful to any cheetah user, not only to ragdoll), an agent MAY implement it in `thirds/cheetah/` and commit it directly on cheetah's `main` branch, without a feature branch or pull request. Conditions:
  - follow `thirds/cheetah/AGENTS.md` (its tests: `go build ./...`, `go vet ./...`, `go test ./src`, plus the binder tests it lists for client changes) and update that file in the same cheetah commit;
  - keep ragdoll-specific glue (schemas, prompt formats, ingestion logic) in `ragdoll.engine`, never in cheetah;
  - one cheetah commit per coherent change, never mixed with ragdoll files (they are separate repositories);
  - after verifying ragdoll against the new cheetah commit, run `scripts/setup_env.sh --skip-venv --skip-model --pin-cheetah` and commit the updated [`thirds/cheetah.pin`](thirds/cheetah.pin) in ragdoll;
  - pushing to cheetah's `origin/main` publishes to its shared repository: push only when the user asks for it.

## Essential Project Principles

These are the initial design decisions for the project. Changing one requires an explicit decision recorded in [`ROADMAP.md`](ROADMAP.md) (*Decisions*) and an update here.

### Strict three-part separation with one-way dependencies

- `ragdoll.dataset` produces data files; `ragdoll.finetune` consumes those files and produces model artifacts (adapters, merged weights, eval reports); `ragdoll.engine` consumes model artifacts and the KG at runtime.
- `ragdoll.engine` MUST NOT import `ragdoll.dataset` or `ragdoll.finetune`. `ragdoll.finetune` MUST NOT import `ragdoll.dataset` internals; it reads dataset files through a shared, versioned schema.
- Anything shared by two or more parts (paths, record schemas, prompt/chat templates, graph-context serialization) lives in a top-level shared module (today: [`src/ragdoll/paths.py`](src/ragdoll/paths.py)), never copied between subpackages.

### Train skills into the weights, keep facts in the graph

- Fine-tuning teaches the model *how* to work: when and how to query the KG, how to use retrieved context, how to follow and report procedures, and when to say the context is insufficient.
- Facts and procedures that change or must be auditable live in the KG and reach the model through retrieval. Training data MUST present them as retrieved context, not as answers the model is expected to recall without context.
- The prompt format used to serialize graph context at training time MUST be byte-identical to the one the engine uses at inference. One shared serializer owns it (Planned).

### Evaluation before claims

- Every dataset version and every trained model is compared against a recorded baseline (the unmodified reference model, with and without retrieval) on held-out data before it is called an improvement.
- Evaluation splits are never used for training, prompt tuning or few-shot examples. Deduplication and leakage checks run across splits.

### Provenance and reproducibility

- Every generated record carries its source (dataset name/version or teacher model id + prompt version), licence, and generation parameters.
- Every training run records the base model id and git commit (printed by [`scripts/setup_env.sh`](scripts/setup_env.sh)), dataset version, full config and seed.

### Small-model, local-first

- The target is a model that runs on a single consumer machine. Default inference uses the quantized GGUF; full-precision weights are fetched only for fine-tuning.
- The reference model is a configuration value, not an assumption: its id, repo and quantization appear only in [`src/ragdoll/paths.py`](src/ragdoll/paths.py) and [`scripts/setup_env.sh`](scripts/setup_env.sh). Code MUST NOT hard-code `Qwen`, `Qwen3.5-9B`, `Q4_K_M` or a `thirds/...` path elsewhere.

## Critical Implementation Contracts

- **Model locations come from `ragdoll.paths`.** Use `reference_gguf_path()` for inference and `reference_model_dir()` for fine-tuning. Both honour environment overrides (`RAGDOLL_REFERENCE_GGUF`, `RAGDOLL_REFERENCE_MODEL_DIR`). Enforced by [`tests/test_paths.py`](tests/test_paths.py).
- **Script and Python constants stay in sync.** `MODEL_ID`, `GGUF_REPO`, `GGUF_QUANT` in [`scripts/setup_env.sh`](scripts/setup_env.sh) MUST equal `REFERENCE_MODEL_ID`, `REFERENCE_GGUF_REPO`, `REFERENCE_GGUF_QUANT` in [`src/ragdoll/paths.py`](src/ragdoll/paths.py); `test_setup_script_constants_match_paths` checks the exact `NAME="value"` lines. Changing the reference model means editing both files and this document.
- **GGUF is inference-only.** Fine-tuning MUST load the BF16 base model (`scripts/setup_env.sh --with-base`), not the GGUF. A trained adapter is applied to, or merged into, the base model and then re-quantized for engine use (export path Planned).
- **The GGUF repo is third-party.** Qwen publishes no official GGUF for this model; `unsloth/Qwen3.5-9B-GGUF` (Apache-2.0) is a repack. Record its git commit alongside any evaluation result, because a re-upload can change the file under the same name.
- **No weights, secrets or generated data in git.** Hugging Face tokens and teacher-LLM API keys come from the environment only; none are defined yet. The setup script needs no token because both model repos are public.
- **cheetah is a nested clone, not a submodule.** ragdoll's repository uses SHA-256 object ids (`extensions.objectformat = sha256` in `.git/config`); cheetah uses SHA-1, and git refuses a submodule across hash algorithms ("cannot add a submodule of a different hash algorithm"). Do not run `git submodule add` for it. `thirds/cheetah/` is ignored; [`thirds/cheetah.pin`](thirds/cheetah.pin) (tracked) records the cheetah commit ragdoll was last verified against. [`scripts/setup_env.sh`](scripts/setup_env.sh) clones cheetah when missing and pulls it (`--ff-only`) on **every** run.
- **The setup script never touches global git config.** It installs git-lfs hooks with `git lfs install --local` inside each clone. Keep it that way.

## Architecture and Data/Control Flow

Target architecture (only the setup path exists today):

```text
existing datasets ─┐
teacher LLMs ──────┼─▶ ragdoll.dataset ──▶ versioned dataset files (+ validation report)
source documents ──┘          │                          │
                              └──▶ KG ingestion (Planned) │
                                        │                 ▼
                                        │         ragdoll.finetune ──▶ adapter / merged model ──▶ GGUF export
                                        ▼                 ▲ base model (BF16, thirds/)            │
request ──▶ ragdoll.engine interface ──▶ query planning ──▶ graph queries ──▶ context assembly ──▶ fine-tuned model (GGUF) ──▶ answer + cited sources
```

Current flow: [`scripts/setup_env.sh`](scripts/setup_env.sh) → creates `.venv/`, installs the package (editable) → clones or pulls cheetah into `thirds/cheetah/` and checks it against `thirds/cheetah.pin` → clones `unsloth/Qwen3.5-9B-GGUF` metadata into `thirds/Qwen3.5-9B-GGUF/` → downloads only `Qwen3.5-9B-Q4_K_M.gguf` → (`--with-base`) clones `Qwen/Qwen3.5-9B` into `thirds/Qwen3.5-9B/` with all weights. Python code finds those files through [`src/ragdoll/paths.py`](src/ragdoll/paths.py).

Process and trust boundaries: huggingface.co (model download, setup only); github.com (cheetah clone/pull, setup only); the cheetah server (planned KG backend, a separate local process reached over TCP); teacher LLM providers (dataset generation only, Planned); everything else runs locally.

## Linked Source Tree and File Reference

### [`pyproject.toml`](pyproject.toml)

Package metadata (setuptools, `src/` layout, package `ragdoll`), Python requirement (`>=3.11`), optional extras, and pytest/ruff configuration. Add runtime dependencies to the extra of the part that needs them rather than to `dependencies`, so dataset tooling does not pull in llama.cpp and the engine does not pull in torch.

- **Key parts:**
  - `[project.optional-dependencies]` — `dev` (pytest, ruff), `gguf` (llama-cpp-python, builds llama.cpp from source), `ml` (torch, transformers, accelerate, safetensors). All unpinned until first real use.
  - `[tool.setuptools.packages.find] where = ["src"]` — package discovery.
  - `[tool.pytest.ini_options]`, `[tool.ruff]` — test path and lint settings.
- **Called by / depends on:** `pip install -e` in [`scripts/setup_env.sh`](scripts/setup_env.sh).
- **Common mistakes:** Pinning a version without verifying it supports `qwen3_5` (see pitfalls). Adding heavy ML packages to the base `dependencies`.

### [`scripts/setup_env.sh`](scripts/setup_env.sh)

The only bootstrap entry point. Creates the virtualenv, installs the package, keeps the cheetah clone current, and fetches the reference model(s) into `thirds/`. Network access: PyPI (venv step), github.com (cheetah) and huggingface.co (model steps). It does not configure accelerators, download datasets, build the cheetah server or install its Python client.

- **Key functions and subparts:**
  - Constants `MODEL_ID`, `GGUF_REPO`, `GGUF_QUANT`, `CHEETAH_DIR` — must match `ragdoll.paths` (tested). `GGUF_FILE` is derived as `<model name>-<quant>.gguf`. `CHEETAH_URL`, `CHEETAH_PIN_FILE` are script-only.
  - `find_python` — honours `--python`, else tries `python3.12`, `python3.13`, `python3.14`, `python3.11`, `python3` and takes the first ≥ 3.11 (older 3.12/3.13 first because ML wheels lag new CPython releases).
  - `setup_venv` — creates or reuses `.venv/` (refuses a venv older than 3.11), upgrades pip, installs `-e .[<extras>]`.
  - `hf_clone <repo> <dest> <min_gb> [include]` — clones with `GIT_LFS_SKIP_SMUDGE=1` (metadata only), checks free disk space for new clones, installs LFS hooks locally, verifies the include file exists in the repo, runs `git lfs pull` (restricted by `--include` when given), then counts LFS entries still marked `-` (pointer only) and fails if any requested file is missing. Re-running resumes. `--update` fast-forwards an existing clone first.
  - `fetch_gguf` / `fetch_base` — call `hf_clone` for the quantized repo (one file; needs 12 GiB free because the LFS store and the checkout each hold a copy) and the base repo (all LFS files; 40 GiB), and print the `export` hint when a non-default location or quant is used.
  - `sync_cheetah` — clones cheetah if missing, otherwise `git pull --ff-only` on the current branch every run (warns, does not fail, on divergence or detached HEAD; never rewrites local commits), then warns if HEAD does not contain the commit in `thirds/cheetah.pin`, or with `--pin-cheetah` writes HEAD into it. Runs before the model steps.
- **Options:** `--python`, `--venv`, `--extras`, `--skip-venv`, `--quant`, `--gguf-dest`, `--skip-gguf`, `--with-base`, `--base-dest`, `--skip-cheetah`, `--pin-cheetah`, `--skip-model`, `--update`, `-h`. `--skip-model` does not skip cheetah; `--update` only affects model clones (cheetah is always pulled).
- **Tests:** [`tests/test_paths.py`](tests/test_paths.py) checks the constants. Script behaviour is verified manually (see *Build, Run, Debug, and Release*); no automated shell test exists.
- **Common mistakes:** Piping a command into `grep -q` under `set -o pipefail` (see pitfall *`grep -q` in a pipeline under pipefail*). Running plain `git clone` with smudge on — it downloads every quantization (~150 GB in the GGUF repo). Using `git lfs install` without `--local` — it rewrites the user's global git config. Assuming `git lfs ls-files` lists files with spaces correctly in the awk check — current repo filenames have none.

### [`src/ragdoll/__init__.py`](src/ragdoll/__init__.py)

Package root. Holds `__version__` and the docstring describing the three subpackages. Keep it import-light: importing `ragdoll` MUST NOT import torch, transformers or llama-cpp.

### [`src/ragdoll/paths.py`](src/ragdoll/paths.py)

Single owner of filesystem locations and reference-model identity. Change model id, repo, quantization or default directories here (and in the setup script).

- **Key functions and subparts:**
  - `REFERENCE_MODEL_ID`, `REFERENCE_GGUF_REPO`, `REFERENCE_GGUF_QUANT` — model identity constants.
  - `REFERENCE_GGUF_ENV` (`RAGDOLL_REFERENCE_GGUF`), `REFERENCE_MODEL_DIR_ENV` (`RAGDOLL_REFERENCE_MODEL_DIR`) — override variable names.
  - `REPO_ROOT` — `Path(__file__).parents[2]`; `THIRDS_DIR` — `REPO_ROOT / "thirds"`; `CHEETAH_DIR` — `THIRDS_DIR / "cheetah"`.
  - `reference_gguf_path()` — GGUF file for inference; default `thirds/Qwen3.5-9B-GGUF/Qwen3.5-9B-Q4_K_M.gguf`.
  - `reference_model_dir()` — BF16 base directory for fine-tuning; default `thirds/Qwen3.5-9B`.
- **Called by / depends on:** nothing yet; all future model-loading code.
- **Tests:** [`tests/test_paths.py`](tests/test_paths.py).
- **Common mistakes:** `REPO_ROOT` is only meaningful in a source checkout or editable install; a non-editable wheel install points it into `site-packages`. Functions return paths without checking existence — callers MUST check and point the user to the setup script.

### [`src/ragdoll/dataset/__init__.py`](src/ragdoll/dataset/__init__.py)

Scaffold for dataset generation and validation (builders from existing datasets and teacher LLMs; validators for schema, duplicates, leakage, licences). Docstring only. See [`ROADMAP.md`](ROADMAP.md) phase 1.

### [`src/ragdoll/finetune/__init__.py`](src/ragdoll/finetune/__init__.py)

Scaffold for fine-tuning and evaluating the reference model on dataset files. Docstring only. See [`ROADMAP.md`](ROADMAP.md) phase 2.

### [`src/ragdoll/engine/__init__.py`](src/ragdoll/engine/__init__.py)

Scaffold for the runtime: KG storage, graph queries, retrieval, context assembly and the request interface driving the fine-tuned model. Docstring only. See [`ROADMAP.md`](ROADMAP.md) phases 3–4.

### [`tests/test_paths.py`](tests/test_paths.py)

Tests repository-root detection, default model paths, environment overrides, and that the setup script's constants match `ragdoll.paths`. Runs offline in well under a second.

### [`thirds/README.md`](thirds/README.md)

Explains what `thirds/` holds and how to populate it. Untracked runtime contents: `thirds/cheetah/` (git clone, always pulled), `thirds/Qwen3.5-9B-GGUF/` (git clone, one GGUF downloaded) and, optionally, `thirds/Qwen3.5-9B/` (git clone, full weights).

### [`thirds/cheetah.pin`](thirds/cheetah.pin)

One line: the full cheetah commit id ragdoll was last verified against. Written only by `scripts/setup_env.sh --pin-cheetah`; read by `sync_cheetah`, which warns when the checkout does not contain it. Update it in the ragdoll commit that depends on a new cheetah commit, never by hand-editing to silence the warning.

### [`.gitignore`](.gitignore)

Standard GitHub Python template plus the `thirds/*`, `!thirds/README.md`, `!thirds/*.pin` rules at the end. The template already ignores `.venv/`, `.env`, `build/`, `dist/` and `lib/` (so never name a source directory `lib/`). No dataset, checkpoint or graph-database directory is ignored yet: add each explicitly when introduced.

### [`README.md`](README.md), [`ROADMAP.md`](ROADMAP.md), [`CLAUDE.md`](CLAUDE.md), [`LICENSE`](LICENSE)

Human overview and quick start; planned work and open decisions; Claude Code import of this file; Apache-2.0 licence text.

## Features and Recurring Development Pitfalls

### Environment and model bootstrap — Shipped

- **Behavior:** one command prepares `.venv/`, clones or pulls cheetah, and downloads the Q4_K_M GGUF; `--with-base` adds the BF16 checkpoint. Idempotent and resumable.
- **Flow and owners:** [`scripts/setup_env.sh`](scripts/setup_env.sh) (`setup_venv`, `sync_cheetah`, `hf_clone`, `fetch_gguf`, `fetch_base`) → `thirds/` → [`src/ragdoll/paths.py`](src/ragdoll/paths.py).
- **Constraints:** needs git, git-lfs, Python ≥ 3.11, network; ≥ 12 GiB free for the GGUF, ≥ 40 GiB for the base.
- **Tests and gaps:** constants covered by [`tests/test_paths.py`](tests/test_paths.py). Verified manually: the default GGUF download (file SHA-256 equals its LFS oid), cheetah clone, pull on re-run, pin mismatch warning, `--pin-cheetah`/`--skip-cheetah` guard, bad-`--quant` rejection. `--with-base` has not been run yet.

### Dataset generation and validation — Planned

See [`ROADMAP.md`](ROADMAP.md) phase 1. Owner: `ragdoll.dataset`.

### Fine-tuning and evaluation — Planned

See [`ROADMAP.md`](ROADMAP.md) phase 2. Owner: `ragdoll.finetune`.

### Graph engine and request interface — Planned

See [`ROADMAP.md`](ROADMAP.md) phases 3–4. Owner: `ragdoll.engine`. cheetah (`thirds/cheetah/`) is the candidate KG backend: a separate Go server process (`go build -o cheetah-server ./src` inside `thirds/cheetah/`, Go ≥ 1.24) reached through its Python client `cheetah_db`. Neither the server build nor the client install is automated yet.

### Qwen3.5-9B is not a plain causal-LM checkpoint

- **Symptom / wrong assumption:** treating it like Qwen2/Qwen3 text models — `AutoModelForCausalLM` load errors, missing keys, or unexpected vision inputs.
- **Cause and invariant:** the base `config.json` declares `Qwen3_5ForConditionalGeneration`, `model_type: "qwen3_5"`, an image-text-to-text pipeline, and a hybrid stack (3 linear-attention layers per full-attention layer, 32 layers). Text weights live under `model.language_model.*`. It was written by transformers `4.57.0.dev0`; the minimum released version that loads it is Unknown — verify before pinning. The GGUF repo ships vision projectors (`mmproj-*.gguf`) separately; the setup script does not download them because ragdoll is text-only.
- **Risk area:** future loaders in `ragdoll.finetune` and `ragdoll.engine`; extras in [`pyproject.toml`](pyproject.toml).
- **Safe pattern / regression check:** load through one model-loading helper per backend, verify with a smoke test gated behind a marker, and record the working library versions here.
- **Status:** deliberate limitation of the reference model.

### Memory budget on the development machine

- **Symptom / wrong assumption:** expecting to fine-tune or even load the BF16 base locally.
- **Cause and invariant:** the current development machine is Apple Silicon (arm64) with 16 GB unified memory; BF16 weights alone are ~19.3 GB. Local work uses the 5.7 GB Q4_K_M GGUF. Local fine-tuning needs a 4-bit approach (QLoRA-style or MLX) or remote hardware — decision open in [`ROADMAP.md`](ROADMAP.md).
- **Status:** known constraint.

### `grep -q` in a pipeline under pipefail

- **Symptom:** a presence check in [`scripts/setup_env.sh`](scripts/setup_env.sh) reports a file as missing even though it is listed (first seen as "`Qwen3.5-9B-Q4_K_M.gguf is not in unsloth/Qwen3.5-9B-GGUF`").
- **Cause and invariant:** the script runs with `set -euo pipefail`. In `cmd | grep -q pattern`, grep exits on the first match, `cmd` dies with SIGPIPE (status 141), and pipefail makes the whole pipeline fail — the check then fails exactly when it should succeed, and only for long enough outputs. Never pipe a producer into `grep -q` (or `head`) in this script.
- **Safe pattern / regression check:** capture first, then test: `out="$(cmd)"; grep -qxF -- "$x" <<<"$out"` (as in `hf_clone`). Check both a valid and an invalid `--quant`; a check that rejects a bogus value proves nothing on its own.
- **Status:** fixed regression risk.

### SHA-256 ragdoll repository vs SHA-1 dependencies

- **Symptom:** `git submodule add` fails with "cannot add a submodule of a different hash algorithm" / "unable to index file".
- **Cause and invariant:** ragdoll was initialized with SHA-256 object ids; most third-party repos (cheetah, Hugging Face model repos) are SHA-1. Git cannot reference a commit of another hash algorithm. Third-party repos are therefore plain clones under ignored `thirds/`, synced by [`scripts/setup_env.sh`](scripts/setup_env.sh), with versions recorded in tracked `thirds/*.pin` files or printed commit ids.
- **Safe pattern:** add new external repos the same way as `sync_cheetah` (clone/pull + pin), never as submodules or subtrees.
- **Status:** deliberate limitation.

### Python version selection

- **Symptom:** `/usr/bin/python3` on macOS is 3.9 and is rejected; on the development machine the script picks Homebrew `python3.14` because 3.12/3.13 are not installed. Whether torch and llama-cpp-python install cleanly on 3.14 is Unknown — verify when installing `ml`/`gguf`; if not, install 3.12 and pass `--python python3.12` after removing `.venv/`.
- **Status:** known risk.

## Interface Ownership Map

- Shell: `scripts/setup_env.sh [options]` → [`scripts/setup_env.sh`](scripts/setup_env.sh).
- Library: `ragdoll.paths.reference_gguf_path`, `ragdoll.paths.reference_model_dir` → [`src/ragdoll/paths.py`](src/ragdoll/paths.py).
- Environment variables: `RAGDOLL_REFERENCE_GGUF`, `RAGDOLL_REFERENCE_MODEL_DIR` → [`src/ragdoll/paths.py`](src/ragdoll/paths.py).
- Pinned dependency versions: [`thirds/cheetah.pin`](thirds/cheetah.pin) → `sync_cheetah` in [`scripts/setup_env.sh`](scripts/setup_env.sh).
- Dataset CLIs, training CLIs, engine CLI/HTTP API: none yet (Planned).

## Build, Run, Debug, and Release

Prerequisites: macOS or Linux with bash, git, git-lfs (`brew install git-lfs`), Python ≥ 3.11.

```bash
scripts/setup_env.sh                         # .venv + dev extras + cheetah pull + Q4_K_M GGUF (~5.7 GB, network)
scripts/setup_env.sh --skip-model            # environment + cheetah pull, no model download
scripts/setup_env.sh --skip-venv             # model only
scripts/setup_env.sh --skip-venv --with-base # also BF16 base for fine-tuning (~19.3 GB)
scripts/setup_env.sh --extras dev,gguf       # add llama-cpp-python (compiles llama.cpp)
scripts/setup_env.sh --skip-venv --update    # also fast-forward model clones, fetch missing files
scripts/setup_env.sh --skip-venv --skip-model --pin-cheetah  # record current cheetah HEAD in thirds/cheetah.pin
source .venv/bin/activate
```

Checks (offline, no data mutation):

```bash
.venv/bin/pytest -q
.venv/bin/ruff check src tests
.venv/bin/ruff format --check src tests
bash -n scripts/setup_env.sh
```

Debugging the model clone: `git -C thirds/Qwen3.5-9B-GGUF lfs ls-files` (`*` = downloaded, `-` = pointer only) and `git -C thirds/Qwen3.5-9B-GGUF rev-parse HEAD` for the commit to record. Inside `thirds/cheetah/`, use cheetah's own commands from its `AGENTS.md`. Packaging, release and CI: none yet.

## Test Ownership Map

- Path constants, defaults, overrides, script/Python consistency → [`tests/test_paths.py`](tests/test_paths.py).
- Setup script runtime behaviour (downloads, cheetah sync, pin) → no automated test (manual verification only).
- cheetah itself → its own tests in `thirds/cheetah/` (see its `AGENTS.md`).
- Dataset, fine-tuning, engine → no code, no tests yet.

## Data, Security, Privacy, and Compatibility Boundaries

- **Canonical vs derived:** source datasets/documents and the KG schema will be canonical; generated datasets, adapters, merged/quantized models, eval reports and graph databases are derived and reproducible from recorded inputs. Model files in `thirds/` are third-party and never edited in place.
- **Licences:** `Qwen/Qwen3.5-9B` and `unsloth/Qwen3.5-9B-GGUF` are Apache-2.0 (per their Hugging Face model cards); cheetah is MIT. Every imported dataset and teacher LLM MUST have its licence and terms of use recorded, including whether its outputs may be used to train other models; do not use a source whose terms forbid it.
- **Secrets:** Hugging Face tokens and teacher-LLM API keys come from environment variables or untracked `.env` files (already ignored); never commit them or write them to generated datasets or logs.
- **Personal data:** do not ingest personal data into datasets or the KG without an explicit decision recorded in [`ROADMAP.md`](ROADMAP.md).
- **Compatibility:** no public API or file format is promised yet. The dataset record schema and graph-context prompt format will become versioned contracts once introduced (Planned).

## Current Status and Known Gaps

### Shipped

- Package layout under `src/ragdoll/` with three subpackages and `ragdoll.paths`.
- `scripts/setup_env.sh`: virtualenv setup, cheetah clone/pull with pin check, and Q4_K_M GGUF / optional BF16 base download into `thirds/`. Verified download: `Qwen3.5-9B-Q4_K_M.gguf` (5,680,522,464 bytes, SHA-256 `03b74727…b7e8`) from `unsloth/Qwen3.5-9B-GGUF` commit `3885219b6810b007914f3a7950a8d1b469d598a5`.
- Offline tests for path and setup-script consistency.

### Experimental / Scaffold

- `ragdoll.dataset`, `ragdoll.finetune`, `ragdoll.engine` — docstrings only.
- `gguf` and `ml` extras — declared, unpinned, never installed or exercised.

### Known Gaps

- No verified loader for the reference model in any backend (llama.cpp or transformers).
- No CI, no commit-message conventions, no automated test of the setup script.
- cheetah server build and `cheetah_db` client install are manual; nothing in ragdoll calls cheetah yet.
- Fine-tuning hardware/approach undecided (see *Memory budget*).

### Near-Term Priorities

1. Verify GGUF inference locally and pin the working `gguf` extra ([`ROADMAP.md`](ROADMAP.md) phase 0).
2. Define the dataset record schema and the shared graph-context serializer (phase 1).
3. Build the baseline evaluation harness before any training (phases 1–2).

## Task Start and Handoff Checklist

1. Read this file completely and check `git status` (and `git -C thirds/cheetah status` when touching cheetah); preserve unrelated changes and everything under `thirds/` and `.venv/`.
2. Find the owning file section and its tests; confirm its claims against the current code.
3. Check the principles (separation, skills-vs-facts, evaluation, provenance, local-first) and the critical contracts for the area you touch.
4. Keep model identity in `ragdoll.paths` + the setup script only; keep generated data and secrets out of git.
5. Run `pytest`, `ruff check`, `ruff format --check` and `bash -n scripts/setup_env.sh`; report what you did not run.
6. Update this file (file sections, features, interfaces, tests, status) and [`ROADMAP.md`](ROADMAP.md) in the same commit as the change.
