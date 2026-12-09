# ragdoll — AI Agent Reference

ragdoll builds a purpose-made retrieval-augmented generation (RAG) system: a relatively small large language model (LLM) is fine-tuned to answer questions and carry out multi-step procedures by querying a knowledge graph, instead of relying on what a large general model happens to memorize. The project is a Python package under [`src/`](src) split into three parts: **dataset** generation/validation, **fine-tuning** and evaluation, and the **engine** (graph store, graph queries, and the request interface that drives the resulting model).

**Status: Phase 0 foundations.** The repository contains the package layout, the canonical path module, the environment/model/dependency setup script, a typed TOML run configuration with run-output directories and provenance records, a verified local GGUF inference backend with a smoke-test CLI, tests and a CI workflow. No dataset, training, retrieval or serving code exists yet; that work is `Planned` in [`ROADMAP.md`](ROADMAP.md).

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
- **Run config** — a TOML file (examples in [`configs/`](configs)) parsed by [`src/ragdoll/config.py`](src/ragdoll/config.py) into a frozen `RunConfig`; every runnable task takes one.
- **Run directory** — `runs/<kind>/<UTC timestamp>-<name>/`, created once per run by [`src/ragdoll/runs.py`](src/ragdoll/runs.py), holding `run.json` (provenance) and the run's outputs. Never committed, never reused.
- **Thinking mode** — the reference model's optional reasoning block (`<think>…</think>`) before its answer, switched per request by the chat template's `enable_thinking` flag.
- **Model test** — a pytest test marked `model` that loads a real local model file; skipped unless pytest runs with `--run-model`.

## Read This First

Source-of-truth order (higher wins; report and resolve conflicts rather than silently picking a side):

1. [`LICENSE`](LICENSE) — Apache-2.0 for this repository. Model and dataset licences are separate (see *Data, Security, Privacy, and Compatibility Boundaries*).
2. This file's *Essential Project Principles* and *Critical Implementation Contracts*.
3. Tests in [`tests/`](tests) — executable contracts (paths/setup consistency, config, run records, GGUF backend).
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
  - after verifying ragdoll against the new cheetah commit, record it in ragdoll by staging the submodule (`git add thirds/cheetah`) and committing in ragdoll;
  - pushing to cheetah's `origin/main` publishes to its shared repository: push only when the user asks for it.

## Essential Project Principles

These are the initial design decisions for the project. Changing one requires an explicit decision recorded in [`ROADMAP.md`](ROADMAP.md) (*Decisions*) and an update here.

### Strict three-part separation with one-way dependencies

- `ragdoll.dataset` produces data files; `ragdoll.finetune` consumes those files and produces model artifacts (adapters, merged weights, eval reports); `ragdoll.engine` consumes model artifacts and the KG at runtime.
- `ragdoll.engine` MUST NOT import `ragdoll.dataset` or `ragdoll.finetune`. `ragdoll.finetune` MUST NOT import `ragdoll.dataset` internals; it reads dataset files through a shared, versioned schema.
- Anything shared by two or more parts (paths, record schemas, prompt/chat templates, graph-context serialization) lives in a top-level shared module (today: [`src/ragdoll/paths.py`](src/ragdoll/paths.py), [`src/ragdoll/config.py`](src/ragdoll/config.py), [`src/ragdoll/runs.py`](src/ragdoll/runs.py), [`src/ragdoll/backends/`](src/ragdoll/backends)), never copied between subpackages. Shared modules MUST NOT import `ragdoll.dataset`, `ragdoll.finetune` or `ragdoll.engine`.

### Train skills into the weights, keep facts in the graph

- Fine-tuning teaches the model *how* to work: when and how to query the KG, how to use retrieved context, how to follow and report procedures, and when to say the context is insufficient.
- Facts and procedures that change or must be auditable live in the KG and reach the model through retrieval. Training data MUST present them as retrieved context, not as answers the model is expected to recall without context.
- The prompt format used to serialize graph context at training time MUST be byte-identical to the one the engine uses at inference. One shared serializer owns it (Planned).

### Evaluation before claims

- Every dataset version and every trained model is compared against a recorded baseline (the unmodified reference model, with and without retrieval) on held-out data before it is called an improvement.
- Evaluation splits are never used for training, prompt tuning or few-shot examples. Deduplication and leakage checks run across splits.

### Provenance and reproducibility

- Every generated record carries its source (dataset name/version or teacher model id + prompt version), licence, and generation parameters.
- Every training run records the base model id and git commit (printed by [`scripts/setup_env.sh`](scripts/setup_env.sh)), dataset version, full config and seed. Every run gets its directory from `ragdoll.runs.create_run_dir`, whose `run.json` already records the resolved config, ragdoll and submodule commits, the GGUF file and its clone commit, and library versions; extend that record rather than writing a parallel one.

### Small-model, local-first

- The target is a model that runs on a single consumer machine. Default inference uses the quantized GGUF; full-precision weights are fetched only for fine-tuning.
- The reference model is a configuration value, not an assumption: its id, repo and quantization appear only in [`src/ragdoll/paths.py`](src/ragdoll/paths.py) and [`scripts/setup_env.sh`](scripts/setup_env.sh). Code MUST NOT hard-code `Qwen`, `Qwen3.5-9B`, `Q4_K_M` or a `thirds/...` path elsewhere.

## Critical Implementation Contracts

- **Model locations come from `ragdoll.paths`.** Use `reference_gguf_path()` for inference and `reference_model_dir()` for fine-tuning. Both honour environment overrides (`RAGDOLL_REFERENCE_GGUF`, `RAGDOLL_REFERENCE_MODEL_DIR`). Enforced by [`tests/test_paths.py`](tests/test_paths.py).
- **Script and Python constants stay in sync.** `MODEL_ID`, `GGUF_REPO`, `GGUF_QUANT` in [`scripts/setup_env.sh`](scripts/setup_env.sh) MUST equal `REFERENCE_MODEL_ID`, `REFERENCE_GGUF_REPO`, `REFERENCE_GGUF_QUANT` in [`src/ragdoll/paths.py`](src/ragdoll/paths.py); `test_setup_script_constants_match_paths` checks the exact `NAME="value"` lines. Changing the reference model means editing both files and this document.
- **GGUF is inference-only.** Fine-tuning MUST load the BF16 base model (`scripts/setup_env.sh --with-base`), not the GGUF. A trained adapter is applied to, or merged into, the base model and then re-quantized for engine use (export path Planned).
- **The GGUF repo is third-party.** Qwen publishes no official GGUF for this model; `unsloth/Qwen3.5-9B-GGUF` (Apache-2.0) is a repack. Record its git commit alongside any evaluation result, because a re-upload can change the file under the same name.
- **No weights, secrets or generated data in git.** Hugging Face tokens and teacher-LLM API keys come from the environment only; none are defined yet. The setup script needs no token because both model repos are public.
- **cheetah is a git submodule tracking `main`.** [`.gitmodules`](.gitmodules) declares `thirds/cheetah` with `branch = main`; ragdoll's index records the cheetah commit it was verified against. [`scripts/setup_env.sh`](scripts/setup_env.sh) runs `git submodule update --init` only when the submodule is not checked out, then moves it from the detached recorded commit onto `main` (fast-forwarded) so commits made there land on a branch; existing checkouts are left alone unless `--update` is given. A cheetah HEAD different from the recorded commit shows as `modified: thirds/cheetah (new commits)` in ragdoll — commit that gitlink only after verifying ragdoll against it. Both repositories use SHA-1 object ids; git cannot hold a submodule across hash algorithms, so ragdoll MUST stay SHA-1.
- **The setup script never touches global git config.** It installs git-lfs hooks with `git lfs install --local` inside each clone. Keep it that way.
- **GGUF models load only through `ragdoll.backends.gguf.GGUFModel`.** It renders prompts itself with the chat template embedded in the GGUF (`render_prompt`) and passes token ids to llama.cpp, so the exact prompt string is inspectable and `enable_thinking` is honoured. Do not call `llama_cpp.Llama` or `create_chat_completion` elsewhere. Enforced by [`tests/backends/test_gguf.py`](tests/backends/test_gguf.py) (model tests).
- **Importing ragdoll stays light.** `import ragdoll`, `ragdoll.config`, `ragdoll.runs`, `ragdoll.backends.*` and `ragdoll.smoke` MUST NOT import llama-cpp, torch or transformers; backends import their library inside the loader. Enforced by `test_importing_backends_does_not_import_llama_cpp`.
- **Run configs are strict.** Unknown keys, wrong types and invalid values raise `ConfigError`; relative paths resolve against the TOML file's directory. Add new settings as typed dataclass fields in [`src/ragdoll/config.py`](src/ragdoll/config.py) with validation in `__post_init__`, never as free-form dicts. Enforced by [`tests/test_config.py`](tests/test_config.py), which also loads every file in [`configs/`](configs).
- **Model tests never run by default and never download.** Mark them `@pytest.mark.model` and request the `reference_inference_config` fixture (it skips when llama-cpp or the GGUF is missing). Only one model per test module may be alive at a time: the 16 GB machine cannot hold two copies.

## Architecture and Data/Control Flow

Target architecture (setup, run configs and local GGUF inference exist today):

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

Current flow: [`scripts/setup_env.sh`](scripts/setup_env.sh) → creates `.venv/`, installs the package (editable) → initializes the cheetah submodule in `thirds/cheetah/` if not checked out → clones `unsloth/Qwen3.5-9B-GGUF` metadata into `thirds/Qwen3.5-9B-GGUF/` → downloads only `Qwen3.5-9B-Q4_K_M.gguf` → (`--with-base`) clones `Qwen/Qwen3.5-9B` into `thirds/Qwen3.5-9B/` with all weights. Python code finds those files through [`src/ragdoll/paths.py`](src/ragdoll/paths.py).

Run flow: `python -m ragdoll.smoke configs/gguf-smoke.toml` → `ragdoll.config.load_run_config` (strict TOML → `RunConfig`) → `ragdoll.backends.gguf.GGUFModel` (llama.cpp, Metal on macOS) → `ragdoll.runs.create_run_dir` (`runs/smoke/<UTC>-gguf-smoke/run.json`) → chat requests rendered with the GGUF chat template → `smoke.json` report. Future dataset, training, evaluation and engine commands follow the same config → run directory pattern.

Process and trust boundaries: huggingface.co (model download, setup only); github.com (cheetah clone/pull, setup only); the cheetah server (planned KG backend, a separate local process reached over TCP); teacher LLM providers (dataset generation only, Planned); everything else runs locally.

## Linked Source Tree and File Reference

### [`pyproject.toml`](pyproject.toml)

Package metadata (setuptools, `src/` layout, package `ragdoll`), Python requirement (`>=3.11`), optional extras, and pytest/ruff configuration. Add runtime dependencies to the extra of the part that needs them rather than to `dependencies`, so dataset tooling does not pull in llama.cpp and the engine does not pull in torch.

- **Key parts:**
  - `[project.optional-dependencies]` — `dev` (pytest, ruff, unpinned), `gguf` (`llama-cpp-python>=0.3.38,<0.4`, builds llama.cpp from source with Metal on macOS; 0.3.38 is the verified minimum for `qwen35`), `ml` (torch, transformers, accelerate, safetensors; unpinned, never installed).
  - `[tool.setuptools.packages.find] where = ["src"]` — package discovery.
  - `[tool.pytest.ini_options]` — test path, `--strict-markers`, and the `model` marker (see [`tests/conftest.py`](tests/conftest.py)). `[tool.ruff]` — lint settings.
- **Called by / depends on:** `pip install -e` in [`scripts/setup_env.sh`](scripts/setup_env.sh).
- **Common mistakes:** Pinning a version without verifying it supports `qwen3_5`/`qwen35` (see pitfalls). Adding heavy ML packages to the base `dependencies`. Raising the `gguf` floor without re-running `pytest --run-model` and the smoke CLI.

### [`scripts/setup_env.sh`](scripts/setup_env.sh)

The only bootstrap entry point. Creates the virtualenv, installs the package, keeps the cheetah clone current, and fetches the reference model(s) into `thirds/`. Network access: PyPI (venv step), github.com (cheetah) and huggingface.co (model steps). It does not configure accelerators, download datasets, build the cheetah server or install its Python client.

- **Key functions and subparts:**
  - Constants `MODEL_ID`, `GGUF_REPO`, `GGUF_QUANT`, `CHEETAH_DIR` — must match `ragdoll.paths` (tested). `GGUF_FILE` is derived as `<model name>-<quant>.gguf`. The cheetah URL and branch come from [`.gitmodules`](.gitmodules).
  - `find_python` — honours `--python`, else tries `python3.12`, `python3.13`, `python3.14`, `python3.11`, `python3` and takes the first ≥ 3.11 (older 3.12/3.13 first because ML wheels lag new CPython releases).
  - `setup_venv` — creates or reuses `.venv/` (refuses a venv older than 3.11), upgrades pip, installs `-e .[<extras>]`.
  - `hf_clone <repo> <dest> <min_gb> [include]` — clones with `GIT_LFS_SKIP_SMUDGE=1` (metadata only), checks free disk space for new clones, installs LFS hooks locally, verifies the include file exists in the repo, runs `git lfs pull` (restricted by `--include` when given), then counts LFS entries still marked `-` (pointer only) and fails if any requested file is missing. Re-running resumes. `--update` fast-forwards an existing clone first.
  - `fetch_gguf` / `fetch_base` — call `hf_clone` for the quantized repo (one file; needs 12 GiB free because the LFS store and the checkout each hold a copy) and the base repo (all LFS files; 40 GiB), and print the `export` hint when a non-default location or quant is used.
  - `sync_cheetah` — if `thirds/cheetah/.git` is missing: `git submodule update --init thirds/cheetah`, `checkout main`, `pull --ff-only`. If present: nothing, unless `--update`, which fast-forwards the current branch (warns on divergence or detached HEAD; never rewrites local commits). Runs before the model steps.
- **Options:** `--python`, `--venv`, `--extras`, `--skip-venv`, `--quant`, `--gguf-dest`, `--skip-gguf`, `--with-base`, `--base-dest`, `--skip-cheetah`, `--skip-model`, `--update`, `-h`. `--skip-model` does not skip cheetah; `--update` fast-forwards both model clones and cheetah.
- **Tests:** [`tests/test_paths.py`](tests/test_paths.py) checks the constants. Script behaviour is verified manually (see *Build, Run, Debug, and Release*); no automated shell test exists.
- **Common mistakes:** Piping a command into `grep -q` under `set -o pipefail` (see pitfall *`grep -q` in a pipeline under pipefail*). Running plain `git clone` with smudge on — it downloads every quantization (~150 GB in the GGUF repo). Using `git lfs install` without `--local` — it rewrites the user's global git config. Assuming `git lfs ls-files` lists files with spaces correctly in the awk check — current repo filenames have none.

### [`src/ragdoll/__init__.py`](src/ragdoll/__init__.py)

Package root. Holds `__version__` and the docstring describing the three subpackages. Keep it import-light: importing `ragdoll` MUST NOT import torch, transformers or llama-cpp.

### [`src/ragdoll/paths.py`](src/ragdoll/paths.py)

Single owner of filesystem locations and reference-model identity. Change model id, repo, quantization or default directories here (and in the setup script).

- **Key functions and subparts:**
  - `REFERENCE_MODEL_ID`, `REFERENCE_GGUF_REPO`, `REFERENCE_GGUF_QUANT` — model identity constants.
  - `REFERENCE_GGUF_ENV` (`RAGDOLL_REFERENCE_GGUF`), `REFERENCE_MODEL_DIR_ENV` (`RAGDOLL_REFERENCE_MODEL_DIR`) — override variable names.
  - `REPO_ROOT` — `Path(__file__).parents[2]`; `THIRDS_DIR` — `REPO_ROOT / "thirds"`; `CHEETAH_DIR` — `THIRDS_DIR / "cheetah"`; `RUNS_DIR` — `REPO_ROOT / "runs"`.
  - `RUNS_DIR_ENV` (`RAGDOLL_RUNS_DIR`) — override for the run-output root.
  - `reference_gguf_path()` — GGUF file for inference; default `thirds/Qwen3.5-9B-GGUF/Qwen3.5-9B-Q4_K_M.gguf`.
  - `reference_model_dir()` — BF16 base directory for fine-tuning; default `thirds/Qwen3.5-9B`.
  - `runs_dir()` — root of run directories; default `runs/`.
- **Called by / depends on:** `ragdoll.config` (`InferenceConfig.resolved_gguf_path`), `ragdoll.runs`, `ragdoll.smoke`; all future model-loading code.
- **Tests:** [`tests/test_paths.py`](tests/test_paths.py).
- **Common mistakes:** `REPO_ROOT` is only meaningful in a source checkout or editable install; a non-editable wheel install points it into `site-packages`. Functions return paths without checking existence — callers MUST check and point the user to the setup script.

### [`src/ragdoll/config.py`](src/ragdoll/config.py)

Typed run configuration. Owns the TOML format every runnable task reads.

- **Key functions and subparts:**
  - `RunConfig` (frozen) — `name` (1–64 chars `[A-Za-z0-9._-]`, used in the run directory name), `kind` (one of `RUN_KINDS`: `smoke`, `dataset`, `finetune`, `eval`, `engine`), `seed`, `schema_version` (must equal `CONFIG_SCHEMA_VERSION` = 1), `inference`.
  - `InferenceConfig` (frozen) — `gguf_path` (`None` → reference model), `n_ctx` (8192), `n_gpu_layers` (-1 = all), `n_threads` (`None` = llama.cpp default), `max_tokens` (512), `temperature` (0.0 = greedy), `enable_thinking` (False); `resolved_gguf_path()`.
  - `load_run_config(path)` / `run_config_from_dict(data, base_dir=)` — strict loaders; errors are `ConfigError` prefixed with the file and key.
  - `config_to_dict(config)` — JSON-safe dict (paths as strings); round-trips through `run_config_from_dict` after dropping `None` values (TOML has no null).
  - `_build` / `_coerce` — generic dataclass builder; supports `bool`, `int`, `float` (ints accepted), `str`, `Path`, `X | None` and nested dataclasses. A new field type needs a branch in `_coerce`.
- **Called by / depends on:** `ragdoll.runs`, `ragdoll.backends.gguf`, `ragdoll.smoke`; depends on `ragdoll.paths` and stdlib `tomllib` only.
- **Tests:** [`tests/test_config.py`](tests/test_config.py).
- **Common mistakes:** Adding a field without a default to a section (breaks every existing config). Accepting `bool` as `int` (`True` is an `int` in Python; the loader rejects it on purpose). Bumping `CONFIG_SCHEMA_VERSION` without a migration note in [`ROADMAP.md`](ROADMAP.md).

### [`src/ragdoll/runs.py`](src/ragdoll/runs.py)

Run directories and their provenance record.

- **Key functions and subparts:**
  - `create_run_dir(config, root=None, now=None)` — makes `<runs_dir>/<kind>/<YYYYmmddTHHMMSSZ>-<name>/` (UTC; `FileExistsError` on collision, never overwrites) and writes `run.json` (`RUN_RECORD_FILE`, layout version `RUN_RECORD_VERSION` = 1): `config`, `git` (`commit`, `dirty`, `submodules`), `model` (`gguf_path`, `exists`, `size_bytes`, `repo_commit`), `packages`, `ragdoll_version`, `python`, `platform`, `created_utc`.
  - `git_state(repo)`, `parse_submodule_status(text)`, `model_state(gguf_path)`, `package_versions()` (`TRACKED_PACKAGES`, read with `importlib.metadata`, no imports), `write_json(path, data)` (sorted keys, indent 2).
- **Called by / depends on:** `ragdoll.smoke`; future dataset/training/eval commands. Runs `git` as a subprocess (returns `None` values when git or the repo is missing).
- **Tests:** [`tests/test_runs.py`](tests/test_runs.py).
- **Common mistakes:** `model_state` reports `repo_commit` only when the GGUF is *tracked* by the repo it sits in, so a file dropped into ragdoll's ignored `thirds/` is not attributed to ragdoll's commit. Stripping `git submodule status` output and then slicing off the flag character loses a hash digit — use `parse_submodule_status`. `model_state` does not hash the GGUF (5.7 GB); the clone commit plus size identify it.

### [`src/ragdoll/backends/__init__.py`](src/ragdoll/backends/__init__.py), [`src/ragdoll/backends/gguf.py`](src/ragdoll/backends/gguf.py)

Model backends shared by evaluation (`ragdoll.finetune`) and the engine; one loading helper per backend. Only `gguf` exists.

- **Key functions and subparts (`gguf.py`):**
  - `GGUFModel(config: InferenceConfig, seed=0, verbose=False)` — checks the file exists (`ModelLoadError` naming the setup script), imports llama-cpp lazily (`BackendUnavailableError` naming `--extras dev,gguf`), loads with `n_ctx`/`n_gpu_layers`/`n_threads`/`seed`, and builds a `Jinja2ChatFormatter` from the GGUF's `tokenizer.chat_template`. Context manager; `close()`.
  - `render_prompt(messages, enable_thinking=None)` — exact prompt string, ending with the assistant turn. `chat(messages, max_tokens=, temperature=, enable_thinking=)` → `Completion` (`text`, `reasoning`, `raw_text`, `prompt`, token counts, `finish_reason`). Unset arguments fall back to the `InferenceConfig`; `repeat_penalty` is fixed at 1.0 and the EOS text is the stop string.
  - `split_reasoning(raw, thinking=)` — splits `reasoning </think> answer`; truncated reasoning gives an empty answer.
  - `metadata`, `architecture`, `context_length`, `count_tokens(text)` (special tokens parsed, no BOS — the same tokenization `chat` uses).
  - `VERIFIED_ARCHITECTURES` (`{"qwen35"}`) — add an architecture only after the model tests pass on it.
- **Called by / depends on:** `ragdoll.smoke`; future eval harness and engine. Depends on `ragdoll.config` and, at load time, `llama_cpp`.
- **Tests:** [`tests/backends/test_gguf.py`](tests/backends/test_gguf.py) (pure tests plus model tests).
- **Common mistakes:** Using `create_chat_completion` (cannot pass `enable_thinking`; hides the prompt). Expecting `metadata` to contain arrays — llama.cpp returns scalar keys only. Assuming the reference model thinks by default (see pitfall *Qwen3.5 thinking mode*).

### [`src/ragdoll/smoke.py`](src/ragdoll/smoke.py)

CLI `python -m ragdoll.smoke [CONFIG] [--verbose]` (default config [`configs/gguf-smoke.toml`](configs/gguf-smoke.toml)). Loads the model, creates a run directory, runs `CASES` (grounded fact with a made-up fact and citation, insufficient context, thinking mode) and writes `smoke.json`. Exit 0 all checks passed, 1 a check failed, 2 config/load error. Checks are coarse plumbing checks, not an evaluation.

### [`configs/`](configs)

Tracked example run configs (TOML). [`configs/gguf-smoke.toml`](configs/gguf-smoke.toml) drives the smoke CLI. Every `*.toml` here is loaded by `test_configs_dir_examples_load`, so a config that drifts from the schema fails the tests.

### [`.github/workflows/ci.yml`](.github/workflows/ci.yml)

GitHub Actions on every push and pull request: Python 3.11 and 3.14, `pip install -e '.[dev]'`, `ruff check`, `ruff format --check`, `pytest -q` (model tests skipped), `bash -n scripts/setup_env.sh`. Does not check out the cheetah submodule or download models. Read-only `contents` permission.

### [`src/ragdoll/dataset/__init__.py`](src/ragdoll/dataset/__init__.py)

Scaffold for dataset generation and validation (builders from existing datasets and teacher LLMs; validators for schema, duplicates, leakage, licences). Docstring only. See [`ROADMAP.md`](ROADMAP.md) phase 1.

### [`src/ragdoll/finetune/__init__.py`](src/ragdoll/finetune/__init__.py)

Scaffold for fine-tuning and evaluating the reference model on dataset files. Docstring only. See [`ROADMAP.md`](ROADMAP.md) phase 2.

### [`src/ragdoll/engine/__init__.py`](src/ragdoll/engine/__init__.py)

Scaffold for the runtime: KG storage, graph queries, retrieval, context assembly and the request interface driving the fine-tuned model. Docstring only. See [`ROADMAP.md`](ROADMAP.md) phases 3–4.

### [`tests/test_paths.py`](tests/test_paths.py)

Tests repository-root detection, default model and run paths, environment overrides, that `/runs/` is git-ignored, and that the setup script's constants match `ragdoll.paths`. Runs offline in well under a second.

### [`tests/conftest.py`](tests/conftest.py)

Adds the `--run-model` option (skips `model`-marked tests without it) and the session fixture `reference_inference_config` (small-context `InferenceConfig` for the reference GGUF; skips when llama-cpp or the file is missing).

### [`tests/test_config.py`](tests/test_config.py), [`tests/test_runs.py`](tests/test_runs.py), [`tests/backends/test_gguf.py`](tests/backends/test_gguf.py), [`tests/test_smoke.py`](tests/test_smoke.py)

Config parsing/validation and the `configs/` examples; run-directory layout, `run.json` contents, git/submodule/model/package provenance; reasoning splitting, lazy imports, load errors and (model tests) template rendering, thinking switch, token counting and greedy determinism on the reference GGUF; smoke CLI exit codes and (model test) its report. Test directories have no `__init__.py`, so test file basenames MUST be unique.

### [`thirds/README.md`](thirds/README.md)

Explains what `thirds/` holds and how to populate it. Untracked runtime contents: `thirds/cheetah/` (submodule checkout), `thirds/Qwen3.5-9B-GGUF/` (git clone, one GGUF downloaded) and, optionally, `thirds/Qwen3.5-9B/` (git clone, full weights).

### [`.gitmodules`](.gitmodules)

Declares the `thirds/cheetah` submodule (URL `https://github.com/Geckos-Ink/cheetah.git`, `branch = main`). Add future git dependencies here as submodules under `thirds/`, with a matching `!thirds/<name>` line in [`.gitignore`](.gitignore).

### [`.gitignore`](.gitignore)

Standard GitHub Python template plus the `thirds/*`, `!thirds/README.md`, `!thirds/cheetah` rules (the negation lets git track the submodule gitlink) and `/runs/` (run outputs) at the end. The template already ignores `.venv/`, `.env`, `build/`, `dist/` and `lib/` (so never name a source directory `lib/`). Datasets, checkpoints and reports belong inside run directories; any other output directory (e.g. a graph database) must be added explicitly when introduced.

### [`README.md`](README.md), [`ROADMAP.md`](ROADMAP.md), [`CLAUDE.md`](CLAUDE.md), [`LICENSE`](LICENSE)

Human overview and quick start; planned work and open decisions; Claude Code import of this file; Apache-2.0 licence text.

## Features and Recurring Development Pitfalls

### Environment and model bootstrap — Shipped

- **Behavior:** one command prepares `.venv/`, clones or pulls cheetah, and downloads the Q4_K_M GGUF; `--with-base` adds the BF16 checkpoint. Idempotent and resumable.
- **Flow and owners:** [`scripts/setup_env.sh`](scripts/setup_env.sh) (`setup_venv`, `sync_cheetah`, `hf_clone`, `fetch_gguf`, `fetch_base`) → `thirds/` → [`src/ragdoll/paths.py`](src/ragdoll/paths.py).
- **Constraints:** needs git, git-lfs, Python ≥ 3.11, network; ≥ 12 GiB free for the GGUF, ≥ 40 GiB for the base.
- **Tests and gaps:** constants covered by [`tests/test_paths.py`](tests/test_paths.py). Verified manually: the default GGUF download (file SHA-256 equals its LFS oid), cheetah submodule init from a deinitialized state (ends on `main`), no-op on an existing checkout, `--update` fast-forward, bad-`--quant` rejection. `--with-base` has not been run yet.

### Run configuration and run directories — Shipped

- **Behavior:** a strict TOML run config becomes a frozen `RunConfig`; each run gets a never-reused `runs/<kind>/<UTC>-<name>/` directory with a `run.json` provenance record.
- **Flow and owners:** [`src/ragdoll/config.py`](src/ragdoll/config.py) → [`src/ragdoll/runs.py`](src/ragdoll/runs.py) → [`src/ragdoll/paths.py`](src/ragdoll/paths.py) (`runs_dir`).
- **Tests and gaps:** [`tests/test_config.py`](tests/test_config.py), [`tests/test_runs.py`](tests/test_runs.py). Only `inference` settings exist; dataset/finetune/engine sections are added with those parts. No CLI overrides of config values yet.

### Local GGUF inference — Shipped

- **Behavior:** the quantized reference model loads with llama-cpp-python (Metal, all layers offloaded) and answers chat requests rendered with its own template, with thinking mode switchable per request.
- **Flow and owners:** [`src/ragdoll/backends/gguf.py`](src/ragdoll/backends/gguf.py) (`GGUFModel`), CLI [`src/ragdoll/smoke.py`](src/ragdoll/smoke.py), config [`configs/gguf-smoke.toml`](configs/gguf-smoke.toml).
- **Verified (2026-12-09):** llama-cpp-python 0.3.38 built from source on Python 3.14.8, macOS arm64 (Apple M1 Pro, 16 GB), `Qwen3.5-9B-Q4_K_M.gguf` from `unsloth/Qwen3.5-9B-GGUF` @ `3885219b`. GGUF architecture `qwen35` (32 blocks, full attention every 4th layer, SSM/gated-delta-net layers in between), trained context 262,144. Load ~4–7 s; ~10–20 generated tokens/s. Smoke CLI: all three cases pass; `pytest --run-model`: all model tests pass, greedy output repeats exactly.
- **Tests and gaps:** [`tests/backends/test_gguf.py`](tests/backends/test_gguf.py), [`tests/test_smoke.py`](tests/test_smoke.py). Not verified: other quants, CPU-only (`n_gpu_layers = 0`), Linux/CUDA, long contexts near the memory limit, tool calls.

### CI — Added, not yet run

- **Behavior:** [`.github/workflows/ci.yml`](.github/workflows/ci.yml) runs the offline checks on Python 3.11 and 3.14. The workflow has not run on GitHub yet (nothing pushed since it was added); the same commands pass locally on 3.14. Python 3.11 has not been run locally.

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

### Qwen3.5 thinking mode is off by default and verbose under greedy decoding

- **Symptom / wrong assumption:** expecting Qwen3 behaviour (thinking on unless disabled); or a thinking-mode request that hits `max_tokens` with an empty answer.
- **Cause and invariant:** the GGUF's chat template opens a reasoning block (`<think>\n`) only when `enable_thinking` is exactly `true`; otherwise the generation prompt ends with an empty `<think>\n\n</think>\n\n` block. With greedy decoding (temperature 0) the reasoning runs past 1,000 tokens on a two-sentence question, re-checking its draft answer. The template also renders tool calls as `<tool_call><function=NAME><parameter=ARG>…` XML, not JSON — relevant to query-generation traces.
- **Risk area:** evaluation harness and engine (token budgets, latency), dataset format for reasoning traces.
- **Safe pattern / regression check:** keep `enable_thinking = false` unless a run needs reasoning; when it does, budget thousands of tokens and evaluate the sampling settings explicitly. `test_reference_chat_template_thinking_switch` pins both prompt endings.
- **Status:** model behaviour; thinking-mode policy is an open decision in [`ROADMAP.md`](ROADMAP.md).

### GGUF chat template vs. the base model's template

- **Symptom / wrong assumption:** assuming the prompt the GGUF backend renders is byte-identical to what `transformers` `apply_chat_template` produces for the BF16 base.
- **Cause and invariant:** the template comes from the GGUF metadata written by a third-party repack (Unsloth), which may patch the upstream template. They have not been compared. The training/inference byte-identity principle requires one source of truth.
- **Safe pattern / regression check:** before the first training run, render a fixed set of conversations with both templates and diff them (Planned in [`ROADMAP.md`](ROADMAP.md) phase 1).
- **Status:** unverified risk.

### Memory budget on the development machine

- **Symptom / wrong assumption:** expecting to fine-tune or even load the BF16 base locally.
- **Cause and invariant:** the current development machine is Apple Silicon (M1 Pro, arm64) with 16 GB unified memory (Metal reports ~12.7 GB usable by the GPU); BF16 weights alone are ~19.3 GB. Local work uses the 5.7 GB Q4_K_M GGUF, which fits with a 4–8 K context; two loaded copies do not leave room for anything else, so tests keep one model alive at a time. Local fine-tuning needs a 4-bit approach (QLoRA-style or MLX) or remote hardware — decision open in [`ROADMAP.md`](ROADMAP.md).
- **Status:** known constraint.

### `grep -q` in a pipeline under pipefail

- **Symptom:** a presence check in [`scripts/setup_env.sh`](scripts/setup_env.sh) reports a file as missing even though it is listed (first seen as "`Qwen3.5-9B-Q4_K_M.gguf is not in unsloth/Qwen3.5-9B-GGUF`").
- **Cause and invariant:** the script runs with `set -euo pipefail`. In `cmd | grep -q pattern`, grep exits on the first match, `cmd` dies with SIGPIPE (status 141), and pipefail makes the whole pipeline fail — the check then fails exactly when it should succeed, and only for long enough outputs. Never pipe a producer into `grep -q` (or `head`) in this script.
- **Safe pattern / regression check:** capture first, then test: `out="$(cmd)"; grep -qxF -- "$x" <<<"$out"` (as in `hf_clone`). Check both a valid and an invalid `--quant`; a check that rejects a bogus value proves nothing on its own.
- **Status:** fixed regression risk.

### Git object format must stay SHA-1

- **Symptom:** `git submodule add` fails with "cannot add a submodule of a different hash algorithm" / "unable to index file".
- **Cause and invariant:** git cannot reference a commit of another hash algorithm. ragdoll was briefly SHA-256 and was converted to SHA-1 so cheetah could be a submodule; cheetah and Hugging Face repos are SHA-1. Never re-initialize or convert ragdoll to SHA-256.
- **Safe pattern / regression check:** `git rev-parse --show-object-format` prints `sha1`.
- **Status:** deliberate constraint.

### Python version selection

- **Symptom:** `/usr/bin/python3` on macOS is 3.9 and is rejected; on the development machine the script picks Homebrew `python3.14` because 3.12/3.13 are not installed.
- **Findings (2026-12-09):** the `gguf` extra builds and runs on 3.14 (llama-cpp-python 0.3.38). The `ml` extra *resolves* on 3.14 to prebuilt wheels (torch 2.15.0 `cp314` macOS arm64, transformers 5.27.0) per a `pip install --dry-run`; it has not been installed or used to load the base model. If it fails, install 3.12 and pass `--python python3.12` after removing `.venv/`.
- **Status:** `gguf` verified on 3.14; `ml` partly verified.

## Interface Ownership Map

- Shell: `scripts/setup_env.sh [options]` → [`scripts/setup_env.sh`](scripts/setup_env.sh).
- CLI: `python -m ragdoll.smoke [CONFIG] [--verbose]` → [`src/ragdoll/smoke.py`](src/ragdoll/smoke.py).
- Library: `ragdoll.paths.reference_gguf_path`, `reference_model_dir`, `runs_dir` → [`src/ragdoll/paths.py`](src/ragdoll/paths.py); `ragdoll.config.load_run_config`, `RunConfig`, `InferenceConfig` → [`src/ragdoll/config.py`](src/ragdoll/config.py); `ragdoll.runs.create_run_dir` → [`src/ragdoll/runs.py`](src/ragdoll/runs.py); `ragdoll.backends.gguf.GGUFModel` → [`src/ragdoll/backends/gguf.py`](src/ragdoll/backends/gguf.py).
- File formats: run config TOML (`schema_version = 1`) → [`src/ragdoll/config.py`](src/ragdoll/config.py); `run.json` (`record_version = 1`) → [`src/ragdoll/runs.py`](src/ragdoll/runs.py); `smoke.json` → [`src/ragdoll/smoke.py`](src/ragdoll/smoke.py). None is a stable public contract yet.
- Environment variables: `RAGDOLL_REFERENCE_GGUF`, `RAGDOLL_REFERENCE_MODEL_DIR`, `RAGDOLL_RUNS_DIR` → [`src/ragdoll/paths.py`](src/ragdoll/paths.py).
- pytest: `--run-model` option, `model` marker, `reference_inference_config` fixture → [`tests/conftest.py`](tests/conftest.py), [`pyproject.toml`](pyproject.toml).
- CI: [`.github/workflows/ci.yml`](.github/workflows/ci.yml).
- Submodules: [`.gitmodules`](.gitmodules) (`thirds/cheetah`, branch `main`) → `sync_cheetah` in [`scripts/setup_env.sh`](scripts/setup_env.sh).
- Dataset CLIs, training CLIs, engine CLI/HTTP API: none yet (Planned).

## Build, Run, Debug, and Release

Prerequisites: macOS or Linux with bash, git, git-lfs (`brew install git-lfs`), Python ≥ 3.11.

```bash
scripts/setup_env.sh                         # .venv + dev extras + cheetah pull + Q4_K_M GGUF (~5.7 GB, network)
scripts/setup_env.sh --skip-model            # environment + cheetah pull, no model download
scripts/setup_env.sh --skip-venv             # model only
scripts/setup_env.sh --skip-venv --with-base # also BF16 base for fine-tuning (~19.3 GB)
scripts/setup_env.sh --skip-model --extras dev,gguf  # add llama-cpp-python (compiles llama.cpp, a few minutes)
scripts/setup_env.sh --skip-venv --update    # also fast-forward model clones, fetch missing files
git clone --recurse-submodules <ragdoll url>  # alternative: fetch cheetah together with ragdoll
source .venv/bin/activate
.venv/bin/python -m ragdoll.smoke            # local inference smoke test (needs gguf extra + GGUF), writes runs/smoke/...
```

Checks (offline, no data mutation; the same commands run in CI):

```bash
.venv/bin/pytest -q
.venv/bin/ruff check src tests
.venv/bin/ruff format --check src tests
bash -n scripts/setup_env.sh
```

Model checks (local only; load the 5.7 GB GGUF, ~30 s, need the `gguf` extra):

```bash
.venv/bin/pytest -q --run-model
.venv/bin/python -m ragdoll.smoke --verbose  # with llama.cpp logs
```

Debugging the model clone: `git -C thirds/Qwen3.5-9B-GGUF lfs ls-files` (`*` = downloaded, `-` = pointer only) and `git -C thirds/Qwen3.5-9B-GGUF rev-parse HEAD` for the commit to record. Inference problems: rerun the smoke CLI with `--verbose` (llama.cpp load and Metal logs) and read `runs/smoke/<latest>/smoke.json` (full prompts and raw outputs). Inside `thirds/cheetah/`, use cheetah's own commands from its `AGENTS.md`. Packaging and release: none yet. CI: see [`.github/workflows/ci.yml`](.github/workflows/ci.yml).

## Test Ownership Map

- Path constants, defaults, overrides, script/Python consistency → [`tests/test_paths.py`](tests/test_paths.py).
- Run config format and validation, `configs/*.toml` → [`tests/test_config.py`](tests/test_config.py).
- Run directories and `run.json` provenance → [`tests/test_runs.py`](tests/test_runs.py).
- GGUF backend (offline parts; model tests with `--run-model`) → [`tests/backends/test_gguf.py`](tests/backends/test_gguf.py).
- Smoke CLI → [`tests/test_smoke.py`](tests/test_smoke.py).
- Model-test gating and fixtures → [`tests/conftest.py`](tests/conftest.py).
- Setup script runtime behaviour (downloads, cheetah submodule init/update) → no automated test (manual verification only).
- cheetah itself → its own tests in `thirds/cheetah/` (see its `AGENTS.md`).
- Dataset, fine-tuning, engine → no code, no tests yet.

## Data, Security, Privacy, and Compatibility Boundaries

- **Canonical vs derived:** source datasets/documents and the KG schema will be canonical; generated datasets, adapters, merged/quantized models, eval reports and graph databases are derived and reproducible from recorded inputs. Model files in `thirds/` are third-party and never edited in place.
- **Licences:** `Qwen/Qwen3.5-9B` and `unsloth/Qwen3.5-9B-GGUF` are Apache-2.0 (per their Hugging Face model cards); cheetah is MIT. Every imported dataset and teacher LLM MUST have its licence and terms of use recorded, including whether its outputs may be used to train other models; do not use a source whose terms forbid it.
- **Secrets:** Hugging Face tokens and teacher-LLM API keys come from environment variables or untracked `.env` files (already ignored); never commit them or write them to generated datasets or logs.
- **Personal data:** do not ingest personal data into datasets or the KG without an explicit decision recorded in [`ROADMAP.md`](ROADMAP.md).
- **Compatibility:** no public API or file format is promised yet. Run configs (`schema_version`) and `run.json` (`record_version`) carry versions so later readers can detect old files. The dataset record schema and graph-context prompt format will become versioned contracts once introduced (Planned).
- **Run outputs:** `smoke.json` and future reports store full prompts and outputs; never put secrets or personal data in prompts that a run records.

## Current Status and Known Gaps

### Shipped

- Package layout under `src/ragdoll/` with three subpackages and `ragdoll.paths`.
- `scripts/setup_env.sh`: virtualenv setup, cheetah submodule init (and `--update` fast-forward), and Q4_K_M GGUF / optional BF16 base download into `thirds/`. Verified download: `Qwen3.5-9B-Q4_K_M.gguf` (5,680,522,464 bytes, SHA-256 `03b74727…b7e8`) from `unsloth/Qwen3.5-9B-GGUF` commit `3885219b6810b007914f3a7950a8d1b469d598a5`.
  The GGUF was re-downloaded on 2026-12-09 from the same commit with the same size.
- Offline tests for path and setup-script consistency, run config, run records and the GGUF backend; gated model tests.
- Strict TOML run configuration (`ragdoll.config`) and run directories with `run.json` provenance (`ragdoll.runs`).
- Local GGUF inference (`ragdoll.backends.gguf`) verified on the reference model; smoke CLI `python -m ragdoll.smoke`; `gguf` extra pinned to `>=0.3.38,<0.4`.

### Experimental / Scaffold

- `ragdoll.dataset`, `ragdoll.finetune`, `ragdoll.engine` — docstrings only.
- `ml` extra — declared, unpinned, resolves on 3.14 but never installed.
- CI workflow — added, not yet run on GitHub.

### Known Gaps

- No verified loader for the base model in transformers (`ml` extra).
- GGUF chat template not compared with the base model's template (see pitfall).
- No commit-message conventions, no automated test of the setup script.
- cheetah server build and `cheetah_db` client install are manual; nothing in ragdoll calls cheetah yet.
- Fine-tuning hardware/approach undecided (see *Memory budget*).

### Near-Term Priorities

1. Push and confirm the CI workflow passes on GitHub (phase 0).
2. Decide the first knowledge domain, then define the knowledge model, dataset record schema and the shared graph-context serializer (phase 1).
3. Build the baseline evaluation harness on `GGUFModel` before any training (phases 1–2).

## Task Start and Handoff Checklist

1. Read this file completely and check `git status` (and `git -C thirds/cheetah status` when touching cheetah); preserve unrelated changes and everything under `thirds/` and `.venv/`.
2. Find the owning file section and its tests; confirm its claims against the current code.
3. Check the principles (separation, skills-vs-facts, evaluation, provenance, local-first) and the critical contracts for the area you touch.
4. Keep model identity in `ragdoll.paths` + the setup script only; keep generated data and secrets out of git.
5. Run `pytest`, `ruff check`, `ruff format --check` and `bash -n scripts/setup_env.sh`; report what you did not run.
6. Update this file (file sections, features, interfaces, tests, status) and [`ROADMAP.md`](ROADMAP.md) in the same commit as the change.
