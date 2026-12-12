# ragdoll — AI Agent Reference

ragdoll builds a purpose-made retrieval-augmented generation (RAG) system: a relatively small large language model (LLM) is fine-tuned to answer questions and carry out multi-step procedures by querying a knowledge graph, instead of relying on what a large general model happens to memorize. The project is a Python package under [`src/`](src) split into three parts: **dataset** generation/validation, **fine-tuning** and evaluation, and the **engine** (graph store, graph queries, and the request interface that drives the resulting model).

**Status: Phase 0 done (CI pending), Phases 1–2 started (query-trace datasets shipped, committed releases `datasets/agentic-1k-v2` and `datasets/agentic-1k-v3` (with KQA Pro); fine-tuning pipeline built and verified on a tiny model, first real training run pending on a GPU machine), Phases 3–4 exit criteria met on toy data.** The repository contains the package layout, the canonical path module, the environment/model/dependency setup script (including the cheetah server build and client install), a typed TOML run configuration with run-output directories and provenance records, a verified local GGUF inference backend with a smoke-test CLI, the knowledge-graph model and file format, the shared graph-context serializer and prompt builder, the versioned dataset record schema, a dataset builder mixing KG templates, procedurally generated fictional worlds with query traces and imported datasets (MuSiQue), with validation, manifests, trace replay through the engine planner into training conversations, and patch-based curation with lineage for agents, an evaluation harness with baseline metrics (closed-book, gold context, retrieved context, model planning), a fine-tuning pipeline (token-exact SFT export, LoRA training, merge and GGUF export, run comparison; runbook [`docs/FINETUNE.md`](docs/FINETUNE.md)), and the engine: graph stores (in-memory and cheetah), document ingestion, a typed query layer, hybrid retrieval with token-budgeted context assembly, model-driven query planning (bounded rounds), a request service with a per-request log, three request interfaces (one-shot answer CLI, interactive chat CLI, local JSON HTTP API) and a retrieval evaluation, plus tests and a CI workflow. Teacher-written text is limited to checked rewrites by the local reference model (`ragdoll.dataset.teacher`); there is no external teacher LLM, no trained model and no embedding similarity yet; that work is `Planned` in [`ROADMAP.md`](ROADMAP.md).

**This project is not:** a general chatbot, a wrapper around a hosted LLM API, a vector-store-only RAG demo, or a model-training framework. Teacher LLMs may help *generate data*; they are never the runtime answer path.

Vocabulary used below:

- **Reference model** — the base LLM the project currently targets: `Qwen/Qwen3.5-9B`. Constants live in [`src/ragdoll/paths.py`](src/ragdoll/paths.py).
- **Quantized reference model** — the default model file for local inference: the GGUF (llama.cpp file format) `Q4_K_M` (4-bit "K-quant", medium) file from the third-party repo `unsloth/Qwen3.5-9B-GGUF`, ~5.7 GB. It is **inference-only**.
- **Base model** — the full-precision BF16 Hugging Face checkpoint `Qwen/Qwen3.5-9B` (~19.3 GB). Required for fine-tuning; fetched only on request.
- **Teacher LLM** — any external model used to generate or grade training data.
- **Knowledge graph (KG)** — the engine's store of entities, relations, documents and procedures that retrieval queries.
- **Procedure** — an ordered, possibly branching set of steps the model must retrieve and execute or explain faithfully.
- **cheetah** (`cheetah-db`) — a sibling project by the same author: a single-binary Go key/value + graph + prediction database server with a newline-delimited TCP text protocol, graph queries and associative recall (`GRAPH_RECALL`), and a dependency-free Python client (`cheetah_db`, in `binders/python/`). MIT licence. A submodule in `thirds/cheetah/`; the chosen KG backend (`CheetahGraphStore`).
- **Graph store** — a `ragdoll.engine.store.GraphStore` backend holding the engine's graph: `memory` (in-process, the reference and test backend) or `cheetah`; chosen by `[engine] store`.
- **Engine graph** — what the engine serves: the `[engine] kg_path` graph plus the ingested `documents` (one source and several chunks per document), built by `ragdoll.engine.ingest.build_engine_kg`.
- **Retrieved mode** — the third evaluation mode: the question plus the context the engine retrieves from the engine graph (answerable records only).
- **`thirds/`** — untracked directory for third-party checkouts (model weights, cheetah).
- **Run config** — a TOML file (examples in [`configs/`](configs)) parsed by [`src/ragdoll/config.py`](src/ragdoll/config.py) into a frozen `RunConfig`; every runnable task takes one.
- **Run directory** — `runs/<kind>/<UTC timestamp>-<name>/`, created once per run by [`src/ragdoll/runs.py`](src/ragdoll/runs.py), holding `run.json` (provenance) and the run's outputs. Never committed, never reused.
- **Thinking mode** — the reference model's optional reasoning block (`<think>…</think>`) before its answer, switched per request by the chat template's `enable_thinking` flag.
- **Context bundle** — what retrieval hands the model: a self-contained subgraph plus the order of its items (facts, procedures, chunks); `ragdoll.context.ContextBundle`.
- **Planning round** — one step between retrieval and answering in which the model sees the question, the context so far and the entities it may query, and replies with a JSON plan: `answer`, or up to four graph queries (`search`, `about`, `get`) whose results grow the context; `[planning] max_rounds` bounds them. Prompt and reply format: `ragdoll.planning`.
- **Request log** — `requests.jsonl` in the run directory of a chat or HTTP session: one JSON line per question with the answer, citations, cited sources, timings, prompt sizes and the full retrieval and planning trace (or the error).
- **Record** — one supervised example (question, context bundle, reference answer, grading data, provenance); `ragdoll.records.Record`, stored as JSON Lines.
- **Query trace** — a `query_trace` record's `Trace`: the graph its queries run on (*trace graph*), a pattern (`known`, `chain`, `compare`, `missing`, `conflict`, `inverse`, `lookup`, `procedure`, `decomposed`) and the planning rounds (the reply the model should give, the ids each round must return). The record's `context` is the context before the first round.
- **Replay** — running a trace's replies through the engine planner on its trace graph (`ragdoll.finetune.traces`); it renders the byte-exact planning prompts and proves the trace.
- **World** — a procedurally generated fictional knowledge graph (`ragdoll.dataset.worlds`); one leakage group.
- **Patch file** — JSON Lines of reviewed changes (`edit`, `variant`, `drop`, `add`) applied by `ragdoll.dataset.curate` to make a new dataset version; every touched record records the patch in `provenance.lineage`. The format agents use to improve datasets ([`docs/DATASETS.md`](docs/DATASETS.md)).
- **Leakage group** — the target a record is about (a fact, a fact pair, a procedure). All records of one group land in the same split.
- **Dataset directory** — a `kind = "dataset"` run directory holding `train/validation/test.jsonl`, `manifest.json` and `validation.json`.
- **Closed-book / with-context** — the two evaluation modes: the question alone, or with the record's context.
- **Model test** — a pytest test marked `model` that loads a real local model file; skipped unless pytest runs with `--run-model`.
- **cheetah test** — a pytest test marked `cheetah` that starts a private cheetah server; skipped unless pytest runs with `--run-cheetah`.

## Read This First

Source-of-truth order (higher wins; report and resolve conflicts rather than silently picking a side):

1. [`LICENSE`](LICENSE) — Apache-2.0 for this repository. Model and dataset licences are separate (see *Data, Security, Privacy, and Compatibility Boundaries*).
2. This file's *Essential Project Principles* and *Critical Implementation Contracts*.
3. Tests in [`tests/`](tests) — executable contracts (paths/setup consistency, config, run records, GGUF backend, KG format, prompt golden text, record schema, dataset validation, metrics, graph stores, queries, retrieval, ingestion, dependency rules).
4. Source in [`src/ragdoll/`](src/ragdoll), [`scripts/setup_env.sh`](scripts/setup_env.sh) and [`pyproject.toml`](pyproject.toml).
5. [`README.md`](README.md) — short human-facing overview and quick start.
6. [`ROADMAP.md`](ROADMAP.md) — planned work, open decisions, and phase exit criteria. A roadmap item does not prove a feature exists.
7. Git history.

[`CLAUDE.md`](CLAUDE.md) only imports this file for Claude Code; do not put separate rules there. There are no nested `AGENTS.md` files in ragdoll. `thirds/cheetah/AGENTS.md` (untracked by ragdoll, owned by the cheetah repository) governs all work inside `thirds/cheetah/`; read it completely before editing cheetah.

## Collaboration and Maintenance Rules

- **Keep this file true at every commit.** Any change that adds, moves, renames or deletes a file, symbol, command, extra, environment variable or feature status updates the matching section here in the same commit. Follow the edit-by-edit table in the bootstrap protocol this file was built from (summarized in *Task Start and Handoff Checklist*).
- **Roadmap discipline.** New ideas, optimizations and open questions go into [`ROADMAP.md`](ROADMAP.md). Move an item to *Shipped* here only after it is implemented and verified by a test or a recorded evaluation run.
- **Tests with code.** Every new module under `src/ragdoll/` ships with focused tests under `tests/` mirroring its path (`src/ragdoll/dataset/foo.py` → `tests/dataset/test_foo.py`). Tests MUST NOT download models or call teacher LLMs by default; gate such tests behind an explicit pytest marker and document it here when added.
- **Generated and runtime data is never committed** — with one exception: a dataset *release* in [`datasets/`](datasets) (see *Dataset releases are the only committed data*). Model weights, other generated datasets, checkpoints, adapters, graph databases, caches and `.venv/` stay out of git. `thirds/*` is ignored except [`thirds/README.md`](thirds/README.md). When adding a new output directory, add it to [`.gitignore`](.gitignore) and document it here.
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
- `ragdoll.engine` MUST NOT import `ragdoll.dataset` or `ragdoll.finetune`. `ragdoll.finetune` MUST NOT import `ragdoll.dataset` internals; it reads dataset files through a shared, versioned schema. `ragdoll.finetune` MAY import `ragdoll.engine` (the `retrieved` evaluation mode runs the real retriever, and trace replay runs the real planner; decision in [`ROADMAP.md`](ROADMAP.md)). `ragdoll.dataset` does not import `ragdoll.engine` (by convention; not enforced by the test): it checks queries with the shared `ragdoll.graph_query`.
- Anything shared by two or more parts (paths, record schemas, prompt/chat templates, graph-context serialization, the query-planning prompt, the graph query schema, dataset-directory reading) lives in a top-level shared module (today: [`paths.py`](src/ragdoll/paths.py), [`config.py`](src/ragdoll/config.py), [`runs.py`](src/ragdoll/runs.py), [`knowledge.py`](src/ragdoll/knowledge.py), [`context.py`](src/ragdoll/context.py), [`planning.py`](src/ragdoll/planning.py), [`graph_query.py`](src/ragdoll/graph_query.py), [`records.py`](src/ragdoll/records.py), [`dataset_files.py`](src/ragdoll/dataset_files.py), [`backends/`](src/ragdoll/backends)), never copied between subpackages. Shared modules MUST NOT import `ragdoll.dataset`, `ragdoll.finetune` or `ragdoll.engine`. All three rules are enforced by [`tests/test_architecture.py`](tests/test_architecture.py).

### Train skills into the weights, keep facts in the graph

- Fine-tuning teaches the model *how* to work: when and how to query the KG, how to use retrieved context, how to follow and report procedures, and when to say the context is insufficient.
- Facts and procedures that change or must be auditable live in the KG and reach the model through retrieval. Training data MUST present them as retrieved context, not as answers the model is expected to recall without context.
- The prompt format used to serialize graph context at training time MUST be byte-identical to the one the engine uses at inference. [`src/ragdoll/context.py`](src/ragdoll/context.py) owns it (`serialize_context`, `build_messages`); records store context as a subgraph, never as pre-rendered text, so both sides render through the same code.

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
- **GGUF is inference-only.** Fine-tuning MUST load the BF16 base model (`scripts/setup_env.sh --with-base`), not the GGUF. A trained adapter is merged into the base model and re-quantized for engine use (`ragdoll.finetune.export`).
- **A fine-tuned GGUF is compared with its quantization-matched control first.** The reference GGUF was quantized by a third party with an importance matrix; ragdoll's exports are not. Gains are claimed from `compare <control eval> <fine-tuned eval>` (same base, template, llama.cpp commit and quantization: `[export] control = true`); the comparison with the reference GGUF is reported next to it, never instead of it.
- **Training data are llama.cpp token ids.** `ragdoll.finetune.sft` renders every replayed step with the chat template embedded in the GGUF (thinking off) and tokenizes it with llama.cpp; `ragdoll.finetune.train` trains on those ids and never re-tokenizes. Loss is on the completion (reply + end-of-turn token) only. `train` refuses to start when the base model's Hugging Face tokenizer disagrees with the ids on `sft.json`'s parity samples, and `export` writes the SFT run's chat template into the merged model and refuses (exit 1) a GGUF whose architecture, end-of-turn id, template or parity-sample ids differ. The test split never becomes training data (`[sft]` refuses it).
- **The GGUF repo is third-party.** Qwen publishes no official GGUF for this model; `unsloth/Qwen3.5-9B-GGUF` (Apache-2.0) is a repack. Record its git commit alongside any evaluation result, because a re-upload can change the file under the same name.
- **No weights, secrets or generated data in git.** Hugging Face tokens and teacher-LLM API keys come from the environment only; none are defined yet. The setup script needs no token because both model repos are public.
- **cheetah is a git submodule tracking `main`.** [`.gitmodules`](.gitmodules) declares `thirds/cheetah` with `branch = main`; ragdoll's index records the cheetah commit it was verified against. [`scripts/setup_env.sh`](scripts/setup_env.sh) runs `git submodule update --init` only when the submodule is not checked out, then moves it from the detached recorded commit onto `main` (fast-forwarded) so commits made there land on a branch; existing checkouts are left alone unless `--update` is given. A cheetah HEAD different from the recorded commit shows as `modified: thirds/cheetah (new commits)` in ragdoll — commit that gitlink only after verifying ragdoll against it. Both repositories use SHA-1 object ids; git cannot hold a submodule across hash algorithms, so ragdoll MUST stay SHA-1.
- **The setup script never touches global git config.** It installs git-lfs hooks with `git lfs install --local` inside each clone. Keep it that way.
- **GGUF models load only through `ragdoll.backends.gguf.GGUFModel`.** It renders prompts itself with the chat template embedded in the GGUF (`render_prompt`) and passes token ids to llama.cpp, so the exact prompt string is inspectable and `enable_thinking` is honoured. Do not call `llama_cpp.Llama` or `create_chat_completion` elsewhere. Enforced by [`tests/backends/test_gguf.py`](tests/backends/test_gguf.py) (model tests).
- **Importing ragdoll stays light.** `import ragdoll`, `ragdoll.config`, `ragdoll.runs`, `ragdoll.backends.*` and `ragdoll.smoke` MUST NOT import llama-cpp, torch or transformers; backends import their library inside the loader. Enforced by `test_importing_backends_does_not_import_llama_cpp`.
- **Run configs are strict.** Unknown keys, wrong types and invalid values raise `ConfigError`; relative paths resolve against the TOML file's directory. Add new settings as typed dataclass fields in [`src/ragdoll/config.py`](src/ragdoll/config.py) with validation in `__post_init__`, never as free-form dicts. Enforced by [`tests/test_config.py`](tests/test_config.py), which also loads every file in [`configs/`](configs).
- **Prompt bytes are versioned.** Any change to the output of `serialize_context` bumps `CONTEXT_FORMAT_VERSION`; any change to `build_messages` or its system prompts bumps `PROMPT_FORMAT_VERSION`; any change to `build_planning_messages`, `PLANNER_SYSTEM_PROMPT`, the plan reply format or `format_plan` output bumps `PLANNING_FORMAT_VERSION`. The golden tests in [`tests/test_context.py`](tests/test_context.py) and [`tests/test_planning.py`](tests/test_planning.py) fail on any unversioned change. Dataset manifests record the context, prompt and planning versions and readers (`ragdoll.dataset_files.check_formats`) refuse a dataset whose versions differ from the code's.
- **Records are self-contained and strict.** A `Record` validates its own invariants (task type, split, answerability, citations within its context — or within its trace graph for traces, trace rounds parse as plans with shared-schema queries); `ragdoll.dataset.validate` adds dataset-level checks. Readers use `ragdoll.records.read_records`; nothing parses the JSONL by hand. Schema 2 is written; schema 1 is still read (`READABLE_SCHEMA_VERSIONS`). Enforced by [`tests/test_records.py`](tests/test_records.py).
- **Query traces store replies, not prompts, and are proven by replay.** Planning prompts depend on what earlier queries returned, so training conversations are rendered only by `ragdoll.finetune.traces` replaying the trace through `Planner.plan` (memory store, the record's trace graph); never render planning prompts for training another way. The canonical reply text is `ragdoll.planning.format_plan`. A trace graph must hold every item its `about` queries can return (the world generator adds every item each query returns). World `lookup` traces search only name words unique in their world, for entities mentioned by at most `max_facts` nodes, so the search result does not depend on ranking. Generated world traces must replay without failures (`tests/dataset/test_worlds.py`).
- **Datasets change only through new versions.** A built dataset directory is never edited; changes go through patch files and `python -m ragdoll.dataset.curate`, which writes a new dataset with `parent` in its manifest and lineage in each touched record. On the test split only `edit`/`drop` of defects are allowed (never data derived from evaluation failures there).
- **Dataset releases are the only committed data.** A directory under [`datasets/`](datasets) is written once by `python -m ragdoll.dataset.release` (validated, every trace replayed, hashes checked, ≤ 32 MiB) plus a hand-written data card (`README.md`) and is never edited afterwards: a change is a new curated version and a new release name (`<name>-v<n>`). Records only — training conversations are rebuilt by `ragdoll.finetune.traces`. Model-written text in a release comes only from `ragdoll.dataset.teacher` patches that passed its checks; test records are never rewritten by a model.
- **Imported data needs a licence.** `ragdoll.dataset.importers.IMPORTERS` records each format's source URL and licence; an importer without a verified licence refuses to run unless `[[dataset.imports]] licence` is set after the terms were checked. Downloaded files live in `thirds/datasets/` (ignored) and are never fetched by ragdoll.
- **Splits are assigned per leakage group by hashing the seed and group id** (`ragdoll.dataset.synthetic.assign_split`), so a target never crosses splits and keeps its split when the KG grows. Validation fails on group leaks and cross-split exact duplicates.
- **KG ids are one namespace.** Sources, entities, facts, procedures, steps and chunks share ids matching `ID_RE`; citations in answers are `[id]`. Every fact, procedure and chunk cites a source with a licence. Enforced by `ragdoll.knowledge` validation and [`tests/test_knowledge.py`](tests/test_knowledge.py).
- **Model tests never run by default and never download.** Mark them `@pytest.mark.model` and request the `reference_inference_config` fixture (it skips when llama-cpp or the GGUF is missing). Only one model per test module may be alive at a time: the 16 GB machine cannot hold two copies.
- **cheetah tests never run by default.** Mark them `@pytest.mark.cheetah` and use the session fixture `cheetah_server` (a private `LocalCheetahServer` in a temporary directory; skips when `cheetah_db` or the binary is missing), one database per test.
- **Graph stores are interchangeable.** Every backend implements the whole `GraphStore` interface with the same edge model (`kg_edges`), the same indexed text (`ragdoll.engine.text.node_texts`) and the same ordering rules (edges by far endpoint id, hits by score then id). Retrieval reaches the store only through `ragdoll.engine.query.QueryRunner`, so every request is bounded (`QueryBudget`) and traced. Backend parity is checked by the `cheetah` tests in [`tests/engine/test_cheetah.py`](tests/engine/test_cheetah.py).
- **Engine context goes through the shared serializer.** The engine builds `ContextBundle`s (`ContextBundle.from_graph` on a store subgraph) and prompts with `build_messages`; it never formats context text itself. Token budgets are counted on `serialize_context` output.
- **Loading a cheetah store resets its database.** `CheetahGraphStore.load` calls `reset_database` on `[engine] cheetah_database`; `open_store` reloads only when the stored `content_hash` (kv key `ragdoll:kg`) differs from the engine graph's. Never point it at a database something else writes.
- **Requests go through `EngineService`.** The answer, chat and HTTP interfaces load the engine with `ragdoll.engine.service.open_service` and answer through `EngineService.answer`, which serializes requests with one lock (llama.cpp and the cheetah client are not thread-safe) and writes the request log. A new interface reuses it rather than building its own engine.
- **The HTTP API is local unless authenticated.** `[serve] host` must be a loopback address unless `[serve] allow_remote = true` and `[serve] token_env` names the environment variable holding a bearer token (checked by `ServeConfig`, also for `--host`); with `token_env` every request needs `Authorization: Bearer <token>` (`hmac.compare_digest`; 401 otherwise) and the server refuses to start when the variable is unset or shorter than 16 characters (`serve_token`). The token is never in a config file or a log. The server speaks plain HTTP (TLS is a proxy's job); bodies are capped by `max_body_bytes`; engine failures return 500 and never stop the server.
- **Planning never raises on model output.** An invalid plan ends planning, an invalid or repeated query is skipped; both are recorded in the round's `errors`. Planner queries share the request's `QueryBudget` with the first retrieval and are limited to `search`, `about` and `get` (`PLAN_OPS`), with `limit` capped at `[planning] query_limit`.
- **Document ids are stable.** Ingested sources are `doc-<slug of file stem>` and chunks `doc-<stem>.cNNN`, so citations survive a re-ingest of unchanged files; source URIs are repo-relative or bare file names, never absolute paths.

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

Engine flow (today): request (`ragdoll.engine.answer` CLI, `ragdoll.engine.chat` CLI or `ragdoll.engine.serve` HTTP) → `ragdoll.engine.service.open_service` (once per process: `[engine]` config → `ragdoll.engine.ingest.build_engine_kg` (`kg_path` + `documents` → sources and chunks, `merge_graphs`) → `GGUFModel` → `ragdoll.engine.session.open_store` (`MemoryGraphStore`, or `CheetahGraphStore` on a private `LocalCheetahServer` or a configured port)) → `EngineService.answer` (lock, request id, request log) → `ragdoll.engine.answer.Engine.answer` → `Engine.retrieve`: `ragdoll.engine.retrieval.Retriever` (`QueryRunner`: `search` → entity anchors → `about` expansion → noisy-OR ranking → `pack` the best `top_k` under `token_budget` via `serialize_context`), then, when `[planning] max_rounds` > 0, `ragdoll.engine.planner.Planner` rounds (`ragdoll.planning.build_planning_messages` → `GGUFModel.chat` → `parse_plan` → `parse_query` → same `QueryRunner` → new items packed after the old ones) → `build_messages` → `GGUFModel.chat` → citation check → `cited_sources`. Retrieval-only measurement: `python -m ragdoll.engine.retrieval_eval` reads a dataset through `ragdoll.dataset_files` and scores the retrieved items against each record's gold `citations`.

Current flow: [`scripts/setup_env.sh`](scripts/setup_env.sh) → creates `.venv/`, installs the package (editable) → initializes the cheetah submodule in `thirds/cheetah/` if not checked out → clones `unsloth/Qwen3.5-9B-GGUF` metadata into `thirds/Qwen3.5-9B-GGUF/` → downloads only `Qwen3.5-9B-Q4_K_M.gguf` → (`--with-base`) clones `Qwen/Qwen3.5-9B` into `thirds/Qwen3.5-9B/` with all weights. Python code finds those files through [`src/ragdoll/paths.py`](src/ragdoll/paths.py).

Trace dataset flow: `configs/worlds-dataset.toml` → `python -m ragdoll.dataset.build` → `ragdoll.dataset.build.collect` (`synthetic.generate_records` for `kg_path`, `worlds.generate_worlds_records` for `[dataset.worlds]`, `importers.import_records` per `[[dataset.imports]]`) → splits by group (`assign_split`) → `validate_records` (incl. `trace_problems`) → `runs/dataset/<UTC>-<name>/` → `python -m ragdoll.finetune.traces configs/worlds-render.toml` → `replay_record` per record (`MemoryGraphStore(trace.graph)` → `Retriever.pack` → `Planner.plan` with scripted replies) → `runs/finetune/<UTC>-<name>/` (`conversations-<split>.jsonl` of the traces that replay, `replay.json`, `repairs.jsonl`, `drops.jsonl`) → `python -m ragdoll.dataset.worklist` → patch files → `python -m ragdoll.dataset.curate` (patch files and/or `[curate] render_run`, which applies a render's repairs and drops) → new `runs/dataset/<UTC>-<name>/` with `parent` and `patches.json` → render again. The MuSiQue loop is `configs/agentic-mix.toml` → `agentic-render.toml` → `agentic-curate.toml` → `agentic-curated-render.toml`.

Dataset and evaluation flow: `examples/toy-kg.json` (KG JSON) → `python -m ragdoll.dataset.build configs/toy-dataset.toml` → `ragdoll.knowledge.load_kg` → `ragdoll.dataset.synthetic.generate_records` (records with `ContextBundle`s, split per leakage group) → `ragdoll.dataset.validate` → `runs/dataset/<UTC>-toy-dataset/` (`*.jsonl`, `manifest.json`, `validation.json`) → `python -m ragdoll.finetune.evaluate configs/toy-eval.toml` → `ragdoll.records.read_records` → `Record.prompt_messages` (`ragdoll.context.build_messages`) → `GGUFModel.chat` → `ragdoll.finetune.metrics.score_answer` → `runs/eval/<UTC>-toy-baseline/` (`predictions.jsonl`, `metrics.json`).

Smoke flow: `python -m ragdoll.smoke configs/gguf-smoke.toml` → `ragdoll.config.load_run_config` (strict TOML → `RunConfig`) → `ragdoll.backends.gguf.GGUFModel` (llama.cpp, Metal on macOS) → `ragdoll.runs.create_run_dir` (`runs/smoke/<UTC>-gguf-smoke/run.json`) → chat requests rendered with the GGUF chat template → `smoke.json` report. Future dataset, training, evaluation and engine commands follow the same config → run directory pattern.

Process and trust boundaries: huggingface.co (model download, setup only); github.com (cheetah clone/pull, setup only); the cheetah server (KG backend, a separate local process reached over TCP on loopback; `LocalCheetahServer` starts a private one on a free port); the engine HTTP API (`ragdoll.engine.serve`, loopback by default; without `[serve] token_env` anything that can reach the port can ask questions and run graph queries, with it only holders of the bearer token; plain HTTP); teacher LLM providers (dataset generation only, Planned); everything else runs locally.

## Linked Source Tree and File Reference

### [`pyproject.toml`](pyproject.toml)

Package metadata (setuptools, `src/` layout, package `ragdoll`), Python requirement (`>=3.11`), optional extras, and pytest/ruff configuration. Add runtime dependencies to the extra of the part that needs them rather than to `dependencies`, so dataset tooling does not pull in llama.cpp and the engine does not pull in torch.

- **Key parts:**
  - `[project.optional-dependencies]` — `dev` (pytest, ruff, unpinned), `gguf` (`llama-cpp-python>=0.3.38,<0.4`, builds llama.cpp from source with Metal on macOS; 0.3.38 is the verified minimum for `qwen35`), `ml` (`torch>=2.6`, `transformers>=5.27` (first verified with `qwen3_5`), accelerate, safetensors, `peft>=0.22`; verified on macOS arm64 with torch 2.15.0, transformers 5.27.0, peft 0.22.0, accelerate 1.16.0 — CPU and the tiny-model tests only).
  - `[tool.setuptools.packages.find] where = ["src"]` — package discovery.
  - `[tool.pytest.ini_options]` — test path, `--strict-markers`, and the `model` marker (see [`tests/conftest.py`](tests/conftest.py)). `[tool.ruff]` — lint settings.
- **Called by / depends on:** `pip install -e` in [`scripts/setup_env.sh`](scripts/setup_env.sh).
- **Common mistakes:** Pinning a version without verifying it supports `qwen3_5`/`qwen35` (see pitfalls). Adding heavy ML packages to the base `dependencies`. Raising the `gguf` floor without re-running `pytest --run-model` and the smoke CLI.

### [`scripts/setup_env.sh`](scripts/setup_env.sh)

The only bootstrap entry point. Creates the virtualenv, installs the package, keeps the cheetah clone current, builds the cheetah server and installs its Python client, and fetches the reference model(s) into `thirds/`. Network access: PyPI (venv step), github.com (cheetah), the Go module proxy (only if cheetah gains dependencies; it has none today) and huggingface.co (model steps). It does not configure accelerators or download datasets.

- **Key functions and subparts:**
  - Constants `MODEL_ID`, `GGUF_REPO`, `GGUF_QUANT`, `CHEETAH_DIR`, `CHEETAH_SERVER` — must match `ragdoll.paths` (tested). `GGUF_FILE` is derived as `<model name>-<quant>.gguf`. The cheetah URL and branch come from [`.gitmodules`](.gitmodules).
  - `find_python` — honours `--python`, else tries `python3.12`, `python3.13`, `python3.14`, `python3.11`, `python3` and takes the first ≥ 3.11 (older 3.12/3.13 first because ML wheels lag new CPython releases).
  - `setup_venv` — creates or reuses `.venv/` (refuses a venv older than 3.11), upgrades pip, installs `-e .[<extras>]`.
  - `hf_clone <repo> <dest> <min_gb> [include]` — clones with `GIT_LFS_SKIP_SMUDGE=1` (metadata only), checks free disk space for new clones, installs LFS hooks locally, verifies the include file exists in the repo, runs `git lfs pull` (restricted by `--include` when given), then counts LFS entries still marked `-` (pointer only) and fails if any requested file is missing. Re-running resumes. `--update` fast-forwards an existing clone first.
  - `fetch_gguf` / `fetch_base` — call `hf_clone` for the quantized repo (one file; needs 12 GiB free because the LFS store and the checkout each hold a copy) and the base repo (all LFS files; 40 GiB), and print the `export` hint when a non-default location or quant is used.
  - `sync_cheetah` — if `thirds/cheetah/.git` is missing: `git submodule update --init thirds/cheetah`, `checkout main`, `pull --ff-only`. If present: nothing, unless `--update`, which fast-forwards the current branch (warns on divergence or detached HEAD; never rewrites local commits). Runs before the model steps.
  - `build_cheetah` — `go build -o thirds/cheetah/cheetah-server ./src` inside the clone, skipped when the binary is newer than every `src/*.go` and `go.mod`; warns (does not fail) when `go` is missing.
  - `install_cheetah_client` — `pip install -e thirds/cheetah/binders/python` into the venv (`cheetah_db`); warns when the venv does not exist.
  - `setup_llama_cpp` (`--with-llama-cpp`) — shallow clone of `ggml-org/llama.cpp` into `thirds/llama.cpp` (`--update` fast-forwards), CPU build of `llama-quantize` with cmake, `pip install -e thirds/llama.cpp/gguf-py sentencepiece` into the venv. Used only by `ragdoll.finetune.export`. Verified 2026-12-10 on macOS arm64 (llama.cpp `62e9a6c`, cmake 4.4.3, 77 s; cmake warns that OpenMP is missing, harmless for quantization).
  - `--torch-index URL` — `setup_venv` installs `torch` from that wheel index before the extras (ROCm or CUDA wheels).
- **Options:** `--python`, `--venv`, `--extras`, `--skip-venv`, `--torch-index`, `--with-llama-cpp`, `--quant`, `--gguf-dest`, `--skip-gguf`, `--with-base`, `--base-dest`, `--skip-cheetah`, `--skip-cheetah-build`, `--skip-model`, `--update`, `-h`. `--skip-model` does not skip cheetah; `--skip-cheetah` skips sync, build and client install; `--skip-cheetah-build` skips only the build and install; `--update` fast-forwards both model clones and cheetah.
- **Tests:** [`tests/test_paths.py`](tests/test_paths.py) checks the constants. Script behaviour is verified manually (see *Build, Run, Debug, and Release*); no automated shell test exists.
- **Common mistakes:** Piping a command into `grep -q` under `set -o pipefail` (see pitfall *`grep -q` in a pipeline under pipefail*). Running plain `git clone` with smudge on — it downloads every quantization (~150 GB in the GGUF repo). Using `git lfs install` without `--local` — it rewrites the user's global git config. Assuming `git lfs ls-files` lists files with spaces correctly in the awk check — current repo filenames have none.

### [`src/ragdoll/__init__.py`](src/ragdoll/__init__.py)

Package root. Holds `__version__` and the docstring describing the three subpackages. Keep it import-light: importing `ragdoll` MUST NOT import torch, transformers or llama-cpp.

### [`src/ragdoll/paths.py`](src/ragdoll/paths.py)

Single owner of filesystem locations and reference-model identity. Change model id, repo, quantization or default directories here (and in the setup script).

- **Key functions and subparts:**
  - `REFERENCE_MODEL_ID`, `REFERENCE_GGUF_REPO`, `REFERENCE_GGUF_QUANT` — model identity constants.
  - `REFERENCE_GGUF_ENV` (`RAGDOLL_REFERENCE_GGUF`), `REFERENCE_MODEL_DIR_ENV` (`RAGDOLL_REFERENCE_MODEL_DIR`) — override variable names.
  - `REPO_ROOT` — `Path(__file__).parents[2]`; `THIRDS_DIR` — `REPO_ROOT / "thirds"`; `CHEETAH_DIR` — `THIRDS_DIR / "cheetah"`; `LLAMA_CPP_DIR` — `THIRDS_DIR / "llama.cpp"` (export tools); `RUNS_DIR` — `REPO_ROOT / "runs"`.
  - `CHEETAH_SERVER_ENV` (`RAGDOLL_CHEETAH_SERVER`), `cheetah_server_path()` — the cheetah server binary; default `thirds/cheetah/cheetah-server` (`.exe` on Windows).
  - `RUNS_DIR_ENV` (`RAGDOLL_RUNS_DIR`) — override for the run-output root.
  - `reference_gguf_path()` — GGUF file for inference; default `thirds/Qwen3.5-9B-GGUF/Qwen3.5-9B-Q4_K_M.gguf`.
  - `reference_model_dir()` — BF16 base directory for fine-tuning; default `thirds/Qwen3.5-9B`.
  - `runs_dir()` — root of run directories; default `runs/`.
- **Called by / depends on:** `ragdoll.config` (`InferenceConfig.resolved_gguf_path`), `ragdoll.runs`, `ragdoll.smoke`, `ragdoll.engine.cheetah` (`cheetah_server_path`), the engine CLIs (`REPO_ROOT` for repo-relative document URIs); all future model-loading code.
- **Tests:** [`tests/test_paths.py`](tests/test_paths.py).
- **Common mistakes:** `REPO_ROOT` is only meaningful in a source checkout or editable install; a non-editable wheel install points it into `site-packages`. Functions return paths without checking existence — callers MUST check and point the user to the setup script.

### [`src/ragdoll/config.py`](src/ragdoll/config.py)

Typed run configuration. Owns the TOML format every runnable task reads.

- **Key functions and subparts:**
  - `RunConfig` (frozen) — `name` (1–64 chars `[A-Za-z0-9._-]`, used in the run directory name), `kind` (one of `RUN_KINDS`: `smoke`, `dataset`, `finetune`, `eval`, `engine`, `teacher`), `seed`, `schema_version` (must equal `CONFIG_SCHEMA_VERSION` = 1), `inference`, `retrieval`, `planning`, `serve` (all defaulted), `dataset`, `curate` (one of the two for `kind = "dataset"`), `eval`, `engine`, `render`, `teacher` (required for `kind = "teacher"`). Checks `dataset.worlds.max_facts <= planning.query_limit`.
  - `InferenceConfig` (frozen) — `gguf_path` (`None` → reference model), `n_ctx` (8192), `n_gpu_layers` (-1 = all), `n_threads` (`None` = llama.cpp default), `max_tokens` (512), `temperature` (0.0 = greedy), `enable_thinking` (False), `gguf_run` (latest finetune run of that name: its `model.gguf`, `EXPORTED_GGUF`; at most one of `gguf_path` / `gguf_run`); `resolved_gguf_path()`.
  - `DatasetConfig` (frozen, `[dataset]`) — `allowed_licences` (required, non-empty), `kg_path` (optional), `task_types` (template types, `TEMPLATE_TASK_TYPES`), `distractors` (3), `validation_fraction` (0.15), `test_fraction` (0.25), `near_duplicate_threshold` (0.9), `worlds`, `imports`; at least one of `kg_path` / `worlds` / `imports`.
  - `WorldsConfig` (`[dataset.worlds]`) — `count` (40), `entities` (24), `max_facts` (5), `max_hops` (3, 1–3), `patterns` (`WORLD_PATTERNS`), `questions` (3), `conflicts` (0.1), `distractors` (2), `procedures` (0.5: share of devices with a branching service procedure).
  - `ImportConfig` (`[[dataset.imports]]`, a tuple of tables) — `format` (`IMPORT_FORMATS`: `musique`, `kqapro`), `path`, `licence`, `limit` (a sample by id hash, not the first lines), `counterfactual`, `splits` (splits its records may go to, fractions renormalized; e.g. `["test"]` for a source's own held-out set).
  - `CurateConfig` (`[curate]`) — `allowed_licences`, `patches`, exactly one of `base_dir` / `base_run`, `render_run` (latest render of the base dataset: its `repairs.jsonl`, and `drops.jsonl` unless `drops = false`, are applied first), `teacher_run` (latest teacher run of the base dataset: its `patches.jsonl`, applied next), `patches` (last), `select` (`SelectConfig`, `[curate.select]`: `size`, `seed`, `train_share`/`validation_share`/`test_share` — a stratified subset kept after all patches), `near_duplicate_threshold`; needs at least one of `patches`, `render_run`, `teacher_run`, `select`.
  - `TeacherConfig` (`[teacher]`, `kind = "teacher"`) — exactly one of `dataset_dir` / `dataset_run`, `splits` (only `train`/`validation`; `test` is refused), `attempts` (2: greedy, then sampled), `retry_temperature` (0.7), `limit`, `reuse_run` (check the replies recorded by the latest teacher run of that name again, with the current checks; on a rebuilt dataset, records whose text changed since, or that the run did not try, go to the model; with none, no model is loaded).
  - `RenderConfig` (`[render]`, `kind = "finetune"`) — exactly one of `dataset_dir` / `dataset_run`, `splits`, `limit`.
  - `SftConfig` (`[sft]`, `kind = "finetune"`) — exactly one of `dataset_dir` / `dataset_run`, `splits` (default train + validation; `test` refused), `max_tokens` (8192; longer steps are left out), `parity_samples` (24).
  - `TrainConfig` (`[train]`) — exactly one of `sft_dir` / `sft_run`, `base_model_dir` (`None` = `reference_model_dir()`), `lora_targets` (full-match regex; default the language model's `self_attn.{q,k,v,o}_proj`, `linear_attn.{in_proj_qkv,in_proj_z,out_proj}`, `mlp.{gate,up,down}_proj`), `lora_r` 16, `lora_alpha` 32, `lora_dropout` 0.05, `learning_rate` 1e-4, `epochs` 2.0, `max_steps`, `grad_accumulation` 16, `warmup_ratio` 0.03, `weight_decay` 0, `max_grad_norm` 1.0, `gradient_checkpointing` True, `device` (`auto`/`cuda`/`mps`/`cpu`), `eval_every` 50, `load_in_4bit` (unverified on ROCm).
  - `ExportConfig` (`[export]`) — exactly one of `train_dir` / `train_run`; or `control = true` with exactly one of `sft_dir` / `sft_run` (the unmodified base through the same pipeline); `base_model_dir`, `llama_cpp_dir` (`None` = `paths.LLAMA_CPP_DIR`), `quant` (Q4_K_M), `keep_intermediate`.
  - A `kind = "finetune"` config has exactly one of `[render]`, `[sft]`, `[train]`, `[export]`; they are refused under other kinds.
  - `EvalConfig` (frozen, `[eval]`, required for `kind = "eval"`) — exactly one of `dataset_dir` / `dataset_run` (latest dataset run with that name), `split` ("test"), `modes` (`EVAL_MODES` = `closed_book`, `with_context`, `retrieved`, `planned`; default the first two), `limit`. Mode `retrieved` requires `[engine]`; mode `planned` requires `[planning] max_rounds` > 0.
  - `EngineConfig` (frozen, `[engine]`, required for `kind = "engine"`) — `kg_path`, `documents` (files or directories), `document_licence` (required with documents), `chunk_words` (60, 10–1000), `store` (`STORE_BACKENDS` = `memory`, `cheetah`), `cheetah_host` (127.0.0.1), `cheetah_port` (`None` = start a private server), `cheetah_database` ("ragdoll"). At least one of `kg_path` / `documents`.
  - `RetrievalConfig` (frozen, `[retrieval]`, always present with defaults) — `search_limit` (16), `anchors` (4), `hops` (1, 0–3), `hop_decay` (0.5), `top_k` (8), `token_budget` (1024).
  - `PlanningConfig` (frozen, `[planning]`, always present with defaults) — `max_rounds` (0 = no planning, 0–`MAX_PLANNING_ROUNDS` 8), `query_limit` (5, 1–16), `max_entities` (32, 1–128).
  - `ServeConfig` (frozen, `[serve]`, always present with defaults) — `host` (127.0.0.1; must be loopback, `is_loopback`, unless `allow_remote`), `port` (8765; 0 = any free port), `allow_remote` (False; a non-loopback host also needs `token_env`), `max_body_bytes` (65536, 1 KiB–1 MiB), `token_env` (`None`; an environment variable name, `ENV_NAME_RE`). `serve_token(serve, environ=)` reads the token (≥ `MIN_TOKEN_CHARS` 16) or raises `ConfigError`.
  - `load_run_config(path, overrides=())` / `run_config_from_dict(data, base_dir=)` — strict loaders; errors are `ConfigError` prefixed with the file (and the overrides) and key. `--set KEY=VALUE` on every CLI (`add_override_argument`, `args.overrides`): `parse_override` (dotted key, TOML value or else a plain string, empty value = `UNSET`, removes the key) and `apply_overrides` change the parsed TOML before validation; relative paths given on the command line resolve against the current directory (`_field_type` finds `Path` fields).
  - `updated(section, changes, where)` — a copy of a flat section (e.g. `RetrievalConfig`) with changes checked like the file (used by the retrieval sweep).
  - `config_to_dict(config)` — JSON-safe dict (paths as strings); round-trips through `run_config_from_dict` after dropping `None` values (TOML has no null).
  - `_build` / `_coerce` — generic dataclass builder; supports `bool`, `int`, `float` (ints accepted), `str`, `Path`, `tuple[X, ...]` (TOML arrays), `X | None` and nested dataclasses. A new field type needs a branch in `_coerce`.
- **Called by / depends on:** `ragdoll.runs`, `ragdoll.backends.gguf`, `ragdoll.smoke`, `ragdoll.dataset.*`, `ragdoll.finetune.evaluate`, `ragdoll.engine.*`, `ragdoll.dataset_files`; depends on `ragdoll.paths`, `ragdoll.records` (task types, splits) and stdlib `tomllib`.
- **Tests:** [`tests/test_config.py`](tests/test_config.py).
- **Common mistakes:** Adding a field without a default to a section (breaks every existing config). Accepting `bool` as `int` (`True` is an `int` in Python; the loader rejects it on purpose). Bumping `CONFIG_SCHEMA_VERSION` without a migration note in [`ROADMAP.md`](ROADMAP.md).

### [`src/ragdoll/runs.py`](src/ragdoll/runs.py)

Run directories and their provenance record.

- **Key functions and subparts:**
  - `create_run_dir(config, root=None, now=None)` — makes `<runs_dir>/<kind>/<YYYYmmddTHHMMSSZ>-<name>/` (UTC; `FileExistsError` on collision, never overwrites) and writes `run.json` (`RUN_RECORD_FILE`, layout version `RUN_RECORD_VERSION` = 1): `config`, `git` (`commit`, `dirty`, `submodules`), `model` (`gguf_path`, `exists`, `size_bytes`, `repo_commit`), `packages`, `ragdoll_version`, `python`, `platform`, `created_utc`.
  - `latest_run(kind, name, root=None)` — newest run directory with exactly that name (used by `[eval] dataset_run`).
  - `git_state(repo)`, `parse_submodule_status(text)`, `model_state(gguf_path)`, `package_versions()` (`TRACKED_PACKAGES`, read with `importlib.metadata`, no imports), `write_json(path, data)` (sorted keys, indent 2).
- **Called by / depends on:** `ragdoll.smoke`, `ragdoll.dataset.build`, `ragdoll.finetune.evaluate`. Runs `git` as a subprocess (returns `None` values when git or the repo is missing).
- **Tests:** [`tests/test_runs.py`](tests/test_runs.py).
- **Common mistakes:** `model_state` reports `repo_commit` only when the GGUF is *tracked* by the repo it sits in, so a file dropped into ragdoll's ignored `thirds/` is not attributed to ragdoll's commit. Stripping `git submodule status` output and then slicing off the flag character loses a hash digit — use `parse_submodule_status`. `model_state` does not hash the GGUF (5.7 GB); the clone commit plus size identify it.

### [`src/ragdoll/knowledge.py`](src/ragdoll/knowledge.py)

Knowledge-graph model and JSON file format (`KG_FORMAT_VERSION` = 1); the canonical exchange form between datasets and the engine, independent of the storage backend.

- **Key functions and subparts:**
  - Frozen dataclasses `Source` (id, title, licence, uri), `Entity` (id, type, name, sources), `Fact` (id, subject, predicate, exactly one of `value`/`object`, sources), `Procedure` (id, name, steps, sources, subject, preconditions), `Step` (id, text, next), `Transition` (to, when), `Chunk` (id, source, text), `KnowledgeGraph` (id, version, the node tuples).
  - `KnowledgeGraph` validation in `__post_init__`: unique ids across all kinds (`ID_RE`), resolvable references, facts/procedures need sources, predicates are lower-case phrases (`PREDICATE_RE`), procedure step graphs are reachable from the first step, have an end, and never mix a branch with an unconditional transition.
  - `node(id)`, `entity(id)`, `facts_about(entity)`, `procedure_of_step(step)`, `Procedure.is_run(step_ids)` (one complete run from the first step to an end along transitions), `subgraph(item_ids)` (minimal valid graph with referenced entities and sources), `to_dict()` / `from_dict()`, `content_hash()` (SHA-256 of canonical JSON), `load_kg(path)`, `save_kg(kg, path)`.
  - A step without `next` in JSON continues with the following step; `to_dict` omits such implicit transitions again.
- **Called by / depends on:** `ragdoll.context`, `ragdoll.records`, `ragdoll.dataset.*`; stdlib only.
- **Tests:** [`tests/test_knowledge.py`](tests/test_knowledge.py).
- **Common mistakes:** Adding a node kind without adding it to `_validate`'s index (its ids then collide silently). Using `:` or `/` in ids (citations would not parse). Building context text by hand instead of through `ragdoll.context`.

### [`src/ragdoll/context.py`](src/ragdoll/context.py)

Shared graph-context serializer and prompt builder: the training/inference byte-identity contract.

- **Key functions and subparts:**
  - `ContextBundle(graph, items)` — items must be unique facts/procedures/chunks of `graph`; `from_graph(kg, ids)`, `citable_ids()` (items plus procedure steps), `to_dict` / `from_dict`.
  - `serialize_context(bundle)` (`CONTEXT_FORMAT_VERSION` = 1) — one block per item: `[id] subject | predicate | value`, `[id] Procedure: name` with indented `[step-id] text` lines and explicit branch/jump/end lines, `[id] Excerpt from "<source title>": text`; empty bundle → `(no context)`.
  - `build_messages(question, bundle | None)` (`PROMPT_FORMAT_VERSION` = 1) — `RAG_SYSTEM_PROMPT` + `Context:\n…\n\nQuestion: …`, or `NO_CONTEXT_SYSTEM_PROMPT` + `Question: …`.
  - `NOT_IN_CONTEXT`, `DO_NOT_KNOW` — the exact refusal sentences; `cite(*ids)`, `extract_citations(text)`, `CITATION_RE`.
- **Called by / depends on:** `ragdoll.records`, `ragdoll.planning`, `ragdoll.dataset.*`, `ragdoll.finetune.*`, `ragdoll.engine.retrieval` and `ragdoll.engine.answer` (context assembly, prompts). Depends on `ragdoll.knowledge`.
- **Tests:** [`tests/test_context.py`](tests/test_context.py) (golden text).
- **Common mistakes:** Editing the system prompt "just a little" without a version bump. Rendering context in the engine with anything but `serialize_context`.

### [`src/ragdoll/planning.py`](src/ragdoll/planning.py)

Shared query-planning prompt and reply format: the byte-identity contract for planning steps, so future `query_trace` training records and the engine's planner render the same prompts.

- **Key functions and subparts:**
  - `build_planning_messages(question, context, entities, queries_run=())` (`PLANNING_FORMAT_VERSION` = 1) — `PLANNER_SYSTEM_PROMPT` + `Context:\n<serialize_context>\n\nEntities:\n- <id>: <name> (<type>)…\n\nQueries already run:\n<one JSON a line>\n\nQuestion: …` (`(none)` for empty lists).
  - `parse_plan(text)` → `Plan(action, queries)`; `PlanError`. Accepts one JSON object (code fences and surrounding text ignored): `{"action": "answer"}` or `{"action": "query", "queries": [...]}` with 1–`PLAN_MAX_QUERIES` (4) objects whose `op` is in `PLAN_OPS` (`search`, `about`, `get`); unknown keys are errors, longer plans are rejected.
  - `format_query(query)` — compact JSON with `op` first (the `Queries already run` lines).
  - `format_plan(plan)` — canonical reply text (`action` first, queries via `format_query`): the training target of a planning step.
- **Called by / depends on:** `ragdoll.engine.planner`, `ragdoll.records` (trace rounds). Depends on `ragdoll.context`, `ragdoll.knowledge`. It checks plan shape only: query fields are validated with `ragdoll.graph_query.parse_query`.
- **Tests:** [`tests/test_planning.py`](tests/test_planning.py) (golden prompt, reply parsing).
- **Common mistakes:** Changing the prompt or the entity/query line format without bumping `PLANNING_FORMAT_VERSION`. Describing a query option in the prompt that `PLAN_OPS` or the engine rejects.

### [`src/ragdoll/graph_query.py`](src/ragdoll/graph_query.py)

Shared graph query schema: what the planner may emit and dataset traces contain.

- **Key functions and subparts:** `Search`, `About`, `Neighbors`, `Get`, `FindPath` (op `path`: `start`, `end`, `max_hops` 1–`MAX_PATH_HOPS` 4, default 3; not in `PLAN_OPS`, so the model is not offered it) (frozen, self-validating), `Query`, `QUERY_TYPES`, `parse_query`, `query_to_dict`, `query_key` (identity for repeat checks), `QueryError`, limits `MAX_LIMIT` 64, `MAX_IDS` 64, `MAX_TEXT` 1000, `MAX_PATH_ENTITIES` 256, `shortest_path(query, step)` (breadth first over `(fact, other entity)` links in fact-id order, first way an entity is reached kept; returns the fact ids from `start` to `end`, `truncated` when a link list was cut or the visit cap hit), `kg_links(kg, entity)` (the links a store gives: facts with the entity as subject, then object, the first `MAX_LIMIT` of each, value facts skipped), store constants `NODE_KINDS`, `ITEM_KINDS`, `RELATIONS`, `DIRECTIONS`, `kg_edge_tuples(kg)` (the store edge shape), `reference_ids(kg, query)` (exact result ids and `truncated` of `about`/`neighbors`/`get`/`path` on a graph, matching every store; `search` has none).
- **Called by / depends on:** `ragdoll.engine.query` and `ragdoll.engine.store` (re-export), `ragdoll.records`, `ragdoll.dataset.validate`, `ragdoll.dataset.worlds`. Depends on `ragdoll.knowledge`.
- **Tests:** [`tests/test_graph_query.py`](tests/test_graph_query.py) (reference results equal `QueryRunner` on the memory store).
- **Common mistakes:** Changing the store's edge order without `kg_edge_tuples`/`reference_ids` (dataset validation would disagree with the engine).

### [`src/ragdoll/records.py`](src/ragdoll/records.py)

Versioned dataset record schema (`RECORD_SCHEMA_VERSION` = 2; reads 1 and 2) and JSONL storage; the only way `ragdoll.finetune` reads datasets.

- **Key functions and subparts:**
  - `Record` — id, task_type (`TASK_TYPES`: `fact_qa`, `multi_hop`, `procedure`, `unanswerable`, `conflicting`, `query_trace`), split (`SPLITS`), group, question, answer, answerable, context (`ContextBundle | None`; the first context for traces), provenance, citations, answer_keys, steps (procedure records: every step; procedure traces: the run that applies), trace; self-validating; `gold_context()` (traces: first context + expected items), `prompt_messages(with_context=)` (uses `gold_context`), `training_messages()`, `to_dict` / `from_dict` (strict keys). An unanswerable trace answer starts with `NOT_IN_CONTEXT` and may cite what was found.
  - `Trace(pattern, graph, rounds, planning_format)` (`TRACE_PATTERNS`), `TraceRound(reply, expect)` (`text()` = `format_plan(reply)`), `item_ids()`.
  - `Provenance` — generator, generator_version, source, licence, params (JSON values), teacher_model, prompt_version, lineage (entries with `op`, `patch`, `author`); `to_dict`.
  - `PATCH_FORMAT_VERSION` (1) — patch files (`ragdoll.dataset.curate`, repair patches from `ragdoll.finetune.traces`).
  - `write_records`, `iter_records` / `read_records` (errors name file and line), `split_path(dir, split)`, `MANIFEST_FILE`.
- **Called by / depends on:** `ragdoll.dataset.*`, `ragdoll.finetune.evaluate`, `ragdoll.config`. Depends on `ragdoll.context`, `ragdoll.knowledge`.
- **Tests:** [`tests/test_records.py`](tests/test_records.py).
- **Common mistakes:** Each record embeds its context subgraph (and a trace record its trace graph), so files grow with distractor count and world size — ~4 KB per world trace record; revisit before large datasets (ROADMAP). Rendering a trace's planning prompts without replay.

### [`src/ragdoll/dataset_files.py`](src/ragdoll/dataset_files.py)

Opening a built dataset directory; shared by `ragdoll.finetune.evaluate` and `ragdoll.engine.retrieval_eval`.

- **Key functions and subparts:** `DatasetError`; `resolve_dataset(EvalConfig)` / `locate_dataset(dir, run)` (`dataset_dir`, or the latest run named `dataset_run`); `check_formats`, `load_manifest(path)`; `load_dataset(path, split)` → `(manifest, records)` after checking record (readable schemas)/context/prompt/planning format versions and `validation.ok`; `check_graph(manifest, kg)` — the engine graph must have the id of the graph the dataset was generated from (versions may differ, e.g. after document ingestion); fails for datasets without one KG source (worlds, imports).
- **Tests:** [`tests/test_dataset_files.py`](tests/test_dataset_files.py).

### [`src/ragdoll/backends/__init__.py`](src/ragdoll/backends/__init__.py), [`src/ragdoll/backends/gguf.py`](src/ragdoll/backends/gguf.py)

Model backends shared by evaluation (`ragdoll.finetune`) and the engine; one loading helper per backend. Only `gguf` exists.

- **Key functions and subparts (`gguf.py`):**
  - `GGUFModel(config: InferenceConfig, seed=0, verbose=False)` — checks the file exists (`ModelLoadError` naming the setup script), imports llama-cpp lazily (`BackendUnavailableError` naming `--extras dev,gguf`), loads with `n_ctx`/`n_gpu_layers`/`n_threads`/`seed`, and builds a `Jinja2ChatFormatter` from the GGUF's `tokenizer.chat_template`. Context manager; `close()`.
  - `render_prompt(messages, enable_thinking=None)` — exact prompt string, ending with the assistant turn. `chat(messages, max_tokens=, temperature=, enable_thinking=)` → `Completion` (`text`, `reasoning`, `raw_text`, `prompt`, token counts, `finish_reason`). Unset arguments fall back to the `InferenceConfig`; `repeat_penalty` is fixed at 1.0 and the EOS text is the stop string.
  - `split_reasoning(raw, thinking=)` — splits `reasoning </think> answer`; truncated reasoning gives an empty answer.
  - `metadata`, `architecture`, `context_length`, `count_tokens(text)` (special tokens parsed, no BOS — the same tokenization `chat` uses).
  - `VERIFIED_ARCHITECTURES` (`{"qwen35"}`) — add an architecture only after the model tests pass on it.
  - `GGUFModel(..., vocab_only=True)` loads only tokenizer and metadata (no weights; safe next to a loaded model): `render_prompt`, `tokenize(text)` (the ids `chat` feeds), `count_tokens`, `chat_template`, `eos_id`, `eos_token`, `vocab_size` work, `chat` does not. Used by `ragdoll.finetune.sft` and `export`.
- **Called by / depends on:** `ragdoll.smoke`, `ragdoll.finetune.evaluate`, `ragdoll.engine.answer` (CLI). Depends on `ragdoll.config` and, at load time, `llama_cpp`.
- **Tests:** [`tests/backends/test_gguf.py`](tests/backends/test_gguf.py) (pure tests plus model tests).
- **Common mistakes:** Using `create_chat_completion` (cannot pass `enable_thinking`; hides the prompt). Expecting `metadata` to contain arrays — llama.cpp returns scalar keys only. Assuming the reference model thinks by default (see pitfall *Qwen3.5 thinking mode*).

### [`src/ragdoll/smoke.py`](src/ragdoll/smoke.py)

CLI `python -m ragdoll.smoke [CONFIG] [--verbose]` (default config [`configs/gguf-smoke.toml`](configs/gguf-smoke.toml)). Loads the model, creates a run directory, runs `CASES` (grounded fact with a made-up fact and citation, insufficient context, thinking mode) and writes `smoke.json`. Exit 0 all checks passed, 1 a check failed, 2 config/load error. Checks are coarse plumbing checks, not an evaluation.

### [`configs/`](configs)

Tracked example run configs (TOML): [`gguf-smoke.toml`](configs/gguf-smoke.toml) (smoke CLI), [`toy-dataset.toml`](configs/toy-dataset.toml) (dataset build from the toy KG, seed 6 so every split has every task type), [`toy-eval.toml`](configs/toy-eval.toml) (reference-GGUF baseline on the latest `toy-dataset` run), [`toy-engine.toml`](configs/toy-engine.toml) (`kind = "engine"`: toy KG + toy documents, memory store; ingest, answer, chat and serve CLIs), [`toy-retrieval.toml`](configs/toy-retrieval.toml) (`kind = "eval"` with `[engine]`, mode `retrieved`: retrieval-only CLI, or the model harness on retrieved context), [`toy-planning.toml`](configs/toy-planning.toml) (`retrieved` mode with `top_k = 3` and `[planning] max_rounds = 2`: model planning where plain retrieval misses the second hop). `toy-engine.toml` also enables planning (2 rounds) and sets `[serve]`. Trace datasets: [`worlds-dataset.toml`](configs/worlds-dataset.toml) (worlds only), [`worlds-render.toml`](configs/worlds-render.toml) (render + replay the latest `worlds-dataset`), [`worlds-curate.toml`](configs/worlds-curate.toml) (apply [`examples/patches/worlds-example.jsonl`](examples/patches/worlds-example.jsonl)), [`agentic-mix.toml`](configs/agentic-mix.toml) (200 worlds + 5,000 MuSiQue train examples plain and counterfactual and 20,000 KQA Pro train questions for train/validation, all of MuSiQue dev plain and counterfactual and 5,000 KQA Pro val questions as test; needs the MuSiQue files under `thirds/datasets/musique/` and the KQA Pro files under `thirds/datasets/kqapro/`; these configs no longer rebuild `agentic-1k-v2` (since 2026-12-12; published at `66d08db`) or `agentic-1k-v3` (since importers version 8; published at `598860e`)), [`worlds-planning-eval.toml`](configs/worlds-planning-eval.toml) (`planned` mode on the latest `worlds-dataset` test split), [`agentic-render.toml`](configs/agentic-render.toml), [`agentic-curate.toml`](configs/agentic-curate.toml) (`render_run`: applies the render's repairs and drops), [`agentic-curated-render.toml`](configs/agentic-curated-render.toml). KQA Pro: [`kqapro-dataset.toml`](configs/kqapro-dataset.toml) (5,000 KQA train questions for train/validation, 1,000 KQA val questions as test; needs the files under `thirds/datasets/kqapro/`), [`kqapro-render.toml`](configs/kqapro-render.toml). Release `agentic-1k`: [`agentic-1k-select.toml`](configs/agentic-1k-select.toml) (1,000-record stratified subset of the latest `agentic-curated`), [`agentic-1k-teacher.toml`](configs/agentic-1k-teacher.toml) (`kind = "teacher"`), [`agentic-1k-recheck.toml`](configs/agentic-1k-recheck.toml) (`reuse_run`: the recorded replies checked again, no model), [`agentic-1k.toml`](configs/agentic-1k.toml) (applies the recheck patches and [`datasets/patches/agentic-1k-v3-review.jsonl`](datasets/patches/agentic-1k-v3-review.jsonl); `v2` used `agentic-1k-review.jsonl`), [`agentic-1k-planning-eval.toml`](configs/agentic-1k-planning-eval.toml) (`with_context` and `planned` modes on the `agentic-1k-v2` test split: the v2 baseline), [`agentic-1k-v3-planning-eval.toml`](configs/agentic-1k-v3-planning-eval.toml) (the same on `agentic-1k-v3`: the baseline fine-tuned models are compared with), [`agentic-1k-render.toml`](configs/agentic-1k-render.toml). Fine-tuning on `agentic-1k-v3` (since 2026-12-12; `agentic-1k-v2` before) ([`docs/FINETUNE.md`](docs/FINETUNE.md)): [`agentic-1k-sft.toml`](configs/agentic-1k-sft.toml), [`agentic-1k-train.toml`](configs/agentic-1k-train.toml), [`agentic-1k-export.toml`](configs/agentic-1k-export.toml), [`agentic-1k-finetuned-eval.toml`](configs/agentic-1k-finetuned-eval.toml) (`gguf_run = "agentic-1k-export"`, otherwise the baseline's settings), [`agentic-1k-control-export.toml`](configs/agentic-1k-control-export.toml) and [`agentic-1k-control-eval.toml`](configs/agentic-1k-control-eval.toml) (the unmodified base through the same export: the quantization-matched control). Every `*.toml` here is loaded by `test_configs_dir_examples_load`, so a config that drifts from the schema fails the tests.

### [`.github/workflows/ci.yml`](.github/workflows/ci.yml)

GitHub Actions on every push and pull request: Python 3.11 and 3.14, `pip install -e '.[dev]'`, `ruff check`, `ruff format --check`, `pytest -q` (model tests skipped), `bash -n scripts/setup_env.sh`. Does not check out the cheetah submodule or download models. Read-only `contents` permission.

### [`src/ragdoll/dataset/`](src/ragdoll/dataset)

Dataset generation, import, validation and curation. Writes records only through `ragdoll.records`. Agent workflow: [`docs/DATASETS.md`](docs/DATASETS.md).

- **Key modules:**
  - [`synthetic.py`](src/ragdoll/dataset/synthetic.py) — `generate_records(kg, DatasetConfig, seed)`: template records per task type (`fact_qa` per fact; `multi_hop` per object fact + value fact of its object; `procedure` per procedure with `procedure_answer`; `unanswerable` per fact, same question and group as its `fact_qa`, fact withheld). Context = needed items + `distractors` seeded facts/procedures. `assign_split` (optionally restricted to some splits), `kg_source_id`, `GENERATOR`, `GENERATOR_VERSION` (bump on any change to generated text or selection).
  - [`validate.py`](src/ragdoll/dataset/validate.py) — `validate_records(records, allowed_licences=, near_duplicate_threshold=)` → `ValidationReport` (issue codes in the module docstring, incl. `trace_*`); `trace_problems(record)`; MinHash/LSH `near_duplicate_pairs`.
  - [`manifest.py`](src/ragdoll/dataset/manifest.py) — `build_manifest` (files with SHA-256, counts, `trace_patterns`, format versions incl. planning, generator, `sources`, `licences`, KG `source` when a KG was used, `parent` for curated datasets, validation summary, content-addressed `dataset_version`).
  - [`build.py`](src/ragdoll/dataset/build.py) — `collect(DatasetConfig, seed)` (records of every source with splits, source summaries, KG); CLI `python -m ragdoll.dataset.build CONFIG`; exit 0 valid, 1 validation errors (files still written), 2 config/KG/import error.
  - [`worlds.py`](src/ragdoll/dataset/worlds.py) — `build_world(index, WorldsConfig, seed)` → `World` (KG of fictional entities by `SCHEMA` type, ≤ `max_facts` facts per subject, contradicting `-b` twins), `generate_worlds_records(WorldsConfig, seed)` (patterns `known`, `chain`, `compare`, `missing`, `conflict`, `inverse` (`about` with `relation: object`, unique answer, at most `max_facts` facts pointing to the entity), `lookup` (`search` for an entity the first context does not list; `_search_text`: name words no other name, type, predicate or value of the world contains), `procedure` (`about` a device, then the run of its branching service procedure that the reading in the question selects; procedures from `_procedures`, a separate random stream, only for devices with room under `max_facts`; `World.readings` holds each gauge and threshold) + gold `conflicting`; record ids `wd.<world>.<pattern>.<n>`, group `world-<world>`; the planner stop rule is simulated with `reference_ids`), `LICENCE` (Apache-2.0), `GENERATOR_VERSION` 4 (2 added `inverse`/`lookup`; 3 lets value facts be distractors: before, a path's missing `object` put `None` in the excluded set, so every distractor was a relation fact; 4 adds procedures and `procedure` traces). The default `patterns` is every `WORLD_PATTERNS` entry, so configs without a `patterns` line (`agentic-mix.toml`) now include both new patterns.
  - [`importers.py`](src/ragdoll/dataset/importers.py) — `IMPORTERS` registry (`Importer`: format, title, url, verified licence + evidence, convert), `import_records(ImportConfig)` → `(records, stats)`, `resolve_licence`, `ImportFailed`. `musique`: per-example graph of chunks (`c<idx>`) and sources (`s<n>`), `decomposed` traces of `search` rounds, counterfactual name substitution (answers; the last word of a multi-word name only for people (`_person_answers`: `PERSON_RELATIONS` such as `spouse`/`performer`, or "who wrote/sang/was ..." sub-questions) or when it stands alone in the example and belongs to no other name (`_short_form`: "Watt" yes, "Union" next to "Soviet Union" no)); leakage groups join examples sharing a single-hop question id or the same question (`_musique_groups`, over the whole file); `pick(ids, limit)` samples by SHA-256 of the id. `detokenize` undoes the Penn-Treebank tokenization of the MuSiQue files (``` ``x'' ``` quotes, `wo n't`, spaces before punctuation) on every text field; a counterfactual whose names occur in no paragraph is skipped (`skipped_no_names`); invented names are drawn longest answer first, ties by text (never in set order, which varies with the hash seed). Licence `CC-BY-SA-4.0` (MuSiQue is CC BY 4.0, its paragraphs are Wikipedia text under CC BY-SA); each source's `uri` is its Wikipedia article (`wikipedia_url`). `GENERATOR_VERSION` 8 (shared with `kqapro`; 8 added KQA Pro `Count` and verify questions, 6 added KQA Pro relation questions and concept starts, 7 `And` and hops before relations and comparisons, MuSiQue output unchanged by both; 4 renamed the last word of every multi-word name, e.g. "Union" of "European Union" everywhere).
  - [`kqapro.py`](src/ragdoll/dataset/kqapro.py) — the `kqapro` importer (registered in `IMPORTERS` as `_kqapro`, imported lazily because it uses the importer helpers): `load_kb(path)` → `KB` (names, concepts with `is_a` over `instanceOf`, forward triples both ways, attributes as text: quantity `value unit` without unit `1`, year, date, string), `convert(ImportConfig, licence)`. Runs each KoPL program: `Find` (all entities of that name, else all concepts of that name, which then act as entities), `FilterConcept` (never keeps a concept), `Relate` (forward → `about`, backward → `about` with `relation: object`, ≤ `MAX_HOPS` 4), `And` of a `Relate` branch and a `Find` branch (the entities of that name the relation reaches; both walked relations → `skipped_and_with_hops`), `QueryAttr`/`What` → `chain` or `inverse` trace, `SelectBetween` of two branches → `compare` (each branch's hops one round each, then both `about`s in one round), `QueryRelation` of two branches → `chain`/`inverse` (hops, then `about` the first unless a hop found it; the one predicate from it to the second, `skipped_no_relation`/`skipped_multivalued` otherwise), `Count` after a `Relate` → `chain`/`inverse` (`_count`: hops, then one `about` that returns every counted fact; the answer lists them and ends `N in all`; only when `FilterConcept` removed nothing (`skipped_count_filtered`: the context shows relations, not classes), 1–`MAX_ITEMS` results (`skipped_count_zero`) and KQA's number), `VerifyStr`/`VerifyNum`/`VerifyYear`/`VerifyDate` after `QueryAttr` (`VERIFY_FUNCTIONS`, `_verify`/`_holds`: the `QueryAttr` trace; the verdict is computed from the knowledge base with KoPL's `=`/`!=`/`<`/`>` and must equal KQA's; the answer starts `Yes:` or `No:`, states the value and how it compares ("…, not more than 90000 square kilometre"); numbers only in the same unit, `skipped_verify_unit`; years also from dates, dates in either `1958-11-30` or `1958/11/30` form); hops are walked by `_walk` → `_Walk`; any other function → outcome `skipped_function_<name>`; a set that is not one entity → `skipped_ambiguous`; a multi-valued attribute, a reply without KQA's answer (`skipped_answer_mismatch`), a repeated query or a round that fails the `reference_ids` check (≤ `MAX_ITEMS` 5 results, not truncated, adds an item) are skipped too. Per-example graph: needed facts + other real facts of each queried entity (one per predicate, ≤ 5 per query), an anchor fact listing each start entity (its own fact, else one pointing to it, else `instance of` / `subclass of` its class from `instanceOf`), `DISTRACTORS` (2) attribute facts of unrelated entities; ids `e-<kb id>`, `f-…`, sources `s-<kb id>` linking to the Wikidata item; record ids `kq.<file stem>.<index>`, group `kqapro-<stem>-<start entity>`. Reads `kb.json` next to the question file (cached); `counterfactual` refused; licence CC BY-SA 4.0 (authors' README; the `drt/kqa_pro` mirror's MIT label is not theirs).
  - [`curate.py`](src/ragdoll/dataset/curate.py) — patch files (`read_patches`, `Patch`, `OPS`, `EDITABLE`), `apply_patches(records, patches)` → `(records, statuses)`, `render_patch_files` (`[curate] render_run`; refuses a render of another dataset), `curate(RunConfig)`; CLI `python -m ragdoll.dataset.curate CONFIG` writes a new dataset dir plus `patches.json`; exit 0/1/2.
  - [`requests.py`](src/ragdoll/dataset/requests.py) — review worklist from engine request logs (phase 5: real questions that went wrong become candidate records): `worklist(logs, wanted=REASONS)` → `(entries, summary)`, `reasons(entry)` (`error`, `refused` (`NOT_IN_CONTEXT` / `DO_NOT_KNOW` in the answer), `invalid_citations`, `no_citations`, `truncated` (`finish_reason` `length`), `planning_errors`), `read_log`, `RequestLogError`; repeated questions listed once with `asked`; reads only the JSON log (no engine import); CLI `python -m ragdoll.dataset.requests LOG... [--out] [--reason] [--limit]` (LOG: `requests.jsonl` or its run directory); exit 0/2. The worklist copies user questions: never commit it.
  - [`worklist.py`](src/ragdoll/dataset/worklist.py) — `worklist(dataset_dir, replay=, predictions=)`; CLI `python -m ragdoll.dataset.worklist DATASET_DIR [--replay] [--predictions] [--out] [--limit]` (reads only).
  - [`select.py`](src/ragdoll/dataset/select.py) — `select_records(records, SelectConfig)` → `(subset, summary)`: splits keep their assignment, quotas per split and `STRATUM_SHARES` (the eight worlds patterns + `conflicting`, 35% together; MuSiQue 2/3/4 hops at about 50/30/20, plain and counterfactual, 45%; KQA Pro by question kind (`KQAPRO_KINDS`, the program's last function): attribute 5%, entity 4%, relation 4%, comparison 3%, verify 3%, count 1% (20% together) — relation and comparison questions capped; `agentic-1k-v3` used attribute 6%, entity 5%, relation 5%, comparison 4% (no verify or count questions yet), `agentic-1k-v2` (before KQA Pro) worlds 40%, MuSiQue 60%; the summary in each selected dataset's manifest records the shares used), order by `sha256(seed:id)`, at most one record per MuSiQue example (`diversity_key`); `stratum`, `apportion` (largest remainder). Used by `[curate.select]`.
  - [`teacher.py`](src/ragdoll/dataset/teacher.py) — model-written `edit` patches: `question` paraphrases of world questions, `answer` rewrites of MuSiQue and KQA Pro answers (`kind_of`; the prompt lists the cited chunks and facts, `cited_lines`), each accepted only if `check_question` / `check_answer` find no problem (names and numbers kept, no new capitalised word or number, asked predicates kept (`PREDICATE_STEMS`, `asked_predicates`), comparison direction kept (`OPPOSITE`), one question; answers: same citations, every answer key, only words and numbers from the question, cited excerpts or draft, no markup or refusal). `rewrite`, `teacher_patches` (`replies=` re-checks recorded replies; records without one go to `chat`), `recorded_replies`, `changed_texts`, `run` (`teacher.json` lists `asked_model`); `TEACHER_PROMPT_VERSION` (prompts; 2 lists cited facts as `[id] subject | predicate | value`, MuSiQue prompts unchanged), `TEACHER_CHECKS_VERSION` (checks; 2 adds meta-talk, new-negation and answer-position checks and the `who` rule; 3 refuses question paraphrases that drop or change a number; 4 refuses a name grown into another ("the river of X" → "the X River") and an inverse question turned around ("has X as its director" → "the director of X"), and looks for answer keys outside citation ids; 5 requires the answer to a yes/no question to start with its verdict); CLI `python -m ragdoll.dataset.teacher CONFIG` writes `patches.jsonl`, `results.jsonl` (every attempt and its problems) and `teacher.json` to `runs/teacher/<UTC>-<name>/`; train/validation only; author `agent:<gguf file>@<repo commit>`; exit 0/2.
  - [`release.py`](src/ragdoll/dataset/release.py) — `publish(dataset_dir, replay_json, out_dir)` / `check_release`: copies a dataset run into a new tracked directory with `release.json` (version, parent chain, licences, replay summary, publishing commit) only if validation passed, every trace replayed (`replay.json` of that dataset), file hashes match the manifest, `out_dir` is new and the size is ≤ `MAX_RELEASE_BYTES` (32 MiB); CLI `python -m ragdoll.dataset.release DATASET_DIR --replay REPLAY_JSON --out datasets/<name>`; exit 0/2.
- **Tests:** [`tests/dataset/`](tests/dataset) (`test_synthetic.py`, `test_validate.py`, `test_build.py`, `test_worlds.py`, `test_importers.py` with the hand-written fictional [`tests/data/musique-sample.jsonl`](tests/data/musique-sample.jsonl), `test_kqapro.py` with the hand-written fictional [`tests/data/kqapro-sample/`](tests/data/kqapro-sample) (`kb.json`, `train.json`, `val.json`), `test_curate.py`, `test_worklist.py`, `test_select.py`, `test_teacher.py` (scripted stand-in model), `test_release.py`, `test_requests.py` (request logs written by `EngineService` with a scripted stand-in model)).
- **Common mistakes:** Letting a distractor state the withheld answer of an unanswerable record (guarded by the subject/predicate and answer-mention filters; chunks are excluded as distractors for this reason). Expecting every task type in every split on a small KG (see pitfall *Small KGs and split coverage*).

### [`src/ragdoll/finetune/`](src/ragdoll/finetune)

Evaluation, training-data rendering and the fine-tuning pipeline (runbook: [`docs/FINETUNE.md`](docs/FINETUNE.md)). Reads datasets only through `ragdoll.records` / `ragdoll.dataset_files`. torch, transformers and peft are imported inside functions only.

- **Key modules:**
  - [`metrics.py`](src/ragdoll/finetune/metrics.py) — `score_answer(record, answer, mode=, context=)` → `Score` (answer_correct, refused, refusal_correct, citation_recall/precision, invalid_citations, step_recall, step_order, context_recall — retrieved and planned modes: share of gold citations in the final context; planned mode adds first_action_correct, plan_valid, query_errors, extra_rounds, found_expected from `score_plan(record, rounds)`), modes `CLOSED_BOOK`, `WITH_CONTEXT`, `RETRIEVED`, `PLANNED` (`MODES`; `ASSEMBLED` = the two scored against the `context` the model was shown), `is_refusal` (`REFUSAL_PATTERNS`), `key_found` (answer keys are substrings of the normalized answer; `VERDICT_KEYS` `yes`/`no` must be its first word), `aggregate(rows)`.
  - [`evaluate.py`](src/ragdoll/finetune/evaluate.py) — CLI `python -m ragdoll.finetune.evaluate CONFIG`; `evaluate_records(records, modes, chat, retrieve=, plan=)` (model-agnostic: `chat` maps messages to a `Completion`, `retrieve` maps a question to a `ContextBundle` or a `Retrieval`; `retrieved` mode skips unanswerable records; `planned` mode takes only `query_trace` records, groups metrics by trace pattern and needs `plan`, from `trace_planner(chat, RetrievalConfig, PlanningConfig, count_tokens)`: the engine `Planner` with the model on a memory store of the record's trace graph, from its first context), `run` (dataset through `ragdoll.dataset_files`; for `retrieved`, builds the engine graph, checks it against the dataset, opens the store, counts tokens with the model's tokenizer and retrieves through `Engine.retrieve`, so `[planning]` applies). Writes `predictions.jsonl` (answer, reasoning, prompt SHA-256, tokens, generation time, score; in retrieved and planned modes also `context_items`, `context_tokens`, `planning_rounds`; in planned mode `pattern`, `plan_replies`, `plan_errors`) and `metrics.json` (with `graph` info when retrieving).
  - [`traces.py`](src/ragdoll/finetune/traces.py) — `replay_record(record, RetrievalConfig, PlanningConfig)` → `Replay` (steps: `plan` prompt→reply, `answer` prompt→answer; problems), `repair_rounds` (prune redundant/unreached rounds), `repair_patch`, `drop_patch`, `render(RunConfig)`; CLI `python -m ragdoll.finetune.traces CONFIG` writes `conversations-<split>.jsonl` (`CONVERSATION_VERSION` 1; traces that do not replay are left out), `replay.json`, `repairs.jsonl` (`edit` patches), `drops.jsonl` (`drop` patches for traces it cannot repair) to `runs/finetune/<UTC>-<name>/`; exit 0 all replay, 1 failures, 2 config/dataset error.
  - [`sft.py`](src/ragdoll/finetune/sft.py) — `export_steps(records, tokenizer, RetrievalConfig, PlanningConfig, SftConfig, write)`, `tokenize_step`, `Tokenizer` (protocol: `GGUFModel` vocab-only or a stand-in), `run(RunConfig, tokenizer=)`; CLI `python -m ragdoll.finetune.sft CONFIG` writes `sft-<split>.jsonl` (`SFT_VERSION` 1: `record`, `split`, `step`, `kind`, `prompt_ids`, `completion_ids` ending with the end-of-turn id), `sft.json` (dataset version, retrieval/planning settings, format versions, tokenizer identity incl. GGUF repo commit and template SHA-256, counts, length statistics, `left_out`, `parity_samples`) and `chat_template.jinja`; exit 0, 1 (steps left out), 2.
  - [`train.py`](src/ragdoll/finetune/train.py) — `load_sft`, `Example`, `lr_factor` (linear warmup, cosine decay), `parity_problems`, `pick_device`, `load_base` (class from the base `config.json` `architectures`, BF16 or 4-bit), `lora_targets`, `add_lora` (peft, float32 adapters, gradient checkpointing), `example_loss` (summed completion cross-entropy via `logits_to_keep`), `optimizer_step` (token-average over `grad_accumulation` examples), `evaluate_loss`, `run(RunConfig, check=)`, `TrainError`; CLI `python -m ragdoll.finetune.train CONFIG [--check]` writes `adapter/` (best validation loss), `adapter-last/`, `train_log.jsonl`, `train.json` — or, with `--check`, `check.json` (two optimizer steps on the longest examples: losses, peak memory, seconds, estimated hours); exit 0, 1 (tokenizer parity failed), 2.
  - [`export.py`](src/ragdoll/finetune/export.py) — `merge(base_dir, adapter_dir, template, out_dir)` (CPU, `merge_and_unload`, tokenizer/processor files copied, `chat_template.jinja` and `tokenizer_config.json` template set to the training template), `stage_base` (control: symlinks to the base files, template written in without touching the base), `write_template`, `text_layers`, `llama_tools`, `verify_gguf(gguf, sft, template, layers=)` (architecture, block count = text layers, end-of-turn id, template, parity ids), `run`, `ExportError`; CLI `python -m ragdoll.finetune.export CONFIG`: merge (or stage the base) → `convert_hf_to_gguf.py --outtype bf16 --no-mtp` → `llama-quantize` → `model.gguf` → verify; writes `export.json`; deletes `merged/` and `model-bf16.gguf` unless `keep_intermediate` or verification failed; exit 0, 1 (verification failed), 2.
  - [`compare.py`](src/ragdoll/finetune/compare.py) — `compare(baseline_metrics, candidate_metrics)` → rows per mode/group/metric with `n`, delta and `better`/`worse` (`LOWER_IS_BETTER`, `MIN_CHANGE` 0.01); refuses different `dataset_version` or split (`CompareError`); `gate(baseline, candidate, metrics=GATE_METRICS, tolerance=DEFAULT_TOLERANCE)` → failures: a gated metric of a mode's `all` group worse by more than the tolerance (absolute, 0.02), or a mode/metric the candidate lacks; groups are not gated; CLI `python -m ragdoll.finetune.compare BASELINE CANDIDATE [--json OUT] [--gate] [--tolerance X] [--gate-metric NAME]` (run directories or `metrics.json`); exit 0, 1 (gate failed), 2.
- **Tests:** [`tests/finetune/`](tests/finetune) (`test_metrics.py`; `test_evaluate.py` with an oracle stand-in and one model test; `test_traces.py`; `test_sft.py` with a character-level stand-in tokenizer; `test_train.py` — training, `--check`, parity failure and merge on a tiny random `Qwen3_5ForConditionalGeneration` built in the test, skipped without torch/transformers/peft; `test_export.py` with two model tests (GGUF verification, vocab only; the tiny end-to-end train and export with the real tokenizer); `test_compare.py`).
- **Common mistakes:** Treating `answer_correct` as semantic correctness — it is answer-key containment (a `yes`/`no` key must be the answer's first word, `key_found`; a one-digit count key also matches the digits of citation ids); refusal detection is a phrase list. Comparing runs whose `metrics.json` names different `dataset_version`s.

### [`examples/toy-kg.json`](examples/toy-kg.json)

Hand-written, fictional knowledge graph ("Brennmoor pumping station": 8 entities, 22 facts, 3 procedures including a branching one, 2 chunks; Apache-2.0 as part of this repository). Fictional on purpose so closed-book answers cannot come from pretraining. Used by tests and the toy configs; changing it changes test expectations (counts, golden text).

### [`examples/patches/`](examples/patches)

Example patch file [`worlds-example.jsonl`](examples/patches/worlds-example.jsonl) (two paraphrase variants, one edit) for [`configs/worlds-curate.toml`](configs/worlds-curate.toml); record ids and texts match `worlds-dataset` at seed 11 and `ragdoll.dataset.worlds` version 3 (a generator change that moves questions needs new example patches; `test_example_patches_apply_to_the_example_worlds_dataset` checks the curated result validates).

### [`docs/`](docs)

[`FINETUNE.md`](docs/FINETUNE.md) — the ROCm/CUDA runbook: setup, SFT export, training, GGUF export, evaluation and comparison against the baseline, hardware needs, what is and is not verified. [`DATASETS.md`](docs/DATASETS.md) — the trace datasets, pipeline, patch format and rules for agents improving datasets. [`DATASETS_NEXT.md`](docs/DATASETS_NEXT.md) — ordered next steps for dataset creation, the formats in force, and stable source references with licence status. [`ROADMAP_datasets_creation.md`](docs/ROADMAP_datasets_creation.md) — the research notes on candidate datasets and training stages this work follows.

### [`datasets/`](datasets)

Committed dataset releases (decisions 2026-12-10 and 2026-12-11 in [`ROADMAP.md`](ROADMAP.md)). Each record carries its own licence; the repository's Apache-2.0 licence does not cover the directory as a whole. [`datasets/agentic-1k-v2/`](datasets/agentic-1k-v2) (`v1` was a build withdrawn before publication: it labelled the MuSiQue records CC BY 4.0, and its counterfactual names depended on the hash seed): 1,000 query-trace and `conflicting` records (fictional worlds + MuSiQue plain and counterfactual), `train`/`validation`/`test.jsonl`, `manifest.json`, `validation.json`, `release.json`, data card `README.md` (what was checked, what was not, licences). [`datasets/agentic-1k-v3/`](datasets/agentic-1k-v3) (2026-12-12, version `e7e3ae1ef2c8bd46`, published from the clean commit `598860e`): a new selection of 1,000 records, worlds 35% (with `inverse`, `lookup`, `procedure`), MuSiQue 45%, KQA Pro 20% (CC BY-SA 4.0); teacher prompt 2, checks 4; same layout and data card. Readable with `ragdoll.dataset_files.load_dataset` / `[render] dataset_dir` / `[eval] dataset_dir` like any dataset directory. [`datasets/patches/`](datasets/patches): reviewed patch files that releases apply (`agentic-1k-review.jsonl`: 4 teacher answer rewrites reverted on hand review for `agentic-1k-v2`; `agentic-1k-v3-review.jsonl`: 10 for `agentic-1k-v3`).

### [`examples/toy-docs/`](examples/toy-docs)

Two short fictional Markdown documents about the same station (operations notes, winter precautions; Apache-2.0 as part of this repository), ingested by the toy engine configs next to the toy KG. Some facts in them (Pump P1, panel H3) are in no KG node, so answers that need them must come from ingested chunks. Changing them changes ingestion test expectations (chunk counts, ids).

### [`src/ragdoll/engine/`](src/ragdoll/engine)

The runtime: graph stores, ingestion, typed queries, retrieval, context assembly, model query planning, answering and the request interfaces. Never imports `ragdoll.dataset` or `ragdoll.finetune`; `cheetah_db` is imported lazily (only `ragdoll.engine.cheetah` needs it).

- **Key modules:**
  - [`store.py`](src/ragdoll/engine/store.py) — `GraphStore` (abstract: `load`, `info`, `nodes`, `edges(node, direction=, relation=, limit=)`, `search(terms, kinds=, limit=)`, `close`; concrete `subgraph(item_ids)` → minimal valid `KnowledgeGraph`), `MemoryGraphStore` (BM25, k1 1.2, b 0.75), `NodeRecord`, `Edge`, `Hit`, `StoreInfo`, `kg_info`, `kg_node_records`, `kg_edges` (relations `subject`, `object`, `source`; entity→source, fact→subject/object/source, procedure→subject/source, chunk→source), `GraphStoreError`, `NODE_KINDS`, `ITEM_KINDS`, `RELATIONS`.
  - [`cheetah.py`](src/ragdoll/engine/cheetah.py) — `CheetahGraphStore(host, port, database)`: nodes with label = kind and props `kind`, `terms`, `record`; typed directed edges written with `edge_set_batch`; store info in kv key `ragdoll:kg`; `search` sends `GRAPH_RECALL` (`hops=1`, `cache=off`, `include_seeds=1`) and keeps directly matched nodes, scored client-side by `_lexical_score` (IDF-weighted sum of per-term activations). `LocalCheetahServer(data_dir=None)` starts a private server on a free port (never builds it), `CheetahUnavailableError`, `free_port`.
  - [`session.py`](src/ragdoll/engine/session.py) — `open_store(EngineConfig, kg, workdir=)`: memory store, private cheetah server (data under `workdir/cheetah`), or an existing server (reload only on a content-hash change).
  - [`text.py`](src/ragdoll/engine/text.py) — `tokens`, `terms` (stop words removed), `STOPWORDS`, `node_texts(kg)` (the text every backend indexes; sources are not searchable), `node_kind`.
  - [`query.py`](src/ragdoll/engine/query.py) — re-exports the shared schema (`ragdoll.graph_query`: `Search`, `About`, `Neighbors`, `Get`, `FindPath`, `parse_query`, `query_to_dict`, limits); `QueryResult` (ids, scores, edges, truncated; `records` for `get`), `QueryBudget(max_queries=64, max_nodes=2048)`, `QueryRunner` (trace; `path` reads two edge lists and their fact records per visited entity, every record charged to the node budget), `run_queries`, `BudgetExceeded`, `MAX_TERMS` 32.
  - [`retrieval.py`](src/ragdoll/engine/retrieval.py) — `Retriever(store, RetrievalConfig, count_tokens=)`: `rank` (search over entities and items, scores divided by the best; entities of the best `anchors` items plus matched entities become anchors; per hop, `about` items get `anchor × hop_decay`; score = `1 − (1 − lexical)(1 − graph)`, ties by id), `assemble` (best `top_k` in rank order) → `pack(candidates)` (each kept only if the serialized context fits `token_budget`), `retrieve` → `Retrieval` (bundle, ranked `ScoredItem`s, skipped, context_tokens, trace, `rounds` — planning rounds, empty without planning). `estimate_tokens` (⌈chars/3⌉).
  - [`ingest.py`](src/ragdoll/engine/ingest.py) — `document_files` (directories expand to sorted `.md`/`.markdown`/`.txt`), `document_title` (first heading or file name), `paragraphs`, `chunk_text(text, max_words, title=)` (paragraph packing, sentence splits, headings start the next chunk, the title heading is dropped), `documents_to_kg`, `merge_graphs` (version `<base>+<extra id>.<hash8>`), `build_engine_kg(EngineConfig, root=)`, `IngestError`; CLI `python -m ragdoll.engine.ingest CONFIG` writes `kg.json` and `ingest.json` to `runs/engine/<UTC>-<name>/` and loads the store.
  - [`planner.py`](src/ragdoll/engine/planner.py) — `Planner(retriever, chat, PlanningConfig).retrieve(question, budget=)` → `Retrieval` with `rounds`: first retrieval, then `plan(question, candidates, runner)` (also used by trace replay) with up to `max_rounds` planning rounds (prompt from `ragdoll.planning`; planner searches also match entities unless the query names `kinds`; `search`/`about` limits capped at `query_limit`; found items are packed after the current ones, found entities listed in the next prompt). Stops on `answer`, an invalid plan, a round with nothing new, exhausted budget or `max_rounds`. Each round records prompt/completion tokens, reply, plan, query results, errors, new items and entities.
  - [`answer.py`](src/ragdoll/engine/answer.py) — `Engine(retriever, chat, planning=)`: `retrieve` (planner when `max_rounds` > 0) and `answer(question)` → `EngineAnswer` (text, citations, invalid_citations, retrieval, completion, `sources`, `timings` `retrieve_s`/`generate_s`/`total_s`); `cited_sources(bundle, citations)` (source id, title, licence, uri, `cited_by`; steps resolve through their procedure); `format_answer`; CLI `python -m ragdoll.engine.answer CONFIG QUESTION [--json] [--verbose]` (through `open_service`; writes no run directory).
  - [`service.py`](src/ragdoll/engine/service.py) — `open_service(RunConfig, run_dir=, verbose=, chat=)` (engine graph, GGUF or a `chat` stand-in, store, `Engine`; request log `run_dir/requests.jsonl`), `EngineService` (`answer` → `ServedAnswer(request_id, answer)` with `payload(trace=)`, `query(raw JSON queries)` (≤ `MAX_RAW_QUERIES` 16, one budget), `health`, `requests`/`errors` counters, one lock), `SERVICE_ERRORS`, `MAX_QUESTION_CHARS` (2000), `REQUESTS_FILE`.
  - [`chat.py`](src/ragdoll/engine/chat.py) — CLI `python -m ragdoll.engine.chat CONFIG [--trace] [--verbose]`: one question per line (terminal prompt with line editing, or piped stdin), commands `:trace`, `:help`, `:quit`; no conversation memory; run directory with `run.json` and `requests.jsonl`. `run_session(service, lines, out, trace=)`, `format_trace`.
  - [`serve.py`](src/ragdoll/engine/serve.py) — CLI `python -m ragdoll.engine.serve CONFIG [--host] [--port] [--verbose]`: stdlib `ThreadingHTTPServer` (`EngineHTTPServer`, `EngineHandler`); `GET /health`, `POST /v1/answer` (`{"question", "trace"}`), `POST /v1/query` (`{"queries"}`); bearer-token check (`EngineHTTPServer(token=)`, every endpoint, `WWW-Authenticate` on 401) when `[serve] token_env` is set; JSON errors 400/401/404/405/411/413/500; stops on SIGINT/SIGTERM; run directory with `requests.jsonl`.
  - [`retrieval_eval.py`](src/ragdoll/engine/retrieval_eval.py) — `score_retrieval` (recall, found_all, ranked_recall, mrr, context_items, context_tokens, queries), `aggregate`, `run`; CLI `python -m ragdoll.engine.retrieval_eval CONFIG` writes `retrieval.jsonl` and `retrieval_metrics.json` to `runs/eval/<UTC>-<name>/`. `--grid retrieval.KEY=V1,V2` (repeatable) sweeps `[retrieval]` settings instead (`parse_grid`, `combinations` ≤ `MAX_COMBINATIONS` 256, each checked like the TOML; `sweep` scores all on one loaded store and writes `sweep.json`, best first by recall, MRR, then fewer context tokens); the test split is refused for a sweep. No model; tokens are estimated.
- **Tests:** [`tests/engine/`](tests/engine) (`test_text.py`, `test_store.py`, `test_query.py`, `test_retrieval.py`, `test_ingest.py`, `test_session.py`, `test_answer.py` with one model test, `test_planner.py` with one model test, `test_service.py`, `test_chat.py`, `test_serve.py` (real HTTP on a free loopback port with a stand-in model), `test_retrieval_eval.py`, `test_cheetah.py` with `cheetah` tests).
- **Common mistakes:** Adding a store method without implementing it for both backends and extending the parity tests. Calling the store directly from retrieval code instead of through `QueryRunner` (loses limits and trace). Long chunks with cheetah (see pitfall *cheetah indexes a bounded number of terms per node*). Expecting identical scores from both backends — only rankings are comparable, and they can differ. Loading a model or store in a new request interface instead of using `open_service`. Raising from planner code on bad model output (record it in the round instead).

### [`tests/test_paths.py`](tests/test_paths.py)

Tests repository-root detection, default model and run paths, environment overrides, that `/runs/` is git-ignored, and that the setup script's constants match `ragdoll.paths`. Runs offline in well under a second.

### [`tests/conftest.py`](tests/conftest.py)

Adds the `--run-model` and `--run-cheetah` options (skip `model`- and `cheetah`-marked tests without them; `GATES`), the session fixture `reference_inference_config` (small-context `InferenceConfig` for the reference GGUF; skips when llama-cpp or the file is missing) and the session fixture `cheetah_server` (a private `LocalCheetahServer`; skips when `cheetah_db` or the binary is missing).

### [`tests/test_architecture.py`](tests/test_architecture.py)

Parses every module under `src/ragdoll/` and fails on a forbidden import (engine → dataset/finetune, finetune → dataset, shared module → any part); imports every module except `ragdoll.smoke` in a subprocess and fails if llama-cpp, torch or transformers got imported.

### [`tests/test_knowledge.py`](tests/test_knowledge.py), [`tests/test_context.py`](tests/test_context.py), [`tests/test_records.py`](tests/test_records.py), [`tests/test_dataset_files.py`](tests/test_dataset_files.py), [`tests/dataset/`](tests/dataset), [`tests/finetune/`](tests/finetune), [`tests/engine/`](tests/engine)

KG parsing/validation/subgraphs; serializer golden text and prompt messages; record schema and JSONL errors; dataset-directory checks; generator, validator and build CLI; metrics and the evaluation harness (oracle stand-ins, retrieved mode, one model test); engine stores, queries, retrieval, ingestion, answering and retrieval evaluation (memory store offline; cheetah parity with `--run-cheetah`; one model test).

### [`tests/test_config.py`](tests/test_config.py), [`tests/test_runs.py`](tests/test_runs.py), [`tests/backends/test_gguf.py`](tests/backends/test_gguf.py), [`tests/test_smoke.py`](tests/test_smoke.py)

Config parsing/validation and the `configs/` examples; run-directory layout, `run.json` contents, git/submodule/model/package provenance; reasoning splitting, lazy imports, load errors and (model tests) template rendering, thinking switch, token counting and greedy determinism on the reference GGUF; smoke CLI exit codes and (model test) its report. Test directories have no `__init__.py`, so test file basenames MUST be unique.

### [`thirds/README.md`](thirds/README.md)

Explains what `thirds/` holds and how to populate it. Untracked runtime contents: `thirds/cheetah/` (submodule checkout), `thirds/Qwen3.5-9B-GGUF/` (git clone, one GGUF downloaded) and, optionally, `thirds/Qwen3.5-9B/` (git clone, full weights) and `thirds/llama.cpp/` (`--with-llama-cpp`: shallow clone with a built `llama-quantize`, for GGUF export).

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
- **Tests and gaps:** [`tests/test_config.py`](tests/test_config.py), [`tests/test_runs.py`](tests/test_runs.py). Only `inference` settings exist; dataset/finetune/engine sections are added with those parts. Every CLI takes `--set KEY=VALUE` overrides (e.g. `--set eval.limit=5`), validated like the file and recorded in `run.json` as part of the resolved config.

### Local GGUF inference — Shipped

- **Behavior:** the quantized reference model loads with llama-cpp-python (Metal, all layers offloaded) and answers chat requests rendered with its own template, with thinking mode switchable per request.
- **Flow and owners:** [`src/ragdoll/backends/gguf.py`](src/ragdoll/backends/gguf.py) (`GGUFModel`), CLI [`src/ragdoll/smoke.py`](src/ragdoll/smoke.py), config [`configs/gguf-smoke.toml`](configs/gguf-smoke.toml).
- **Verified (2026-12-09):** llama-cpp-python 0.3.38 built from source on Python 3.14.8, macOS arm64 (Apple M1 Pro, 16 GB), `Qwen3.5-9B-Q4_K_M.gguf` from `unsloth/Qwen3.5-9B-GGUF` @ `3885219b`. GGUF architecture `qwen35` (32 blocks, full attention every 4th layer, SSM/gated-delta-net layers in between), trained context 262,144. Load ~4–7 s; ~10–20 generated tokens/s. Smoke CLI: all three cases pass; `pytest --run-model`: all model tests pass, greedy output repeats exactly.
- **Tests and gaps:** [`tests/backends/test_gguf.py`](tests/backends/test_gguf.py), [`tests/test_smoke.py`](tests/test_smoke.py). Not verified: other quants, CPU-only (`n_gpu_layers = 0`), Linux/CUDA, long contexts near the memory limit, tool calls.

### CI — Added, not yet run

- **Behavior:** [`.github/workflows/ci.yml`](.github/workflows/ci.yml) runs the offline checks on Python 3.11 and 3.14. The workflow has not run on GitHub yet (nothing pushed since it was added); the same commands pass locally on 3.14. Python 3.11 has not been run locally.

### Knowledge model, context serializer and record schema — Shipped

- **Behavior:** KGs load from versioned JSON with full validation; retrieved context is a `ContextBundle` rendered by one serializer; records are versioned JSONL.
- **Owners:** [`knowledge.py`](src/ragdoll/knowledge.py), [`context.py`](src/ragdoll/context.py), [`records.py`](src/ragdoll/records.py).
- **Gaps:** no `query_trace` / `conflicting` task types; no KG ingestion from documents; the GGUF vs base chat-template comparison is still open.

### Dataset generation and validation — Partly shipped

- **Shipped:** template builder from a KG, validation (grounding, licences, group leakage, exact and near duplicates, split coverage, trace checks), manifests, CLI. Verified by [`tests/dataset/`](tests/dataset) and a toy build.
- **Shipped — query-trace datasets:** fictional worlds with `known`/`chain`/`compare`/`missing`/`conflict`/`inverse`/`lookup`/`procedure` traces, MuSiQue import (plain and counterfactual) as `decomposed` traces, render + replay through the engine planner into training conversations with automatic repair patches, worklists and patch-based curation with lineage. **Verified (2026-12-10):** `configs/worlds-dataset.toml` (seed 11, 60 worlds) → 1,044 records (885 traces + 159 `conflicting`), validation clean, ~4.6 MB; `configs/worlds-render.toml` → every trace replays, 3,080 training steps; `configs/worlds-curate.toml` → 3 patches applied, valid child dataset. **Worlds version 4 (2026-12-11):** the same config with `inverse`, `lookup`, `procedure` and value-fact distractors → 1,557 records (1,398 traces + 159 `conflicting`), validation clean, ~6.7 MB, dataset `93dc72a4d711b853`; every trace replays (no repairs or drops), 4,824 training steps; the example patches apply. No model has been evaluated on the new patterns yet. **MuSiQue verified (2026-12-10)** on `musique_ans_v1.0_train.jsonl` from the Hugging Face mirror `bdsaglam/musique` (19,938 examples, all answerable; SHA-256 in [`docs/DATASETS_NEXT.md`](docs/DATASETS_NEXT.md)): With train only (5,000 examples): 19.4% of MuSiQue traces do not replay (a search's top 5 misses the support paragraph: 2-hop 13–18%, 3-hop 25–30%, 4-hop 33–38%, counterfactual higher), 1.5% repaired, 17.9% dropped. Current `configs/agentic-mix.toml` (2026-12-12, with KQA Pro; MuSiQue dev and KQA Pro val as the test split; worlds version 4, importers version 7) → 26,968 records (KQA Pro 5,732 train/validation + 1,462 test), validation clean (5 near-duplicate warnings: invented names that repeat across worlds; none from KQA Pro, also across its splits; dataset `1bfc0f91783206dc`, ~290 MB); `agentic-render.toml` → the same 2,874 MuSiQue traces fail (244 repaired, 2,630 dropped; world and KQA Pro traces all replay); `agentic-curate.toml` → dataset `b5832a7fc1c1a403` (24,338 records), `agentic-curated-render.toml` → every trace replays, 93,470 training steps; `agentic-1k-select.toml` on it → 1,000 records with KQA Pro at exactly 20% of each split (train: 42 attribute, 35 entity, 35 relation, 28 comparison of 700). With importers version 8 (KQA Pro count and verify, 2026-12-12): `agentic-mix.toml` → 28,556 records (KQA Pro 7,021 train/validation + 1,761 test), validation clean (the same 5 near-duplicate warnings), dataset `eabc863325555f23`, ~296 MB; the same 2,874 MuSiQue traces fail (244 repaired, 2,630 dropped); curated `709c4e4dd98e51ad` (25,926 records), every trace replays, 99,147 training steps; selection with the version 8 shares → 1,000 records, KQA Pro 20% of each split (train: 35 attribute, 28 entity, 28 relation, 21 comparison, 21 verify, 7 count of 700). `agentic-1k-v3` is therefore no longer rebuilt by these configs; it came from them at its publishing commit `598860e`. Without KQA Pro (importers version 5): 19,774 records (`17dd264110e0e452`), curated 17,144 (`7f003d75d106d388`), 68,664 steps. Importers version 4 → 5 changed the surnames of 3,311 counterfactual records (renames such as "County" in 400 records, "Union" in 39 are gone) at the cost of 23 more replay failures (0.3% of counterfactual traces).
- **Shipped — KQA Pro importer (2026-12-11):** `ragdoll.dataset.kqapro` (see the module list), tested on the fictional sample in `tests/data/kqapro-sample/`. **Real files** (mirror `drt/kqa_pro` @ `0b26da66`, hashes in [`docs/DATASETS_NEXT.md`](docs/DATASETS_NEXT.md)): importer version 8 (2026-12-12) adds `Count` and verify (yes/no) questions: `configs/kqapro-dataset.toml` → 2,048 records (train 1,353, validation 366, test 329; 350 verify — 168+47 `VerifyStr`, 93+16 `VerifyYear`, 16+4 `VerifyNum`, 6 `VerifyDate` in train/validation + test, 201 answered yes, 149 no — and 18 count questions), validation clean, ~13 MB, dataset `ee5054e888bf6e2d`; `kqapro-render.toml` → every trace replays; 34% of the sampled questions convert (1,719 of 5,000 train, 329 of 1,000 val). New skips in the train sample: `count_filtered` 69 (a `FilterConcept` removed related entities: the context cannot tell their classes), `count_zero` 29, `verify_unit` 15 ("4300 foot" against metres, "15 week" against minutes: no unit conversion), `too_many_items` 19 (count over 5). Version 7 added `And` (one entity of a name picked by a relation, e.g. "Honolulu (the one that origins from United States of America)") and relation hops before `QueryRelation` and `SelectBetween` (version 6 added `QueryRelation` and concept starts; records: version 5 659, 6 1,111): → 1,680 records (train 1,114, validation 306, test 260; 729 `chain`, 553 `compare`, 398 `inverse`; by question: 688 relation, 553 comparison, 296 attribute, 143 entity; one query round in 1,016, two in 562, three in 102; 569 use `And`), validation clean, ~10 MB, dataset `2606014ce7d388a0`; `kqapro-render.toml` → every trace replays. 28% of the sampled questions converted (1,420 of 5,000 train, 260 of 1,000 val). Remaining skips in the train sample (version 8), by first unsupported function: `FindAll` (start from an attribute filter) 1,459, `QueryRelationQualifier` 362, `QueryAttrQualifier` 296, `FilterNum`/`FilterStr` ~220 each, `FilterDate` 151, `SelectAmong` 75, qualifier filters (`QFilter*`) ~150; `answer_mismatch` 75, `and_with_hops` 49 (both sides walk relations), `too_many_items` 13. Dates keep the knowledge base's `1933/2/2` form, predicates are lower-cased (`isni`), comparison and relation answers are templates ("The famous people of djembe is Joan Baez").
- **Planned:** builders from existing datasets and teacher LLMs, paraphrasing, LLM-as-judge grading with human review ([`ROADMAP.md`](ROADMAP.md) phase 1). Owner: `ragdoll.dataset`.

### Evaluation harness — Shipped; fine-tuning — Built, verified on a tiny model, not yet run

- **Shipped:** `ragdoll.finetune.evaluate` with closed-book, with-context and retrieved modes on the GGUF backend; metrics in [`metrics.py`](src/ragdoll/finetune/metrics.py).
- **Baseline (2026-12-09):** reference GGUF (`3885219b`, llama-cpp-python 0.3.38, greedy, thinking off) on `configs/toy-eval.toml`, toy dataset `d46dda3a741f4865` test split (17 records: 7 fact_qa, 2 multi_hop, 1 procedure, 7 unanswerable). With context: answer_correct 1.0, refusal_correct 1.0, citation recall/precision 1.0, invalid citations 0, step order 1.0. Closed book: answer_correct 0.0 (facts are fictional), refused 0.59 — the other 41% are confident invented answers. A plumbing check on easy template data, not a quality claim (see pitfall *Template data is not a quality signal*); in closed-book mode `unanswerable` records repeat their `fact_qa` twin's prompt, so those answers count twice.
- **Planning-trace baseline (2026-12-10):** reference GGUF (`3885219b`, greedy, thinking off) in `planned` mode on `configs/worlds-planning-eval.toml`, worlds dataset `c94c3a2571710db4` test split (117 traces, 12 unseen worlds, `[planning] max_rounds = 5`): first action right 0.86 (only 0.33 on `known`: the model queries although its context already answers), valid plans 0.98, repeated or invalid queries 0.09 per record (0.29 on `missing`, where it re-asks the same `about`), found expected ids 0.97, answer correct 0.89 (`conflict` 0.71: it often reports one value), refusal correct 0.95. The gaps are what the trace data trains; a baseline, not a quality claim (template questions, fictional worlds).
- **Release baseline (2026-12-11):** reference GGUF (`3885219b`, llama-cpp-python 0.3.38, greedy, thinking off) on the `agentic-1k-v2` test split (`50bc0e086fb98a16`), `configs/agentic-1k-planning-eval.toml` (`token_budget = 4096`, `max_rounds = 5`); run `runs/eval/20261211T022804Z-agentic-1k-planning-eval` (clean tree at `66d08db`, 75 min on the M1 Pro). Not committed (run directory). An earlier run on the build withdrawn before publication (`f3984f22dc730a4d`) gave identical answers on all but the 4 test records whose counterfactual names changed; its numbers are not comparable (`compare` refuses them).
  - `with_context` (200 records, gold context): answer_correct 0.53, refused 0.44, refusal_correct 0.63, citation recall 0.54, precision 0.97, invalid citations 0.03 per answer. By source: worlds (80) correct 0.70, refused 0.21 (the 14 `missing` and the refusals expected there included); MuSiQue dev plain (60) 0.32 / 0.62; counterfactual (60) 0.38 / 0.57. In all 71 MuSiQue refusals every answer key is in the gold context: the unmodified model refuses when the answer needs a multi-step inference or reading a table, not for lack of context.
  - `planned` (188 traces): answer_correct 0.45, refusal_correct 0.52, first action right 0.95, valid plans 1.0, repeated or invalid queries 0.41 per record, found expected ids 0.83, context recall 0.83, citation precision 0.90, rounds vs trace −1.0 (it stops early). Per pattern: `known` (14) answer 1.0 but first action right only 0.36 (it queries although the context answers); `chain` (16) 0.88; `compare` (12) 1.0; `conflict` (12) 0.83; `missing` (14) refusal right 0.93, query errors 0.36; `decomposed` (120, MuSiQue dev) answer 0.24, refused 0.73, query errors 0.60, found expected 0.77.
  - Reading: the weak points are the MuSiQue questions (early refusal, repeated searches), early answers on `known`, and no-repeat on `missing`; this is what the release's traces train. Fine-tuned models are compared with the control export first ([`docs/FINETUNE.md`](docs/FINETUNE.md)), then with the reference baseline on the release they were trained on: since 2026-12-12 `agentic-1k-v3` (below). `answer_correct` is answer-key containment.
- **v3 baseline (2026-12-12):** the same model and settings on the `agentic-1k-v3` test split (`e7e3ae1ef2c8bd46`), `configs/agentic-1k-v3-planning-eval.toml`; run `runs/eval/20261212T112051Z-agentic-1k-v3-planning-eval` (clean tree at `a2402d9`, 72 min on the M1 Pro). Not committed. Not comparable with the v2 numbers (other records).
  - `with_context` (200): answer_correct 0.60, refused 0.38, refusal_correct 0.67, citation recall 0.63, precision 0.99, invalid citations 0.01 per answer. By source: worlds (70) 0.85 / refused 0.16; KQA Pro val (40) 0.93 / 0.05; MuSiQue dev plain (45) 0.24 / 0.73; counterfactual (45) 0.33 / 0.64.
  - `planned` (193 traces): answer_correct 0.53, refusal_correct 0.58, first action right 0.96, valid plans 0.99, repeated or invalid queries 0.35 per record, found expected ids 0.82, context recall 0.83, citation precision 0.92, rounds vs trace −0.89. By source: worlds (63) answer 0.91, query errors 0.10, found 0.95; KQA Pro (40) 0.68, query errors 0.0, found 0.76 (`chain` 12: 0.92, `compare` 8: 0.75, `inverse` 20: 0.50); MuSiQue plain (45) 0.24, counterfactual (45) 0.22, refused 0.76, query errors 0.58–0.78. World patterns: `chain`, `compare`, `lookup`, `procedure` 1.0; `known` 1.0 but first action right 0.33; `inverse` 0.71; `conflict` 0.67; `missing` refusal right 1.0, query errors 0.56.
  - Reading: KQA Pro questions are easy with the gold context (0.93) but hard to plan: 9 of the 13 KQA Pro misses are refusals after stopping early (`about` towards an entity, `relation: object`, is the step the model skips), the same early stop as on MuSiQue. The new world patterns `lookup` and `procedure` are already solved by the unmodified model; `inverse` is not.
- **Scoring fix (2026-12-11):** `with_context` scored citations of `query_trace` records against their first context, while the prompt shows the gold context (first context + every expected item), so every citation of a found fact counted as invalid. `score_answer` now uses `record.gold_context()`; other metrics and other modes were unaffected (checked by rescoring the recorded answers).
- **Retrieved-context baseline (2026-12-09):** see *Graph engine* below (answer_correct 1.0, citation recall 0.95 on the same test split).
- **Fine-tuning pipeline (2026-12-10):** `sft` → `train` → `export` → `evaluate` → `compare` ([`docs/FINETUNE.md`](docs/FINETUNE.md)). Verified: SFT export of `agentic-1k-v2` (the withdrawn build gave the same counts; train 2,795 steps / 2.57M tokens, validation 401 / 0.35M, longest 3,400 tokens, none left out) and, on 2026-12-12, of `agentic-1k-v3` (train 2,715 / 2.27M, validation 390 / 0.31M, longest 3,161, none left out, base tokenizer parity on all 24 samples); 407 replayed prompts render byte-identically with the GGUF and the base templates; base tokenizer parity on all 24 samples; the LoRA regex on the real checkpoint's module names (meta device: 200 modules, 40.1M parameters at r 16, every checkpoint tensor but the 15 `mtp.*` ones is a model parameter); training, `--check`, adapter saving and merging on a tiny random model of the same architecture; GGUF verification against the reference file; the whole chain on a tiny Qwen3.5 with the real tokenizer and template (sft → train → fine-tuned and control exports → llama.cpp `62e9a6c` conversion and Q4_K_M → verification → load and generate with `GGUFModel`). Found by that run and fixed: the current converter adds an empty multi-token-prediction block unless `--no-mtp` (the merged model has no `mtp.*` tensors; the reference GGUF has 32 blocks), and the reference Q4_K_M was quantized with an importance matrix (`quantize.imatrix.*` keys) while ours is not — hence the control export, the quantization-matched comparison. Not verified: a full-size training run or export, ROCm, any trained-model result.
- **Planned:** LLM-as-judge metrics; the first training run on a GPU machine and its comparison ([`ROADMAP.md`](ROADMAP.md) phase 2). Owner: `ragdoll.finetune`.

### Graph engine — Shipped (toy scale)

- **Behavior:** the engine graph (KG file + ingested documents) is loaded into a memory or cheetah store; questions are answered by hybrid lexical + graph retrieval into a token-budgeted context rendered by the shared serializer, then by the model, with citations checked against the context.
- **Flow and owners:** see *Architecture* (engine flow) and the [`src/ragdoll/engine/`](src/ragdoll/engine) section; configs [`toy-engine.toml`](configs/toy-engine.toml), [`toy-retrieval.toml`](configs/toy-retrieval.toml).
- **Verified (2026-12-09), toy dataset `d46dda3a741f4865` test split (10 answerable records; 7 unanswerable skipped), engine graph `toy-brennmoor` `1+documents.54c675b9` (5 sources, 8 entities, 22 facts, 3 procedures, 8 chunks), default `[retrieval]`:** retrieval only (`retrieval_eval`), memory and cheetah stores — recall 1.0, MRR 1.0, ~307 (memory) / ~383 (cheetah) estimated context tokens. With `top_k = 3` over all splits, multi-hop is the weak case (memory: train recall 0.94; cheetah: train 0.89, test 0.75). Reference GGUF on retrieved context (`finetune.evaluate configs/toy-retrieval.toml`, greedy, thinking off), both stores — answer_correct 1.0, invalid citations 0, citation precision 1.0, citation recall 0.95 (multi-hop 0.75: the model cites one hop of two), step order 1.0. `pytest --run-cheetah` passes against cheetah `85265a8`; `pytest --run-model tests/engine/test_answer.py` passes. A plumbing check on template data, not a quality claim.
- **Planned:** embedding similarity, path and step-condition queries, entity/fact extraction during ingestion ([`ROADMAP.md`](ROADMAP.md) phase 3).

### Request interface and model query planning — Shipped (toy scale)

- **Behavior:** a user asks through the one-shot CLI (`ragdoll.engine.answer`), the interactive CLI (`ragdoll.engine.chat`) or the local JSON HTTP API (`ragdoll.engine.serve`) and gets the answer with its citations resolved to graph sources (title, licence, URI), served entirely locally (llama-cpp-python in process, memory or local cheetah store). With `[planning] max_rounds` > 0 the model first decides, in bounded rounds, whether to run more graph queries. Chat and HTTP sessions log every request (`requests.jsonl`: answer, sources, timings, prompt sizes, query trace, planning rounds).
- **Flow and owners:** see *Architecture* (engine flow); [`planning.py`](src/ragdoll/planning.py), [`engine/planner.py`](src/ragdoll/engine/planner.py), [`engine/service.py`](src/ragdoll/engine/service.py), [`engine/chat.py`](src/ragdoll/engine/chat.py), [`engine/serve.py`](src/ragdoll/engine/serve.py); configs [`toy-engine.toml`](configs/toy-engine.toml), [`toy-planning.toml`](configs/toy-planning.toml).
- **Verified (2026-12-09), reference GGUF (`3885219b`, greedy, thinking off), memory store, toy dataset `d46dda3a741f4865` test split (10 answerable records), engine graph `1+documents.54c675b9`, `top_k = 3`:** without planning — answer_correct 0.78 (multi-hop 0/2, both refused), context_recall 0.9 (multi-hop 0.5); with 2 planning rounds (`configs/toy-planning.toml`) — answer_correct 1.0, context_recall 1.0, citation recall 0.95, invalid citations 0; 8 questions needed one round (the model answered at once), 2 needed two (one `about` query on the unnamed middle entity). The unmodified model emitted valid plans throughout and followed a three-hop chain in a manual probe. `serve` answered `/health`, `/v1/answer` and `/v1/query` over HTTP and stopped cleanly on SIGTERM; `chat` answered piped questions with sources and trace. A plumbing check on template data (2 multi-hop records), not a quality claim.
- **Tests and gaps:** [`tests/test_planning.py`](tests/test_planning.py), [`tests/engine/test_planner.py`](tests/engine/test_planner.py) (one model test), `test_service.py`, `test_chat.py`, `test_serve.py`. No conversation memory, no streaming, no TLS (bearer-token authentication with `[serve] token_env`), one request at a time; planning is not measured with the cheetah store or by `retrieval_eval` (which loads no model).

### The untrained model can repeat a query instead of following the next hop

- **Symptom:** a three-hop question ("country of the headquarters city of the maker of X") over the full `top_k = 8` context is answered "The context does not contain the answer."; the request log shows round 2 repeating round 1's `about` query (`already run`) instead of asking `about` the city, and planning stops because the round found nothing new.
- **Cause and invariant:** the reference model is not trained on query traces; with a longer context it sometimes re-asks a satisfied query. The planner deliberately stops after a round without new items (a greedy model would repeat the same reply).
- **Safe pattern:** read `retrieval.rounds` in the request log (or `--json` / `"trace": true`) before blaming retrieval; the fix is query-trace training data (ROADMAP phase 1), not prompt tweaks tuned on evaluation questions (bump `PLANNING_FORMAT_VERSION` for any prompt change).
- **Status:** known model limitation.

### cheetah indexes a bounded number of terms per node

- **Symptom:** a chunk is not found by words from its second half when the store is cheetah, but is with the memory store.
- **Cause and invariant:** cheetah's term index keeps about 12 id/label tokens, 20 property tokens (ragdoll writes the node's terms into the `terms` property) and 20 reference tokens per node; ragdoll also stores the node text as a reference. Terms past those caps are not searchable through `GRAPH_RECALL`.
- **Safe pattern:** keep ingested chunks short (`[engine] chunk_words`, default 60); compare both stores (`--run-cheetah`) after changing indexing. Configurable caps are a candidate cheetah feature ([`ROADMAP.md`](ROADMAP.md)).
- **Status:** known limitation of the cheetah backend.

### Dropping traces that do not replay biases imported data

- **Symptom:** a curated MuSiQue dataset has proportionally fewer 3- and 4-hop questions than the source.
- **Cause and invariant:** a `decomposed` trace replays only if each sub-question, used as a BM25 `search` with the planner's `query_limit` (5), ranks its support paragraph in the top results. The longer the chain the likelier one hop misses; render leaves such traces out of the conversations and writes `drop` patches for them, so applying `drops.jsonl` removes mostly hard examples. Raising `query_limit` for the dataset alone would break training/inference parity.
- **Safe pattern:** read `replay.json` per hop count before training; prefer `edit` patches that rewrite the missing query (an agent or teacher task, see [`docs/DATASETS.md`](docs/DATASETS.md)) over applying the drops, and report the distribution next to any result.
- **Status:** known gap.

### Import `limit` and sorted source files

- **Symptom (fixed):** `limit = 5000` on MuSiQue gave only 2-hop questions: the train file is sorted by question type.
- **Safe pattern:** importers sample by id hash (`importers.pick`), never the first lines; check a new import's distribution against the source before using it.
- **Status:** fixed regression risk.

### Unanswerable records under real retrieval

- **Symptom:** retrieval "fails" unanswerable records, or the model answers them correctly from retrieved context and is scored as not refusing.
- **Cause and invariant:** an `unanswerable` record withholds its fact from the record's own context, but the fact is still in the graph, so real retrieval finds it. `retrieved` mode and `retrieval_eval` skip these records and report how many.
- **Safe pattern:** compare refusal behaviour only in `with_context` mode until the dataset generates retrieval-aware unanswerable questions (Planned).
- **Status:** known gap in the dataset generator.

### Two runs in the same second

- **Symptom:** `FileExistsError` from `create_run_dir` when a script starts two runs with the same config name within one second.
- **Cause and invariant:** run directories are named to the second and are never reused or overwritten (by design).
- **Safe pattern:** use distinct `name`s for runs started together, or wait a second between them.
- **Status:** deliberate behaviour.

### Qwen3.5-9B is not a plain causal-LM checkpoint

- **Symptom / wrong assumption:** treating it like Qwen2/Qwen3 text models — `AutoModelForCausalLM` load errors, missing keys, or unexpected vision inputs.
- **Cause and invariant:** the base `config.json` declares `Qwen3_5ForConditionalGeneration`, `model_type: "qwen3_5"`, an image-text-to-text pipeline, and a hybrid stack (3 linear-attention layers per full-attention layer, 32 layers). Text weights live under `model.language_model.*`. It was written by transformers `4.57.0.dev0`; transformers 5.27.0 has `Qwen3_5ForConditionalGeneration` and builds it from the real `config.json` (verified on the meta device; the `ml` extra pins `>=5.27`). transformers does not load the checkpoint's 15 `mtp.*` (multi-token prediction) tensors, so merged models have none — like the reference GGUF (32 blocks). Without `flash-linear-attention` and `causal-conv1d`, the 24 gated-delta-net layers run on reference PyTorch kernels (correct, much slower, a warning on load). The GGUF repo ships vision projectors (`mmproj-*.gguf`) separately; the setup script does not download them because ragdoll is text-only.
- **Risk area:** `ragdoll.finetune.train.load_base`, `export.merge`; extras in [`pyproject.toml`](pyproject.toml).
- **Safe pattern / regression check:** load with the class named in the checkpoint's `architectures` (as `load_base` does), never `AutoModelForCausalLM`; `tests/finetune/test_train.py` trains and merges a tiny random model of this class; record the working library versions here.
- **Status:** deliberate limitation of the reference model.

### Qwen3.5 thinking mode is off by default and verbose under greedy decoding

- **Symptom / wrong assumption:** expecting Qwen3 behaviour (thinking on unless disabled); or a thinking-mode request that hits `max_tokens` with an empty answer.
- **Cause and invariant:** the GGUF's chat template opens a reasoning block (`<think>\n`) only when `enable_thinking` is exactly `true`; otherwise the generation prompt ends with an empty `<think>\n\n</think>\n\n` block. With greedy decoding (temperature 0) the reasoning runs past 1,000 tokens on a two-sentence question, re-checking its draft answer. The template also renders tool calls as `<tool_call><function=NAME><parameter=ARG>…` XML, not JSON — relevant to query-generation traces.
- **Risk area:** evaluation harness and engine (token budgets, latency), dataset format for reasoning traces.
- **Safe pattern / regression check:** keep `enable_thinking = false` unless a run needs reasoning; when it does, budget thousands of tokens and evaluate the sampling settings explicitly. `test_reference_chat_template_thinking_switch` pins both prompt endings.
- **Status:** model behaviour; thinking-mode policy is an open decision in [`ROADMAP.md`](ROADMAP.md).

### GGUF chat template vs. the base model's template

- **Symptom / wrong assumption:** assuming the prompt the GGUF backend renders is byte-identical to what `transformers` `apply_chat_template` produces for the BF16 base.
- **Cause and invariant:** the template comes from the GGUF metadata written by a third-party repack (Unsloth), which patches the upstream template (7,816 vs 7,756 characters): tool-call arguments are iterated differently and the thinking switch tests `enable_thinking is true` instead of `is false`. Compared on 2026-12-10: 407 replayed prompts of 100 `agentic-1k` records render byte-identically with both (thinking off, no tools), and the base model's Hugging Face tokenizer gives the llama.cpp ids on all parity samples.
- **Safe pattern / regression check:** the GGUF template is the single source of truth: training uses ids rendered with it (`ragdoll.finetune.sft`), the export writes it into the merged model, and `export` verifies the result. Never render training prompts with `apply_chat_template`. A different reference model or GGUF repack needs the comparison again (`train` checks token parity on every run; the template comparison is manual).
- **Status:** verified for ragdoll's use (thinking off, no tool calls).

### Small KGs and split coverage

- **Symptom:** a task type is missing from the test split (e.g. no `procedure` records), so its metrics are empty.
- **Cause and invariant:** splits are assigned per leakage group by hash, deliberately not stratified, so a group's split never changes when the KG grows. With few groups of a kind (the toy KG has 3 procedures) some splits get none.
- **Safe pattern / regression check:** read the `split_coverage` warnings in `validation.json`; for tiny example KGs pick a seed that covers every split (the toy config uses seed 6, checked by `test_build_toy_dataset`); real KGs need enough groups per kind.
- **Status:** deliberate trade-off.

### Template data is not a quality signal

- **Symptom:** high with-context scores on the toy dataset taken as evidence that the model is good at RAG.
- **Cause and invariant:** template questions are single-sentence lookups over at most a handful of context lines, and `answer_correct` is answer-key containment. They test the pipeline and give a floor, not a measure of real retrieval QA.
- **Safe pattern:** report toy numbers as plumbing checks; claims need a real domain dataset, teacher-LLM paraphrases and judged metrics (Planned).
- **Status:** known limitation.

### Memory budget on the development machine

- **Symptom / wrong assumption:** expecting to fine-tune or even load the BF16 base locally.
- **Cause and invariant:** the current development machine is Apple Silicon (M1 Pro, arm64) with 16 GB unified memory (Metal reports ~12.7 GB usable by the GPU); BF16 weights alone are ~19.3 GB. Local work uses the 5.7 GB Q4_K_M GGUF, which fits with a 4–8 K context; two loaded copies do not leave room for anything else, so tests keep one model alive at a time. Fine-tuning therefore runs on a separate GPU machine (decision 2026-12-10 in [`ROADMAP.md`](ROADMAP.md): ROCm/CUDA, BF16 LoRA, ≥ 24 GB GPU memory; [`docs/FINETUNE.md`](docs/FINETUNE.md)); this machine runs the SFT export (vocab only), evaluation and the tiny-model tests.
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
- **Findings (2026-12-09):** the `gguf` extra builds and runs on 3.14 (llama-cpp-python 0.3.38). The `ml` extra installs on 3.14 (2026-12-10: torch 2.15.0 `cp314` macOS arm64, transformers 5.27.0, peft 0.22.0, accelerate 1.16.0) and runs the tiny-model training tests; it has not loaded the full base model (16 GB machine). If a GPU machine lacks 3.14 wheels (ROCm torch), use 3.12 (`--python python3.12`).
- **Status:** `gguf` verified on 3.14; `ml` verified on 3.14 for the tiny model only.

## Interface Ownership Map

- Shell: `scripts/setup_env.sh [options]` → [`scripts/setup_env.sh`](scripts/setup_env.sh).
- CLI (every command that takes a CONFIG also takes `--set KEY=VALUE`, repeatable): `python -m ragdoll.smoke [CONFIG] [--verbose]` → [`src/ragdoll/smoke.py`](src/ragdoll/smoke.py); `python -m ragdoll.dataset.build CONFIG` → [`src/ragdoll/dataset/build.py`](src/ragdoll/dataset/build.py); `python -m ragdoll.dataset.curate CONFIG` → [`src/ragdoll/dataset/curate.py`](src/ragdoll/dataset/curate.py); `python -m ragdoll.dataset.worklist DATASET_DIR [...]` → [`src/ragdoll/dataset/worklist.py`](src/ragdoll/dataset/worklist.py); `python -m ragdoll.dataset.requests LOG... [--out] [--reason] [--limit]` → [`src/ragdoll/dataset/requests.py`](src/ragdoll/dataset/requests.py); `python -m ragdoll.dataset.teacher CONFIG` → [`src/ragdoll/dataset/teacher.py`](src/ragdoll/dataset/teacher.py); `python -m ragdoll.dataset.release DATASET_DIR --replay REPLAY_JSON --out DIR` → [`src/ragdoll/dataset/release.py`](src/ragdoll/dataset/release.py); `python -m ragdoll.finetune.traces CONFIG` → [`src/ragdoll/finetune/traces.py`](src/ragdoll/finetune/traces.py); `python -m ragdoll.finetune.evaluate CONFIG [--verbose]` → [`src/ragdoll/finetune/evaluate.py`](src/ragdoll/finetune/evaluate.py); `python -m ragdoll.finetune.sft CONFIG` → [`src/ragdoll/finetune/sft.py`](src/ragdoll/finetune/sft.py); `python -m ragdoll.finetune.train CONFIG [--check]` → [`src/ragdoll/finetune/train.py`](src/ragdoll/finetune/train.py); `python -m ragdoll.finetune.export CONFIG` → [`src/ragdoll/finetune/export.py`](src/ragdoll/finetune/export.py); `python -m ragdoll.finetune.compare BASELINE CANDIDATE [--json OUT] [--gate] [--tolerance X]` → [`src/ragdoll/finetune/compare.py`](src/ragdoll/finetune/compare.py); `python -m ragdoll.engine.ingest CONFIG` → [`src/ragdoll/engine/ingest.py`](src/ragdoll/engine/ingest.py); `python -m ragdoll.engine.answer CONFIG QUESTION [--json] [--verbose]` → [`src/ragdoll/engine/answer.py`](src/ragdoll/engine/answer.py); `python -m ragdoll.engine.chat CONFIG [--trace] [--verbose]` → [`src/ragdoll/engine/chat.py`](src/ragdoll/engine/chat.py); `python -m ragdoll.engine.serve CONFIG [--host] [--port] [--verbose]` → [`src/ragdoll/engine/serve.py`](src/ragdoll/engine/serve.py); `python -m ragdoll.engine.retrieval_eval CONFIG [--grid retrieval.KEY=V1,V2]` → [`src/ragdoll/engine/retrieval_eval.py`](src/ragdoll/engine/retrieval_eval.py).
- Library: `ragdoll.paths.reference_gguf_path`, `reference_model_dir`, `runs_dir`, `cheetah_server_path` → [`src/ragdoll/paths.py`](src/ragdoll/paths.py); `ragdoll.engine.store.GraphStore`, `ragdoll.engine.session.open_store`, `ragdoll.engine.query` (JSON queries), `ragdoll.engine.retrieval.Retriever`, `ragdoll.engine.planner.Planner`, `ragdoll.engine.answer.Engine`, `ragdoll.engine.service.open_service` / `EngineService` → [`src/ragdoll/engine/`](src/ragdoll/engine); `ragdoll.planning.build_planning_messages`, `parse_plan` → [`src/ragdoll/planning.py`](src/ragdoll/planning.py); `ragdoll.config.load_run_config`, `RunConfig`, `InferenceConfig` → [`src/ragdoll/config.py`](src/ragdoll/config.py); `ragdoll.runs.create_run_dir` → [`src/ragdoll/runs.py`](src/ragdoll/runs.py); `ragdoll.backends.gguf.GGUFModel` → [`src/ragdoll/backends/gguf.py`](src/ragdoll/backends/gguf.py).
- File formats: run config TOML (`schema_version = 1`) → [`config.py`](src/ragdoll/config.py); `run.json` (`record_version = 1`) → [`runs.py`](src/ragdoll/runs.py); KG JSON (`format_version = 1`) → [`knowledge.py`](src/ragdoll/knowledge.py); context text (`CONTEXT_FORMAT_VERSION = 1`) and prompts (`PROMPT_FORMAT_VERSION = 1`) → [`context.py`](src/ragdoll/context.py); planning prompt and plan replies (`PLANNING_FORMAT_VERSION = 1`) → [`planning.py`](src/ragdoll/planning.py); `requests.jsonl` → [`engine/service.py`](src/ragdoll/engine/service.py); records JSONL (`schema_version = 2`) and patch files (`format = 1`) → [`records.py`](src/ragdoll/records.py), [`dataset/curate.py`](src/ragdoll/dataset/curate.py); `conversations-<split>.jsonl`, `replay.json`, `repairs.jsonl`, `drops.jsonl` → [`finetune/traces.py`](src/ragdoll/finetune/traces.py); `patches.json` → [`dataset/curate.py`](src/ragdoll/dataset/curate.py); teacher `patches.jsonl`, `results.jsonl`, `teacher.json` → [`dataset/teacher.py`](src/ragdoll/dataset/teacher.py); `release.json` (`release_version = 1`) → [`dataset/release.py`](src/ragdoll/dataset/release.py); worklist JSONL → [`dataset/worklist.py`](src/ragdoll/dataset/worklist.py); request worklist JSONL → [`dataset/requests.py`](src/ragdoll/dataset/requests.py); `manifest.json` (`manifest_version = 1`) → [`dataset/manifest.py`](src/ragdoll/dataset/manifest.py); `validation.json` → [`dataset/validate.py`](src/ragdoll/dataset/validate.py); `predictions.jsonl`, `metrics.json` → [`finetune/evaluate.py`](src/ragdoll/finetune/evaluate.py); `sft-<split>.jsonl`, `sft.json` (`SFT_VERSION = 1`), `chat_template.jinja` → [`finetune/sft.py`](src/ragdoll/finetune/sft.py); `adapter/`, `train_log.jsonl`, `train.json`, `check.json` → [`finetune/train.py`](src/ragdoll/finetune/train.py); `model.gguf`, `export.json` → [`finetune/export.py`](src/ragdoll/finetune/export.py); `kg.json`, `ingest.json` → [`engine/ingest.py`](src/ragdoll/engine/ingest.py); `retrieval.jsonl`, `retrieval_metrics.json` → [`engine/retrieval_eval.py`](src/ragdoll/engine/retrieval_eval.py); graph query JSON (`op` = `search`/`about`/`neighbors`/`get`/`path`) → [`graph_query.py`](src/ragdoll/graph_query.py); cheetah store layout (labels, props, kv key `ragdoll:kg`) → [`engine/cheetah.py`](src/ragdoll/engine/cheetah.py); `smoke.json` → [`smoke.py`](src/ragdoll/smoke.py). None is a stable public contract yet.
- Environment variables: `RAGDOLL_REFERENCE_GGUF`, `RAGDOLL_REFERENCE_MODEL_DIR`, `RAGDOLL_RUNS_DIR`, `RAGDOLL_CHEETAH_SERVER` → [`src/ragdoll/paths.py`](src/ragdoll/paths.py); the API token's variable is chosen by `[serve] token_env` (e.g. `RAGDOLL_API_TOKEN`) → [`src/ragdoll/config.py`](src/ragdoll/config.py).
- pytest: `--run-model` / `--run-cheetah` options, `model` / `cheetah` markers, `reference_inference_config` / `cheetah_server` / `toy_engine_config` / `citing_chat` fixtures → [`tests/conftest.py`](tests/conftest.py), [`pyproject.toml`](pyproject.toml).
- CI: [`.github/workflows/ci.yml`](.github/workflows/ci.yml).
- Submodules: [`.gitmodules`](.gitmodules) (`thirds/cheetah`, branch `main`) → `sync_cheetah` in [`scripts/setup_env.sh`](scripts/setup_env.sh).
- HTTP: `GET /health`, `POST /v1/answer`, `POST /v1/query` (JSON; default `127.0.0.1:8765`) → [`src/ragdoll/engine/serve.py`](src/ragdoll/engine/serve.py).
- Training CLIs: `ragdoll.finetune.sft`, `train`, `export`, `compare` (see CLI above); runbook [`docs/FINETUNE.md`](docs/FINETUNE.md).

## Build, Run, Debug, and Release

Prerequisites: macOS or Linux with bash, git, git-lfs (`brew install git-lfs`), Python ≥ 3.11; Go ≥ 1.24 for the cheetah server (optional: without it the memory store still works and cheetah tests skip).

```bash
scripts/setup_env.sh                         # .venv + dev extras + cheetah pull/build/client + Q4_K_M GGUF (~5.7 GB, network)
scripts/setup_env.sh --skip-model            # environment + cheetah pull, no model download
scripts/setup_env.sh --skip-venv             # model only
scripts/setup_env.sh --skip-venv --with-base # also BF16 base for fine-tuning (~19.3 GB)
scripts/setup_env.sh --skip-model --extras dev,gguf  # add llama-cpp-python (compiles llama.cpp, a few minutes)
scripts/setup_env.sh --skip-venv --update    # also fast-forward model clones, fetch missing files
git clone --recurse-submodules <ragdoll url>  # alternative: fetch cheetah together with ragdoll
source .venv/bin/activate
.venv/bin/python -m ragdoll.smoke            # local inference smoke test (needs gguf extra + GGUF), writes runs/smoke/...
.venv/bin/python -m ragdoll.dataset.build configs/toy-dataset.toml   # toy dataset, writes runs/dataset/...
.venv/bin/python -m ragdoll.finetune.evaluate configs/toy-eval.toml  # GGUF baseline on it, writes runs/eval/... (~5 min)
.venv/bin/python -m ragdoll.engine.ingest configs/toy-engine.toml    # engine graph (KG + docs), writes runs/engine/...
.venv/bin/python -m ragdoll.dataset.build configs/worlds-dataset.toml  # query-trace dataset over fictional worlds (~3 s)
.venv/bin/python -m ragdoll.finetune.traces configs/worlds-render.toml # replay traces -> training conversations, runs/finetune/...
.venv/bin/python -m ragdoll.dataset.worklist runs/dataset/<UTC>-worlds-dataset --limit 20   # records needing work
.venv/bin/python -m ragdoll.dataset.curate configs/worlds-curate.toml  # apply patch files -> new dataset version
.venv/bin/python -m ragdoll.engine.retrieval_eval configs/toy-retrieval.toml  # retrieval metrics, no model
.venv/bin/python -m ragdoll.engine.retrieval_eval configs/toy-retrieval.toml --set eval.split=validation --grid retrieval.top_k=3,5,8 --grid retrieval.hops=0,1,2  # sweep, best first
.venv/bin/python -m ragdoll.finetune.evaluate configs/toy-retrieval.toml      # GGUF on retrieved context (~1 min)
.venv/bin/python -m ragdoll.engine.answer configs/toy-engine.toml "What happens if Pump P2 trips?"
.venv/bin/python -m ragdoll.finetune.evaluate configs/toy-planning.toml       # planning vs a small context (~1 min)
.venv/bin/python -m ragdoll.finetune.evaluate configs/worlds-planning-eval.toml --set eval.limit=10 --set name=worlds-quick  # any config value from the command line
.venv/bin/python -m ragdoll.finetune.evaluate configs/worlds-planning-eval.toml  # model plans on trace graphs (~65 min)
.venv/bin/python -m ragdoll.finetune.sft configs/agentic-1k-sft.toml   # token ids for training (~1 min, vocab only)
# GPU machine (docs/FINETUNE.md): scripts/setup_env.sh --extras dev,ml,gguf --torch-index <ROCm index> --with-base --with-llama-cpp
.venv/bin/python -m ragdoll.finetune.train configs/agentic-1k-train.toml --check   # memory/time check
.venv/bin/python -m ragdoll.finetune.train configs/agentic-1k-train.toml           # LoRA training
.venv/bin/python -m ragdoll.finetune.export configs/agentic-1k-export.toml         # merge, GGUF, Q4_K_M, verify
.venv/bin/python -m ragdoll.finetune.export configs/agentic-1k-control-export.toml # same export of the unmodified base
.venv/bin/python -m ragdoll.finetune.evaluate configs/agentic-1k-control-eval.toml
.venv/bin/python -m ragdoll.finetune.evaluate configs/agentic-1k-finetuned-eval.toml
.venv/bin/python -m ragdoll.finetune.compare runs/eval/<baseline> runs/eval/<finetuned>
.venv/bin/python -m ragdoll.engine.chat configs/toy-engine.toml      # interactive; :trace, :quit; writes runs/engine/...
.venv/bin/python -m ragdoll.engine.serve configs/toy-engine.toml     # JSON API on 127.0.0.1:8765 until Ctrl-C
curl -s localhost:8765/v1/answer -H 'Content-Type: application/json' -d '{"question": "What happens if Pump P2 trips?", "trace": true}'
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

cheetah checks (local only; start private servers, ~10 s, need the built binary and `cheetah_db`):

```bash
.venv/bin/pytest -q --run-cheetah
```

To use the cheetah store in a config, set `[engine] store = "cheetah"`; without `cheetah_port` each command starts and stops its own server (data under the run directory, or a temporary one).

Debugging an engine answer: rerun with `--json` (answer CLI), `:trace` (chat) or `"trace": true` (HTTP), or read the request's line in `runs/engine/<UTC>-<name>/requests.jsonl`: `retrieval.trace` lists every graph query, `retrieval.ranked` the scores, `retrieval.rounds` each planning reply, plan, errors and new items. Debugging the model clone: `git -C thirds/Qwen3.5-9B-GGUF lfs ls-files` (`*` = downloaded, `-` = pointer only) and `git -C thirds/Qwen3.5-9B-GGUF rev-parse HEAD` for the commit to record. Inference problems: rerun the smoke CLI with `--verbose` (llama.cpp load and Metal logs) and read `runs/smoke/<latest>/smoke.json` (full prompts and raw outputs). Inside `thirds/cheetah/`, use cheetah's own commands from its `AGENTS.md`. Packaging and release: none yet. CI: see [`.github/workflows/ci.yml`](.github/workflows/ci.yml).

## Test Ownership Map

- Path constants, defaults, overrides, script/Python consistency → [`tests/test_paths.py`](tests/test_paths.py).
- Run config format and validation, `configs/*.toml` → [`tests/test_config.py`](tests/test_config.py).
- Run directories and `run.json` provenance → [`tests/test_runs.py`](tests/test_runs.py).
- GGUF backend (offline parts; model tests with `--run-model`) → [`tests/backends/test_gguf.py`](tests/backends/test_gguf.py).
- Smoke CLI → [`tests/test_smoke.py`](tests/test_smoke.py).
- KG model and file format → [`tests/test_knowledge.py`](tests/test_knowledge.py).
- Context serializer and prompts (golden) → [`tests/test_context.py`](tests/test_context.py).
- Record schema and JSONL → [`tests/test_records.py`](tests/test_records.py).
- Dataset generation, validation, manifest, build CLI, worlds, importers, curation, worklist → [`tests/dataset/`](tests/dataset).
- Shared graph query schema and reference results → [`tests/test_graph_query.py`](tests/test_graph_query.py).
- Trace replay, repair and rendering → [`tests/finetune/test_traces.py`](tests/finetune/test_traces.py).
- Metrics and evaluation harness (all modes) → [`tests/finetune/`](tests/finetune).
- SFT export, LoRA training and merge (tiny random model), GGUF verification, run comparison → `tests/finetune/test_sft.py`, `test_train.py`, `test_export.py`, `test_compare.py`.
- Dataset-directory reading → [`tests/test_dataset_files.py`](tests/test_dataset_files.py).
- Planning prompt (golden) and plan parsing → [`tests/test_planning.py`](tests/test_planning.py).
- Engine: indexed text, stores, queries, retrieval, ingestion, sessions, planning, answering, service, chat CLI, HTTP API, retrieval evaluation → [`tests/engine/`](tests/engine); cheetah backend parity → `cheetah`-marked tests in [`tests/engine/test_cheetah.py`](tests/engine/test_cheetah.py).
- Dependency direction and lazy heavy imports → [`tests/test_architecture.py`](tests/test_architecture.py).
- Model- and cheetah-test gating and fixtures → [`tests/conftest.py`](tests/conftest.py).
- Setup script runtime behaviour (downloads, cheetah submodule init/update, server build, client install) → no automated test (manual verification only).
- cheetah itself → its own tests in `thirds/cheetah/` (see its `AGENTS.md`).
- llama.cpp conversion, quantization and verification of fine-tuned and control exports → the `model` test in `tests/finetune/test_export.py` (tiny model, real tokenizer; skips without the base model's tokenizer files or a built llama.cpp; ~80 s). Full-size training and ROCm → no automated test (manual, [`docs/FINETUNE.md`](docs/FINETUNE.md)).

## Data, Security, Privacy, and Compatibility Boundaries

- **Canonical vs derived:** source datasets/documents, KG files and the KG schema are canonical ([`examples/toy-kg.json`](examples/toy-kg.json) is hand-written fictional data under the repository licence); generated datasets, adapters, merged/quantized models, eval reports and graph databases are derived and reproducible from recorded inputs. Model files in `thirds/` are third-party and never edited in place.
- **Licences:** `Qwen/Qwen3.5-9B` and `unsloth/Qwen3.5-9B-GGUF` are Apache-2.0 (per their Hugging Face model cards); cheetah is MIT. Every imported dataset and teacher LLM MUST have its licence and terms of use recorded, including whether its outputs may be used to train other models; do not use a source whose terms forbid it.
- **Imported datasets:** downloaded by the user into `thirds/datasets/` (ignored); each importer records the source URL and licence, and every imported record carries it in provenance. MuSiQue records are CC BY-SA 4.0: MuSiQue is CC BY 4.0, but its paragraphs are Wikipedia text (CC BY-SA), which a collection licence cannot relicense. Attribution: `provenance.source` (the MuSiQue example) and each source's `uri` (the Wikipedia article). Whether models trained on CC BY-SA records inherit share-alike terms is open ([`ROADMAP.md`](ROADMAP.md)); no weights are committed. Counterfactual records keep the original names in `provenance.params.substitutions`. KQA Pro records are CC BY-SA 4.0 (the authors' README); its knowledge base is derived from Wikidata, and each source links to the Wikidata item.
- **Secrets:** Hugging Face tokens and teacher-LLM API keys come from environment variables or untracked `.env` files (already ignored); never commit them or write them to generated datasets or logs.
- **Personal data:** do not ingest personal data into datasets or the KG without an explicit decision recorded in [`ROADMAP.md`](ROADMAP.md).
- **Compatibility:** no public API or file format is promised yet. Run configs (`schema_version`) and `run.json` (`record_version`) carry versions so later readers can detect old files. The dataset record schema and graph-context prompt format will become versioned contracts once introduced (Planned).
- **Run outputs:** `smoke.json` and future reports store full prompts and outputs; never put secrets or personal data in prompts that a run records.
- **HTTP API and request logs:** the API binds loopback unless `[serve] allow_remote = true` and `[serve] token_env` are set; without a token anyone who can reach the port can ask questions and run read-only graph queries. The token comes only from the environment variable `token_env` names (e.g. `RAGDOLL_API_TOKEN`); there is no TLS, so beyond one machine run it behind a TLS proxy. `requests.jsonl` stores every question and answer in the run directory: questions typed by users can contain personal data, so treat request logs like other run outputs (never committed) and do not share them without checking.
- **Ingested documents:** every document gets the licence given in `[engine] document_licence`; ingest only documents whose licence allows it, and no personal data (same rule as the KG). cheetah data written by a private server lives in the run directory (`runs/…/cheetah/`, ignored) or a temporary directory.

## Current Status and Known Gaps

### Shipped

- Package layout under `src/ragdoll/` with three subpackages and `ragdoll.paths`.
- `scripts/setup_env.sh`: virtualenv setup, cheetah submodule init (and `--update` fast-forward), and Q4_K_M GGUF / optional BF16 base download into `thirds/`. Verified download: `Qwen3.5-9B-Q4_K_M.gguf` (5,680,522,464 bytes, SHA-256 `03b74727…b7e8`) from `unsloth/Qwen3.5-9B-GGUF` commit `3885219b6810b007914f3a7950a8d1b469d598a5`.
  The GGUF was re-downloaded on 2026-12-09 from the same commit with the same size.
- Offline tests for path and setup-script consistency, run config, run records and the GGUF backend; gated model tests.
- Strict TOML run configuration (`ragdoll.config`) and run directories with `run.json` provenance (`ragdoll.runs`).
- Local GGUF inference (`ragdoll.backends.gguf`) verified on the reference model; smoke CLI `python -m ragdoll.smoke`; `gguf` extra pinned to `>=0.3.38,<0.4`.
- KG model and JSON format (`ragdoll.knowledge`), shared context serializer and prompts (`ragdoll.context`), record schema (`ragdoll.records`).
- Query-trace datasets: fictional worlds, MuSiQue importer (plain and counterfactual), KQA Pro importer (chain, inverse, comparison, relation, count and verify programs), trace replay through the engine planner into training conversations with repair patches, worklists, patch-based curation with lineage (`ragdoll.dataset.worlds`, `importers`, `curate`, `worklist`, `ragdoll.finetune.traces`); shared query schema `ragdoll.graph_query`.
- Dataset release `datasets/agentic-1k-v2` (1,000 records, version `50bc0e086fb98a16`; MuSiQue records CC BY-SA 4.0): stratified selection (`ragdoll.dataset.select`), checked teacher rewrites (`ragdoll.dataset.teacher`), hand-review patch, published by `ragdoll.dataset.release` with a data card.
- Dataset release `datasets/agentic-1k-v3` (2026-12-12; 1,000 records, version `e7e3ae1ef2c8bd46`; 352 worlds Apache-2.0, 448 MuSiQue and 200 KQA Pro CC BY-SA 4.0): every trace replays (2,715 / 390 / 782 training steps), validation clean; 246 world questions and 374 answers model-written, 10 rewrites reverted on hand review (all KQA Pro rewrites and 60 MuSiQue ones read; 7 of those 60 wrong). Baseline on its test split recorded 2026-12-12; the fine-tuning configs (`agentic-1k-sft`, `-finetuned-eval`, `-control-eval`) read it since then.
- Fine-tuning pipeline (`ragdoll.finetune.sft`, `train`, `export`, `compare`): token-exact SFT export of the release, LoRA training, merge + GGUF export with verification, run comparison; ROCm runbook [`docs/FINETUNE.md`](docs/FINETUNE.md). Verified on a tiny random model and against the real tokenizer, template and module names; not yet run at full size.
- Template dataset builder with validation and manifests (`python -m ragdoll.dataset.build`); evaluation harness with closed-book, with-context and retrieved baselines (`python -m ragdoll.finetune.evaluate`); toy KG, toy documents and configs.
- Engine: memory and cheetah graph stores, document ingestion into sources + chunks, typed budgeted graph queries, hybrid lexical + graph retrieval with token-budgeted assembly, retrieval evaluation CLI.
- Request interface: model query planning in bounded rounds (shared, versioned planning prompt), `EngineService` with a per-request log, answer CLI, interactive chat CLI and local JSON HTTP API, answers with cited sources.
- `scripts/setup_env.sh` builds `thirds/cheetah/cheetah-server` and installs `cheetah_db` (verified with go1.27.1 on macOS arm64); gated cheetah integration tests.
- Dependency rules enforced by tests.

### Experimental / Scaffold

- Model query planning — works with the unmodified reference model on toy data, but the model is not trained on query traces (see pitfall *The untrained model can repeat a query*); `max_rounds` defaults to 0.
- Fine-tuning at full size — the pipeline (including the llama.cpp export) has run only on tiny random models; the first real run (GPU machine) and ROCm are unverified.
- CI workflow — added, not yet run on GitHub.

### Known Gaps

- The base model has not been loaded with weights in transformers (meta-device and tiny-model checks only).
- No real knowledge domain, no teacher-LLM data, no LLM-as-judge; metrics are string-based.
- Trace datasets: MuSiQue's dropped traces (about 18%, mostly 3- and 4-hop) wait for rewritten queries; the KQA Pro importer converts only chain, inverse, comparison, relation, count and verify programs, with `And` (34% of real questions); no release has count or verify questions yet; no BREAK, GrailQA, ProofWriter, AgentSim importers; the planning-trace metric (`planned` mode) has a baseline on worlds only, not on MuSiQue; world questions are templates until paraphrased; replay uses the token estimate, not the model tokenizer.
- No embedding similarity in retrieval; no entity/fact/procedure extraction from documents; no path or step-condition queries.
- Request interface: no conversation memory, no streaming, no TLS (bearer-token authentication only); requests are served one at a time.
- Retrieval numbers come from template questions over a 46-node toy graph; no real-domain retrieval measurement yet.
- `unanswerable` records are skipped under real retrieval (see pitfall).
- No commit-message conventions, no automated test of the setup script.
- cheetah needs Go ≥ 1.24 locally; CI does not build it or run `cheetah` tests.
- No trained model yet: no claim about fine-tuning gains exists.

### Near-Term Priorities

1. Push and confirm the CI workflow passes on GitHub (phase 0).
2. Continue [`docs/DATASETS_NEXT.md`](docs/DATASETS_NEXT.md): more world patterns, the next importer. The Wikipedia licence question is resolved (MuSiQue and KQA Pro records are CC BY-SA 4.0, `agentic-1k-v2`, `agentic-1k-v3`); the licence of weights trained on them is open.
3. Decide the first knowledge domain and its sources, and the teacher LLM (phase 1 open decisions); then add teacher-LLM builders and entity/fact extraction on top of document ingestion, and measure retrieval on that domain.
4. Run [`docs/FINETUNE.md`](docs/FINETUNE.md) on a ROCm/CUDA machine: `train --check`, training, export, evaluation, and record the comparison with the baseline here.

## Task Start and Handoff Checklist

1. Read this file completely and check `git status` (and `git -C thirds/cheetah status` when touching cheetah); preserve unrelated changes and everything under `thirds/` and `.venv/`.
2. Find the owning file section and its tests; confirm its claims against the current code.
3. Check the principles (separation, skills-vs-facts, evaluation, provenance, local-first) and the critical contracts for the area you touch.
4. Keep model identity in `ragdoll.paths` + the setup script only; keep generated data and secrets out of git.
5. Run `pytest`, `ruff check`, `ruff format --check` and `bash -n scripts/setup_env.sh`; report what you did not run.
6. Update this file (file sections, features, interfaces, tests, status) and [`ROADMAP.md`](ROADMAP.md) in the same commit as the change.
