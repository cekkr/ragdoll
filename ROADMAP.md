# ragdoll Roadmap

Planned work, open decisions and phase exit criteria. Nothing here is implemented unless [`AGENTS.md`](AGENTS.md) lists it as *Shipped*. When an item ships, tick it here and update `AGENTS.md` in the same commit.

**Goal:** turn a relatively small LLM (reference: `Qwen/Qwen3.5-9B`, run locally as the `Q4_K_M` GGUF) into a domain-specific RAG model that retrieves complex information and multi-step procedures from a knowledge graph and answers faithfully, with sources, on a single consumer machine.

Status legend: `[x]` done · `[ ]` planned · `[?]` open decision.

## Phase 0 — Foundations

Exit criteria: a fresh clone reaches a working environment and a local smoke-test answer from the quantized reference model with one documented command sequence.

- [x] Package layout: `src/ragdoll/{dataset,finetune,engine}` and shared `ragdoll.paths`.
- [x] `scripts/setup_env.sh`: virtualenv + Q4_K_M GGUF into `thirds/`, optional BF16 base (`--with-base`).
- [x] `AGENTS.md`, `ROADMAP.md`, offline tests for path consistency.
- [x] Run the full GGUF download end to end and record the repo commit used (`unsloth/Qwen3.5-9B-GGUF` @ `3885219b`).
- [x] cheetah added as a git submodule at `thirds/cheetah/` (branch `main`); the setup script initializes it when missing.
- [x] Local GGUF inference smoke test: `ragdoll.backends.gguf.GGUFModel` + `python -m ragdoll.smoke`; `gguf` extra pinned to `llama-cpp-python>=0.3.38,<0.4`; `qwen35` loads on Metal, chat template and thinking switch verified (model tests behind `pytest --run-model`).
- [ ] Confirm the Python version that works for both `gguf` and `ml` extras. 3.14: `gguf` verified; `ml` resolves to cp314 wheels (torch 2.15.0, transformers 5.27.0) but is not installed or exercised — finish when the training approach is chosen.
- [x] Shared configuration format for runs: strict TOML → typed dataclasses (`ragdoll.config`), run directories `runs/<kind>/<UTC>-<name>/` with `run.json` provenance (`ragdoll.runs`), `/runs/` git-ignored.
- [ ] CI: ruff + pytest on push — workflow added (`.github/workflows/ci.yml`, Python 3.11 and 3.14); tick after its first green run on GitHub.
- [?] Commit/branch conventions.
- [?] Thinking-mode policy: the reference model's reasoning block is off unless `enable_thinking`; under greedy decoding it runs past 1,000 tokens. Decide per task type whether training data and the engine use it, and which sampling settings apply.
- [ ] Optional: CLI overrides for run-config values (e.g. `--set inference.n_ctx=2048`) once a second command needs them.

## Phase 1 — Data model and dataset pipeline (`ragdoll.dataset`)

Exit criteria: a versioned dataset with train/validation/test splits, a validation report, and full provenance, produced by one reproducible command.

- [x] **Knowledge model.** `ragdoll.knowledge`: sources (with licence), entities, facts (literal value or object entity), procedures as branching step graphs with preconditions, chunks; JSON format v1 with full validation; toy KG in `examples/toy-kg.json`. Step *outcomes* and fact validity dates (for stale/conflicting cases) are not modelled yet.
- [x] **Record schema (versioned, shared).** `ragdoll.records` v1, JSONL, context stored as a subgraph; implemented: fact QA, multi-hop, procedure, unanswerable. Task types at minimum:
  - fact QA grounded in retrieved graph context;
  - multi-hop questions needing several graph queries;
  - procedure retrieval and step-by-step execution/explanation;
  - query-generation traces (question → graph query → result → answer) — not yet: the query language (phase 3) and the planning prompt (`ragdoll.planning`, phase 4) exist; the generator does not;
  - unanswerable/insufficient-context cases (the model must say so);
  - conflicting or stale context cases — not yet: needs source dates/versions in the KG.
- [x] **Graph-context serializer** shared by dataset generation and the engine, so training and inference prompts are identical: `ragdoll.context` (`serialize_context`, `build_messages`), versioned, golden-tested.
- [x] **Template builder from a KG** (`ragdoll.dataset.synthetic`): deterministic records per task type with seeded distractors and leakage-group splits; CLI `python -m ragdoll.dataset.build`.
- [ ] **Chat-template parity check:** render a fixed set of conversations with the GGUF's embedded template (`GGUFModel.render_prompt`, a third-party repack) and with the base model's `transformers` template; diff them and pick one source of truth before training.
- [ ] **Builders from existing datasets** (QA, multi-hop, procedural/how-to, tool-use corpora): import adapters with licence checks.
- [ ] **Builders with teacher LLMs:** question/answer synthesis from KG subgraphs, paraphrasing, hard negatives, distractor context; prompts versioned in the repo; generation parameters recorded per record.
- [ ] **Validation:** schema checks, exact and near-duplicate detection, cross-split leakage checks, answer-grounding checks (answer supported by provided context), teacher/LLM-as-judge grading with sampled human review, licence/terms filter. Done in `ragdoll.dataset.validate`: schema, licences, citation grounding, answer keys, procedure steps, group leakage, exact and MinHash near-duplicates, split coverage. Missing: LLM-as-judge and human review.
- [x] **Dataset versioning and manifests** (hashes, counts per task type, sources, generator versions): `manifest.json` with a content-addressed `dataset_version`.
- [ ] **Document → KG ingestion** for the first real domain (rule-based and LLM-assisted), feeding both datasets and the engine. Started in phase 3: `ragdoll.engine.ingest` turns documents into sources + chunks; entity/fact/procedure extraction still needs a teacher LLM.
- [ ] **Retrieval-aware unanswerable records:** an `unanswerable` record withholds a fact that is still in the graph, so real retrieval finds it; retrieval modes skip these records today. Generate unanswerable questions about facts absent from the graph (or mark records as gold-context-only).
- [ ] Records embed their context subgraph; measure file size at realistic distractor counts and switch to KG references + pinned KG version if needed.
- [?] Domain(s) of the first knowledge base and its source documents.
- [?] Teacher LLM(s), and whether their terms allow training on outputs.
- [x] Dataset storage format: JSONL in run directories under `runs/dataset/` (decided 2026-12-09).

## Phase 2 — Fine-tuning and evaluation (`ragdoll.finetune`)

Exit criteria: a fine-tuned model that beats the recorded baselines on the held-out test split, with a reproducible run record and an exported GGUF.

- [ ] **Evaluation harness first:** metrics for answer correctness, grounding/faithfulness, citation accuracy, procedure step accuracy/order, correct refusal on insufficient context, query-generation validity; run against the GGUF and HF backends. Done: `ragdoll.finetune.evaluate` + `metrics` (answer keys, refusal, citation recall/precision/validity, step recall/order) on GGUF. Missing: LLM-as-judge faithfulness, query-generation validity, HF backend.
- [ ] **Baselines:** unmodified reference model without retrieval, and with naive retrieval, recorded per dataset version. Recorded for the toy dataset: closed-book, gold-context and retrieved-context modes (`retrieved` uses the phase 3 engine; see AGENTS.md).
- [ ] **Supervised fine-tuning** with parameter-efficient adapters (LoRA/QLoRA) on the BF16 base (`--with-base`).
- [ ] **Run records:** base model commit, dataset version, config, seed, library versions, metrics. `run.json` (`ragdoll.runs`) already covers config, seed, ragdoll/submodule commits, GGUF clone commit and library versions; add the base model commit, dataset version and metrics.
- [ ] **Export:** merge adapter → convert to GGUF → quantize (Q4_K_M default) → re-run evaluation on the quantized model (quantization can erase small gains).
- [ ] Optional later: preference tuning (e.g. DPO) on grounding and refusal behaviour.
- [?] Training hardware/approach: local 4-bit on Apple Silicon (16 GB, e.g. MLX or QLoRA) vs rented GPU. BF16 base (~19.3 GB) does not fit locally.
- [?] Training library (e.g. transformers + PEFT/TRL, Unsloth, MLX-LM).
- [?] Whether to keep the vision tower or train/export a text-only model.

## Phase 3 — Knowledge graph engine (`ragdoll.engine`)

Exit criteria: ingestion of a document set into the KG and retrieval quality measured on the dataset test split.

Status: exit criteria met on the toy data (2026-12-09): `examples/toy-docs/` is ingested next to the toy KG and `python -m ragdoll.engine.retrieval_eval` measures retrieval on the toy test split for both stores. A real domain is still needed for meaningful numbers.

- [x] Graph store abstraction (`ragdoll.engine.store.GraphStore`) with two backends: in-process `MemoryGraphStore` (BM25) and `CheetahGraphStore` (cheetah server, `GRAPH_RECALL` lexical seeds); backend-agnostic tests compare them.
- [ ] Ingestion pipeline: documents → chunks → entities/relations/procedures (rule-based and LLM-assisted), with provenance. Done: Markdown/text documents → one source + paragraph-packed chunks each, stable ids, merged with a KG file (`ragdoll.engine.ingest`). Missing: entity/relation/procedure extraction (needs the phase 1 teacher LLM).
- [ ] Graph query layer: typed query operations the model can emit (neighbourhood, path, procedure lookup, filtered search) with validation and limits. Done: `search`, `about` (with predicate filter), `neighbors`, `get` with strict JSON parsing, per-query limits, a per-request query/node budget and a trace (`ragdoll.engine.query`); the model emits `search`/`about`/`get` through the phase 4 planner. Missing: path queries, procedure step lookup by condition.
- [ ] Hybrid retrieval: graph traversal + embedding similarity, with re-ranking. Done: lexical search → entity anchors → `about` expansion with hop decay → noisy-OR re-ranking (`ragdoll.engine.retrieval`). Missing: embedding similarity.
- [x] Context assembly using the shared serializer, with a token budget (`Retriever.assemble`: rank order, skip what does not fit; model tokenizer when loaded, conservative estimate otherwise).
- [x] Graph backend: cheetah, with the in-process memory store kept as the reference and test backend (decided 2026-12-09, see *Decisions*).
- [?] Embedding model for dense similarity (none chosen; cheetah has no vector index, so it would be ragdoll-side or a cheetah feature).
- [x] Automate the cheetah server build (`go build`, Go ≥ 1.24) and editable install of `thirds/cheetah/binders/python` in `scripts/setup_env.sh`; gated integration tests (`pytest --run-cheetah`) start a local server.
- [ ] Feed general cheetah fixes/features found during ragdoll work back to cheetah `main` (policy in `AGENTS.md`). Done: pip-installable Python binder (SPDX licence). Candidates: configurable per-node term-index caps (today ~12 id/label + 20 property + 20 reference tokens, which limits long chunks); an IDF-aware, additive lexical score in `GRAPH_RECALL` (ragdoll re-scores seeds client-side today); `GRAPH_RECALL` filtering by label.
- [ ] Retrieval quality on a real domain: tune `[retrieval]` (anchors, hops, decay, top_k) on a validation split; add a per-question query budget report.

## Phase 4 — Request interface and serving

Exit criteria: a user can ask a question through the interface and receive an answer with cited graph sources, served entirely locally.

Status: exit criteria met on the toy data (2026-12-09): `python -m ragdoll.engine.serve` (HTTP), `python -m ragdoll.engine.chat` and `python -m ragdoll.engine.answer` answer from the local GGUF and the local graph with citations resolved to sources; model query planning measured on the toy test split (see AGENTS.md).

- [x] Request loop: question → retrieval → query planning by the model → graph queries → context assembly → answer with citations; bounded number of query rounds (`ragdoll.engine.planner.Planner`, `[planning] max_rounds`, shared planning prompt `ragdoll.planning`, one `QueryBudget` per request).
- [x] CLI interface: `python -m ragdoll.engine.answer CONFIG QUESTION [--json]` and the interactive `python -m ragdoll.engine.chat CONFIG`.
- [x] HTTP API: `python -m ragdoll.engine.serve CONFIG` (stdlib, loopback by default): `GET /health`, `POST /v1/answer`, `POST /v1/query`.
- [x] Observability: per-request trace of queries, retrieved nodes, planning rounds, prompt sizes and timings, logged to `requests.jsonl` per session (`EngineService`) and returned with `--json` / `"trace": true`.
- [x] Serving backend: llama-cpp-python in process behind the stdlib HTTP server (decided 2026-12-09, see *Decisions*).
- [ ] Query-trace training records: generate `query_trace` records (question → planning replies → results → answer) with the shared planning prompt so the model learns to plan (moves the query JSON schema into a shared module, since `ragdoll.dataset` may not import the engine). The untrained model sometimes repeats a satisfied query instead of following the next hop.
- [ ] Conversation memory (follow-up questions), streaming responses, concurrent requests (several model instances or a batched server) — only if a use case needs them.
- [ ] Authentication and TLS before the API is exposed beyond loopback.
- [ ] Measure planning with the cheetah store and on a real domain; tune `[planning]` on a validation split.

## Phase 5 — Continuous improvement

- [ ] Capture failed or low-confidence requests as candidate dataset records (with review).
- [ ] Regression gate: a new model or dataset version must not drop below the previous release on the test split.
- [ ] Evaluate swapping the reference model (other sizes/families) using the same harness.

## Decisions

Record decisions here as they are made (date, decision, reason), and reflect them in `AGENTS.md`.

- 2026-12-09 — Reference model `Qwen/Qwen3.5-9B`; local inference uses the `Q4_K_M` GGUF from `unsloth/Qwen3.5-9B-GGUF` (no official Qwen GGUF exists). BF16 base is fetched only for fine-tuning. Reason: fits the 16 GB development machine.
- 2026-12-09 — ragdoll repository converted from SHA-256 to SHA-1 objects so cheetah can be a git submodule (`thirds/cheetah`, branch `main`). General cheetah fixes and features may be committed directly on cheetah `main`.
- 2026-12-09 — The KG model (`ragdoll.knowledge`), context serializer (`ragdoll.context`) and record schema (`ragdoll.records`) are shared top-level modules; records store their context as a subgraph and every part renders prompts through `ragdoll.context`. Reason: training/inference byte identity without coupling dataset and finetune.
- 2026-12-09 — Datasets are JSONL files in `runs/dataset/<UTC>-<name>/` with a manifest; splits are assigned by hashing seed + leakage group (not stratified). Reason: no dependency, diffable, and a target never changes split as the KG grows.
- 2026-12-09 — Template-generated data is a pipeline and floor check only; quality claims require a real domain and judged metrics.
- 2026-12-09 — Run configs are TOML read with stdlib `tomllib` into frozen dataclasses with strict validation; every run writes to its own never-reused `runs/<kind>/<UTC>-<name>/` directory with a `run.json` provenance record. Reason: no extra dependency, typos fail loudly, provenance comes for free.
- 2026-12-09 — GGUF inference goes through `ragdoll.backends.gguf.GGUFModel`, which renders prompts itself from the GGUF's chat template instead of using llama-cpp-python's chat-completion API. Reason: the exact prompt string must be inspectable (training/inference parity) and `enable_thinking` must be controllable per request.
- 2026-12-09 — Keep Python 3.14 for the development venv: the `gguf` extra works on it and the `ml` extra resolves to binary wheels. Revisit if `ml` fails to install or load.
- 2026-12-09 — Three subpackages with one-way dependencies (dataset → files → finetune → model artifacts → engine); facts live in the graph, skills are trained into the weights. Reason: keeps knowledge updatable without retraining and keeps each part testable on its own.
- 2026-12-09 — KG backend: cheetah (`CheetahGraphStore`), behind the `GraphStore` interface, with the in-process `MemoryGraphStore` as the reference and test backend; `[engine] store` picks one. Reason: cheetah's graph and term recall cover typed edges and lexical seeding, it is local and dependency-free; the memory store keeps tests offline and gives a second implementation to compare against. Search scores are re-computed client-side (IDF-weighted sum of per-term activations) because the server's noisy-OR score saturates.
- 2026-12-09 — `ragdoll.finetune` may import `ragdoll.engine` (the `retrieved` evaluation mode uses the real retriever); the engine still imports neither dataset nor finetune. Dataset-directory reading moved to the shared `ragdoll.dataset_files` so both can use it.
- 2026-12-09 — Serving: the GGUF runs in process through llama-cpp-python (`GGUFModel`) behind a standard-library `ThreadingHTTPServer`; requests are serialized by `EngineService`. Reason: no new dependency, the exact prompt stays inspectable (training/inference parity), and one consumer machine serves one model; revisit (llama.cpp server, MLX, vLLM) if concurrency or streaming is needed. The API binds loopback only unless `[serve] allow_remote` is set, because it has no authentication.
- 2026-12-09 — Query planning: after the first hybrid retrieval the model may run up to `[planning] max_rounds` rounds of JSON-planned `search`/`about`/`get` queries (prompt and reply format in the shared `ragdoll.planning`, versioned with `PLANNING_FORMAT_VERSION`); found items are added after the retrieved ones under the same token budget. Reason: retrieval stays cheap and deterministic for easy questions, the model only adds what it asks for, and the same prompt can be used for query-trace training data. `max_rounds` defaults to 0 so existing baselines are unchanged.
- 2026-12-09 — Retrieval evaluation and `retrieved`-mode evaluation skip `unanswerable` records: their withheld fact is in the graph, so retrieving it is correct. Revisit when the dataset generates retrieval-aware unanswerable questions.
