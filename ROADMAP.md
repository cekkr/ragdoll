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
- [x] cheetah cloned into `thirds/cheetah/`, pulled on every setup run, verified commit pinned in `thirds/cheetah.pin`.
- [ ] Local GGUF inference smoke test (llama-cpp-python or llama.cpp server); pin the working `gguf` extra and confirm `qwen3_5` support, thinking-mode handling and chat template.
- [ ] Confirm the Python version that works for both `gguf` and `ml` extras (3.14 vs 3.12).
- [ ] Shared configuration format for runs (e.g. YAML/TOML + typed loader) and a run-output directory convention (added to `.gitignore`).
- [ ] CI: ruff + pytest on push.
- [?] Commit/branch conventions.

## Phase 1 — Data model and dataset pipeline (`ragdoll.dataset`)

Exit criteria: a versioned dataset with train/validation/test splits, a validation report, and full provenance, produced by one reproducible command.

- [ ] **Knowledge model.** Define what the KG holds: entities, typed relations, source documents/chunks, and procedures as ordered/branching step graphs with preconditions and outcomes; every node carries provenance.
- [ ] **Record schema (versioned, shared).** Task types at minimum:
  - fact QA grounded in retrieved graph context;
  - multi-hop questions needing several graph queries;
  - procedure retrieval and step-by-step execution/explanation;
  - query-generation traces (question → graph query → result → answer);
  - unanswerable/insufficient-context cases (the model must say so);
  - conflicting or stale context cases.
- [ ] **Graph-context serializer** shared by dataset generation and the engine, so training and inference prompts are identical.
- [ ] **Builders from existing datasets** (QA, multi-hop, procedural/how-to, tool-use corpora): import adapters with licence checks.
- [ ] **Builders with teacher LLMs:** question/answer synthesis from KG subgraphs, paraphrasing, hard negatives, distractor context; prompts versioned in the repo; generation parameters recorded per record.
- [ ] **Validation:** schema checks, exact and near-duplicate detection, cross-split leakage checks, answer-grounding checks (answer supported by provided context), teacher/LLM-as-judge grading with sampled human review, licence/terms filter.
- [ ] **Dataset versioning and manifests** (hashes, counts per task type, sources, generator versions).
- [?] Domain(s) of the first knowledge base and its source documents.
- [?] Teacher LLM(s), and whether their terms allow training on outputs.
- [?] Dataset storage format (JSONL vs Parquet) and location outside git.

## Phase 2 — Fine-tuning and evaluation (`ragdoll.finetune`)

Exit criteria: a fine-tuned model that beats the recorded baselines on the held-out test split, with a reproducible run record and an exported GGUF.

- [ ] **Evaluation harness first:** metrics for answer correctness, grounding/faithfulness, citation accuracy, procedure step accuracy/order, correct refusal on insufficient context, query-generation validity; run against the GGUF and HF backends.
- [ ] **Baselines:** unmodified reference model without retrieval, and with naive retrieval, recorded per dataset version.
- [ ] **Supervised fine-tuning** with parameter-efficient adapters (LoRA/QLoRA) on the BF16 base (`--with-base`).
- [ ] **Run records:** base model commit, dataset version, config, seed, library versions, metrics.
- [ ] **Export:** merge adapter → convert to GGUF → quantize (Q4_K_M default) → re-run evaluation on the quantized model (quantization can erase small gains).
- [ ] Optional later: preference tuning (e.g. DPO) on grounding and refusal behaviour.
- [?] Training hardware/approach: local 4-bit on Apple Silicon (16 GB, e.g. MLX or QLoRA) vs rented GPU. BF16 base (~19.3 GB) does not fit locally.
- [?] Training library (e.g. transformers + PEFT/TRL, Unsloth, MLX-LM).
- [?] Whether to keep the vision tower or train/export a text-only model.

## Phase 3 — Knowledge graph engine (`ragdoll.engine`)

Exit criteria: ingestion of a document set into the KG and retrieval quality measured on the dataset test split.

- [ ] Graph store abstraction with one backend first.
- [ ] Ingestion pipeline: documents → chunks → entities/relations/procedures (rule-based and LLM-assisted), with provenance.
- [ ] Graph query layer: typed query operations the model can emit (neighbourhood, path, procedure lookup, filtered search) with validation and limits.
- [ ] Hybrid retrieval: graph traversal + embedding similarity, with re-ranking.
- [ ] Context assembly using the shared serializer, with a token budget.
- [?] Graph backend: cheetah (`thirds/cheetah/`, Go server + `cheetah_db` Python client, graph queries and associative recall) is the leading candidate; confirm against the phase 3 needs (typed procedure graphs, provenance, hybrid retrieval) before committing to it. Embedding model also open.
- [ ] If cheetah is chosen: automate the server build (`go build`, Go ≥ 1.24) and editable install of `thirds/cheetah/binders/python` in `scripts/setup_env.sh`; add a gated integration test that starts a local server.
- [ ] Feed general cheetah fixes/features found during ragdoll work back to cheetah `main` (policy in `AGENTS.md`).

## Phase 4 — Request interface and serving

Exit criteria: a user can ask a question through the interface and receive an answer with cited graph sources, served entirely locally.

- [ ] Request loop: question → query planning by the model → graph queries → context assembly → answer with citations; bounded number of query rounds.
- [ ] CLI interface.
- [ ] HTTP API.
- [ ] Observability: per-request trace of queries, retrieved nodes and prompt sizes.
- [?] Serving backend (llama.cpp server / llama-cpp-python / MLX / vLLM).

## Phase 5 — Continuous improvement

- [ ] Capture failed or low-confidence requests as candidate dataset records (with review).
- [ ] Regression gate: a new model or dataset version must not drop below the previous release on the test split.
- [ ] Evaluate swapping the reference model (other sizes/families) using the same harness.

## Decisions

Record decisions here as they are made (date, decision, reason), and reflect them in `AGENTS.md`.

- 2026-12-09 — Reference model `Qwen/Qwen3.5-9B`; local inference uses the `Q4_K_M` GGUF from `unsloth/Qwen3.5-9B-GGUF` (no official Qwen GGUF exists). BF16 base is fetched only for fine-tuning. Reason: fits the 16 GB development machine.
- 2026-12-09 — cheetah is a plain clone under `thirds/` (always pulled, pinned in `thirds/cheetah.pin`), not a submodule: ragdoll's repo is SHA-256 and cheetah's SHA-1, which git cannot mix. General cheetah fixes and features may be committed directly on cheetah `main`.
- 2026-12-09 — Three subpackages with one-way dependencies (dataset → files → finetune → model artifacts → engine); facts live in the graph, skills are trained into the weights. Reason: keeps knowledge updatable without retraining and keeps each part testable on its own.
