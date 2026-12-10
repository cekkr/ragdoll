# Dataset creation — next steps

Compact plan for the next dataset work, with stable references. Baseline: commit `dcb548e` (query-trace datasets). How the pipeline and patches work: [`DATASETS.md`](DATASETS.md). Background research notes: [`ROADMAP_datasets_creation.md`](ROADMAP_datasets_creation.md). Planned items are tracked in [`../ROADMAP.md`](../ROADMAP.md) phase 1; this file orders them.

## Formats in force at `dcb548e`

| Contract | Version | Owner |
| --- | --- | --- |
| Record schema | 2 (reads 1) | `ragdoll.records.RECORD_SCHEMA_VERSION` |
| Context text / answer prompt | 1 / 1 | `ragdoll.context` |
| Planning prompt and reply | 1 | `ragdoll.planning.PLANNING_FORMAT_VERSION` |
| Patch files | 1 | `ragdoll.records.PATCH_FORMAT_VERSION` |
| Training conversations | 1 | `ragdoll.finetune.traces.CONVERSATION_VERSION` |
| World generator / importers | 1 / 1 | `GENERATOR_VERSION` in `ragdoll.dataset.worlds` / `importers` |

Any data built for the steps below must record these in its manifest (the build does it); a change to any of them is a version bump, never a silent edit.

## Next steps, in order

1. **MuSiQue on the real files.** Download `musique_ans_v1.0_{train,dev}.jsonl` into `thirds/datasets/musique/`; build `configs/agentic-mix.toml`; render; apply `repairs.jsonl` with `ragdoll.dataset.curate`; re-render until `replay.json` is clean. *Done when:* replay is clean and the share of repaired and dropped traces is recorded in `AGENTS.md`. Also check that `paragraph_support_idx` and the `>>` sub-question form behave as on the sample.
2. **Planning-trace metric.** In `ragdoll.finetune`, score a model's planning replies on `query_trace` records by replaying *its* queries: valid plan, entities it was shown, rounds used versus the trace, immediate `answer` on `known`, refusal on `missing`, both values on `conflict`. *Done when:* a baseline of the unmodified reference GGUF is recorded per pattern on the worlds test split.
3. **Paraphrase variants.** Have a teacher model or agent write `variant` patches for world questions (train and validation only), following the rules in `DATASETS.md`. *Done when:* a curated dataset exists and the metric from step 2 is compared with and without paraphrases on held-out worlds. Needs the teacher-LLM decision (ROADMAP phase 1).
4. **World coverage.** Add patterns the planner already supports but the worlds lack: inverse relations (`about` with `"relation": "object"`), `search` lookups when the named entity is not yet listed (replay-proven, as with MuSiQue), procedures with branches, and longer contexts that hit `max_entities`. Bump `worlds.GENERATOR_VERSION`.
5. **Second importer: semantic-graph questions.** KQA Pro or GrailQA: map their programs to `about`/`search` chains over a per-example subgraph. Verify the licence first and record it in `IMPORTERS` with its evidence.
6. **Deduction and conflict sources.** ProofWriter or EntailmentBank (facts and rules as context, Unknown → refusal), and Faithfulness-QA or ClashEval style counterfactual or conflicting evidence. ProofWriter's licence and original layout are not yet confirmed.
7. **Decide on clarify/decompose actions** before importing ClariQ, QReCC or BREAK: the planner has no such actions, and adding them changes the reply format (`PLANNING_FORMAT_VERSION` bump plus engine support).
8. **Size check.** Records embed their trace graph (~4 KB per world trace). Measure at 100k+ records and decide whether to switch to graph references (ROADMAP phase 1).

## Stable references

Licence status: **verified** means read from the dataset's own page and recorded in `IMPORTERS`; **to verify** means it must be checked before an importer may ship.

| Source | Use in ragdoll | Data / code | Paper | Licence |
| --- | --- | --- | --- | --- |
| MuSiQue | `decomposed` traces (shipped) | https://github.com/StonyBrookNLP/musique | https://aclanthology.org/2022.tacl-1.31/ | CC BY 4.0, verified (README, "Data") |
| BREAK / QDMR | decomposition (step 7) | https://github.com/allenai/Break | https://allenai.github.io/Break/ | to verify |
| KQA Pro | graph programs → query chains (step 5) | https://github.com/shijx12/KQAPro_Baselines | — | to verify |
| GrailQA | graph queries, generalization (step 5) | https://github.com/dki-lab/GrailQA | https://dki-lab.github.io/GrailQA/ | to verify |
| ProofWriter | deduction, Unknown → refusal (step 6) | https://huggingface.co/datasets/tasksource/proofwriter (flattened) | — | to verify (allenai GitHub page returned 404) |
| EntailmentBank | multi-step entailment (step 6) | https://huggingface.co/datasets/sxiong/entailmentbank | — | to verify |
| Faithfulness-QA | counterfactual evidence (step 6) | https://github.com/qzhangFDU/faithfulness-qa-dataset | — | to verify |
| ClashEval | conflicting evidence (step 6) | — | https://proceedings.neurips.cc/paper_files/paper/2024/hash/3aa291abc426d7a29fb08418c1244177-Abstract-Datasets_and_Benchmarks_Track.html | to verify |
| ClariQ | clarification (step 7) | https://github.com/aliannejadi/ClariQ | — | to verify |
| QReCC | query rewriting (step 7) | https://github.com/apple-aiml-research/ml-qrecc | — | to verify |
| AgentSim | agent trajectories, trace generation | https://github.com/searchsim-org/sigir26-agentsim | — | to verify |
| ASQ | agent search traces | https://github.com/fpezzuti/ASQ | — | to verify |
| Search-R1 | RL with retrieval (phase 2) | https://github.com/PeterGriffinJin/Search-R1 | https://arxiv.org/abs/2503.09516 | to verify |
| Awesome-AgenticRAG-Data | index of further sources | https://github.com/fatty-belly/Awesome-AgenticRAG-Data | — | — |

Apart from MuSiQue (checked for `dcb548e`), the entries come from the research notes and have not been re-checked. Confirm the URL, licence and file layout before writing an importer, and record the evidence in `IMPORTERS`.
