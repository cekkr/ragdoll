# Dataset creation — next steps

Compact plan for the next dataset work, with stable references. Baseline: commit `dcb548e` (query-trace datasets). How the pipeline and patches work: [`DATASETS.md`](DATASETS.md). Background research notes: [`ROADMAP_datasets_creation.md`](ROADMAP_datasets_creation.md). Planned items are tracked in [`../ROADMAP.md`](../ROADMAP.md) phase 1; this file orders them.

## Formats in force at `dcb548e`

| Contract | Version | Owner |
| --- | --- | --- |
| Record schema | 2 (reads 1) | `ragdoll.records.RECORD_SCHEMA_VERSION` |
| Context text / answer prompt | 1 / 1 | `ragdoll.context` |
| Planning prompt and reply | 1 (default), 2 ([guided](REASONING.md#guided-planning-and-evidence-selection)) | `ragdoll.planning.PLANNING_FORMAT_VERSION` |
| Patch files | 1 | `ragdoll.records.PATCH_FORMAT_VERSION` |
| Training conversations | 1 | `ragdoll.finetune.traces.CONVERSATION_VERSION` |
| World generator / importers | 1 / 3 | `GENERATOR_VERSION` in `ragdoll.dataset.worlds` / `importers` |

Any data built for the steps below must record these in its manifest (the build does it); a change to any of them is a version bump, never a silent edit.

## Next steps, in order

1. ~~**MuSiQue on the real files.**~~ Done 2026-12-10 (importers version 2; version 3 detokenizes the Penn-Treebank text of these files — ``` ``quotes'' ```, `wo n't`, `Commission ?` — and skips counterfactuals that change no paragraph, with the same replay failure rates). Files: `musique_ans_v1.0_train.jsonl` and `_dev.jsonl` from the Hugging Face mirror `bdsaglam/musique` (see *Stable references* for SHA-256), in `thirds/datasets/musique/`. Loop: `agentic-mix` → `agentic-render` → `agentic-curate` (`render_run`) → `agentic-curated-render`, clean. Of 9,806 MuSiQue traces 19.4% failed replay; 1.5% were repaired and 17.9% dropped (2-hop 13–18%, 3-hop 25–30%, 4-hop 33–38%; counterfactual higher). `paragraph_support_idx` was always present; `>>` sub-questions failed less often than plain ones (10.7% vs 21.4% on 2-hop). Fixed on the way: leakage groups across examples sharing sub-questions, `limit` sampling by id hash (the file is sorted by hop count), surname leaks in counterfactuals, and failing traces no longer rendered. Follow-ups:
   - **1a. Rewrite dropped queries.** Turn `drops.jsonl` into `edit` patches that rewrite the missing search (agent or teacher task; rules in `DATASETS.md`). *Done when:* the hop-count distribution of the curated set is within a few points of the source. Measured 2026-12-10 on the 1,490 dropped train traces: rewrites from what the model knows at that round (sub-question plus the main question, or up to three searches in one round) recover only 14–17%; the rest need a teacher-written query or better-than-lexical retrieval (embedding similarity, ROADMAP phase 3).
   - ~~**1b. Test from MuSiQue dev.**~~ Done: `[[dataset.imports]] splits` restricts an import to some splits; `agentic-mix.toml` puts MuSiQue train in train/validation and all of MuSiQue dev (plain and counterfactual) in test. Validation finds no duplicate across them.
2. ~~**Planning-trace metric.**~~ Done 2026-12-10: evaluation mode `planned` (`configs/worlds-planning-eval.toml`). In `ragdoll.finetune`, score a model's planning replies on `query_trace` records by replaying *its* queries: valid plan, entities it was shown, rounds used versus the trace, immediate `answer` on `known`, refusal on `missing`, both values on `conflict`. *Done when:* a baseline of the unmodified reference GGUF is recorded per pattern on the worlds test split. Baseline (reference GGUF (`3885219b`, greedy, thinking off) in `planned` mode on `configs/worlds-planning-eval.toml`, worlds dataset `c94c3a2571710db4` test split (117 traces, 12 unseen worlds, `[planning] max_rounds = 5`)):

   | pattern | first action right | valid plans | repeated/invalid queries per record | found expected ids | answer correct | refusal correct |
   | --- | --- | --- | --- | --- | --- | --- |
   | known (answer at once) | 0.33 | 0.92 | 0.00 | — | 1.00 | 1.00 |
   | chain | 1.00 | 1.00 | 0.08 | 0.97 | 0.83 | 0.88 |
   | compare | 1.00 | 1.00 | 0.00 | 1.00 | 1.00 | 1.00 |
   | missing (refuse) | 1.00 | 1.00 | 0.29 | 0.97 | — | 0.96 |
   | conflict (report both) | 1.00 | 1.00 | 0.05 | 0.94 | 0.71 | 0.90 |
   | all | 0.86 | 0.98 | 0.09 | 0.97 | 0.89 | 0.95 |

   Weak spots to train: answering at once on `known`, not re-asking a query on `missing`, reporting both values on `conflict`.
3. **Paraphrases and the first release.** Done in part 2026-12-10: `ragdoll.dataset.teacher` (local reference model as interim teacher, checked `edit` patches on train/validation) and the committed release [`datasets/agentic-1k-v2`](../datasets/agentic-1k-v2) (2026-12-11; 1,000 records, MuSiQue records CC BY-SA 4.0; its data card lists what was checked and the known issues). Hand review measured ~5% wrong inferences among accepted answer rewrites after checks v2. Second release [`datasets/agentic-1k-v3`](../datasets/agentic-1k-v3) (2026-12-12): KQA Pro 20%, worlds version 4 patterns, KQA Pro answers rewritten with their cited facts in the prompt; review of its rewrites led to checks version 4 and found 7 wrong of 60 MuSiQue answers read (~10%). Baseline on its test split recorded 2026-12-11 (`configs/agentic-1k-planning-eval.toml`, numbers in `AGENTS.md`). Next: `variant` paraphrases (several per question) and a with/without comparison on held-out worlds; ~~restrict the counterfactual surname rule to person names~~ (done 2026-12-11, importers version 5: people by sub-question relation, or a last word that stands alone and belongs to no other name; see `AGENTS.md` for the replay effect); a stronger teacher once chosen.
4. **World coverage.** Add patterns the planner already supports but the worlds lack. Done 2026-12-11 (worlds version 2; version 3 also lets value facts be distractors, which version 1 and 2 never picked): `inverse` ("which X has Y as its R?", `about` with `"relation": "object"`, half of them one more `about` hop) and `lookup` (`search` the name of an entity the first context does not list, then 0–1 `about` hops). A lookup searches only name words no other name, type, predicate or value of the world contains, and only entities mentioned by at most `max_facts` nodes, so the result does not depend on the store's ranking; every generated lookup replays. `configs/worlds-dataset.toml` (seed 11, 60 worlds, version 3) → 1,398 records (1,239 traces + 159 `conflicting`; 180 per new pattern), validation clean, ~5.8 MB, dataset `86e332a23e707068`; every trace replays, 4,348 training steps. Version 4 adds branching service procedures to half the devices and `procedure` traces: `about` the device, then the run of steps the reading in the question selects (`Record.steps` may now hold one run of a procedure; validation accepts every step or one complete run, `Procedure.is_run`). Worlds version 4 → 1,557 records, 159 `procedure` traces, every trace replays, 4,824 steps. Still open: longer contexts that hit `[planning] max_entities` (the generator would need the render's planning settings: the entity list is cut at render time).
5. **Second importer: semantic-graph questions.** Done in part 2026-12-11: KQA Pro (`ragdoll.dataset.kqapro`, licence verified, configs `kqapro-dataset.toml` / `kqapro-render.toml`) converts `Find` → `Relate`/`FilterConcept` → `QueryAttr`/`What` programs into `chain`/`inverse` traces, `SelectBetween` into `compare` and `QueryRelation` into `chain` traces, with `And` picking one entity of a name by a relation, over a per-example graph cut from `kb.json`; run on the real files 2026-12-11. importer version 7 adds `And` (one entity of a name picked by a relation, e.g. "Honolulu (the one that origins from United States of America)") and relation hops before `QueryRelation` and `SelectBetween` (version 6 added `QueryRelation` and concept starts; records: version 5 659, 6 1,111): `configs/kqapro-dataset.toml` → 1,680 records (train 1,114, validation 306, test 260; 729 `chain`, 553 `compare`, 398 `inverse`; by question: 688 relation, 553 comparison, 296 attribute, 143 entity; one query round in 1,016, two in 562, three in 102; 569 use `And`), validation clean, ~10 MB, dataset `2606014ce7d388a0`; `kqapro-render.toml` → every trace replays. 28% of the sampled questions convert (1,420 of 5,000 train, 260 of 1,000 val). Remaining skips in the train sample, by first unsupported function: `FindAll` (start from an attribute filter) 1,459, `QueryRelationQualifier` 362, verify (yes/no) 303, `QueryAttrQualifier` 296, `FilterNum`/`FilterStr` ~220 each, `FilterDate` 151, `Count` 119; `answer_mismatch` 75, `and_with_hops` 49 (both sides walk relations), `too_many_items` 13. Importer version 8 (2026-12-12) adds `Count` (the counted relation's facts in one `about`, only when no `FilterConcept` removed any and there are 1–5) and verify questions (`VerifyStr`/`Num`/`Year`/`Date` after `QueryAttr`: the answer starts with Yes or No, states the value and how it compares): `kqapro-dataset.toml` → 2,048 records (350 verify, 201 yes and 149 no; 18 count), validation clean, dataset `ee5054e888bf6e2d`, every trace replays; 34% of the sample converts. Evaluation matches a `yes`/`no` answer key only as the answer's first word (`metrics.key_found`), and teacher checks version 5 keep the verdict first. Next, by count: `FindAll` + `FilterStr`/`FilterNum` starts (a `search` on the value, or not expressible: the planner has no attribute filter), qualifiers (`QueryRelationQualifier`, `QueryAttrQualifier`: the KG format has no qualifiers yet), `SelectAmong`, unit conversion for verify (15 skips), a counterfactual mode, GrailQA. Relation questions (41%) and comparisons (33%) dominate the converted records; in `agentic-mix.toml` since 2026-12-12 (20,000 train + 5,000 val questions → 7,194 records), with selection shares attribute 6%, entity 5%, relation 5%, comparison 4% (`ragdoll.dataset.select`).
6. **Deduction and conflict sources.** ProofWriter or EntailmentBank (facts and rules as context, Unknown → refusal), and Faithfulness-QA or ClashEval style counterfactual or conflicting evidence. ProofWriter's licence and original layout are not yet confirmed.
7. **Decide on clarify/decompose actions** before importing ClariQ, QReCC or BREAK: the planner has no such actions, and adding them changes the reply format (`PLANNING_FORMAT_VERSION` bump plus engine support).
8. **Size check.** Records embed their trace graph (~4 KB per world trace). Measure at 100k+ records and decide whether to switch to graph references (ROADMAP phase 1).

## Stable references

Licence status: **verified** means read from the dataset's own page and recorded in `IMPORTERS`; **to verify** means it must be checked before an importer may ship.

| Source | Use in ragdoll | Data / code | Paper | Licence |
| --- | --- | --- | --- | --- |
| MuSiQue | `decomposed` traces (shipped) | https://github.com/StonyBrookNLP/musique (official zip on Google Drive); files used: https://huggingface.co/datasets/bdsaglam/musique (third-party mirror, not compared with the zip) | https://aclanthology.org/2022.tacl-1.31/ | CC BY 4.0, verified (README, "Data"); paragraphs are Wikipedia text (CC BY-SA), so imported records are CC BY-SA 4.0 |
| OpenCoder SFT stage 2 | `code` traces from `educational_instruct` (shipped 2026-12-21); `package_instruct` for an API-documentation graph (planned) | https://huggingface.co/datasets/OpenCoder-LLM/opc-sft-stage2 @ `7d28f40d579edd7c24402d17d0c7639f991e6f8d` (`scripts/setup_env.sh --with-opc-sft`) | https://arxiv.org/abs/2411.04905 | MIT, verified (dataset card front matter at that revision; recorded in `IMPORTERS`) |
| BREAK / QDMR | decomposition (step 7) | https://github.com/allenai/Break | https://allenai.github.io/Break/ | to verify |
| KQA Pro | graph programs → query chains (step 5, shipped) | https://github.com/shijx12/KQAPro_Baselines (code MIT; data zip linked from its README: `train.json`, `val.json`, `test.json`, `kb.json`); files used: mirror https://huggingface.co/datasets/drt/kqa_pro @ `0b26da66` (third-party, not compared with the authors' zip; SHA-256 = LFS oid: `kb.json` 79,341,787 B `04da7408…1a7c`, `train.json` 88,119,411 B `e9fbe4c1…4510`, `val.json` 11,047,970 B `b4aed6ab…f3bb`; 94,376 train and 11,797 val questions, 16,960 entities, 794 concepts) | https://aclanthology.org/2022.acl-long.422/ | CC BY-SA 4.0, verified (authors' README); the mirror's MIT label is not the authors' |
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

### Word and sentence data

What the graph store learns similar words from ([guide](REASONING.md#wordnet-and-learned-words)). It ships with exported models, so a non-commercial licence rules a source out. Read from the sources' own pages on 2026-12-27 unless noted.

| Source | Decision | Why |
| --- | --- | --- |
| [Wiktionary via kaikki.org](https://kaikki.org/dictionary/rawdata.html) | **used** | CC BY-SA 4.0 and GFDL. Translations, synonyms and inflected forms. The largest gain by far |
| WordNet 3.0, MultiWordNet, Spanish MCR (OMW 1.4) | **used**, at a tenth of the weight | Open licences. More weight lost Italian and Spanish questions |
| [SNLI](https://nlp.stanford.edu/projects/snli/) | tried, not used | CC BY-SA 4.0. Word pairs and context vectors learned from it added nothing to Wiktionary on STS-B development data. STS17 was built from its sentences, so those must be removed first |
| STS-B, STS17 | measuring only | No clear licence for redistribution. Never learned from or shipped |
| [SimLex-999](https://fh295.github.io/simlex.html) | measuring only | No licence stated, asks for a citation (Hill, Reichart, Korhonen 2014). Only 74 of its 999 pairs share a concept, because it rates similarity between words that are not synonyms (Spearman 0.33) |
| [MUSE](https://github.com/facebookresearch/MUSE#ground-truth-bilingual-dictionaries) | refused | CC BY-NC 4.0 |
| [PanLex](https://panlex.org/license/) | refused | CC BY-NC-SA 4.0 |
| [BabelNet](https://babelnet.org/license) | refused | Non-commercial licence |
| SICK | refused | CC BY-NC-SA 3.0 |
| PPDB | not used | The download answered "access disabled", so neither data nor licence could be checked |
| WordSim-353, MEN, SimVerb-3500, STS22, MultiNLI, QQP, MRPC | not used | Licences not confirmed, or mixed. The sets above cover the need |

### Downloaded files in use

| File | Source | Bytes | SHA-256 |
| --- | --- | --- | --- |
| `thirds/datasets/musique/musique_ans_v1.0_train.jsonl` | `bdsaglam/musique` (Hugging Face), fetched 2026-12-10 | 241,046,755 | `83a75b1e11e4e9bb8f8308e72ac40ca617ae4431b3a0d955b61cab259248490a` |
| `thirds/datasets/musique/musique_ans_v1.0_dev.jsonl` | same | 30,439,728 | `15fa63794d18a94ce12411aca6e2327e65b6e83b0b1490efab3f1962e48abf3b` |
| `thirds/datasets/opc-sft-stage2/educational_instruct/train-00000-of-00001.parquet` | `OpenCoder-LLM/opc-sft-stage2` @ `7d28f40d`, fetched 2026-12-21 | 53,572,508 | `59cc262e240140ca265655a8d14d2a0f28139164a8e532294308692408095759` |
| `thirds/datasets/opc-sft-stage2/package_instruct/train-00000-of-00002.parquet` | same | 132,493,300 | `61a371eb5097af4ecba948e3610b8efda32cde3f67cf819dfdf0304f4f0879d8` |
| `thirds/datasets/opc-sft-stage2/package_instruct/train-00001-of-00002.parquet` | same | 153,557,711 | `0ca80957524d41676243250d1dc6b42af470f20b51e2e0d93a813d61b6d44af4` |
| `thirds/datasets/words/wiktionary-en-it-es.jsonl.gz` | reduced by `ragdoll.engine.wordpack extract` from kaikki.org's raw data of 2026-10-30 (3,082,476,978 bytes, SHA-256 `5ff2c072f8099f2d2ce484bd6957bf179f046d2ad37bc36555edf8bb84cb5291`), fetched 2026-12-27 | — | recorded in the word file's `sources` |

kaikki.org replaces its file as Wiktionary changes, so a later word file will differ. Compare the hash in `export.json` or `run.json`, not the date.

Re-download from the same source and compare the hash before reproducing a dataset version; a different file means a different dataset.
