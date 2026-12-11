# agentic-1k-v2 — data card

1,000 supervised records that teach a small model to **investigate a knowledge graph before answering**: decide whether its context already answers, run graph queries (`search`, `about`) round by round, stop, and answer with citations — or say that the graph does not contain the answer, or that its sources disagree. Dataset version `50bc0e086fb98a16` (content hash of the records; see `manifest.json`), published by `python -m ragdoll.dataset.release` (`release.json`).

**What changed from `agentic-1k-v1`**, a first build that was withdrawn before publication:

- The licence of the 600 MuSiQue-derived records is now **CC BY-SA 4.0**. v1 labelled them CC BY 4.0, which is wrong: they contain Wikipedia text (see *Licences and attribution*).
- Each MuSiQue paragraph's source now links to its Wikipedia article (`uri`). It used to point to the MuSiQue repository.
- Counterfactual names no longer depend on Python's string hash seed. In v1, names of equal length were renamed in set order, so a rebuild could invent different names. Here, 19 counterfactual records differ from v1 for that reason: 15 in train and validation, 4 in test.
- For 11 of those train and validation records, the rewritten answer is new. The teacher asked the same local model again (`agentic-1k-recheck` with `reuse_run`; recorded replies were reused for every other record). These 11 rewrites passed the same checks but were not hand-reviewed.

Everything else is the same: the same 1,000 record ids, splits, selection, patches and traces. The selection is the same because it depends on ids only. v1 was never published.

Read it like any ragdoll dataset directory: `ragdoll.dataset_files.load_dataset("datasets/agentic-1k-v2", split)`, `[render] dataset_dir` (training conversations, rebuilt by `python -m ragdoll.finetune.traces`), `[eval] dataset_dir` (`configs/agentic-1k-planning-eval.toml`).

## Composition

| | train | validation | test |
| --- | --- | --- | --- |
| fictional worlds — `query_trace` (`known` / `chain` / `compare` / `missing` / `conflict`) | 238 (49/56/42/49/42) | 34 (7/8/6/7/6) | 68 (14/16/12/14/12) |
| fictional worlds — `conflicting` (gold context, two sources disagree) | 42 | 6 | 12 |
| MuSiQue — `decomposed` traces, 2/3/4 hops, plain | 210 (105/63/42) | 30 (15/9/6) | 60 (30/18/12) |
| MuSiQue — same, counterfactual (names replaced by invented ones) | 210 (105/63/42) | 30 (15/9/6) | 60 (30/18/12) |
| **records** | **700** | **100** | **200** |
| training steps after replay (planning steps + answer steps) | 2,795 | 401 | 799 |

- **Worlds** (`ragdoll.dataset.worlds`, version 1): procedurally generated fictional graphs, so nothing can be answered from pretraining. One world is one leakage group: test worlds are never seen in training. 166 worlds.
- **MuSiQue** (`ragdoll.dataset.importers`, version 4):
  - Train and validation come from `musique_ans_v1.0_train.jsonl`; test only from `musique_ans_v1.0_dev.jsonl`.
  - 600 distinct MuSiQue examples. The plain and the counterfactual version of the same example are never both included.
  - Hops are split 50/30/20 on purpose. The source's replay drops remove mostly 3- and 4-hop questions, and this rebalances them.
- **Selection** (`ragdoll.dataset.select`, seed 11) is stratified as above, from the curated mix `f5191d9e54b74435` (15,397 records), in which every trace replays. That mix came from `agentic-mix` `0335845348ff1f96` → render → 228 repaired, 2,623 dropped.

## How it was built

`configs/agentic-mix.toml` → `agentic-render.toml` → `agentic-curate.toml` → `agentic-curated-render.toml` → `agentic-1k-select.toml` → `agentic-1k-recheck.toml` → `agentic-1k.toml` → `agentic-1k-render.toml` → `release`.

- `agentic-1k-recheck.toml` re-checks the replies recorded by the v1 teacher run `agentic-1k-teacher`. The model is asked only about the 11 records whose text changed.
- `agentic-1k.toml` applies the teacher patches and [`../patches/agentic-1k-review.jsonl`](../patches/agentic-1k-review.jsonl).
- Every changed record names its patches in `provenance.lineage` (author, reason).

## What was checked

- **Every trace replays** through the engine's own planner on its trace graph (memory store, `query_limit` 5, `token_budget` 4096). Each query returns the ids the trace expects, and the answer step sees the cited items. Training prompts are therefore byte-identical to inference prompts (planning format 1, context format 1, prompt format 1).
- **Validation** (`validation.json`) finds no errors and no warnings. It covers schema, licences, citations within the trace graph, answer keys contained in answers, leakage groups within one split, and exact and near duplicates across splits.
- **Against v1:** a script compared every record with v1. Ignoring licence fields, source `uri`s and the importer version, exactly the 19 counterfactual records above differ.
- **Model-written text** (train and validation only) passed mechanical checks (`ragdoll.dataset.teacher`, checks version 2):
  - 291 world questions were paraphrased by the local reference model (Qwen3.5-9B Q4_K_M, `3885219b`).
  - 345 MuSiQue answers were rewritten as plain sentences: 349 were accepted by the checks, and 4 were reverted on review.
  - Questions: names kept, asked relations kept, comparison direction kept, one question.
  - Answers: the same citations, every answer key, no name or number absent from the question, cited paragraphs or original answer, no meta talk, no new negation, the answer in the first or last sentence.
- **Hand review** (of v1, by the agent that built it, Claude Opus 5.5) carries over except for the 11 new rewrites. It read text, not only metrics:
  - one record of each stratum in full;
  - 65 question paraphrases: 2 bad, both now rejected by the checks;
  - 55 answer rewrites: 4 bad ones were reverted to the imported answer by the review patch.
  - **Expect roughly 5% of the remaining model-written answers to contain a wrong or unsupported inference.** The checks cannot see meaning.
- No human has reviewed this release.

## Known issues — read before training or reporting results

1. **Template text.**
   - World answers are fixed templates, for example: "The employer of X is Y [f-…], and …".
   - 29 train and validation world questions kept their template wording because no paraphrase passed. All 80 test world questions keep it.
   - Test records were never rewritten by a model. MuSiQue test answers keep the imported form: "sub-question: answer [cite]; …. The answer is …". **Do not score test answers by style.** `answer_correct` is answer-key containment.
2. **Train/validation answers come in two styles.** 345 MuSiQue answers are model-written sentences; 135 keep the imported form.
3. **MuSiQue questions are machine-composed** from single-hop questions and are sometimes awkward or ungrammatical, for example "How many people whose name was once called on new students by others live in …". Some gold chains are noisy, as in the source.
4. **Counterfactual renaming is partial.**
   - Only answer entities and the surnames of multi-word names are renamed. Related mentions in a paragraph can still reveal the original: nationality adjectives ("Italian"), birth names ("born Marvin Pentz Gay Jr."), "World Cup", and paragraph titles (the source title is the original article's).
   - The surname rule also renames the last word of non-person names: "Union" in "European Union" changes everywhere in that example.
   - Each counterfactual record stays internally consistent. It is not guaranteed to be unanswerable from pretraining.
5. **Replay proves traces against lexical (BM25) search only.** A trace whose sub-question search missed its paragraph was dropped before selection. The MuSiQue questions here are therefore the lexically easier ones of each hop count.
6. **Unanswerable cases come only from worlds** (`missing`). There are no unanswerable MuSiQue records: the imported files are the answerable set.
7. **Baseline:** the reference model's numbers on this test split are recorded in `AGENTS.md` (*Evaluation harness*). The v1 baseline is not comparable: 4 test records differ.
8. **Published from an uncommitted tree** (`release.json`: `dirty: true`, on top of the commit it names). The code that built it is in the commit that adds this directory.

## Licences and attribution

This directory is not covered by the repository's Apache-2.0 licence as a whole. Each record states its own licence in `provenance.licence`, and each graph source states one too.

- **Fictional-world records (400): Apache-2.0**, as part of this repository.
- **MuSiQue-derived records (600): CC BY-SA 4.0** (https://creativecommons.org/licenses/by-sa/4.0/). These records contain two kinds of material:
  - **Wikipedia text.** The paragraphs (`trace.graph.chunks`) are text from English Wikipedia articles, by Wikipedia contributors.
    - Wikipedia licenses its text under CC BY-SA (https://en.wikipedia.org/wiki/Wikipedia:Copyrights).
    - Each paragraph's source names its article (`title`) and links to it (`uri`); the article's history lists the authors. This is attribution by link, as Wikipedia asks of reusers.
    - The paragraphs come from the older article revisions MuSiQue used, so an article may read differently today.
  - **MuSiQue.** The questions, decompositions and answers come from MuSiQue (Trivedi, Balasubramanian, Khot, Sabharwal, "MuSiQue: Multihop Questions via Single-hop Question Composition", TACL 2022, https://aclanthology.org/2022.tacl-1.31/; https://github.com/StonyBrookNLP/musique).
    - MuSiQue is distributed under CC BY 4.0; CC BY works may be incorporated into CC BY-SA works.
    - `provenance.source` names the MuSiQue example of every record.
    - The files came from the Hugging Face mirror `bdsaglam/musique` (SHA-256 in `docs/DATASETS_NEXT.md`).
  - **Why CC BY-SA:** a licence on a collection cannot remove the share-alike terms of the text in it. Redistributing these records therefore follows Wikipedia's terms: CC BY-SA 4.0, attribution, and changes indicated.
  - **Changes made**, all recorded per record:
    - Penn-Treebank tokenization undone;
    - examples restructured as query traces;
    - names replaced in counterfactual records (originals in `provenance.params.substitutions`; lineage op `counterfactual`);
    - answers rewritten in 345 train and validation records (lineage);
    - selection.
  - **Wikipedia's licence version:** Wikipedia text written before its move to CC BY-SA 4.0 was licensed under CC BY-SA 3.0. CC BY-SA 3.0 allows adaptations to be distributed under a later version with the same licence elements (section 4(b)). The unmodified paragraphs also remain available from Wikipedia under its own terms.
- This is a good-faith reading of the licences, not legal advice.
