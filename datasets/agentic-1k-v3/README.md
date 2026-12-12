# agentic-1k-v3 — data card

1,000 supervised records that teach a small model to **investigate a knowledge graph before answering**: decide whether its context already answers, run graph queries (`search`, `about`) round by round, stop, and answer with citations — or say that the graph does not contain the answer, or that its sources disagree. Dataset version `e7e3ae1ef2c8bd46` (content hash of the records; see `manifest.json`), published by `python -m ragdoll.dataset.release` (`release.json`) from the clean commit `598860e`.

**What changed from [`agentic-1k-v2`](../agentic-1k-v2)** — a new selection, not an edit of v2 (v2 stays as it was):

- **KQA Pro** questions over a Wikidata-derived knowledge base: 20% of each split (200 records), as `chain`, `inverse` and `compare` traces of real graph facts.
- **Three new world patterns**: `inverse` (an `about` query towards an entity), `lookup` (a `search` for an entity the context does not list) and `procedure` (follow the branch of a service procedure that a reading selects).
- **Worlds 35%, MuSiQue 45%, KQA Pro 20%** instead of worlds 40%, MuSiQue 60%.
- **Teacher rewrites of KQA Pro answers**, with the cited facts in the prompt (teacher prompt version 2), and **stricter checks** (version 4) written after the hand review of this release's rewrites.
- Because the records and the test split differ, **v2 numbers (its baseline) do not carry over**; `compare` refuses runs on different dataset versions.

Read it like any ragdoll dataset directory: `ragdoll.dataset_files.load_dataset("datasets/agentic-1k-v3", split)`, `[render] dataset_dir` (training conversations, rebuilt by `python -m ragdoll.finetune.traces`), `[eval] dataset_dir`.

## Composition

| | train | validation | test |
| --- | --- | --- | --- |
| fictional worlds — `query_trace` (`known` / `chain` / `compare` / `missing` / `conflict` / `inverse` / `lookup` / `procedure`) | 221 (31/28/25/31/31/25/25/25) | 32 (4/4/4/4/4/4/4/4) | 63 (9/8/7/9/9/7/7/7) |
| fictional worlds — `conflicting` (gold context, two sources disagree) | 25 | 4 | 7 |
| MuSiQue — `decomposed` traces, 2/3/4 hops, plain | 157 (77/49/31) | 22 (11/7/4) | 45 (22/14/9) |
| MuSiQue — same, counterfactual (names replaced by invented ones) | 157 (77/49/31) | 22 (11/7/4) | 45 (22/14/9) |
| KQA Pro — attribute / entity / relation / comparison questions | 140 (42/35/35/28) | 20 (6/5/5/4) | 40 (12/10/10/8) |
| **records** | **700** | **100** | **200** |
| training steps after replay (planning steps + answer steps) | 2,715 | 390 | 782 |

- **Worlds** (`ragdoll.dataset.worlds`, version 4): procedurally generated fictional graphs, so nothing can be answered from pretraining. One world is one leakage group: test worlds are never seen in training. 160 worlds.
- **MuSiQue** (`ragdoll.dataset.importers`, version 7):
  - Train and validation come from `musique_ans_v1.0_train.jsonl`; test only from `musique_ans_v1.0_dev.jsonl`.
  - 448 distinct MuSiQue examples. The plain and the counterfactual version of the same example are never both included.
  - Hops are split about 50/30/20 on purpose. The source's replay drops remove mostly 3- and 4-hop questions, and this rebalances them.
- **KQA Pro** (`ragdoll.dataset.kqapro`, importer version 7):
  - Train and validation come from KQA Pro's `train.json`; test only from its `val.json` (the official test file has no answers).
  - Question kinds follow the program's last function: attribute (`QueryAttr`), entity (`What`), relation (`QueryRelation`), comparison (`SelectBetween`). Relation and comparison questions are capped (5% and 4% of the release).
  - Each record's graph holds the facts its queries need, other real facts of the queried entities, an anchor fact for each start entity and 2 attribute facts of unrelated entities. 194 leakage groups (start entities).
- **Selection** (`ragdoll.dataset.select`, seed 11) is stratified as above, from the curated mix `b5832a7fc1c1a403` (24,338 records), in which every trace replays. That mix came from `agentic-mix` `1bfc0f91783206dc` (26,968 records) → render → 244 MuSiQue traces repaired, 2,630 dropped.

## How it was built

`configs/agentic-mix.toml` → `agentic-render.toml` → `agentic-curate.toml` → `agentic-curated-render.toml` → `agentic-1k-select.toml` → `agentic-1k-teacher.toml` → `agentic-1k-recheck.toml` → `agentic-1k.toml` → `agentic-1k-render.toml` → `release`.

- `agentic-1k-teacher.toml` asked the local reference model for every rewrite (prompt version 2). `agentic-1k-recheck.toml` checked the recorded replies again with the final checks (version 4), without the model.
- `agentic-1k.toml` applies those patches and [`../patches/agentic-1k-v3-review.jsonl`](../patches/agentic-1k-v3-review.jsonl).
- Every changed record names its patches in `provenance.lineage` (author, reason).
- These configs describe this release only while they are unchanged: the next release must take a new name.

## What was checked

- **Every trace replays** through the engine's own planner on its trace graph (memory store, `query_limit` 5, `token_budget` 4096). Each query returns the ids the trace expects, and the answer step sees the cited items. Training prompts are therefore byte-identical to inference prompts (planning format 1, context format 1, prompt format 1).
- **Validation** (`validation.json`) finds no errors and no warnings. It covers schema, licences, citations within the trace graph, answer keys contained in answers, leakage groups within one split, and exact and near duplicates across splits.
- **KQA Pro traces** are checked against the knowledge base when imported: each `about` round returns at most 5 items and is not truncated, and the last round's facts give KQA Pro's own answer. Questions whose program the importer cannot convert are left out (72% of the sampled questions).
- **Model-written text** (train and validation only) passed mechanical checks (`ragdoll.dataset.teacher`, checks version 4):
  - 246 of 282 world questions were paraphrased by the local reference model (Qwen3.5-9B Q4_K_M, `3885219b`).
  - 384 of 518 MuSiQue and KQA Pro answers were rewritten as plain sentences and passed the checks. 10 of them were reverted on review (below), leaving 374: 256 MuSiQue, 118 KQA Pro.
  - Questions: names kept and not grown into other names, asked relations kept, inverse questions not turned around, comparison direction kept, numbers kept, one question.
  - Answers: the same citations, every answer key outside the citation ids, no name or number absent from the question, cited paragraphs or facts or original answer, no meta talk, no new negation, the answer in the first or last sentence.
- **Hand review** by the agent that built the release (Claude Opus 5.5). It read text, not only metrics:
  - all 129 KQA Pro answer rewrites accepted by the first checks: 3 wrong (a reversed comparison, an invented "country within", the question's mistaken identifier repeated), reverted by the review patch; 8 more cited an answer key only in a citation id, now rejected by the checks;
  - 60 of 263 MuSiQue answer rewrites: 7 wrong (invented or reversed links, a birthplace given for a place of death, conclusions without meaning), reverted by the review patch;
  - 65 world question paraphrases, and all 256 scanned for two error kinds found in the sample: 10 bad ("the river of X" turned into "the X River", a settlement; inverse questions turned around), now rejected by the checks.
  - **Expect roughly 10% of the unread model-written MuSiQue answers (about 200) to contain a wrong or unsupported inference.** 7 of the 60 read were wrong; the checks cannot see meaning. The KQA Pro answers were all read.
- No human has reviewed this release.

## Known issues — read before training or reporting results

1. **Template text.**
   - World answers are fixed templates, for example: "The employer of X is Y [f-…], and …". 36 train and validation world questions kept their template wording because no paraphrase passed. All 70 test world questions keep it.
   - KQA Pro answers that were not rewritten keep the importer's templates, which can be ungrammatical: "The famous people of screamo is Rivers Cuomo [f-…]". 42 train and validation KQA Pro answers and all 40 test ones keep them.
   - Test records were never rewritten by a model. MuSiQue test answers keep the imported form: "sub-question: answer [cite]; …. The answer is …". **Do not score test answers by style.** `answer_correct` is answer-key containment.
2. **Train/validation answers come in two styles.** 374 are model-written sentences; 144 keep the imported or template form.
3. **KQA Pro specifics.**
   - Values keep the knowledge base's form: dates as `1933/2/2`, quantities as `3029000000 square metre`, predicates lower-cased (`isni`, `twitter username`).
   - The answer to a relation question is a predicate name ("What is the connection between X and Y?" → `founded by`).
   - Some KQA Pro questions are wrong or misspelled in the source ("What is the ISNI for Texas Instruments?" is answered by its ISIN; "Days of Thunger"). The answers follow the knowledge base.
   - The knowledge base is a snapshot of Wikidata from KQA Pro's construction; facts can be outdated.
   - Only some program shapes convert (no counting, filtering by value, qualifiers or yes/no questions), so the KQA Pro part is not a sample of KQA Pro as a whole.
4. **MuSiQue questions are machine-composed** from single-hop questions and are sometimes awkward or ungrammatical. Some gold chains are noisy, as in the source (one record's chain gives the Prime Minister for a question about the Deputy Prime Minister).
5. **Counterfactual renaming is partial.**
   - Only answer entities and the surnames of person names (or a last word that stands alone and belongs to no other name) are renamed. Related mentions in a paragraph can still reveal the original: nationality adjectives, birth names, codes ("IOC code FIN"), paragraph titles (the source title is the original article's).
   - Each counterfactual record stays internally consistent. It is not guaranteed to be unanswerable from pretraining.
6. **Replay proves traces against lexical (BM25) search only.** A MuSiQue trace whose sub-question search missed its paragraph was dropped before selection. The MuSiQue questions here are therefore the lexically easier ones of each hop count.
7. **Unanswerable cases come only from worlds** (`missing`). There are no unanswerable MuSiQue or KQA Pro records.
8. **No baseline yet** on this test split. `configs/agentic-1k-planning-eval.toml` and the fine-tuning configs still read `agentic-1k-v2`, whose baseline is recorded in `AGENTS.md`.

## Licences and attribution

This directory is not covered by the repository's Apache-2.0 licence as a whole. Each record states its own licence in `provenance.licence`, and each graph source states one too.

- **Fictional-world records (352): Apache-2.0**, as part of this repository.
- **MuSiQue-derived records (448): CC BY-SA 4.0** (https://creativecommons.org/licenses/by-sa/4.0/). These records contain two kinds of material:
  - **Wikipedia text.** The paragraphs (`trace.graph.chunks`) are text from English Wikipedia articles, by Wikipedia contributors.
    - Wikipedia licenses its text under CC BY-SA (https://en.wikipedia.org/wiki/Wikipedia:Copyrights).
    - Each paragraph's source names its article (`title`) and links to it (`uri`); the article's history lists the authors. This is attribution by link, as Wikipedia asks of reusers.
    - The paragraphs come from the older article revisions MuSiQue used, so an article may read differently today.
  - **MuSiQue.** The questions, decompositions and answers come from MuSiQue (Trivedi, Balasubramanian, Khot, Sabharwal, "MuSiQue: Multihop Questions via Single-hop Question Composition", TACL 2022, https://aclanthology.org/2022.tacl-1.31/; https://github.com/StonyBrookNLP/musique).
    - MuSiQue is distributed under CC BY 4.0; CC BY works may be incorporated into CC BY-SA works.
    - `provenance.source` names the MuSiQue example of every record.
    - The files came from the Hugging Face mirror `bdsaglam/musique` (SHA-256 in `docs/DATASETS_NEXT.md`).
  - **Why CC BY-SA:** a licence on a collection cannot remove the share-alike terms of the text in it. Redistributing these records therefore follows Wikipedia's terms: CC BY-SA 4.0, attribution, and changes indicated.
  - **Changes made**, all recorded per record: Penn-Treebank tokenization undone; examples restructured as query traces; names replaced in counterfactual records (originals in `provenance.params.substitutions`; lineage op `counterfactual`); answers rewritten in 256 train and validation records (lineage); selection.
  - **Wikipedia's licence version:** Wikipedia text written before its move to CC BY-SA 4.0 was licensed under CC BY-SA 3.0. CC BY-SA 3.0 allows adaptations to be distributed under a later version with the same licence elements (section 4(b)). The unmodified paragraphs also remain available from Wikipedia under its own terms.
- **KQA Pro-derived records (200): CC BY-SA 4.0.**
  - The questions, programs and answers come from KQA Pro (Cao, Shi, Pan, Nie, Xiang, Hou, Li, He, Zhang, "KQA Pro: A Dataset with Explicit Compositional Programs for Complex Question Answering over Knowledge Base", ACL 2022, https://aclanthology.org/2022.acl-long.422/; https://github.com/shijx12/KQAPro_Baselines). The authors' README licenses the dataset under CC BY-SA 4.0.
  - The facts come from KQA Pro's knowledge base, which its authors derived from Wikidata (whose data is CC0). Each fact's source links to its Wikidata item (`uri`).
  - The files came from the Hugging Face mirror `drt/kqa_pro` @ `0b26da66` (SHA-256 in `docs/DATASETS_NEXT.md`). The mirror labels the data MIT; the authors do not, so this release follows the authors' licence.
  - `provenance.source` names the KQA Pro question (file and index) of every record.
  - **Changes made**, all recorded per record: programs converted into query traces over a cut of the knowledge base; answers written from templates; answers rewritten in 118 train and validation records (lineage); selection.
- This is a good-faith reading of the licences, not legal advice.
