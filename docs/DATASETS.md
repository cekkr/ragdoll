# Datasets for an investigating model — and how agents improve them

This guide covers the datasets that teach the model to **ask the graph instead of answering from memory**, and the loop through which people and AI agents improve them. The background and the list of candidate sources are in [`ROADMAP_datasets_creation.md`](ROADMAP_datasets_creation.md); the code contracts are in [`../AGENTS.md`](../AGENTS.md).

## What the model learns

At inference, the engine's planner (`ragdoll.engine.planner`) shows the model the question, the context retrieved so far, the entities it may query and the queries already run. The model replies with one JSON plan: `{"action": "answer"}`, or up to four graph queries (`search`, `about`, `get`) that the engine runs on the knowledge graph (memory or cheetah store). Then the model answers from the final context, citing ids.

A `query_trace` record teaches that whole exchange: what to ask, round by round, and what to answer. Trace patterns:

| Pattern | Teaches | Source |
| --- | --- | --- |
| `known` | the first context already answers: reply `answer` at once (*what it already knows*) | worlds |
| `chain` | follow a relation chain, one `about` per hop, each built on the previous result | worlds, KQA Pro import |
| `compare` | look up several entities in one round, then compare | worlds, KQA Pro import |
| `missing` | the chain breaks: say what was found and which fact the graph lacks (*what to learn*) | worlds |
| `conflict` | two sources disagree: report both, cite both (*what to fix*) | worlds |
| `inverse` | ask for the facts that *point to* an entity (`about` with `"relation": "object"`), then maybe one `about` on the entity found | worlds, KQA Pro import |
| `lookup` | the question names an entity the context does not list: `search` its name first, then follow the chain | worlds |
| `procedure` | `about` a device to find its branching service procedure, then give only the steps the reading in the question selects (`steps` holds that run) | worlds |
| `decomposed` | search with sub-questions, each filled in with the previous answer | MuSiQue import |

`conflicting` records (gold context with contradicting facts) accompany every `conflict` trace.

## Citation and retrieval enrichment

`configs/agentic-1k-enriched.toml` derives a dataset from `agentic-1k-v3` through
generated `add` patches. New fictional worlds use fresh group IDs and are
assigned only to train or validation. The 200 published test rows are byte-for-byte
unchanged. `matched_distractors` favors facts with the right predicate about the
wrong entity, including cases where the requested predicate is absent on the
correct entity. The generated examples keep the existing trace patterns and
grounded gold citations.

The enriched SFT config adds answer steps using actual lexical and graph
retrieval on training trace graphs. It keeps an alternative only when the
retrieved context contains every citation needed by the original answer and its
prompt differs from the original replay. Validation uses the canonical replay
steps for checkpoint selection. `configs/agentic-1k-retrieval-validation.toml`
starts the engine from the question alone on each validation trace graph, with
model planning available. Run it through `ragdoll.engine.retrieval_eval` to
measure retrieval independently of the model.

## Comparing dated evidence

Build [contrast-dataset.toml](../configs/contrast-dataset.toml) with
`python -m ragdoll.dataset.build configs/contrast-dataset.toml`. The
`[dataset] history_contrasts` setting gives the number of fictional
projects. Each supplies 14 pairs of answer-only records. Both sides use
the same [serving policy](LEARNING.md) and prompt renderer. The model
receives only the question and the eligible evidence.

| Family | What varies within pairs |
| --- | --- |
| Sources | Which document ranks highest, whether top sources agree, whether two reports share an origin, and whether a majority still faces a top-ranked dissent |
| Users | Whose report belongs to the requester, personal or comparative scope, unverified testimony, peer pressure and current or historical views |
| Revisions | Receipt and effective dates, explicit correction links, withdrawals and corrections that resolve a disagreement |

For example, changing a second report's origin while keeping both values
identical can change *reported* to *corroborated*. Changing the requester can
reverse which personal report takes priority. A dated correction can change
what is known about the same effective date. IDs, amounts, dates and source
order vary across projects. Each project stays in one split. No user
journal is read. The original `[dataset] histories` generator remains
available separately or alongside these pairs.

The `family`, `pair`, `side` and `status` fields live in
`provenance.params`. The [paired evaluation](FINETUNE.md#paired-evidence-experiment)
groups by project, family and pair. Both complete answers must match,
including any refusal. A missing or duplicate side excludes that pair
from the paired denominator. Each record still contributes once to the
usual overall metrics.

### Mixing evidence with graph traces

The [mixed training recipe](FINETUNE.md#mixed-evidence-and-graph-training)
keeps the paired test split untouched. `ragdoll.dataset.curate` adds
144 training and 24 validation traces from the committed v3 release via
`[curate.expand]`, retaining licences and recording lineage. The pinned
pool version and split hashes protect the selection. The graph test set
remains in its original release. No production journal is used. SFT tags
plans, comparisons, cited answers and refusals so the trainer can spread
them across batches and report validation losses for each task.

## Sources

- **Worlds** (`[dataset.worlds]`, `ragdoll.dataset.worlds`): procedurally generated fictional knowledge graphs. Nothing in them exists, so the model cannot answer from pretraining. Every world is one leakage group, so test worlds are unseen in training. Deterministic per seed.
- **WordNet imports** use [the WordNet recipe](REASONING.md#wordnet-and-learned-words) for guided multilingual sense lookups. Run `scripts/setup_env.sh --with-wordnet` to fetch the two checksummed archives. The graph store learns similar words from other data, [listed with licences](DATASETS_NEXT.md#word-and-sentence-data).
- **Imports** (`[[dataset.imports]]`, `ragdoll.dataset.importers`): external datasets you download yourself (ragdoll's Python code never fetches data; `scripts/setup_env.sh --with-opc-sft` downloads the OpenCoder files, pinned and checksummed). Put them under `thirds/datasets/<name>/` (ignored by git). Implemented: **MuSiQue** (records CC BY-SA 4.0: MuSiQue itself is CC BY 4.0, verified from its README, but its paragraphs are Wikipedia text under CC BY-SA, which a collection licence cannot remove; each paragraph's source links to its Wikipedia article for attribution). `counterfactual = true` replaces answer entities (and the last word of a multi-word name, for people or when that word stands alone and belongs to no other name in the example) with invented names everywhere in an example (a patch applied on import, recorded in lineage). `limit` takes a sample by id hash, not the first lines (MuSiQue files are sorted by hop count). MuSiQue reuses single-hop questions across examples, so examples that share a sub-question id or the question text form one leakage group. **KQA Pro** (`ragdoll.dataset.kqapro`; CC BY-SA 4.0 as the authors' README states; a Hugging Face mirror's MIT label is not the authors'): `train.json` or `val.json` with `kb.json` in the same directory. The importer runs each question's KoPL program on the knowledge base and keeps the shapes the planner can express — `Find` → `Relate`/`FilterConcept` hops → `QueryAttr`/`What` as `chain` or `inverse` traces, `SelectBetween` of two entities as `compare`, `QueryRelation` (how is A related to B?) as an `about` on A, `And` of a relation and a name ("Honolulu (the one from the United States)") by walking the relation — when every step leads to one entity, the attribute has one value and the reply contains KQA's answer; everything else is counted in the import outcomes (`skipped_function_Count`, `skipped_ambiguous`, ...). A name no entity has is looked up among concepts ("lawyer", "English"), which then act as entities. Each example gets a small graph cut from the knowledge base (needed facts plus other real facts of the same entities, at most 5 per query; unrelated distractors in the first context); sources link to the Wikidata item. One group per start entity and file; KQA val is the test split (its `test.json` has no answers). No counterfactual mode yet. Real questions over Wikidata are partly answerable from pretraining, unlike worlds. MuSiQue counterfactuals whose supporting passages give the answer two unrelated invented names are skipped since importers version 12 (1,228 of 19,938 training examples, outcome `skipped_split_names`). Aliases are renamed one by one, so "U.S." and "United States" became two places and a model that read the passage correctly was scored wrong. Datasets built earlier still contain them: 181 of the 3,337 counterfactual training records of `1e545803c8450c4f`.
- **OpenCoder** (`format = "opc-sft"`, `ragdoll.dataset.opcsft`; MIT): `educational_instruct` programming tasks as `code` traces. Each task graph holds the function's signature and example calls plus the classic mistakes from a pitfall catalogue that the reference solution risks. The trace looks them up and the answer is code that cites them. `[[dataset.imports]] pitfalls`, `visible_tests` and `execute` (opt-in: it runs dataset code) apply to this format only. Details: [`docs/CODE.md`](CODE.md).
- **KG templates** (`kg_path`, `ragdoll.dataset.synthetic`): the original fact/multi-hop/procedure/unanswerable templates over a knowledge graph, plus `not_in_graph` questions about facts the whole graph lacks (refusals that hold under real retrieval).

An importer whose licence has not been verified refuses to run until `licence` is set in the config — set it only after reading the dataset's terms, including whether training on it is allowed.

## The pipeline

```bash
.venv/bin/python -m ragdoll.dataset.build configs/worlds-dataset.toml   # records + validation + manifest
.venv/bin/python -m ragdoll.finetune.traces configs/worlds-render.toml  # replay traces, write training conversations
.venv/bin/python -m ragdoll.dataset.worklist runs/dataset/<UTC>-worlds-dataset \
    --replay runs/finetune/<UTC>-worlds-render/replay.json --out worklist.jsonl
# agents/people write patch files from the worklist
.venv/bin/python -m ragdoll.dataset.curate configs/worlds-curate.toml   # new dataset version with lineage
```

With MuSiQue (download first, see [`DATASETS_NEXT.md`](DATASETS_NEXT.md); KQA Pro: `configs/kqapro-dataset.toml` → `configs/kqapro-render.toml`):

```bash
.venv/bin/python -m ragdoll.dataset.build configs/agentic-mix.toml           # worlds + MuSiQue (plain, counterfactual) + KQA Pro
.venv/bin/python -m ragdoll.finetune.traces configs/agentic-render.toml      # replay: repairs.jsonl, drops.jsonl
.venv/bin/python -m ragdoll.dataset.curate configs/agentic-curate.toml       # [curate] render_run applies both
.venv/bin/python -m ragdoll.finetune.traces configs/agentic-curated-render.toml  # every trace replays
```

1. **Build** collects records from every source, assigns splits by leakage group and validates: schema, licences, citations, duplicates, leakage, and trace checks (`trace_query`, `trace_repeat`, `trace_unlisted`, `trace_expect`, `trace_stops`) computed with the shared reference semantics of `about`/`get` (`ragdoll.graph_query.reference_ids`).
2. **Render** (`ragdoll.finetune.traces`) replays every trace through the engine's own planner code on a memory store holding the trace's graph, with a scripted model that gives the recorded replies. The planning prompts it writes are therefore byte-identical to inference prompts. It fails a trace when the planner would run a different number of rounds, a query errors, an expected id is not returned, or the final context lacks a cited id. Each record whose trace replays becomes one line of `conversations-<split>.jsonl`: `plan` steps (prompt → canonical plan reply) and one `answer` step; failing traces are left out. Traces it can fix by pruning (a query round whose target an earlier search already returned) are written as `edit` patches to `repairs.jsonl`; the others get `drop` patches in `drops.jsonl`. `[curate] render_run` applies both to the dataset the render replayed. A drop loses the example: the better patch is an `edit` that rewrites the query so its search finds the paragraph (see *Rules*).
3. **Worklist** lists records that need work, with reasons: validation issues, replay failures, evaluation failures (from `predictions.jsonl`), and template text worth paraphrasing.
   Questions real users asked are a second source: `python -m ragdoll.dataset.requests runs/engine/<UTC>-<name>` lists the requests of a chat or HTTP session that went wrong (failed, refused, cited ids outside the context or nothing, cut off, planning errors), each question once. A reviewer writes the correct record for one as an `add` patch to train or validation, never test. `--drafts drafts.jsonl --kg <engine kg.json> --author human:<name>` writes a draft patch per request with the context the engine assembled and a `review` object saying what went wrong; `curate` refuses the file while any line still has `review`, so each draft must be corrected (answer, citations, `answer_keys`, task type) and its `review` deleted first. The list and the drafts copy user questions: do not commit them.
4. **Curate** applies reviewed patch files to a dataset and writes a **new** dataset version. The manifest names the parent `dataset_version` and the patch files (with SHA-256), and every touched record carries the patch in `provenance.lineage`. Validation runs again.

## Questions aimed at MuSiQue reasoning mistakes

**What was measured (2027-01-02).** The checkpoint that the latest runs start from
answered 240 MuSiQue training questions it had never been trained on, with every needed
passage in the context, so a wrong answer is a reading mistake and not a failed search.

| Passages the answer takes | Right |
| --- | ---: |
| 2 | 167 of 177 (94%) |
| 3 or 4 | 49 of 63 (78%) |

- The real mistakes were stopping at a middle link of the chain, and taking a wrong value:
  another person or date of the right passage, or one from a competing passage.
- Passages that hold many dates were not clearly harder (18 of 20 right with four or more
  other years).
- **About half of the 24 wrong answers are faults of the reference** (by hand): a
  different wording, a question with several right answers, or a wrong label. So the model's
  mistakes must not pick training questions by themselves: that would teach the faults.

**What `[curate.reasoning]` adds** (`curate.reasoning_patches`, training only):

- `chain` questions take at least `min_links` (3) passages.
- `contrast` questions end in the same passage as another question with a different answer,
  for example the land, water and total area of one city.
- Each question gives three records: its own search trace, all its passages among four
  competing ones (`passage_ready`: stop and answer), and the same without the last passage
  (`passage_query`: search, do not answer with the middle link).
- **Left out:** questions, groups and cited passages of the base's validation and test
  splits, questions the base already has, answers that are not a short name or number
  written in the last passage, and hops with several right answers (what a county borders).
- At most `per_answer` (4) questions end in the same single-hop question. Without that limit,
  21 questions shared one passage and answer.

```bash
.venv/bin/python -m ragdoll.dataset.build configs/musique-retry-dataset.toml    # importers version 12 or later
.venv/bin/python -m ragdoll.finetune.traces configs/musique-retry-render.toml   # exit 1: some traces fail
.venv/bin/python -m ragdoll.dataset.curate configs/musique-retry-curate.toml --set name=musique-reasoning-pool
.venv/bin/python -m ragdoll.dataset.curate configs/musique-clean.toml           # drops 181 faulty counterfactuals
.venv/bin/python -m ragdoll.dataset.curate configs/musique-reasoning.toml
.venv/bin/python -m ragdoll.finetune.traces configs/musique-reasoning-render.toml
```

Result: dataset `a114114e8bb044dd` with 928 added questions (800 chains, 128 contrasts, 360
with invented names) as 2,784 records. Validation is clean, every training trace
replays, and the validation and test files are byte-identical to the base
`1e545803c8450c4f`. None of the added questions is in the readiness panel.

**Are they harder?** Somewhat. The same checkpoint answered 100 of them (`passage_ready`
view, hash order):

| Kind | Right |
| --- | ---: |
| chains of 3 passages | 42 of 53 (79%) |
| chains of 4 passages | 17 of 17 |
| contrasts | 27 of 30 (90%) |

Four of the 14 wrong answers differ from the reference only in wording ("Supreme Court"
for "The Supreme Court"). So about one question in ten shows a real mistake, and the rest
repeat what the model can do. Expect a small effect from training on them.

**Training on them.** The export marks their steps with the source `musique:reasoning`
(`sft.step_source`), so a run can reserve part of every step for them. Without that a short
run hardly meets them: of the 1,280 examples in 80 steps, about 130 would be new ones.
`musique-reasoning-train.toml` gives them 8 of 16 examples a step for 400 steps: 3,200 of
11,810.

```bash
.venv/bin/python -m ragdoll.finetune.sft configs/full-sft.toml --set name=musique-reasoning-sft \
  --set sft.dataset_run=musique-reasoning --set sft.fit_retrieved_answers=true --set sft.deduplicate_train=true
.venv/bin/python -m ragdoll.finetune.train configs/musique-reasoning-train.toml --check
.venv/bin/python -m ragdoll.finetune.train configs/musique-reasoning-train.toml
```

Compare step 0 and step 400 on the [long MuSiQue questions](#validation-set-of-long-musique-questions)
and on the readiness panel. About two thirds of every step is MuSiQue this way, so the panel
also shows whether the model loses anything else.

**Limits.** No finished run has been measured on this dataset yet. The validation split still has 20
faulty counterfactuals, kept so that scores stay comparable with earlier runs.

## Validation set of long MuSiQue questions

206 questions over three and four passages, read by hand before any model saw them
([make-up, selection and licence](../examples/validation/README.md#long-musique-questions)).
Needs both MuSiQue files under `thirds/datasets/musique/`.

```bash
.venv/bin/python -m ragdoll.dataset.build configs/musique-long-dataset.toml
.venv/bin/python -m ragdoll.finetune.traces configs/musique-long-render.toml    # exit 1: 14 searches miss, all repaired
.venv/bin/python -m ragdoll.dataset.curate configs/musique-long-curate.toml     # dataset 75f1e67d166db839
.venv/bin/python -m ragdoll.finetune.evaluate configs/musique-long-eval.toml
```

The evaluation asks every question twice: with all needed passages given (`with_context`:
reading and linking) and with the model's own searches (`planned`).

**Baseline (2027-01-02), all needed passages given.** Checkpoint: step 80 of the readiness
continuation, where the 1,500-step passage run started (run
`20270102T103749Z-musique-long-start-context`).

| Questions | Right by key | Right, other accepted wordings included |
| --- | ---: | ---: |
| all 206 | 168 (82%, 95% interval 76–86%) | 177 (86%, 81–90%) |
| 3 passages (177) | 144 (81%) | 150 (85%) |
| 4 passages (29) | 24 (83%) | 27 (93%) |
| invented names (94) | 84 (89%) | 87 (93%) |
| real names (112) | 84 (75%) | 90 (80%) |

- It never refused, and every citation pointed to a passage it was shown.
- **About 15 of the 29 remaining misses are not reading mistakes** (by hand): "Karachi" for
  the airport there, "2010" for "the 2010 election", "24 °C" for "75 °F", "610 Bay Street"
  for the bus terminal. The questions stay in: removing them after seeing one model's
  answers would favour that model. They count the same for every model.
- So about 14 questions (7%) show real mistakes, such as stopping at the wrong country or
  taking a competing date. That is the room for improvement here.
- Compare two models on the same questions with `ragdoll.finetune.compare`, which reports
  questions gained and lost. Gaining 12 and losing 3 would be a clear difference (p 0.04).
  A net gain of 2 or 3 would not.
- The model's own searches (`planned`) were not measured here: about 40 seconds a question
  on the development Mac.

## Patch files (format 1)

JSON Lines, one patch per line. Every patch has `patch` (id, unique across files), `op`, `author` (`agent:<model id>` or `human:<name>`) and `reason`.

```json
{"format": 1, "patch": "a-0001", "op": "variant", "record": "wd.w00000.known.01", "id": "wd.w00000.known.01.v1", "set": {"question": "What kind of terrain does Elkel Vale have?"}, "author": "agent:claude-opus-5-5", "reason": "paraphrase"}
{"format": 1, "patch": "a-0002", "op": "edit", "record": "mq.3hop1__911_912_913", "set": {"rounds": [{"reply": {"action": "query", "queries": [{"op": "search", "text": "Orrin Lake drains into"}]}, "expect": ["c00"]}, {"reply": {"action": "answer"}}]}, "author": "agent:claude-opus-5-5", "reason": "replay: round 2 redundant"}
{"format": 1, "patch": "a-0003", "op": "drop", "record": "mq.2hop__921_922", "author": "human:reviewer", "reason": "support paragraph missing"}
```

| op | fields | effect |
| --- | --- | --- |
| `edit` | `record`, `set` | replace fields of a record |
| `variant` | `record`, `id`, `set` | copy with changes, same group and split (e.g. a paraphrase) |
| `drop` | `record` | remove a defective record |
| `add` | `record` (full record object) | new record; takes its group's split if the group exists |

`set` may change `question`, `answer`, `answer_keys`, `citations`, `steps`, `answerable`, and `rounds` (a trace's planning rounds). A trace's graph and first context change only by adding a new record and dropping the old one. Rejected patches are reported; the others still apply.

## Rules for agents improving datasets

- **Never edit dataset files in place.** Write patches; run `curate`; read `patches.json` and `validation.json`.
- **Facts stay in the graph.** Rephrase questions and answers freely, but every fact an answer states must be cited from the record's context or trace graph. Do not add facts from your own knowledge.
- **Do not tune data to the test split.** On `test` records only fix real defects (`edit`, `drop`); never add variants or new records derived from how a model failed on test. The worklist's `allowed_ops` enforces this.
- **Keep traces replayable.** After curating, render again; a patch that breaks a replay is a regression.
- **Rewrite, don't drop, where you can.** A trace in `drops.jsonl` usually has a sub-question whose search misses its paragraph in the top 5 (MuSiQue: about 18% of traces, 25–38% of 3- and 4-hop ones). Replace the drop with an `edit` of `rounds` whose query names what the paragraph is about, using only what the question and earlier rounds revealed — never the answer of that hop.
- **Keep provenance honest.** Set `author` to the real model id or person; give the reason. Records written by a model should carry `teacher_model` in their provenance (`add`).
- **Prefer improving the generator** when the same defect repeats across many records: change `ragdoll.dataset.worlds` or the importer, bump its `GENERATOR_VERSION`, and rebuild.

## Teacher rewrites and releases

`python -m ragdoll.dataset.teacher CONFIG` (`kind = "teacher"`) asks a chat model (default: the local reference GGUF) to rewrite template text of `train`/`validation` records — world questions into natural questions, MuSiQue answers into plain sentences — and keeps a rewrite only if `check_question` / `check_answer` find nothing wrong (see the module docstring for the list). Accepted rewrites become `edit` patches in `runs/teacher/<UTC>-<name>/patches.jsonl`; `results.jsonl` keeps every attempt with its problems, so a reviewer can see what was refused and why. `[curate] teacher_run` applies them. The checks are mechanical: they catch invented names, numbers, lost citations, dropped predicates and flipped comparisons, not every change of meaning — review a sample by hand before publishing.

`python -m ragdoll.dataset.synth CONFIG` (`kind = "teacher"` with `[synth]`) writes new step-by-step traces with a teacher model: code draws a chain of facts and proves its queries, the teacher writes the sub-questions, the question and the cited answer, and `counterfactual`/`absent` variants of real-entity chains teach answering from the graph. Its run is a dataset directory (its test split is the ignorance probe) plus `add` patches that `[curate] synth_run` applies. Decomposition rules, worked references and outcomes: [`REASONING.md`](REASONING.md).

`[curate.select]` keeps a stratified subset (`ragdoll.dataset.select`: worlds 35%, MuSiQue 45%, KQA Pro 20% with relation and comparison questions capped at 5% and 4%), and `python -m ragdoll.dataset.release` copies a validated, fully replayed dataset into `datasets/<name>-v<n>/`, the only data the repository commits. Each release has a hand-written data card (`README.md`). The first release, `datasets/agentic-1k-v2`, is built by `configs/agentic-mix.toml` … `agentic-1k-select.toml` → `agentic-1k-recheck.toml` (the replies of the original `agentic-1k-teacher` run, re-checked; the model is asked only for records whose text changed) → `agentic-1k.toml` → `agentic-1k-render.toml` → `release`. Since KQA Pro joined `agentic-mix.toml` (2026-12-12) these configs build a different mix and selection; `agentic-1k-v2` came from them at its publishing commit (`release.json`), so a next release is a new name, never a rebuild of v2. They built [`datasets/agentic-1k-v3`](../datasets/agentic-1k-v3) at its publishing commit (2026-12-12, with KQA Pro; review patch `datasets/patches/agentic-1k-v3-review.jsonl`); the next release after it is again a new name.

## Expanding an existing dataset

`[[curate.parts]]` adds several pools one after the other, each with the settings of
`[curate.expand]` below. [`configs/adapter-dataset.toml`](../configs/adapter-dataset.toml)
builds the training mix this way. Step-by-step traces are drawn evenly over their number
of steps, WordNet traces evenly over question language and task.

`[curate.expand]` draws additional train and validation records from a validated
candidate pool. Set either `pool_dir` or `pool_run` (latest named run).
Pin `pool_version` even with a named run. Selection checks the manifest and
split hashes before sampling. The [OpenCoder mix](FINETUNE.md#mixed-training-with-opencoder)
draws equal shares of code traces with and without relevant pitfalls.
Set `multiplier` for proportional growth.
The curator verifies the SHA-256 of both pool inputs and preserves existing
record IDs, questions and splits. It excludes existing IDs, duplicate base
questions, conflicting leakage groups and MuSiQue twins. The same source and
pattern quotas as `[curate.select]` govern the additions. A split with too few
eligible records fails before the new dataset is written. Each addition has
patch lineage and the manifest records the pool version, hashes and selection.
The parent supplies the test split and the pool test file is never read.

[`agentic-3x.toml`](../configs/agentic-3x.toml) expands `agentic-1k-enriched`
using the archived `agentic-curated` run `709c4e4dd98e51ad`. The pool contains
fictional worlds and examples converted from the official MuSiQue and KQA Pro
training files. The archive was built with `agentic-mix.toml`, rendered with
`agentic-render.toml`, and repaired with `agentic-curate.toml`. The expansion
adds 2,248 records and keeps the v3 test split of 200 records byte-identical.

[`agentic-evidence.toml`](../configs/agentic-evidence.toml) adds 900 fictional
traces to that dataset. Each question has three cases in the same leakage group.

- `evidence_ready` starts with both supporting facts among distractors. The first
  planning action is `answer`.
- `evidence_query` starts with either an anchor or one supporting fact. The
  planner follows a forward or inverse relation, then looks up the requested
  attribute. The answer cites the relation and the attribute.
- `evidence_missing` starts with the same partial context. Its graph omits the
  requested attribute on the correct entity. The answer identifies the missing
  attribute and cites the relationship it established. An exhausted last query
  can end planning directly, matching the runtime stop rule.

Every case includes a different value for the requested attribute on another
entity. The curator adds 774 traces to training and 126 to validation, grouped
by fresh worlds, and keeps the v3 test file byte-identical. SFT export replays
each trace through the runtime planner before tokenization.

### Data aimed at measured mistakes

[`agentic-next.toml`](../configs/agentic-next.toml) adds two kinds of code-generated examples to
`agentic-long`, chosen from the mistakes of the [2026-12-25 checks](FINETUNE.md#full-pass-over-the-data-2026-12-25).
All of those checks used validation data.

- **Search again.** MuSiQue answers often went wrong because one step was never found. A MuSiQue
  search that misses its paragraph used to be dropped, which removed mostly the hard questions.
  With `[render] retry_searches` the missed search stays in the trace, expecting nothing, and a
  second search asks with only the names of the question (`retry_rounds`). No other words are
  added, and a question without a name is still dropped. On the whole MuSiQue train file this
  recovers 2,170 of 6,808 traces that pruning cannot repair ([`musique-retry-*.toml`](../configs/musique-retry-dataset.toml)).
  `[curate.expand] lineage = ["retry."]` picks 1,000 of them for training and 80 for validation:
  almost half have three or four steps.
- **Partly recorded.** Both models invented values for attributes the graph lacks. The world
  pattern `profile` asks for two attributes of one entity. In about two of three questions the
  graph records only one. The answer gives it and says `No fact gives the …` for the other. The
  other third is complete, so a gap is never assumed. It adds 804 training and 96 validation traces.

The result is dataset `acf70d9a81b31e6e`: 9,854 train, 1,544 validation and the unchanged 200 v3
test records. No training group occurs in the validation split of `agentic-long`, so that split's
500-question pool still compares old and new models.

## Next sources (not implemented)

Ordered plan and source references with licence status: [`DATASETS_NEXT.md`](DATASETS_NEXT.md).


From the roadmap document: BREAK/QDMR (decomposition), GrailQA (semantic graph queries, like KQA Pro), ProofWriter and EntailmentBank (deduction over supplied facts), ClariQ/QReCC (clarification and query rewriting), AgentSim/ASQ (agent traces), Faithfulness-QA and ClashEval (counterfactual and conflicting evidence). Each needs a verified licence and an importer in `ragdoll.dataset.importers`; ProofWriter's licence and original file layout could not be confirmed yet.
