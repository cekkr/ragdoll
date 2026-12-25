# Probes: validation that checks itself

A probe asks the model a series of short questions about one small piece of the
knowledge graph. The model answers in JSON, one entry per part, and code compares
each entry with the graph. No judge model and no reviewer are needed.

Probes are composed for the step being checked, from the facts the training run had
answered from by then. They sit next to the held-out evaluation
([`docs/FINETUNE.md`](FINETUNE.md)) and do not replace it: a probe about a trained fact
measures whether something was learned and kept, not whether the model is better than
another on unseen data.

They are not the *ignorance probe*, which is the test split of a synth run
([`docs/REASONING.md`](REASONING.md)).

## An example

```text
1. What is the home town of Martacor Argor?
2. What is the river of that settlement?
3. What is the mean depth of that river?
```

The reference model answered, in a run on 2026-12-24:

```json
{"answers": [
  {"facts": ["f-martacor-argor-home-town"], "value": "Ricor"},
  {"facts": ["f-ricor-river"], "value": "Wensalgor River"},
  {"facts": [], "value": null}
]}
```

The graph says `27 m` for part 3. The report shows two right parts, and `lookup` as the
cause of the wrong one: the model stopped querying before it had the river's facts.

## What is asked

Each group of training or validation records brings a small graph. `ragdoll.probes.compose`
builds seven kinds of probes from it:

| Kind | Parts | Tests |
| --- | --- | --- |
| `chain` | follow two or three links | multi-hop lookup |
| `compare` | the same attribute of two entities, then which is larger | two lookups and a comparison |
| `link` | the same relation of two entities, then whether they match | indirect connection |
| `bridge` | two links from each of two entities, then whether they meet | connection that no single fact states |
| `holders` | everything whose relation points to an entity, then how many | inverse lookup, complete lists |
| `profile` | several attributes of an entity, one of which the graph may lack | separating known from unknown |
| `values` | everything recorded for one attribute, then a count or whether the values agree | conflicting evidence |

A part is stored as an operation on the graph, not as an answer. The expected answer is
computed from the graph that is loaded. Probes that become ambiguous in the larger shared
graph, whose answer appears in the question, or that one query cannot answer
(`[planning] query_limit`) are dropped.

## Only what was learned by then

The trainer draws its batches from a seeded stream, so the examples of the first N steps can
be listed exactly. `ragdoll.finetune.exposure` replays that stream and finds, for every
fact, the first and last step that taught it. "Taught" means that the model was trained on
an answer that rests on the fact. Seeing it in a prompt is not enough.

| Slice | Facts | Question it answers |
| --- | --- | --- |
| `old` | last taught before the recent steps | is it kept? |
| `new` | at least one first taught in the recent steps, all of them taught | was it picked up? |
| `unseen` | from the validation split, in no trained prompt | does the skill transfer? |

`recent_share` sets the recent steps (the last 20% by default). A fact taught early and
again recently is in neither `old` nor `new`. A resumed run continues the history of the
run it resumed, also after a change of data, and the steps of a warm start count as older
than step 1. The test split is never read.

The replay was checked against the real threefold training run of 2026-12-13. Its log has no
example ids, but the time of a step depends on the tokens in its batch. The replayed batches
predict the 980 step times that had no validation next to them (rank correlation 0.987),
batches drawn with another seed do not (-0.03 and -0.01).

New runs write `train_data.json` when they start. Older ones are read from `train.json`.
If the data were exported on another machine, name the local copies in `copies`. They are
matched by run name, else by dataset version. Steps whose data cannot be found are listed
in the report as `missing_history`. What only those steps taught is unknown, so `unseen` may
then hold facts the model did see.

## One graph for old and new facts

The graphs behind all slices, plus background ones up to `graph_nodes`, are loaded into
one store, by default a private cheetah server. Old, new and unrelated facts then compete
in every search. Two graphs that contradict each other are not loaded together.

Before any model runs, every query the probes need is executed and compared with the
result computed from the graph itself: `about` for each lookup, `path` for the links of
`chain`, `link` and `bridge`, and `search` for each entity name. A difference is reported
under `store.wrong` and the command exits with 1. Probes use the database `ragdoll_probe`,
never the serving or training one.

## Run it

Check the graph store only (no model):

```bash
.venv/bin/python -m ragdoll.finetune.probe configs/probe-learned.toml --set probe.store_only=true
```

Probe the exported model of a training run:

```bash
.venv/bin/python -m ragdoll.finetune.probe configs/probe-learned.toml --set probe.train_run=agentic-long-train --set inference.gguf_run=agentic-long-export
```

`--set probe.step=N` picks another step. It must match the model that is loaded: `old` and
`new` describe the training run, so they say something about a model only if that run made
it. The report reads the `export.json` next to the model file and prints a note when the
model comes from another run or step, or when there is no such file.
`--set probe.closed_book=true` also asks every probe without the graph, which shows what the
model answers from memory.

Ask another model the same questions on the same graph, and see what changed:

```bash
.venv/bin/python -m ragdoll.finetune.probe configs/probe-learned.toml --set probe.train_run= --set probe.repeat_run=probe-learned --set inference.gguf_run=other-export --set name=probe-other
```

During training, point the checkpoint scorer at a config that has both `[eval]` and
`[probe]`, such as
[`configs/agentic-probed-checkpoint-eval.toml`](../configs/agentic-probed-checkpoint-eval.toml).
Every scored checkpoint then gets new probes about what it had learned by its step, and a
quarter of the previous scoring's probes again (`repeat_share`). The entry in
`checkpoint_scores.jsonl` gets a `probes` field with the results per slice and the numbers of
probes `kept`, `lost`, `learned` and `still_wrong`. Probing takes extra time in every scoring
(not yet measured on the training machine): lower `per_slice` if a scoring outlasts its
interval. Choosing the checkpoint to export still
depends on validation loss alone.

## Questions worded by a supervisor

Composed questions name each relation as the graph does ("What is the designer of
Norcor-63?"). A model that only matches words can answer those. A supervisor model can word
them differently beforehand ("Who designed Norcor-63?"):

```bash
.venv/bin/python -m ragdoll.dataset.probes configs/probe-wordings.toml
```

```bash
.venv/bin/python -m ragdoll.finetune.probe configs/probe-learned.toml --set probe.wording=both --set probe.wordings_run=probe-wordings
```

The supervisor sees the questions only. It never sees, writes or grades an answer. A wording
is kept if it names the same entity, asks for the same relation in the same direction, still
asks for every entry where a list is expected, and adds no name, number or negation. With
`wording = "both"` every probe is asked both ways, and `agreement` says how often the two
replies match. Worded probes come from a fixed dataset, so only those whose facts fit a slice
at the probed step are used: word a few hundred.

## Read the report

`runs/eval/<UTC>-<name>/` holds `graph.json`, `probes.jsonl`, `probe_answers.jsonl` (reply,
retrieval trace and score of every probe) and `probe_metrics.json`. Metrics are given for all
probes and per slice, kind and source:

| Metric | Meaning |
| --- | --- |
| `solved` | probes with every part right, with a 95% interval |
| `parts_correct` | right parts |
| `parts_reasoned` | right parts whose earlier parts are right too |
| `consistent` | counts, comparisons and yes/no parts that follow from the model's own earlier answers, right or wrong |
| `found` | parts whose facts retrieval put into the context |
| `cited` | parts that are right and name exactly the facts they rest on |
| `absent_recognized` | attributes the graph lacks, answered `null` |
| `right_without_evidence` | right although the facts were not in the context |

A wrong part has one cause: `store` (the graph store returned something else), `earlier` (an
earlier part was wrong), `lookup` (the facts were never found), `answer` (the facts were
there and the answer is still wrong) or `format` (no usable JSON).

In the reply grammar (format 3) a value starts with a letter, a digit or a negative number. A
model that wants to write a bare number is forced into quotes and otherwise puts a symbol first:
`}, {` in format 1, `> 1676` in format 2. On the same 118 probes that alone cost the published
model 5 in format 2. Runs of different formats are not compared: `repeat_dir` refuses one of
another format.

Names are compared without case, punctuation and leading articles. Numbers are compared as
numbers (a unit may be left out, not changed), dates as `1988-06-09` or `1988/6/9`, and
lists regardless of order.

## First results (2026-12-24)

The threefold fine-tune at its exported step 500, then the unmodified reference model on the
same 30 probes, ten per slice, over one cheetah graph of 1,113 facts (Apple M1 Pro):

| Solved probes | old | new | unseen | all |
| --- | ---: | ---: | ---: | ---: |
| Threefold fine-tune | 9/10 | 9/10 | 8/10 | 26/30 (70-95%) |
| Reference model | 9/10 | 10/10 | 8/10 | 27/30 (74-97%) |
| Threefold fine-tune, without the graph | 0/10 | 0/10 | 0/10 | 0/30 (0-11%) |

- cheetah returned the right result for all 98 queries, each with a median near 1 ms or less.
- The two models cannot be told apart on 30 probes. This is no evidence that the fine-tune
  helps or harms here.
- Without the graph the fine-tune gave no graph fact correctly, trained or not. Facts stay in
  the graph, as intended.
- All of the fine-tune's errors begin with a lookup that was never made, in `chain` and
  `bridge` probes. It answered `null` there. The reference model instead filled in wrong names
  in the `bridge` probe and invented one value the graph lacks.
- The reference model as supervisor worded 25 of 30 probes acceptably. Nine of them fitted the
  probed step. The fine-tune gave the same answers to both wordings on seven of the nine.

## Limits

- Only records with entity facts can be probed: fictional worlds, KQA Pro and synth
  traces. MuSiQue (text excerpts), code tasks and dated histories are left out.
- The reply format is fixed by a grammar, and no model has been trained on it. Scores are
  comparable between models and steps, not with the metrics of `ragdoll.finetune.evaluate`.
- With 12 probes per slice the 95% interval is about 25 points to each side near 50%. Raise
  `per_slice` before reading small differences.
- `bridge` is rare in the training graphs: most of them are too small for four links that
  meet.
