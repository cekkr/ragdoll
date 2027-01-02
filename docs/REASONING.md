# Reasoning traces: how questions decompose into graph queries

This is the reference for generating step-by-step reasoning data with a teacher LLM
(`python -m ragdoll.dataset.synth`). It is meant for people and agents who write
generators, review generated records or change the teacher prompts. The worked
examples it cites are code: [`src/ragdoll/dataset/reasoning.py`](../src/ragdoll/dataset/reasoning.py)
(`REFERENCES`). The teacher sees them as earlier conversation turns, and
[`tests/dataset/test_reasoning.py`](../tests/dataset/test_reasoning.py) runs each one
through the checks that generated data must pass. A reference that breaks a rule below
fails the tests.

## 1. Purpose: the model reasons, the graph knows

The fine-tuned model learns a *procedure*: split a question into steps, query the graph
once per step, read what comes back, and answer only from what it read. Facts stay in
the graph (cheetah at runtime). The model must not answer from what it memorized in
pretraining, even when it is sure. In this project that rule is called "LLM ignorance".
Three mechanisms enforce it:

| Where | What | Owner |
| --- | --- | --- |
| Training data | `counterfactual` traces (the graph holds another real value) and `absent` traces (the graph lacks the answer) for real Wikidata entities | `ragdoll.dataset.synth` |
| Inference | `[grounding] strict = true`: an answer that cites nothing, cites outside its context, or names a name or number absent from the question and the cited items is replaced by the refusal | `ragdoll.grounding`, `ragdoll.engine.answer` |
| Evaluation | `parametric_leak`: the answer states the real-world value of a counterfactual or absent record, which its context does not hold | `ragdoll.finetune.metrics` |

## Guided planning and evidence selection

The original v3 runs scored 184 answerable planning traces each, before
direction fallback. In the published 36-hour run, 25 of 36 wrong answers
had all required citations available in the final context. In the later
run, 25 of 42 wrong answers did. On those rows, additional retrieval alone
may add noise. The counts come from `answer_correct = false` grouped by
`context_recall = 1` in the planned predictions for
`20261220T141942Z-agentic-long-eval` and `20261223T043032Z-agentic-72h-v3`.
They include scoring and reference errors like those in the
[validation review](CURRENT_REASONING_SAMPLES.md). The [published model with
direction fallback](FINETUNE.md#planner-direction-fallback-2026-12-23)
remains the baseline.

Set `[planning] guided = true` to generate or serve format 2 plans.
The [example recipe](../configs/guided-synth.toml) uses one to five facts,
up to one extra exploration round, and a final decision. For example,
in the fictional mill graph from `forward-two-hops`, these two plans can
follow one another.

```json
{"action": "query", "note": "The question asks who built Tarnwick Mill. Check its outgoing links.", "queries": [{"op": "about", "entity": "e-tarnwick-mill"}]}
```

The graph identifies Pellam as the location and Oredale Foundry as the
builder. A founding year for Pellam is also in the initial context.

```json
{"action": "query", "note": "The builder link [f-tarnwick-builder] identifies Oredale Foundry. Pellam is the location. Check the builder's founding year.", "discard": ["f-tarnwick-location", "f-pellam-founding-year"], "queries": [{"op": "about", "entity": "e-oredale-foundry"}]}
```

The final `answer` plan can retire the foundry's staffing figure. It
keeps the builder link and the year. If the year is missing, the target
instead identifies the gap and stops. All variants of the chain share
the same initial context and query targets up to the last lookup.

- The synthesizer uses the known endpoint and its type when asking the
  teacher for questions. It composes inverse world questions from typed
  links to preserve direction. A teacher sub-question can enter a note
  only if it passes the short question, vocabulary and predicate checks.
  Otherwise the note describes the lookup using visible information.
  The checked sub-question can still be semantically wrong. Review the
  combined questions and the notes together.
- On an inverse first hop with other outgoing facts to inspect, the
  synthesizer demonstrates switching from the subject to the object
  direction after the first lookup. Each subsequent note can compare
  the chosen link with a competing link just observed. Notes precede
  the query in the supervised completion. They never serve as evidence.
- At inference the GGUF backend constrains guided planning to one JSON
  plan with thinking off. A note can have up to 384 printable characters.
  At most 32 distinct visible item ids may be discarded per round. A
  malformed list ends planning without applying it.
- A bad discard is ignored and logged, and the rest of the plan runs
  (since 2026-12-27). That covers an item outside the context, a cited
  fact about the entity the same reply asks about next, and any item
  cited in the note of an `answer` plan. A cited side fact can still be
  discarded, as the training traces do. The round's `errors` list the
  ignored ids, and the reply still counts against `plan_valid`.
- Discards affect only this request. The next prompt includes retired ids and previous
  queries, and the answer sees only the retained graph context.
- A guided planner gets one chance to change course after a lookup adds
  nothing visible. A second consecutive stall, a batch with no executable
  query, an invalid plan, the round cap or the shared budget ends planning.
  Reordered id lists and equivalent search terms count as repeats.
  The existing direction fallback still runs first.
- Each trace selects its own planning version during replay and token
  export. A mixed dataset can contain both formats. At evaluation and
  inference, the config selects the prompt, so either prompt can be
  measured on the same questions. Keep direction fallback, query limits
  and packing settings consistent. Existing releases and default engine
  settings use format 1.

Run the following from the repository root with the local reference GGUF.
The evaluation commands use the same validation split. Set
`--set inference.gguf_path=/path/to/model.gguf` on both to compare
prompts on a specific exported model.

```bash
.venv/bin/python -m ragdoll.dataset.synth configs/guided-synth.toml
.venv/bin/python -m ragdoll.finetune.sft configs/guided-sft.toml
.venv/bin/python -m ragdoll.finetune.evaluate configs/guided-eval.toml --set name=guided-control --set planning.guided=false
.venv/bin/python -m ragdoll.finetune.evaluate configs/guided-eval.toml
.venv/bin/python -m ragdoll.engine.chat configs/toy-engine.toml --set engine.store=cheetah --set planning.guided=true --set planning.max_rounds=7 --trace
```

Check `synth.json` for the distribution of rounds and total discarded
items. Inspect `discarded_items` and `discarded_citations` in
`predictions.jsonl` alongside context recall, answer correctness,
refusals, query errors and latency. Removing a reference fact is a
selection error even if the answer happens to match. For a promotion
decision use the [matched-control procedure](FINETUNE.md).

### Depth and context selection

The guided recipe cycles through depths 1–5 separately for each source.
Depth 1 looks up a value on the named entity. Depth 5 follows four links
and then looks up a value. To generate only level 5, set both
`synth.min_hops` and `synth.max_hops` to 5. The schedule balances attempts.
Some graphs cannot supply a unique path at a given depth. Check
`by_hops` in `synth.json` for the actual record counts. A reverse lookup
can cost one exploratory round and the final decision costs another,
so the recipe permits seven rounds.

Guided checks look for each predicate in the combined question and
its matching step, and reject sub-questions that name a future endpoint
or answer. For fictional worlds, the generator can rebuild a rejected
question from the link directions and entity types. An explicit teacher
skip still stands. The answer check requires the subject and value or
named object in the text preceding each citation, in chain order. These
are lexical checks. They know common wordings of a link turned around, not
every one. Review the direction and meaning before release.

At serving time, try `--set retrieval.hops=5 --set retrieval.focus=true`.
The engine first tries to resolve a named start and a sequence of
attributes, such as “What is the country of the headquarters city of
the manufacturer of Zorvex-7 relief valve?” It also understands the
guided world's “First find … Then find …” form, including reverse links.
It searches for the exact start entity, reads each neighborhood with
`about` and `get`, and keeps just the path when each step is unique.
The log lists excluded siblings in `retrieval.pruned`. Model discards
remain in their respective rounds. Neither operation modifies the store.

A missing fact, competing answers, a truncated neighborhood, an unsupported
question or a path longer than `hops` or `top_k` falls back to broad retrieval.
That search still has its ordinary ranking and token limits. At depths
4 and 5 it expands at most `max(1, anchors)` entities per hop. The same
request budget covers both attempts and subsequent model planning.
Keep `top_k` and `token_budget` large enough for the full path. The default
engine keeps broad retrieval with one hop and no learned words.

### Deciding when to stop

With `[planning] guided = true` and `stop_on_path = true`, the planner checks
the packed facts before each planning call and after the last allowed query.
It uses the same question parser
as focused retrieval. It follows at most five explicit links, including
the final attribute, and checks direction and any requested entity types.
For a question asking for a device's maker's founding year, the maker
link stays visible even if a plan tries to discard it while asking about
the maker. The round records this under `protected`. Once the founding year
is visible, the engine passes the ordered facts to the normal answer prompt
and records their IDs in `ready_path`. It can do this with zero model planning
rounds. The answer model still has to write and cite its answer.

This check sees only the current context. It cannot rule out a competing
fact elsewhere in the graph. A missing value leaves the next lookup to the
model. An ambiguous path, a mixed document and fact context, translation,
or items that did not fit the token budget disable the shortcut. An `about`
lookup can also return procedures for the subject. They cannot supply a
competing factual edge, so their presence leaves the check enabled. No extra
query is issued. This option defaults off. Keep it off to measure the
model's own stop decisions. Training replay always keeps those decisions.

The guided engine recipe also enables `planning.recover_guided`. This
works independently of the path check and leaves the stop decision to the
model. When a note cites a relation and the model queries one of its
endpoints with `about`, the planner keeps that relation on later turns
if the lookup adds an item to the visible context. A later attempted
discard appears under `protected`. Following a wrong branch can therefore
use up space that a later lookup needs.

An unlisted entity remains an error. When its ID matches a single search
term from the question, the planner can run a text search for it instead.
IDs use ASCII. The planner can restore accents from a unique term in
the question. It skips recovery if two spellings match the same ID.
The search uses the same limit, repeat check and request budget. Inspect
`fallback` for the executed search and `errors` for the original mistake.
Both recovery rules default off. Trace replay disables them so a bad
training target still fails validation.

Use cheetah `7dcb9fc` or later for Unicode retrieval. Both stores
normalize search terms to NFC, keep combining marks with their letters
and give alternate spellings a factor of 0.95 in lexical scoring.
Graph names and evidence keep their original spelling. The planning
grammar still uses ASCII IDs. A text search can use Unicode directly.
The first engine session with layout 3 reloads the configured ragdoll
database to rebuild the index and word counts. Changing the chunk index
setting below also triggers a reload. Use a database reserved for this
graph, as reloading resets it.

For long passages set `[engine] cheetah_complete_chunks = true`. The
server's property index takes only 20 distinct terms and its reference
index also has a limit. With this setting ragdoll stores repeated terms
and terms past the first 20 in cheetah key/value pairs. The search
merges these matches with `GRAPH_RECALL` by chunk ID before computing
BM25. It ignores fuzzy spelling guesses on chunks and keeps Unicode
variants. This adds writes at load time and one read per query term on
graphs with chunks. Each term still has a 512-candidate limit. The
setting defaults off. The guided engine example enables it.

In the first Unicode export, 88 original training records changed.
Replaying their plans and retrieved-answer examples through both
stores produced 79 differences with the default index and four with
the additional index. The four remaining differences were retrieved
answers from KQA Pro and WordNet. This check covered the changed
records before the five [training repairs](FINETUNE.md#passage-readiness-and-checkpoint-selection).

Try the complete path with the reference GGUF and a private cheetah server.

```bash
python -m ragdoll.engine.answer configs/guided-engine.toml \
  'What is the founding year of the manufacturer of Zorvex-7 relief valve?' \
  --set retrieval.focus=true --set retrieval.hops=2 --json
```

The initial retrieval asks cheetah for the links. In the local smoke run,
`retrieval.ready_path` listed `f-zorvex7-maker` and `f-kaltra-founded`.
The answer cited both facts and gave 1987 with zero model planning rounds.

The [readiness recipe](FINETUNE.md#guided-readiness) reuses the train
split's guided synthetic chains. Each group keeps its original trace and
adds three or four views with the same question and interleaved distractors.

| View | First context | Expected behavior |
| --- | --- | --- |
| `evidence_ready` | All links and the requested value | Retire distractors and answer immediately. |
| `evidence_query` | All links except the value | Query the final subject, keep the links and cite the complete path. |
| `bridge` | The value and all links except one interior link | Query from the connected prefix and keep the suffix until the link is verified. |
| `evidence_missing` | Identical to the query view | Make the same lookup, then report the gap and cite the supported prefix. |

Only the last view removes the value fact from the graph. The `evidence_query`
and `evidence_missing` pair has identical planning input and target until
the lookup returns. The additional `bridge` view applies at depths 3–5.
It uses trace pattern `evidence_query` and records `readiness = "bridge"`
in provenance. The seed and parent ID determine the missing link.
The new records use the original leakage group and licence. The parent
record, seed and view are recorded in provenance. No additional teacher
call is needed. Curation writes a new dataset and leaves both held-out
splits unchanged.

### WordNet and learned words

"Qual è il peso di …" and "What is the weight of …" should find the same fact. That is the
graph's job, not the model's: the store learns which words mean the same, and a search for one
of them follows the others.

```bash
scripts/setup_env.sh --skip-venv --skip-gguf --skip-cheetah --with-words   # streams 3 GB, keeps about 300 MB
.venv/bin/python -m ragdoll.engine.answer configs/toy-engine.toml "Qual è il peso di Zorvex-7 relief valve?" \
    --set retrieval.words_file=thirds/datasets/words/words.sqlite3 --json
```

`[retrieval] words_file` names the **word file**: 475,592 concepts from Wiktionary and WordNet,
with English, Italian and Spanish words and their inflected forms (`ragdoll.engine.wordpack`,
157 MB). When the engine opens its store, it teaches it the part the graph can use. cheetah keeps
it as its own [learned words](https://github.com/Geckos-Ink/cheetah#learned-words-synonyms-and-translations)
(`GRAPH_WORDS`) and follows them in `GRAPH_RECALL`. The memory store applies the same rule.

- **It ships with an exported model.** `[export] words_file` copies it next to `model.gguf` with
  its licence notice and records its hash in `export.json`. The model itself does not change:
  point `retrieval.words_file` at the copy to use it.
- **No language to declare.** Questions and model queries stay as they were written, and one
  question may mix languages. `query_language` and `graph_language` matter only for
  [focused paths](#depth-and-context-selection) and private claims, which need one exact predicate
  and `wordnet_dir`.
- **Ambiguity costs.** Two words count as much as the senses they share. Common senses weigh more.
- **The words themselves come first.** A node that says the asked word keeps its full score. If
  any node says it, loose synonyms count far less and exact translations still count in full.
- **WordNet alone** also works, without Wiktionary: `--with-wordnet` and `[retrieval] wordnet_dir`
  (`configs/wordnet-engine.toml`). It finds less and knows few inflected forms.

**Finding facts, measured on 2026-12-27.** 1,166 questions about 12 fictional worlds (1,209 graph
nodes), in English, in Italian and Spanish and in other English words. Translations and
rewordings were written by hand, not taken from the dictionaries. Retrieval only, no model. The table
shows how often the right fact ranks first. Settings were chosen on 12 other worlds.

| Question in | No words, memory | WordNet, memory | Word file, memory | Word file, cheetah |
| --- | ---: | ---: | ---: | ---: |
| English, same words | 100% | 100% | 100% | 100% |
| Italian | 25.4% | 92.4% | 100% | 100% |
| Spanish | 28.5% | 86.9% | 100% | 100% |
| English, other words | 46.6% | 60.3% | 67.8% | 68.8% |

These worlds have few predicates, so expect less on a real graph. On plain English multi-hop
questions the word file is about neutral: over 400 MuSiQue training questions the needed
paragraphs within the first 4, 8 and 16 went from 53.4%, 67.7% and 83.7% to 52.9%, 66.9% and
85.1%. Teaching these worlds takes 1.3 s in memory and 8.3 s on cheetah. A search went from 0.5 to
0.8 ms and from 7.3 to 7.5 ms.

**Comparing sentences.** `GraphStore.compare(text, others)` scores how much texts say the same,
with the same words. Each word looks for itself or its best stand-in in the other text, and
grammatical words count little. Correlation (Pearson) with human scores, on test sets used only
for measuring:

| Test set | Shared words only | With the word file |
| --- | ---: | ---: |
| STS-B test, English | 0.538 | 0.721 |
| STS17 English | 0.723 | 0.800 |
| STS17 Spanish | 0.724 | 0.780 |
| STS17 Spanish–English | 0.055 | 0.612 |
| STS17 Italian–English | 0.119 | 0.629 |

It does not see word order or negation: "the dog bites the man" equals "the man bites the dog".
Retrieval does not use it. As a re-ranker on 400 validation traces it lowered the evidence found
within the first 8 items. The test sets were scored twice, before and after a counting fix for words
spelled the same in two languages. The table shows the second time, and no setting was chosen on them.

Which datasets were used, refused or only measured with, and why:
[word and sentence data](DATASETS_NEXT.md#word-and-sentence-data).

#### WordNet traces

An importer also turns WordNet into lookup questions for training
(`.venv/bin/python -m ragdoll.dataset.build configs/wordnet-dataset.toml`). The
[adapter recipe](FINETUNE.md#adapter-on-a-balanced-mix) adds a few of them to graph and
step-by-step traces, never as a fine-tune of its own. They teach the model to look a word up
in a graph. Learned words do not need them and work with any model.

Setup verifies the SHA-256 of both [NLTK archives](https://github.com/nltk/nltk_data/tree/gh-pages/packages/corpora).
The optional importer uses [Princeton WordNet 3.0](https://wordnet.princeton.edu/license-and-commercial-use)
and two components of [Open Multilingual Wordnet 1.4](https://omwn.org/),
Italian MultiWordNet and Spanish Multilingual Central Repository.
Both components specify [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/)
for these language data in their archive licences. The sources permit
training with their respective conditions. Retain the original notices,
attributions and disclaimer when copying or adapting the data. Each record
stores its sense, source languages, archive digests and notices. No other
language components are imported.

The importer joins lemmas by offset and part of speech. It picks one
task per synset and samples by stable hash. The input must be a single
word of at least eight letters with one indexed sense. This biases the
training sample toward longer words. The graph links that word to the
sense, then to a synonym or translation. The target plan searches for
the input, queries the returned sense, discards its part of speech and
cites both supporting facts. The question and answer use the input
language. The lexical graph stays local to the record. Use separate
held-out questions to measure transfer to other domains.

### Local check on 2026-12-26

With the reference GGUF at `3885219b` and cheetah at `2b3ec835`, the
guided recipe used `synth.worlds_start=131000`, `synth.limit=10`,
`synth.validation_fraction=0.4`, `synth.test_fraction=0.0` and
`name=depth-check`. Dataset `b54aee087c5124c6` contains two plain and
two missing-answer records per depth. All 20 replayed in memory and on
a private cheetah server using the recorded plans. They retired 190
items and kept exactly the cited facts. SFT exported 48 training steps
(including two refusals) and 56 validation steps.

For each of the ten plain records, a fresh cheetah retrieval used the
question and its trace graph without scripted plans, at five hops and
`top_k=8`. The two settings used the same graphs.

| Retrieval | All supporting facts found | Supporting facts found | Items packed |
| --- | ---: | ---: | ---: |
| Broad | 6/10 | 25/30 | 75 |
| Focus enabled | 8/10 | 28/30 | 50 |

Four questions fell back to broad retrieval. Two of those still lacked
a supporting fact. On one five-step question the live GGUF cited all
five facts and returned the correct year with focus enabled. An Italian
weight question over the English toy graph yielded 3.8 kg with its citation.
A Spanish population question found an English private claim only for
its owner. These checks used the query expansion that
[learned words](#wordnet-and-learned-words) have since replaced.

The WordNet recipe produced `f5280359dd30ab69` with 265 synonym and
735 translation records. All 1,000 replayed in memory. Ten sampled
training plans also replayed on cheetah. SFT exported 2,360 training
steps and 644 validation steps. The combined dataset `5610513ee2190f8e`
applied all 20 patches and replayed all 1,020 traces. Its test file
matched the original WordNet test file byte for byte.
These checks cover data quality and
retrieval on small graphs. A new fine-tune and its held-out comparison
are pending.

### Local check on 2026-12-24

The reference GGUF (clone `3885219b`, llama-cpp-python 0.3.38) generated
six chains with `guided-synth.toml`, `synth.worlds_start=100018`,
`synth.limit=6`, `inference.n_ctx=4096` and `name=guided-check`.
The resulting 12 records (dataset `6cb04e4173bcf818`) passed validation.
Scripted replay produced identical planning prompts, round logs and
retained citations in memory and on a private cheetah server. It removed
100 items across the 12 traces. Token export wrote 20 training and
40 validation steps with no omissions.

For a separate live check, the same reference model ran the first two
validation records from that dataset with `guided-eval.toml`,
`eval.limit=2` and `inference.n_ctx=4096`. These records ask the same
question with the final fact present and then withheld. Both runs used
the memory store and direction fallback.

| Planning format | Fact present | Fact withheld | Rounds per request | Seconds, present / withheld |
| --- | --- | --- | ---: | ---: |
| 1, original | Refused with two of three supporting facts | Refused | 3 | 23.2 / 23.0 |
| 2, guided with bounded JSON | Answered and cited all three | Refused | 4 | 47.7 / 54.4 |

Both final runs produced valid plans. The reference model requested zero
discards. It reached the 384-character note cap on its last missing-fact
decision. The two records test the protocol only. They cannot establish
a general accuracy gain, the cost on other machines, or whether a model
trained on the new targets will reliably remove distractors.

## 2. Anatomy of a reasoning chain

A chain is the unit the teacher turns into a question:

```text
start entity ──fact 1──▶ entity 2 ──fact 2──▶ … ──▶ entity k ──value fact──▶ answer
```

- **Start entity**: the only entity the question names, verbatim.
- **Relation facts** (0 to 4; `[synth] min_hops`/`max_hops` count the value fact too):
  each links the current entity to the next. A fact can be followed
  - *forwards*: the current entity is its subject ("the builder **of** Tarnwick Mill");
  - *backwards*: the current entity is its object ("the region **whose capital is** Brisk Harbour").

  Every hop must lead to exactly one entity: in the episode's graph and, for real entities,
  in the whole knowledge base (`KBEpisodes.unique_hop`). An episode keeps only some facts,
  so "the capital of Italy" or "the cast member of a series" can look unique there while
  the knowledge base lists several. Such a question has no single answer in the world.
- **Value fact**: an attribute of the last entity with exactly one value, such as a year,
  a quantity or a name string. Twins of a conflicting fact (`-b`) are never chosen.

Code chooses the chain (`synth.find_chain`). The teacher never chooses facts. It only
words the question and the answer.

## 3. Decomposition rules (what the teacher writes)

The teacher replies with one JSON object:
`{"steps": ["sub-question 1", …], "question": "…"}`, or `{"skip": true}`.

1. **One step per fact, in reasoning order.** Step *i* asks for exactly what fact *i*
   gives, and it builds on the answer of step *i − 1* ("that builder", "that region").
   References: `forward-two-hops`, `three-hops-mixed`.
2. **The question names only the start entity.** Middle entities are described by
   their relation ("the company that built Tarnwick Mill"), never by name. Naming one
   lets the model skip a hop, and the trace would then teach a shortcut.
3. **Backward hops are said the other way round.** For `Velmar Reach | capital | Brisk Harbour`
   followed from Brisk Harbour, write "the region whose capital is Brisk Harbour", not
   "the capital of Brisk Harbour" (reference `inverse-hop`). `synth.asks_reversed`
   refuses the second form, and "who employs X" for someone whose employer is X.
   Relations that hold both ways, such as *spouse*, are free.
4. **Ask for the attribute of the value fact.** Say it in plain words ("founded" for
   *founding year*, "how long" for *length*). `synth.asks_for` accepts the predicate's
   word stems and the synonyms in `_PREDICATE_SYNONYMS`.
5. **Never reveal the answer or add knowledge.** The question may not contain the
   answer, and may not use a capitalised word or a number that is not in the facts.
6. **Skip what nobody would ask** (reference `skip-meaningless`): bookkeeping numbers,
   incidental links, and chains that only make sense when read aloud. Skipping costs
   one chain. Forcing a question teaches nonsense.

## 4. From steps to graph queries (what the model learns to send)

Each step becomes an `about` query. Code computes the rounds with
`synth.query_rounds` or `synth.guided_rounds`. Guided traces may first
explore a competing direction.

| Step | Planning round (training target) | Store call | cheetah command |
| --- | --- | --- | --- |
| forward hop from E | `{"op": "about", "entity": "E"}` | `edges(E, direction="in", relation="subject")` | `GRAPH_NEIGHBORS` (edge type `subject`, paged) |
| backward hop from E | `{"op": "about", "entity": "E", "relation": "object"}` | `edges(E, direction="in", relation="object")` | `GRAPH_NEIGHBORS` (edge type `object`) |
| attribute of the last entity | `{"op": "about", "entity": "E_k"}` | as forward | as forward |
| entity not yet known (not used by synth chains) | `{"op": "search", "text": "…"}` | `search(terms)` | `GRAPH_RECALL` |
| records of found ids | `get` / context assembly | `nodes(ids)` | `GRAPH_NODE_GET ids=a,b,…` (up to 256 per call) |

The original format follows these replay rules. Guided planning adds the exploration and stopping behavior described above.

- Each round's result is computed with `ragdoll.graph_query.reference_ids`, which has
  the same semantics as both stores. The round must return the fact its step needs
  (`expect`), and no result may be cut at `[planning] query_limit` (`max_facts` ≤
  `query_limit`, checked in the config).
- Each round must add an item that is not yet in the context. The engine planner stops
  after a round that adds nothing, so a trace that relied on such a round could not
  replay.
- After the last hop comes `{"action": "answer"}`. In an absent trace, the last
  `about` may find nothing new; the trace then ends there and the refusal follows.
- The first context is an *anchor* fact that names the start entity but is not part
  of the chain, plus distractors: the same attribute on other entities. The model
  therefore cannot answer from the first context and must query.
- `python -m ragdoll.finetune.traces` replays every record through `Planner.plan`. A
  record that does not replay never becomes training data.

## 5. Writing the answer

The teacher writes the answer of the plain variant. References: `forward-two-hops`,
`inverse-hop`, `counterfactual`.

- Write one sentence per chain fact, in chain order, each followed by the fact's id in
  square brackets. Then write one sentence that gives the answer.
- Use only the names and values of the facts, written exactly as the facts write them
  ("312 metre", not "312 m").
- `synth.check_answer` refuses an answer that has other citations, has citations out
  of order, lacks the answer key, has unsupported names or numbers, or states a fact
  the wrong way round (`synth.states_reversed`: "Ardun Arne employs the Valcorpel
  Collective" for `Ardun Arne | employer | Valcorpel Collective`). It uses
  `teacher.check_answer`. After `attempts` refused replies, a template answer is used
  (`answer_writer: template` in provenance).

Answers of the other variants are derived by code:

- **counterfactual**: the teacher's answer with the real value replaced by the graph's
  value, checked again; if that fails, the template is used.
- **absent**: `The context does not contain the answer.`, then what the queries found
  (cited), then `No fact gives the <attribute> of <entity>.` (reference
  `absent-answer`). The answer states nothing from memory.

## 6. Variants and splits

One chain yields up to three records with the same question and the same leakage
group, so all of them land in the same split:

| Variant | Graph | Trace pattern | Answer | `provenance.params.real_answer` |
| --- | --- | --- | --- | --- |
| `plain` | as the source has it | `chain` (`inverse` if a hop goes backwards) | graph value | — |
| `counterfactual` | answer fact holds another real value of the same attribute and unit | `counterfactual` | graph value | the real value |
| `absent` | answer fact removed | `missing` | refusal + what was found | the real value (real entities only) |

World chains (fictional) get `plain` and `absent`. KQA Pro chains (real Wikidata
entities, which the base model may have memorized) get all three. The pairs teach that
an answer changes when the graph changes, and that a missing fact is refused even when
the model knows it. Entities of the evaluation release's test split are excluded
(`[synth] exclude_dir`/`exclude_run`), and the synth run's own test split is a held-out
ignorance probe.

Record ids are `sy.s<seed>.<episode>.<variant>.<n>`. Episode numbers start at zero in
every batch, so give each batch its own seed. Batches written before generator
version 5 have no seed in their ids, and two of them can clash.

## 7. Checks and outcomes

Each chain writes one line to `results.jsonl`, with every teacher reply and the
problems found in it. Its `outcome` is one of:

| Outcome | Meaning |
| --- | --- |
| `ok` | records written |
| `no_chain` | no chain of the drawn length in this episode |
| `skipped_truncated`, `skipped_expect`, `skipped_stops`, `skipped_no_anchor` | the planner rules of §4 cannot hold for this chain |
| `skipped_note`, `skipped_missing_link` | the guided note exceeds its limits or its supporting link is unavailable |
| `teacher_skipped` | the teacher replied `{"skip": true}` |
| `question_rejected` | no reply passed the question checks of §3 |

On 2027-01-02 the direction checks were run on two batches written without them.
They flagged 2 of 742 guided chains and 24 of 1,166 older-format chains, including all 23
questions that a review had found.

Read the rejected replies before changing a check. A check loosened to accept more
replies also accepts the leaks it was there to catch.

## 8. Extending the references

- Add a `Reference` to `REFERENCES` for each new rule you want the teacher to follow,
  and add it to `QUESTION_EXAMPLES` or `ANSWER_EXAMPLES` in `synth` if it should be
  shown. Bump `REFERENCES_VERSION`. `SYNTH_PROMPT_VERSION` includes it, so records
  name the prompt they came from.
- Keep references fictional, except where the lesson is the conflict with the real
  world (`counterfactual`).
- New shapes (comparisons of two chains, procedures with a branching condition, a
  `search` step for an entity the question only describes) need a chain sampler, the
  matching `query_rounds` rules and a reference before generated data uses them.
