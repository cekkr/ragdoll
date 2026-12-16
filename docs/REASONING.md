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

## 2. Anatomy of a reasoning chain

A chain is the unit the teacher turns into a question:

```text
start entity ──fact 1──▶ entity 2 ──fact 2──▶ … ──▶ entity k ──value fact──▶ answer
```

- **Start entity**: the only entity the question names, verbatim.
- **Relation facts** (1 to 2; `[synth] min_hops`/`max_hops` count the value fact too):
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
   "the capital of Brisk Harbour" (reference `inverse-hop`).
4. **Ask for the attribute of the value fact.** Say it in plain words ("founded" for
   *founding year*, "how long" for *length*). `synth.asks_for` accepts the predicate's
   word stems and the synonyms in `_PREDICATE_SYNONYMS`.
5. **Never reveal the answer or add knowledge.** The question may not contain the
   answer, and may not use a capitalised word or a number that is not in the facts.
6. **Skip what nobody would ask** (reference `skip-meaningless`): bookkeeping numbers,
   incidental links, and chains that only make sense when read aloud. Skipping costs
   one chain. Forcing a question teaches nonsense.

## 4. From steps to graph queries (what the model learns to send)

Every step becomes one planning round with one `about` query. The round is computed by
code (`synth.query_rounds`), not written by the teacher:

| Step | Planning round (training target) | Store call | cheetah command |
| --- | --- | --- | --- |
| forward hop from E | `{"op": "about", "entity": "E"}` | `edges(E, direction="in", relation="subject")` | `GRAPH_NEIGHBORS` (edge type `subject`, paged) |
| backward hop from E | `{"op": "about", "entity": "E", "relation": "object"}` | `edges(E, direction="in", relation="object")` | `GRAPH_NEIGHBORS` (edge type `object`) |
| attribute of the last entity | `{"op": "about", "entity": "E_k"}` | as forward | as forward |
| entity not yet known (not used by synth chains) | `{"op": "search", "text": "…"}` | `search(terms)` | `GRAPH_RECALL` |
| records of found ids | `get` / context assembly | `nodes(ids)` | `GRAPH_NODE_GET ids=a,b,…` (up to 256 per call) |

These rules make every trace provable:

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
  of order, lacks the answer key, or has unsupported names or numbers. It uses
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

## 7. Checks and outcomes

Each chain writes one line to `results.jsonl`, with every teacher reply and the
problems found in it. Its `outcome` is one of:

| Outcome | Meaning |
| --- | --- |
| `ok` | records written |
| `no_chain` | no chain of the drawn length in this episode |
| `skipped_truncated`, `skipped_expect`, `skipped_stops`, `skipped_no_anchor` | the planner rules of §4 cannot hold for this chain; the teacher was not asked |
| `teacher_skipped` | the teacher replied `{"skip": true}` |
| `question_rejected` | no reply passed the question checks of §3 |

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
