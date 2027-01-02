# Coding tasks and classic mistakes

ragdoll follows the same split for programming as for facts. The weights learn how to look up a task and write code. The graph holds what a task needs and which classic mistakes to avoid: the function's signature, example calls and a catalogue of known mistakes ("pitfalls"). A mistake found in production becomes a pitfall in the catalogue. Every engine started on that catalogue then retrieves the pitfall and can intercept it in its own answers, without retraining.

## Remembering corrections and Python examples

A reviewed lesson can change what the next engine session retrieves without changing model weights. For example, a failed import might teach a recovery rule and also contain a useful Python expression. The correction and expression get independent IDs, so the model can cite either one. The graph is usable immediately. The optional training traces teach the planner how to look up similar lessons.

### Review a failure

Start with a handwritten JSON line, or draft candidates from ordinary request logs. Run these commands from the repository root with the virtual environment active.

```bash
python -m ragdoll.dataset.requests runs/engine/SESSION --reason pitfall \
  --kg examples/pitfalls/python-pitfalls.json --lesson-drafts runs/drafts.jsonl \
  --out runs/worklist.jsonl
```

Use the catalogue or engine graph that served the request. With a matching pitfall, the draft includes the catalogue mistake and fix, and any fenced Python from the revised answer. Without a catalogue match, review the failed answer and supply the fix. Omit `--reason pitfall` to include other flagged failures. Redacted learning sessions are skipped. The worklist uses the first flagged request per normalized question.

Treat drafts as private. Discard incorrect revisions, remove personal data and secrets, and verify the source, licence, and permission to use the material for training. Never use held-out questions or evaluation failures. Save approved lines in `runs/reviewed.jsonl`. A draft starts with `reviewed=false` and an empty licence, both of which block synthesis. This example is fictional.

```json
{"id":"batch","split":"train","reviewed":true,"topic":"Zimra batch imports","source":"Fictional example v1","licence":"Apache-2.0","trigger":"A Zimra batch import stopped after a timeout.","wrong_answer":"Restart the entire Zimra batch from the first row.","mistake":"Restarting the entire batch duplicates rows.","fix":"Resume from the amber checkpoint using the last confirmed row.","python":"with open(path) as stream:\n    rows = [line.strip() for line in stream]"}
```

Keep all seven metadata fields through `trigger`. Include a `mistake` and `fix` pair, a `python` snippet, or both. Use a unique ID of up to 64 letters, digits, dots, underscores or hyphens, starting with a letter or digit. Keep prose on one line per field, at most 500 characters. Wrap inline code such as `items[0]` in backticks to distinguish it from a citation.

### Build and load the graph

Save this as `runs/review.toml`. Paths resolve relative to the TOML file.

```toml
name = "review"
kind = "teacher"

[synth]
sources = ["lessons"]
lesson_path = "reviewed.jsonl"

[planning]
guided = true
```

Run `python -m ragdoll.dataset.synth runs/review.toml`. This mode needs no teacher or model weights. It accepts reviewed train rows only. The optional `limit` counts input rows. World generation, chain variants and split fractions do not apply. Each piece produces a trace starting with the trigger, querying the visible entity with `about`, then citing its mistake and fix or rule and example. All pieces share the input's leakage group and source. The run writes the normal dataset and curation patches, plus `kg.json` after validation.

Save the following as `runs/recall.toml`, replacing `RUN` with the printed teacher run directory name.

```toml
name = "recall"
kind = "engine"

[engine]
lesson_graphs = ["teacher/RUN/kg.json"]
store = "cheetah"
cheetah_database = "review_demo"
```

```bash
python -m ragdoll.engine.answer runs/recall.toml "How should I recover a Zimra batch import after a timeout?"
python -m ragdoll.engine.answer runs/recall.toml "Show the list comprehension used by Zimra batch imports, with a citation."
```

The default private server loads a fresh copy from the graph file. For reuse across sessions set `cheetah_port` to an existing server's port. **Reserve a database exclusively for this engine.** A changed graph resets that database and reloads the complete configured graph. Retain the graph files. To add lessons, list multiple disjoint graphs alongside the existing KG, or rebuild the reviewed file and replace the old path. Restart the engine. Duplicate IDs fail ingestion. These lessons participate in normal retrieval. Automatic code interception still requires a validated pitfall catalogue.

Python parsing never executes the snippet. It extracts the first example of up to 800 characters for each recognized construct, including nested comprehensions, generators, iteration, context managers, exception handling, await, pattern matching and lambdas. It also indexes short undecorated top-level functions and classes by name, using the first docstring line when available. Other short snippets stay together. Input is capped at 32,000 characters. Examples can depend on surrounding names. Reviewers remain responsible for correctness. This method recognizes syntax and preserves supplied knowledge. It cannot infer arbitrary algorithm semantics.

### When the model checks its own answer

Setting `engine.lesson_graphs` enables an extra check on ordinary graph answers. The engine considers up to four corrections from visible items and the first 24 ranked hits. It fetches their triggers, mistakes and fixes with one bounded `get` query, respecting planner discards. A unique best trigger must match at least two distinct content words and 40% of its terms, or match the question exactly. Write a short trigger with distinctive words for the failure conditions. This lexical heuristic may miss paraphrases or match an unrelated question.

Before drafting, the engine adds the matched evidence only when it fits alongside all existing context. The same local model then compares the draft with the recorded failure and prevention step. It can keep the draft, refuse, or replace it with a correction citing both the mistake and fix. A malformed revision, a truncated revision or an unknown citation yields the standard refusal. If the review prompt would exceed the available budget the draft stands. A citation check alone cannot establish correctness.

The API and request log include `lesson_review` with the selected fix, prompt version and outcome when a review is attempted. Review adds at most one generation. Pitfall interception and strict grounding still run afterwards. Private evidence decisions bypass this path. No inference call approves new knowledge.

### Exporting fine-tuning examples

Guided synthesis produces three views per piece. In the first, the planner looks up the mistake or rule, follows its newly visible link to the fix or example, and stops. A second view starts with complete support and teaches an immediate stop. A third removes the final fact from the trace graph. Its first two decisions match the positive example until the lookup fails, then it teaches a refusal. Only the complete graph is served. Legacy planning keeps one lookup per piece.

For a reviewed correction, optionally include a short `wrong_answer` containing the actual failed draft. It stays in training provenance and never becomes a serving fact. With `lesson_reviews = true`, SFT renders two more train steps using the inference review prompt. The model learns to correct that draft and to return `KEEP` for the supported answer. The failure description alone does not count as a wrong answer.

Save this as `runs/review-sft.toml`, substitute the same directory name, and run `python -m ragdoll.finetune.sft runs/review-sft.toml`.

```toml
name = "review-sft"
kind = "finetune"

[sft]
dataset_dir = "teacher/RUN"
splits = ["train"]
deduplicate_train = true
lesson_reviews = true
```

This exports tokens. For training with validation, mix the train patches into a dataset with independent held-out groups and use the [fine-tuning runbook](FINETUNE.md). Keep the lesson source graph out of held-out tasks that would expose the answers.

In a local smoke check on 2027-01-02, the reference GGUF (repository commit `3885219b6810b007914f3a7950a8d1b469d598a5`) retrieved the amber checkpoint instruction and duplicate-row warning with separate citations. The second answer reproduced the list comprehension and cited `lesson-batch.list-comprehension.example`. In a separate check with two supplied drafts, the model corrected a restart instruction and kept the correct recovery step. The example exported nine records and 26 deduplicated training steps including two review decisions. These checks cover one fictional case without a comparative evaluation.

## Pieces

| Piece | Owner | What it does |
| --- | --- | --- |
| Pitfall catalogue | [`examples/pitfalls/python-pitfalls.json`](../examples/pitfalls/python-pitfalls.json), [`ragdoll.pitfalls`](../src/ragdoll/pitfalls.py) | A KG JSON file of `pitfall` entities (23 Python mistakes) with the facts `applies to`, `mistake`, `fix`, `detection pattern`, `wrong example`, `right example` and an optional `risk pattern` |
| Code traces | [`ragdoll.dataset.opcsft`](../src/ragdoll/dataset/opcsft.py) | Turns OpenCoder `educational_instruct` tasks into `query_trace` records with pattern `code` |
| Code harness | [`ragdoll.code`](../src/ragdoll/code.py) | Reads fenced code from answers. Optionally runs it against `assert` tests in a child Python. This is not a sandbox. |
| Interception | [`ragdoll.engine.answer`](../src/ragdoll/engine/answer.py) with `[pitfalls] check` | Checks the code in each answer against the catalogue. On a hit, the engine adds the pitfall's facts to the context and asks for a revision. |
| Production learning | `python -m ragdoll.engine.pitfalls add`, request worklist reason `pitfall` | Grows the catalogue from reviewed failures |
| Scoring | `ragdoll.finetune.metrics.score_code`, `[eval] execute_code`, `[eval] pitfalls` | `tests_passed`, `code_correct` (opt-in execution) plus `code_entry_point` and `pitfall_free` |

## The pitfall catalogue

Each pitfall is one entity of type `pitfall`. Its facts (ids `<pitfall id>.<predicate slug>`) all cite the catalogue's source:

- `applies to`: when the mistake can happen. This is the fact that retrieval and the first context of a code trace show.
- `mistake`: what goes wrong. `fix`: what to do instead. These are what an answer cites.
- `detection pattern`: a Python regular expression (`re.MULTILINE`) that finds the mistake in code. Comments are blanked before matching.
- `wrong example` / `right example`: code. The two characters `\n` stand for a line break.
- `risk pattern` (optional): matches code that could make the mistake, whether or not it does. The importer uses it to choose the pitfalls a task looks up.

`ragdoll.pitfalls.catalogue_problems` checks that the catalogue is sound:

- every pattern compiles;
- every pattern catches its own wrong example;
- no pattern fires on any right example in the catalogue;
- every risk pattern matches both of its examples.

The engine refuses an unsound catalogue (`IngestError`), and so does `add`. Detection is lexical. It catches what a reviewer could write down as a pattern, and it cannot prove that code is correct.

## Code traces from OpenCoder

Source: [`OpenCoder-LLM/opc-sft-stage2`](https://huggingface.co/datasets/OpenCoder-LLM/opc-sft-stage2), revision `7d28f40d579edd7c24402d17d0c7639f991e6f8d`, MIT (dataset card front matter). Download it with:

```bash
scripts/setup_env.sh --skip-venv --skip-model --skip-cheetah --with-opc-sft
scripts/setup_env.sh --skip-model --extras dev,code   # pyarrow, to read the Parquet files
```

The script fetches the files into `thirds/datasets/opc-sft-stage2/`, which git ignores, and checks each checksum. Only `educational_instruct` is imported: 118,278 tasks with an entry point and `assert` tests. `package_instruct` (170,943 rows, generated from pydoc seeds) is downloaded for the planned API-documentation graph and not imported yet. `evol_instruct` and `mceval_instruct` are copies of other datasets and are not downloaded.

For each task, the importer builds a small graph:

- the function entity `fn-<entry point>`;
- its `signature` fact (from the reference solution's `def`, read with `ast`);
- `visible_tests` (2) `example` facts (an `assert` without `assert`);
- the facts of up to `MAX_PITFALLS` (2) catalogue pitfalls whose risk pattern matches the reference solution, plus 2 distractor pitfalls.

The first context holds the signature and the `applies to` facts. The trace makes one round of `about` queries (the function, then each risked pitfall) and then answers. The answer is the reference code followed by sentences that cite the signature, the examples and each fix. The tests that are not shown stay in `provenance.params.tests` as hidden tests.

The importer skips a task in these cases (outcomes in the manifest): no entry point, no tests, code too long or containing a code fence, example too long, a syntax error, a pitfall caught in the reference solution itself, or a trace that fails `reference_ids`. With `execute = true` it also skips tasks whose reference solution fails its own tests. This option executes dataset code, so it is off in the example config.

Leakage groups join tasks that share a function name or the same instruction text (union-find), so a renamed copy of a task never crosses splits. The common names join into one large group: `opc-fn-a` holds 15% of the full file (728 of the 4,944-task sample). That group is leakage-safe but lands entirely in one split; with seed 13 it falls in train.

Verified 2026-12-21: `configs/opc-sft-dataset.toml` (5,000 sampled tasks) gave 4,944 code traces (train 3,240, validation 647, test 1,057) in about 15 s, with validation clean (0 errors, 0 warnings), dataset `d6b9403d8085cf65` (~33 MB). The tasks lost to the checks were: 21 examples too long, 7 without an entry point, 3 code too long, and 25 with a catalogued mistake in the reference solution. 1,361 traces look up one or two pitfalls (`sort returns none` 534, `none equality` 216, list changed during iteration 211, and others). `configs/opc-sft-render.toml` replays every trace: 9,720 / 1,941 / 3,171 training steps. Scanning all 118,278 reference solutions (text only, not run) found a catalogued mistake in 742. These were mostly `== None` (197), mutable defaults (172), `is` with a literal, bare `except`, `type(x) ==` and float equality.

### Learning and validation

The [mixed training run](FINETUNE.md#mixed-training-with-opencoder)
uses 80 train and 16 validation tasks from this version, with equal
numbers of plain and pitfall tasks. Each contributes two planning steps
and a cited answer. The assertion list in provenance is for evaluation.
Only the example calls chosen by the importer appear in the graph.

For code evaluation, read the metrics in this order.

- `code_correct` measures the fraction of tasks passing **all** assertions.
  `tests_passed` averages the fraction passed per task. Missing code scores
  zero on both. Both require explicit execution.
- `code_entry_point` checks for the requested top-level function in
  compilable Python without running it. Evaluation takes the Python
  fences first. It also accepts an unfenced answer if the entire response
  compiles and defines that function. It never repairs or trims prose.
- `pitfall_free` checks extracted code against the catalogue and excludes
  answers without code. Always check its denominator.
- General `answer_correct` checks the function-name answer key. A stub
  or quoted signature can satisfy it. Use the functional scores to
  judge whether a solution works.

`configs/opc-sft-eval.toml` enables static checks. For an explicitly
authorized functional evaluation on an isolated machine, use a trusted
Python-compatible wrapper. It receives `-I -c` and the test runner,
reads JSON from stdin and must return the runner's output. Point
`eval.code_python` at an absolute executable path. Failure to start that
executable never falls back to local execution.

```bash
python -m ragdoll.finetune.evaluate configs/opc-sft-eval.toml \
  --set inference.gguf_run=guarded-export --set eval.limit=32 \
  --set inference.max_tokens=512 --set eval.execute_code=true \
  --set eval.code_python=/absolute/path/to/isolated-python
```

## Running code (`ragdoll.code`)

`run_tests(code, tests, timeout=, memory_mb=)` runs the code and each `assert` in a child `python -I`:

- in a fresh temporary working directory;
- with an empty environment and a wall-clock timeout;
- with `RLIMIT_CPU`, `RLIMIT_AS` and no core dumps (POSIX).

This guards against mistakes, not attacks. The child can still read files, use the network and start processes. Run untrusted code only in a container or VM. Execution is always opt-in (`[[dataset.imports]] execute`, `[eval] execute_code`), and the engine never executes code.

## Intercepting mistakes in the engine

With `[pitfalls] check = true` (example: [`configs/pitfalls-engine.toml`](../configs/pitfalls-engine.toml)), `[engine] pitfalls` merges the catalogues into the engine graph and the engine checks each answer:

1. The engine takes the Python in the answer's fenced blocks (`python`, `py` or untagged) and runs `ragdoll.pitfalls.detect` on it.
2. If it finds a hit, the pitfall's `applies to`, `mistake`, `fix` and `right example` facts are added to the context. The model then gets the revision prompt (`build_revision_messages`, `REVISION_FORMAT_VERSION` 1): the context, the question, the draft and one line per hit (name, fix id, line, text).
3. The engine repeats this up to `max_revisions` times (1–3). It answers with the last revision and records the outcome in `EngineAnswer.pitfalls`:
   - `found`: hits per draft;
   - `drafts`: in the request log and with `trace`;
   - `revisions`;
   - `remaining`: hits in the final answer.

Citations and strict grounding ignore code. Fenced blocks and inline spans are not read for `[id]` citations, and grounding checks only the prose (`GROUNDING_VERSION` 3). Code such as `items[0]` is therefore not mistaken for a citation, and a function name is not treated as an ungrounded name.

## Learning a mistake in production

1. Review request logs: `python -m ragdoll.dataset.requests runs/engine/<run> --reason pitfall` lists answers in which the engine caught a mistake. Each entry shows the pitfall ids and the number of revisions. Other reasons (`refused`, `error`, …) list answers that went wrong in other ways.
2. Describe a new mistake with `python -m ragdoll.engine.pitfalls add CATALOGUE --name … --applies-to … --mistake … --fix … --pattern REGEX --wrong CODE --right CODE [--risk REGEX]`. The command refuses a pitfall that would make the catalogue unsound. Otherwise it replaces the file atomically and raises the catalogue's version by one.
3. Restart the engines: catalogues are read at start. From then on, retrieval finds the pitfall, planning can query it, and the interception check uses it.
4. To move the skill into the weights, rebuild the code dataset on the new catalogue. Its traces then look the pitfall up, and the model learns to cite its fix.

`python -m ragdoll.engine.pitfalls check CATALOGUE FILE…` (or `--answer` for Markdown answers) prints the hits as JSON lines. `list` and `validate` show and check a catalogue.
