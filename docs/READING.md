# Reading a book

A long text is harder than a set of facts. The same question has another answer in
chapter 5 than in chapter 15, and a passage alone does not say where the story stands.
This test gives the model a whole book, *Peter Pan*, and asks 500 questions about it.

## What a passage knows

With `[engine] positions = true` every passage records its chapter and its lines in the file.
With `[reading]` the model also reads the book from start to end, a few passages at a time,
and keeps a note: the place, who is there, what happens, and what is true for now but may
change. Each passage keeps the note of its moment. The context then shows:

```text
[doc-peter-pan.c002] Excerpt from "Peter Pan", Chapter I. PETER BREAKS THROUGH, lines 73-81
(at this point: in 14; with Wendy, Mrs. Darling; …): All children, except one, grow up. …
```

(one line in the prompt). Search covers the chapter and the note too, so "in chapter 4" and
"when Hook was captain" can find a passage that says neither. Answers name the chapter and
lines of each cited passage.

- **A note is the model's text, not the book's.** Names and numbers it cannot have read are
  removed by code. A note can still be wrong, so the context marks it.
- The model never sees later passages while it writes a note, so no note tells what
  comes next.
- The text file has no pages. Lines are counted as an editor shows them.
- Contexts with a place use context format 2. The published model was trained on format 1.
- `Procedure:` sections are not extracted when `positions` is on.
- Use the memory store for long passages. Cheetah indexes only the first few dozen words of a
  chunk ([why](../AGENTS.md#cheetah-indexes-a-bounded-number-of-terms-per-node)): on the 22
  answerable validation questions it found the evidence for 55%, the memory store for 82%.

## Run it

Needs the fine-tuned model (`scripts/setup_env.sh --with-pretrained`) and, to judge, the
reference model.

```bash
.venv/bin/python -m ragdoll.dataset.build configs/peter-pan-dataset.toml   # questions, seconds
.venv/bin/python -m ragdoll.engine.reading configs/peter-pan-reading.toml  # the model reads
.venv/bin/python -m ragdoll.finetune.evaluate configs/peter-pan-eval.toml  # it answers
.venv/bin/python -m ragdoll.finetune.judge configs/peter-pan-judge.toml    # a judge grades
```

For your own book, point `[engine] documents` at the file and run the reading step. Then
load its graph in any engine config with `[engine] kg_run = "<reading run name>"`.

## How an answer is scored

- **Judge:** the unmodified reference model compares each answer with the expected answer.
  Right answers in other words count. It is somewhat too strict ([how far to trust it](#results)).
- **Keys:** the answer contains the expected words. Too strict for `explain`, too lenient for
  `order`.
- **Refusals:** 39 of the 500 questions have no answer in the book. Only a refusal is right.
- **Found:** whether the passage with the evidence was in the context at all
  (`context_recall`). It separates a search that missed from an answer that failed.
- **Closed book:** the same questions without any context. *Peter Pan* is famous, so some
  answers could come from memory.

## Results

Measured 2026-12-29 with the published 36-hour model on the 500 `test` questions (question set
`be559c409294583e`, 95% intervals in brackets).

| Setup | Right, by key (461 answerable) | Right, by judge (all 500) | Seconds per question |
| --- | ---: | ---: | ---: |
| Chapter, lines and reading notes | 72.0% [68–76] | 66.1% [62–70] | 14.4 |
| Chapter and lines only | 67.2% [63–71] | 61.2% [57–65] | 10.6 |
| No book | 0% (refused all) | – | 0.6 |
| No book, unmodified reference model | 6.1% [4–9] | 5.3% | 0.6 |

**The answers come from the book, not from memory.** Without it the fine-tuned model always
refuses, and the reference model, which does try, gets 28 of the 461 right.

**The reading notes help.** Question by question they gain 49 answers and lose 27 by key
(p = 0.015), and gain 64 and lose 39 by judge (p = 0.018). About half of the gains come from
finding more of the evidence. Reading the book took 30 minutes, once.

By kind, with the notes:

| Kind | Questions | By key | By judge |
| --- | ---: | ---: | ---: |
| `fact`: one detail | 224 | 84% | 81% |
| `explain`: why or how | 138 | 64% | 57% |
| `state`: true at that moment | 46 | 54% | 54% |
| `infer`: joins several places | 22 | 55% | 41% |
| `change`: before and after | 19 | 42% | 32% |
| `order`: what came first | 12 | 83% | 50% |
| `none`: not in the book | 39 | 67% refused | 64% |

Where the answers fail:

- **The passage was not found.** For 100 of the 461 answerable questions no needed passage was
  in the context, and 82 of those answers are wrong. This is the largest cause.
- **The passage was there and was misread:** 66 answers.
- **The answer closes with the wrong part.** The model often answers in two steps ("Long Tom; …
  Barbecue. The answer is Barbecue"). In 11 answers the right one is there and the last line
  names another. The judge let 4 of them pass.
- **It invents an answer** to 13 of the 39 questions that the book does not answer.

**How far to trust the judge.** The key check and the first judge run disagreed on 52 answers.
All 52 were read by hand (by Claude, not by a person): the judge was wrong on 22, almost always
too strict on these. It rejected right answers for citing another passage than the reference, which it
could not check. Judge prompt 2 leaves citations out when the judge sees no context. The total
stays the same (66.3% before, 66.1% now), 25 verdicts changed, and 17 of the 52 are still
wrong. The true score with notes is probably a little higher than the
judge's, up to about 70%.

## Limits

- One book. The questions and expected answers were written by one language model (Claude)
  and checked by code against the quoted text, not by a person.
- The judge is the model the fine-tune started from. It makes mistakes.
- Settings were chosen on 24 questions, which is few.
