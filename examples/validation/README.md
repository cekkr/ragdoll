# Readiness validation panel

The [100-question panel](readiness-100.json) fixes the questions and order for
paired readiness checkpoint comparisons. Its dataset is `c95735a6fddd81b6`.
The runner checks the validation file's SHA-256 and verifies each record ID
and question against that dataset. The file contains questions and source
metadata. The validated dataset supplies the trace graphs and reference
answers at evaluation time.

The first 10 questions are the original diagnostics. The next 60 supply
10 examples from each of six groups, and the final 30 add five per group.
The groups are guided synthesis, legacy synthesis, worlds, MuSiQue, KQA Pro
and WordNet. The additions were ordered by a seeded hash of record IDs,
selected without using prediction outcomes and restricted to distinct
leakage groups and questions across the full panel. Identifiers beginning
with `kq.train` refer to the source dataset split. Ragdoll assigns those
records to its own validation split. Use this panel for evaluation only.

Each entry preserves the original record licence and provenance reference.
Fictional questions come from ragdoll worlds and synthesis. Imported or
adapted questions are attributed to [MuSiQue](https://github.com/StonyBrookNLP/musique),
[KQA Pro](https://github.com/shijx12/KQAPro_Baselines),
[Princeton WordNet](https://wordnet.princeton.edu/) and
[Open Multilingual Wordnet](https://omwn.org/).

Use the [readiness-100 config](../../configs/readiness-100.toml) with the
[checkpoint comparison command](../../docs/FINETUNE.md#fixed-100-question-readiness-panel).

# Long MuSiQue questions

[`musique-long.json`](musique-long.json) lists 206 MuSiQue questions whose answer takes three
(177) or four (29) passages. It exists because the readiness panel has only 17 MuSiQue
questions, too few to see a small change. Use it for validation only, never for training,
examples in prompts or prompt tuning.

| | Questions |
| --- | ---: |
| From MuSiQue's dev file | 154 |
| From its train file (groups that seed 11 puts in validation) | 52 |
| With invented names, so memory cannot help | 94 |
| Different last steps (the same final sub-question at most 6 times) | 81 |

**How they were chosen.** Candidates share no single-hop question with any training set of
this project or with the `agentic-1k-v2` and `-v3` test splits. Then every question, its
reasoning steps and its answer were read by hand, before any model answered them. 160 of 346
were left out in that reading, and close variants of accepted questions were added after the
same reading:

| Left out because | Questions |
| --- | ---: |
| the answer is the United States (many spellings, guessable) | 48 |
| the reference is a phrase that correct wordings would miss | 36 |
| the passages do not support the reference | 33 |
| several answers are right | 20 |
| two things of one name are confused | 14 |
| the question cannot be understood | 9 |

No question is in the readiness panel. 12 are also in the validation split of the `passage-*`
and `musique-reasoning` datasets, which training runs use for their validation loss.

**The file does two jobs.** The importer converts exactly the listed records
(`[[dataset.imports]] records`) and stops if one is missing or its question changed.
Evaluation then checks the built dataset against the recorded version `75f1e67d166db839` and
checksum. Records are CC BY-SA 4.0, attributed in `origin` ([MuSiQue](https://github.com/StonyBrookNLP/musique),
paragraphs from Wikipedia). Commands and baseline:
[docs/DATASETS.md](../../docs/DATASETS.md#validation-set-of-long-musique-questions).
