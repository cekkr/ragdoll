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
