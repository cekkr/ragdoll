# RAGdoll

RAGdoll learns from explicit user statements and dated documents in a
local evidence journal. It can compare sources, cite disagreements and
show how a conclusion changed over time. Its local language model learns
to query a knowledge graph and recognize when the evidence falls short.

[Try real-time learning](docs/LEARNING.md) with
`.venv/bin/python -m ragdoll.engine.chat configs/history-engine.toml`.
Type `:learn My favorite color is green.` and ask `What is my favorite color?`.
Entries are private by default. For factual comparisons, approved
high-priority publications outrank individual opinions. For personal
questions, RAGdoll uses the current user's account. An explicit update
takes effect without retraining. The feature is opt-in and uses a narrow
set of question forms or structured filters.

The current fine-tunes use `Qwen/Qwen3.5-9B` and run locally as
`Q4_K_M` GGUF files.

The Python package lives in `src/ragdoll/`:

- `ragdoll.dataset` — dataset generation, import, validation and curation
- `ragdoll.finetune` — fine-tuning and evaluation
- `ragdoll.engine` — graph queries, retrieval and the request interface

Two reviewed dataset releases of 1,000 query-trace records each are committed:
[`datasets/agentic-1k-v2/`](datasets/agentic-1k-v2) (fictional worlds and MuSiQue)
and [`datasets/agentic-1k-v3/`](datasets/agentic-1k-v3) (also KQA Pro); read a
release's data card before using it. Each record carries its own licence: the
fictional-world records are Apache-2.0, the MuSiQue-derived ones CC BY-SA 4.0
because they contain Wikipedia text, the KQA Pro-derived ones CC BY-SA 4.0;
the repository's Apache-2.0 licence does not cover them.

The knowledge graph backend is [cheetah](https://github.com/Geckos-Ink/cheetah),
a git submodule in `thirds/cheetah/` (an in-process store is available too).

The engine includes document ingestion, graph retrieval with model-driven query
planning, an interactive chat CLI, and a local HTTP API. The ROCm training
pipeline saves recovery checkpoints and exports the best adapter by validation
loss. See the [roadmap](ROADMAP.md) and [contributor reference](AGENTS.md).

## Latest ROCm results

The [545-step mixed experiment](docs/FINETUNE.md#rocm-results-for-the-opencoder-mix)
added OpenCoder and checked generated gold answers and refusals during
checkpoint selection. V3 gold accuracy recovered from 83.25% to 86.39%
(published 86.91%). False refusals fell from five to one. The candidate
passed all tests on 28 of 32 planned programming tasks, up from two for
the published model. It refused 52 answerable evidence questions and
failed the validation guard. **The published model stays in place.**

For a fresh run, see the [training wrapper](scripts/train_mixed.sh)
and [cheetah reset rules](docs/FINETUNE.md#fresh-training-and-cheetah).
Reserve `ragdoll_finetune` for disposable training data.

The 36-hour fine-tune is the current choice for local inference. On the v3
held-out split it is the first fine-tune that passes the regression gate
against every earlier model, the quantization-matched control included
(planned citation precision 1.3 points below it, tolerance 2).

| Model on the v3 test split | Gold-context answer correctness | Planned answer correctness | Planned citation precision | Planned citation recall |
| --- | ---: | ---: | ---: | ---: |
| Quantization-matched control | 59.69% | 44.02% | 97.34% | 41.12% |
| Reference GGUF | 61.78% | 47.83% | 91.41% | 51.54% |
| Threefold fine-tune | 85.86% | 72.83% | 93.90% | 88.86% |
| Sixth synth fine-tune | 83.77% | 77.17% | 95.47% | 90.99% |
| 36-hour fine-tune | 86.91% | 80.43% | 96.07% | 92.30% |

It was trained from the base model on LLM-guided step-by-step traces over
fictional worlds and KQA Pro facts, MuSiQue and KQA Pro query traces, and
refusals without context. Asked without context about the held-out entities of
its own synth batch, it refused all 200 questions.
[Training and evaluation details](docs/FINETUNE.md#36-hour-run-from-the-base-model-2026-12-20)

## Reading a book

The model can read a whole book in order, note the situation at each point and answer
questions with the chapter and line numbers it relied on.
[The 500-question test on *Peter Pan*](docs/READING.md)

## Quick start

Requires git, git-lfs and Python >= 3.11.

```bash
scripts/setup_env.sh              # .venv + cheetah submodule + Q4_K_M GGUF (~5.7 GB)
scripts/setup_env.sh --with-base  # also the BF16 base for fine-tuning (~19.3 GB)
scripts/setup_env.sh --help
```

To see what this checkout can run and how to add what is missing: `.venv/bin/python -m ragdoll.doctor`.

Coding tasks and classic mistakes: `scripts/setup_env.sh --with-opc-sft` downloads OpenCoder
programming tasks (MIT) for `code` traces that look up a function's signature, examples
and the known mistakes it risks in the graph. With `[pitfalls] check`, the engine catches
those mistakes in its own answers and revises them. A reviewed mistake becomes a new entry
in the pitfall catalogue without retraining. See [`docs/CODE.md`](docs/CODE.md).

### Use the fine-tuned model

Install the Hugging Face `hf` CLI, then run the following from the repository
root. The optional download fetches the 36-hour fine-tune (~5.7 GB) from
`rikicecchi/ragdoll` at a pinned revision and checks its SHA-256. The example
uses the in-memory graph store.
[Model files](https://huggingface.co/rikicecchi/ragdoll/tree/c865d075e32352e9af9247be9850f011076f3f58/best-qwen-3.5-fine-tuned) ·
[Hugging Face CLI installation](https://huggingface.co/docs/huggingface_hub/en/guides/cli#installation)

```bash
scripts/setup_env.sh --extras dev,gguf --with-pretrained --skip-gguf --skip-cheetah
RAGDOLL_REFERENCE_GGUF="$PWD/thirds/ragdoll/best-qwen-3.5-fine-tuned/RAGdoll-Qwen3.5-9B-Q4_K_M.gguf" \
  .venv/bin/python -m ragdoll.engine.chat configs/toy-engine.toml
```

### Guided planning

[Generate and evaluate deeper query traces](docs/REASONING.md#guided-planning-and-evidence-selection)
with short retrieval notes and request-local removal of irrelevant facts.
To try the experimental protocol, append `--set planning.guided=true --set planning.max_rounds=7`
to the chat command. The published model was trained on the original protocol, which remains the default.

The [depth settings](docs/REASONING.md#depth-and-context-selection) support one to five
facts per chain. Enable `retrieval.focus` to keep just the evidence on an unambiguous
path. With a [word file](docs/REASONING.md#wordnet-and-learned-words) the graph store learns synonyms
and translations, so questions in English, Italian and Spanish find the same facts.

### Develop and evaluate

Local inference smoke test (installs llama-cpp-python, which compiles llama.cpp):

```bash
scripts/setup_env.sh --skip-model --extras dev,gguf
.venv/bin/python -m ragdoll.smoke      # writes runs/smoke/<timestamp>-gguf-smoke/
```

Toy end-to-end run (fictional knowledge graph → dataset → baseline evaluation):

```bash
.venv/bin/python -m ragdoll.dataset.build configs/toy-dataset.toml
.venv/bin/python -m ragdoll.finetune.evaluate configs/toy-eval.toml
```

Query-trace datasets (the model learns to ask the graph instead of answering from
memory; see [docs/DATASETS.md](docs/DATASETS.md), including how agents improve them):

```bash
.venv/bin/python -m ragdoll.dataset.build configs/worlds-dataset.toml   # fictional worlds + traces
.venv/bin/python -m ragdoll.finetune.traces configs/worlds-render.toml  # replay -> training conversations
.venv/bin/python -m ragdoll.dataset.curate configs/worlds-curate.toml   # apply patch files -> new version
```

Probes (what did the model learn, and did it keep it? short questions with JSON answers
that code checks against the graph, see [docs/VALIDATION.md](docs/VALIDATION.md); needs a
finished or running training run):

```bash
.venv/bin/python -m ragdoll.finetune.probe configs/probe-learned.toml --set probe.store_only=true  # the graph store alone
.venv/bin/python -m ragdoll.finetune.probe configs/probe-learned.toml                              # and the model
```

Fine-tuning on the release `agentic-1k-v3`, on a ROCm or CUDA machine (token-exact
training data → LoRA → GGUF → comparison with the unmodified model; full runbook
in [docs/FINETUNE.md](docs/FINETUNE.md)):

```bash
.venv/bin/python -m ragdoll.finetune.sft configs/agentic-1k-sft.toml
.venv/bin/python -m ragdoll.finetune.train configs/agentic-1k-train.toml --check
.venv/bin/python -m ragdoll.finetune.train configs/agentic-1k-train.toml
.venv/bin/python -m ragdoll.finetune.export configs/agentic-1k-export.toml
.venv/bin/python -m ragdoll.finetune.export configs/agentic-1k-control-export.toml
.venv/bin/python -m ragdoll.finetune.evaluate configs/agentic-1k-finetuned-eval.toml
.venv/bin/python -m ragdoll.finetune.evaluate configs/agentic-1k-control-eval.toml
```

Toy engine run (KG + documents → retrieval → answer with citations):

```bash
.venv/bin/python -m ragdoll.engine.ingest configs/toy-engine.toml
.venv/bin/python -m ragdoll.engine.retrieval_eval configs/toy-retrieval.toml
.venv/bin/python -m ragdoll.engine.answer configs/toy-engine.toml "What happens if Pump P2 trips?"
.venv/bin/python -m ragdoll.engine.chat configs/toy-engine.toml    # one question per line
.venv/bin/python -m ragdoll.engine.serve configs/toy-engine.toml   # JSON API on 127.0.0.1:8765
```

```bash
curl -s localhost:8765/v1/answer -H 'Content-Type: application/json' \
  -d '{"question": "When was the maker of the Zorvex-7 relief valve founded?"}'
```

Checks: `.venv/bin/pytest -q` (offline); `--run-model` also loads the local GGUF,
`--run-cheetah` starts a local cheetah server (built by `scripts/setup_env.sh`,
needs Go >= 1.24).
