# ragdoll

RAG LLM model fine-tuning: a small LLM (reference: `Qwen/Qwen3.5-9B`, run locally
as a `Q4_K_M` GGUF) fine-tuned to retrieve complex information and procedures
from a knowledge graph.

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

Status: early (environment, local GGUF inference, knowledge-graph format, dataset
pipeline, baseline evaluation, document ingestion, graph retrieval with model
query planning, a chat CLI and a local HTTP API). The first full-size ROCm run
completed training, export and held-out evaluation. See the
[run results](docs/FINETUNE.md), [roadmap](ROADMAP.md) and
[contributor reference](AGENTS.md).

## Quick start

Requires git, git-lfs and Python >= 3.11.

```bash
scripts/setup_env.sh              # .venv + cheetah submodule + Q4_K_M GGUF (~5.7 GB)
scripts/setup_env.sh --with-base  # also the BF16 base for fine-tuning (~19.3 GB)
scripts/setup_env.sh --help
```

To see what this checkout can run and how to add what is missing: `.venv/bin/python -m ragdoll.doctor`.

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
