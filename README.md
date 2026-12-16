# RAGdoll

RAGdoll trains a local language model to query a knowledge graph, cite its
evidence, and recognize when the graph cannot answer. The current fine-tunes
use `Qwen/Qwen3.5-9B` and run locally as `Q4_K_M` GGUF files.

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

The threefold fine-tune is the current choice for local inference. On the v3
held-out split it beat the quantization-matched control on answer correctness
and citation recall. Its planned citation precision still missed the control's
regression gate.

| Model on the v3 test split | Gold-context answer correctness | Planned answer correctness | Planned citation precision | Planned citation recall |
| --- | ---: | ---: | ---: | ---: |
| Quantization-matched control | 59.69% | 44.02% | 97.34% | 41.12% |
| Reference GGUF | 61.78% | 47.83% | 91.41% | 51.54% |
| Threefold fine-tune | 85.86% | 72.83% | 93.90% | 88.86% |
| Evidence-sufficiency fine-tune | 83.25% | 74.46% | 91.40% | 87.68% |

The evidence-sufficiency fine-tune chose the right behavior across all three
evidence conditions on 42 of 42 matched validation questions, up from 6 of 42.
It missed the prior model's held-out citation precision and gold-context
answer correctness gates. The threefold model also led retrieval validation at
88.48% answer correctness with the 24-item limit.
[Training and evaluation details](docs/FINETUNE.md#rocm-results-2026-12-16)

## Quick start

Requires git, git-lfs and Python >= 3.11.

```bash
scripts/setup_env.sh              # .venv + cheetah submodule + Q4_K_M GGUF (~5.7 GB)
scripts/setup_env.sh --with-base  # also the BF16 base for fine-tuning (~19.3 GB)
scripts/setup_env.sh --help
```

To see what this checkout can run and how to add what is missing: `.venv/bin/python -m ragdoll.doctor`.

### Use the fine-tuned model

Install the Hugging Face `hf` CLI, then run the following from the repository
root. The optional download fetches the threefold fine-tune (~5.7 GB) from
`rikicecchi/ragdoll` at a pinned revision and checks its SHA-256. The example
uses the in-memory graph store.
[Model files](https://huggingface.co/rikicecchi/ragdoll/tree/81c864310a7a933d7ac40b1b41117b64743fa515/best-qwen-3.5-fine-tuned) ·
[Hugging Face CLI installation](https://huggingface.co/docs/huggingface_hub/en/guides/cli#installation)

```bash
scripts/setup_env.sh --extras dev,gguf --with-pretrained --skip-gguf --skip-cheetah
RAGDOLL_REFERENCE_GGUF="$PWD/thirds/ragdoll/best-qwen-3.5-fine-tuned/RAGdoll-Qwen3.5-9B-3x-Q4_K_M.gguf" \
  .venv/bin/python -m ragdoll.engine.chat configs/toy-engine.toml
```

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
