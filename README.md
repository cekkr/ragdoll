# ragdoll

RAG LLM model fine-tuning: a small LLM (reference: `Qwen/Qwen3.5-9B`, run locally
as a `Q4_K_M` GGUF) fine-tuned to retrieve complex information and procedures
from a knowledge graph.

The Python package lives in `src/ragdoll/`:

- `ragdoll.dataset` — dataset generation and validation
- `ragdoll.finetune` — fine-tuning and evaluation
- `ragdoll.engine` — graph queries, retrieval and the request interface

The knowledge graph backend candidate is
[cheetah](https://github.com/Geckos-Ink/cheetah), cloned into `thirds/cheetah/`.

Status: early (environment, local GGUF inference, knowledge-graph format, dataset
pipeline and baseline evaluation; no training or retrieval engine yet). See [ROADMAP.md](ROADMAP.md) for the plan and
[AGENTS.md](AGENTS.md) for the contributor/agent reference.

## Quick start

Requires git, git-lfs and Python >= 3.11.

```bash
scripts/setup_env.sh              # .venv + cheetah submodule + Q4_K_M GGUF (~5.7 GB)
scripts/setup_env.sh --with-base  # also the BF16 base for fine-tuning (~19.3 GB)
scripts/setup_env.sh --help
```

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

Checks: `.venv/bin/pytest -q` (offline); `.venv/bin/pytest -q --run-model` also
loads the local GGUF.
