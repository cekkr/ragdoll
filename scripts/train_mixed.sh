#!/usr/bin/env bash
# Fresh ROCm/CUDA experiment. Requires the published adapter, full base and
# cheetah server/client (scripts/setup_env.sh). train resets ONLY its reserved
# ragdoll_finetune scratch database, even with init_run. A failed reset stops
# the run. For recovery invoke finetune.train with train.resume_from instead.
# Pass --guarded first to include code and paired validation. Build the
# pinned opc-sft-dataset first (docs/FINETUNE.md). Code is never run here.
# Optional --cheetah-port PORT selects a local server with this DB reserved.
# Remaining arguments apply to export, e.g. --set export.bf16_scratch_dir=/dev/shm.
set -euo pipefail
cd "$(dirname "$0")/.."

stage() {
  local module=$1 config=$2
  shift 2
  echo "Starting $module"
  python -m "ragdoll.$module" "configs/$config.toml" "$@"
  echo "Completed $module"
}

recipe=mixed
if [[ ${1:-} == --guarded ]]; then
  recipe=guarded
  shift
fi
stage dataset.build contrast-dataset
if [[ $recipe == guarded ]]; then
  stage dataset.curate guarded-graph
fi
stage dataset.curate "$recipe-dataset"
stage finetune.sft "$recipe-sft"
if [[ ${1:-} == --cheetah-port ]]; then
  stage finetune.train "$recipe-train" --set "train.cheetah_port=${2:?expected loopback cheetah port}"
  shift 2
else
  stage finetune.train "$recipe-train"
fi
stage finetune.export "$recipe-export" "$@"
stage finetune.evaluate contrast-eval --set "name=$recipe-pairs-eval" --set "inference.gguf_run=$recipe-export"
stage finetune.evaluate agentic-long-eval --set "name=$recipe-v3-eval" --set "inference.gguf_run=$recipe-export"
if [[ $recipe == guarded ]]; then
  stage finetune.evaluate opc-sft-eval --set name=guarded-code-eval --set inference.gguf_run=guarded-export \
    --set eval.limit=32 --set inference.max_tokens=512
fi
