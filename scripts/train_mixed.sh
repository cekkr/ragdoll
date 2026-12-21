#!/usr/bin/env bash
# Fresh ROCm/CUDA experiment. Requires the published adapter, full base and
# cheetah server/client (scripts/setup_env.sh). train resets ONLY its reserved
# ragdoll_finetune scratch database, even with init_run. A failed reset stops
# the run. For recovery invoke finetune.train with train.resume_from instead.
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

stage dataset.build contrast-dataset
stage dataset.curate mixed-dataset
stage finetune.sft mixed-sft
if [[ ${1:-} == --cheetah-port ]]; then
  stage finetune.train mixed-train --set "train.cheetah_port=${2:?expected loopback cheetah port}"
  shift 2
else
  stage finetune.train mixed-train
fi
stage finetune.export mixed-export "$@"
stage finetune.evaluate contrast-eval --set name=mixed-pairs-eval --set inference.gguf_run=mixed-export
stage finetune.evaluate agentic-long-eval --set name=mixed-v3-eval --set inference.gguf_run=mixed-export
