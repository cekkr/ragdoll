#!/usr/bin/env bash
# Test a new GGUF against a baseline GGUF: every test runs both models with this checkout, so
# the difference is the model and not the code. A test that breaks does not stop the others.
#
#   scripts/test_model.sh NEW.gguf BASELINE.gguf [--name NAME] [--reuse-baseline] [--limit N] [--set KEY=VALUE ...]
#
# Tests (compared with ragdoll.finetune.compare, question by question):
#   v3          agentic-1k-v3 test split, the release gate
#   guided      step-by-step questions, test split of the latest guided-synth run
#   wordnet     WordNet lookups, test split of the latest wordnet dataset
#   validation  500 validation questions of the latest agentic-long dataset
# --name NAME         names the runs NAME-<test> (default: candidate)
# --reuse-baseline    take the latest baseline-<test> runs instead of scoring the baseline again;
#                     the comparison notes it when they came from other code
# --limit N           only the first N questions of each test: to try the script out, not to judge
# --set KEY=VALUE     passed to every evaluation
# Needs the venv active (or PYTHON=...). Trains nothing. Use one GPU job at a time.
# Exit: 0 all tests ran and the v3 gate passed, 1 the gate failed, 2 a test could not run.
set -euo pipefail

usage() { sed -n '2,/^set /p' "$0" | sed '$d; s/^# \{0,1\}//'; }
absolute() { printf '%s/%s\n' "$(cd -- "$(dirname -- "$1")" && pwd)" "$(basename -- "$1")"; }

models=() overrides=() name=candidate reuse=no limit=
while (( $# )); do
  case $1 in
    -h|--help) usage; exit 0 ;;
    --name) name=${2:?--name needs a value}; shift 2 ;;
    --reuse-baseline) reuse=yes; shift ;;
    --limit) limit=${2:?--limit needs a number}; shift 2 ;;
    --set) overrides+=(--set "${2:?--set needs KEY=VALUE}"); shift 2 ;;
    -*) echo "unknown option $1" >&2; exit 2 ;;
    *) models+=("$1"); shift ;;
  esac
done
if (( ${#models[@]} != 2 )); then usage >&2; exit 2; fi
if [[ $name == baseline ]]; then echo "--name baseline is taken by the baseline's runs" >&2; exit 2; fi
for model in "${models[@]}"; do
  [[ -f $model ]] || { echo "no such model file: $model" >&2; exit 2; }
done
new=$(absolute "${models[0]}") base=$(absolute "${models[1]}")
[[ -z ${RAGDOLL_RUNS_DIR:-} ]] || { mkdir -p "$RAGDOLL_RUNS_DIR"; RAGDOLL_RUNS_DIR=$(cd -- "$RAGDOLL_RUNS_DIR" && pwd); export RAGDOLL_RUNS_DIR; }
cd "$(dirname "$0")/.."
runs=${RAGDOLL_RUNS_DIR:-$PWD/runs}/eval
python=${PYTHON:-python}

# The newest run directory called NAME (they start with a UTC timestamp), or nothing.
latest() {
  local found='' dir
  for dir in "$runs"/*Z-"$1"; do [[ -f $dir/metrics.json ]] && found=$dir; done
  printf '%s\n' "$found"
}

# score NAME MODEL CONFIG [settings]: a failed evaluation must not leave an older run to compare.
score() {
  local run=$1 model=$2 config=$3 before
  shift 3
  before=$(latest "$run")
  echo "Scoring $run"
  "$python" -m ragdoll.finetune.evaluate "configs/$config.toml" --set "name=$run" \
    --set inference.gguf_run= --set "inference.gguf_path=$model" "$@" \
    ${overrides[@]+"${overrides[@]}"} && [[ $(latest "$run") != "$before" ]]
}

broken=() gate=passed
run_test() {
  local label=$1 config=$2 status=0 gated=()
  shift 2
  [[ $label != v3 ]] || gated=(--gate)
  if [[ $reuse == no || -z $(latest "baseline-$label") ]]; then
    score "baseline-$label" "$base" "$config" "$@" || { broken+=("$label"); return 0; }
  fi
  score "$name-$label" "$new" "$config" "$@" || { broken+=("$label"); return 0; }
  echo "Comparing $label"
  "$python" -m ragdoll.finetune.compare "$(latest "baseline-$label")" "$(latest "$name-$label")" \
    ${gated[@]+"${gated[@]}"} || status=$?
  case $status in
    0) ;;
    1) gate=failed ;;
    *) broken+=("$label") ;;
  esac
}

draw=(--set eval.limit=500 --set eval.draw=0)
if [[ -n $limit ]]; then
  overrides=(--set "eval.limit=$limit" ${overrides[@]+"${overrides[@]}"})
  draw=(--set eval.pool=)  # a random draw needs at least 50 questions
fi

run_test v3 agentic-long-eval
run_test guided guided-eval --set eval.split=test
run_test wordnet guided-eval --set eval.dataset_run=wordnet --set eval.split=test
run_test validation agentic-checkpoint-eval "${draw[@]}"

if (( ${#broken[@]} )); then echo "Could not run: ${broken[*]}" >&2; fi
if [[ " ${broken[*]-} " == *" v3 "* ]]; then gate="not measured"; fi
echo "v3 gate: $gate"
if (( ${#broken[@]} )); then exit 2; fi
[[ $gate == passed ]]
