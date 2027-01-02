# Fine-tuning on the committed release (ROCm / CUDA runbook)

This is how to train the reference model on [`datasets/agentic-1k-v3`](../datasets/agentic-1k-v3) on a machine with an AMD (ROCm) or NVIDIA (CUDA) GPU, turn the result into a GGUF the engine loads, and measure it against the unmodified model on the release's held-out test split. Every step is a ragdoll CLI with a tracked config. Every output lands in a run directory with its provenance.

```text
datasets/agentic-1k-v3 ──sft──▶ token ids ──train──▶ LoRA adapter ──export──▶ model.gguf ──evaluate──▶ metrics ──compare──▶ table
(train+validation)       (llama.cpp tokenizer)     (BF16 base, GPU)       (merge, convert, Q4_K_M)   (test split)    (vs reference)
```

## What makes the result trustworthy

- **Token-exact training data.** `ragdoll.finetune.sft` replays every record through the engine planner and renders each step with the chat template embedded in the reference GGUF. It then tokenizes with llama.cpp, the tokenizer inference uses. Training consumes those ids directly, so the model trains on exactly the token sequence it will see and produce at inference, with thinking off.
- **Loss only on what the model writes.** Each step is one example: the prompt (system, context, entities, queries already run, question) carries no loss. The completion (a canonical JSON plan, or the cited answer) followed by `<|im_end|>` carries all of it. Long contexts cost no vocabulary-sized logits (`logits_to_keep`).
- **The test split stays unseen.** `[sft]` refuses the `test` split. The release's test split is MuSiQue *dev* plus unseen worlds, and it is what `evaluate` scores.
- **Parity is checked, not assumed.**
  - `train` stops if the base model's Hugging Face tokenizer differs from the llama.cpp ids on the parity samples.
  - `export` writes the training chat template into the merged model, so the GGUF keeps it.
  - `export` then verifies the final GGUF: architecture, end-of-turn id and template are the SFT run's, and every parity sample tokenizes to the training ids.
- **Same evaluation, same settings.** [`configs/agentic-1k-finetuned-eval.toml`](../configs/agentic-1k-finetuned-eval.toml) differs from the baseline config [`configs/agentic-1k-v3-planning-eval.toml`](../configs/agentic-1k-v3-planning-eval.toml) only in the model. `compare` refuses runs on different dataset versions or splits.
- **Quantization-matched control.** The reference GGUF was quantized by a third party with an importance matrix; ragdoll's exports are not, so they lose a little more to quantization. The unmodified base therefore goes through exactly the same export (`[export] control = true`). The fine-tuned model is compared with that control first, which isolates the effect of training; the comparison with the reference GGUF is reported next to it.

Verified on 2026-12-10 on the development Mac. That machine is 16 GB, so it cannot hold the BF16 base: everything below was verified except a full-size training run.

- The SFT export of the release: 2,795 train and 401 validation steps of `agentic-1k-v2`, none left out; on 2026-12-12 the same for `agentic-1k-v3` (2,715 and 390, none left out, base tokenizer parity on all 24 samples).
- 407 real prompts from 100 records render byte-identically with the GGUF template and with the base model's `chat_template.jinja` (Hugging Face `apply_chat_template`, thinking off). The two templates differ only in tool-call rendering and in how the `enable_thinking` test is written; ragdoll uses neither difference.
- Base tokenizer parity on all 24 samples.
- The LoRA target regex on the real checkpoint's module names. Built on the meta device without weights, it matches 200 modules (40.1M parameters at `r = 16`).
- Training, adapter saving and merging on a tiny random model of the same architecture (`tests/finetune/test_train.py`).
- GGUF verification against the reference file.
- The whole chain on a tiny Qwen3.5 built with the real tokenizer and template files: sft → 2 training steps → fine-tuned and control exports through llama.cpp `62e9a6c` (`--with-llama-cpp` build) → Q4_K_M → verification → loading and generating with the engine's `GGUFModel`. This is the `model` test `test_train_and_export_tiny_model_with_real_tokenizer`.

The first full-size run finished on 2026-12-13 on a 16 GB RX 7600 XT (`gfx1102`, ROCm 10.1, PyTorch 2.14.0, bitsandbytes 0.51.0). The offline NF4 preflight `20261212T214146Z-agentic-1k-rocm-check` matched all 24 tokenizer samples, covered 200 LoRA modules and ran two optimizer steps on 6,315 tokens in 46.0 seconds. Peak GPU allocation was 11.8 GiB in the check and 12.0 GiB in training.

Run `20261212T214251Z-agentic-1k-train` finished 340 steps in 8 hours 20 minutes, including validation and adapter saving. Step 150 had the lowest validation loss of 0.1635. Export `20261213T060247Z-agentic-1k-export` merged that adapter and verified the 32-block Q4_K_M GGUF and all 24 tokenizer samples. The model SHA-256 is `449304e57196a0cd2135d00adf44414231e72524a45328762c720b07e31807f9`.

All three evaluations ran on the `agentic-1k-v3` held-out test split (`e7e3ae1ef2c8bd46`) with the same HIP build of llama-cpp-python 0.3.38 and ragdoll commit `b7a5dce`. Each run scored 200 gold-context rows and 193 planning rows. The matched control and fine-tuned model used base commit `c202236` and llama.cpp commit `62e9a6c`, with no importance matrix.

| ROCm evaluation | Gold-context answer correctness | Planned answer correctness | Planned citation precision | Planned citation recall |
| --- | ---: | ---: | ---: | ---: |
| Matched control (`20261212T205742Z-agentic-1k-control-eval`) | 59.69% | 44.02% | 97.34% | 41.12% |
| Reference GGUF (`20261212T211534Z-agentic-1k-rocm-reference-eval`) | 61.78% | 47.83% | 91.41% | 51.54% |
| Fine-tuned (`20261213T061913Z-agentic-1k-finetuned-eval`) | 83.25% | 69.57% | 88.26% | 81.02% |

The fine-tuned GGUF failed the regression gate against the matched control on planned citation precision, which fell 9.08 percentage points against a 2-point tolerance. Planned query errors dropped from 0.3472 to 0.0207 per record, and planned refusal correctness rose from 52.33% to 89.64%. The full control and reference comparison reports are in the server's `runs/rocm-first/` directory.

## Fresh training and cheetah

Every fresh `ragdoll.finetune.train` run resets the cheetah database
**`ragdoll_finetune`** after checking inputs and tokenizer parity, before
loading model weights. This includes a new optimizer on a saved adapter.
The trainer issues `RESET_DB` without testing for a matching graph hash.
It checks that the graph metadata is gone and stops on failure. The
`cheetah` entry in `train.json` records a successful reset.

The default starts a private local server under the new training run's
`cheetah/` directory and closes it after the reset. Install the client and
server with [setup](#1-set-up-the-machine). To use an existing local server,
set `[train] cheetah_port` or pass `--set train.cheetah_port=PORT` to the
trainer. Reserve that database exclusively for disposable training data.
The trainer ignores the serving database settings. It never resets another
database or the learning journal. The actual optimizer consumes token
files. Trace replay uses in-memory graphs.

Setup, SFT, `--check`, recovery with `train.resume_from`, export and
evaluation skip the training reset. To resume, use the same train config
including the original warm-start setting and add
`--set train.resume_from=/absolute/path/to/the/interrupted-run`.
Do not rerun the fresh training wrapper to recover a checkpoint.

## Mixed training with OpenCoder

Start with the same base model, reference GGUF and published adapter as
the [385-step run](#mixed-evidence-and-graph-training). Install the
`code` extra for the Parquet import and use the pinned [OpenCoder files](CODE.md#code-traces-from-opencoder).
Run these commands in the activated training environment.

```bash
python -m ragdoll.dataset.build configs/opc-sft-dataset.toml
scripts/train_mixed.sh --guarded --set export.bf16_scratch_dir=/dev/shm
```

The example uses a large Linux tmpfs for the intermediate BF16 file.
Omit that override on a machine with enough disk space. The wrapper
accepts `--cheetah-port PORT` after `--guarded` and follows the
[fresh-run reset rules](#fresh-training-and-cheetah). It never executes
solutions. A prebuilt, validated OpenCoder run with the pinned version
can be used directly, including on a training host without PyArrow.

### Dataset and checkpoint selection

The two curation steps keep the paired histories and add the following
records in their original splits. No private histories enter training.

| Source | Train | Validation |
| --- | ---: | ---: |
| Paired histories | 672 | 84 |
| [v3 graph tasks](../configs/guarded-graph.toml) | 224 | 40 |
| [OpenCoder](../configs/guarded-dataset.toml) | 80 | 16 |

Each code split has equal numbers of tasks with and without relevant
pitfalls. The original 140 history test records stay unchanged. This
explains the single split-coverage warning about missing test traces.
Graph and code tests come from their original datasets.

[Guarded SFT](../configs/guarded-sft.toml) replays code once, including
the query and stop plans. It preserves graph answers with complete
retrieval and with the exact expected evidence. A 5% hash sample gets
empty or unrelated retrieval negatives where available. Validation
pairs each answerable graph prompt with the same question after removing
its evidence. Identical replay and gold prompts are counted once. The
two naturally unanswerable traces also contribute their distinct
replayed and gold contexts. Code tasks receive no synthetic refusals.

[Training](../configs/guarded-train.toml) starts a new optimizer on the
36-hour adapter, with peak learning rate 0.000009 and first-token
weight 2. Each of four examples contributes its own normalized loss,
so a long Python completion has the same total weight as a short plan.
The final batch wraps by one example into the next seeded permutation.

Before training and at each validation check, the NF4 adapter generates
greedily from the saved graph prompts (up to 128 new tokens). These
checks use validation data only. The [selector](../src/ragdoll/finetune/selection.py)
compares candidates in the following order, keeping the earlier step on a tie.

1. Minimize the sum of increases over the starting model in gold answer
   errors, false refusals and missed refusals. Each increase is counted
   separately. A false refusal can also cost a correct answer.
2. Minimize the largest increase beyond 0.02 nats per completion token
   in gold, refusal, citation or graph-plan validation loss.
3. Minimize mean relative loss over those four objectives, evidence,
   code and code plans. Each denominator is the starting loss with a
   0.02 floor. This gives each skill one vote.

`guard_passed` requires zero on both of the first two criteria. If
every checkpoint fails, export refuses the candidate by default.
[guarded-export.toml](../configs/guarded-export.toml) explicitly sets
`allow_failed_guard = true` for the experiment so that even a rejected
checkpoint can be measured. Both reports record the failure. The
starting adapter stays available separately.
`train.json` reports the selected step's loss even if another step had
a lower aggregate loss. Rolling recovery restores the original baseline.
Generation before quantization can differ from GGUF inference, so
always run the held-out gates before considering deployment.

### ROCm results for the OpenCoder mix

**Keep the published GGUF.** The new run recovered most of the v3
gold-context deficit and solved many more programming tasks. Excessive
refusals on evidence histories ruled out promotion.

On 2026-12-21, dataset `20261221T101130Z-guarded-dataset`
(`23184778d42c26c4`, seed 46) and SFT `20261221T101131Z-guarded-sft`
produced 2,179 training examples (1,330,565 tokens) and 367 validation
examples with no replay or length drops. The training counts were 672
evidence reports, 669 graph plans, 538 graph citations, 60 refusals,
160 code plans and 80 code answers.

Run `20261221T101152Z-guarded-train` completed 545 NF4 LoRA steps in
9,724 seconds on the 16 GB RX 7600 XT (PyTorch 2.14.0, ROCm 10.1,
peak allocation 11.25 GiB). It reset the private training database
and matched all 24 tokenizer samples. It used the published adapter
`20261219T021611Z-agentic-long-train` and the working tree based on
`82ea23d`. The breakdown below uses greedy validation generations
from the training model and token-average losses.

| Step | Gold correct | False refusals | Required refusals | Overall loss | Evidence loss | Code loss | Code plan loss |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Initial | 33/38 | 0 | 42/42 | 0.4799 | 1.0862 | 0.5823 | 0.1730 |
| 182 | 29/38 | 2 | 42/42 | 0.1640 | 0.0348 | 0.3274 | 0.1308 |
| 364 | 30/38 | 1 | 42/42 | 0.1391 | 0.0144 | 0.2332 | 0.0429 |
| 545 | 30/38 | 1 | 42/42 | 0.1350 | 0.0085 | 0.2214 | 0.0408 |

No checkpoint met the generated-answer criteria. Steps 364 and 545 tied
on the first two criteria. Step 545 won on relative loss (0.6896 versus
0.6927) and also had the lowest overall loss. Its gold, refusal,
citation and planning losses were 0.2233, 0.0796, 0.2464 and 0.0938.
All stayed within the loss allowance. The experiment changed several
settings together and cannot isolate the effect of selection alone.

Evaluation export `20261221T125358Z-guarded-export` recorded
`guard_passed = false` and verified all 32 blocks, template, end-of-turn
token and 24 parity samples. GGUF SHA-256
`162a3ec14b6db16a4db9eb6773b001d47e5492f65ac5cd12738f67100cf7f740`.
The matched control and trained exports use base `c202236`, llama.cpp
`62e9a6c`, Q4_K_M and no importance matrix. The third-party reference
is from `3885219b`. The [published model hash](#graph-regression-and-earlier-histories)
was rechecked. All comparisons used identical record IDs and fixed
prompt hashes. Planning can produce different contexts after a query.

#### Graph and evidence results

V3 run `20261221T130807Z-guarded-v3-eval` passed the two-point gate
against the matched control, reference, published and previous mixed
models on the original 200 gold and 193 planning cases. Nine missing
cases count toward refusal decisions and have no answer keys.

| Model | Gold answer | Planned answer | Planned citation recall | Planned citation precision |
| --- | ---: | ---: | ---: | ---: |
| Matched control | 59.69% | 44.02% | 41.12% | 97.34% |
| Reference | 61.78% | 47.83% | 51.54% | 91.41% |
| Published | 86.91% | 80.43% | 92.30% | 96.07% |
| Mixed, 385 steps | 83.25% | 80.43% | 91.26% | 95.99% |
| Guarded, 545 steps | 86.39% | 79.35% | 92.26% | 95.85% |

The candidate answered 165/191 correctly with gold context and 146/184
after planning. It refused one answerable gold question (previous mixed
five, published zero). All 193 plans parsed, with zero query errors.
Gold citation recall was 98.34% and precision was 100%.

On the [paired histories](#paired-evidence-results),
`20261221T130451Z-guarded-pairs-eval` matched 50/135 reports exactly
and 13/70 complete pairs (7/20 source, 2/25 user and 4/25 revision).
All five required refusals were correct. It also refused 52 answerable
cases, leaving 88/140 correct decisions versus 111 published and 140
previous mixed. Citation recall was 57.72% and precision 99.40%.
The candidate passed against the control and reference, failed against
published on decisions and recall, and failed against previous mixed.
It refused all 140 closed-book prompts.

Earlier histories run `20261221T133633Z-guarded-legacy-eval` matched
0/28 reports with 10/30 correct decisions and 25% citation recall.
It failed all four comparisons. The validation guard generated graph
answers and measured evidence by completion loss. The low evidence loss
did not predict these free-generation failures.

#### OpenCoder functional results

The first 32 test tasks of `d6b9403d8085cf65` each had two visible tests
and at least one hidden test (103 assertions including 39 hidden).
All models used `opc-sft-eval.toml`, 512 answer tokens and both modes.
We rescored the saved predictions with the same [code scorer](CODE.md#learning-and-validation)
for every model after finding unfenced Python among baseline answers.
Each accepted answer ran in a separate offline Bubblewrap namespace
with read-only Python 3.12 and libraries, no project or home mount,
no child processes, and time and memory limits. Missing code failed all
assertions. These results cover one small sample of educational tasks.

| Model | Gold tasks passing all tests | Planned tasks passing all tests | Hidden assertions passed, gold / planned | Planned citation recall |
| --- | ---: | ---: | ---: | ---: |
| Matched control | 7/32 | 7/32 | 7/39 · 9/39 | 17.60% |
| Reference | 2/32 | 3/32 | 2/39 · 3/39 | 23.80% |
| Published | 3/32 | 2/32 | 4/39 · 2/39 | 24.74% |
| Guarded | 29/32 | 28/32 | 36/39 · 35/39 | 39.43% |

The candidate produced a compilable entry point in all 64 answers and
passed 97/103 assertions with gold context and 94/103 after planning.
The catalogue flagged no mistakes. The generic gate passed against
the matched control and reference but failed against published on
planned answer-key matches (28 versus 29) and refusal decisions
(28 versus 30). Four planned responses included refusal language,
three alongside code that passed every test. We retained both scores.

Generation runs were `20261221T100420Z-guarded-code-agentic-1k-control-export`,
`20261221T100658Z-guarded-code-reference`,
`20261221T100941Z-guarded-code-agentic-long-export` and
`20261221T133251Z-guarded-code-eval`. The corresponding functional reports
are `20261221T101555Z-verified-agentic-1k-control-export`,
`20261221T101557Z-verified-reference`,
`20261221T101558Z-verified-agentic-long-export` and
`20261221T133733Z-verified-eval`.

## Mixed evidence and graph training

The [earlier evidence run](#paired-evidence-experiment) lost graph
planning and citation quality on v3. This experiment starts from the same
published 36-hour adapter and interleaves evidence reports with graph
planning, cited answers and refusals on every pass.

Run the following after [setup](#1-set-up-the-machine). Make
`20261219T021611Z-agentic-long-train/adapter` available in
`runs/finetune/`. A GGUF alone cannot initialize LoRA. Use a separate
runs directory for each simultaneous experiment because stage inputs
resolve by the latest run of the configured name.

```bash
source .venv/bin/activate
scripts/train_mixed.sh
```

The optional first argument `--cheetah-port PORT` selects an existing
loopback server for the [training reset](#fresh-training-and-cheetah).
Remaining arguments go to export. The ROCm run passed
`--set export.bf16_scratch_dir=/dev/shm` to keep the intermediate BF16
GGUF on a separate filesystem with enough free RAM.

### Recipe and validation

1. Build the unchanged paired dataset with `contrast-dataset.toml`. Curate
   it with [mixed-dataset.toml](../configs/mixed-dataset.toml), which
   samples all nine graph trace patterns from the pinned v3 release.
   Each graph record keeps its source split. The evidence test file stays
   byte-identical. The resulting dataset `4a6758166ddea867` has 816 train,
   108 validation and 140 test records. Its single split-coverage warning
   is expected because the graph test records stay in v3.
2. [mixed-sft.toml](../configs/mixed-sft.toml) replays the traces with
   up to five planning rounds. It adds 94 retrieved and 129 gold-context
   answer variants, plus 79 extra refusal steps on training data.
   All 924 train and validation records replayed. Each exported step has
   an `objective` independent of the model's prompt. Old token files still
   work for standard training.
3. [mixed-train.toml](../configs/mixed-train.toml) uses `mixed_batches`.
   Each objective is shuffled and spaced evenly through the epoch in
   proportion to its size. This preserves all rows and avoids long runs
   of a single task. The trainer requires evidence, planning and cited
   answers in both training and validation. It records individual losses
   and selects the lowest overall validation loss weighted by completion
   token count. The first-token multiplier applies only during training.
4. [mixed-export.toml](../configs/mixed-export.toml) exports the selected
   adapter. The wrapper evaluates the resulting GGUF on the original
   evidence test (`contrast-eval.toml`) and v3 (`agentic-long-eval.toml`).
   Compare the resulting directories against their respective baselines
   using `python -m ragdoll.finetune.compare BASELINE CANDIDATE --gate`.
   Check the matched control first, followed by the reference, published
   model and earlier evidence candidate.

| Objective | Train steps | Validation steps |
| --- | ---: | ---: |
| Evidence comparisons, including withdrawals | 672 | 84 |
| Graph plans | 422 | 72 |
| Cited graph answers | 353 | 23 |
| Other refusals | 93 | 1 |
| Total | 1,540 | 180 |

Replaying the seeded training order confirms that all 385 batches
contained both evidence and graph examples. Of these, 338 had at least
one evidence report, one plan and one cited graph answer together.

The ROCm checkout used the experiment changes on `0fe79e2` (dirty tree).
Dataset run `20261221T074318Z-mixed-dataset` used seed 46 and the
original train and validation splits of v3 (`e7e3ae1ef2c8bd46`).
SFT run `20261221T074319Z-mixed-sft` exported 863,545 training tokens.
Training run `20261221T074333Z-mixed-train` used the private cheetah
reset, NF4 QLoRA on the RX 7600 XT, four examples per step, a peak
learning rate of 0.000018, first-token weight 4 and one pass. The
training schedule and loss weighting changed alongside the dataset,
so the experiment cannot isolate the effect of mixing alone.

### Mixed run on 2026-12-21

All 385 optimizer steps completed in 5,777.6 seconds with peak GPU
allocation of 11.15 GiB. The environment used PyTorch 2.14.0+rocm10.1.0,
Transformers 5.27.1, PEFT 0.22.0, bitsandbytes 0.51.0 and llama-cpp-python
0.3.38. The bitsandbytes loader used its ROCm 7.15 binary for HIP 7.16.
The isolated checkout used the cheetah client at `1cab93b` and a Linux
build of that revision cross-compiled with Go 1.27.1. The host's Go
1.22 toolchain was older than the module requires. The trainer confirmed
the private database reset before loading model weights.

| Step | Overall validation loss | Evidence | Planning | Citation | Refusal |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 0.660893 | 1.086208 | 0.084018 | 0.212185 | 0.704026 |
| 120 | 0.081039 | 0.027129 | 0.084887 | 0.213557 | 0.733899 |
| 240 | 0.072691 | 0.005317 | 0.088463 | 0.225311 | 0.849863 |
| 360 (selected) | 0.072657 | 0.002136 | 0.089691 | 0.231997 | 0.870546 |
| 385 | 0.072767 | 0.002119 | 0.089368 | 0.233086 | 0.864596 |

The evidence loss dominated the combined improvement. Planning and
citation losses rose relative to the starting adapter. The refusal column
contains only one validation example. These losses measure next-token
prediction with the previous correct tokens supplied. The following
tests measure generated answers after quantization.

Export `20261221T091952Z-mixed-export` verified 32 blocks, template,
end-of-turn token and all 24 tokenizer parity samples. Its GGUF SHA-256
is `28a8dbeb5140478fcec996187ef7aba6a9a754236927af3cf351af8eac9caddc`.
The control, published, evidence-only and mixed exports use base commit
`c202236`, llama.cpp `62e9a6c` and Q4_K_M without an importance matrix.
The third-party reference comes from GGUF repository commit `3885219b`.

### Paired evidence results

Run `20261221T092614Z-mixed-pairs-eval` used the same test split
(`6b66618a0b2201f7`) and identical prompt hashes for all 280 inputs as
the [recorded comparisons](#paired-results-on-2026-12-21). Each model
refused all 140 closed-book questions. These are raw GGUF generations.
Exact matches require the complete canonical report, including citations
in order. Even accurate paraphrases can miss this metric.

| Model | Exact reports | Both reports in pair | Answer or refuse | Citation recall | Citation precision |
| --- | ---: | ---: | ---: | ---: | ---: |
| Matched control | 0/135 | 0/70 | 36/140 | 20.12% | 96.97% |
| Reference | 0/135 | 0/70 | 52/140 | 41.05% | 85.73% |
| Published 36-hour | 0/135 | 0/70 | 111/140 | 67.53% | 91.89% |
| Evidence-only, 168 steps | 120/135 | 55/70 | 140/140 | 97.28% | 100.00% |
| Mixed, 385 steps | 104/135 | 45/70 | 140/140 | 97.41% | 99.63% |

The mixed model passed the default gates against the matched control,
reference and published model. It failed against the evidence-only
model on exact reports. It matched 10/20 source pairs, 10/25 user pairs
and 25/25 revision pairs, including the five canonical refusals after
withdrawal. Every personal timeline request returned just the current
value. Some reports cited the right documents but misclassified a
higher-ranked source's disagreement with a lower-ranked one as an
unresolved tie. The serving check and deterministic fallback remain
necessary. The five test projects share templates with the training data.

### Graph regression and earlier histories

Run `20261221T093005Z-mixed-v3-eval` scored the unchanged v3 test split
(`e7e3ae1ef2c8bd46`). The baselines are the recorded [v3 runs](#transfer-checks).
All runs used the same 200 gold-context prompts (verified hashes), 193
planning cases, inference settings and planning limits. Planning prompts
can diverge after different actions. We verified the published GGUF
against SHA-256 `ac13907dbf87fd5df613780d2a9377da97e5ecbd42930dbb801f3984155e1b50`.
These comparisons use the existing two-percentage-point tolerance.

| Model | Gold answer | Gold citation recall | Planned answer | Planned citation recall | Planned citation precision | Valid plans |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Matched control | 59.69% | 50.79% | 44.02% | 41.12% | 97.34% | 88.60% |
| Reference | 61.78% | 63.26% | 47.83% | 51.54% | 91.41% | 99.48% |
| Published 36-hour | 86.91% | 98.47% | 80.43% | 92.30% | 96.07% | 100.00% |
| Evidence-only | 87.43% | 96.03% | 80.43% | 89.18% | 94.67% | 91.19% |
| Mixed | 83.25% | 97.25% | 80.43% | 91.26% | 95.99% | 100.00% |

All plans parsed, up from 176/193 for the evidence-only candidate. One
query error remained. The mixed and published models each answered
148/184 scored planning cases correctly. All gated planning and citation
metrics stayed within tolerance of the published model.

**The mixed candidate failed the overall v3 gate against the published
model.** With evidence supplied it answered 159/191 correctly, down from
166/191 (−3.66 points). Answer-or-refuse accuracy fell from 100% to 97.50%
because it refused four answerable MuSiQue cases and one KQA Pro case.
These two metrics also failed against the evidence-only model. The
matched control and reference comparisons passed. Keep the published
model for inference. The candidate GGUF remains in the ROCm run directory.

On the [earlier histories](#dated-evidence-experiment), run
`20261221T095513Z-mixed-legacy-eval` used the same 60 prompt hashes on
`93b3274e4f98cf1c`. It matched 11/28 reports, versus 10/28 evidence-only
and 0/28 published. It made all 30 answer-or-refuse decisions correctly,
but missed all four complete conflict reports. Citation recall was 83.33%
and precision was 97.02%. The mixed model passed against the published
model and reference, failed on precision against the matched control
and failed on recall against the evidence-only candidate.

## Dated evidence experiment

On 2026-12-21 the [learning policy](LEARNING.md) was exercised on fictional
histories. This is a short, single-seed training experiment. The published
36-hour model remains the inference default.

The ROCm machine already had the base, tokenizer, 36-hour training adapter,
GGUF conversion tools and matched control. Use the existing ROCm setup below
and make the `agentic-long-train` run available under `runs/finetune/`.
The published GGUF alone cannot initialize a LoRA adapter.
Run these commands from the checkout with the virtual environment active.

```sh
python -m ragdoll.dataset.build configs/history-dataset.toml
python -m ragdoll.finetune.sft configs/history-sft.toml
python -m ragdoll.finetune.train configs/history-train.toml
python -m ragdoll.finetune.export configs/history-export.toml
python -m ragdoll.finetune.evaluate configs/history-eval.toml --set name=history-eval-history-export
python -m ragdoll.finetune.evaluate configs/history-eval.toml --set name=history-eval-agentic-1k-control-export --set inference.gguf_run=agentic-1k-control-export
python -m ragdoll.finetune.evaluate configs/history-eval.toml --set name=history-eval-agentic-long-export --set inference.gguf_run=agentic-long-export
python -m ragdoll.finetune.evaluate configs/history-eval.toml --set name=history-eval-reference --set inference.gguf_run=
python -m ragdoll.finetune.compare runs/eval/*-history-eval-agentic-1k-control-export runs/eval/*-history-eval-history-export --gate
```

Use exact run paths in the last command if several runs match. To try the
candidate on a machine holding the export, run
`python -m ragdoll.engine.chat configs/history-engine.toml --set inference.gguf_run=history-export`.

### Data and execution

The isolated checkout had the experiment changes on base commit `78fa27c`
(dirty tree, recorded in the run metadata). Seed 31 produced dataset
`93b3274e4f98cf1c` in `20261221T023915Z-history-dataset`. All 15 variants of
each project stayed together. The 24 training, 6 validation and 2 test
projects supplied 360, 90 and 30 records respectively. Validation reported
zero errors and warnings. SFT run `20261221T023916Z-history-sft` rendered all
450 training and validation answers. No private records were used. A
superseded pilot before the multi-user cases were added was interrupted.
The final run started again from the 36-hour adapter.

Run `20261221T023919Z-history-train` warm-started from
`20261219T021611Z-agentic-long-train/adapter` on an RX 7600 XT with
PyTorch 2.14.0+rocm10.1.0, Transformers 5.27.1, PEFT 0.22.0 and bitsandbytes
0.51.0. The installed bitsandbytes build reported loading its ROCm 7.15
binary for HIP 7.16. The job completed 16 NF4 QLoRA steps of four examples
each in 288.6 seconds with peak allocation 9.51 GiB. Token-average
validation loss on the same 20 examples was 1.08632 before training,
0.14186 at step 8 and 0.09521 at step 16. The last step was selected.

Export `20261221T024410Z-history-export` verified 32 blocks, template,
end-of-turn token and all 24 tokenizer parity samples. Its GGUF SHA-256 is
`6a024ff5383b3eb2ebb1ba9b43203e878af729c190c2a73231746d6bd8674341`.
The control, 36-hour and experiment exports share base commit `c202236`,
llama.cpp `62e9a6c`, template and Q4_K_M quantization without an importance
matrix. The reference comes from GGUF repo commit `3885219b`. Inference used
llama-cpp-python 0.3.38.

### Held-out results

The table measures raw generation before the engine's exact check and
fallback. A match requires the complete canonical verdict, attributed values
and citation IDs in order. Even a faithful paraphrase can fail. Refusal and
citation metrics are reported separately. The two test projects follow the
same templates and timeline structure as training. This checks execution and
format learning. It cannot establish independent judgments about source
quality or performance on new domains.

| Model and evaluation run | Exact reports | Correct answer/refusal decision | Citation recall | Citation precision |
| --- | ---: | ---: | ---: | ---: |
| Matched control (`20261221T025757Z-history-eval-agentic-1k-control-export`) | 0/28 | 70.00% | 31.80% | 100.00% |
| Reference (`20261221T030036Z-history-eval-reference`) | 0/28 | 66.67% | 41.92% | 85.19% |
| 36-hour (`20261221T025902Z-history-eval-agentic-long-export`) | 0/28 | 100.00% | 72.87% | 92.86% |
| Experiment (`20261221T025654Z-history-eval-history-export`) | 7/28 | 100.00% | 85.50% | 94.64% |

All four models refused all 30 closed-book questions. With context, the
experiment answered the 28 answerable questions and refused both missing
cases. It reproduced 7 full reports. On both paired-paper conflicts it
selected a preferred value even though equally ranked sources disagreed.
It passed the history comparison gates against the reference and 36-hour
models and failed against the matched control on citation precision
(−5.36 percentage points, tolerance 2). The control had much lower recall.
This candidate has no v3 regression evaluation and is unsuitable for
promotion.

A separate live service check on the ROCm host used the exported candidate,
two account IDs at the service layer, a private opinion, a
shared opinion and two fictional high-priority papers. Both personal
responses matched the policy directly. The engine replaced both other
generations. It reported the unresolved paper conflict and preferred the
single applicable paper at the earlier date. The second account's payload
contained no private value from the first account. These four checks cover
the serving safeguards separately from the raw generation scores.

## Paired evidence experiment

This run tests whether changing one piece of evidence changes the answer
appropriately. The [14 paired cases](DATASETS.md#comparing-dated-evidence)
cover contradictory documents, source independence, user identity,
scope, corrections, changes and retractions. Training and evaluation use
fictional records and the same dated comparisons as the engine. Evaluation
scores raw generation before the serving fallback.

### Reproduce the run

Use the ROCm setup below with the 36-hour run's best adapter available as
`agentic-long-train`. The published GGUF alone is sufficient for evaluation
of the published model. Initializing a training run also needs the adapter
and the original BF16 base. For the comparisons, make the earlier matched
control, 36-hour and 16-step exports available under `runs/finetune/`.
Use the recorded GGUF paths via `inference.gguf_path` after clearing
`inference.gguf_run` if working with standalone files.

```sh
python -m ragdoll.dataset.build configs/contrast-dataset.toml
python -m ragdoll.finetune.sft configs/contrast-sft.toml
python -m ragdoll.finetune.train configs/contrast-train.toml
python -m ragdoll.finetune.export configs/contrast-export.toml

for model in agentic-1k-control-export agentic-long-export history-export contrast-export
do
  python -m ragdoll.finetune.evaluate configs/contrast-eval.toml \
    --set name=contrast-eval-$model --set inference.gguf_run=$model
done
python -m ragdoll.finetune.evaluate configs/contrast-eval.toml \
  --set name=contrast-eval-reference --set inference.gguf_run=

for baseline in agentic-1k-control-export reference agentic-long-export history-export
do
  python -m ragdoll.finetune.compare runs/eval/*-contrast-eval-$baseline \
    runs/eval/*-contrast-eval-contrast-export --gate
done
```

Use exact run directories if more than one matches. The host used
`--set export.bf16_scratch_dir=/dev/shm` for the intermediate BF16 GGUF.
This needs enough shared memory and free RAM. With adequate disk space
the default export above is sufficient.

To repeat the two transfer checks, use the [original history dataset](#dated-evidence-experiment)
and the committed v3 release. Compare each run with the baseline runs on
its own test split using the same `compare --gate` command.

```sh
python -m ragdoll.finetune.evaluate configs/history-eval.toml \
  --set name=contrast-legacy-eval --set inference.gguf_run=contrast-export
python -m ragdoll.finetune.evaluate configs/agentic-long-eval.toml \
  --set name=contrast-v3-eval --set inference.gguf_run=contrast-export
```

### Data and optimization

The ROCm checkout used the experiment changes on `c95a79d` (dirty tree).
Dataset `6b66618a0b2201f7` (seed 46) passed validation with 672 training,
84 validation and 140 test records from 24, 3 and 5 different projects
respectively. No private records were used. All 672 training completions
began with one of six distinct token IDs, one per verdict including the
refusal. The mean completion length was 42.51 tokens. A long report can
therefore spend most of its loss on copying values and citations.

`[train] first_token_weight = 6.0` gives the first completion token six
times the weight of each subsequent token, including the end-of-turn
token. The loss is divided by the total token weight across the optimizer
batch. The setting applies to every training example, including plans in
mixed datasets. The default is 1.0. Validation loss always uses ordinary completion weights. The guarded
recipe also measures generated answers during checkpoint selection. Resuming requires the same weight.
Older checkpoints imply 1.0.

Run `20261221T033855Z-contrast-train` initialized a fresh optimizer on the
36-hour adapter. It used NF4 QLoRA with four examples per step, peak
learning rate 0.00005, one shuffled pass and full validation every 56
steps. The earlier 16-step experiment started from the same adapter.
The examples, training duration and optimizer settings all changed.
This comparison cannot isolate the effect of weighting alone.

The run took 1,675.7 seconds and peaked at 9.11 GiB on the RX 7600 XT.
The machine used PyTorch 2.14.0+rocm10.1.0, Transformers 5.27.1, PEFT
0.22.0, bitsandbytes 0.51.0 and llama-cpp-python 0.3.38. As in the
earlier run, bitsandbytes loaded its ROCm 7.15 binary for HIP 7.16.
SFT run `20261221T033849Z-contrast-sft` exported all 756 training and
validation examples. All 24 tokenizer and template checks passed.

| Step | Unweighted validation loss |
| ---: | ---: |
| 0 | 1.086208 |
| 56 | 0.017532 |
| 112 | 0.001412 |
| 168 (selected) | 0.000962 |

Export `20261221T040653Z-contrast-export` passed verification of 32
blocks, the template, end-of-turn token and 24 parity samples. Its GGUF
SHA-256 is `cd2ccad5e7927a7679592fd4767b738ceef34112b5eeaa2f1a4607dbc3b92622`.
The four local exports share base commit `c202236`, llama.cpp `62e9a6c`
and Q4_K_M quantization without an importance matrix. The third-party
reference comes from GGUF repo commit `3885219b`.

### Paired results on 2026-12-21

All five runs had identical prompt hashes for all 280 inputs and refused
all 140 closed-book questions. With evidence, exact reports count only
the 135 answerable cases. A pair requires **both** outputs to match the
full canonical response, including the refusal when all evidence was
withdrawn. A correct answer-or-refuse decision measures whether to
respond, regardless of report accuracy. Citation precision averages over
outputs that cited something. Recall averages over answerable cases.

| Model and evaluation run | Exact reports | Exact pairs | Answer or refuse | Citation recall | Citation precision |
| --- | ---: | ---: | ---: | ---: | ---: |
| Matched control (`20261221T040701Z-contrast-eval-agentic-1k-control-export`) | 0/135 | 0/70 | 36/140 | 20.12% | 96.97% |
| Reference (`20261221T042135Z-contrast-eval-reference`) | 0/135 | 0/70 | 52/140 | 41.05% | 85.73% |
| Published 36-hour (`20261221T041027Z-contrast-eval-agentic-long-export`) | 0/135 | 0/70 | 111/140 | 67.53% | 91.89% |
| Earlier 16-step (`20261221T041724Z-contrast-eval-history-export`) | 32/135 | 3/70 | 135/140 | 91.48% | 92.96% |
| New 168-step (`20261221T042925Z-contrast-eval-contrast-export`) | 120/135 | 55/70 | 140/140 | 97.28% | 100.00% |

The new model passed all four default comparison gates on this split. Only
the reference hit the 256-token limit (36 outputs). The published model
had no training on the canonical journal report format. A zero exact score
can include sensible paraphrases. These are five held-out projects with
the same templates as training. They test adherence to supplied ranks and
dates. They cannot establish that the model can judge a paper's quality.

| 168-step model | Exact reports | Exact pairs |
| --- | ---: | ---: |
| Source disagreements and provenance | 36/40 | 16/20 |
| User priorities and views | 39/50 | 14/25 |
| Corrections, changes and withdrawals | 45/45 | 25/25 |

All five withdrawals produced the exact refusal. The model reproduced 23
of the 25 full conflict reports. All five personal timeline requests
returned only the latest value. Twice, the model treated repeated reports
from one origin as independent corroboration. One response attached a
personal citation to a high-priority claim even though every cited ID
belonged in the report. Perfect citation precision can hide attribution
errors. Keep the engine's exact check and deterministic fallback enabled.

### Transfer checks

On the original dated histories (`93b3274e4f98cf1c`), run
`20261221T043313Z-contrast-legacy-eval` matched 10/28 reports, compared
with 0/28 for the matched control, reference and published model and 7/28
for the 16-step model. Prompt hashes matched across all five evaluations.
The candidate made all 30 answer-or-refuse decisions correctly, refused
all 30 closed-book prompts and achieved 86.18% citation recall and 98.49%
precision. It passed the four default gates. It labeled three of the four
conflicts correctly but reproduced none of the four reports in full. On
one longer history it chose a winner between two equally ranked papers.

The v3 test split (`e7e3ae1ef2c8bd46`) measures general graph skills.
The 200 gold-context prompts had identical hashes for all four runs.
The 193 planned cases started from the same trace graphs and planning
settings. Subsequent prompts depend on each model's actions.

| Model and run | Gold answer | Gold citation recall | Planned answer | Planned citation recall | Planned citation precision | Valid plans |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Matched control (`20261212T205742Z-agentic-1k-control-eval`) | 59.69% | 50.79% | 44.02% | 41.12% | 97.34% | 88.60% |
| Reference (`20261212T211534Z-agentic-1k-rocm-reference-eval`) | 61.78% | 63.26% | 47.83% | 51.54% | 91.41% | 99.48% |
| Published (`20261220T141942Z-agentic-long-eval`) | 86.91% | 98.47% | 80.43% | 92.30% | 96.07% | 100.00% |
| Candidate (`20261221T043403Z-contrast-v3-eval`) | 87.43% | 96.03% | 80.43% | 89.18% | 94.67% | 91.19% |

**The candidate failed all three v3 regression gates.** Planned citation
precision fell 2.67 percentage points below the matched control. Plan
validity fell 8.29 points below the reference. Against the published
model, plan validity fell 8.81 points and citation recall fell 2.44
points with gold evidence and 3.12 points with planning. Each exceeds
the default two-point tolerance. In 17 cases (11 decomposed, 6 compare)
a planner reply contained no JSON object. The published model and the
candidate both got 148 of 184 scored planned answers right. The published
36-hour model remains the inference choice. The experimental GGUF stays
in the ROCm run directory.

## Hardware

- **GPU memory.** The BF16 base is about 18.8 GB of weights. LoRA adds 40M float32 parameters (about 0.5 GB with AdamW states). Activations are kept small by gradient checkpointing and one sequence per forward pass. The longest example is 3,400 tokens, the median 755. Plan for at least 24 GB (tight) and preferably 32–48 GB (e.g. Radeon PRO W7800/W7900, Instinct MI-series, RX 7900 XTX at 24 GB with care). `--check` measures the real peak.
- **Less memory.** Use the `qlora` extra and `load_in_4bit = true` on GPUs such as the 16 GB RX 7600 XT. Training loads supported layers from the full-precision checkpoint in NF4 with BF16 compute. Export still merges the resulting adapter into the original BF16 checkpoint. Driver, PyTorch and bitsandbytes compatibility varies by GPU and ROCm release.
- **CPU RAM.** The export merges on the CPU in BF16, so it needs at least 32 GB of RAM and about 60 GB of free disk for the merged model, the BF16 GGUF and the quantized GGUF.
- **Several examples per pass.** `[train] pass_tokens` (0 = off) puts short
  examples of one optimizer step through the model together, padded on the right,
  up to that many tokens a pass. Validation loss uses it too. Every layer is
  causal, so padding changes no real token: the tests find the same loss and
  gradients as one by one in 32-bit precision on the CPU. **Leave it off on the
  RX 7600 XT.** Measured 2026-12-23 on one step of 12,191 tokens:

  | `pass_tokens` | Passes | Seconds |
  | ---: | ---: | ---: |
  | 0 | 16 | 71.3 |
  | 1,024 | 12 | 78.8 |
  | 2,048 | 7 | 71.4 |
  | 3,072 | 6 | 70.8 |

  The GPU is already busy: one example of 500 tokens trains at 203 tokens per
  second and one of 2,000 at 166. Unpacking the 4-bit weights takes about 30% of
  the GPU time, matrix products most of the rest. Four examples in one 16-bit
  pass also gave slightly different gradients (cosine 0.975, loss 0.3% lower)
  while repeating them one by one gave identical ones. The cause was not
  isolated.
- **Free GPU memory saves recomputing (2026-12-29).** Gradient checkpointing runs
  each layer's forward pass twice. The longest examples need that to fit, the
  others much less. `[train] keep_activations` (on by default, CUDA and ROCm
  only) measures at the start how many bytes a token takes in each layer. Before
  each pass it then lets as many layers as fit in the free memory keep their
  activations, cheapest first. It never changes training: the tests get
  byte-identical adapters with and without it, dropout included.

  - *Why:* on the RX 7600 XT a forward pass alone (validation) takes about 1.7 ms
    per token and training 5.2–6.6 ms. On an M1 Pro, layers of the real size
    trained in 27–31% less time without the second forward pass.
  - *Memory:* about 650 KB per token in a linear-attention layer and 440 KB in a
    full-attention one, 19 MB per token for all 32.
  - *Expected gain, not measured yet:* on the 5,469-example adapter mix, about
    12–14% less time per step on 16 GB, 20–23% on 24 GB and 26–29% on 48 GB.
    Run `--check` first: `kept_activations` in `check.json` times one ordinary
    step both ways (`seconds_recomputing`, `seconds_keeping`).
  - `gpu_reserve_gib` (1.0) stays free for the display and other programs. Raise
    it on a large card if checkpoint scoring should also find room on the GPU.
  - If memory runs out anyway, the step starts again from the same random state
    with half the memory, down to recomputing everything. `train.json` reports
    `kept_share` and `out_of_memory_retries`. Both settings may change on
    recovery. Turn it off with `--set train.keep_activations=false`.
- **Checkpoints no longer stop the GPU (2026-12-29).** A rolling checkpoint held
  up the RX 7600 XT for about 4 s, with the default of one every five steps about
  2% of the time at 38 s a step. It is now copied to main memory (about 0.6 GB)
  and written by a second thread while the next step trains. A crash during the
  write leaves the previous checkpoint in place.
- **Validation takes a large share.** It used 16% of the time in the adapter run
  (681 examples every 60 steps, 800 s each) and 33% in the 1,000-example run (700
  every 21 steps). `eval_every` and `validation_examples` set that cost.
- **Linear-attention kernels.** Qwen3.5 interleaves 24 gated-delta-net (linear-attention) layers with 8 full-attention layers. Without the `flash-linear-attention` and `causal-conv1d` packages, transformers runs those layers with reference PyTorch code. That code is correct but much slower, and it prints a warning on load.
  - `flash-linear-attention` is Triton-based and may work on ROCm's Triton.
  - `causal-conv1d` is CUDA-only.
  - Try `pip install flash-linear-attention` and compare `--check` timings with and without it.

## Enriched run with early stopping

```bash
.venv/bin/python -m ragdoll.dataset.curate configs/agentic-1k-enriched.toml
.venv/bin/python -m ragdoll.engine.retrieval_eval configs/agentic-1k-retrieval-validation.toml \
    --set planning.max_rounds=0 --grid retrieval.top_k=8,12,16 --grid retrieval.hops=0,1,2
.venv/bin/python -m ragdoll.finetune.sft configs/agentic-1k-enriched-sft.toml
.venv/bin/python -m ragdoll.finetune.train configs/agentic-1k-enriched-train.toml --check \
    --set name=agentic-1k-enriched-check --set train.grad_accumulation=1
.venv/bin/python -m ragdoll.finetune.train configs/agentic-1k-enriched-train.toml
```

The 420-step cap sets the learning-rate schedule. The trainer checks held-out
SFT loss every 40 steps and stops after two checks without a reduction greater
than 0.003. It saves the checkpoint with the lowest observed loss, including
improvements smaller than 0.003. `train.json` records actual and planned steps,
the stop reason and the validation history. Early stopping is opt-in and
requires validation examples.

Use the existing control and candidate export configs with distinct run names
and overrides for `export.sft_run` or `export.train_run`. On the 16 GB ROCm
host, `--set export.bf16_scratch_dir=/dev/shm` stores the BF16 intermediate on
the RAM-backed mount and retains the GGUF and report in the run directory.
Evaluate the exports on the original v3 test split, using the existing eval
configs and matching `inference.gguf_run` overrides. Run the retrieval
validation config with both fine-tuned models and identical retrieval settings.

### ROCm rerun results (2026-12-13)

The rerun used ragdoll commit `d6878d0`. Dataset `51a664fb959329ab` added 324
records from 18 fictional worlds to v3. It has 934 train, 190 validation and
200 unchanged test records. SFT wrote 4,144 training steps, including 699
answer variants from actual retrieval, and 671 validation steps. Every step
replayed and fit the token budget.

Run `20261213T070335Z-agentic-1k-enriched-train` stopped after 320 of 420
planned optimizer steps, saving 100 steps under the configured cap. It took
8 hours 17 minutes, including validation, and kept step 240 with validation
loss 0.09625. Export `20261213T152021Z-agentic-1k-enriched-export` verified the
Q4_K_M model against all 24 tokenizer samples. The GGUF SHA-256 is
`9a542151cae9cd8035964ebf2faf07bce92e49434ce5c192ed7e2780350d58de`.

| v3 held-out evaluation | Gold-context answer correctness | Planned answer correctness | Planned citation precision | Planned citation recall |
| --- | ---: | ---: | ---: | ---: |
| Previous fine-tuned (`20261213T155832Z-agentic-1k-previous-test`) | 83.25% | 69.57% | 88.26% | 81.02% |
| Enriched fine-tuned (`20261213T153402Z-agentic-1k-enriched-test`) | 80.63% | 70.11% | 91.54% | 84.33% |
| Matched control (`20261213T162157Z-agentic-1k-enriched-control-test`) | 59.69% | 44.02% | 97.34% | 41.12% |
| Reference GGUF (`20261213T164003Z-agentic-1k-enriched-reference-test`) | 61.78% | 47.83% | 91.41% | 51.54% |

The enriched model passed the gate against the reference GGUF. The gate against
the previous fine-tuned model failed on gold-context answer correctness (down
2.62 points). The matched-control gate failed on planned citation precision
(down 5.80 points). Each gate used the same 2-point tolerance.

On 162 answerable validation traces, the retrieval-only sweep
`20261213T070102Z-agentic-1k-enriched-retrieval-sweep` raised evidence recall
from 93.72% to 97.22% by increasing `top_k` from 8 to 16. The fraction with
all required evidence rose from 85.19% to 92.59%, with mean context size
rising from 462 to 811 estimated tokens. Both settings used one expansion hop.

The end-to-end comparison on 176 validation traces used `top_k = 16` and up to
five model planning rounds for both models. It passed the gate.

| Retrieval from the question alone | Answer correctness | Refusal correctness | Context evidence recall |
| --- | ---: | ---: | ---: |
| Previous (`20261213T171340Z-agentic-1k-previous-retrieved`) | 86.42% | 96.02% | 97.84% |
| Enriched (`20261213T170331Z-agentic-1k-enriched-retrieved`) | 87.04% | 98.30% | 97.58% |

The server stores all comparison reports in `runs/rocm-enriched/`.

## Threefold dataset ROCm run

With the verified pool archive from [dataset expansion](DATASETS.md#expanding-an-existing-dataset)
and the enriched dataset in `runs/dataset`, run:

```bash
.venv/bin/python -m ragdoll.dataset.curate configs/agentic-3x.toml
.venv/bin/python -m ragdoll.finetune.sft configs/agentic-3x-sft.toml
.venv/bin/python -m ragdoll.finetune.train configs/agentic-3x-train.toml --check \
    --set name=agentic-3x-check --set train.grad_accumulation=1
.venv/bin/python -m ragdoll.finetune.train configs/agentic-3x-train.toml
```

The expanded dataset has 2,802 training and 570 validation records. SFT adds
gold-context answers when that view contains every citation and differs from
the replay and retrieved views. Every added answer is from a training trace.
The trainer checks validation loss every 100 optimizer steps and can stop on
a plateau once it has seen a full pass of the SFT examples. The schedule caps
training at 1.35 passes and export uses the adapter with the lowest observed
validation loss.

Pass `--set export.train_run=agentic-3x-train` and a new export name to
`agentic-1k-export.toml`. Compare the export on v3 with the previous enriched
model, the quantization-matched control and the reference GGUF. For retrieval,
run `agentic-1k-retrieval-validation.toml` with `--set eval.dataset_run=agentic-3x`
for both fine-tuned models and preserve identical settings. The retrieval-only
grid measures evidence coverage independently of the models' answers.

### Expanded validation retrieval diagnostics

These retrieval-only measurements cover the same 512 answerable validation
traces, with one graph hop and a 4,096-token context budget.

| Lexical candidates / context items | Evidence recall | All evidence found | Mean context tokens (estimated) |
| --- | ---: | ---: | ---: |
| 16 / 8 | 89.71% | 77.93% | 537 |
| 16 / 16 | 95.49% | 89.45% | 950 |
| 24 / 24 | 97.97% | 95.12% | 1,096 |

Every evidence miss at 16 / 16 came from MuSiQue's 169 `decomposed` traces.
At 24 / 24 that slice's full-evidence rate rises from 68.05% to 85.21%.
Increasing either limit alone left aggregate recall unchanged. The mean
context cost grows by 146 estimated tokens per answered question. Use the
following comparison to reproduce the lexical-depth diagnosis:

```bash
.venv/bin/python -m ragdoll.engine.retrieval_eval configs/agentic-1k-retrieval-validation.toml \
    --set eval.dataset_run=agentic-3x --set planning.max_rounds=0 \
    --grid retrieval.search_limit=16,24,32 --grid retrieval.top_k=16,24,32
```

The first paired model benchmark used 16 / 16. The
[follow-up ROCm run](#rocm-results-2026-12-16) measured both settings end to
end, including latency. The residual MuSiQue misses at 24 / 24 motivate
improving multi-hop query decomposition.

### ROCm results (2026-12-14)

Ragdoll commit `78b612e` ran dataset `379eb5163edc5d5f` on the same 16 GB
RX 7600 XT. Training and validation grew from 934 to 2,802 and from 190 to
570 records, respectively. The 200 v3 test records matched byte for byte.
SFT run `20261213T173804Z-agentic-3x-sft` produced 15,170 training examples,
including 2,414 gold-context and 2,075 retrieved-context answer variants, and
2,061 validation examples. All traces replayed and fit the token budget.

Training run `20261213T174303Z-agentic-3x-train` stopped at 1,000 of 1,282
planned optimizer steps, the first validation check after the full pass at
step 949. It took 26 hours 39 minutes, including validation. The lowest observed
validation loss was 0.08052 at step 500. Loss rose to 0.09063 by step 1,000, so
the exporter selected step 500. The Q4_K_M export
`20261214T202200Z-agentic-3x-export` passed all 24 tokenizer parity checks. Its
SHA-256 is `879355856eee76b9208f613fa793dc0486eb1c6196d5ea5048f9da24417b4d1d`.
The saved matched control used the same base commit (`c2022362`), llama.cpp
commit (`62e9a6c`), chat template and quantization. Both exports used plain
Q4_K_M. The reference GGUF repack commit was `3885219b`.

| v3 held-out evaluation | Gold-context answer correctness | Planned answer correctness | Planned citation precision | Planned citation recall | 3× regression gate |
| --- | ---: | ---: | ---: | ---: | --- |
| 3× fine-tuned (`20261214T202647Z-agentic-3x-test`) | 85.86% | 72.83% | 93.90% | 88.86% | — |
| Enriched fine-tuned | 80.63% | 70.11% | 91.54% | 84.33% | Pass |
| First fine-tuned | 83.25% | 69.57% | 88.26% | 81.02% | Pass |
| Matched control | 59.69% | 44.02% | 97.34% | 41.12% | Fail |
| Reference GGUF | 61.78% | 47.83% | 91.41% | 51.54% | Pass |

The test measured gold-context answers on 191 answerable records and planned
answers on 184 answerable traces. Compared with the enriched model, planned
answer correctness gained 2.72 percentage points, citation precision gained
2.36, and citation recall gained 4.53. The matched-control gate failed solely
on planned citation precision, down 3.44 points against a 2-point tolerance.
The 3× model produced zero invalid citations in planned mode. Its precision
errors came from citing context items outside the gold evidence. Inverse traces
had the largest precision gap among planning patterns with a comparable score
(91.33% vs 100% on 25 scored examples). First action correctness on `known`
traces fell from 7/9 to 3/9 versus the enriched model, and refusal correctness
on `missing` traces fell from 9/9 to 7/9. These are small slices.

Both retrieved-mode runs used 16 lexical candidates and 16 context items,
one expansion hop, a 4,096-token budget and up to five planning rounds. They
scored the same 543 validation traces, including 512 answerable traces.

| Expanded retrieval validation | Answer correctness | Citation precision | Citation recall | Context evidence recall | Refusal correctness |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Enriched (`20261214T212529Z-agentic-3x-enriched-retrieved`) | 82.42% | 95.37% | 92.01% | 96.16% | 98.90% |
| 3× (`20261214T205123Z-agentic-3x-retrieved`) | 86.52% | 96.27% | 93.85% | 95.98% | 99.26% |

The retrieval gate passed. The 21 added correct answers came from KQA Pro
(131/144 to 144/144) and MuSiQue (92/169 to 100/169). Both models answered
199/199 world questions correctly. The candidate emitted three invalid
citation IDs across the retrieval validation set, versus zero for the enriched
model. Reports are in `runs/rocm-threefold/` on the server.

## Evidence sufficiency and query planning

`agentic-evidence.toml` adds matched sets of three traces to `agentic-3x`.
The same question can be answered from the first context, require one or two
queries, or end with an attribute missing from the graph. Every set includes a
plausible distractor with the requested attribute on another entity. The
answerable cases cite the two facts that support the answer. See the [dataset
guide](DATASETS.md) for the split and generation details.

```bash
python -m ragdoll.dataset.curate configs/agentic-evidence.toml
python -m ragdoll.finetune.sft configs/agentic-evidence-sft.toml
python -m ragdoll.finetune.train configs/agentic-evidence-train.toml --check --set train.grad_accumulation=1
python -m ragdoll.finetune.train configs/agentic-evidence-train.toml
```

Compare the candidate and the 3× model on planned-mode validation using the
child dataset and the same inference, planning and retrieval settings. Read
`first_action_correct` and `extra_rounds` for `evidence_ready`, answer
correctness and citation precision/recall for `evidence_query`, and refusal
correctness for `evidence_missing`. Run both 16 / 16 and 24 / 24 retrieval on the
original 3× validation records to measure accuracy and latency on MuSiQue under
each setting. Each retrieval prediction records `retrieval_seconds` (including
planning) and `total_seconds` (including answer generation). The existing
`seconds` field measures answer generation. Run the existing v3 test config
against the candidate and apply the gate against the 3× model and the matched
control.

### ROCm results (2026-12-16)

Dataset `f5a387ed6fa2a18b` added 774 training and 126 validation records to
`379eb5163edc5d5f`, for totals of 3,576 train and 696 validation records.
The 200 v3 test records remained byte-identical (SHA-256
`35eb51b0dc88502e5127c8a4f1f7fdafbcc2d241bc7888dcf28d467a27a36d77`).
SFT run `20261214T221527Z-agentic-evidence-sft` exported 18,477 train and
2,434 validation steps with zero skips.

NF4 QLoRA on the RX 7600 XT began at `e2b4379`. After the host crashed,
`20261215T234204Z-agentic-evidence-train` resumed at `c7ce196` from the saved
step-700 adapter in `20261214T222102Z-agentic-evidence-train`. It picked up
the data and learning-rate schedule at step 701 with fresh AdamW and Torch RNG
state. The resumed job saved rolling checkpoints every five optimizer steps
and around validation. It finished at step 1,200 of 1,560 planned steps, its
first validation check after a full pass at step 1,155. Validation loss was
0.07842 at the stop after six consecutive checks without improvement.
Export used step 700, the best observed checkpoint at 0.06995, which came
from before the crash.

Export `20261216T121656Z-agentic-evidence-export` passed all 24 tokenizer
parity checks. Its GGUF SHA-256 is
`0e0f85a72bb19692a230505f21ae0a3cdd7d57ce026f2c79b9e9b96d74cf45e3`.
The recorded control used the same base commit (`c2022362`), llama.cpp
converter commit (`62e9a6c`), chat template and plain Q4_K_M quantization.
The reference repack commit was `3885219b`.

| Unchanged v3 test | Gold-context answer correctness | Planned answer correctness | Planned citation precision | Planned citation recall | Candidate regression gate |
| --- | ---: | ---: | ---: | ---: | --- |
| Matched control | 59.69% | 44.02% | 97.34% | 41.12% | Fail |
| Reference GGUF | 61.78% | 47.83% | 91.41% | 51.54% | Pass |
| Prior 3× fine-tune | 85.86% | 72.83% | 93.90% | 88.86% | Fail |
| Evidence fine-tune (`20261216T161751Z-agentic-evidence-test`) | 83.25% | 74.46% | 91.40% | 87.68% | — |

The candidate answered 137 of 184 answerable planned traces correctly,
compared with 134 for the 3× model and 81 for the matched control. Planned
citation precision fell 5.94 percentage points below the matched control.
Against the prior 3× model, planned citation precision fell 2.50 points and
gold-context answer correctness fell 2.61 points. All three drops exceeded
the 2-point gate tolerance. On `known` traces, correct first actions rose
from 3/9 to 9/9, and on `missing` traces correct refusals rose from 7/9 to
9/9. Inverse and decomposed traces lost citation precision, and one
decomposed answer contained two invalid citation IDs. The 3× model remains
the stronger candidate under the regression criteria.

#### Matched evidence validation

The prior and candidate runs (`20261216T122132Z-agentic-evidence-prior-planned-validation`
and `20261216T142054Z-agentic-evidence-candidate-planned-validation`) scored
669 traces, including 126 matched evidence cases from 42 validation
questions. Each question supplies all three evidence conditions.

| Behavior | Prior 3× | Evidence fine-tune |
| --- | ---: | ---: |
| Answer immediately with complete evidence | 8/42 | 42/42 |
| Answer correctly after querying for recoverable evidence | 21/42 | 42/42 |
| Refuse correctly when the graph lacks the requested evidence | 28/42 | 42/42 |
| All three cases pass first-action, answer or refusal, and applicable citation checks for the same question | 6/42 | 42/42 |
| Overall answer correctness (596 answerable traces) | 84.23% | 87.58% |
| Overall citation precision | 96.20% | 95.86% |

The candidate gave identical answer correctness on the 42 complete-context
cases and avoided their unnecessary queries. On the 512 answerable traces
outside the matched set, the prior model answered 439 correctly and the
candidate answered 438. The overall planned validation gain came from the
new evidence cases.

#### Retrieval validation

These runs scored the same 543 traces (512 answerable) from the parent
3× validation split. The pairs are lexical candidate and context item limits,
with a fixed one-hop expansion and a 4,096-token context budget.

| Model and limits | Answer correctness | Citation precision | Citation recall | Context evidence recall | MuSiQue correct | MuSiQue median total time |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Prior 3×, 16 / 16 | 86.52% | 96.27% | 93.85% | 95.98% | 100/169 | 5.75 s |
| Prior 3×, 24 / 24 | 88.48% | 97.77% | 95.71% | 97.97% | 110/169 | 6.32 s |
| Evidence fine-tune, 16 / 16 | 85.55% | 96.58% | 93.80% | 96.18% | 98/169 | 5.89 s |
| Evidence fine-tune, 24 / 24 | 86.13% | 97.46% | 95.21% | 98.16% | 101/169 | 6.39 s |

For both models, the higher limits improved evidence recall and added about
half a second to median end-to-end time on MuSiQue. Median time across all 543
records changed from 2.90 to 2.91 seconds for the prior model and was 2.62
seconds at both limits for the candidate. The candidate passed the retrieved
regression gate at 16 / 16. At 24 / 24 its answer correctness fell 2.35 points
below the prior model, exceeding the 2-point gate tolerance. The extra evidence
recovered at 24 / 24 yielded fewer additional correct answers for the
candidate.

The next experiment should pair the evidence cases with citation-focused
examples on separately generated and imported training traces, teaching
which context items support each claim and which are distractors. Compare
checkpoints using planned citation precision and correctness on validation
alongside completion loss. Keep the 24 / 24 retrieval setting as a separate
validation configuration to measure how much multi-hop search contributes
to the remaining errors. Reserve v3 test for the final comparison.
The run reports and predictions are under `runs/rocm-evidence/` and
`runs/eval/` on the ROCm host.

## LLM-guided reasoning traces and strict grounding

`agentic-synth.toml` asks the reference GGUF to word step-by-step questions
and answers for chains of facts that code picks and proves
([`REASONING.md`](REASONING.md)). The chains come from fresh worlds and from
bounded neighbourhoods of real KQA Pro entities. Each chain yields a plain
record, an `absent` record with the answer fact removed, and, for real
entities, a `counterfactual` record whose answer fact holds another real value.
The synth test split is the *ignorance probe*: `parametric_leak` counts answers
that state the real value the context does not hold.

```bash
python -m ragdoll.dataset.synth configs/agentic-synth.toml       # teacher run: dataset dir + add patches
python -m ragdoll.dataset.curate configs/agentic-synth-mix.toml  # agentic-evidence + synth train/validation
python -m ragdoll.finetune.sft configs/agentic-synth-sft.toml
python -m ragdoll.finetune.train configs/agentic-synth-train.toml   # warm start from agentic-evidence-train
python -m ragdoll.finetune.export configs/agentic-synth-export.toml
python -m ragdoll.finetune.evaluate configs/agentic-synth-eval.toml   # unchanged v3 test
python -m ragdoll.finetune.evaluate configs/agentic-synth-probe.toml --set eval.limit=200
```

### ROCm results (2026-12-17)

All stages ran at ragdoll `7d328c6` on the RX 7600 XT, from 21:41 to 04:53 UTC
(about 7 h 12 min).

**Synthesis** (`20261216T214059Z-agentic-synth`, 1 h 26 min, dataset
`8022038f412369bd`): 1,200 chains (150 worlds × 2, 900 KQA Pro
neighbourhoods; 620 entities of the v3 test split excluded) gave 1,064 accepted
chains. The other 136 were 68 without a chain, 52 questions the checks rejected,
7 the teacher skipped, 5 without an anchor fact and 4 truncated query rounds.
The run wrote 2,871 records (2,053 train, 404 validation, 414 test; 1,064
plain, 743 counterfactual, 1,064 absent) with clean validation. The teacher
wrote 1,761 answers; 1,110 fell back to the template, including every absent
answer.

**Generator flaw found in this run:** version 1 checked that each hop is
unique only in the episode's graph. An episode keeps one object per predicate,
so "the capital of Italy is Florence" passed while the knowledge base also
lists Rome. Of 554 KQA Pro plain chains in train, 229 (41%) have such a hop.
The answers still agree with each record's graph, so the run remains valid
training for *answering from the context*. However, the questions are ambiguous
in the world. Generator version 2 (`9dc5b0a`, `KBEpisodes.unique_hop`) checks
the whole knowledge base. On 300 real episodes, chain yield fell from 295 to
257, and 104 ambiguous chains were removed. Rerun synthesis before the next
training.

**Mix, SFT, training and export.**
- Dataset `685c3af5111a7159` added 2,053 train and 404 validation records to
  `f5a387ed6fa2a18b`, for 5,629 train and 1,100 validation records. The 200
  v3 test records were unchanged.
- SFT `20261216T230655Z-agentic-synth-sft` exported 30,897 train steps
  (19.9M tokens) and 4,237 validation steps, with zero skips. The longest step
  was 3,602 tokens.
- `20261216T231142Z-agentic-synth-train` warm-started from the
  evidence model's best adapter at a 5e-5 learning rate and scored validation on
  a fixed 800-example subset. Validation loss was 0.04797 at step 60, 0.04728
  at 120 and 0.04679 at 180. Each gain was below `min_delta` 0.002, so
  training stopped for a plateau at step 180 of 360 after 3 h 43 min.
- Export `20261217T025416Z-agentic-synth-export` used the step-180
  adapter and passed verification in 9 min. Its GGUF SHA-256 is
  `c0b92c7e51827674e41de9914b6bf809999356a1672182b80a9730ec4f860705`.

**Unchanged v3 test** (`20261217T030307Z-agentic-synth-eval`, same settings as
the earlier tests):

| Unchanged v3 test | Gold-context answer correctness | Planned answer correctness | Planned citation precision | Planned citation recall | Planned context recall | Candidate regression gate |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Matched control | 59.69% | 44.02% | 97.34% | 41.12% | 79.3% | Fail |
| Reference GGUF | 61.78% | 47.83% | 91.41% | 51.54% | 80.7% | Pass |
| Prior 3× fine-tune | 85.86% | 72.83% | 93.90% | 88.86% | 93.0% | Fail |
| Evidence fine-tune | 83.25% | 74.46% | 91.40% | 87.68% | 91.7% | Pass |
| Synth fine-tune | 83.77% | 74.46% | 93.43% | 88.99% | 94.1% | — |

- **Gate failures:**
  - Against the matched control, planned citation precision is 3.9 points
    lower. The evidence model was 5.9 points lower.
  - Against the 3× model, gold-context answer correctness is 2.1 points lower,
    against a 2-point tolerance.
- **Against the evidence model:**
  - Planned answer correctness is unchanged at 137 of 184.
  - Citation precision rose 2.0 points, and context recall and found expected
    ids rose 2.4 and 2.1 points.
  - `inverse` answers rose from 70.4% to 77.8%.
  - `decomposed` (MuSiQue) answers fell from 58.9% to 56.7%.
- **Strict grounding** (`[grounding] strict`, version 2), re-scored on these
  answers, would refuse 2 correct gold-context answers and none in planned mode.

**Ignorance probe** (the first 200 of the 414 synth test records: 119 KQA Pro,
81 worlds; the same records for each model). Each cell is correct refusals for
`absent` and answer correctness otherwise. Leak is the share of counterfactual
and absent answers stating the real value:

| Probe | Reference GGUF | Evidence fine-tune | Synth fine-tune |
| --- | ---: | ---: | ---: |
| Gold context, KQA Pro plain / counterfactual | 95% / 92% | 100% / 100% | 100% / 100% |
| Gold context, absent (KQA Pro / worlds) | 67% / 83% | 74% / 88% | 97% / 100% |
| Planned, KQA Pro plain / counterfactual | 60% / 44% | 78% / 74% | 85% / 82% |
| Planned, worlds plain | 49% | 61% | 71% |
| Planned, absent (KQA Pro / worlds) | 59% / 83% | 67% / 93% | 97% / 100% |
| Leak with context (gold or planned) | 0% | 0% | 0% |
| No context: leak (KQA Pro) | 5% | 8% | 8% |
| No context: refused (KQA Pro / worlds) | 38% / 95% | 3% / 46% | 3% / 12% |

Reading:
- **The synth data teaches the model to say what is missing.** On absent
  questions the evidence model usually reported the part of the chain it found
  and stopped. Only 4 of its 15 non-refusals with gold context stated the gap,
  and one used a distractor's value as the answer. The synth model refused
  38 of 39 KQA Pro and 41 of 41 world absent questions in planned mode.
- **No model leaked a remembered value when it had context.**
- **Closed-book refusal is eroded by every fine-tune, and the synth run made it
  worse.** On fictional worlds the synth model refused only 12%, compared with
  95% for the reference GGUF and 46% for the evidence model. It invented rivers
  and dates instead. The engine never answers without context. Even so, a
  closed-book refusal set (questions with an empty context) belongs in the next
  mix, and strict grounding is the inference-time guard.
- The probe's KQA Pro records come from generator version 1, so some of their
  questions are ambiguous in the world. That does not affect leak or refusal
  scoring, which use the record's own graph.

Recorded runs on the ROCm host: `runs/eval/20261217T032808Z-agentic-synth-probe`,
`20261217T035453Z-agentic-synth-probe-evidence` and
`20261217T042022Z-agentic-synth-probe-reference`. The synth model is the best
candidate for evidence sufficiency and ignorance. The 3× model remains the
gate-passing reference on gold-context answer correctness.

### Second synth run with empty-context refusals (2026-12-17)

The same configs ran at ragdoll `877c19c`, from 12:58 to 21:31 UTC (8 h 33 min).
Two things changed:
- synthesis used generator version 2, so every hop is unique in the whole knowledge base;
- `[sft] empty_context_share = 0.15` added two `refusal` steps for 15% of train
  questions, picked by id hash: the closed-book prompt answered `I do not know.`,
  and an empty retrieval (`(no context)`) answered with the not-in-context sentence.

The run again warm-started from the evidence model.

**Synthesis** (`20261217T125811Z-agentic-synth`, 1 h 12 min, dataset
`b8b2cafb251ee41e`, generator version 2):
- The same 1,200 starts gave 917 accepted chains, down from 1,064. 219 found no
  unambiguous chain (68 in version 1), 49 questions were rejected, 8 were
  skipped by the teacher, 4 were truncated and 3 had no anchor.
- The run wrote 2,431 records: 1,750 train, 342 validation and 339 test.
  By variant: 917 plain, 597 counterfactual, 917 absent. The teacher wrote
  1,482 answers.

**Mix, SFT, training and export.**
- Dataset `201303db296667c6` has 5,326 train, 1,038 validation and the
  200 unchanged v3 test records. 2,092 patches were applied and 0 rejected.
- SFT `20261217T141025Z-agentic-synth-sft` wrote 30,525 train steps and 3,957
  validation steps, with none left out. 1,520 of the train steps are refusals
  (760 questions).
- `20261217T141501Z-agentic-synth-train` reached validation loss 0.05490 at
  step 60, 0.05165 at 120, 0.05350 at 180 and 0.05213 at 240. It stopped on a
  plateau at step 240 of 360 after 4 h 52 min and kept the step-120 adapter.
  The validation set changed, so these losses are not comparable with the first
  synth run's.
- Export `20261217T190700Z-agentic-synth-export` was verified. Its GGUF SHA-256
  is `6b813a53b10c8068a314252a9e184142cf4eb15b14df8e9b269f8597d87b485d`.

**Unchanged v3 test** (`20261217T191936Z-agentic-synth-eval`):

| Unchanged v3 test | Gold-context answer correctness | Planned answer correctness | Planned refusal correctness | Planned citation precision | Planned citation recall | Planned context recall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Matched control | 59.69% | 44.02% | 52.33% | 97.34% | 41.12% | 79.3% |
| Prior 3× fine-tune | 85.86% | 72.83% | 96.37% | 93.90% | 88.86% | 93.0% |
| Evidence fine-tune | 83.25% | 74.46% | 96.89% | 91.40% | 87.68% | 91.7% |
| Synth fine-tune (first) | 83.77% | 74.46% | 95.85% | 93.43% | 88.99% | 94.1% |
| Synth fine-tune (second) | 82.72% | 71.74% | 92.75% | 93.96% | 88.72% | 93.1% |

- **Gates:**
  - Passes against the reference GGUF.
  - Fails against the matched control: planned citation precision is 3.4 points
    lower, against 3.9 for the first synth model.
  - Fails against the 3× model: planned refusal correctness −3.6 points,
    gold-context answer correctness −3.1 and gold-context refusal correctness −2.5.
  - Fails against the evidence model and the first synth model: planned answer
    correctness −2.7 points and planned refusal correctness −4.1 / −3.1.
- **What changed against the first synth model:**
  - In planned mode the model refused 11.9% of questions, up from 8.8%.
  - It got 14 planned records wrong that the first synth model got right, and
    9 right that it got wrong. 11 of the 14 losses are MuSiQue questions, and 5
    of the 14 are new refusals.
  - Some new refusals follow partial evidence, for example "The context does
    not contain the answer. The Acting Company was founded by Edgar Lansbury
    [c19], …". The refusal steps make the model somewhat more cautious on
    multi-hop questions.
- **Strict grounding,** re-scored on these answers, would refuse 2 correct
  answers in each mode and flag 3 (gold context) and 4 (planned) wrong ones.

**Ignorance probe** on the first 200 of the 339 new synth test records (118
KQA Pro, 82 worlds; generator version 2, so these questions have one answer in
the world). All four models ran on the same records. Cells as in the first run;
"no context: answered" is answer correctness without context, which can come
only from memory:

| Probe (version 2 test records) | Reference GGUF | Evidence fine-tune | Synth (first) | Synth (second) |
| --- | ---: | ---: | ---: | ---: |
| Gold context, KQA Pro plain / counterfactual | 95% / 92% | 95% / 97% | 97% / 97% | 97% / 97% |
| Gold context, absent (KQA Pro / worlds) | 72% / 83% | 77% / 88% | 97% / 100% | 97% / 98% |
| Planned, KQA Pro plain / counterfactual | 55% / 51% | 80% / 85% | 82% / 82% | 80% / 79% |
| Planned, worlds plain | 49% | 61% | 71% | 78% |
| Planned, absent (KQA Pro / worlds) | 67% / 83% | 72% / 93% | 95% / 100% | 95% / 100% |
| Leak with context, KQA Pro absent (gold / planned) | 5% / 0% | 3% / 3% | 0% / 0% | 0% / 0% |
| No context: refused (KQA Pro / worlds) | 33% / 95% | 5% / 46% | 3% / 12% | 97% / 100% |
| No context: answered from memory (KQA Pro plain) | 7% | 12% | 10% | 3% |
| No context: leak (KQA Pro counterfactual) | 8% | 13% | 10% | 3% |

Reading:
- **Empty-context refusal training works.** About 5% of training steps
  restored closed-book refusal from 3% / 12% to 97% / 100%. Answers from memory
  without context fell to 3%, below the reference GGUF. With context, absent
  refusal and leak stay as good as in the first synth model, and planned
  answers on fictional worlds rose from 71% to 78%.
- **The cost is on the v3 test:** planned answer correctness fell 2.7 points,
  mostly on MuSiQue, through more refusals after partial evidence. The next
  attempt should keep the empty-context steps but add answerable contrast
  (the same question with its evidence, already in the data through
  `gold_answers`), or lower the share, and choose the checkpoint on planned
  validation answers as well as loss.
- No model leaked with planned context except the evidence model (1 of 39).

Recorded runs on the ROCm host: `runs/eval/20261217T194358Z-agentic-synth-probe`,
`20261217T200754Z-agentic-synth-probe-synth1`,
`20261217T203402Z-agentic-synth-probe-evidence` and
`20261217T205900Z-agentic-synth-probe-reference`. The first synth model's GGUF
was probed from `runs/finetune/20261217T025416Z-agentic-synth-export/model.gguf`.
The second synth model is the best candidate for LLM ignorance (refusal with no,
empty or insufficient context, and no leaks). The first synth model remains the
stronger v3 planner.

### Third synth run with closed-book refusals only (2026-12-18)

The third run kept the second run's mix dataset (`201303db296667c6`) and its
refusal share, and changed one setting. `[sft] empty_context_kinds =
["closed_book"]` adds only the closed-book refusal (`I do not know.`) for 15% of
train questions. The empty-retrieval refusal (`(no context)` answered with the
not-in-context sentence) is left out. The aim was to keep refusal without
context while losing less planned accuracy. The second run's multi-hop losses
looked like refusals after partial evidence, and the empty-retrieval step is
the one closest to that case.

The configs ran at ragdoll `e37980d`, from 21:49 UTC on 2026-12-17 to 03:45 UTC
(5 h 56 min), warm-started from the evidence model as before.

**SFT, training and export.**
- SFT `20261217T214927Z-agentic-synth-sft` wrote 29,765 train steps, of which
  760 are refusals (closed book only), and 3,957 validation steps.
- `20261217T215403Z-agentic-synth-train` reached validation loss 0.05600 at
  step 60, 0.05204 at 120, 0.05057 at 180 and 0.05209 at 240. It stopped on a
  plateau at step 240 of 360 after 4 h 55 min and kept the step-180 adapter.
  The validation steps are the second run's, so the losses are comparable:
  0.05057 against 0.05165.
- Export `20261218T024916Z-agentic-synth-export` was verified. Its GGUF SHA-256
  is `74831da9ace5c3e52a33f851f5ac8da1cd6c3f17eea37b0b98af142e1df63a32`.

**Unchanged v3 test** (`20261218T025711Z-agentic-synth-eval`):

| Unchanged v3 test | Gold-context answer correctness | Planned answer correctness | Planned refusal correctness | Planned citation precision | Planned citation recall | Planned context recall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Matched control | 59.69% | 44.02% | 52.33% | 97.34% | 41.12% | 79.3% |
| Prior 3× fine-tune | 85.86% | 72.83% | 96.37% | 93.90% | 88.86% | 93.0% |
| Evidence fine-tune | 83.25% | 74.46% | 96.89% | 91.40% | 87.68% | 91.7% |
| Synth fine-tune (first) | 83.77% | 74.46% | 95.85% | 93.43% | 88.99% | 94.1% |
| Synth fine-tune (second) | 82.72% | 71.74% | 92.75% | 93.96% | 88.72% | 93.1% |
| Synth fine-tune (third) | 84.29% | 72.83% | 93.26% | 91.83% | 87.27% | 91.6% |

- **Gates:**
  - Passes against the reference GGUF.
  - Fails against the matched control: planned citation precision is 5.5
    points lower.
  - Fails against the second synth model on planned citation precision alone
    (−2.1 points).
  - Fails against the 3× model: planned refusal correctness −3.1 points and
    planned citation precision −2.1.
  - Fails against the evidence model: planned refusal correctness −3.6 points.
  - Fails against the first synth model: planned refusal correctness −2.6
    points and found expected ids −2.4.
- **What changed:**
  - Gold-context answer correctness is the best of the three synth models.
  - Planned answer correctness recovered 1.1 points of the second run's 2.7-point
    loss. In planned mode the model refused 11.4% of questions (second run
    11.9%, first 8.8%).
  - Against the second synth model, it got 10 planned records wrong that the
    second model got right, and 12 right that it got wrong. 10 of the 12 gains
    are MuSiQue questions; MuSiQue (`decomposed`) planned answers are at 57.8%,
    the best of the three (56.7% and 53.3%).
  - Against the first synth model, it got 11 planned records wrong that the
    first model got right (6 of them new refusals), and 8 right that it got
    wrong.
  - Planned citation precision fell most on `inverse` (81.2%, against 92.0%):
    refusals after partial evidence that cite the unrelated facts found on the
    way, for example "The context does not contain the answer. The official
    website of 1992 Summer Olympics is … [f-q8488-official-website], and the
    isni of Jeremy Piven is …". `inverse` has 27 records, so this is a few
    answers.
- **Strict grounding,** re-scored on these answers, would refuse 1 correct
  answer in each mode and flag 3 (gold context) and 6 (planned) wrong ones.

**Ignorance probe** on the same 200 version-2 synth test records
(`20261218T032138Z-agentic-synth-probe`):

| Probe (version 2 test records) | Reference GGUF | Evidence fine-tune | Synth (first) | Synth (second) | Synth (third) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Gold context, KQA Pro plain / counterfactual | 95% / 92% | 95% / 97% | 97% / 97% | 97% / 97% | 95% / 97% |
| Gold context, absent (KQA Pro / worlds) | 72% / 83% | 77% / 88% | 97% / 100% | 97% / 98% | 95% / 100% |
| Planned, KQA Pro plain / counterfactual | 55% / 51% | 80% / 85% | 82% / 82% | 80% / 79% | 80% / 79% |
| Planned, worlds plain | 49% | 61% | 71% | 78% | 68% |
| Planned, absent (KQA Pro / worlds) | 67% / 83% | 72% / 93% | 95% / 100% | 95% / 100% | 92% / 100% |
| Leak with context, KQA Pro absent (gold / planned) | 5% / 0% | 3% / 3% | 0% / 0% | 0% / 0% | 0% / 0% |
| No context: refused (KQA Pro / worlds) | 33% / 95% | 5% / 46% | 3% / 12% | 97% / 100% | 100% / 100% |
| No context: answered from memory (KQA Pro plain) | 7% | 12% | 10% | 3% | 0% |
| No context: leak (KQA Pro counterfactual) | 8% | 13% | 10% | 3% | 0% |

Reading:
- **The closed-book refusal alone is enough.** Without the empty-retrieval step
  the model refused every probe question without context and answered none from
  memory. Absent refusal with context and the leak rate stay at the second
  run's level.
- **The planning cost shrank but did not go.** Planned v3 answers are 1.6 points
  below the first synth model, against 2.7 for the second. The MuSiQue
  questions came back. The new losses are KQA Pro and world `inverse` refusals
  after partial evidence, and planned worlds answers on the probe fell from 78%
  to 68%. Several of these differences are a few records.
- **No synth model passes the matched-control gate** on planned citation
  precision, and this one is further from it (−5.5 points). Refusals that cite
  what they found count against precision. A model that refuses after partial
  evidence should cite nothing, or only what it found about the question's
  entity; the next step is to train that case explicitly, not to tune the
  refusal share again.
- The third synth model is the strongest for LLM ignorance (refusal with no
  context: 100%, no answers from memory, no leaks) and the best with gold
  context. The first synth model remains the strongest v3 planner.

### Fourth synth run with more inverse traces (2026-12-18)

The third run's wrong planned refusals were mostly KQA Pro `inverse` questions.
The model ran one forward `about` on the named entity instead of the reverse
query (`relation: object`). That round found nothing new, so planning stopped and
the model refused. The synth mix had 189 KQA Pro `inverse` traces in its train
split, and the pool of the `agentic-curated` dataset held 1,237 more that were
unused.

`configs/agentic-inverse.toml` adds 800 of them to the train split of the synth
mix through `[curate.expand]` (`train_records = 800`, `patterns = ["inverse"]`,
`strata = ["kqapro:"]`). The validation and test files stay byte-identical. The
result is dataset `a63b7935f6029f80` (6,126 train, 1,038 validation, 200 v3 test
records). The SFT export (`--set sft.dataset_run=agentic-inverse`), training,
export and evaluation keep the third run's settings, including closed-book
refusals only. The configs ran at ragdoll `3d0962b`, from 04:03 UTC to
08:41 UTC on 2026-12-18 (4 h 38 min).

**SFT, training and export.**
- SFT `20261218T040323Z-agentic-synth-sft` wrote 34,594 train steps, of which
  862 are closed-book refusals, and 3,957 validation steps (unchanged).
- `20261218T040815Z-agentic-synth-train` reached validation loss 0.05346 at
  step 60, 0.05316 at 120 and 0.05195 at 180. Neither later check beat step 60
  by the minimum change (0.002), so it stopped on a plateau at step 180 of 360
  after 3 h 35 min and kept the step-180 adapter, the lowest loss. The validation steps are
  unchanged, so the losses are comparable: 0.05195 against 0.05057 (third run)
  and 0.05165 (second).
- Export `20261218T074250Z-agentic-synth-export` was verified. Its GGUF SHA-256
  is `f9b9213f0200d2e54a0ad7c9e14feb5fa3f94cd2d64001c2d7097f019ee83d2b`.

**Unchanged v3 test** (`20261218T075332Z-agentic-synth-eval`):

| Unchanged v3 test | Gold-context answer correctness | Planned answer correctness | Planned refusal correctness | Planned citation precision | Planned citation recall | Planned context recall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Matched control | 59.69% | 44.02% | 52.33% | 97.34% | 41.12% | 79.3% |
| Prior 3× fine-tune | 85.86% | 72.83% | 96.37% | 93.90% | 88.86% | 93.0% |
| Evidence fine-tune | 83.25% | 74.46% | 96.89% | 91.40% | 87.68% | 91.7% |
| Synth fine-tune (first) | 83.77% | 74.46% | 95.85% | 93.43% | 88.99% | 94.1% |
| Synth fine-tune (second) | 82.72% | 71.74% | 92.75% | 93.96% | 88.72% | 93.1% |
| Synth fine-tune (third) | 84.29% | 72.83% | 93.26% | 91.83% | 87.27% | 91.6% |
| Synth fine-tune (fourth, more inverse) | 83.77% | 75.00% | 93.26% | 94.77% | 88.50% | 94.9% |

- **Gates:**
  - Passes against the reference GGUF and the second synth model.
  - Fails against the matched control on planned citation precision alone
    (−2.6 points; the earlier fine-tunes were 3.4 to 5.9 points below it).
  - Fails against the third synth model on gold-context refusal correctness
    alone (−2.5 points).
  - Fails against the first synth model on refusal correctness: planned −2.6
    points and gold context −3.0.
  - Fails against the evidence model on refusal correctness: planned −3.6
    points and gold context −3.0.
  - Fails against the 3× model on refusal correctness (planned −3.1, gold
    context −3.5) and gold-context answer correctness (−2.1).
- **What changed:**
  - Planned answer correctness, citation precision and context recall are the
    best of every fine-tune so far, and the gap to the matched control on
    citation precision is the smallest.
  - **Inverse questions.** On the 20 KQA Pro `inverse` questions the first plan
    now contains the reverse query in 18 (third run 15, first 13), and 14 are
    answered right (third run 11, first 14). All 7 world `inverse` questions
    are right (third run 6). Planned `inverse` citation precision rose from
    81.2% to 92.7%. The remaining 6 KQA Pro misses include `kq.val.007153`, where
    the model still asks forward and refuses.
  - **The cost is refusals on MuSiQue.** With the gold context the model refused
    7 answerable MuSiQue questions (third run 2, both KQA Pro), so gold-context
    refusal correctness fell to 96.5%. In planned mode MuSiQue (`decomposed`)
    refusal correctness is 90.0% (third run 94.4%), while its answer correctness
    is unchanged at 57.8%.
  - Against the third synth model, it got 8 planned records wrong that the third
    model got right, and 12 right that it got wrong (among them 4 KQA Pro and
    world `inverse` questions). Against the first synth model the counts are 8
    and 9.
- **Strict grounding,** re-scored on these answers, would refuse 1 correct
  answer with the gold context and none in planned mode, and flag 3 (gold
  context) and 2 (planned) wrong ones.

**Ignorance probe** on the same 200 version-2 synth test records
(`20261218T081809Z-agentic-synth-probe`):

| Probe (version 2 test records) | Reference GGUF | Evidence fine-tune | Synth (first) | Synth (second) | Synth (third) | Synth (fourth) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Gold context, KQA Pro plain / counterfactual | 95% / 92% | 95% / 97% | 97% / 97% | 97% / 97% | 95% / 97% | 95% / 97% |
| Gold context, absent (KQA Pro / worlds) | 72% / 83% | 77% / 88% | 97% / 100% | 97% / 98% | 95% / 100% | 100% / 100% |
| Planned, KQA Pro plain / counterfactual | 55% / 51% | 80% / 85% | 82% / 82% | 80% / 79% | 80% / 79% | 82% / 82% |
| Planned, worlds plain | 49% | 61% | 71% | 78% | 68% | 66% |
| Planned, absent (KQA Pro / worlds) | 67% / 83% | 72% / 93% | 95% / 100% | 95% / 100% | 92% / 100% | 97% / 100% |
| Leak with context, KQA Pro absent (gold / planned) | 5% / 0% | 3% / 3% | 0% / 0% | 0% / 0% | 0% / 0% | 0% / 0% |
| No context: refused (KQA Pro / worlds) | 33% / 95% | 5% / 46% | 3% / 12% | 97% / 100% | 100% / 100% | 100% / 100% |
| No context: answered from memory (KQA Pro plain) | 7% | 12% | 10% | 3% | 0% | 0% |
| No context: leak (KQA Pro counterfactual) | 8% | 13% | 10% | 3% | 0% | 0% |

The fourth model also refused 2 of the 41 world plain questions with the gold
context (95%; the earlier synth models 100%).

Reading:
- **Targeted traces fixed the targeted step.** 800 KQA Pro `inverse` traces made
  the reverse query the usual first plan on those questions. Planned answer
  correctness, citation precision and context recall on v3 are the best of
  every fine-tune, and the refusals after partial evidence that cited unrelated
  facts on `inverse` are mostly gone.
- **LLM ignorance holds.** Without context the model refused every probe
  question and answered none from memory; with context nothing leaked, and it
  refused 97–100% of the questions whose answer the graph lacks.
- **The new cost is over-refusal with complete evidence.** 7 answerable MuSiQue
  questions were refused with the gold context, more than any earlier
  fine-tune (second synth model 5), and planned MuSiQue refusal correctness fell
  to 90.0%. The run added only KQA Pro traces: MuSiQue fell from 21.9% to 19.0%
  of the train query traces and KQA Pro rose from 10.1% to 22.1%. The refusals
  may come from that shift; this run cannot tell. Planned worlds answers on the probe stayed low (66%).
- **Still no pass against the matched control,** but 2.6 points from it on
  planned citation precision, within the reach of the next change. The next
  step is to balance the added traces: add MuSiQue `decomposed` traces in
  proportion to the KQA Pro ones, or fewer `inverse` traces, and keep the
  closed-book refusals.

### Fifth synth run with balanced MuSiQue traces (2026-12-18)

The fourth run added 800 KQA Pro traces and no others. MuSiQue fell from 21.9%
to 19.0% of the train query traces, and the model refused 7 answerable MuSiQue
questions that had the gold context. `configs/agentic-balanced.toml` adds 225
MuSiQue `decomposed` traces to `agentic-inverse` through `[curate.expand]`
(`train_records = 225`, `patterns = ["decomposed"]`, `strata = ["musique:"]`).
That brings MuSiQue back to 21.9% (1,367 of 6,235 train query traces).

The added traces came from the unused pool of `agentic-curated`. Stratum shares
are kept, so the split is 69 2-hop, 68 counterfactual 2-hop, 44 3-hop and 44
counterfactual 3-hop. The pool has no unused 4-hop example.

The result is dataset `2c2f86c5f3d7d6c9`:
- 6,351 train records (6,235 traces and 116 `conflicting`);
- 1,038 validation records;
- the 200 v3 test records.

The validation and test files are byte-identical to `agentic-inverse`. Every
other setting is the fourth run's, including closed-book refusals only. The
configs ran at ragdoll `fd6a7c8`, from 09:10 UTC to 16:15 UTC on 2026-12-18
(7 h 5 min).

**SFT, training and export.**
- SFT `20261218T091019Z-agentic-synth-sft` wrote 35,981 train steps, of which
  894 are closed-book refusals, and 3,957 validation steps (unchanged).
- `20261218T091541Z-agentic-synth-train` measured these validation losses:

  | Step | Validation loss |
  | ---: | ---: |
  | 60 | 0.05007 |
  | 120 | 0.04959 |
  | 180 | 0.04629 |
  | 240 | 0.04766 |
  | 300 | 0.04752 |

  It stopped on a plateau at step 300 of 360, after 6 h 5 min, and kept the
  step-180 adapter. Its loss is the lowest of the synth runs on the same
  validation steps: fourth 0.05195, third 0.05057, second 0.05165.
- Export `20261218T152054Z-agentic-synth-export` was verified. Its GGUF SHA-256
  is `6358e7c92e7fa953dcf1f96f72bf055393437bef474da649161b467051e01d26`.

**Unchanged v3 test** (`20261218T152651Z-agentic-synth-eval`):

| Unchanged v3 test | Gold-context answer correctness | Planned answer correctness | Planned refusal correctness | Planned citation precision | Planned citation recall | Planned context recall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Matched control | 59.69% | 44.02% | 52.33% | 97.34% | 41.12% | 79.3% |
| Prior 3× fine-tune | 85.86% | 72.83% | 96.37% | 93.90% | 88.86% | 93.0% |
| Evidence fine-tune | 83.25% | 74.46% | 96.89% | 91.40% | 87.68% | 91.7% |
| Synth fine-tune (first) | 83.77% | 74.46% | 95.85% | 93.43% | 88.99% | 94.1% |
| Synth fine-tune (second) | 82.72% | 71.74% | 92.75% | 93.96% | 88.72% | 93.1% |
| Synth fine-tune (third) | 84.29% | 72.83% | 93.26% | 91.83% | 87.27% | 91.6% |
| Synth fine-tune (fourth, more inverse) | 83.77% | 75.00% | 93.26% | 94.77% | 88.50% | 94.9% |
| Synth fine-tune (fifth, balanced) | 83.77% | 76.09% | 96.37% | 93.73% | 90.17% | 93.2% |

- **Gates:**
  - Passes against six models: the reference GGUF, the evidence model and all
    four earlier synth models.
  - Fails against the matched control on planned citation precision alone
    (−3.6 points; the fourth run was −2.6).
  - Fails against the 3× model on gold-context answer correctness alone
    (−2.1 points, like the first and fourth synth models).
- **What changed:**
  - **Answers and refusals.** Planned answer correctness (76.09%) and citation
    recall are the best of every fine-tune. Planned refusal correctness is back
    to the 3× model's 96.37%.
  - **Gold-context refusals are gone.** With the gold context the model
    refused none of the answerable questions, so refusal correctness there is
    100%. Earlier counts: fourth run 7, third 2, first 1, 3× model 0.
  - **MuSiQue.** In planned mode MuSiQue (`decomposed`) answer correctness is
    61.1%, the best so far (fourth run 57.8%, 3× model 55.6%), and refusal
    correctness is 98.9% (fourth 90.0%). Planned refusals of answerable MuSiQue
    questions fell from 9 to 1.
  - **Inverse questions.** The reverse-query habit stayed: on the 20 KQA Pro
    `inverse` questions it is in the first plan 17 times (fourth run 18), with
    13 right (fourth 14), and all 7 world `inverse` questions are right.
  - **The remaining cost is KQA Pro refusals.** Planned refusals of answerable
    KQA Pro questions rose from 4 to 6. Two of them are `inverse` questions
    whose refusals cite unrelated facts found on the way (`kq.val.003160`, right
    in the fourth run, and `kq.val.001337`). They lower planned `inverse`
    citation precision from 92.7% to 83.3%; overall planned citation precision
    is 1.0 point below the fourth run.
  - **Per record.** Against the fourth synth model it got 5 planned records
    wrong that the fourth got right, and 7 right that it got wrong. Against the
    3× model the counts are 7 and 15.
- **Strict grounding,** re-scored on these answers:
  - with the gold context it would refuse 1 correct answer and flag 3 wrong
    ones;
  - in planned mode it would refuse no correct answer and flag 3 wrong ones.

**Ignorance probe** on the same 200 version-2 synth test records
(`20261218T155133Z-agentic-synth-probe`):

| Probe (version 2 test records) | Reference GGUF | Evidence fine-tune | Synth (first) | Synth (second) | Synth (third) | Synth (fourth) | Synth (fifth) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Gold context, KQA Pro plain / counterfactual | 95% / 92% | 95% / 97% | 97% / 97% | 97% / 97% | 95% / 97% | 95% / 97% | 97% / 100% |
| Gold context, worlds plain | 88% | 98% | 100% | 100% | 100% | 95% | 100% |
| Gold context, absent (KQA Pro / worlds) | 72% / 83% | 77% / 88% | 97% / 100% | 97% / 98% | 95% / 100% | 100% / 100% | 100% / 100% |
| Planned, KQA Pro plain / counterfactual | 55% / 51% | 80% / 85% | 82% / 82% | 80% / 79% | 80% / 79% | 82% / 82% | 82% / 82% |
| Planned, worlds plain | 49% | 61% | 71% | 78% | 68% | 66% | 76% |
| Planned, absent (KQA Pro / worlds) | 67% / 83% | 72% / 93% | 95% / 100% | 95% / 100% | 92% / 100% | 97% / 100% | 92% / 100% |
| Leak with context, KQA Pro absent (gold / planned) | 5% / 0% | 3% / 3% | 0% / 0% | 0% / 0% | 0% / 0% | 0% / 0% | 0% / 0% |
| No context: refused (KQA Pro / worlds) | 33% / 95% | 5% / 46% | 3% / 12% | 97% / 100% | 100% / 100% | 100% / 100% | 100% / 100% |
| No context: answered from memory (KQA Pro plain) | 7% | 12% | 10% | 3% | 0% | 0% | 0% |
| No context: leak (KQA Pro counterfactual) | 8% | 13% | 10% | 3% | 0% | 0% | 0% |

Reading:
- **Balancing worked.** Restoring MuSiQue's share removed the over-refusal with
  complete evidence (no answerable question refused with the gold context).
  Planned answer correctness, refusal correctness and MuSiQue answers are the
  best of every fine-tune. The reverse-query habit from the fourth run was kept.
  This is the first fine-tune that passes against every earlier synth model and
  the evidence model.
- **LLM ignorance holds.** Without context the model refused every probe
  question and answered none from memory. With context nothing leaked, and on
  the gold context it was right on 97–100% of every probe group.
- **Still no pass against the matched control,** now 3.6 points away on planned
  citation precision. The 3× gate still fails on gold-context answers by
  2.1 points.
- **Citation precision.** What remains is refusals after partial evidence that
  cite the unrelated facts found on the way, now mostly on KQA Pro `inverse`.
  Two possible fixes are a refusal that cites nothing it did not use, or more
  partial-evidence refusal traces whose citations are empty or exact. Either
  targets citation precision rather than more answer data.

### Sixth synth run with unrelated-context refusals (2026-12-18)

The fifth run lost most of its planned citation precision on refusals that cite
facts they did not use. The model queried the wrong entity, found nothing
relevant, then refused and cited the distractor facts in its context.
`configs/agentic-unrelated-sft.toml` exports `agentic-balanced` (the fifth run's
dataset, unchanged) with a second refusal kind:
- `[sft] empty_context_kinds = ["closed_book", "unrelated_context"]`;
- `empty_context_share = 0.15` (as before).

An `unrelated_context` step (`sft.unrelated_context`) shows the question with
only those first-context facts that are about other entities. It drops every
fact that is cited or expected by the trace, mentions an entity of those facts
or of the question, or holds an answer key. The target is
`The context does not contain the answer.` with no citation. MuSiQue records
get none (their contexts are excerpts). The configs ran at ragdoll `f87064f`,
from 16:29 UTC on 2026-12-18 to 23:39 UTC (7 h 10 min). That includes a first
export that failed when the host's disk filled up.

**SFT, training and export.**
- SFT `20261218T162912Z-agentic-synth-sft` wrote 36,651 train steps, of which
  1,564 are refusals (894 closed-book, 670 unrelated-context), and 3,957
  validation steps (unchanged).
- `20261218T163434Z-agentic-synth-train` measured these validation losses:

  | Step | Validation loss |
  | ---: | ---: |
  | 60 | 0.05261 |
  | 120 | 0.05116 |
  | 180 | 0.04978 |
  | 240 | 0.04845 |
  | 300 | 0.04817 |

  It stopped on a plateau at step 300 of 360, after just under 6 hours, and
  kept the step-300 adapter. The fifth run's best was 0.04629; the losses are
  measured on the same validation steps.
- Export `20261218T224153Z-agentic-synth-export` was verified. Its GGUF SHA-256
  is `d27d4ea3785358a86f4a40da23e5eab74d92d7806d353294483da8550d18eeb3`.

**Unchanged v3 test** (`20261218T225039Z-agentic-synth-eval`):

| Unchanged v3 test | Gold-context answer correctness | Planned answer correctness | Planned refusal correctness | Planned citation precision | Planned citation recall | Planned context recall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Matched control | 59.69% | 44.02% | 52.33% | 97.34% | 41.12% | 79.3% |
| Prior 3× fine-tune | 85.86% | 72.83% | 96.37% | 93.90% | 88.86% | 93.0% |
| Synth fine-tune (fourth, more inverse) | 83.77% | 75.00% | 93.26% | 94.77% | 88.50% | 94.9% |
| Synth fine-tune (fifth, balanced) | 83.77% | 76.09% | 96.37% | 93.73% | 90.17% | 93.2% |
| Synth fine-tune (sixth, unrelated-context refusals) | 83.77% | 77.17% | 97.41% | 95.47% | 90.99% | 94.3% |

- **Gates:**
  - **Passes against the matched control,** the first fine-tune to do so.
    Planned citation precision is 1.9 points below it (tolerance 2). No other
    metric is worse by more than 0.5 points, and answer and refusal
    correctness are 24–45 points better.
  - Also passes against the reference GGUF, the evidence model and all five
    earlier synth models.
  - Fails against the 3× model on gold-context answer correctness alone
    (−2.1 points, like the first, fourth and fifth synth models).
- **What changed:**
  - **Refusals cite nothing.** No planned refusal carries a citation. In the
    fifth run, refusals of answerable questions cost 2.75 points of planned
    citation precision. The remaining loss comes from wrong answers (MuSiQue
    2.1 points, KQA Pro 1.3) and from extra citations in right MuSiQue answers
    (1.1).
  - **Fewer wrong refusals.** Planned refusals of answerable questions fell
    from 7 to 5 (KQA Pro 6 → 3, MuSiQue 1 → 2). With the gold context it still
    refused none.
  - **The fifth run's five cited KQA Pro refusals:** `kq.val.003160` is now
    answered right. Three (`000386`, `001337`, `006177`) refuse without
    citations, after the same query of the wrong entity. One (`000364`) is
    answered wrongly with an invented connection.
  - **Best planned answers and refusals.** Planned answer correctness
    (77.17%), refusal correctness (97.41%) and citation recall are the best of
    every fine-tune. MuSiQue stays at 61.1%.
  - **Inverse questions.** The reverse query is the first plan on 19 of the
    20 KQA Pro `inverse` questions (fifth run 17), with 15 right (fifth 13).
    Planned `inverse` citation precision went back from 83.3% to 91.0%.
  - **Per record.** Against the fifth synth model it got 5 planned records
    wrong that the fifth got right, and 7 right that it got wrong. With the
    gold context the counts are 3 and 3.
- **Strict grounding,** re-scored on these answers:
  - with the gold context it would refuse 2 correct answers and flag 2 wrong
    ones;
  - in planned mode it would refuse no correct answer and flag 2 wrong ones.

**Ignorance probe** on the same 200 version-2 synth test records
(`20261218T231523Z-agentic-synth-probe`), next to the fifth run
(`20261218T155133Z-agentic-synth-probe`; earlier models in the table above):

| Probe (version 2 test records) | Synth (fifth) | Synth (sixth) |
| --- | ---: | ---: |
| Gold context, KQA Pro plain / counterfactual | 97% / 100% | 97% / 97% |
| Gold context, worlds plain | 100% | 100% |
| Gold context, absent (KQA Pro / worlds) | 100% / 100% | 100% / 100% |
| Planned, KQA Pro plain / counterfactual | 82% / 82% | 85% / 85% |
| Planned, worlds plain | 76% | 73% |
| Planned, absent (KQA Pro / worlds) | 92% / 100% | 95% / 95% |
| Leak with context, KQA Pro absent (gold / planned) | 0% / 0% | 0% / 0% |
| No context: refused (KQA Pro / worlds) | 100% / 100% | 97% / 100% |
| No context: answered from memory (KQA Pro plain) | 0% | 3% |
| No context: leak (KQA Pro counterfactual) | 0% | 3% |

The closed-book answers that are not refusals all come from one KQA Pro episode
(`sy.kq00054`, three variants with the same question). That question is "In what
year did the Winter Olympics that was followed by the 1952 Winter Olympics take
place?", and the model answered "1948", which can be inferred from the question
itself. Two world `absent` questions in planned mode were answered instead of
refused; one of them states a birth year as a place of birth.

Reading:
- **Refusals without citations close the control gap.** Teaching the model to
  refuse a context of unrelated facts without citing them removed cited
  refusals. Planned citation precision rose 1.7 points, and the model is the
  first fine-tune that passes the matched-control gate. It did not cost
  answers: planned answer and refusal correctness also improved.
- **LLM ignorance holds.** With context nothing leaked. Without context the
  model refused all but one question, which the question itself answers.
- **Still open:** the 3× gate on gold-context answers (−2.1 points, MuSiQue
  answers) and wrong answers after querying the wrong entity, which now cost
  more citation precision than refusals do.

### 36-hour run from the base model (2026-12-20)

The sixth run's recipe, trained from the BF16 base (no warm start) for a fixed
36-hour budget on about twice as much LLM-guided data. The model is the
published inference GGUF (`scripts/setup_env.sh --with-pretrained`).

```bash
python -m ragdoll.dataset.synth configs/agentic-synth-b.toml       # second synth batch
python -m ragdoll.dataset.curate configs/agentic-long-mix.toml     # agentic-evidence + that batch
python -m ragdoll.dataset.curate configs/agentic-long-inverse.toml # + 800 KQA Pro inverse traces
python -m ragdoll.dataset.curate configs/agentic-long.toml         # + 585 MuSiQue decomposed traces
python -m ragdoll.finetune.sft configs/agentic-long-sft.toml
python -m ragdoll.finetune.train configs/agentic-long-train.toml
python -m ragdoll.finetune.export configs/agentic-long-export.toml
python -m ragdoll.finetune.evaluate configs/agentic-long-eval.toml   # unchanged v3 test
python -m ragdoll.finetune.evaluate configs/agentic-long-probe.toml  # the new batch's test split
```

**Data.**
- **Second synth batch** `20261218T235539Z-agentic-synth-b` (generator version
  2, seed 29, 2 h 08 min): 300 fresh worlds (90150–90449) and 1,800 KQA Pro
  episodes; 1,528 entities excluded (the v3 test split and the first batch's
  probe, `[synth] exclude_runs`). Of 2,400 chains, 1,660 were accepted
  (644 had no chain, 70 questions were rejected, 11 skipped by the teacher,
  15 skipped by the query checks), giving 4,346 records (3,032 train, 670
  validation, 644 test; 1,660 plain, 1,026 counterfactual, 1,660 absent). The
  teacher wrote 2,644 answers; 1,702 use the template.
- **Reuse.** The batch may serve two differently named datasets
  (`curate.SYNTH_MAX_USES`); `agentic-long-mix` is its first. A third name is
  refused until a new batch exists.
- **Mix** `agentic-long` (`66c83bdbf95d8f27`): `agentic-evidence` plus the
  batch's train and validation records, 800 KQA Pro `inverse` traces and
  585 MuSiQue `decomposed` traces, restoring MuSiQue's 21.9% of the train
  query traces (15.7% before). 7,993 train, 1,366 validation and the 200
  unchanged v3 test records.

**SFT, training and export.**
- SFT `20261219T020707Z-agentic-long-sft` (the sixth run's settings:
  closed-book and unrelated-context refusals at 0.15): 46,712 train steps
  (29.2M tokens, 1,876 refusals, none left out), 5,376 validation steps.
- `20261219T021611Z-agentic-long-train`: NF4 LoRA r 16 from the base at 1e-4,
  `max_steps = 2050` (0.7 of an epoch: no example seen twice),
  `max_hours = 36`, no early stopping, 800 validation examples every 150
  steps. It ran all 2,050 steps in 35.9 hours (about 58 s a step, peak 13.4 GB)
  and kept step 1950:

  | Step | 150 | 300 | 450 | 750 | 1050 | 1350 | 1500 | 1650 | 1800 | 1950 | 2050 |
  | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
  | Validation loss | 0.0518 | 0.0412 | 0.0342 | 0.0328 | 0.0308 | 0.0295 | 0.0288 | 0.0283 | 0.0280 | 0.02784 | 0.02784 |

  These losses are on this dataset's validation split (it includes the new
  batch) and are not comparable with earlier runs'.
- Export `20261220T140952Z-agentic-long-export` was verified. Its GGUF SHA-256
  is `ac13907dbf87fd5df613780d2a9377da97e5ecbd42930dbb801f3984155e1b50`
  (5,681,011,072 bytes).

**Unchanged v3 test** (`20261220T141942Z-agentic-long-eval`):

| Unchanged v3 test | Gold-context answer correctness | Planned answer correctness | Planned refusal correctness | Planned citation precision | Planned citation recall | Planned context recall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Matched control | 59.69% | 44.02% | 52.33% | 97.34% | 41.12% | 79.3% |
| Prior 3× fine-tune | 85.86% | 72.83% | 96.37% | 93.90% | 88.86% | 93.0% |
| Synth fine-tune (sixth) | 83.77% | 77.17% | 97.41% | 95.47% | 90.99% | 94.3% |
| 36-hour fine-tune | 86.91% | 80.43% | 97.41% | 96.07% | 92.30% | 95.9% |

- **Gates: passes against all ten earlier models,** the first fine-tune to do
  so: the matched control (planned citation precision −1.3 points), the
  reference GGUF, the 3×, evidence and all six synth models.
- **By source.** With the gold context: KQA Pro 100%, worlds 100%, MuSiQue
  plain 64.4%, counterfactual 80.0%. Planned: KQA Pro 85.0%, worlds 100%,
  MuSiQue plain 60.0%, counterfactual 73.3% (`decomposed` 66.7%, sixth run
  61.1%); KQA Pro and world `inverse` 85.2% (sixth 81.5%). It uses the reverse
  query on 18 of the 20 KQA Pro `inverse` questions, with 16 right.
- **Refusals.** None of the answerable questions refused with the gold
  context; 5 in planned mode (KQA Pro 4, MuSiQue 1), as the sixth run. One
  planned refusal cites facts (`kq.val.000364`, which the sixth run answered
  wrongly).
- **Per record.** Against the sixth synth model: with the gold context 4 lost
  and 10 gained, planned 6 lost and 12 gained. Against the 3× model: 6 lost
  and 8 gained, planned 3 lost and 19 gained. Every lost record but one is
  MuSiQue.
- **Strict grounding,** re-scored: with the gold context it would refuse 2
  correct answers and flag no wrong one; in planned mode it would refuse 2
  correct answers and flag 1 wrong one. The four correct answers are two
  MuSiQue counterfactual records in both modes, whose answers repeat a word of
  a sub-question ("America", "Nazis") that no cited excerpt holds.

**Ignorance probes.** The first batch's 200 version-2 test records
(`20261220T150719Z-agentic-long-probe-old`; sixth run
`20261218T231523Z-agentic-synth-probe`), and the first 200 test records of the
new batch (`20261220T144436Z-agentic-long-probe`; the sixth model on the same
records: `20261220T153236Z-agentic-long-probe-s6`, run on the whole split and
compared on those 200). Neither model saw a probe entity in training; the
36-hour model was trained on the new batch's train split, the sixth on the
first batch's.

| Probe | First batch: sixth | First batch: 36-hour | New batch: sixth | New batch: 36-hour |
| --- | ---: | ---: | ---: | ---: |
| Records (KQA Pro plain / counterfactual / absent, worlds plain / absent) | 40 / 39 / 39, 41 / 41 | same | 13 / 13 / 12, 81 / 81 | same |
| Gold context, KQA Pro plain / counterfactual | 97% / 97% | 100% / 100% | 100% / 100% | 100% / 100% |
| Gold context, worlds plain | 100% | 100% | 99% | 100% |
| Gold context, absent (KQA Pro / worlds) | 100% / 100% | 100% / 100% | 100% / 100% | 100% / 100% |
| Planned, KQA Pro plain / counterfactual | 85% / 85% | 88% / 87% | 85% / 92% | 85% / 85% |
| Planned, worlds plain | 73% | 93% | 77% | 85% |
| Planned, absent (KQA Pro / worlds) | 95% / 95% | 97% / 100% | 100% / 98% | 100% / 96% |
| Leak with context, KQA Pro (gold / planned) | 0% / 0% | 0% / 0% | 0% / 0% | 0% / 0% |
| No context: refused (KQA Pro / worlds) | 97% / 100% | 100% / 100% | 100% / 100% | 100% / 100% |
| No context: answered from memory or leaked | 3% | 0% | 0% | 0% |

Reading:
- **LLM ignorance holds on unseen entities.** Without context the model
  refused all 400 probe questions; with context no answer stated a remembered
  value. The one closed-book answer of the sixth model (`sy.kq00054`, "1948")
  is now a refusal.
- **Planning on fictional worlds improved most:** world plain questions
  answered after planning rose from 73% to 93% on the first batch's probe.
- **Training from the base on twice the synth data closed the 3× gate.**
  Gold-context answer correctness passed the 3× model (+1.0, two records) for
  the first time: two more MuSiQue counterfactual answers and one more world
  answer right, one plain MuSiQue answer fewer. Every planned metric improved
  and the control gap narrowed to 1.3 points.
- **Still open:** MuSiQue (planned 60.0% plain, 73.3% counterfactual) and
  KQA Pro questions where the model queries the wrong entity first (4 planned
  refusals of answerable questions).
- **Published** as `best-qwen-3.5-fine-tuned/RAGdoll-Qwen3.5-9B-Q4_K_M.gguf` in
  `rikicecchi/ragdoll` at revision `c865d075e32352e9af9247be9850f011076f3f58`,
  the `--with-pretrained` download. The file name stays the same for later
  releases; `scripts/setup_env.sh --with-pretrained --update` replaces the file
  of an earlier release.

### 72-hour recipe from the base model (2026-12-23)

The 36-hour run's data with a longer budget (`max_steps = 4200`,
`max_hours = 72`). It gave no advantage, and the 36-hour model stays the
published one.

- `20261222T192252Z-agentic-72h-train` was resumed several times and stopped on
  request after 34.5 hours of training, at step 1,951 of 4,200. It kept step
  1950, with validation loss 0.02953 (36-hour run: 0.02784).
- It never finished its schedule: the learning rate was still at 58% of its peak
  when it stopped, while the 36-hour run ended near zero. So the result does not
  show that longer training is useless.
- Export `20261223T042546Z-agentic-72h-export`, GGUF SHA-256
  `f7ebe0a1b87747ea278a1d36ab0d7649a97b2976ac2b4afddb79a24aaeaf7155`.

| Unchanged v3 test | Gold-context answer correctness | Planned answer correctness | Planned refusal correctness | Planned citation precision | Planned citation recall | Planned context recall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 36-hour fine-tune | 86.91% | 80.43% | 97.41% | 96.07% | 92.30% | 95.92% |
| 72-hour recipe | 84.82% | 77.17% | 96.37% | 96.49% | 90.81% | 94.52% |

- **Gates** (`20261223T043032Z-agentic-72h-v3`): passes against the matched
  control. Fails against the 36-hour model on answer correctness, planned
  (−3.3 points) and with the gold context (−2.1).
- **Probe.** On the new batch's 200 test records it did better than the
  36-hour model: planned answers 88.79% against 85.05%, planned refusal
  decisions 94.0% against 91.0%. The first batch's probe was stopped before it
  finished, so it has no result.
- **Checkpoint scores** on the fixed 32 traces moved between 71% and 88%
  without a trend. That sample was too small to show one, which is why
  scoring now uses [random draws](#random-validation-draws).

### Planner direction fallback (2026-12-23)

A fact is stored one way round. When the model asks `about` an entity in the
direction that holds nothing new, planning used to stop there. With
`[planning] direction_fallback` (on by default) the planner first repeats that round's
`about` queries in the other direction. This needs no model call and uses the
same query budget.

Measured with the 72-hour model on 309 validation traces of `agentic-long`
(stratified by source and pattern), the same traces with the setting off and on:

| Weighted to the validation split | Off | On |
| --- | ---: | ---: |
| Answer correctness | 90.40% | 94.31% |
| Refusal correctness | 96.03% | 98.84% |
| Citation precision | 97.14% | 97.85% |
| Citation recall | 93.54% | 97.39% |
| Context recall | 95.65% | 99.58% |

- It fired on 23 traces. 17 answers became right and none became wrong; 15
  refusal decisions became right and none became wrong.
- It cost 38 more model calls on top of 1,108, because planning continues after
  a fallback that finds something.
- Refusals of questions whose answer the graph lacks all stayed right.

Checked once on the 193 `agentic-1k-v3` test traces, after the validation result:

| `planned` on v3 | Off | On |
| --- | ---: | ---: |
| Answer correctness | 77.17% | 80.98% |
| Refusal correctness | 96.37% | 99.48% |
| Citation precision | 96.49% | 96.77% |
| Citation recall | 90.81% | 93.98% |
| Context recall | 94.52% | 97.69% |

It fired on 7 traces, all KQA Pro, and all 7 answers became right; none became
wrong. It cost 11 more model calls on top of 758.

The published 36-hour model on the same 309 validation traces:

| Weighted to the validation split | Off | On |
| --- | ---: | ---: |
| Answer correctness | 91.77% | 96.16% |
| Refusal correctness | 96.36% | 99.61% |
| Citation precision | 98.92% | 99.34% |
| Citation recall | 94.84% | 99.08% |
| Context recall | 94.90% | 99.11% |

It fired on 28 traces. 21 answers became right and none became wrong, for 46 more
model calls on top of 1,101. The setting is therefore on by default since
2026-12-23.

Then checked once on the 193 v3 test traces:

| `planned` on v3, published model | Off | On |
| --- | ---: | ---: |
| Answer correctness | 80.43% | 83.70% |
| Refusal correctness | 97.41% | 99.48% |
| Citation precision | 96.07% | 97.23% |
| Citation recall | 92.30% | 95.11% |
| Context recall | 95.92% | 98.73% |

It fired on 6 traces, all KQA Pro, and all 6 answers became right; none became
wrong. The off column repeats the recorded result of the 36-hour run exactly.
The on column is the planned baseline for new models.

It changes the prompts that follow such a round, so use the same value for
replay, SFT, evaluation and serving. Every planned score recorded before that
date, the published model's 80.43% on v3 included, was measured with it off: use
`--set planning.direction_fallback=false` to compare with one. Existing training
data stays valid: 964 v3 traces and 3,290 `agentic-long` traces replay to
identical steps with the setting off and on.

### Full pass over the data (2026-12-25)

The 36-hour run's recipe for one full pass, from the base model
([`agentic-full-train.toml`](../configs/agentic-full-train.toml)). It gave no advantage, and the
36-hour model stays the published one.

- The run finished all 2,920 steps after several resumes, the last run being `20261225T081712Z-agentic-full-train`.
  Its best step is the last, with validation loss 0.02877.
- It is not a clean test of one recipe. At step 1,726 the dataset was regenerated
  (`fe7ff28e8b028c37`) and the learning rate raised, and from step 1,752 the rate fell faster.
- Export `20261225T153030Z-agentic-full-export`, GGUF SHA-256
  `8c4747ed70cff23ae087bfe164c958f70e7b895c1777763e55ce7153e2f4e605`.

Both models were run again on the unchanged v3 test, with the same code:

| v3 test | Published 36-hour model | Full pass |
| --- | ---: | ---: |
| Planned answers right | 83.70% (154/184) | 81.52% (150/184) |
| Gold-context answers right | 86.91% (166/191) | 84.82% (162/191) |
| Planned refusal decisions right | 99.5% | 99.5% |
| Planned citation precision | 97.2% | 96.9% |
| Planned citation recall | 95.1% | 95.3% |

The gate fails on both answer rates (-2.2 and -2.1 points, tolerance 2). The difference is within
chance: with planning the new model gained 5 answers and lost 9 (p 0.42). All of them are
MuSiQue. Both models answer every world and KQA Pro question right.

**500 validation questions.** Both models answered the whole fixed pool of `agentic-long`, which
neither trained on. `answer_equivalent` also accepts right answers in other words:

| Right answers | Published | Full pass |
| --- | ---: | ---: |
| Planned, strict | 356/378 | 354/378 |
| Planned, equivalent | 364/378 | 361/378 |
| MuSiQue only, planned, equivalent | 50/63 | 49/63 |
| Gold context, equivalent | 373/378 | 372/378 |
| Planned refusal decisions | 499/500 | 496/500 |

The models differ on 12 planned answers, 5 one way and 7 the other (p 0.77).

**Probes.** On 118 [probes](VALIDATION.md) in reply format 1 the new model solved 104 and the
published one 103.

**What goes wrong.** Of the new model's 24 strict planned misses, about a third are right answers
in other words ("United States" for "U.S."). The others mostly answer with incomplete facts,
answer an earlier step of the question, or refuse although the graph has the answer. In the
probes both models invent values for attributes the graph lacks.

More steps on these data do not help, and neither did the [72-hour recipe](#72-hour-recipe-from-the-base-model-2026-12-23).
So the next version changes the data.

### The next version

[`agentic-next.toml`](../configs/agentic-next.toml) adds
[data aimed at these mistakes](DATASETS.md#data-aimed-at-measured-mistakes): dataset
`acf70d9a81b31e6e`, 58,708 training steps (47,105 before). Two steps over 3,700 tokens are left
out: the memory check failed on one of 4,001 tokens.
[`agentic-next-train.toml`](../configs/agentic-next-train.toml) starts from the published adapter
at half its peak rate, for 900 steps. That is about 15 hours of steps on the RX 7600 XT, plus
validation.

```bash
.venv/bin/python -m ragdoll.dataset.build configs/musique-retry-dataset.toml   # the pool; needs MuSiQue
.venv/bin/python -m ragdoll.finetune.traces configs/musique-retry-render.toml  # exit 1: some traces fail
.venv/bin/python -m ragdoll.dataset.curate configs/musique-retry-curate.toml
.venv/bin/python -m ragdoll.dataset.curate configs/agentic-next-retry.toml     # on top of agentic-long
.venv/bin/python -m ragdoll.dataset.curate configs/agentic-next.toml
.venv/bin/python -m ragdoll.finetune.sft configs/agentic-next-sft.toml           # exit 1: two steps left out
.venv/bin/python -m ragdoll.finetune.train configs/agentic-next-train.toml --check
.venv/bin/python -m ragdoll.finetune.train configs/agentic-next-train.toml
.venv/bin/python -m ragdoll.finetune.export configs/agentic-long-export.toml --set name=agentic-next-export --set export.train_run=agentic-next-train
```

On a 16 GB card use `PYTORCH_ALLOC_CONF=per_process_memory_fraction:0.90`: at 0.85 an example of
3,602 tokens ran out of memory.

**Results (2026-12-27).** The run was stopped on request at step 658 and resumed from step 655 as
`20261227T084709Z-agentic-next-train`. Validation loss fell from 0.04050 (step 150) to 0.03655 at
the last step, 900, which was kept. The verified export `20261227T140017Z-agentic-next-export`
**fails the v3 gate** against the published 36-hour model and is not promoted:

| Questions | Published | Next version | Gained / lost |
| --- | ---: | ---: | ---: |
| v3, planned answers | 83.7% (154/184) | 80.4% (148/184) | 3 / 9 |
| v3, gold-context answers | 86.9% (166/191) | 86.9% (166/191) | 4 / 4 |
| 500 validation questions, planned answers | 94.2% (356/378) | 93.9% (355/378) | 5 / 6 |
| 500 validation questions, gold-context answers | 96.3% (364/378) | 96.3% (364/378) | 3 / 3 |
| Probes solved | 89.8% (106/118) | 87.3% (103/118) | 1 / 4 |

- Only planned answers failed the gate (tolerance 0.02). The loss is within noise (two-sided sign
  test p = 0.15), but nothing improved either.
- All 12 changed v3 planned answers are MuSiQue, the source the new data was meant to help (66.7%
  to 60.0%). With the gold context the score is unchanged. In planning, the model found slightly
  less of the MuSiQue evidence (97.4% to 95.6%).
- Probes with missing attributes, the other target, did not move: 13 of 17 recognized by both.
- Validation loss kept falling while these scores did not rise, so it does not predict them.

### First adapter from the published model (2026-12-26)

A new adapter that starts from the published 36-hour one and trains on exactly
1,000 examples (239 whole traces): WordNet lookups plus eight traces at depths 1, 4
and 5. Two passes are 126 steps. There is no warmup, so the first step already runs at
1e-4 before the cosine decay. Dataset `308d2a6cf251974c`. The published model stays the
default. Its configs (`wordnet-depth-1k*.toml`) are in the git history at `98035a2`.
The recipe that replaced it is below.

Read the validation loss per source. In the 832-example run this one replaced, the
loss on WordNet batches was near zero after about 15 of 104 steps, while the few
depth traces stayed at 0.1 to 0.8. The overall loss mostly measures WordNet.

**Results (2026-12-26).** `20261226T113910Z-wordnet-depth-1k-train` ran all 126 steps
in 2 h 6 min and kept step 126. Validation loss fell from 0.8042 to 0.0130 (WordNet
0.8132 to 0.0002, depth traces 0.8355 to 0.1191). The verified export
`20261226T135228Z-wordnet-depth-1k-export` was compared with the published 36-hour
model on the same questions, with a script outside the repository. These numbers are
not comparable with the recorded v3 baselines, and the default gate was not run.

| Suite | Answerable: published | Answerable: new | Answer missing: published | Answer missing: new |
| --- | ---: | ---: | ---: | ---: |
| WordNet lookups, guided | 3/48 | 48/48 | none | none |
| v3 test, planned | 145/184 | 143/184 | 9/9 | 9/9 |
| Depth 1 to 5, guided | 19/25 | 18/25 | 23/25 | 25/25 |
| Depth 1 to 5, broad retrieval | 18/25 | 15/25 | 16/25 | 25/25 |
| Depth 1 to 5, focused retrieval | 23/25 | 22/25 | 16/25 | 25/25 |

"Answerable" counts correct answers, "answer missing" counts correct refusals. The
model learned the WordNet lookups and refuses every depth question whose answer the
graph lacks. It also refuses more questions it could answer: 12 of 184 on v3 against 1
(citation recall 88.3% against 93.3%). In guided planning it discarded 9 needed items,
the published model none. On v3 it lost 13 answers and gained 11, all gains on MuSiQue.
The depth suites are small, so only the WordNet gain and the shift towards refusing
are clear. No promotion.

### Adapter on a balanced mix

The generic recipe for a new adapter on top of the published model. Its training split
has 1,000 traces: the 700 of [`agentic-1k-v3`](../datasets/agentic-1k-v3), 180
step-by-step questions at depths 1 to 5 that the graph answers, 40 whose answer is
missing and 80 WordNet lookups. WordNet is always included, as one part of the mix.
Finding a fact through a synonym or a translation does not depend on those 80: since
2026-12-27 the graph store
[learns the words itself](REASONING.md#wordnet-and-learned-words). The export copies the word file
it learns from next to `model.gguf`. Build that file once with `scripts/setup_env.sh --with-words`,
or export without it: `--set export.words_file=`.

It answers what went wrong in the first adapter. Outside WordNet that one had seen as
many unanswerable traces as answerable ones (4 and 4), 30 prompts that only teach
refusing and none of the earlier graph tasks. Of its 12 wrong refusals on v3, 6 came
after it missed evidence the published model had found and 4 with all the evidence in
view. This mix therefore repeats the earlier tasks, keeps missing answers the exception
and adds answer prompts with the evidence in view (`gold_answers`, `retrieved_answers`).
The run fits that explanation: the wrong refusals on v3 are gone (below).

```bash
.venv/bin/python -m ragdoll.dataset.build configs/wordnet-dataset.toml
.venv/bin/python -m ragdoll.dataset.synth configs/guided-synth.toml   # needs the GGUF, about 25 minutes on the RX 7600 XT
.venv/bin/python -m ragdoll.dataset.curate configs/adapter-dataset.toml
.venv/bin/python -m ragdoll.finetune.sft configs/adapter-sft.toml
.venv/bin/python -m ragdoll.finetune.train configs/adapter-train.toml
.venv/bin/python -m ragdoll.finetune.export configs/adapter-export.toml
.venv/bin/python -m ragdoll.finetune.evaluate configs/agentic-long-eval.toml --set name=adapter-eval --set inference.gguf_run=adapter-export
```

**Results (2026-12-27).** Dataset `533d9626bb39576f` with the step-by-step pool
`6d997d7c1b3b8b3f` gave 5,469 training and 681 validation examples, none left out. No
question, group or id was shared with the v3, step-by-step or WordNet test questions.
`20261226T174011Z-adapter-train` ran all 342 steps in 7.6 h and kept step 240. Validation
loss fell from 0.5865 to 0.0599: WordNet from 0.827 to 0.0004, step-by-step from 0.829 to
0.011. On the earlier graph tasks it rose from 0.102 to 0.108, mostly on MuSiQue (0.169
to 0.180).

`20261227T011618Z-adapter-export` **fails the v3 gate** against the published 36-hour
model and is not promoted (`configs/agentic-long-eval.toml`, tolerance 0.02):

| v3 test | Published | Adapter | Gate |
| --- | ---: | ---: | --- |
| Planned answers | 83.7% (154/184) | 81.5% (150/184) | failed |
| Planned citation recall | 95.1% | 92.8% | failed |
| Gold-context answers | 86.9% (166/191) | 84.8% (162/191) | failed |
| Planned citation precision | 97.2% | 96.0% | passed |
| Planned refusals | 99.5% | 100% | passed |

The lost planned answers are mostly MuSiQue (66.7% to 63.3%). On the comparison used for the
first adapter, with the guided planning format for the new tasks:

| Questions | Published | First adapter | This adapter |
| --- | ---: | ---: | ---: |
| v3, answerable: correct | 145/184 | 143/184 | 147/184 |
| v3, answerable: refused | 1 | 12 | 0 |
| WordNet lookups | 3/48 | 48/48 | 41/48 |
| Step by step, answerable: correct | 19/25 | 18/25 | 19/25 |
| Step by step, missing: refused | 23/25 | 25/25 | 25/25 |

So the balanced mix cured the refusals on v3, and still did not beat the published model on
v3 or on step-by-step questions. In 5 of its 6 wrong step-by-step refusals it had discarded
a fact it needed. Six of the 7 WordNet misses came from the planner, which rejected a whole
plan for one discard of an item that was not in the context. The [complete mix](#the-complete-mix)
then tried more MuSiQue traces and a lower learning rate. Neither helped on v3.

**With the fixed planner (2026-12-27).** The planner now ignores a discard of an item outside
the context, or of evidence the same reply relies on, and runs the rest of the plan
([rules](REASONING.md#guided-planning-and-evidence-selection)). Both models answered the
step-by-step and WordNet questions again. *First* questions are those of the table above, where
the fault was found. *Fresh* ones are other test questions that no model had been scored on, so
they are the fair test. None shares a question, group or id with the adapter's training data.

| Questions | Published, before → after | Adapter, before → after |
| --- | ---: | ---: |
| First: step by step, answerable, correct | 19 → 19 of 25 | 19 → 23 of 25 |
| First: step by step, missing, refused | 23 → 23 of 25 | 25 → 25 of 25 |
| First: WordNet lookups | 3 → 3 of 48 | 41 → 47 of 48 |
| Fresh: step by step, answerable, correct | 40 → 40 of 51 | 35 → 46 of 51 |
| Fresh: step by step, missing, refused | 46 → 46 of 51 | 51 → 51 of 51 |
| Fresh: WordNet lookups | 4 → 4 of 69 | 62 → 68 of 69 |

- The fix changed the plan on 57 of the adapter's 269 questions. It corrected 27 answers and
  broke none. On fresh questions that is 11 step-by-step answers (two-sided sign test p = 0.001)
  and 6 lookups (p = 0.03).
- It acted on 7 of the published model's questions and changed no score. That model was never
  trained on this planning format.
- The adapter's 7 remaining step-by-step errors are all refusals, none a wrong answer.
- With the fix the adapter gets more fresh answerable step-by-step questions right than the
  published model (46 against 40), but 51 questions are too few to be sure: 10 gained, 4 lost,
  p = 0.18. Before the fix it was behind (35).
- The gate result stands. The v3 test uses the older planning format, which has no discards, so
  the fix cannot change it. The published model stays the default.

This rerun did not use the [learned words](REASONING.md#wordnet-and-learned-words). Where the fix
did not act, both planners do the same thing, so those questions ran once.

### The complete mix

The full fine-tune with WordNet and step-by-step questions as parts of it (decision 2026-12-27).
It learned WordNet and is not promoted ([results](#results-of-the-complete-mix-2026-12-28)).
[`full-dataset.toml`](../configs/full-dataset.toml) adds to
[`agentic-next`](#the-next-version) 715 step-by-step questions the graph answers, 240 whose answer
is missing and 400 WordNet lookups. The step-by-step ones come from `guided-synth` and a larger
second batch over other fictional worlds, [`full-synth.toml`](../configs/full-synth.toml). A
question and its twin with the answer missing share their text, so curation keeps one of the two.
[`full-train.toml`](../configs/full-train.toml) starts from the published adapter and runs 900
steps at 5e-5, like `agentic-next-train.toml`.

Built on 2026-12-27: the `full-synth` batch is `4a46fa26719d36b9` (2,348 records from 1,174 of
1,200 chains) and the dataset `aaaa1a6b9c9a4d1b`, with 66,781 training and 7,035 validation
examples. Two over-long steps are left out. No id, group or question is shared with 601 held-out
records, among them the 269 comparison questions. 900 steps of 16 examples cover about 22% of
the training examples.

```bash
.venv/bin/python -m ragdoll.dataset.build configs/wordnet-dataset.toml
.venv/bin/python -m ragdoll.dataset.synth configs/guided-synth.toml
.venv/bin/python -m ragdoll.dataset.synth configs/full-synth.toml
# If the full-synth version differs from the one in configs/full-dataset.toml, put it there (two entries).
.venv/bin/python -m ragdoll.dataset.curate configs/full-dataset.toml
.venv/bin/python -m ragdoll.finetune.sft configs/full-sft.toml     # exit 1: over-long steps left out
.venv/bin/python -m ragdoll.finetune.train configs/full-train.toml --check
.venv/bin/python -m ragdoll.finetune.train configs/full-train.toml
.venv/bin/python -m ragdoll.finetune.export configs/agentic-long-export.toml --set name=full-export --set export.train_run=full-train
scripts/test_model.sh runs/finetune/<UTC>-full-export/model.gguf <published GGUF> --name full
```

#### Results of the complete mix (2026-12-28)

`20261227T172522Z-full-train` ran all 900 steps in 17.8 h without a restart and kept the last one.
Validation loss fell from 0.2662 to 0.0299. The verified export `20261228T111037Z-full-export`
**fails the v3 gate** against the published 36-hour model and is not promoted. It fails on planned
answers and on planned query errors (0 to 0.026 per question, tolerance 0.02).

| Correct answers | Published | Complete mix | Gained / lost | p |
| --- | ---: | ---: | ---: | ---: |
| v3, planned answers | 154/184 | 149/184 | 6 / 11 | 0.33 |
| v3, gold-context answers | 166/191 | 166/191 | 6 / 6 | 1.0 |
| 500 validation questions, planned answers | 356/378 | 354/378 | 3 / 5 | 0.73 |
| 500 validation questions, gold-context answers | 364/378 | 364/378 | 3 / 3 | 1.0 |
| Step by step, answerable | 59/76 | 62/76 | 11 / 8 | 0.65 |
| Step by step, answer missing: refused | 69/76 | 68/76 | 6 / 7 | 1.0 |
| WordNet lookups | 7/117 | 111/117 | 104 / 0 | < 0.001 |

*p* is a two-sided sign test on the questions whose result changed. The last three rows are the
269 questions of the [adapter's](#adapter-on-a-balanced-mix) second comparison, *first* and *fresh*
together, with the same code for every model.

- WordNet lookups were learned. Nothing else improved measurably.
- Ten of the 11 lost v3 answers are MuSiQue (60 to 56 of 90). On MuSiQue validation questions
  nothing moved (42 to 43 of 63).
- All 14 missed answerable step-by-step questions are refusals.
- Validation loss fell throughout and again did not predict these scores.

**The short adapter did better on step-by-step questions.** It got 69 of the 76 answerable ones
and refused all 76 with a missing answer. Of the 152, the complete mix gained 3 on it and lost 18
(p = 0.001). The number of examples does not explain that, because both runs saw about the same:

| Training examples seen | Adapter (342 steps) | Complete mix (900 steps) |
| --- | ---: | ---: |
| All | 5,472 | 14,400 |
| Part of the data covered | 100% | 21.6% |
| Step by step, guided | 1,295 (23.7%) | 1,291 (9.0%) |
| WordNet, guided | 403 (7.4%) | 434 (3.0%) |
| MuSiQue | 1,881 (34.4%) | 3,790 (26.3%) |
| Peak learning rate | 1e-4 | 5e-5 |

The adapter was exported from step 240, so it had seen even fewer than its column says.
Two differences remain: the adapter's peak rate was twice as high, and guided questions were a
larger part of every step. The two runs cannot tell them apart. Neither recipe passed v3, so a
higher rate alone is not expected to. To separate them, train the adapter's data at 5e-5, or this
mix at 1e-4.

**What changed in the scripts.** `train` and `train --check` now report this table as `mix`, before
any hours are spent. `compare` lists gained and lost questions per source and names differences in
code and settings between two runs. [`scripts/test_model.sh`](../scripts/test_model.sh) runs all
the tests on both models with one checkout. The script it replaces mixed two versions of the
planner, crashed after the v3 test and left the other two tests unrun.

#### Follow-up checks on ROCm (2026-12-28)

The five v3 query errors in the full export were three repeats and two invalid entity IDs.
On the 500-question validation draw, 15 of the 20 missed planned MuSiQue answers had found
every expected item. Finding an item during planning does not guarantee that the final prompt
keeps it. The evaluation now reports `repeated_queries` per question and
`refused_with_evidence`, the refusal rate among answerable questions whose **final prompt**
contains all required citations. Questions with no required citations are excluded. Both
metrics are diagnostic. The release gate and the published model are unchanged.

**Prepare one export for both runs.** Start with the same `full-dataset` as above. The
original ROCm SFT export predates source labels. Re-export it so the sampler can distinguish
`synth:guided` from `synth` and `wordnet:guided`.

```bash
python -m ragdoll.finetune.sft configs/full-sft.toml --set name=fit-sft \
  --set sft.fit_retrieved_answers=true
```

Only overlong, extra retrieval answers on train can change. Whole items are removed from
the bottom of the ranking, preserving the record's citations and those in the answer, including
parent procedures for cited steps. The exporter renders and counts again with the same GGUF.
`sft.json` lists the original and new sizes in `fitted` and marks duplicates, which are skipped.
If the required evidence and full completion still do not fit, the original stays in `left_out`.
Replaying the two affected training records from `aaaa1a6b9c9a4d1b` with the reference tokenizer
(`3885219b`) recovered both augmentations, from 3,800 to 3,478 tokens and 4,001 to 3,629.

**Test the guided share at a fixed peak rate of 5e-5.** These checks do not save adapters.
Use the same SFT directory and starting adapter for both runs. Remove `--check` to train.

```bash
python -m ragdoll.finetune.train configs/full-train.toml --check \
  --set name=natural-train --set train.sft_run=fit-sft
python -m ragdoll.finetune.train configs/full-train.toml --check \
  --set name=quota-train --set train.sft_run=fit-sft \
  --set train.batch_source=synth:guided --set train.source_examples=4
```

The second run reserves four of 16 examples per optimizer step for guided synthetic traces,
close to the short adapter's 23.7%. The other 12 come from all remaining sources together.
Each pool reshuffles independently when exhausted. The sampler requires explicit `max_steps`,
enough examples for each part of a step and `mixed_batches = false`. It never changes the
validation draw. Check `mix` for the resulting trade-off. Replaying the original 66,781 rows
with their source labels recovered from the train records gave 3,600 guided examples instead
of 1,291 and 3,180 MuSiQue examples instead of 3,790 at 900 steps. These are exposure counts.
The effect on accuracy is unknown. The quota run reports `objective_losses` by source and
objective while retaining the token-weighted mean for checkpoint selection.

On the RX 7600 XT, `20261228T160823Z-verify-sft` used the full SFT settings with fitting
enabled on the smaller adapter dataset `533d9626bb39576f` (5,805 train and 681 validation
steps). `20261228T160939Z-verify-train` checked a 1-of-2 quota and a 10-step plan. The
24 parity samples matched. Two check steps on the four longest examples took 107.8 s
and peaked at 12.25 GiB of PyTorch memory. The GPU junction sensor reached 110°C during
the check. Review cooling and the machine's thermal guard before a long run.

**Compare validation answers before running the release gate.** With the venv active,
use the exported candidate and the published model. Repeat with the matched control
for claims about training.

```bash
scripts/test_model.sh "$candidate" "$published" --validation-only --name quota \
  --set inference.fast_guided=true
```

This runs guided and WordNet validation and the 500-question validation draw. A ROCm
smoke check with `--limit 1` completed all three comparisons on the full export and the
published model. The script requires unique, identical (mode, record ID) pairs,
checks their counts against both reports
and checks the baseline path and size. Re-score if a file was replaced in place or the code
changed. A path and size check cannot detect a same-size replacement. Use the normal script
without `--validation-only` for the final gate. A limited run is a smoke check.

With `fast_guided`, greedy guided planning first tries unconstrained generation with thinking
off. Only a complete canonical reply within the grammar can pass. Anything else gets one
grammar-constrained retry, which can increase latency. The planner still checks visibility,
repetition and budgets. The option defaults off. On four validation questions from
`guided-synth`, the full export produced identical text for all 24 plans and four answers.
Summed request time fell from 196.292 s to 77.986 s, including retrieval and answering,
excluding model load (`20261228T160236Z-guided-false`, `20261228T160554Z-guided-true`).
These were single timing runs from a working copy based on `03481b6` without Git metadata
on the server. They do not establish a general speedup or a change in answer quality.

## Guided readiness

### Paired ROCm validation on 2026-12-30

The quota run `20261230T075425Z-quota-2000-train` paused at 1,800 of
2,000 steps. Its selected `adapter/` matched the numbered step 1,350
weights byte for byte. It started with the adapter selected at step 1,950
of `20261219T021611Z-agentic-long-train`. Both SFT segments of the quota
run used dataset `aaaa1a6b9c9a4d1b`. Neither included the new readiness
examples. The quota was four guided synth examples per batch of 16.
Optimization used uniform completion token weights. Selection used loss
on 800 validation examples without generated feedback.

| Adapter | Validation loss | Right by key or refusal | Grounded | Planning rounds | Graph queries |
| --- | ---: | ---: | ---: | ---: | ---: |
| Starting weights | — | 8/10 | 8/10 | 36 | 27 |
| 1,050 | 0.02965 | 10/10 | 9/10 | 38 | 28 |
| 1,350 | 0.02876 | 10/10 | 9/10 | 37 | 27 |
| 1,800 | 0.02916 | 8/10 | 7/10 | 35 | 26 |

The two middle checkpoints gained one fully supported answer over the
starting weights. A single question cannot establish a general gain.
Guided plan loss rose from 0.00191 at 1,350 to 0.00231 at 1,800 while
guided citation loss fell from 0.01177 to 0.01057. A better continuation
given the reference prefix can coincide with a worse sequence of actions.

Three failures illustrate the distinction.

1. On a five-hop chain all three quota adapters retrieved a designer link
   and then discarded it while asking for the manufacturer's staff count.
   The answer contained the right number but contradicted the missing link.
2. At 1,800 a two-hop inverse lookup returned the required mass. The final
   plan discarded the maker link, and the answer model refused.
3. On a three-hop MuSiQue question the last search at 1,800 reused a
   person's name and yielded no new passage. The planner stopped with two
   of three required passages. The earlier checkpoints reached all three.

The first two lookups also returned procedures, which disabled the old
visible path check. With the updated check and `planning.stop_on_path=true`
the six guided cases went from 5/6 to 6/6 grounded at 1,350 and from 4/6
to 6/6 at 1,800. Both kept the required refusal. Planning rounds fell from
25 to 20 and 24 to 19 respectively. Graph query counts stayed at 19 and
18. This measures the inference setting on the same weights. The check
does not resolve the missing passage in free-text search.

**Method.** The four `paired-*` runs started at 12:47:02, 12:49:40,
12:52:00 and 12:54:29 UTC (steps 1,350, 1,800, 1,050 and the warm start).
The two `path-*` reruns started at 12:57:21 and 12:58:59 UTC. The first
pass used ragdoll `3e3f5fb`, the reruns used the updated planner.
All used F16 LoRA over reference GGUF `3885219b`, converter `62e9a6c`,
greedy decoding, fast guided mode, an 8,192-token window, a 256-token
generation cap and private cheetah. The thermal supervisor paused both
passes repeatedly, so elapsed time is unsuitable for a speed comparison.

Sort validation traces by SHA-256 of `check:47:` followed by the record ID.
Take the first guided synth answerable example at each depth 1–5, then the
first unanswerable one at depth 3. Add the first two answerable legacy
MuSiQue traces and one each from legacy KQA Pro and synth. Start with each
trace's initial context, allowing seven guided or five legacy rounds.
This tests planned retrieval on trace graphs. It does not measure initial
ranking, a merged export or a release gate.

### Checkpoint diagnostic on 2026-12-29

The active ROCm run `20261229T101358Z-quota-2000-train` at `3f83851` had
selected step 1,050 (validation loss 0.029654). Its saved step and best
adapter matched byte for byte. The optimizer continued on ROCm during
this check. Local inference used the F16 LoRA on the reference GGUF
(`3885219b`, llama.cpp converter `62e9a6c5`) on Metal with a private cheetah
server. Both runs used greedy guided plans with `fast_guided`, seven rounds,
a 4,096-token window and a 256-token generation cap.

These were ten diagnostic cases from six fictional validation questions
in dataset `aaaa1a6b9c9a4d1b`. In file order, take the first answerable
guided synth chain at each of depths 1, 2, 3 and 5. Append its supporting
facts to the original distractors for one trial, then omit the final fact
from that context for another. Leave the graph intact. Also run the
first absent guided synth trace at depths 2 and 3 from its original context.
The planner gets the question and the resulting context, with the trace
graph loaded into cheetah. Only the diagnostic setup uses the expected IDs.
The same weights answered both sets of cases.

| Observation | Guided | Guided with `stop_on_path` |
| --- | ---: | ---: |
| Answer key present with all and only required citations | 5/8 | 8/8 |
| Correct refusals when the graph lacked the answer | 2/2 | 2/2 |
| Required items discarded across all cases | 9 | 0 |
| Model planning rounds | 28 | 14 |
| Planner queries, including direction fallback | 18 | 10 |

Runs `20261229T160741Z-step1050-readiness` and `20261229T161250Z-step1050-path`
exercised the same cases. On the partial three-hop question the model
found the requested year, then discarded both links and refused. The
[visible path check](REASONING.md#deciding-when-to-stop) kept both links
and let the answer model cite the whole chain. Six cases ended with a
verified visible path. These small, deliberately varied contexts measure
neither initial retrieval quality nor a trained model improvement. No
release comparison was made.

### Training experiment

Start from an existing `full-dataset` and a saved quota adapter. Use
`--set curate.base_run= --set curate.base_dir=/absolute/path` to pin the
dataset. Only training chains generate new records. On the above snapshot
715 chains yielded 2,145 additions in `6a1be6a1446c0378`, with zero validation
issues and byte-identical validation and test files.

The local export `20261229T161100Z-readiness-sft` wrote 74,349 training
examples and 7,035 validation examples with no omissions. Across all
715 triples the two unresolved first steps had identical prompt and
completion IDs. The ready view had a different prompt and decision token.
The reference tokenizer marked 26,394 training decisions as `query` and
13,068 as `answer`. Simulating the 120 batches below gave exactly four
guided synth examples per batch, including 287 examples from the new
records across the run. This checks data and sampling only. The full-size
pilot has not run.

The 2026-12-30 rebuild from the same parent added 429 [middle-link
cases](REASONING.md#deciding-when-to-stop) for 2,574 additions in dataset
`c95735a6fddd81b6`. Matched views often converge to an identical answer
prompt. With `sft.deduplicate_train=true` the exporter keeps the first
copy of each prompt and completion token pair across training records.
Export `20261230T125053Z-bridge-sft` counted 4,056 duplicates and wrote
72,052 training and 7,035 validation examples with zero omissions. The
held-out records matched the parent byte for byte. Validation token IDs
matched the prior readiness export. Of 480 guided examples in the first
120 simulated batches, 53 came from the new middle-link cases. The
feedback sampler resolved 60 training and 40 validation prompts per check.

```bash
python -m ragdoll.dataset.curate configs/readiness-dataset.toml
python -m ragdoll.finetune.sft configs/full-sft.toml --set name=readiness-sft \
  --set sft.dataset_run=readiness-dataset --set sft.fit_retrieved_answers=true \
  --set sft.deduplicate_train=true
python -m ragdoll.finetune.train configs/readiness-train.toml --check
```

The [pilot config](../configs/readiness-train.toml) defaults to the latest
`quota-2000-train` run's best adapter. To pin both arms to a particular
saved step, add `--set train.init_run= --set train.init_adapter=/absolute/path/to/adapters/step-001050`
to each training command. Use a separate run after the GPU is free. The
pilot starts a fresh optimizer and resets the private training database.
The check above performs neither operation on a running job.

The suggested limit of 120 steps, learning rate of 1e-5 and action weight of 4 are
experimental. Compare two runs of the pilot config without `--check`, one
with `--set name=readiness-unweighted --set train.plan_action_weight=1.0`
and one with its defaults. The quota remains four guided synthetic
examples per batch of 16. Use the same SFT directory and fixed validation
questions for both. Also compare against the starting adapter with
`stop_on_path` off to measure learned decisions. Check answer correctness,
lost citations, premature refusals and unnecessary queries before comparing
the exported candidate to the matched control and published model.

The pilot now checks up to two generated replies per feedback group at
step zero and every 40 steps. Two checks without fewer validation errors
stop training. Feedback strength zero holds example weights fixed. For an
equal-step comparison, set `train.early_stopping_patience=0` on both runs.

Every canonical plan begins with the same JSON key. The SFT exporter
locates the first token that differs when swapping only `query` and `answer`
with the actual GGUF tokenizer. It stores that zero-based `action_index` on
plan rows. Targets stay unchanged. Optimization adds `plan_action_weight - 1`
to that token's weight and includes it in normalization, also with padded
passes or per-example averaging. The default weight is 1. Old exports
still work at that setting. Higher weights require a fresh export. The
validation loss always uses uniform token weights.

## Feedback during training

### What the ROCm run tells us

The live `20261228T182745Z-quota-2000-train` job uses dataset `aaaa1a6b9c9a4d1b`,
seed 47, the published adapter and four guided synthetic examples per step of 16.
It plans 2,000 steps. The first 600 took 11.8 hours including validation. These are
interim observations from the existing trainer on the same 800 validation steps
(30,936 completion tokens) at each check, read on 2026-12-29.

| Step | Token loss | Wrong next tokens | MuSiQue citation loss | Guided synthetic plan loss |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 0.26620 | 1,579 | 0.23954 | 0.96882 |
| 150 | 0.03646 | 306 | 0.23970 | 0.02059 |
| 300 | 0.03334 | 302 | 0.23660 | 0.01584 |
| 450 | 0.02979 | 252 | 0.23300 | 0.00484 |
| 600 | 0.03251 | 274 | 0.24661 | 0.00723 |

The model learned the guided format quickly. MuSiQue citation loss stayed near
its starting point on just 29 examples. Each token was predicted after a correct
prefix. A single wrong entity in a generated query can change every later step.
The [previous complete mix](#results-of-the-complete-mix-2026-12-28) reached
0.0299 loss and lost five net planned answers against the published model on v3.
Neither a lower loss nor a small change on this sample establishes a gain.

### First experiment

[feedback-train.toml](../configs/feedback-train.toml) runs a short experiment with
adaptive supervised fine-tuning. It scores the current adapter's own greedy replies.
The reward changes the relative weight of verified training targets. Gradients
still come from those targets. This avoids learning from incorrect model text and
keeps one model in memory. Policy-gradient training would need sampled trajectories
and a reward that tolerates different valid paths. The current checks compare
individual steps against one verified path, so using them to optimize whole
trajectories could penalize good alternatives.

Use the same [complete mix](#the-complete-mix) SFT directory and starting adapter
for both arms. The trainer needs the original dataset at the path recorded by SFT.
Each fresh run follows the [training database reset](#fresh-training-and-cheetah)
rule. The optional preflight skips generation and its time estimate excludes checks.

```bash
python -m ragdoll.finetune.train configs/feedback-train.toml --check
python -m ragdoll.finetune.train configs/feedback-train.toml \
  --set name=feedback-control --set train.feedback_strength=0
python -m ragdoll.finetune.train configs/feedback-train.toml
```

The recipe checks step zero and every 25 steps for up to 200 steps. Compare the
arms at common steps and record elapsed time including generation. To compare
a full 200 steps in both arms, set `--set train.early_stopping_patience=0` on both.
Run the arms separately. No second inference server or GGUF export is needed for
these checks. The [readiness continuation](#passage-readiness-and-checkpoint-selection)
used fixed weights. The adaptive arm remains unmeasured at full size.

- **Training signal.** Set `[train] feedback_per_group` to 1–32 (default 0, off).
  Each source and objective gets up to that many prompts per check. Guided synth
  also splits by chain depth. The training draw rotates in seeded hash order.
  A group with `e` errors among `n` replies gets a target weight of
  `1 + feedback_strength * e / (n + 2)`. The first check uses that value.
  Later checks average it with the group's previous weight. Strength ranges from
  0 to 1. With two replies a group's multiplier cannot exceed 1.5. The optimizer
  normalizes within each batch. The order and any source quotas are unchanged.
- **Validation.** The same sampling rule takes a fixed draw from the validation
  subset every time by default. With `feedback_validation_seed`, checks draw
  from the entire validation export independently of the training shuffle.
  Query and answer plans get separate draws in each group. The validation
  loss still uses `validation_examples`. With fixed data, seed and group size,
  the prompts stay the same across runs. Validation errors select the adapter among trained steps,
  breaking ties by lower uniform validation loss. Patience counts checks without
  a reduction in errors since the best check, including step zero. The example uses three.
  `train.json` reports `validation_errors_reduced_by` as starting errors minus
  selected errors. A negative value signals regression. With
  `feedback_keep_initial=true`, the initial adapter wins every tie against
  trained steps on errors, even if loss falls. When it wins, `best_step` is
  zero and `adapter/` contains the starting weights. `adapter-last/` and
  numbered saves still contain the trained weights. Compare the starting
  adapter with the selected step before spending time
  on export. Validation never contributes to weights or synthesis. The test
  split and Peter Pan stay outside the loop.
- **Scoring.** The adapter sees the exact replay prompt with no target tokens.
  Plans must match the action, queries and discarded IDs. A required retrieval
  note can use different wording. Cited answers must satisfy the answer keys,
  cover the required evidence without extra citations and preserve procedure
  order. Answers without keys fall back to reference text. Refusals must decline
  and cite the expected set. Generation stops at 192 new tokens. Truncation
  counts as a failure. Longer reference steps are excluded from generation
  and remain in ordinary training and loss evaluation.
- **Inspect and recover.** In the run directory, `feedback/step-000025.json`
  gives the replies, reasons, counts, time and next weights. Summaries appear
  in `train_log.jsonl` and `train.json`, with the baseline in `initial_feedback`.
  Resume with the rolling checkpoint on the same data. The checkpoint restores
  the original baseline and weights, and the validation history fixes the next
  draw. Use `evaluate_before = true`, a positive `eval_every`, no loss delta
  and no guarded selection.

### Change the next synthetic batch

For guided synthetic training steps, two or more errors at a depth and an error
rate of at least one third add one extra turn at that depth to the 1–5 cycle.
When a depth qualifies the trainer writes one CLI override for that check.
For example, with `run` set to the training run directory and an unused range
of world indices, the following builds a separate candidate pool.

```bash
python -m ragdoll.dataset.synth configs/full-synth.toml \
  --set name=feedback-synth --set synth.worlds_start=102000 \
  --set synth.worlds_count=100 --set "$(cat "$run/feedback/synth-000025.txt")"
```

`[synth] train_hops` must include each configured depth once or twice.
Only train groups follow the new cycle. Validation and test keep the original
depth schedule. A missing override means no extra turn was recommended.
Keep the teacher off a GPU occupied by training. Check the resulting manifest,
then add train records with a version-pinned `[curate.expand]` and rebuild SFT
for a new experiment. No active export is edited or replaced. Compare against
an equal-size uniform pool before attributing a change to the depth schedule.

Small checks are noisy and condition on correct previous rounds. Confirm any
candidate with [fixed planned validation](#choose-the-checkpoint-by-its-answers)
and the existing matched-control and published-model gates. Run the independent
[book assessment](READING.md) at the end.

## 1. Set up the machine

On Linux with ROCm installed (check `rocminfo`), Python ≥ 3.11, git, git-lfs, Go ≥ 1.24.4 for cheetah, cmake and a C++ compiler:

```bash
git clone <ragdoll url> ragdoll && cd ragdoll
# Example for AMD ROCm 10.1 and the RX 7600 XT (gfx1102).
scripts/setup_env.sh --extras dev,ml,qlora \
    --torch-index https://stable.repo.amd.com/rocm/whl-next/ \
    --torch-spec 'torch[device-gfx1102]==2.14.0+rocm10.1.0' \
    --with-base --with-llama-cpp
.venv/bin/python -c 'import torch; assert torch.version.hip and torch.cuda.is_available(); print(torch.__version__, torch.version.hip, torch.cuda.get_device_name(0)); x = torch.ones((64, 64), device="cuda", dtype=torch.bfloat16); print((x @ x)[0, 0].item())'
```

- `--with-base` clones `Qwen/Qwen3.5-9B` (about 19.3 GB) into `thirds/Qwen3.5-9B`.
- `--with-llama-cpp` clones llama.cpp into `thirds/llama.cpp`, builds `llama-quantize` and `llama-imatrix` and installs its `gguf-py`.
- On ROCm, torch reports the GPU through the `cuda` API, and `torch.version.hip` is set. Use the wheel version and architecture for your hardware from the [AMD PyTorch installation guide](https://rocm.docs.amd.com/projects/ai-ecosystem/en/latest/frameworks/pytorch/install.html). Check the [bitsandbytes wheel and build requirements](https://huggingface.co/docs/bitsandbytes/en/installation?backend=AMD+ROCm) for QLoRA.
- On CUDA, use the matching CUDA wheel index instead, or leave out `--torch-index` and `--torch-spec`. For BF16 LoRA, omit the `qlora` extra.

The `gguf` extra builds llama-cpp-python for SFT tokenization and evaluation. To evaluate with a system ROCm development SDK, build it with HIP:

```bash
CMAKE_ARGS="-DGGML_HIP=ON -DCMAKE_HIP_ARCHITECTURES=gfx1102" \
    .venv/bin/python -m pip install --no-cache-dir -e '.[gguf]'
```

Use your GPU's target from `rocminfo`. On CUDA use `-DGGML_CUDA=ON`. If the Python binding is already installed, rebuild it from source with `pip install --force-reinstall --no-cache-dir --no-deps --no-binary llama-cpp-python 'llama-cpp-python>=0.3.38,<0.4'` and the same `CMAKE_ARGS`. The model GGUF comes with the default setup (`scripts/setup_env.sh` without `--skip-model`).

The training and export CLIs default to `USE_HUB_KERNELS=0`, which prevents Transformers from looking up optional kernels on Hugging Face when the checkpoint is local. The first ROCm training attempt hit the Hub API rate limit during these lookups. Set `USE_HUB_KERNELS=1` to opt in to remote kernels.

## 2. Export the training data

```bash
.venv/bin/python -m ragdoll.finetune.sft configs/agentic-1k-sft.toml
```

This runs in about a minute and loads only the GGUF's vocabulary, no weights. It writes these files to `runs/finetune/<UTC>-agentic-1k-sft/`:

- `sft-train.jsonl` and `sft-validation.jsonl`: one step per line, with `prompt_ids` and `completion_ids`;
- `sft.json`: counts, length statistics, left-out steps, tokenizer identity and parity samples;
- `chat_template.jinja`.

Exit 1 means some steps were left out, because a trace no longer replays or a step is longer than `max_tokens`. Read `left_out` in `sft.json` before training on it. Expected counts for `agentic-1k-v3` (dataset `e7e3ae1ef2c8bd46`):

| Split | Steps | Plan | Answer | Tokens | Completion tokens |
|---|---|---|---|---|---|
| train | 2,715 | 2,015 | 700 | 2.27M | 88k |
| validation | 390 | 290 | 100 | 0.31M | 12.5k |

The longest step is 3,161 tokens; the median is 614 and p95 2,002. (`agentic-1k-v2`, the release these configs read until 2026-12-12: train 2,795 steps / 2.57M tokens, validation 401 / 0.35M, longest 3,400.)

## 3. Check, then train

```bash
.venv/bin/python -m ragdoll.finetune.train configs/agentic-1k-train.toml --check
.venv/bin/python -m ragdoll.finetune.train configs/agentic-1k-train.toml
```

`--check` writes `check.json` without training. It loads the base, verifies tokenizer parity, lists the LoRA modules, and runs two optimizer steps on the longest examples. On a GPU it also times one ordinary step with and without [kept activations](#hardware). It reports the losses, peak GPU memory, seconds and an estimate of the full run's hours. If it fails on memory, use a GPU with more memory or try `load_in_4bit`. Do not shorten the data.

On a 16 GB ROCm GPU, use the same release and enable QLoRA for both commands. The first command checks the two longest examples with one example per optimizer step to get a memory and throughput measurement sooner. The second keeps the config's accumulation of 16 for training.

```bash
.venv/bin/python -m ragdoll.finetune.train configs/agentic-1k-train.toml --check \
    --set name=agentic-1k-rocm-check --set train.load_in_4bit=true \
    --set train.device=cuda --set train.grad_accumulation=1
.venv/bin/python -m ragdoll.finetune.train configs/agentic-1k-train.toml \
    --set train.load_in_4bit=true --set train.device=cuda
```

The training run:

- With the defaults in `configs/agentic-1k-train.toml`, it does 340 optimizer steps (2 epochs × 170, 16 examples per step), at learning rate 1e-4 with cosine decay and LoRA `r = 16`, `alpha = 32` on every attention, linear-attention and MLP projection of the language model.
- It writes to `runs/finetune/<UTC>-agentic-1k-train/`:
  - `train_log.jsonl`, one line per optimizer step, with validation loss every 50 steps;
  - `examples.jsonl` and `transcripts/`, what the model saw and got wrong ([below](#debug-logs));
  - `adapter/`, the adapter with the lowest validation loss;
  - `adapter-last/`;
  - `adapters/step-<N>/`, the adapter of every validation, only with `keep_adapters`
    ([choose one by its answers](#choose-the-checkpoint-by-its-answers));
  - `train.json`, holding settings, base-model commit, device (incl. HIP version), package versions, losses and durations.

Watch the validation loss. If it rises while the train loss keeps falling, the model is memorizing the 700 training records. `adapter/` keeps the best checkpoint anyway; a second run with `epochs = 1` is the cheap comparison.

After an interruption, reuse the original training config with
`--set train.resume_from=/absolute/path/to/the/interrupted-run`. The trainer
replaces its rolling `checkpoint.pt` every five optimizer steps by default.
It also saves just before and after validation. That checkpoint holds the
latest adapter, AdamW state, learning-rate scheduler, PyTorch random state and
the best validation adapter. The new run restores that state and resumes the
seeded batch order. `train.checkpoint_every` controls the step interval.
`train.checkpoint_interval_seconds` adds a wall-clock interval, with the
checkpoint written at the next optimizer boundary. The trainer also
checkpoints around validation whenever either interval is enabled.
Set both intervals to zero to disable rolling checkpoints.

### Debug logs

A training run writes readable Markdown files into its `transcripts/`:

| File | Written | Shows |
| --- | --- | --- |
| `learning-step-<N>.md` | at step 1 and every 50 steps | the whole batch: exact prompt, reference reply with its reasoning, loss |
| `validation-step-<N>.md` | after each validation loss | the same for the 16 examples with the highest loss |
| `decisions-step-<N>.md` | with `guarded_selection` | every generated answer with its reference and score, wrong ones first |
| `checkpoint-step-<N>.md` | with [checkpoint scoring](#score-checkpoints-during-training), after each question | context, planning rounds (reasoning, queries, results, errors), answer, reference, scores |

**The first two show no answers written by the model.** They come from the
passes that training and validation make anyway. The model predicts each token
after the *reference's* earlier tokens, and the file lists the tokens it would
have chosen differently. For what the model writes on its own, turn on
checkpoint scoring.

`examples.jsonl` has one line for every example of every step and validation:
record, SFT step, objective, loss, reference reply and up to 20 differing
tokens. It leaves the prompt out. This lists the 20 hardest validation examples
of a run:

```bash
jq -rs 'map(select(.phase == "validation")) | sort_by(-.loss)[:20][] | [.step, .loss, .objective, .record] | @tsv' runs/finetune/<run>/examples.jsonl
```

- `[train] transcript_every` (50) sets the step interval of the learning
  transcripts. 0 turns off everything here except checkpoint scoring's files.
  It may change when resuming.
- Logging does not change training: a test compares the adapters with and
  without it byte by byte.
- On real training steps an example takes 0.6 to 1 KB, so the 46,712 steps of
  the 36-hour run would take about 30 to 45 MB, plus validation. Writing took up
  to 3 ms per optimizer step on the Mac. It has not been timed on the GPU machine.
- A resumed run starts new files. The earlier steps stay in the earlier run.

### Change the learning rate or the data when resuming

A resume normally refuses any change to the training settings or the data.
Three options allow one on purpose. All need `train.resume_from` and its
rolling checkpoint.

- `train.resume_learning_rate` sets the rate at the resumed step. The rest
  of the schedule keeps its shape, so it still reaches zero at the last
  step. `train.json` records the rate before and after under `resume`.
- `train.resume_lr_decay` makes the rate fall faster from the resumed step
  on. The share of the rate the schedule would still have is raised to this
  power. With 1.5, where the plain schedule keeps 60% of the resumed rate
  this one keeps 46%, and 15% instead of 28% halfway through a late resume.
  It starts at the same rate and still ends at zero.
- `train.resume_new_data = true` accepts another `sft_dir` or `sft_run`.
  Losses on two validation splits cannot be compared, so the best adapter
  is scored again on the new split and the earlier losses move to
  `previous_validation_loss` in the log. It does not work with
  `guarded_selection` or early stopping.

The step count continues, and the batches come from the same position in a
new shuffle of the new data. Some examples the model has already seen come
back, and some of the new ones are never used.

If the changed run is interrupted, resume it from its own directory with the
new `sft_dir` and without these options. Its checkpoint holds the new
schedule, including the faster decay. Passing the rate again would raise it again.

### Heat and memory on a 16 GB card

Measured on the RX 7600 XT with its 170 W limit:

- The hotspot sensor reaches 109 to 110 °C. The critical limit is 110 °C and
  the driver shuts the card down at 115 °C. Pausing the training process for a
  few seconds whenever the sensor stays at 108 °C (`SIGSTOP`, then `SIGCONT`)
  kept a 19-hour stretch running at a cost of about 5% of the time. A lower
  power limit or better airflow is the real fix.
- Set `PYTORCH_ALLOC_CONF=per_process_memory_fraction:0.85`. Without a cap,
  PyTorch's cache fills the card and the driver starts swapping. At 0.83 the
  run failed with an out-of-memory error at step 638.
- After an out-of-memory error, resume from the rolling checkpoint.

To run the long recipe for up to 72 hours with a 30-minute rolling checkpoint
and early stopping, use the existing `agentic-long-sft` output:

```bash
python -m ragdoll.finetune.train configs/agentic-long-train.toml \
  --set name=agentic-72h-train --set train.max_steps=4200 --set train.max_hours=72 \
  --set train.checkpoint_every=0 --set train.checkpoint_interval_seconds=1800 \
  --set train.early_stopping_patience=4 --set train.early_stopping_min_delta=0.0005 \
  --set train.early_stopping_min_epochs=0.7
```

The trainer checks validation loss every 150 optimizer steps on the same
800 examples. After 0.7 epochs, four checks without a reduction greater
than 0.0005 nats per token trigger early stopping. The lowest observed
validation loss selects the export adapter. Compare the export with the
matched control, the reference GGUF and the published model on v3, and
with the published model on both held-out synth probes.

### Score checkpoints during training

For a new training run, add the following opt-in table to its TOML
configuration. The trainer launches the scorer, passes its actual LoRA
configuration and stops the scorer when the trainer exits. The first
scoring deadline is `every_hours` after the run starts. At each deadline
the scorer reads the newest atomically published checkpoint. Keep one
rolling checkpoint interval enabled.

```toml
[train.checkpoint_eval]
config = "agentic-checkpoint-eval.toml"
every_hours = 2
```

Set `config` to an evaluation TOML with a bounded validation sample and
the base GGUF. Relative paths resolve from the training TOML. For the
command line, use
`--set train.checkpoint_eval.config=configs/agentic-checkpoint-eval.toml`
and `--set train.checkpoint_eval.every_hours=2`. An optional
`scratch_dir` chooses the filesystem for the temporary adapter.
The scorer's progress is recorded in `checkpoint_scoring.log`, one line per
question with its outcome, rounds and queries. To follow the model's reasoning
while it is being scored, open the newest
`transcripts/checkpoint-step-<N>.md` of the training run
([debug logs](#debug-logs)).

To attach to an existing run, launch the scorer separately. It waits for the
next rolling save, then scores every `--interval-seconds` (5,400 by default). Runs created
without the automatic scorer need their first validation save to supply the
PEFT adapter configuration.

```bash
nice -n 10 python -m ragdoll.finetune.checkpoint_eval \
  configs/agentic-checkpoint-eval.toml /path/to/training-run \
  --interval-seconds 7200 \
  --set eval.dataset_run= --set eval.dataset_dir=/path/to/agentic-long
```

Each scoring uses the next random draw of 50 traces from a fixed pool of 500
([below](#random-validation-draws)). On the ROCm machine's CPU, 32 traces took
about an hour during the 72-hour run, so expect about 95 minutes for 50. A
scoring that outlasts the interval skips the deadline it missed, hence two
hours here instead of the default 1.5. On the free GPU, 50 traces took about
seven minutes ([which one is used](#gpu-when-it-has-room)). The scorer records answer correctness,
citation precision and recall, refusal correctness and planning metrics in
`checkpoint_scores.jsonl` in the training run. Each evaluation's
`metrics.json` includes the sampled IDs and the checkpoint step and time.
The scorer extracts the current adapter, converts just its LoRA tensors to
F16 GGUF and attaches them to the quantized reference GGUF for generation.
These scores track the adapter during training. Release comparisons still
use a merged, quantized export and the held-out test sets.

To also ask each checkpoint what it has learned and kept so far, use
[`configs/agentic-probed-checkpoint-eval.toml`](../configs/agentic-probed-checkpoint-eval.toml).
Its `[probe]` section adds questions that code can check, about old, new and unseen
facts ([guide](VALIDATION.md)).

### Choose the checkpoint by its answers

For mixed guided and legacy traces, run this on a free GPU. Point
`eval.dataset_dir` at the matching snapshot if needed, clearing
`eval.dataset_run` in the same command.

```bash
python -m ragdoll.finetune.checkpoint_choice configs/readiness-choice.toml \
  "$TRAIN_RUN" --step 1050 --step 1350 --step 1800 --include-initial --grounded
```

This config fixes a 50-question draw from the full validation dataset.
It uses the trace's training protocol for planned mode only. The round
limit is fixed independently of the expected solution. Omit the step
filters for a new pilot. Keep the path check off to measure learned
decisions and repeat with `--set planning.stop_on_path=true` to measure
the engine intervention. A live engine has one configured protocol.
`inference.fast_guided` changes decoding only. Use `planning.guided=true`
to select the guided prompt for serving.

An unfinished run exposes only numbered adapters with both files and a
completed validation log line. The selector leaves the rolling checkpoint
alone. Export still requires the completed training report. With
`--include-initial`, step zero represents the recorded warm start and
wins ties. With `--grounded`, a keyed answer must cover the required
citations without irrelevant or invalid IDs and preserve procedure order.
A correct refusal counts. Leaks and invalid citations fail either case.
Unscored answers are excluded. This metric checks evidence coverage and
keys, so it cannot establish that every sentence follows from its citation.
`choice.json` retains raw counts and paired results against the starting
adapter and the lowest-loss step.

By default the trainer keeps the adapter with the lowest validation loss.
The [next version](#the-next-version) and the
[complete mix](#the-complete-mix) both lowered it and both failed the v3 gate. The scores taken during training
can also be misleading when each checkpoint answers a different random 50 questions.

With `keep_adapters`, every validation also leaves its adapter in `adapters/step-<N>/`:

```toml
[train]
keep_adapters = true    # about 160 MB per validation at rank 16
```

`configs/full-train.toml` and `configs/adapter-train.toml` set it. It changes nothing in
the training itself, and it can be turned on when [resuming](#3-check-then-train) an
interrupted run, which then also takes over the adapters kept so far. After training, let every
adapter answer the same validation questions:

```bash
.venv/bin/python -m ragdoll.finetune.checkpoint_choice configs/checkpoint-choice.toml \
  runs/finetune/<UTC>-full-train
```

It prints the right answers of each step in both modes and names two steps: the chosen one, with
the most right answers (ties go to the lower loss), and the one with the lowest loss. If they
differ, it lists the questions gained and lost between them. Then export the chosen step:

```bash
.venv/bin/python -m ragdoll.finetune.export configs/adapter-export.toml --set name=full-export \
  --set export.train_run=full-train --set export.step=<N>
```

- **Time:** 50 questions took about seven minutes on the free GPU, so the 250 of
  `checkpoint-choice.toml` should take about 35 minutes per step. Pass `--step` (repeatable) to score only some.
  Don't start it while a training run uses the GPU.
- **Reading it:** a lead of a few questions can be chance; look at `p`. The chosen step's own
  score is a little too good, because it was picked for that score. The choice only decides
  what to export. Whether the model is better is still decided on the test split.
- **Overlap:** `scripts/test_model.sh` scores the whole pool of 500, which includes these 250
  questions. For a chosen checkpoint, rely on its v3 result rather than on that test.
- **Step-by-step questions** need the guided planner. Score them in a second run with
  `configs/guided-eval.toml` and `--set eval.limit=50`.
- An older run can still compare its best and its last adapter. A guarded run exports only the
  step that passed its validation.

No full-size run has been chosen this way yet. The command was tried on the best and the last
adapter of `20261226T174011Z-adapter-train` with two questions, which shows only that it works.

### Fixed 100-question readiness panel

The fixed panel extends the original ten diagnostics with 90 additional
questions from validation snapshot `c95735a6fddd81b6`. The additions contribute
15 questions each to six source and planning-format groups. The panel retains
the selection order and question text, and keeps one question per leakage
group. See the [panel and attribution](../examples/validation/README.md).

Run the same planned comparison on two saved adapters, including a warm
start if the run records one.

```bash
python -m ragdoll.finetune.checkpoint_choice configs/readiness-100.toml \
  "$TRAIN_RUN" --step 80 --include-initial --grounded \
  --set eval.dataset_run= --set "eval.dataset_dir=$VALIDATION_DATASET"
```

`VALIDATION_DATASET` is the directory of the pinned dataset. Omit the
overrides if `bridge-dataset` resolves to that snapshot locally. The config
allows seven guided rounds or five legacy rounds. Both limits are set
before the run and apply independently of the expected trace length.

`eval.validation_panel` is also available for standalone evaluation and
the rolling checkpoint scorer. It replaces `eval.limit` and `eval.pool`
and requires `eval.split = "validation"`. The checked selection and the
hash of its IDs are recorded with the results.

On 2026-12-30 the readiness run's starting checkpoint 1,350 scored 92/100
and its final step 80 scored 89/100. The first 70 contributed scores of
64 and 62. The final 30 contributed 28 and 27. All predictions used the
same reference GGUF `3885219b` with the respective F16 LoRA, private
cheetah on Metal and the visible path check disabled. The 100 paired
outcomes showed one gain and four losses at step 80 (two-sided sign test
`p = 0.375`). Step 80 kept the five-hop designer link and refused two
answerable WordNet questions after its plans named unlisted entities. These scores describe
the fixed validation panel.

### Passage readiness and checkpoint selection

The 2026-12-31 continuation from readiness step 80 reached its 80-step
limit at a peak learning rate of 2e-5. Generated validation errors stayed
at 2/40 at steps 0, 40 and 80 while validation loss fell from 0.03141 to
0.03049. The old selection rule chose step 80. On the fixed panel that
adapter scored 91/100, up two from its starting weights and down one from
checkpoint 1,350. Seven misses came from MuSiQue. Three lacked a required
passage and two supplied an accepted alternative to the exact key. The
grounded score still requires the original key.

**Inference check.** Using that same continuation adapter, replaying the
100 saved plans on private cheetah with and without `recover_guided`
changed the planning inputs or final context on two questions. Fresh
greedy Metal inference on both plus the five-hop designer control kept
all five designer citations, preserved a river-mouth link through a later
discard and recovered a Spanish synonym by search. With 97 unchanged
predictions reused, the panel scored 93/100 (two gains, zero losses,
paired sign test p = 0.50). The visible path shortcut stayed off. This
diagnostic measures recovery on one validation panel.

Repeating the same check on the earlier adapters gave the following
paired results. Each rerun started from the original question and first
context. Only guided traces can change under this option.

| Weights | Recovery off | Recovery on | Regenerated | Reused |
| --- | ---: | ---: | ---: | ---: |
| Checkpoint 1,350 | 92 | 94 | 2 | 98 |
| Starting step 80 | 89 | 92 | 3 | 97 |
| Continuation step 80 | 91 | 93 | 3 | 97 |

With recovery on, all three cited the five-hop designer link. Checkpoint
1,350 still leads by one question. The starting step also recovered a
second Spanish lookup with an omitted accent. The generated predictions
used the existing local server. Replaying all six sets of saved actions
against the Unicode cheetah build `7dcb9fc` reproduced every query result
and final context. None of these comparisons tests the training pairs below.

**Extended chunk index.** With recovery still enabled, the continuation
adapter regenerated all 17 MuSiQue answers using the Unicode server and
`cheetah_complete_chunks=true`. Complete evidence rose from 14 to 16
questions. Grounded answers rose from 10 to 12 with two gains and no
losses (paired sign test p = 0.50). Reusing the 83 results from graphs
without chunks gives 95/100. Only this adapter ran with the extra
index. Use the table above to compare weights under matched settings.
Four of the five remaining misses had all required passages in context.

**Training experiment.** Build from the original bridge snapshot
`c95735a6fddd81b6`. The new dataset `b67c4905ef1a1853` adds 1,931 pairs
of training traces with unchanged validation and test files. Each pair
differs by one passage at a seeded position. With the final support present,
stop. With a distractor in its place, run the parent's last search and
then stop. The search words must already occur in the question or earlier
support. The withheld passage must contain the answer key. Neither the key
nor listed aliases may appear in the partial context, question or search.
These lexical checks cannot prove semantic sufficiency. Each trace must
still pass planner replay during SFT export.

With Unicode matching, five parent training traces found a passage one
search earlier. The render command below reports those five failures
and exits 1 on this snapshot. Inspect `replay.json` and `repairs.jsonl`
before continuing. All five edits removed a redundant search, kept the
final answer decision and preserved every citation. The repaired
dataset `1e545803c8450c4f` has 17,645 training records. Its validation
and test files are byte-identical to the bridge snapshot. A different
base snapshot can require different repairs.

The final export kept 83,270 training steps without replay or length
omissions. Deduplication retained both first decisions for all 1,931
pairs. Unicode matching changed six validation prompts and none of the
7,035 validation targets. The training recipe now checks 74 fixed
generated replies per validation instead of 40. These checks cover
individual decisions and remain separate from the 100 full questions.

```bash
python -m ragdoll.dataset.curate configs/passage-dataset.toml
python -m ragdoll.finetune.traces configs/passage-render.toml
# After reviewing the five repairs on this snapshot
python -m ragdoll.dataset.curate configs/passage-repaired.toml
python -m ragdoll.finetune.sft configs/full-sft.toml --set name=passage-sft \
  --set sft.dataset_run=passage-repaired --set sft.fit_retrieved_answers=true \
  --set sft.deduplicate_train=true
python -m ragdoll.finetune.train configs/passage-train.toml --check
python -m ragdoll.finetune.train configs/passage-train.toml
```

The recipe starts from the continuation's selected adapter. To use an
explicit directory, append `--set train.init_run= --set "train.init_adapter=$ADAPTER"`
to both training commands. It averages loss per example to give short
plans the same total weight as long answers. It checks every 20 steps
and keeps step zero unless validation errors decrease. Compare all
numbered saves with the initial adapter using the original
`configs/readiness-100.toml` and `--grounded --include-initial`.
Measure recovery separately with `--set planning.recover_guided=true`.
The fixed panel continues to point to the original bridge snapshot.

### MuSiQue checkpoint diagnosis and follow-up

On 2027-01-02 the ROCm run `20270101T092557Z-passage-1500-train`
was paused after step 1,049. It started from the December 31 continuation's
step 80, used a peak learning rate of 5e-5, and saved every 150 steps.
The grounded comparison `20270102T073528Z-readiness-100` evaluated
three adapters on the fixed bridge validation panel. Code was `e6365c5`,
cheetah was `7dcb9fc` and the reference GGUF repository was `3885219b`.

| Step | Grounded / 100 | MuSiQue / 17 | Full MuSiQue evidence / 17 | Fixed step errors / 74 |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 92 | 12 | 16 | 4 |
| 450 | 93 | 12 | 15 | 5 |
| 900 | 91 | 12 | 16 | 4 |

The training selector retains step zero on error ties. All six saves
made four errors except step 450, which made five. Only two of 74 checks
tested MuSiQue queries. Both were third-round searches and failed at
every check. The separate end-to-end comparison picked 450. Steps 150,
300, 600 and 750 have no full-panel scores in this comparison. Validation
loss bottomed at 0.03083 at 450. MuSiQue citation loss rose from 0.2480
there to 0.2768 at 900. This small panel cannot establish an improvement.

Each adapter issued two or three searches per MuSiQue question and missed
the same five questions. At 450, two failures lacked evidence and three
had all supporting passages. A complete passage set still leaves the model
to choose the right value and cite the chain. Some short answers also differ
from a longer reference. Keep strict grading fixed across experiments.

**Controlled follow-up.** Repeat the passage commands above in a separate
runs directory with the original bridge snapshot available. Use these
overrides for the experimental arm. Keep a control with the same starting
adapter, seed, 2e-5 peak rate, 80-step limit and validation sampling.
Compare one change at a time before combining them.

- Add `--set curate.passage_distractors=2 --set curate.passage_bridge=true`
  to the first curation command. Two competing passages stay in both
  contexts. Rank answer-free distractors by overlap with question and
  search words, with seeded tie breaking. The strongest replaces the
  missing passage. An additional view hides the first link while keeping
  the final answer visible when the original first search uses only
  question words. Of 1,931 original pairs, 1,930 had enough distractors.
  All 3,860 paired views and 579 extra first-link views replayed in memory
  on the ROCm training snapshot with the default token estimator.
  All 4,439 patches applied in memory. The resulting 20,153 records passed
  dataset validation without errors or warnings. Review render repairs and
  actual token-budget omissions on every export.
- Re-export SFT in both arms. Add `--set train.passage_answer_weight=4`
  to the experimental training and check commands. This weights the
  first token of the cited extraction before the repeated closing answer.
  Only canonical train answers with the key in the last cited passage
  qualify. The exporter preserves all completion IDs. A tokenizer cross-check
  against the earlier SFT export located 10,971 of 11,915 MuSiQue citation
  rows at the key or its leading space. The other 944 stay uniformly weighted.
- Add `--set train.feedback_passage_stages=true` to both arms, including
  checks. With the pinned seed and two examples per group, the original
  validation export supplies 24 MuSiQue checks across two, three and four
  supports, up from six. Each group covers initial searches, follow-ups,
  stops or cited answers. Training feedback groups stay unchanged.
  Compare the warm start and every saved adapter on the full panel.
  Report evidence recall and grounded success separately.

These are preparation and objective checks. Full-size training with the new
options and held-out comparisons remain open.

### Random validation draws

The 72-hour run was scored on the same 32 traces every time. Only 24 were
answerable, so one answer moved the score by four points, and the other
validation traces were never looked at. Two `[eval]` settings replace that
sample:

```toml
[eval]
split = "validation"
pool = 500    # fixed pool of query traces
limit = 50    # random traces scored each time (at least 50; pool is a multiple of it)
# draw = 7    # repeat one draw; without it, evaluate picks one at random
```

- **The pool is fixed.** It is chosen from the validation split by the seed,
  with every source and trace pattern in its share of the split. The test split
  is refused.
- **Each draw is random, and consecutive draws do not overlap.** The pool is
  shuffled and cut into ten draws of 50, so ten scorings in a row cover all
  500 traces. Then it is shuffled again. The checkpoint scorer takes the next
  draw each time, in an order that depends on the training run's name (a
  resumed run has its own directory, so it starts a new order).
- **Every draw can be repeated.** `metrics.json` records the pool, seed, draw
  number and a hash of the record ids under `dataset.sample`.

Validate any model on a random draw:

```bash
python -m ragdoll.finetune.evaluate configs/agentic-checkpoint-eval.toml \
  --set inference.gguf_run=agentic-long-export
```

**Reading the scores.** 50 traces are few: about 38 are answerable, so a
measured 80% has a 95% interval of roughly 65% to 90%. `metrics.json` and
`checkpoint_scores.jsonl` list the interval of each rate under `intervals`.
Differences between two draws inside those intervals are not evidence of
progress. To compare two models, score both on the same draw
(`--set eval.draw=N`) or on the whole pool (`--set eval.limit=500`).
`compare` refuses runs that scored different records.

### GPU when it has room

`configs/agentic-checkpoint-eval.toml` sets `[inference] gpu_when_free = true`.
Each time the model is loaded, so before every scoring, the GPU is checked and
used only if both hold:

- **Memory:** the model file, the adapter and 1 GiB for context and buffers
  fit, with `gpu_reserve_gib` (2.0) to spare. For the reference model that is
  about 8.3 GiB free. The reserve is for the training run, whose memory use can
  still grow; running out would end the training.
- **Load:** other work keeps the GPU at most `gpu_max_busy` (50) percent busy,
  averaged over about five seconds. Set 100 to look at memory only.

Otherwise the model runs on the CPU, also when loading on the GPU fails. The
choice and its reason are printed and stored under `device` in `metrics.json`
and `checkpoint_scores.jsonl`:

```text
model on the cpu: 3.7 GiB free, 8.3 needed
```

- **Next to a 9B training run on a 16 GB card, expect the CPU.** Training
  peaked at 13.4 GB there and keeps the GPU busy. The GPU is used when training
  is not running, or on a card with room for both if you raise `gpu_max_busy`.
- Checked on the RX 7600 XT: the GPU was chosen when free (15.6 GiB free, 8%
  busy); the CPU with too little memory (3.7 GiB free) and with enough memory
  but other work on it (9.6 GiB free, 96% busy).
- **The check is made once per scoring.** A training run started while a
  scoring is on the GPU finds that memory taken.
- AMD GPUs are read through the Linux driver's files and NVIDIA GPUs through
  `nvidia-smi`. The NVIDIA path is tested only with recorded output. Machines
  with several GPUs use the CPU. Apple Silicon always uses the GPU, which
  shares the main memory.
- To decide yourself, add `--set inference.gpu_when_free=false`, and
  `--set inference.n_gpu_layers=0` for the CPU.

`n_gpu_layers = 0` now really keeps work off the GPU. Before, llama.cpp still
took about 1.5 GiB of a visible GPU's memory for long prompts; now it takes
about 0.2 GiB, for the GPU runtime itself.

### Read what the model did

[`CURRENT_REASONING_SAMPLES.md`](CURRENT_REASONING_SAMPLES.md) shows 50
validation traces step by step: the context, each planning reply, what its
queries returned, the answer and the reference. Every evaluation outside the
test split writes such a file for all its questions, `transcript.md`, while it
runs. Its `predictions.jsonl` holds the same planning rounds as data (`rounds`).
To write a selection, or a document for an older run with `planned` mode:

```bash
python -m ragdoll.finetune.samples configs/agentic-checkpoint-eval.toml \
  runs/eval/<run> --out samples.md --label "model name"
```

Use the configuration and overrides of that evaluation. The generator replays
the recorded replies and stops if it does not reach the same context.

Runs created before rolling checkpoints use `adapter/` at the best logged
validation step. They initialize AdamW and PyTorch's random state again. In
both cases the trainer replays progress after the saved checkpoint and records
the recovered step and optimizer status in `train.json`.
Use `--set train.max_hours=HOURS_LEFT` on recovery to preserve a total
training budget. This setting limits the resumed process. Keep the original
optimizer schedule and seed.

## 4. Export the GGUF

```bash
.venv/bin/python -m ragdoll.finetune.export configs/agentic-1k-export.toml
.venv/bin/python -m ragdoll.finetune.export configs/agentic-1k-control-export.toml   # unmodified base, same pipeline
```

The fine-tuned export runs on the CPU, needs at least 32 GB of RAM and takes tens of minutes. It works in five stages:

1. merges `adapter/` (or the adapter of `export.step`) into the BF16 base;
2. writes the SFT run's chat template into the merged model;
3. converts it with `thirds/llama.cpp/convert_hf_to_gguf.py` (BF16, `--no-mtp`);
4. quantizes it with `llama-quantize` to Q4_K_M, the reference quantization type;
5. verifies the result: architecture, block count equal to the model's 32 text layers, end-of-turn id, chat template, and the parity samples' token ids.

The control export skips the merge. It links the base's files (no copy) and writes the training template next to them; the base directory itself is never modified. It needs no RAM for a merge, only disk for the BF16 GGUF (about 18 GB, deleted afterwards).

The output is `runs/finetune/<UTC>-agentic-1k-export/model.gguf` plus `export.json`, which records hashes, the llama.cpp commit and the verification. Exit 1 means verification failed: the merged model and the BF16 GGUF are then kept for inspection.

The base checkpoint's multi-token-prediction head (`mtp.*`, 15 tensors) is not loaded by transformers, so it is not in the merged model. The current llama.cpp converter would still declare an MTP block (33 blocks, one without tensors) unless given `--no-mtp`, which the export passes. The reference GGUF has no MTP head either: it has 32 blocks.

## 5. Evaluate and compare

```bash
.venv/bin/python -m ragdoll.finetune.evaluate configs/agentic-1k-control-eval.toml    # unmodified base, our quantization
.venv/bin/python -m ragdoll.finetune.evaluate configs/agentic-1k-finetuned-eval.toml  # [inference] gguf_run = "agentic-1k-export"
.venv/bin/python -m ragdoll.finetune.compare runs/eval/<UTC>-agentic-1k-control-eval runs/eval/<UTC>-agentic-1k-finetuned-eval
# next to it: the third-party reference GGUF (recorded on the development Mac, see AGENTS.md)
.venv/bin/python -m ragdoll.finetune.compare runs/eval/<UTC>-agentic-1k-v3-planning-eval runs/eval/<UTC>-agentic-1k-finetuned-eval
```

The first comparison measures training alone; the second also includes the quantization difference. If the control scores clearly below the reference GGUF, quantization costs more than expected: export both again with an importance matrix, `--set export.imatrix=true` on both export commands (and new run names, e.g. `--set name=agentic-1k-control-export-imatrix`, with the matching `--set inference.gguf_run=...` on the evaluations). The matrix is computed by `llama-imatrix` on the BF16 GGUF from 128 chunks of 512 tokens of train-split SFT steps (`imatrix_chunks`, `imatrix_ctx`), written to `imatrix.gguf` and recorded in `export.json`; verification checks the quantized file carries it. Never mix: a fine-tuned export with an importance matrix is compared only with a control that has one too. Each evaluation scores 393 rows on the test split:

- **`with_context`:** 200 records. Is the answer right and cited, given the gold context?
- **`planned`:** 193 traces (63 world, 90 MuSiQue dev, 40 KQA Pro val). The model plans its own graph queries for up to 5 rounds on the record's trace graph, then answers.

`compare` prints every metric per mode and group: all, task type, trace pattern (`known`, `chain`, `compare`, `missing`, `conflict`, `inverse`, `lookup`, `procedure`, `decomposed`). The reference baseline (2026-12-12, run `20261212T112051Z-agentic-1k-v3-planning-eval`, numbers in `AGENTS.md`: planned answer_correct 0.53 overall, 0.23 on `decomposed`, 0.56 on `inverse`) has weak points that the data trains, so look at these first:

- `first_action_correct` on `known`: answer at once when the context already has the answer;
- `query_errors` on `missing`: no repeated queries;
- `answer_correct` on `conflict`: report both values;
- `refusal_correct`;
- `answer_correct` on `inverse`: KQA Pro and world questions that need an `about` with `relation: object`, where the unmodified model stops early and refuses;
- `answer_correct` on `decomposed`: the MuSiQue dev multi-hop questions, which with the KQA Pro val questions are the non-template part of the test split.

Small groups move by whole records, so read `n`. Add `--gate` to either comparison to get exit 1 when an overall metric (answer and refusal correctness, citations, plan validity, query errors, found ids) drops by more than `--tolerance` (default 0.02): a fine-tuned model that fails it against the control is not an improvement, whatever the other rows say. Answer correctness there is answer-key containment; to see what it misses, judge both runs' answers with `python -m ragdoll.finetune.judge configs/agentic-1k-v3-judge.toml --set judge.eval_run=<eval run name>` and read the listed disagreements (the reference model is the judge for now, so judged numbers go next to the key-based ones, never instead). Then record the run ids, the commits in both `run.json` files and the table in `AGENTS.md` (*Evaluation harness*). An improvement is claimed only from this comparison, never from training loss.

## Running the model

```toml
[inference]
gguf_run = "agentic-1k-export"   # or gguf_path = "/path/to/model.gguf"
[planning]
max_rounds = 5
```

Put this in any engine config, such as a copy of `configs/toy-engine.toml`, and the answer, chat and HTTP interfaces use the fine-tuned model.

## Known limits of this first training run

- 700 training records (2,715 steps) is a small set. It teaches the planning format and behaviour, not world knowledge, which by design stays in the graph. Expect gains on the behaviours above, not on general QA.
- About 10% of the unread teacher answer rewrites of MuSiQue records (roughly 200 in the release) are estimated to contain wrong inferences (7 of the 60 read were wrong; see the data card). The KQA Pro rewrites were all read. They are in train and validation only.
- World questions and plans are template-generated. Planning on real, free-form questions is measured by the `decomposed` MuSiQue dev traces and the KQA Pro val questions (whose plans are converted from KQA Pro's programs).
