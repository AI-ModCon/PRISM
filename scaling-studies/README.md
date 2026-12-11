# SciTS task-mixture scaling study

Status checked on **2026-12-10**; experiments and plots below were produced on
October 14-15, 2026.

This is the canonical study guide, consolidating the former
`docs/tutorial/scaling_study.md`.

## What we were studying

How does the balance of text-answer and numerical time-series supervision
interact with which parts of PRISM are adapted?

The first sweep, `scits-task-mixture-v1`, has **30 runs**:

- Backbones: **Qwen3-0.6B** and **OLMo-1B** (`allenai/OLMo-1B-0724-hf`).
- Text sampling rates: **0%, 25%, 50%, 75%, 100%**, with numerical samples
  receiving the remainder. These are weighted sampling probabilities with
  replacement, not exact batch quotas or validation-set proportions.
- Adaptation regimes:

  | Regime | Trainable parts | Frozen parts |
  | --- | --- | --- |
  | PROJECTOR | Input projector and numerical output head | Time-series encoder and LLM |
  | ENCODER | Time-series encoder, input projector, numerical head | LLM |
  | BACKBONE | Encoder, projector, LLM and numerical head | None of these |

- One seed (`0`), up to 5,000 optimizer steps per run.
- Both backbones use the extracted **Intern-S2 Preview 397B time-series
  encoder**, not the entire 397B model. A newly initialized linear quantile
  head predicts up to 720 steps and 10 variates at quantiles 0.1/0.5/0.9.

This matches optimizer steps and effective batch size, **not FLOPs or
task-specific exposure**. It is an initial trade-off study, not a multi-seed
scaling-law result.

## Branch relationship: important before resuming

As checked on December 10, before the study and distributed fixes were committed
and reconciled:

- Local `scits-task-mixture-sweep` (the current branch) and local `scits-demo`
  **both point to `755c0bb`**, `Merge branch 'main' into scits-demo`.
  Their committed histories have **zero differences**.
- At that time, the study implementation was uncommitted. It is now recorded
  on the study branch, not on local `scits-demo`. It includes the sweep launcher,
  data splitter, per-task validation/evaluation, plotting code, tests, and this
  directory.
- After fetching `origin/scits-demo`, its head is `2bb8ffd`.
  Local `scits-demo` and the sweep branch are **1 commit ahead / 15 behind**
  that remote branch; their merge base is `2fe0ca5`.
  Remote additions include tutorial reorganization, repository-renaming
  follow-ups, and SciTS CI/test fixes.
- No `scits-task-mixture-sweep` branch was advertised by `origin`.
  The local sweep branch has no configured upstream.

The branch hashes and counts above describe that earlier snapshot, not current
branch properties. Distributed-training fixes are recorded separately from
the study implementation.

## What is finished

- Split the converted SciTS corpus into text and numerical sources, preserving
  train/validation membership. Numerical means `gt_ts.npy` is present, including
  forecasting, imputation, and synthesis; it is not forecasting alone.
- Defined and launched the 30-cell grid in
  [the experiment catalog](../experiments/LLM_timeseries_scaling.yaml), using
  [weighted data presets](../src/conf/data/scits_task_mixture.yaml).
- Added reusable [per-task validation](../src/training/validation.py), shared by
  the trainer and [checkpoint evaluator](../applications/timeseries/eval_task_val_loss.py).
  `training.validation_per_source=true` enables
  `loss_source: held_out_validation_task` perf records for future training runs.
  It is enabled in the study catalog, runs on rank 0, and is skipped under FSDP.
  Training uses a fixed strided subset, not the full post-hoc evaluation.
- Selected a checkpoint and completed **full per-task evaluation for all 30
  runs**. On December 10, all cached selected-checkpoint results were still
  present: **3,234 text + 1,760 numerical validation samples each**, with zero
  nonfinite batches.
- Produced combined and per-regime plots with model colors, mixture markers,
  unit labels, and linear zoom panels for the overlapping 25/50/75% cases.
  The final focused plotting/selection test run passed all five tests.

### Checkpoint-selection rule

The original proposal was three consecutive increasing validation losses.
We replaced it because losses could spike sharply late in training.

**Current rule:** choose the saved checkpoint with the lowest finite combined
`held_out_validation` loss across the run:

1. Read `outputs/<run-id>/<date>/<time>/checkpoints/perf.jsonl`.
2. Keep the latest combined eval record for each duplicate step.
3. Consider only steps that have a saved `step_N/` directory.
4. Choose minimum loss; break ties by earliest step.

Evals occur every 250 steps, saves every 500, so unsaved eval steps are
excluded, not rounded to another checkpoint. Most selected checkpoints are
early: 16 of 30 are at step 1,000. The selection filename still contains
`early_stop`, but its metadata says `lowest_held_out_validation`.

**Caveat:** the old combined validation path did not consume numerical targets
the way the shared training transform does. Its scalar is a legacy selection
proxy, not an average of the two new task losses. Existing runs did not have
separate task values, which is why we evaluated checkpoints afterward.
The plots use those post-hoc task losses, not the old combined scalar.

## Results and interpretation

Start with the [combined comparison figure](results/scits-task-mixture-v1_num_vs_text_loss_all_methods.png).
Also available:

- [Backbone](results/scits-task-mixture-v1_num_vs_text_loss_backbone.png),
  [encoder](results/scits-task-mixture-v1_num_vs_text_loss_encoder.png), and
  [projector](results/scits-task-mixture-v1_num_vs_text_loss_projector.png) figures.
- [CSV](results/scits-task-mixture-v1_num_vs_text_loss.csv) and
  [JSON](results/scits-task-mixture-v1_num_vs_text_loss.json) loss summaries.
- [Selected checkpoints and validation trajectories](results/scits-task-mixture-v1_early_stop_selection.json).

Lower is better on both axes, but **the units differ**:

- **Numerical:** masked quantile/pinball loss on targets centered and scaled
  using observed-history statistics; **dimensionless**.
- **Text:** cross-entropy over supervised answer tokens; **nats/token**.
- Plotted `loss` values are means over finite evaluation-batch losses, not a
  single globally token-weighted text mean. Component-weighted means are also
  recorded in each checkpoint's evaluation JSON.

The 0%-text controls have high text losses (about 7-11 nats/token), while
100%-text controls have much worse numerical losses (about 0.66-1.31) than
the mixtures. Mixed-task numerical losses are roughly 0.25-0.34.
These are descriptive observations from one seed and the legacy selection
criterion, not evidence that one regime universally wins.

## Hardware and software used

- **ALCF Aurora**, one node per training run: six Intel Data Center GPU Max
  devices, exposed as **12 XPU tiles / 12 DDP ranks**. The memory budget was
  64 GB per tile. Native DDP training is confirmed in saved run logs.
- Microbatch **2 per rank**, gradient accumulation **16**:
  effective global batch **384** on 12 ranks. Microbatch 4 had caused
  near-OOM/device faults; the smaller microbatch preserved effective batch.
- Training budget: 5,000 steps, cosine scheduling, 500-step configured warmup,
  eval every 250, checkpoint every 500. See each saved Hydra config for exact
  resolved settings, including group-specific warmups.
- BF16/XPU execution; post-hoc evaluation used batch size 2 and BF16 autocast.
  Evaluation workers are independent, one per selected XPU tile, not DDP.
- Python 3.12 Intern-S2 environment with Aurora modules
  `oneapi/release/2025.3.1`, `mpich/prd/5.0.0.aurora_test.51a9474`,
  and `frameworks/2025.3.1`; Intern-S2 requires the environment's
  Transformers 5.2.0 variant.
- Data and outputs live on shared Flare/Lustre. The weighted training sources
  are read directly, rather than through the flat-data NVMe staging path.

Historical evaluation nodes were `x4611c1s5b0n0`, `x4114c1s6b0n0`, and finally
`x4114c0s3b0n0` (HSN domain
`hsn.cm.aurora.alcf.anl.gov`). Their October allocations ended; do not assume
these hosts are available now. Several evaluations were interrupted when
interactive allocations ended, then resumed using cached results.
CPU evaluation had produced nonfinite text losses; use XPU for these models.

## Commands to resume or reproduce

Run commands from the repository root, preserving this working tree.
See the [environment guide](../docs/tutorials/timeseries/environment.md) for installing
the environment and extracting/caching model assets, and the
[data conversion guide](../docs/tutorials/timeseries/data.md) for preparing the source corpus.

### 1. Activate the historical environment

```bash
module purge
module use /opt/aurora/26.26.0/modulefiles
module load oneapi/release/2025.3.1 mpich/prd/5.0.0.aurora_test.51a9474 frameworks/2025.3.1
export VENV_PATH=/flare/ModCon/$USER/prism-envs/py3.12-intern-s2
source "$VENV_PATH/bin/activate"
export PYTHONNOUSERSITE=1
export HF_HOME=/flare/ModCon/$USER
export HF_HUB_CACHE="$HF_HOME/hub"
export PRISM_DATA_ROOT=/flare/ModCon/$USER/data
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
```

The ModCon Intern-S2 environment was rebuilt in December 2026; the former
October `GenesisHackathonOct26` environment was inaccessible. Module and data
paths are site-specific, not a guarantee of current availability.
Override them to match your installed environment and staged
assets. `HF_HOME` must contain the extracted encoder at
`intern-s2-preview-397b-timeseries/model.safetensors`, and the HF cache must
contain both backbone/tokenizer checkpoints.

### 2. Split the data once (already done for the existing sweep)

```bash
python applications/timeseries/split_scits_tasks.py \
  --source "$PRISM_DATA_ROOT/SciTS-forecast" \
  --output-dir "$PRISM_DATA_ROOT/SciTS-task-split" \
  --samples-per-shard 1000
```

The splitter refuses to overwrite an existing output. Existing manifests have
28,515 text / 15,847 numerical training samples, and 3,234 / 1,760 validation
samples. The output also preserves the shared original `val_shards/`.
Payload bytes and original train/validation membership are preserved.
SciTS IDs are task-local: when task metadata is present, shard keys become
`task_id__original_key`; original IDs and payloads are unchanged. Duplicate IDs
within a task across splits are rejected.

### 3. Preview and submit experiments

```bash
python applications/timeseries/launch_scits_task_mixture.py \
  --dataset-root "$PRISM_DATA_ROOT/SciTS-task-split" \
  --backbones qwen,olmo \
  --regimes PROJECTOR,ENCODER,BACKBONE \
  --text-percent 0,25,50,75,100 \
  --seeds 0 \
  --sweep-id scits-task-mixture-v2 \
  --nodes 1 \
  --queue YOUR_CURRENT_QUEUE \
  --project YOUR_CURRENT_PROJECT \
  --walltime 12:00:00 \
  --dry-run \
  --dist-strategy ddp
```

Replace the queue/project placeholders before execution. `--dry-run` generates
PBS scripts; replace it with `--submit` to submit. `--print` prints commands
only, as does omitting all action flags. Narrow any comma-separated list for a subset, or use `--seeds 0,1,2`
for repetitions. Use a fresh sweep ID to keep the completed v1 results intact.
The historical defaults are queue `R8914313` and project
`GenesisHackathonOct26`; that October reservation must not be assumed valid.
Reaching the 5,000-step cap within the requested walltime depends on throughput.

The wrapper maps each `TEXT` percentage to a weighted data preset and validates
the catalog's fraction metadata. If using the underlying launcher directly,
setting `exp.scits_*_fraction` alone does **not** change sampling: the matching
`--dataset-config`, `--dataset-root`, and `--dataset-groups` are required.
The wrapper does not download model assets.

### 4. Evaluate a checkpoint on an allocated XPU node

```bash
ZE_AFFINITY_MASK=0 python applications/timeseries/eval_task_val_loss.py \
  --checkpoint outputs/<run-id>/<date>/<time>/checkpoints/step_1000 \
  --dataset-root "$PRISM_DATA_ROOT/SciTS-task-split" \
  --dataset-config src/conf/data/scits_task_mixture.yaml \
  --dataset-groups scits_tasks \
  --batch-size 2 \
  --device xpu
```

Replace the checkpoint placeholder with a real directory. The script discovers
the run's `.hydra/config.yaml` and writes `task_val_loss.json` inside the
checkpoint. Both sources are evaluated even when one had zero training weight.
It skips existing output unless `--overwrite` is given.
`--max-batches 8` is useful for a smoke test, but do not use capped results as
full-split results: the sweep driver caches by filename, not evaluation options.

### 5. Select, evaluate, and plot the sweep

Selection and plotting can run on a login node; `eval` must run on an allocated
XPU node with the environment above and this shared checkout.

```bash
# Freeze checkpoint choices from the currently available perf/checkpoint files.
python applications/timeseries/scaling_loss_plots.py select --sweep-id scits-task-mixture-v1

# On the allocated node; completed checkpoint JSONs are reused.
python applications/timeseries/scaling_loss_plots.py eval \
  --sweep-id scits-task-mixture-v1 --gpus 0-11

# Regenerate figures and CSV/JSON; no model evaluation required.
python applications/timeseries/scaling_loss_plots.py plot --sweep-id scits-task-mixture-v1
```

Use `--gpus 0,1` for fewer concurrent workers. `all` runs all three stages;
`--out-dir` changes the result directory. `--linear` switches overview axes
from log to linear; detail panels are always linear.
Running `select` again can change choices if additional checkpoints/evals have
appeared. To reproduce the saved October figures exactly, retain the existing
selection JSON and run only `eval`/`plot`.

## Next steps / limitations

1. Decide whether future checkpoint selection should use a deliberately
   defined aggregate of the new per-task losses instead of the legacy scalar.
   The two losses have different meanings/scales and should not be casually
   averaged.
2. Add seeds and compare at matched task exposure or compute before drawing
   scaling conclusions; break numerical metrics down by task type.
3. The per-task training logger has focused test coverage, but its new perf
   records were not validated in a fresh end-to-end training smoke run.

Relevant focused test command (last plotting/selection run: **5 passed**):

```bash
python -m pytest tests/test_scaling_loss_plots.py -q --disable-warnings
```

Additional data and shared-validation coverage lives in
[test_scits_task_mixture.py](../tests/test_scits_task_mixture.py) and
[test_task_validation.py](../tests/test_task_validation.py).
