# PRISM Evaluation Framework

PRISM includes a unified evaluation tool, `tools/universal_evaluator.py`, designed to verify the model pipeline at every stage—from data loading to final quantitative benchmarking.

## Omnimodal pair and specialist workflows

The separate `applications/omnimodal/eval_pair.py` workflow reconstructs an
omnimodal checkpoint from its saved configuration and runs the task-specific
evaluators. Its `--pair` argument accepts `crystal`, `time_series`, `dna`, or
one of `single_alm_core`, `single_alm_edit`, `single_scits_qa`,
`single_scits_forecast`, `single_kegg_qa`, and `single_dream_expr`.
The historical `scits_forecast` name includes both forecasting and imputation.
The workflow requires a 1,000-step final checkpoint and an XPU; Edit scoring
also requires the MatterSim scorer environment and potential. It writes
`evaluation/complete.json` only after all selected results pass verification.

`applications/omnimodal/submit_pair_workflow.sh <target>` submits training
and an `afterok` evaluation job. Set `PRISM_PROJECT` and optionally
`PRISM_QUEUE` and `PRISM_REGIME` (`maximal_frozen` or `lora`); crystal
targets also require `PRISM_MATTERGEN_PYTHONPATH`. Single-task targets use
the opt-in 1,000-step protocol, with validation and checkpoints every 250
steps. This command submits one workflow; it does not manage a sweep or
wait for queue slots.

For other configurations, `launch_omnimodal.py --experiment-card <path>`
loads a YAML card's `overrides` after the selected catalog and pair defaults.
The preset and seed remain controlled by their CLI arguments. The card path
and resolved overrides are recorded in the run manifest; the Aurora job
template accepts the same card through `PRISM_EXPERIMENT_CARD`.

## Universal Evaluator (`tools/universal_evaluator.py`)

This tool consolidates inspection, visualization, and evaluation into a single CLI.

### Usage
```bash
python tools/universal_evaluator.py --mode [MODE] --checkpoint [PATH] [OPTIONS]
```

### Modes

#### 1. Training Data Inspection (`inspect_train`)
Verifies exactly what the model "sees" during training. It loads the `StreamingMultimodalDataset`, applies preprocessing, and yields batches.

*   **Goal**: Debug data loading, fallback logic, and tensor shapes.
*   **Visualization**: Generates composite plots showing all active modalities for each sample.
*   **Arguments**:
    *   `--limit N`: Inspect N random samples.
    *   `--visualize`: Enable plot generation.
    *   `--viz_dir DIR`: Directory to save plots.
    *   `--exhaustive`: (Optional) Iterate through **every** configured dataset individually instead of random sampling.

**Example**:
```bash
python tools/universal_evaluator.py \
    --mode inspect_train \
    --limit 10 \
    --visualize \
    --viz_dir visualization/debug
```

**Composite Visualization**:
Each sample produces a 1x5 grid image (`sample_X_composite.png`) displaying:
*   **Image**: Denormalized RGB image.
*   **Graph**: 2D projection of nodes/edges.
*   **Table**: Token ID heatmap.
*   **Time Series**: Signal plot.
*   **Geometry**: Mid-slice view or point cloud projection.
*   *Inactive modalities are explicitly marked as "BLANK".*

---

#### 2. Qualitative Evaluation (`inspect_eval`)
Runs inference on a single representative example from each modality's evaluation set.

*   **Goal**: Quick "sanity check" that the model generates coherent text and processes inputs without crashing.
*   **Evaluators**:
    *   Graph (ChEBI-20)
    *   Time (SciTS)
    *   Table (Spider)
    *   Vision (VQAv2)
    *   Geometry (MatBench)

**Example**:
```bash
python tools/universal_evaluator.py \
    --checkpoint outputs/checkpoint/model.safetensors \
    --mode inspect_eval
```

---

#### 3. Full Quantitative Evaluation (`run_eval`)
Runs the full evaluation suite across all benchmarks.

*   **Goal**: Compute metrics (BLEU, Accuracy, MAE) for model checkpoints.
*   **Arguments**:
    *   `--limit N`: Number of samples per task (default 100). Use smaller N for fast verification.

**Example**:
```bash
python tools/universal_evaluator.py \
    --checkpoint outputs/checkpoint/model.safetensors \
    --mode run_eval \
    --limit 100
```

### Supported Benchmarks

| Modality | Dataset | Metric | Status |
|----------|---------|--------|--------|
| **Graph** | ChEBI-20 | BLEU | ✅ Active |
| **Time** | SciTS | Accuracy | ✅ Active |
| **Table** | Spider | Accuracy | ✅ Active |
| **Geometry** | MatBench | MAE | ✅ Active |
| **Vision** | VQAv2 | Accuracy | ✅ Active |

---

#### 4. Time Series Verification (`verify_timeseries_interleave` / `verify_timeseries_scits`)
Runs generation on time series samples and scores predictions against ground truth.

*   **Goal**: Verify the time series encoder/projector end-to-end.
*   **Default split**: Training data via `StreamingMultimodalDataset` (`verify_timeseries_interleave`).
*   **Validation split**: SciTS val shards (Q/A format from `*.tar` WebDataset files, `verify_timeseries_scits`).

**Example — training data**:
```bash
python tools/universal_evaluator.py \
    --checkpoint outputs/checkpoint/model.safetensors \
    --mode verify_timeseries_interleave \
    --limit 20
```

**Example — SciTS validation shards**:
```bash
export PYTHONNOUSERSITE=1 && unset PYTHONPATH && PRISM_VAL_SHARDS_DIR=/flare/ModCon/pemami/data/SciTS-processed/val_shards \
python tools/universal_evaluator.py \
    --checkpoint <YOUR_CHECKPOINT>/model.safetensors \
    --mode verify_timeseries_scits \
    --limit 2000 \
    --backbone allenai/OLMo-1B-0724-hf
```

Set `PRISM_VAL_SHARDS_DIR` to any directory containing `*.tar` SciTS shards (each sample must have `.ts.npy` and `.text` files). The `.text` file should be in `Question: ...\nAnswer: ...` format.
