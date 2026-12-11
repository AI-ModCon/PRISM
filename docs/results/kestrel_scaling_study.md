# PRISM Scaling & Distributed Training on Kestrel

**Last updated**: December 11, 2026

This document records 1-node (4 H100) to 2-node (8 H100) DDP scaling experiments
and bring-up findings for PRISM on Kestrel HPC (`gpu-h100` partition, `tldrdai`
allocation).

For Kestrel environment setup, Slurm launch templates, and monitoring commands,
see [running_on_kestrel.md](../platforms/running_on_kestrel.md).
For the Aurora scaling study this mirrors, see [scaling_study.md](scaling_study.md).

---

## Table of Contents

1. [DDP Scaling Study (SciTS Projector-Only)](#ddp-scaling-study-scits-projector-only)
2. [Timing Breakdown](#timing-breakdown)
3. [Bring-Up Findings](#bring-up-findings)
4. [Caveats & Follow-Up](#caveats--follow-up)

---

## DDP Scaling Study (SciTS Projector-Only)

### Background

The goal of this study is to establish a 1-node / 4-GPU baseline and estimate
1-node → 2-node (4 → 8 H100) DDP scaling efficiency on Kestrel for both
OLMo-1B and OLMo-3-7B using the SciTS forecasting task
(`Intern-S2 Preview 397B` time-series encoder + projector + quantile forecast
head, frozen LLM backbone).

Scaling efficiency is computed from post-warmup `trainer_native_per_log`
records (steps 20–100, `n = 9`) in each run's
`outputs/<run-id>/checkpoints/perf.jsonl`:

$$\text{Scaling Efficiency} = \frac{\text{Throughput}_{2\text{N}} / \text{Throughput}_{1\text{N}}}{2}$$

### Study Design

| Variable | Values | Notes |
|----------|--------|-------|
| **Nodes** | 1 (4 H100), 2 (8 H100) | `gpu-h100` partition, `--exclusive` |
| **LLM Backbone** | OLMo-1B (`allenai/OLMo-1B-0724-hf`), OLMo-3-7B (`allenai/Olmo-3-1025-7B`) | `projector_only`, BF16 autocast |
| **Distributed Strategy** | Native DDP (`USE_NATIVE_DDP=1`, NCCL over AWS Libfabric / HSN) | `torch.distributed.run` via `srun` |
| **Dataset** | 55-sample SciTS subset repacked into 8 disjoint train shards | Ensures shard-level partitioning at both 4 and 8 ranks |
| **Batch Size / Grad Accum** | `batch_size=2`, `gradient_accumulation_steps=1` | Effective batch: 8 (1N) / 16 (2N) |
| **Steps / Warmup** | `max_steps=100`, `warmup_steps=10` | Post-warmup window: steps 20–100 |
| **Software Stack** | `pytorch/2.11.0`, CUDA 13.2, Python 3.12.13, Transformers 5.2.0 | Private venv (`--system-site-packages`) |

### Test Matrix (`data_num_workers=4`, `--cpus-per-task=64`, R4)

| Job ID | Nodes (GPUs) | Model | Throughput (samp/s, mean ± sd) | Speedup | Scaling Eff. | Final Loss (step 100) | Status |
|--------|--------------|-------|-------------------------------:|--------:|-------------:|----------------------:|--------|
| `20305221` | 1 (4) | OLMo-1B | 75.61 ± 12.11 | 1.00× | 100% (baseline) | 0.2032 | Complete |
| `20305223` | 2 (8) | OLMo-1B | 117.17 ± 9.12 | 1.55× | **77.5%** | 0.2241 | Complete |
| `20305224` | 1 (4) | OLMo-3-7B | 19.60 ± 0.87 | 1.00× | 100% (baseline) | 0.1487 | Complete |
| `20305225` | 2 (8) | OLMo-3-7B | 33.69 ± 0.92 | 1.72× | **86.0%** | 0.1265 | Complete |

### Baseline Matrix (`data_num_workers=0`, `--cpus-per-task=16`, R3)

| Job ID | Nodes (GPUs) | Model | Throughput (samp/s, mean ± sd) | Speedup | Scaling Eff. | Final Loss (step 100) | Status |
|--------|--------------|-------|-------------------------------:|--------:|-------------:|----------------------:|--------|
| `20304385` | 1 (4) | OLMo-1B | 43.40 ± 3.04 | 1.00× | 100% (baseline) | 0.2449 | Complete |
| `20304404` | 2 (8) | OLMo-1B | 48.95 ± 3.95 | 1.13× | 56.4% | 0.2285 | Complete |
| `20304386` | 1 (4) | OLMo-3-7B | 17.00 ± 0.35 | 1.00× | 100% (baseline) | 0.2394 | Complete |
| `20304430` | 2 (8) | OLMo-3-7B | 25.48 ± 1.08 | 1.50× | 75.0% | 0.1318 | Complete |

**Notes**:
- Enabling `data_num_workers=4` with `--cpus-per-task=64` (R4) lifted 1N → 2N
  scaling efficiency from **56.4% → 77.5%** for OLMo-1B and **75.0% → 86.0%**
  for OLMo-3-7B, while increasing 2N throughput by 2.39× (1B) and 1.32× (7B).
- `samples/sec` (`world_size * batch_size / step_time`) is used as the primary
  throughput metric. `tokens/sec` in `perf.jsonl` is extrapolated from rank-0's
  local token count (`rank0_tokens * world_size`), which introduces artificial
  variance when uneven shards are reassigned between 4 and 8 ranks.

---

## Timing Breakdown

Per-step timing from `[TIMING Step 100]` (`data_num_workers=4`, R4):

| Run | Data (s) | Fwd (s) | Bwd (s) | Opt (s) | Total (s) | Data Share | Throughput |
|-----|---------:|--------:|--------:|--------:|----------:|-----------:|-----------:|
| OLMo-1B 1N/4G (`20305221`) | 0.04 | 0.04 | 0.01 | 0.00 | 0.10 | 40.1% | 83.1 samp/s |
| OLMo-1B 2N/8G (`20305223`) | 0.05 | 0.06 | 0.01 | 0.00 | 0.13 | 40.4% | 125.0 samp/s |
| OLMo-3-7B 1N/4G (`20305224`) | 0.22 | 0.10 | 0.07 | 0.00 | 0.39 | 56.2% | 20.6 samp/s |
| OLMo-3-7B 2N/8G (`20305225`) | 0.25 | 0.13 | 0.08 | 0.00 | 0.46 | 54.2% | 34.4 samp/s |

For comparison, `[TIMING Step 100]` with `data_num_workers=0` (R3):

| Run | Data (s) | Fwd (s) | Bwd (s) | Opt (s) | Total (s) | Data Share | Throughput |
|-----|---------:|--------:|--------:|--------:|----------:|-----------:|-----------:|
| OLMo-1B 1N/4G (`20304385`) | 0.13 | 0.05 | 0.01 | 0.00 | 0.19 | 69.1% | 42.2 samp/s |
| OLMo-1B 2N/8G (`20304404`) | 0.23 | 0.06 | 0.01 | 0.00 | 0.30 | 76.6% | 52.5 samp/s |
| OLMo-3-7B 1N/4G (`20304386`) | 0.32 | 0.09 | 0.06 | 0.00 | 0.47 | 67.8% | 17.2 samp/s |
| OLMo-3-7B 2N/8G (`20304430`) | 0.39 | 0.13 | 0.09 | 0.00 | 0.61 | 64.4% | 26.3 samp/s |

**Observation**: Backward time (which includes DDP gradient AllReduce) stayed
almost flat across the 1N → 2N transition (`0.01s` for OLMo-1B; `0.07s → 0.08s`
for OLMo-3-7B in R4). Even with 4 workers, ~40–56% of step time remains in
`Data` because `scits-000007.tar` is ~2.59 MB vs ~50–90 KB for shards 0–5 on
this 55-sample subset, creating per-rank straggler skew.

---

## Bring-Up Findings

Two Kestrel-specific issues were resolved during bring-up before collecting the
R3 measurements:

1. **Nested login shell dropped CUDA libraries**: Wrapping `torchrun` in
   `srun ... bash -lc ...` reset `LD_LIBRARY_PATH`, causing `libcudart.so.13`
   load failures on compute nodes. Invoking `"$PRISM_DIR/.venv/bin/python"`
   directly under `srun --export=ALL` resolved the issue (`tools/launch_kestrel.py`).
2. **Slurm prolog exports `ZE_AFFINITY_MASK=0` on NVIDIA nodes**: Kestrel H100
   compute nodes have `ZE_AFFINITY_MASK=0` set in the environment alongside
   `CUDA_VISIBLE_DEVICES=0,1,2,3`. `wrap_model_distributed()` in
   `src/training/distributed.py` previously treated any presence of
   `ZE_AFFINITY_MASK` as single-device pinning and passed `device_ids=[0]` to
   `DDP(...)` on all ranks, causing `DDP._pre_forward` to copy ranks 1–3 inputs
   back to `cuda:0` and fail in the embedding lookup. Guarding
   `ZE_AFFINITY_MASK` to XPU devices via `_resolve_ddp_device_id()` resolved
   the mismatch (regression test in `tests/test_ddp_device_id.py`).

---

## Caveats & Follow-Up

- **Small, skewed dataset**: The 55-sample / 8-shard subset is suitable for
  bring-up and initial scaling estimates, not full-corpus throughput benchmarks.
  Re-running on balanced full-corpus shards with node-local staging
  (`--stage-dataset-groups-local` or `--webdataset-dir` in
  `tools/launch_kestrel.py`) will remove the remaining shared-FS / shard-skew
  overhead.
