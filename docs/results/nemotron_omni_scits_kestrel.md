# Nemotron 3 Omni as a PRISM backbone: SciTS forecasting on Kestrel

**Date**: December 17, 2026
**Branch**: `kestrel-apptainer` (built on `kestrel-support`)
**Status**: work moves to Aurora from here. This page is the handoff. It
records what was built, what was measured, every problem found and how it was
fixed, and what will and will not carry over to Intel GPUs.

---

## TL;DR

- **The text LM of Nemotron 3 Nano Omni trains as a PRISM backbone.** The
  model is `nvidia/Nemotron-3-Nano-Omni-30B-A3B-Reasoning-BF16`: a NemotronH
  hybrid of Mamba-2, MoE and attention, with 31.6B parameters, about 3B active
  per token and hidden size 2688. PRISM uses it frozen, with the Intern-S2 397B
  time-series encoder, a trained projector and a quantile forecast head.
- **No tokenizer or embedding changes were needed** for the forecast preset.
  The text LM is extracted from the omni checkpoint, and three preset fields
  change.
- **Held-out forecasting beats OLMo-1B.** On the same recipe and data, after
  2,000 steps, skill vs last value is +0.099 for Nemotron against +0.037 for
  OLMo-1B, and the 80% band is better calibrated (0.804 vs 0.782).
- **It costs about 3× more GPU time.** Nemotron trains at 52 samples/s on 8
  H100s; OLMo-1B at 78 samples/s on 4.
- **Speed depends on the implementation.** transformers' native `nemotron_h`
  (≥ 5.3) with batched MoE and the mamba-ssm / causal-conv1d kernels is about
  7× faster than the checkpoint's own remote code. Without those kernels it
  does not fit in memory at PRISM's sequence lengths.

![Training curves and held-out scores](../assets/nemotron_omni_vs_olmo1b_scits_kestrel.png)

---

## 1. Setup

| | |
|---|---|
| System | Kestrel `gpu-h100`: 4× H100 80 GB per node, Slingshot |
| Software | Apptainer image built from the `pytorch/2.11.0` module, transformers 5.27.1, plus the `mamba-kernels` extra (see [running_on_kestrel_apptainer.md](../platforms/running_on_kestrel_apptainer.md)) |
| Data | OpenTSLab/SciTS, converted with `applications/timeseries/convert_scits_to_webdataset.py` (`--samples-per-shard 1000 --val-ratio 0.10`): 35,210 samples, 31,650 train / 3,560 val |
| Recipe | `training=projector_only`, LR 1e-3 with cosine decay, warmup 100, batch 2 per GPU, **effective batch 64**, **2,000 steps** (128k samples, about 4 epochs) |
| OLMo-1B run | `prism_olmo1b_intern_s2_397b_ts_forecast`, 1 node, accumulation 8 |
| Nemotron run | `prism_nemotron3_omni_text_native_intern_s2_397b_ts_forecast`, 2 nodes, accumulation 4 |
| Held-out scoring | `tools/eval_scits_forecast.py`, 458 val samples (≤ 50 per task), on every checkpoint |

**Converted data caveats.** 16,846 source records were skipped:

- 5,570 ETT (ENG02) records whose files are missing upstream, as documented in
  the tutorial;
- 2,700 records with no input path in the metadata;
- 2,474 iNaturalist records whose files are missing upstream;
- 6,102 audio records (MIMII, Powdermill, MarmAudio), because the image lacks
  the optional `librosa` dependency.

The audio tasks are classification and anomaly detection, not forecasting.
Adding `librosa` and re-converting recovers them.

---

## 2. Results

### Held-out forecasting

The table shows the final checkpoint. The figure above has every checkpoint.

| At step 2000 | OLMo-1B | Nemotron 3 Omni |
|---|---|---|
| `skill_vs_last` (↑) | +0.037 | **+0.099** |
| `smae` (↓) | 0.924 | **0.864** |
| `pinball` (↓) | 0.295 | **0.276** |
| `coverage80` (target 0.8) | 0.782 | **0.804** |
| Throughput | 78 samples/s, 4 GPUs | 52 samples/s, 8 GPUs |
| Wall time | 30 min, 1 node | 59 min, 2 nodes, plus 9 min startup |

For reference, the history-mean baseline scores `smae` 1.038 and last-value
persistence scores 0.959.

- **Nemotron leads at every checkpoint.** It beats persistence by step 1000;
  OLMo-1B gets there by step 1750.
- **Neither model has plateaued.** Both are still improving at step 2000.
- **Training loss does not separate them.** The `time_series` training losses
  nearly overlap, so the difference shows up only on held-out data.
- **Nemotron's much lower *total* loss is the text term.** That term covers
  SciTS's non-forecast tasks (classification and multiple choice), not
  forecasting.

| Task | n | Horizon | Skill OLMo-1B | Skill Nemotron | Coverage80 OLMo-1B | Coverage80 Nemotron |
|---|---|---|---|---|---|---|
| ECG01 (stocks) | 50 | 3 | −1.151 | −0.619 | 0.693 | 0.747 |
| MAG01 | 50 | 20 | +0.022 | +0.013 | 0.791 | 0.773 |
| MEG03 (weather) | 50 | 24 | +0.348 | +0.368 | 0.824 | 0.868 |
| PHG02 | 50 | 19 | −0.083 | −0.060 | 0.781 | 0.779 |
| PHG03 | 50 | 172 | +0.266 | +0.250 | 0.785 | 0.785 |
| URG05 | 50 | 7 | +0.344 | +0.416 | 0.837 | 0.806 |
| ECG02 (finance) | 39 | 71 | −0.559 | −0.460 | 0.755 | 0.870 |
| NEG04 | 39 | 171 | +0.334 | +0.354 | 0.759 | 0.800 |
| NEG03 | 31 | 18 | −0.030 | −0.026 | 0.801 | 0.771 |
| URG02 / ENG03 / URG03 / ENG04 / ENG05 / URG01 | ≤ 12 each | | | | | |

**Caveats.** Each backbone has one seed, and the evaluation used 458 samples
(≤ 50 per task). Treat the per-task differences as indicative. A firmer
comparison needs several seeds and the full validation split: 3,560 samples,
of which about 1,220 have numeric targets.

### Backbone speed: what made the difference

| Configuration (1 node, 4 H100, same 100-step recipe) | Samples/s, steps 60–100 |
|---|---|
| Nemotron, checkpoint remote code, transformers 5.2.0, mamba kernels | 3.0 |
| Nemotron, **native `nemotron_h`**, transformers 5.27.1, mamba kernels | **20.0** |
| OLMo-1B, same image | 77.2 |

Probe of the frozen backbone on one H100, batch 2, in PRISM's training mode
(train mode plus gradient checkpointing):

| Tokens | 2.13 image, no kernels (fwd / bwd / peak) | Remote code + kernels | **Native + kernels** |
|---|---|---|---|
| 256 | 0.84 s / 0.89 s / 72 GiB | 0.59 s / 0.77 s / 63 GiB | **0.06 s / 0.12 s / 60 GiB** |
| 768 | OOM | 0.65 s / 0.83 s / 70 GiB | **0.06 s / 0.12 s / 62 GiB** |
| 1344 | OOM | OOM | **0.08 s / 0.18 s / 64 GiB** |

The remote-code rows were measured in eval mode without checkpointing, which
overstates their memory. PRISM's forecast samples are about 1,100–1,350 tokens.

**Numerical checks:**

- **Intern-S2 / PRISM forecast path, transformers 5.2.0 vs 5.27.1:**
  bit-identical predictions on 100 held-out samples.
- **Native vs remote Nemotron on identical inputs:** final-layer relative
  difference 12.6%, top-1 token agreement 96.9%. The noise floor, from
  switching only the native MoE kernel (`grouped_mm` vs eager), is 11.5%. The
  per-layer difference grows gradually and tracks that floor, with no jump at
  any layer type. It is bf16 noise amplified by discrete top-6-of-128 expert
  routing, not an implementation difference.

### Container vs module venv (OLMo-1B)

On identical data and nodes, the Apptainer image and the documented
`pytorch/2.11.0` venv gave the same throughput:

- 1 node: 72.7 samples/s (image) vs 77.9 (venv), within noise;
- 2 nodes: 69.5 vs 70.2.

The NCCL all_reduce bus bandwidth through the image was 76 GB/s across 2 nodes
(Slingshot with GPUDirect RDMA) and 326 GB/s within a node (NVLink).

---

## 3. How Nemotron 3 Omni was integrated

1. **Extract the text LM.** `tools/extract_nemotron_omni_text.py` keeps only
   the `language_model.*` tensors, strips the prefix, and writes a standalone
   `NemotronHForCausalLM` checkpoint from the source `llm_config` together with
   the repository's model code and tokenizer. It downloads only those shards
   and verifies names and shapes on the meta device. The RADIO vision tower and
   the Parakeet audio encoder are dropped.
2. **Load it natively.** The `-native` directory has a config without
   `auto_map`, so transformers ≥ 5.3 uses its own `nemotron_h`. Its conversion
   mapping renames `backbone.` to `model.` and stacks the 128 experts. That
   conversion runs on every load and is slow: 5–16 minutes per rank, which
   tripped PRISM's 10-minute barrier. So the checkpoint was **saved once in
   native format** with `tools/save_native_nemotron_h.py`, and it now loads in
   seconds when cached.
3. **Model preset** `src/conf/model/prism_nemotron3_omni_text_native_intern_s2_397b_ts_forecast.yaml`.
   It differs from the OLMo-1B forecast preset only in `backbone_id`,
   `tokenizer_id`, `d_text: 2688` and the decoder bridge `output_dim: 2688`.
   PRISM sizes the time-series projector (4096 → 2688) from the backbone's
   `hidden_size`.
4. **Tokenizer and embeddings are unchanged.** The forecast preset concatenates
   time-series embeddings through `inputs_embeds`, and there was no embedding
   resize. The interleaved presets hard-code OLMo's `<ts>` token ids
   50280/50281. Using Nemotron with those would need new special tokens and an
   embedding resize.

The remote-code preset (`prism_nemotron3_omni_text_intern_s2_397b_ts_forecast`)
also works on transformers 5.2.0, at about 7× lower speed. It needs the
extraction tool's patches: a `resolve_internal_import` shim,
`supports_gradient_checkpointing = True`, and `use_mem_eff_path = False`.

---

## 4. Problems found and fixed

### General PRISM (affects every platform)

| Problem | Symptom | Fix |
|---|---|---|
| Gradient checkpointing was silently off until the first periodic eval | HF `from_pretrained` returns eval mode, and `GradientCheckpointingLayer` only checkpoints in train mode. OLMo-1B fits without it; Nemotron ran out of memory in its first forward. | `src/train.py` puts the backbone in train mode when checkpointing is enabled (backbones here have zero dropout) |
| Backbone layer lookup assumed `.model.layers` | `GRAD_CKPT_FREQ>1` was a no-op for NemotronH (`.backbone.layers`); the log said "ALL ? layers" | Look up through `base_model` |
| 10-minute collective timeout hardcoded | Ranks 1–3 time out while rank 0 loads a large backbone | `PRISM_DIST_TIMEOUT_MIN` in `src/training/distributed.py` (default unchanged) |
| Vendored Intern-S2 code vs transformers ≥ 5.3 | Import error when the `kernels` package is installed (`apply_rotary_pos_emb` not decorated); `create_causal_mask()` no longer accepts `cache_position` | Upstream-style `@use_kernel_forward_from_hub("rotary_pos_emb")`, plus a version-aware `create_causal_mask` wrapper. Bit-identical on 5.2.0 and 5.27.1 |
| transformers ≥ 5.3 defaults to Hub kernels | `ValueError: Version 7 of kernels-community/mamba-ssm is not available ... offline` on `model.train()` | `USE_HUB_KERNELS=NO`, so locally installed kernel packages are used |

### Launcher (`tools/launch_kestrel.py`)

- **Variants dropped their parent's dataset groups.** For example,
  `--design ...-SMOKE` lost `default_dataset_groups: scits`, so jobs trained on
  the default multimodal mix and failed on `dna_bioreason`. Variants now
  inherit the setting.
- **New options:** `--sif` (run from an Apptainer image), `--mem`, and
  `--prefetch`.

### Kestrel / container specific

See [running_on_kestrel_apptainer.md](../platforms/running_on_kestrel_apptainer.md).

- **Rendezvous address:** torchrun c10d rendezvous must use the head node's
  *hostname*. An hsn0 IP never matches, so no agent hosts the store.
- **Single-node VNI:** single-node steps need `srun --network=single_node_vni`.
- **Hydra on Python 3.14:** Hydra 1.3.8 breaks there, and the image patches it.
- **Ownership on copy:** the module copy uses `cp --no-preserve=ownership`.
- **torchaudio permissions:** `pytorch/2.11.0` has unreadable torchaudio
  files, so the build drops torchaudio.
- **Fused Mamba path:** needs the `causal_conv1d_cuda` shim, validated against
  mamba-ssm's reference.
- **Triton headers:** Triton needs `glibc-devel`.
- **Startup cost:** each local rank loads its own CPU copy of the backbone, 4 ×
  59 GB per node. That costs about 9 minutes of startup. See the open items.

---

## 5. Reproduce (Kestrel)

```bash
# 0. Image with transformers 5.27.1 + Mamba kernels
PYTORCH_MODULE_VERSION=2.11.0 PRISM_REQUIREMENTS=kestrel.txt PRISM_EXTRAS=mamba-kernels \
PRISM_SIF=/scratch/$USER/images/prism_kestrel_pt2.11.0_tf5x_mamba.sif \
  sbatch -A <allocation> containers/kestrel/build_prism_sif.slurm
export PRISM_SIF=/scratch/$USER/images/prism_kestrel_pt2.11.0_tf5x_mamba.sif
source containers/kestrel/prism_apptainer.sh

# 1. Text LM (login node: needs network). The source shards are deleted afterwards.
prism_exec python3 tools/extract_nemotron_omni_text.py \
    --output-dir "$HF_HOME/nemotron-3-nano-omni-30b-a3b-text" --delete-source-shards
# 2. One-time native copy (transformers >= 5.3; ~120 GB host RAM, no GPU needed)
prism_exec python3 tools/save_native_nemotron_h.py \
    --src "$HF_HOME/nemotron-3-nano-omni-30b-a3b-text" \
    --out "$HF_HOME/nemotron-3-nano-omni-30b-a3b-text-native"

# 3. Train, 2 nodes
PRISM_DIST_TIMEOUT_MIN=30 python3 tools/launch_kestrel.py \
    --file experiments/LLM_timeseries_scaling.yaml --design PRISM-OLMO-1B-INTERN-S2-397B \
    --id SCITS-FULL-NEMO3OMNI-2K --nodes 2 --gpus-per-node 4 --partition gpu-h100 \
    --account <allocation> --time 05:00:00 --mem 320G --sif "$PRISM_SIF" \
    --dataset-groups scits --dataset-config <scits-full.yaml> \
    --prefetch "$HF_HOME/nemotron-3-nano-omni-30b-a3b-text-native" --submit \
    model=prism_nemotron3_omni_text_native_intern_s2_397b_ts_forecast training=projector_only \
    training.device=cuda training.batch_size=2 training.gradient_accumulation_steps=4 \
    training.max_steps=2000 training.warmup_steps=100 training.save_every_n_steps=500 \
    training.eval_every_n_steps=250 training.viz_every_n_steps=0

# 4. Score checkpoints and compare
RUN_DIR=outputs/<run> MODEL_PRESET=src/conf/model/<preset>.yaml DATA_DIR=<SciTS-forecast-full> \
  sbatch -A <allocation> containers/kestrel/eval_scits_checkpoints.sbatch
python3 tools/plot_scits_runs.py --out compare.png --run "OLMo-1B=outputs/<a>" --run "Nemotron=outputs/<b>"
```

The dataset-group config is a plain PRISM `groups:` file:

```yaml
groups:
  scits:
    datasets:
      SciTS-forecast-full: {path: SciTS-forecast-full, weight: 1.0, proportion: 1.0}
```

---

## 6. Moving to Aurora

### Carries over unchanged

- All of section 4 "General PRISM" and the launcher dataset-group fix. They
  are platform-independent.
- `tools/extract_nemotron_omni_text.py`, `tools/save_native_nemotron_h.py`,
  the Nemotron presets, `tools/eval_scits_forecast.py` and
  `tools/plot_scits_runs.py`.
- The Intern-S2 compatibility with transformers ≥ 5.3, verified bit-identical
  on CUDA.

### Does NOT carry over

These are the expected first problems on Intel GPUs (XPU).

1. **Mamba-2 kernels.** `mamba-ssm` / `causal-conv1d` are CUDA builds. On XPU,
   transformers falls back to the pure-PyTorch Mamba path. On an 80 GB H100,
   that path was about 10× slower and ran out of memory at 768 tokens (batch
   2). Aurora's PVC tiles have 64 GB each. Options:
   - an XPU-capable Mamba-2 / SSD implementation (Triton for XPU, or an Intel
     kernel);
   - sharding the frozen backbone with PRISM's `DIST_STRATEGY=hsdp/fsdp` to
     free memory;
   - shorter time-series histories.
2. **Batched MoE.** transformers' `experts_implementation="auto"` picks
   `grouped_mm`/`batched_mm` only if they dispatch on the device. Check
   `model.config._experts_implementation_internal` on XPU. If it falls back to
   `eager`, the MoE is the slow per-expert loop.
3. **transformers version.** The Aurora `--intern-s2` environment pins 5.2.0,
   which has no native `nemotron_h`. Build a variant with transformers ≥ 5.3
   (5.27.1 was validated here) and set `USE_HUB_KERNELS=NO`, since Aurora
   compute nodes are also offline. Verify Intern-S2 on XPU the same way as
   here: run `tests/test_intern_s2_time_series_encoder.py`, then compare
   `--save-predictions` outputs of one checkpoint between the old and new
   environments.
4. **The Kestrel launcher options (`--sif`, `--mem`, `--prefetch`).** Aurora
   uses `tools/launch_aurora_web.py` (PBS).

### Recommended first steps on Aurora

1. **Environment.** Build the transformers ≥ 5.3 environment, run the Intern-S2
   / SciTS unit tests, and check forecast equivalence on one OLMo checkpoint.
2. **Weights.** Re-create the Nemotron text LM on Aurora with
   `extract_nemotron_omni_text.py` then `save_native_nemotron_h.py` instead of
   copying 59 GB across sites. Keep it under
   `/flare/<project>/...`, never in home.
3. **1-tile probe.** Load native Nemotron on one XPU tile and report memory and
   forward/backward time at 256/768/1344 tokens in train mode with gradient
   checkpointing, plus the chosen experts implementation and whether Mamba used
   a kernel or the torch fallback. That decides whether training is feasible
   and which sharding is needed. The Kestrel probe script mirrored PRISM's
   training mode: `gradient_checkpointing_enable(use_reentrant=False)` +
   `train()`.
4. **Short runs.** Only then, run 100-step Nemotron and OLMo-1B runs and compare
   with the Kestrel numbers above. After that, run the 2,000-step comparison.

### Open items

- **Startup memory.** Load the backbone directly onto each rank's device
  (`device_map`) in `src/model.py` instead of through a CPU copy per local rank.
  That cuts about 4 × 59 GB of host memory per node and most of the startup
  time.
- **Firmer comparison.** Use several seeds and the full validation split.
- **Longer training.** Neither backbone plateaued at 2,000 steps. The
  tutorial's full recipe is 5,000 steps at effective batch 384.
- **librosa.** Add it and re-convert to recover the 6,102 audio samples.

---

## 7. Where things are on Kestrel

All of this lives under the user's Kestrel `/scratch`. None of it is in the
repository.

| What | Path (relative to `/scratch/<user>/`) |
|---|---|
| Images | `images/prism_kestrel_pt2.11.0_tf5x_mamba.sif` (current), `..._scits_mamba.sif`, `prism_kestrel_pt2.13.0_scits.sif` |
| HF cache, Intern-S2 encoder, Nemotron text LM (remote and `-native`) | `prism_kestrel_local/huggingface/` |
| SciTS data (full and 64-sample health subset) and group configs | `prism_kestrel_local/data/`, `prism_kestrel_local/scits-full.yaml` |
| Runs, checkpoints, evaluations | `prism_kestrel_local/outputs/SCITS-FULL-OLMO1B-2K-20421959/`, `.../SCITS-FULL-NEMO3OMNI-2K-20422127/` |
| Probe and conversion scripts | `prism_kestrel_local/probes/` |

The repository's `_local/` and `outputs/` are symlinks to `prism_kestrel_local/`
there. `.gitignore` covers the symlinks.

## 8. Working conventions (carry these over)

- **No bulk data in home.** Never write checkpoints, datasets or model weights
  to `/home`; it has a 50 GB quota. Use scratch: `/scratch` on Kestrel,
  `/flare/<project>` on Aurora. Make sure the launcher's Hydra `outputs/`
  resolves to scratch before starting a run.
- **Confirm expensive or outward-facing actions.** Get the user's go-ahead
  before multi-node or multi-hour jobs, commits, pushes and PRs. The user
  chooses the allocation and project to charge.
- **Validate before training.** Probe new backbones or environments on one
  device first, and check numerics against a known-good stack before
  comparing results.
