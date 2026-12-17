# Running PRISM on Kestrel from an Apptainer image

This is the container counterpart of
[running_on_kestrel.md](running_on_kestrel.md). The image replaces the
`module load pytorch` + private `.venv` step. Everything else is the same:
Slurm topology, torchrun, native DDP, data layout and Hydra overrides.

The image is built from the newest Kestrel PyTorch module, `pytorch/2.13.0`:

| Component    | Version                                              |
|--------------|------------------------------------------------------|
| Python       | 3.14.10 (the module's conda-forge interpreter)       |
| PyTorch      | `2.13.0a0+gitcf30153` (NREL source build, sm_90)     |
| torchvision  | `0.28.0+8fb8771`                                     |
| torchaudio   | `2.11.0a0+9b19155`                                   |
| CUDA / cuDNN | 13.2 / 9.17 (host, `/nopt`)                          |
| NCCL         | v2.27.7-1 Slingshot build + aws-ofi-nccl (host)      |
| MPI          | Cray MPICH 5.0.0 (host)                              |

Use the module version with `PYTORCH_MODULE_VERSION` at build time
to build against a different one.

## How the image is put together

The image is a hybrid. It owns the Python userspace, and the host owns the
fabric. This is the same design as the vLLM image validated on these nodes.

- **In the image:** a copy of the module's install prefix (`$PYTORCH_HOME`)
  at `/opt/pytorch`, with PRISM's pip dependencies installed on top. PyTorch
  is not rebuilt. The module's prefix is relocatable, so the build takes
  minutes, and the image runs the same torch the module does.
- **Bind-mounted from the host at run time:** `/nopt` (CUDA, GCC 14, cuDNN,
  MPICH, the Slingshot NCCL build, aws-ofi-nccl, libfabric), `libcxi.so.1` as a
  single file, `libgdrapi` for GPUDirect RDMA, and Lustre (`/kfs2`, `/kfs3`).
  The torch build has these `/nopt` paths in its RPATH.
- **Not in the image:** PRISM itself. Jobs import `src` from your checkout,
  which `prism_apptainer.sh` puts on `PYTHONPATH` inside the container. You
  can edit code without rebuilding the image.

The image depends on Kestrel's `/nopt` tree. If NREL rebuilds or retires the
`pytorch/2.13.0` module, rebuild the image.

## Files

All of these live in `containers/kestrel/`:

| File                    | Purpose                                                    |
|-------------------------|------------------------------------------------------------|
| `prism_kestrel.def`     | Image definition                                           |
| `build_prism_sif.slurm` | Captures the module environment, builds, and runs checks   |
| `prism_apptainer.sh`    | Runtime binds and environment (source it)                  |
| `nccl_smoke_sif.sh`     | Multi-node NCCL fabric check through the image             |
| `run_prism_sif.sbatch`  | Direct batch template (containerised version of the venv template) |
| `stage_scits_health.sh` | Stages OLMo-1B, the Intern-S2 encoder and a 64-example SciTS subset |
| `eval_scits_checkpoints.sbatch` | Scores every checkpoint of a run with `tools/eval_scits_forecast.py` |
| `extras/mamba-kernels.sh` | Optional build extra: fast Mamba-2 kernels (`PRISM_EXTRAS=mamba-kernels`) |

## 1. Build the image

Run this from the repo root on a GPU login node:

```bash
mkdir -p logs
sbatch -A <allocation> containers/kestrel/build_prism_sif.slurm
```

The default output is `/scratch/$USER/images/prism_kestrel_pt2.13.0.sif`. For the
SciTS / Intern-S2 tutorial environment (`transformers==5.2.0`):

```bash
PRISM_REQUIREMENTS=kestrel-scits.txt \
PRISM_SIF=/scratch/$USER/images/prism_kestrel_pt2.13.0_scits.sif \
  sbatch -A <allocation> containers/kestrel/build_prism_sif.slurm
```

The build script does the following:

1. Loads `Core/26.05 application/26.05 pytorch/<version>` and writes the resulting
   environment to `kestrel-module.env`: library paths, CUDA/NCCL/MPICH homes,
   and the module's `NCCL_*` / `FI_CXI_*` Slingshot settings. The image
   sources that file at startup, so the container runs with the same
   environment as the module.
2. Removes the `torch*` pins from `requirements/<file>`. Those pins target the
   2.11 module. The build pins each site package to its exact installed
   version instead, then runs `pip check` and fails if torch, torchvision,
   torchaudio, numpy or mpi4py changed.
3. Runs `apptainer test` and a GPU check on the new image.

The build ignores any `pip.conf`. A user-level config with an unreachable
extra index, such as `pypi.ngc.nvidia.com` added by NVIDIA PyIndex, makes
resolution stall on DNS retries.

### Image variants

| Image | Module | transformers | Extras | Use |
|---|---|---|---|---|
| `prism_kestrel_pt2.13.0_scits.sif` | `pytorch/2.13.0` (Python 3.14) | 5.2.0 | none | OLMo / SciTS tutorial |
| `prism_kestrel_pt2.11.0_scits_mamba.sif` | `pytorch/2.11.0` (Python 3.12) | 5.2.0 | `mamba-kernels` | Nemotron via remote code (slow; superseded) |
| `prism_kestrel_pt2.11.0_tf5x_mamba.sif` | `pytorch/2.11.0` (Python 3.12) | 5.27.1 | `mamba-kernels` | **Nemotron 3 Omni (native `nemotron_h`)** and OLMo |

Build the last one with:

```bash
PYTORCH_MODULE_VERSION=2.11.0 PRISM_REQUIREMENTS=kestrel.txt PRISM_EXTRAS=mamba-kernels \
PRISM_SIF=/scratch/$USER/images/prism_kestrel_pt2.11.0_tf5x_mamba.sif \
  sbatch -A <allocation> containers/kestrel/build_prism_sif.slurm
```

`requirements/kestrel.txt` leaves transformers unpinned. It resolved to
5.27.1, which needs the Intern-S2 compatibility fixes on this branch. With
those fixes, forecasts were bit-identical to 5.2.0 on 100 held-out SciTS
samples.

**`mamba-kernels` extra.** NemotronH and other Mamba-2 backbones need the
`mamba-ssm` / `causal-conv1d` kernels. Without them, the pure-PyTorch path ran
out of memory at 768 tokens on an 80 GB H100. The extra installs the prebuilt
`kernels-community` builds from the Hugging Face Hub as ordinary packages,
plus the `triton` version torch pins:

- **Torch version:** the Hub only has builds for released torch (2.10/2.11), so
  use the `pytorch/2.11.0` module. A torch 2.13 pre-release has none, and the
  extra fails the build rather than install a mismatched binary.
- **Fused-path shim:** the extra adds a `causal_conv1d_cuda` shim so mamba-ssm's
  fused training path works with these builds. `%test` checks the fused path
  against mamba-ssm's unfused reference on a GPU, outputs and gradients.
- **C headers:** Triton compiles a C helper with the host gcc at run time, so
  the image includes `glibc-devel`.
- **Hub kernels off:** `USE_HUB_KERNELS=NO` is the default in the image and in
  `prism_apptainer.sh`. transformers >= 5.3 otherwise fetches kernels from the
  Hub when a model loads or switches to `train()`, and compute nodes are
  offline. The local packages are used either way.

`pytorch/2.11.0` ships some `torchaudio` files that ordinary users cannot read.
The build drops torchaudio, which the SciTS path does not use, and fails on any
other unreadable package.

## 2. Check the fabric (multi-node)

```bash
sbatch -A <allocation> containers/kestrel/nccl_smoke_sif.sh
```

The smoke test launches the same way training does: one srun task per node,
torchrun inside the container, and four workers per node. It runs an
`all_reduce` correctness check and a 256 MiB bandwidth test. Check the log for:

- `NET/OFI Selected provider is cxi`. If you see `Using network Socket`
  instead, the binds are wrong.
- `all_reduce=... OK` on all 8 ranks.
- a cross-node `busbw` in the tens of GB/s. Socket gives a few GB/s at most.

## 3. Stage the SciTS health-check inputs

```bash
export HF_TOKEN=...   # required by the Intern-S2 extractor
PRISM_SIF=/scratch/$USER/images/prism_kestrel_pt2.13.0_scits.sif \
  bash containers/kestrel/stage_scits_health.sh
```

Run it from the repo root on a GPU login node. Every step runs inside the
image. It downloads about 6 GB:

- the complete `allenai/OLMo-1B-0724-hf` snapshot (5.1 GB)
- only the two Intern-S2 397B shards that hold the time-series encoder
  (0.4 GB of the 810 GB repository)
- the files for 8 forecast examples from each of 8 SciTS tasks, about 130 of
  the dataset's 56k files

The script converts the subset to 8 train shards and 2 validation shards,
and writes `scits-health.yaml`. Everything lands in
`/scratch/$USER/prism_kestrel_local`. `_local/` is symlinked to it, so the
launcher's `HF_HOME`, `PRISM_DATA_ROOT` and `DATASET_CONFIG` defaults work
unchanged.

## 4. Train

With the launcher, add `--sif` to any command from the venv guide:

```bash
python tools/launch_kestrel.py \
    --file experiments/LLM_timeseries_scaling.yaml \
    --id KESTREL-SCITS-SIF-2N8G \
    --design PRISM-OLMO-1B-INTERN-S2-397B-SMOKE \
    --nodes 2 --gpus-per-node 4 \
    --partition gpu-h100 --account <allocation> \
    --sif /scratch/$USER/images/prism_kestrel_pt2.13.0_scits.sif \
    --submit \
    training.device=cuda training.max_steps=50 \
    training.batch_size=2 training.gradient_accumulation_steps=1
```

Other launcher options for large backbones:

- `--mem 320G`: host memory per node. Every local rank loads the frozen
  backbone into CPU memory before moving it to the GPU (about 59 GB each for
  Nemotron 3 Omni). All `gpu-h100` nodes have at least 360 GB.
- `--prefetch PATH` (repeatable): streams PATH into each node's page cache
  before training. Memory-mapped loads from Lustre otherwise run as small page
  faults. On a cold cache, the Nemotron load took more than 10 minutes.
- `PRISM_DIST_TIMEOUT_MIN=30` (environment variable): raises the collective
  timeout. The other local ranks wait at a barrier while rank 0 loads the
  backbone.

Score every checkpoint of a run on held-out data:

```bash
RUN_DIR=outputs/<run>-<jobid> MODEL_PRESET=src/conf/model/<preset>.yaml \
DATA_DIR=$PRISM_DATA_ROOT/SciTS-forecast-full \
  sbatch -A <allocation> --dependency=afterany:<train-job> \
         containers/kestrel/eval_scits_checkpoints.sbatch
python3 tools/plot_scits_runs.py --out compare.png \
    --run "A=outputs/<run-a>" --run "B=outputs/<run-b>"
```

`launch_kestrel.py` only needs PyYAML on the login node. It does not import
torch, so it does not need the venv.

Or use the direct template:

```bash
PRISM_SIF=/scratch/$USER/images/prism_kestrel_pt2.13.0_scits.sif \
  sbatch -A <allocation> containers/kestrel/run_prism_sif.sbatch
```

For interactive work on a GPU node:

```bash
source containers/kestrel/prism_apptainer.sh
prism_exec python3 -c 'import torch; print(torch.__version__, torch.cuda.device_count())'
prism_exec python3 -m pytest -q tests/test_ddp_device_id.py
```

## Validation (2026-12-16)

All runs used the OLMo-1B forecast preset (`projector_only`, batch 2, no
accumulation, 100 steps, warmup 10, `data_num_workers=4`, 64 CPUs per task) on
the staged 54-train-sample subset. Throughput is the mean ± sd of
post-warmup `trainer_native_per_log` samples/s for steps 20–100. The four
runs were submitted together, against the documented venv as a control.

| Environment                       | Nodes (GPUs) | Samples/s     | Steps 60–100 |
|-----------------------------------|--------------|--------------:|-------------:|
| venv, `pytorch/2.11.0`            | 1 (4)        | 77.9 ± 7.8    | 83.0         |
| **image, `pytorch/2.13.0`**       | 1 (4)        | 72.7 ± 20.1   | 89.2         |
| venv, `pytorch/2.11.0`            | 2 (8)        | 70.2 ± 2.2    | 71.8         |
| **image, `pytorch/2.13.0`**       | 2 (8)        | 69.5 ± 2.2    | 71.1         |

- The image matches the venv. Both 2-node runs used
  `NET/AWS Libfabric ... GDRDMA` on both NICs with the cxi provider.
- The NCCL smoke test measured a 256 MiB all_reduce bus bandwidth of
  76.1 GB/s over 2 nodes (Slingshot with GDR) and 325.7 GB/s on 1 node (NVLink).
- 204 of 205 SciTS-related unit tests passed inside the image before the
  model cache was staged. The one failure needed the OLMo cache.
- This subset does **not** scale to 2 nodes in either environment: forward
  time rises from 0.05 s to about 0.17 s per step. The
  [scaling study](../results/kestrel_scaling_study.md) used a different
  55-sample subset (117 samples/s on 2 nodes). With 8 ranks reading one
  uneven shard each, per-rank skew dominates. Compare environments on the
  same data, not against the study's absolute numbers.

## Issues fixed during bring-up

- **Hydra on Python 3.14.** The 2.13 module ships Python 3.14, where argparse
  checks help strings when an argument is added. Hydra 1.3.8, the newest
  stable release, passes a non-string help object, so every `@hydra.main` entry
  point fails with `ValueError: badly formed help string`. The image build
  detects this and applies a one-line patch (`help=str(...)`), and `%test`
  checks it.
- **Copying the module prefix.** The build runs in an unprivileged user
  namespace, so `cp -a` cannot keep the module files' owners. The build uses
  `--no-preserve=ownership`.
- **Launcher variants lost their dataset groups** (affected venv mode too).
  `--design PRISM-OLMO-1B-INTERN-S2-397B-SMOKE` dropped the parent's
  `default_dataset_groups: scits`, so jobs trained on the default multimodal
  mix and failed on `dna_bioreason`. Variants now inherit the setting.

## Multi-node details

Each of these was found the hard way on Kestrel. The scripts above already
handle them.

- **Use the head node's hostname for `MASTER_ADDR`, not its `hsn0` IP.**
  torchrun hosts the c10d store only on the agent whose hostname matches the
  rendezvous endpoint. `hsn0` is a secondary NIC, so its IP never matches. No
  node starts the store, and every agent times out with
  `The client socket has timed out ... trying to connect to (10.150.x.x, 29500)`.
  The store carries only rendezvous metadata, so NCCL traffic still goes over
  Slingshot. (The `hsn0` rule from the vLLM image applies to Ray and HTTP
  endpoints, not to torchrun.)
- **Single-node steps need `srun --network=single_node_vni`.** Slurm is
  configured with `single_node_vni=user`, so a one-node step gets no Slingshot
  VNI unless it asks for one. With `NCCL_NET="AWS Libfabric"`, NCCL then fails
  at init (`Couldn't create domain`) instead of falling back. Steps spanning 2+
  nodes get a VNI automatically.
- **Do not launch the training `srun` from inside another `srun` step.** Since
  the Slurm 25.11 upgrade, a nested step cannot create CXI endpoints
  (`Invalid resource domain`). Run it from the batch shell.
- **Bind `libcxi.so.1` as a single file**, never the host's `/usr/lib64`.
- **Keep host Python variables out of the container.** A loaded module or an
  activated venv leaks `PYTHONPATH` and `LD_LIBRARY_PATH`. The helpers start
  apptainer under `env -u PYTHONPATH -u PYTHONHOME -u VIRTUAL_ENV -u LD_LIBRARY_PATH`.
  Do not `module load pytorch` in the same job.
- **Use separate JIT caches.** Triton and Inductor caches do not key on the
  torch build. The image uses `/scratch/$USER/.cache_prism_sif` by default.
- **`--nv` is always on.** Cray MPICH is CUDA-aware, so `import torch` needs
  `libcuda.so.1` even on a CPU-only code path.
- Some `gpu-h100` nodes run an older OS image where apptainer will not start
  (`GLIBC_2.33 not found`). If a job fails that way, check the node list.

To override any of the module's `NCCL_*` / `FI_CXI_*` defaults, export the
variable before the job starts. The image keeps values that are already set.
