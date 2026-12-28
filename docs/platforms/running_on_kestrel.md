# Running PRISM on Kestrel

This guide covers the NVIDIA H100 CUDA environment and Slurm launch
topologies on Kestrel.

## Verified setup

The following setup was verified on Kestrel NVIDIA H100 nodes (1 GPU, 1 node /
4 GPUs, and 2 nodes / 8 GPUs):

- Kestrel `pytorch/2.11.0` module
- Python 3.12.13
- CUDA 13.2
- PyTorch `2.11.0a0+git70d99e9`
- Transformers 5.2.0
- private venv with `--system-site-packages`
- `USE_NATIVE_DDP=1` and the NCCL backend

1-node / 4-GPU and 2-node / 8-GPU SciTS projector-only DDP runs have been
validated on `gpu-h100` for both OLMo-1B and OLMo-3-7B (100 steps each, BF16).

Official Kestrel guidance uses the GPU login nodes for GPU jobs and the
`gpu-h100` partition. From the GPU login nodes, submit batch jobs with an
allocation and the H100 GRES, for example
`#SBATCH --gres=gpu:h100:4`. See the
[Kestrel documentation](https://natlabrockies.github.io/HPC/Documentation/Systems/Kestrel/)
and the
[official H100 example](https://github.com/NatLabRockies/HPC/blob/master/h100buildrun/quick).

Use `kestrel-gpu.hpc.nlr.gov` for GPU login access, or SSH to `kl5` or
`kl6` for a specific GPU login node. NLR employees with network access can
use `kestrel.hpc.nlr.gov` for CPU login nodes and `kestrel-gpu.hpc.nlr.gov`
for GPU login nodes. External users should follow Kestrel's OTP/VPN and SSH
gateway instructions.

## One-time environment setup

Load the module before creating the venv. The site PyTorch, CUDA libraries,
and TorchVision must remain from the module instead of being replaced by
PyPI wheels.

```bash
cd /path/to/PRISM
module purge
module load pytorch/2.11.0

python -m venv --system-site-packages .venv
source .venv/bin/activate
python -m pip install -c requirements/kestrel.txt \
    -r requirements/kestrel.txt
python -m pip install -e . --no-deps
python -m pip check
```

For the SciTS / Intern-S2 Preview 397B time-series tutorial (which requires
`transformers==5.2.0`), substitute `requirements/kestrel-scits.txt` in the
`pip install` command above.

Load `pytorch/2.11.0` before activating the venv in every shell or job.
Keep `pip check` clean and do not combine this environment with the Aurora
`vLLM` dependency set.

Set cache and data roots explicitly in the login shell or your ignored
`.env` file:

```bash
export PRISM_DIR="$PWD"
export HF_HOME="$PRISM_DIR/_local/huggingface"
export HF_HUB_CACHE="$HF_HOME/hub"
export HUGGINGFACE_HUB_CACHE="$HF_HUB_CACHE"
export PRISM_DATA_ROOT="$PRISM_DIR/_local/data"
```

`/home` has a small quota on Kestrel. If the checkout lives there, point
`HF_HOME` (and `PRISM_DATA_ROOT`) at `/scratch` or project storage instead.
`tools/launch_kestrel.py` keeps an `HF_HOME` exported at submit time and only
falls back to `$PRISM_DIR/_local/huggingface` when it is unset; the Hub cache
is always derived as `$HF_HOME/hub`.

Cache complete snapshots of every backbone you plan to train before offline
training (OLMo-3-7B is only needed for the 7B designs):

```bash
source .venv/bin/activate
python - <<'PY'
from huggingface_hub import snapshot_download
snapshot_download("allenai/OLMo-1B-0724-hf")
snapshot_download("allenai/Olmo-3-1025-7B")
PY
```

The launch wrapper sets `HF_HUB_OFFLINE=1` inside the batch job.

## Slurm launcher

`tools/launch_kestrel.py` generates a Slurm batch script and can submit it
with `sbatch`. It uses:

- one Slurm task per node
- one `torch.distributed.run` coordinator per node
- one local worker per requested GPU (`--gpus-per-node`, 1 or 4)
- `--exclusive` with 64 CPUs / 192G for 4-GPU nodes; 1-GPU jobs share the
  node and request 16 CPUs / 48G
- NCCL for CUDA process-group initialization
- native PRISM DDP via `USE_NATIVE_DDP=1`
- elastic rendezvous at the first allocated node

Start the venv Python directly with `srun --export=ALL`. Do not wrap it
in `bash -lc`: on Kestrel the nested login shell reset the library path,
and PyTorch could not load `libcudart.so.13` even though `nvidia-smi` worked.
For SciTS scaling, set `PRISM_DATA_ROOT` to the shared parent of
`SciTS-forecast`, then create the launcher's default dataset configuration:

~~~bash
mkdir -p "$PRISM_DIR/_local"
cat > "$PRISM_DIR/_local/scits-health.yaml" <<'YAML'
groups:
  scits:
    datasets:
      scits_ts:
        path: SciTS-forecast
        weight: 1.0
YAML
export DATASET_CONFIG="$PRISM_DIR/_local/scits-health.yaml"
~~~

Use at least eight training shards so both topologies partition by shard
rather than switching to sample-level striding at eight ranks.

Generate and inspect a dry run:

```bash
python tools/launch_kestrel.py \
    --file experiments/LLM_timeseries_scaling.yaml \
    --id KESTREL-SCITS-1N4G \
    --design PRISM-OLMO-1B-SCITS-SCALE \
    --nodes 1 \
    --gpus-per-node 4 \
    --partition gpu-h100 \
    --account <allocation> \
    --time 01:00:00 \
    --dry-run
```

Submit the 1-node / 4-GPU topology:

```bash
python tools/launch_kestrel.py \
    --file experiments/LLM_timeseries_scaling.yaml \
    --id KESTREL-SCITS-1N4G \
    --design PRISM-OLMO-1B-INTERN-S2-397B-SMOKE \
    --nodes 1 \
    --gpus-per-node 4 \
    --partition gpu-h100 \
    --account <allocation> \
    --time 01:00:00 \
    --submit
```

Submit the 2-node / 8-GPU topology:

```bash
python tools/launch_kestrel.py \
    --file experiments/LLM_timeseries_scaling.yaml \
    --id KESTREL-SCITS-2N8G \
    --design PRISM-OLMO-1B-INTERN-S2-397B-SMOKE \
    --nodes 2 \
    --gpus-per-node 4 \
    --partition gpu-h100 \
    --account <allocation> \
    --time 01:00:00 \
    --submit
```

Without `--submit`, the launcher prints the generated script path and does
not enqueue work. There is no default allocation: pass `--account` or
export `SLURM_ACCOUNT`. When set, the account is written into the script as
`#SBATCH --account=...`, and `--submit` refuses to run without one.
`--time` defaults to the design's `resources.walltime` (else `01:00:00`); an
explicit `--time` always wins. Arguments that are neither launcher flags nor
Hydra `key=value` overrides are rejected rather than ignored.
The `--partition` and `--account` values are site-specific and may differ
for the allocation being used.

Additional Hydra overrides can be appended. For example:

```bash
python tools/launch_kestrel.py \
    --file experiments/LLM_timeseries_scaling.yaml \
    --id KESTREL-SCITS-1N4G \
    --design PRISM-OLMO-1B-INTERN-S2-397B-SMOKE \
    --nodes 1 --gpus-per-node 4 --partition gpu-h100 \
    --account <allocation> --submit \
    training.device=cuda training.max_steps=50 \
    training.batch_size=2 training.gradient_accumulation_steps=1
```

## Direct batch-script template

Use this template when a generated launcher script is not suitable. It
explicitly requests 4 GPUs on every node and starts 4 torch-run workers per
node.

```bash
cat > run_prism_kestrel.sh <<'EOF'
#!/bin/bash
#SBATCH --job-name=PRISM-SCITS
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=64
#SBATCH --mem=192G
#SBATCH --partition=gpu-h100
#SBATCH --gres=gpu:h100:4
#SBATCH --exclusive
#SBATCH --account=<allocation>
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

set -euo pipefail

module load pytorch/2.11.0
source "$PWD/.venv/bin/activate"

export HF_HOME="$PWD/_local/huggingface"
export HF_HUB_CACHE="$HF_HOME/hub"
export HUGGINGFACE_HUB_CACHE="$HF_HUB_CACHE"
export PRISM_DATA_ROOT="$PWD/_local/data"
export USE_MULTI_DATASET=1 DATASET_ROOT="$PRISM_DATA_ROOT" DATASET_GROUPS=scits
export DATASET_CONFIG="${DATASET_CONFIG:-$PWD/_local/scits-health.yaml}"
test -r "$DATASET_CONFIG"
export HF_HUB_OFFLINE=1
export USE_NATIVE_DDP=1
export DIST_BACKEND=nccl
export DIST_STRATEGY=ddp

MASTER_ADDR=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1)
export MASTER_ADDR
export MASTER_PORT=${MASTER_PORT:-29500}

srun --export=ALL --kill-on-bad-exit=1 --ntasks-per-node=1 \
  "$PWD/.venv/bin/python" -m torch.distributed.run \
    --nnodes=$SLURM_NNODES \
    --nproc-per-node=4 \
    --rdzv-backend=c10d \
    --rdzv-endpoint="$MASTER_ADDR:$MASTER_PORT" \
    --rdzv-id="$SLURM_JOB_ID" \
    -m src.train \
    model=prism_olmo1b_intern_s2_397b_ts_forecast \
    training=projector_only \
    training.device=cuda \
    training.batch_size=2 \
    training.gradient_accumulation_steps=1 \
    training.max_steps=50 \
    exp.id=KESTREL-SCITS
EOF

mkdir -p logs
sbatch run_prism_kestrel.sh
```

For a 1-node / 4-GPU job, change `#SBATCH --nodes=2` to
`#SBATCH --nodes=1`.

## SciTS data

For the small health-check subset, convert and configure the data as described
in [the time-series tutorial](../tutorials/timeseries/environment.md). The
health-check subset is 64 real forecast examples, not a full-corpus benchmark.

For distributed WebDataset runs, keep the data visible to all nodes and set
`PRISM_DATA_ROOT` to that shared location. The launcher defaults to
`$PWD/_local/data`; use an absolute shared path for 2-node jobs.

```bash
export PRISM_DATA_ROOT=/shared/project/prism/data
```

Do not assume that `_local/` on a login node is shared or that it will be
visible under the same path on compute nodes.

For larger datasets, `tools/launch_kestrel.py` also supports node-local
WebDataset shard staging before `torchrun` (mirroring `tools/launch_aurora_web.py`):

- Single dataset: `--webdataset-dir /path/to/dataset --webdataset-modality time_series`
  stages shards round-robin per node via `scripts/stage_shards.py` and exports
  `WEBDATASET_LOCAL_PATH`.
- Dataset groups: `--stage-dataset-groups-local` (with `--dataset-groups`,
  `--dataset-config`, `--dataset-root`, and optional
  `--stage-shards-per-dataset-per-node`) stages a per-node mirror via
  `scripts/stage_dataset_groups.py` and sets `WEBDATASET_PARTITION_BY=local`.
  Shard caps apply during staging; configured dataset proportions apply once
  during training to each node's staged shards. Staging may therefore copy
  shards that training does not use. Without `--dataset-config`, the launcher
  uses `$DATASET_CONFIG` if set, otherwise `_local/scits-health.yaml` for
  `scits` or `src/conf/data/daos_datasets.yaml` for other groups.
- By default, shards stage to `${TMPDIR:-/tmp}/webdataset-$SLURM_JOB_ID`.
  `--local-shards-dir DIR` changes the parent only: shards go to
  `DIR/webdataset-$SLURM_JOB_ID`, and group staging clears only that
  job-specific directory, never `DIR` itself.

## Monitoring

```bash
squeue -u "$USER"
scontrol show job <job-id>
sacct -j <job-id> --format=JobID,JobName,State,Elapsed,NNodes,ExitCode
tail -f logs/PRISM-SCITS-<job-id>.out
```

The launcher writes rank-aware output in `logs/<design>/<job-name>-<job-id>.out`
and errors in the matching `.err` file.

## Scaling results

For measured 1-node (4 H100) to 2-node (8 H100) SciTS throughput, timing
breakdowns, and Kestrel bring-up findings, see
[kestrel_scaling_study.md](../results/kestrel_scaling_study.md).

## Distributed caveats

- 1 node / 4 GPUs: 4 ranks, 4 NVIDIA H100 processes.
- 2 nodes / 8 GPUs: 8 ranks, 4 processes per node.
- Effective global batch size is
  `training.batch_size * training.gradient_accumulation_steps * world_size`.
- Do not set both `CUDA_VISIBLE_DEVICES` and `torchrun` rank affinity manually;
  let torchrun assign local rank 0–3 on each node.
- Kestrel compute nodes export `ZE_AFFINITY_MASK=0` in the Slurm prolog even
  though they are NVIDIA CUDA nodes; PRISM's `_resolve_ddp_device_id` ignores
  `ZE_AFFINITY_MASK` on non-XPU devices so DDP uses `local_rank`.
- The NCCL backend is for CUDA. CPU debugging may use `DIST_BACKEND=gloo`.
- Multi-node networking and Slurm account/partition names must be checked with
  the local Kestrel administrator or allocation documentation before the first
  production run.
