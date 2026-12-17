#!/bin/bash
#SBATCH --job-name=PRISM-SCITS-SIF
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=64
#SBATCH --mem=192G
#SBATCH --partition=gpu-h100
#SBATCH --gres=gpu:h100:4
#SBATCH --exclusive
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

# =============================================================================
# The containerised version of the direct batch-script template in
# docs/platforms/running_on_kestrel.md. It runs the same SciTS projector-only
# DDP job, but from the Apptainer image instead of the module + venv.
#
#   mkdir -p logs
#   sbatch -A <allocation> containers/kestrel/run_prism_sif.sbatch
#   sbatch -A <allocation> --nodes=1 containers/kestrel/run_prism_sif.sbatch
#
# Submit from the PRISM repo root. Hydra overrides can be appended:
#   sbatch -A <allocation> containers/kestrel/run_prism_sif.sbatch training.max_steps=100
# =============================================================================
set -euo pipefail

cd "$SLURM_SUBMIT_DIR"
# shellcheck disable=SC1091
source containers/kestrel/prism_apptainer.sh   # sets PRISM_DIR, PRISM_SIF, binds

export HF_HOME="${HF_HOME:-$PRISM_DIR/_local/huggingface}"
export HF_HUB_CACHE="$HF_HOME/hub"
export HUGGINGFACE_HUB_CACHE="$HF_HUB_CACHE"
export PRISM_DATA_ROOT="${PRISM_DATA_ROOT:-$PRISM_DIR/_local/data}"
export USE_MULTI_DATASET=1 DATASET_ROOT="$PRISM_DATA_ROOT" DATASET_GROUPS=scits
export DATASET_CONFIG="${DATASET_CONFIG:-$PRISM_DIR/_local/scits-health.yaml}"
test -r "$DATASET_CONFIG"
export HF_HUB_OFFLINE=1
export HF_HUB_DISABLE_PROGRESS_BARS=1
export WANDB_MODE="${WANDB_MODE:-disabled}"
export USE_NATIVE_DDP=1
export DIST_BACKEND=nccl
export DIST_STRATEGY=ddp
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"

# Head node HOSTNAME, not its hsn0 IP: torchrun only hosts the c10d store on
# the node whose hostname matches the endpoint (see nccl_smoke_sif.sh).
MASTER_ADDR="$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1)"
export MASTER_ADDR
export MASTER_PORT="${MASTER_PORT:-29500}"

# Single-node steps need an explicit VNI request (see nccl_smoke_sif.sh).
net_args=()
[ "$SLURM_NNODES" -eq 1 ] && net_args=(--network=single_node_vni)

nvidia-smi -L
"${PRISM_APPTAINER_EXEC[@]}" python3 -c \
    "import torch, transformers; print('image torch', torch.__version__, 'transformers', transformers.__version__)"

srun --export=ALL --kill-on-bad-exit=1 --ntasks="$SLURM_NNODES" --ntasks-per-node=1 "${net_args[@]}" \
    "${PRISM_APPTAINER_EXEC[@]}" python3 -m torch.distributed.run \
        --nnodes="$SLURM_NNODES" \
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
        exp.id=KESTREL-SCITS-SIF \
        "hydra.run.dir=$PRISM_DIR/outputs/$SLURM_JOB_NAME-$SLURM_JOB_ID" \
        "$@"
