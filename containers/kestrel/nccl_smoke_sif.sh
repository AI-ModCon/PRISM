#!/bin/bash
#SBATCH --job-name=prism-sif-nccl-smoke
#SBATCH --partition=gpu-h100
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:h100:4
#SBATCH --exclusive
#SBATCH --time=00:15:00
#SBATCH --output=logs/%x-%j.out

# =============================================================================
# Check that the PRISM image reaches the Slingshot fabric before running a long
# training job. Uses the same launch path as training: one srun task per node,
# one torchrun per task, four workers per node, c10d rendezvous on the head
# node's hostname.
#
#   sbatch -A <allocation> containers/kestrel/nccl_smoke_sif.sh       # batch
#   salloc -A <allocation> -p gpu-h100 -N 2 --gres=gpu:h100:4 --exclusive -t 30
#   bash containers/kestrel/nccl_smoke_sif.sh                          # interactive
#
# Look for these in the output:
#   NET/OFI Initializing aws-ofi-nccl ...      plugin loaded from /nopt
#   NET/OFI Selected provider is cxi           Slingshot, not TCP
#   all_reduce=... OK                          on every rank
#   busbw ... GB/s                             tens of GB/s across 2 nodes
# "Using network Socket" means the fabric is NOT in use; recheck the binds.
# =============================================================================
set -euo pipefail

if [ -z "${SLURM_JOB_ID:-}" ]; then
    echo "ERROR: run inside a Slurm allocation (sbatch or salloc)." >&2
    exit 1
fi

cd "${SLURM_SUBMIT_DIR:-$PWD}"
# shellcheck disable=SC1091
source containers/kestrel/prism_apptainer.sh

nodes=($(scontrol show hostnames "$SLURM_JOB_NODELIST"))
nnodes=${#nodes[@]}
gpus_per_node="${GPUS_PER_NODE:-4}"

# Rendezvous on the head node's HOSTNAME, not its hsn0 IP. torchrun decides
# which agent hosts the c10d store by matching the endpoint against the local
# hostname and its resolved addresses. hsn0 is a secondary NIC, so its IP never
# matches, no node hosts the store, and every agent times out connecting
# (job 20360570). The store only carries rendezvous metadata. NCCL's data path
# still goes over Slingshot through aws-ofi-nccl.
export MASTER_ADDR="${MASTER_ADDR:-${nodes[0]}}"
export MASTER_PORT="${MASTER_PORT:-29500}"

# A single-node step gets no Slingshot VNI unless it asks for one, and without
# one aws-ofi-nccl fails at init ("Couldn't create domain"). Steps spanning 2+
# nodes get a VNI automatically.
net_args=()
[ "$nnodes" -eq 1 ] && net_args=(--network=single_node_vni)

export NCCL_DEBUG="${NCCL_DEBUG:-INFO}"
export NCCL_DEBUG_SUBSYS="${NCCL_DEBUG_SUBSYS:-INIT,NET}"

echo "=== nodes: ${nodes[*]}  ($nnodes x $gpus_per_node GPUs)"
echo "=== MASTER_ADDR: $MASTER_ADDR:$MASTER_PORT"
echo

srun --overlap --export=ALL --kill-on-bad-exit=1 \
     --nodes="$nnodes" --ntasks="$nnodes" --ntasks-per-node=1 "${net_args[@]}" \
    "${PRISM_APPTAINER_EXEC[@]}" python3 -m torch.distributed.run \
        --nnodes="$nnodes" \
        --nproc-per-node="$gpus_per_node" \
        --rdzv-backend=c10d \
        --rdzv-endpoint="$MASTER_ADDR:$MASTER_PORT" \
        --rdzv-id="smoke-$SLURM_JOB_ID" \
        "$PRISM_DIR/containers/kestrel/nccl_smoke.py"
