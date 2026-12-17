#!/usr/bin/env bash
# =============================================================================
# Runtime environment for the PRISM Kestrel image. Source it; do not execute it.
#
#   source containers/kestrel/prism_apptainer.sh
#   prism_exec python3 -c 'import torch; print(torch.__version__)'
#   srun ... "${PRISM_APPTAINER_EXEC[@]}" python3 -m torch.distributed.run ...
#
# This replaces the two lines of the venv workflow:
#       module load pytorch/<version>
#       source .venv/bin/activate
#
# Most of what follows gives the container the host's Slingshot fabric. With the
# wrong binds, NCCL quietly drops to NCCL_NET=Socket: jobs still run, just much
# slower across nodes. Check the first run of a new image with NCCL_DEBUG=INFO.
#
# Knobs (set before sourcing):
#   PRISM_SIF            image path      [/scratch/$USER/images/prism_kestrel_pt2.13.0.sif]
#   PRISM_DIR            PRISM checkout  [the repo containing this file]
#   PRISM_GDRCOPY        1 = bind host libgdrapi for GPUDirect RDMA  [1]
#   PRISM_EXTRA_BIND     extra binds, appended last (can overlay image files)
#   PRISM_SIF_CACHE      JIT cache root  [/scratch/$USER/.cache_prism_sif]
# =============================================================================

_prism_ct_dir="$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")" >/dev/null 2>&1 && pwd)"
export PRISM_DIR="${PRISM_DIR:-$(cd "$_prism_ct_dir/../.." && pwd)}"
export PRISM_SIF="${PRISM_SIF:-/scratch/$USER/images/prism_kestrel_pt2.13.0.sif}"
unset _prism_ct_dir

if [ ! -f "$PRISM_SIF" ]; then
    echo "prism_apptainer.sh: image not found: $PRISM_SIF" >&2
    echo "  build it: sbatch -A <allocation> containers/kestrel/build_prism_sif.slurm" >&2
fi

module -q load apptainer 2>/dev/null || true

# -----------------------------------------------------------------------------
# Binds
# -----------------------------------------------------------------------------
#   /nopt         CUDA, GCC 14, cuDNN, Cray MPICH, the Slingshot NCCL build and
#                 aws-ofi-nccl, shs-libfabric, Slurm. The image's torch has these
#                 exact paths in its RPATH.
#   libcxi.so.1   userspace half of the Slingshot driver, version-coupled to it.
#                 Bind the single file, never host /usr/lib64: LD_LIBRARY_PATH
#                 is searched before /usr/lib64, so a whole-directory bind
#                 shadows the image's own libraries.
#   /kfs2,/kfs3   Lustre. The image recreates the /scratch and /projects
#                 symlinks, so those paths resolve the same inside.
#   /dev/cxi*     bound automatically by the site config ("mount dev = yes").
export APPTAINER_BIND="/nopt,/usr/lib64/libcxi.so.1:/opt/hostlibs/libcxi.so.1,/kfs2,/kfs3"

# GPUDirect RDMA. Without libgdrapi, libfabric's gdrcopy init fails and
# aws-ofi-nccl turns GDR off ("disabling GDR"). The host has the library. Binding
# it into /opt/hostlibs, which is on the image's LD_LIBRARY_PATH, lets libfabric
# load it. In the vLLM work on these nodes this was worth 1.3-1.6x wherever an
# all_reduce crosses the fabric, and it was never slower.
export PRISM_GDRCOPY="${PRISM_GDRCOPY:-1}"
if [ "$PRISM_GDRCOPY" = "1" ]; then
    _gdrapi="$(readlink -f /usr/lib64/libgdrapi.so 2>/dev/null || true)"
    if [ -n "$_gdrapi" ] && [ -f "$_gdrapi" ]; then
        APPTAINER_BIND="$APPTAINER_BIND,$_gdrapi:/opt/hostlibs/libgdrapi.so,$_gdrapi:/opt/hostlibs/libgdrapi.so.2"
    else
        echo "prism_apptainer.sh: host libgdrapi.so missing; GDR stays off" >&2
        PRISM_GDRCOPY=0
    fi
    unset _gdrapi
fi

if [ -n "${PRISM_EXTRA_BIND:-}" ]; then
    APPTAINER_BIND="$APPTAINER_BIND,$PRISM_EXTRA_BIND"
fi

# --nv injects the host driver. Always on: Cray MPICH is CUDA-aware, so even
# `import torch` on a CPU-only path needs libcuda.so.1.
export APPTAINER_NV=1

# -----------------------------------------------------------------------------
# Environment passed into the container
# -----------------------------------------------------------------------------
# Apptainer passes the host environment through, so SLURM_*, SLINGSHOT_* (the
# job's VNI and CXI auth), MASTER_ADDR, HF_* and PRISM's own variables reach the
# ranks as-is. Two exceptions are handled below.
#
# 1. PYTHONPATH, PYTHONHOME, VIRTUAL_ENV and LD_LIBRARY_PATH from a loaded
#    pytorch module or an activated venv would mix the host's packages with the
#    image's. prism_exec and PRISM_APPTAINER_EXEC strip them. PRISM itself is
#    imported from the bind-mounted checkout, not installed in the image.
export APPTAINERENV_PYTHONPATH="$PRISM_DIR"

# 2. Hub kernels off by default. transformers >= 5.3 defaults to
#    use_kernels=True unless USE_HUB_KERNELS says otherwise, and then fetches
#    kernels from the Hugging Face Hub when the model is loaded or switched to
#    train(). Compute nodes have no outbound network. Locally installed kernel
#    packages (e.g. the mamba-kernels extra) are used either way.
export APPTAINERENV_USE_HUB_KERNELS="${USE_HUB_KERNELS:-NO}"

# 3. JIT caches: Triton and Inductor key on neither the Python nor the torch
#    build. Keep the container's caches apart from any module venv's caches.
#    Same lesson as FlashInfer in the vLLM container.
export PRISM_SIF_CACHE="${PRISM_SIF_CACHE:-/scratch/$USER/.cache_prism_sif}"
export APPTAINERENV_TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-$PRISM_SIF_CACHE/triton}"
export APPTAINERENV_TORCHINDUCTOR_CACHE_DIR="${TORCHINDUCTOR_CACHE_DIR:-$PRISM_SIF_CACHE/inductor/${SLURM_JOB_ID:-nojob}}"
mkdir -p "$APPTAINERENV_TRITON_CACHE_DIR" "$APPTAINERENV_TORCHINDUCTOR_CACHE_DIR" 2>/dev/null || true

# Command prefix for srun lines. `env -u` runs on the host before apptainer
# starts, so the variables in (1) never enter the container.
PRISM_APPTAINER_EXEC=(env -u PYTHONPATH -u PYTHONHOME -u VIRTUAL_ENV -u LD_LIBRARY_PATH
                      apptainer exec "$PRISM_SIF")

# Interactive use: runs in the current directory, normally the PRISM root.
prism_exec() { "${PRISM_APPTAINER_EXEC[@]}" "$@"; }

# Slingshot (hsn0) address of this node, for services that clients reach over
# the fabric (for example a Ray head or an HTTP server). Do NOT use it as the
# torchrun c10d rendezvous endpoint. torchrun only hosts the store on a node
# whose hostname matches the endpoint, and an hsn0 IP never does. Use the head
# node's hostname there.
prism_node_ip() {
    ip -4 addr show hsn0 2>/dev/null | awk '/inet / {print $2}' | cut -d/ -f1 | head -n 1
}

# prism_exec is not exported: it reads a bash array, and arrays cannot be
# exported. srun lines use "${PRISM_APPTAINER_EXEC[@]}" directly.
export -f prism_node_ip 2>/dev/null || true

echo "prism_apptainer.sh: image = $PRISM_SIF"
echo "prism_apptainer.sh: binds = $APPTAINER_BIND"
echo "prism_apptainer.sh: repo  = $PRISM_DIR (PYTHONPATH inside)"
