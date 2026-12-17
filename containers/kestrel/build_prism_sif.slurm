#!/bin/bash
#SBATCH --job-name=build-prism-sif
#SBATCH --partition=gpu-h100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --gres=gpu:h100:1
#SBATCH --time=02:00:00
#SBATCH --output=logs/build-prism-sif-%j.out

# =============================================================================
# Build the PRISM Kestrel image from the pytorch/<version> module.
#
#   mkdir -p logs
#   sbatch -A <allocation> containers/kestrel/build_prism_sif.slurm
#
# Submit from the repository root. Knobs (export before sbatch):
#   PYTORCH_MODULE_VERSION  module to snapshot           [2.13.0]
#   PRISM_REQUIREMENTS      file under requirements/     [kestrel.txt]
#                           (kestrel-scits.txt for the SciTS tutorial)
#   PRISM_SIF               output image                 [/scratch/$USER/images/prism_kestrel_pt<ver>.sif]
#   PRISM_EXTRAS            space-separated add-ons from containers/kestrel/extras/
#                           (e.g. "mamba-kernels" for NemotronH/Mamba-2 backbones,
#                           pytorch/2.11.0 only)                      [none]
#
# It also runs from an interactive shell on a GPU compute node:
#   bash containers/kestrel/build_prism_sif.slurm
#
# No PyTorch compile happens here, so this takes minutes, not hours: the module
# prefix is copied and PRISM's pip dependencies are installed on top. A GPU is
# requested only so the post-build checks can run with --nv.
# =============================================================================
set -euo pipefail

PYTORCH_MODULE_VERSION="${PYTORCH_MODULE_VERSION:-2.13.0}"
PRISM_REQUIREMENTS="${PRISM_REQUIREMENTS:-kestrel.txt}"
PRISM_SIF="${PRISM_SIF:-/scratch/$USER/images/prism_kestrel_pt${PYTORCH_MODULE_VERSION}.sif}"

PRISM_DIR="${SLURM_SUBMIT_DIR:-$PWD}"
DEF="$PRISM_DIR/containers/kestrel/prism_kestrel.def"
REQ="$PRISM_DIR/requirements/$PRISM_REQUIREMENTS"
for f in "$DEF" "$REQ"; do
    [ -f "$f" ] || { echo "ERROR: $f not found (run from the PRISM repo root)" >&2; exit 1; }
done

module load apptainer

# Apptainer unpacks layers and runs mksquashfs here. Use the node-local disk;
# doing it on Lustre is slow and hard on the filesystem.
JOBTAG="${SLURM_JOB_ID:-$$}"
export APPTAINER_TMPDIR="${TMPDIR:-/tmp}/apptainer_tmp_$USER.$JOBTAG"
export APPTAINER_CACHEDIR="${TMPDIR:-/tmp}/apptainer_cache_$USER.$JOBTAG"
STAGE="${TMPDIR:-/tmp}/prism_sif_stage_$USER.$JOBTAG"
mkdir -p "$APPTAINER_TMPDIR" "$APPTAINER_CACHEDIR" "$STAGE/_build" "$(dirname "$PRISM_SIF")"
trap 'rm -rf "$APPTAINER_TMPDIR" "$APPTAINER_CACHEDIR" "$STAGE"' EXIT

# -----------------------------------------------------------------------------
# 1. Capture the module's environment. The image's %environment sources this
#    file, so the container sees the same library paths and Slingshot NCCL/FI
#    settings as `module load pytorch/<version>`, without Lmod inside the image.
# -----------------------------------------------------------------------------
ENV_OUT="$STAGE/_build/kestrel-module.env"
(
    set +u
    module purge >/dev/null 2>&1 || true
    # cudnn and libxml2 (dependencies of pytorch/2.13.0) resolve through
    # Core/26.05, which purge drops, so load the 26.05 stack explicitly.
    module -q load Core/26.05 application/26.05 "pytorch/$PYTORCH_MODULE_VERSION"
    if [ -z "${PYTORCH_HOME:-}" ]; then
        echo "ERROR: module load pytorch/$PYTORCH_MODULE_VERSION did not set PYTORCH_HOME" >&2
        exit 1
    fi

    # Keep only the /nopt entries, minus the module's own bin: inside the image
    # that is /opt/pytorch/bin.
    nopt_only() {
        tr ':' '\n' | grep -E '^/nopt/' | grep -vxF "$PYTORCH_HOME/bin" | paste -sd: -
    }
    q() { printf '%q' "$1"; }

    {
        echo "# Captured by build_prism_sif.slurm on $(hostname -s) $(date -Is)"
        echo "# from: module load Core/26.05 application/26.05 pytorch/$PYTORCH_MODULE_VERSION"
        echo "export KESTREL_PYTORCH_HOME=$(q "$PYTORCH_HOME")"
        echo "export PYTORCH_VERSION=$(q "$PYTORCH_VERSION")"
        echo "export KESTREL_LD_LIBRARY_PATH=$(q "$(printf '%s' "$LD_LIBRARY_PATH" | nopt_only)")"
        echo "export KESTREL_MODULE_PATH=$(q "$(printf '%s' "$PATH" | nopt_only)")"
        # Install locations: always taken from the module.
        for v in $(compgen -e | grep -E '^(NREL_|CUDA_HOME$|CUDA_PATH$|CUDAPATH$|CUDA_VERSION$|NCCL_HOME$|MPICH_DIR$|MPI_HOME$|CPATH$|LIBRARY_PATH$|PKG_CONFIG_PATH$)' | sort); do
            echo "export $v=$(q "${!v}")"
        done
        # Fabric tuning: module values are defaults; a value already set by the
        # caller (for example NCCL_DEBUG=INFO, or the FI_CXI_* site settings for
        # GDR) wins.
        for v in $(compgen -e | grep -E '^(NCCL_|FI_|MPICH_)' | grep -vE '^(NCCL_HOME|MPICH_DIR)$' | sort); do
            echo "export $v=\"\${$v:-$(printf '%s' "${!v}" | sed 's/["\\$`]/\\&/g')}\""
        done
    } > "$ENV_OUT"
)
echo "=== captured module environment ($ENV_OUT) ==="
cat "$ENV_OUT"
echo

# requirements/kestrel*.txt pin torch/torchvision/torchaudio to the 2.11 module.
# Drop those lines; the def pins each site package to its exact installed
# version instead.
grep -vE '^[[:space:]]*(torch|torchvision|torchaudio)[[:space:]]*([=<>!~].*)?$' "$REQ" \
    > "$STAGE/_build/requirements.txt"

mkdir -p "$STAGE/_build/extras"
: > "$STAGE/_build/extras/.keep"   # %files needs the directory even when empty
for extra in ${PRISM_EXTRAS:-}; do
    src="$PRISM_DIR/containers/kestrel/extras/$extra.sh"
    [ -f "$src" ] || { echo "ERROR: unknown extra '$extra' ($src)" >&2; exit 1; }
    cp "$src" "$STAGE/_build/extras/"
done

echo "=== build host: $(hostname)  cpus: $(nproc) ==="
echo "def:          $DEF"
echo "module:       pytorch/$PYTORCH_MODULE_VERSION"
echo "requirements: requirements/$PRISM_REQUIREMENTS"
echo "extras:       ${PRISM_EXTRAS:-<none>}"
echo "sif:          $PRISM_SIF"
echo

# Both binds are required. /nopt holds the module prefix being copied and the
# libraries torch links against. libcxi.so.1 exists only on the host (HPE's
# cray-libcxi rpm), and `import torch` -> libmpi -> libcxi needs it.
cd "$STAGE"
time apptainer build --notest --force \
    --bind /nopt,/usr/lib64/libcxi.so.1:/opt/hostlibs/libcxi.so.1 \
    --build-arg "PYTORCH_MODULE_VERSION=$PYTORCH_MODULE_VERSION" \
    --build-arg "PRISM_REQUIREMENTS=$PRISM_REQUIREMENTS" \
    "$PRISM_SIF" "$DEF"
cd "$PRISM_DIR"

echo
echo "=== built: $PRISM_SIF ($(du -h "$PRISM_SIF" | cut -f1)) ==="
echo

# -----------------------------------------------------------------------------
# 2. Checks. Non-fatal: the image is written either way, but read the output.
# -----------------------------------------------------------------------------
RUN_BIND=/nopt,/usr/lib64/libcxi.so.1:/opt/hostlibs/libcxi.so.1,/kfs2,/kfs3
echo "=== apptainer test ==="
apptainer test --nv --bind "$RUN_BIND" "$PRISM_SIF" \
    || echo "WARNING: %test reported failures (see above)"

echo
echo "=== GPU check ==="
( cd / && apptainer exec --nv --bind "$RUN_BIND" "$PRISM_SIF" python3 -c "
import torch
print('cuda available:', torch.cuda.is_available())
print('device count  :', torch.cuda.device_count())
if torch.cuda.is_available():
    print('device 0      :', torch.cuda.get_device_name(0))
    x = torch.randn(1024, 1024, device='cuda', dtype=torch.bfloat16)
    print('bf16 matmul ok:', bool(torch.isfinite(x @ x).all()))
" ) || echo "WARNING: GPU check failed"

echo
echo "Next: in a 2-node allocation, run containers/kestrel/nccl_smoke_sif.sh and"
echo "      confirm 'NET/OFI Selected provider is cxi' and the expected sum."
