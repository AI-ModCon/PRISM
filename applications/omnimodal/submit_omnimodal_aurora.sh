#!/bin/bash -l
#PBS -N prism-omnimodal-1b
#PBS -l select=1
#PBS -l walltime=01:00:00
#PBS -l filesystems=home:flare
#PBS -q debug
# Allocation/queue are not hardcoded to any reservation: override with
# `qsub -A <project> -q <queue> -l walltime=<HH:MM:SS> ...`.
#PBS -k doe
#PBS -j oe
#
# Aurora XPU PBS job template for 1-node OLMo-1B omnimodal smoke and joint runs.
#
# Usage:
#   # 1-node smoke (debug queue, 1h):
#   qsub -A <project> -v REGIME=smoke,PRESET=joint_6task_tulu3 \
#     applications/omnimodal/submit_omnimodal_aurora.sh
#
#   # Full 1-node LoRA joint run:
#   qsub -A <project> -q prod -l walltime=06:00:00 \
#     -v REGIME=lora,PRESET=joint_6task_tulu3,SEED=42 \
#     applications/omnimodal/submit_omnimodal_aurora.sh
#
#   # Dry-run on a login node (runs offline preflight + writes run_manifest.json):
#   DRY_RUN=1 REGIME=maximal_frozen bash applications/omnimodal/submit_omnimodal_aurora.sh

set -eo pipefail

PROJ_DIR="${PROJ_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." 2>/dev/null && pwd)}"
if [ -n "${PBS_O_WORKDIR:-}" ] && [ ! -f "${PROJ_DIR}/src/train.py" ]; then
  PROJ_DIR="${PBS_O_WORKDIR}"
fi

REGIME="${REGIME:-smoke}"
PRESET="${PRESET:-joint_6task_tulu3}"
SEED="${SEED:-42}"
SCALE="${SCALE:-1b}"
DRY_RUN="${DRY_RUN:-0}"
RUN_TAG="${RUN_TAG:-$(date +%Y%m%d-%H%M%S)}"
NUM_XPUS="${NUM_XPUS:-6}"  # Aurora compute nodes expose 6 XPU devices (0-5)

export PRISM_OUTPUT_ROOT="${PRISM_OUTPUT_ROOT:-/flare/ModCon/${USER}/outputs/omnimodal}"
RUN_DIR="${RUN_DIR:-${PRISM_OUTPUT_ROOT}/${REGIME}-${PRESET}-s${SEED}-${RUN_TAG}}"
MANIFEST_PATH="${RUN_DIR}/run_manifest.json"

export PRISM_ALM_ROOT="${PRISM_ALM_ROOT:-/flare/ModCon/${USER}/data/webdataset/alm-complete}"
export PRISM_ALM_ORB_CACHE="${PRISM_ALM_ORB_CACHE:-/flare/ModCon/${USER}/data/webdataset/alm-orbv3-cache}"
export PRISM_SCITS_ROOT="${PRISM_SCITS_ROOT:-/flare/ModCon/${USER}/data/SciTS-task-split}"
export PRISM_KEGG_ROOT="${PRISM_KEGG_ROOT:-/flare/ModCon/prism-data/dna_local_shards/kegg}"
export PRISM_DREAM_ROOT="${PRISM_DREAM_ROOT:-/flare/ModCon/${USER}/data/dream-promoter-2022}"
export PRISM_TULU3_ROOT="${PRISM_TULU3_ROOT:-/flare/ModCon/${USER}/data/tulu-3-sft-mixture}"
export PRISM_OLMO_SNAPSHOT="${PRISM_OLMO_SNAPSHOT:-/flare/ModCon/${USER}/hub/models--allenai--OLMo-1B-0724-hf/snapshots/d7cbab742d80589e714b1a2d7f838dcd21cbe143}"
export PRISM_CSP_DIR="${PRISM_CSP_DIR:-/flare/ModCon/${USER}/data/alm-edit-csp-2400b987372f50c2d61c3cc88a48cadda4e622b7}"
export PRISM_PYTHON="${PRISM_PYTHON:-/flare/ModCon/${USER}/prism-envs/py3.12-intern-s2-torchtune/bin/python}"

cd "${PROJ_DIR}"
mkdir -p "${RUN_DIR}"

# Preserve the site's MPI launcher: oneAPI setvars can prepend a different mpiexec.
MPIEXEC="${PRISM_MPIEXEC:-$(command -v mpiexec)}"
MPIEXEC_ARGS=()
case "${MPIEXEC}" in
  /opt/cray/pals/*/bin/mpiexec)
    MPIEXEC_ARGS=(--cpu-bind depth --depth "${MPI_CPU_DEPTH:-8}") ;;
esac
if [ -f /opt/aurora/26.26.0/oneapi/setvars.sh ]; then
  # shellcheck disable=SC1091
  source /opt/aurora/26.26.0/oneapi/setvars.sh --force >/dev/null 2>&1
fi
HDF5_LIB="/opt/aurora/26.26.0/spack/unified/1.1.1/install/linux-x86_64/hdf5-1.14.6-55xmx2v/lib"
if [ -d "${HDF5_LIB}" ]; then
  export LD_LIBRARY_PATH="${HDF5_LIB}:${LD_LIBRARY_PATH:-}"
fi

export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export WANDB_MODE="${WANDB_MODE:-offline}"
export WANDB_SILENT=true
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-4}"
export CCL_PROCESS_LAUNCHER="${CCL_PROCESS_LAUNCHER:-none}"
export CCL_ATL_TRANSPORT="${CCL_ATL_TRANSPORT:-ofi}"
# This is a one-node launcher. The framework's oneAPI libfabric exposes tcp;
# Aurora's inherited FI_PROVIDER can instead name providers from another stack.
export FI_PROVIDER="${PRISM_FI_PROVIDER:-tcp}"
export MASTER_ADDR="${MASTER_ADDR:-127.0.0.1}"
export MASTER_PORT="${MASTER_PORT:-$((20000 + RANDOM % 20000))}"
export NUM_XPUS
export PYTHONUNBUFFERED=1
export PRISM_MATTERGEN_PYTHONPATH="${PRISM_MATTERGEN_PYTHONPATH:-}"
export PYTHONPATH="${PROJ_DIR}${PRISM_MATTERGEN_PYTHONPATH:+:${PRISM_MATTERGEN_PYTHONPATH}}:${PYTHONPATH:-}"

# 1. Offline preflight + reproducible run manifest.
CARD_ARGS=()
if [ -n "${PRISM_EXPERIMENT_CARD:-}" ]; then
  CARD_ARGS+=(--experiment-card "${PRISM_EXPERIMENT_CARD}")
fi
"${PRISM_PYTHON}" applications/omnimodal/launch_omnimodal.py \
  --preset "${PRESET}" \
  --regime "${REGIME}" \
  --seed "${SEED}" \
  --scale "${SCALE}" \
  --preflight \
  --backbone-dir "${PRISM_OLMO_SNAPSHOT}" \
  --csp-dir "${PRISM_CSP_DIR}" \
  "${CARD_ARGS[@]}" \
  --write-manifest "${MANIFEST_PATH}"

if [ "${DRY_RUN}" = "1" ]; then
  echo "[DRY_RUN] Preflight passed and manifest written to ${MANIFEST_PATH}"
  exit 0
fi

# 2. Extract resolved Hydra overrides from the manifest and launch distributed training.
mapfile -t HYDRA_OVERRIDES < <("${PRISM_PYTHON}" -c "
import json, sys
for item in json.load(open(sys.argv[1]))['hydra_cli']:
    print(item)
" "${MANIFEST_PATH}")

"${MPIEXEC}" -n "${NUM_XPUS}" --ppn "${NUM_XPUS}" "${MPIEXEC_ARGS[@]}" \
  bash applications/omnimodal/launch_aurora_rank.sh "${PRISM_PYTHON}" src/train.py \
  "hydra.run.dir=${RUN_DIR}" \
  "${HYDRA_OVERRIDES[@]}" \
  "wandb.mode=${WANDB_MODE}" \
  ${EXTRA_HYDRA:-}
