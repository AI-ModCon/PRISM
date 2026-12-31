#!/bin/bash -l
#PBS -l select=1
#PBS -l filesystems=home:flare
#PBS -j oe
set -eo pipefail

: "${RUN_DIR:?RUN_DIR must identify the completed training run}"
: "${PAIR:?PAIR must identify the modality pair}"
PROJ_DIR="${PBS_O_WORKDIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
cd "$PROJ_DIR"
source /opt/aurora/26.26.0/oneapi/setvars.sh --force >/dev/null 2>&1
HDF5_LIB=/opt/aurora/26.26.0/spack/unified/1.1.1/install/linux-x86_64/hdf5-1.14.6-55xmx2v/lib
export LD_LIBRARY_PATH="$HDF5_LIB:${LD_LIBRARY_PATH:-}"
export HF_HOME="${HF_HOME:-/flare/ModCon/${USER}}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 ZE_AFFINITY_MASK=0
export PYTHONPATH="$PROJ_DIR${PRISM_MATTERGEN_PYTHONPATH:+:$PRISM_MATTERGEN_PYTHONPATH}:${PYTHONPATH:-}"
PYTHON="${PRISM_PYTHON:-/flare/ModCon/${USER}/prism-envs/py3.12-intern-s2-torchtune/bin/python}"
ARGS=()
if [ "$PAIR" = crystal ] || [ "$PAIR" = single_alm_edit ]; then
  ARGS+=(--scorer-python "${PRISM_ALM_SCORER_PYTHON:-/flare/ModCon/${USER}/prism-envs/alm-bench-scorer/bin/python}")
  ARGS+=(--potential "${PRISM_MATTERSIM_POTENTIAL:-/flare/ModCon/${USER}/data/mattersim-v1.0.0-1M.pth}")
fi
exec "$PYTHON" -u -m applications.omnimodal.eval_pair --pair "$PAIR" --run-dir "$RUN_DIR" "${ARGS[@]}"
