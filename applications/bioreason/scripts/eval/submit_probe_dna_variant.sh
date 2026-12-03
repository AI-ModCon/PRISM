#!/bin/bash -l
#PBS -N probe-dna-variant
#PBS -l select=1
#PBS -l walltime=00:45:00
#PBS -l filesystems=home:flare
#PBS -q capacity
# Allocation is not hardcoded: submit with `qsub -A <project> ...`.
#PBS -k doe
#PBS -j oe
#
# Aurora XPU launcher: encoder/projector probe (sequence content + variant location).
#   CKPT   checkpoint dir with the projector (or "none" for a random projector)
#   SPLIT  test (default) | val | train
#   LIMIT  examples encoded (default 60); FIT of them fit the linear 6-mer probes (default 40)
set -eo pipefail
PROJ_DIR="${PROJ_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." 2>/dev/null && pwd)}"
if [ -n "${PBS_O_WORKDIR:-}" ] && [ ! -f "${PROJ_DIR}/src/train.py" ]; then PROJ_DIR="${PBS_O_WORKDIR}"; fi
RUN_TAG="${RUN_TAG:-$(date +%Y%m%d-%H%M%S)}"
SPLIT="${SPLIT:-test}"
export PRISM_DATA_ROOT="${PRISM_DATA_ROOT:-/lus/flare/projects/<project>/${USER}/cache}"
export PRISM_OUTPUT_ROOT="${PRISM_OUTPUT_ROOT:-/lus/flare/projects/<project>/${USER}/output}"
OUTPUT="${OUTPUT:-${PRISM_OUTPUT_ROOT}/BIOREASON-PROBE-KEGG/${RUN_TAG}/probe_${SPLIT}.json}"
mkdir -p "$(dirname "${OUTPUT}")"
cd "${PROJ_DIR}"
export PRISM_VENV="${PRISM_VENV:-/flare/<project>/${USER}/prism-envs/bioreason-fw2026.1}"
module use /soft/modulefiles
module load frameworks/2026.1.0
module load hdf5
source "${PRISM_VENV}/bin/activate"
export HF_HOME="${HF_HOME:-/flare/<project>/${USER}/cache/model_weights}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
export PYTHONUNBUFFERED=1 PYTHONWARNINGS=ignore ZE_FLAT_DEVICE_HIERARCHY=FLAT ZE_AFFINITY_MASK=0
python -u applications/bioreason/probe_dna_variant.py \
  --ckpt "${CKPT:-none}" --data "${PRISM_DATA_ROOT}/dna_local_shards_${SPLIT}/kegg" \
  --output "${OUTPUT}" --limit "${LIMIT:-60}" --fit "${FIT:-40}"
