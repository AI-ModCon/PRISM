#!/bin/bash -l
#PBS -N bioreason-eval-drift
#PBS -l select=1
#PBS -l walltime=02:00:00
#PBS -l filesystems=home:flare
#PBS -q capacity
#PBS -k doe
#PBS -j oe
#
# Aurora launcher: perplexity and KL-drift probes (eval_drift_aurora.py), one model per tile. The model named "base"
# (name=base) must be in MODELS: it is started first, evaluates the untouched base model and writes the KL reference
# (kl_ref.pt) that the other processes wait for. Results: ${PRISM_OUTPUT_ROOT}/BIOREASON-EVAL-GENERAL/${RUN_TAG}/drift__<name>.json
#
#   MODELS   space-separated name=checkpoint-dir pairs (include base=base).   RUN_TAG   results directory (required).
#   MODEL    model preset (default prism_olmo3_7b_bioreason).
#   qsub -A <project> -v 'MODELS=base=base m0=<ckpt> b1=<ckpt>',RUN_TAG=drift1 .../submit_eval_drift_aurora.sh

set -eo pipefail
PROJ_DIR="${PROJ_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." 2>/dev/null && pwd)}"
if [ -n "${PBS_O_WORKDIR:-}" ] && [ ! -f "${PROJ_DIR}/src/train.py" ]; then PROJ_DIR="${PBS_O_WORKDIR}"; fi
: "${MODELS:?set MODELS='name=ckpt name2=ckpt2'}"
: "${RUN_TAG:?set RUN_TAG}"
export PRISM_OUTPUT_ROOT="${PRISM_OUTPUT_ROOT:-/lus/flare/projects/<project>/${USER}/output}"
OUT="${PRISM_OUTPUT_ROOT}/BIOREASON-EVAL-GENERAL/${RUN_TAG}"
mkdir -p "${OUT}"
cd "${PROJ_DIR}"

export PRISM_VENV="${PRISM_VENV:-/flare/<project>/${USER}/prism-envs/bioreason-fw2026.1}"
module use /soft/modulefiles
module load frameworks/2026.1.0
module load hdf5
source "${PRISM_VENV}/bin/activate"
export HF_HOME="${HF_HOME:-/flare/<project>/${USER}/cache/model_weights}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
export TMPDIR=/tmp PYTHONUNBUFFERED=1 PYTHONWARNINGS=ignore ZE_FLAT_DEVICE_HIERARCHY=FLAT
export MAX_SEQ_LENGTH="${MAX_SEQ_LENGTH:-4096}"

echo "DRIFT EVAL tag=${RUN_TAG} models: ${MODELS}"
tile=0; pids=(); names=()
# the base model first (it writes the KL reference the others wait for)
MODELS="$(for p in ${MODELS}; do [ "${p#*=}" = "base" ] && echo "$p"; done) $(for p in ${MODELS}; do [ "${p#*=}" != "base" ] && echo "$p"; done)"
for pair in ${MODELS}; do
  name="${pair%%=*}"; ckpt="${pair#*=}"; [ "${ckpt}" = "base" ] && ckpt=""
  [ -z "${ckpt}" ] || [ -e "${ckpt}/model.safetensors" ] || { echo "ERROR: missing ${ckpt}/model.safetensors"; exit 1; }
  ZE_AFFINITY_MASK=$tile python -u applications/bioreason/eval_drift_aurora.py --name "${name}" ${ckpt:+--ckpt "${ckpt}"} \
    $([ -z "${ckpt}" ] && echo --save-kl-ref) --outdir "${OUT}" model="${MODEL:-prism_olmo3_7b_bioreason}" \
    > "${OUT}/${name}.log" 2>&1 &
  pids+=($!); names+=("${name}"); tile=$((tile + 1)); sleep 45
done
rc=0
for i in "${!pids[@]}"; do wait "${pids[$i]}" || { echo "FAILED: ${names[$i]}"; rc=1; }; done
for n in "${names[@]}"; do echo "=== ${n}"; tail -n 3 "${OUT}/${n}.log"; done
exit $rc
