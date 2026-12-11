#!/bin/bash -l
#PBS -N bioreason-eval-general
#PBS -l select=1
#PBS -l walltime=02:00:00
#PBS -l filesystems=home:flare
#PBS -q capacity
#PBS -k doe
#PBS -j oe
#
# Aurora launcher: general-ability benchmarks (HellaSwag, MMLU-Pro biology, optionally OpenBookQA) for retained-ability
# measurement. One process per tile, one model per process. See eval_general_aurora.py and
# helpers/retained_ability_report.py.
#
#   MODELS   space-separated name=checkpoint-dir pairs; "name=base" (or "name=") evaluates the untouched base model.
#   RUN_TAG  results directory under ${PRISM_OUTPUT_ROOT}/BIOREASON-EVAL-GENERAL/ (required).
#   TASKS    comma list (default hellaswag,mmlu_pro_bio); LIMIT_HS HellaSwag subset size (default 2000, 0 = all).
#   MODEL    model preset (default prism_olmo3_7b_bioreason).
#
#   qsub -A <project> -v 'MODELS=base=base m0=<ckpt> b1=<ckpt>',RUN_TAG=baseline1 .../submit_eval_general_aurora.sh

set -eo pipefail
PROJ_DIR="${PROJ_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." 2>/dev/null && pwd)}"
if [ -n "${PBS_O_WORKDIR:-}" ] && [ ! -f "${PROJ_DIR}/src/train.py" ]; then PROJ_DIR="${PBS_O_WORKDIR}"; fi
: "${MODELS:?set MODELS='name=ckpt name2=ckpt2'}"
: "${RUN_TAG:?set RUN_TAG}"
export PRISM_OUTPUT_ROOT="${PRISM_OUTPUT_ROOT:-/lus/flare/projects/<project>/${USER}/output}"
OUT="${PRISM_OUTPUT_ROOT}/BIOREASON-EVAL-GENERAL/${RUN_TAG}"
TASKS="${TASKS:-hellaswag,mmlu_pro_bio}"
LIMIT_HS="${LIMIT_HS:-2000}"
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

echo "GENERAL EVAL tag=${RUN_TAG} tasks=${TASKS} hellaswag_n=${LIMIT_HS} models: ${MODELS}"
tile=0; pids=(); names=()
for pair in ${MODELS}; do
  name="${pair%%=*}"; ckpt="${pair#*=}"; [ "${ckpt}" = "base" ] && ckpt=""
  [ -z "${ckpt}" ] || [ -e "${ckpt}/model.safetensors" ] || { echo "ERROR: missing ${ckpt}/model.safetensors"; exit 1; }
  ZE_AFFINITY_MASK=$tile python -u applications/bioreason/eval_general_aurora.py --name "${name}" ${ckpt:+--ckpt "${ckpt}"} \
    --tasks "${TASKS}" --limit-hellaswag "${LIMIT_HS}" --outdir "${OUT}" model="${MODEL:-prism_olmo3_7b_bioreason}" \
    > "${OUT}/${name}.log" 2>&1 &
  pids+=($!); names+=("${name}"); tile=$((tile + 1)); sleep 45
done
rc=0
for i in "${!pids[@]}"; do wait "${pids[$i]}" || { echo "FAILED: ${names[$i]}"; rc=1; }; done
for n in "${names[@]}"; do echo "=== ${n}"; tail -n 3 "${OUT}/${n}.log"; done
exit $rc
