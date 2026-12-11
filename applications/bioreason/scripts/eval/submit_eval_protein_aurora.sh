#!/bin/bash -l
#PBS -N bioreason-eval-protein
#PBS -l select=1
#PBS -l walltime=04:00:00
#PBS -l filesystems=home:flare
#PBS -q capacity
#PBS -k doe
#PBS -j oe
#
# Aurora launcher: protein (BioReason-Pro data) eval with modality ablations, one node, one tile per process.
# Tile 0 runs the teacher-forced NLL probe over every ablation mode (one model load); tiles 1..N each run
# greedy generation for one mode (generation is slow, so modes run concurrently). See eval_protein_aurora.py.
#
#   CKPT        checkpoint dir (model.safetensors). Required.
#   BASE_CKPT   optional, loaded first with CKPT overlaid (Stage A checkpoints hold no backbone: pass M0).
#   RUN_TAG     results directory name under ${PRISM_OUTPUT_ROOT}/BIOREASON-EVAL-PROTEIN/ (required).
#   GEN_MODES   space-separated generation modes (default: see eval_protein_aurora.py GEN_DEFAULT), "" = skip.
#   NLL_MODES   comma list for the NLL task (default: all modes), "none" = skip.
#   LIMIT_NLL   validation proteins for NLL (default 150); LIMIT_GEN test proteins for generation (default 60).
#   MAX_NEW_TOKENS  generation cap (default 2048).
#   GO_OBO_PATH, GO_EMBEDDINGS_PATH  required (same files as training).
#
# Full-test-set generation (sharded across nodes; ~62 s per protein per tile, so 8,630 proteins need ~4 nodes):
#   FULL_GEN_MODE   one generation mode (e.g. real). Skips NLL, runs one shard per tile over the whole test split.
#   SHARDS_TOTAL    total shards (default 48 = 4 nodes x 12 tiles); SHARD_BASE first shard of this job (0, 12, 24, 36).
#   Re-submitting the same job resumes from each tile's .partial.jsonl. Merge with helpers/cafa_score.py.
#
#   qsub -A <project> -v CKPT=<ckpt>,BASE_CKPT=<m0>,RUN_TAG=a1 applications/bioreason/scripts/eval/submit_eval_protein_aurora.sh

set -eo pipefail

PROJ_DIR="${PROJ_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." 2>/dev/null && pwd)}"
if [ -n "${PBS_O_WORKDIR:-}" ] && [ ! -f "${PROJ_DIR}/src/train.py" ]; then
  PROJ_DIR="${PBS_O_WORKDIR}"
fi
: "${CKPT:?set CKPT=<checkpoint dir>}"
: "${RUN_TAG:?set RUN_TAG=<name for the results directory>}"
: "${GO_OBO_PATH:?set GO_OBO_PATH}"
: "${GO_EMBEDDINGS_PATH:?set GO_EMBEDDINGS_PATH}"
export GO_OBO_PATH GO_EMBEDDINGS_PATH
export GO_ENCODER_WEIGHTS="${GO_ENCODER_WEIGHTS:-}"
export PRISM_OUTPUT_ROOT="${PRISM_OUTPUT_ROOT:-/lus/flare/projects/<project>/${USER}/output}"
OUT="${PRISM_OUTPUT_ROOT}/BIOREASON-EVAL-PROTEIN/${RUN_TAG}"
LIMIT_NLL="${LIMIT_NLL:-150}"
LIMIT_GEN="${LIMIT_GEN:-60}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-2048}"
GEN_MODES="${GEN_MODES-real protein_shuffled protein_blank go_zero nohint_real nohint_protein_blank}"
NLL_MODES="${NLL_MODES:-}"
mkdir -p "${OUT}"
cd "${PROJ_DIR}"

export PRISM_VENV="${PRISM_VENV:-/flare/<project>/${USER}/prism-envs/bioreason-fw2026.1}"
module use /soft/modulefiles
module load frameworks/2026.1.0
module load hdf5
source "${PRISM_VENV}/bin/activate"
[ -n "${EXTRA_PYTHONPATH:-}" ] && export PYTHONPATH="${EXTRA_PYTHONPATH}:${PYTHONPATH:-}"

export HF_HOME="${HF_HOME:-/flare/<project>/${USER}/cache/model_weights}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
export TMPDIR=/tmp PYTHONUNBUFFERED=1 PYTHONWARNINGS=ignore
export ZE_FLAT_DEVICE_HIERARCHY=FLAT
export MAX_SEQ_LENGTH_PRO="${MAX_SEQ_LENGTH_PRO:-4400}"
export PRISM_MAX_TEXT_TOKENS="${PRISM_MAX_TEXT_TOKENS:-3072}"

for p in "${CKPT}/model.safetensors" ${BASE_CKPT:+"${BASE_CKPT}/model.safetensors"} "${GO_OBO_PATH}" "${GO_EMBEDDINGS_PATH}"; do
  [ -e "$p" ] || { echo "ERROR: missing required path: $p"; exit 1; }
done

echo "================================================================"
echo " BIOREASON PROTEIN EVAL (Aurora)   tag=${RUN_TAG}"
echo " Checkpoint: ${CKPT}"
echo " Base:       ${BASE_CKPT:-<none>}"
echo " NLL modes:  ${NLL_MODES:-all} (limit ${LIMIT_NLL})   Gen modes: ${GEN_MODES:-<none>} (limit ${LIMIT_GEN})"
echo " Output:     ${OUT}"
echo "================================================================"

COMMON=(--ckpt "${CKPT}" ${BASE_CKPT:+--base-ckpt "${BASE_CKPT}"} --outdir "${OUT}")
tile=0; pids=(); names=()
launch() {  # launch <log name> <args...>: one process on the next tile; staggered to spare host memory
  local name="$1"; shift
  ZE_AFFINITY_MASK=$tile python -u applications/bioreason/eval_protein_aurora.py "$@" > "${OUT}/${name}.log" 2>&1 &
  pids+=($!); names+=("$name"); tile=$((tile + 1)); sleep 45
}
if [ -n "${FULL_GEN_MODE:-}" ]; then
  SHARDS_TOTAL="${SHARDS_TOTAL:-48}"; SHARD_BASE="${SHARD_BASE:-0}"; TILES="${TILES:-12}"
  for t in $(seq 0 $((TILES - 1))); do
    k=$((SHARD_BASE + t)); [ "$k" -lt "${SHARDS_TOTAL}" ] || break
    launch "gen_${FULL_GEN_MODE}_s${k}" --task gen --modes "${FULL_GEN_MODE}" --limit 0 --shard "${k}/${SHARDS_TOTAL}" \
      --max-new-tokens "${MAX_NEW_TOKENS}" "${COMMON[@]}"
  done
  GEN_MODES=""; NLL_MODES=none
fi
if [ "${NLL_MODES}" != "none" ]; then
  launch nll --task nll --limit "${LIMIT_NLL}" ${NLL_MODES:+--modes "${NLL_MODES}"} "${COMMON[@]}"
fi
for m in ${GEN_MODES}; do
  launch "gen_${m}" --task gen --modes "$m" --limit "${LIMIT_GEN}" --max-new-tokens "${MAX_NEW_TOKENS}" "${COMMON[@]}"
done
rc=0
for i in "${!pids[@]}"; do wait "${pids[$i]}" || { echo "FAILED: ${names[$i]}"; rc=1; }; done
for n in "${names[@]}"; do echo "=== ${n}"; tail -n 2 "${OUT}/${n}.log"; done
exit $rc
