#!/bin/bash
#SBATCH --job-name=eval-scits-ckpts
#SBATCH --partition=gpu-h100
#SBATCH --nodes=1
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=160G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%j.out

# =============================================================================
# Score every checkpoint of one SciTS forecast run on held-out val_shards with
# tools/eval_scits_forecast.py, inside the PRISM image.
#
#   RUN_DIR=outputs/<run>-<jobid> MODEL_PRESET=src/conf/model/<preset>.yaml \
#   DATA_DIR=/scratch/.../SciTS-forecast-full \
#     sbatch -A <allocation> [--dependency=afterany:<train-job>] \
#            containers/kestrel/eval_scits_checkpoints.sbatch
#
# Writes <RUN_DIR>/eval/step_<N>/{summary.json,samples.csv,forecasts.png} and
# skips checkpoints that are already scored. Knobs: N_EVAL [500],
# MAX_PER_TASK [50], PRISM_SIF.
# =============================================================================
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
: "${RUN_DIR:?set RUN_DIR}" "${MODEL_PRESET:?set MODEL_PRESET}" "${DATA_DIR:?set DATA_DIR}"
N_EVAL="${N_EVAL:-500}"
MAX_PER_TASK="${MAX_PER_TASK:-50}"

# shellcheck disable=SC1091
source containers/kestrel/prism_apptainer.sh
export HF_HUB_OFFLINE=1
export HF_HOME="${HF_HOME:-$PRISM_DIR/_local/huggingface}"

shopt -s nullglob
ckpts=("$RUN_DIR"/checkpoints/step_*)
[ ${#ckpts[@]} -gt 0 ] || { echo "no checkpoints under $RUN_DIR/checkpoints"; exit 1; }
for ck in $(printf '%s\n' "${ckpts[@]}" | sort -t_ -k2 -n); do
    out="$RUN_DIR/eval/$(basename "$ck")"
    if [ -s "$out/summary.json" ]; then
        echo "=== $(basename "$ck"): already scored"; continue
    fi
    echo "=== $(basename "$ck") $(date -Is)"
    "${PRISM_APPTAINER_EXEC[@]}" python3 tools/eval_scits_forecast.py \
        --checkpoint "$ck" --model-preset "$MODEL_PRESET" --data-dir "$DATA_DIR" \
        --n-eval "$N_EVAL" --max-per-task "$MAX_PER_TASK" --save-predictions --out-dir "$out"
done
echo "=== done $(date -Is)"
