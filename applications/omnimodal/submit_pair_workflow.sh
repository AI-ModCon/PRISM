#!/bin/bash
set -eo pipefail

PAIR="${1:?expected a modality pair or single-task preset}"
case "$PAIR" in
  crystal|time_series|dna) PRESET="pair_${PAIR}_no_text"; EXPERIMENT_CARD="" ;;
  single_alm_core|single_alm_edit|single_scits_qa|single_scits_forecast|single_kegg_qa|single_dream_expr)
    PRESET="$PAIR"; EXPERIMENT_CARD="experiments/omnimodal_single_task.yaml" ;;
  *) echo "Unknown evaluation target: $PAIR" >&2; exit 2 ;;
esac
REGIME="${PRISM_REGIME:-maximal_frozen}"
case "$REGIME" in
  maximal_frozen|lora) ;;
  *) echo "Unsupported regime: $REGIME" >&2; exit 2 ;;
esac
: "${PRISM_PROJECT:?Set PRISM_PROJECT to the PBS allocation}"
if [[ "$PAIR" = crystal || "$PAIR" = single_alm_core || "$PAIR" = single_alm_edit ]] && [ -z "${PRISM_MATTERGEN_PYTHONPATH:-}" ]; then
  echo "Set PRISM_MATTERGEN_PYTHONPATH to the qualified MatterGen dependencies" >&2
  exit 2
fi
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"
RUN_TAG="${RUN_TAG:-$(date +%Y%m%d-%H%M%S)-$PAIR}"
RUN_DIR="${RUN_DIR:-/flare/ModCon/${USER}/outputs/omnimodal/$RUN_TAG}"
if [ -e "$RUN_DIR" ]; then
  echo "Run directory already exists: $RUN_DIR" >&2; exit 2
fi
for value in "$RUN_DIR" "$PRISM_PROJECT" "${PRISM_MATTERGEN_PYTHONPATH:-}"; do
  if [[ "$value" == *","* ]]; then
    echo "PBS environment values cannot contain commas" >&2; exit 2
  fi
done
QUEUE="${PRISM_QUEUE:-prod}"
TRAIN_WALLTIME="${PRISM_TRAIN_WALLTIME:-06:00:00}"
EVAL_WALLTIME="${PRISM_EVAL_WALLTIME:-12:00:00}"
COMMON="RUN_DIR=$RUN_DIR,PRISM_MATTERGEN_PYTHONPATH=${PRISM_MATTERGEN_PYTHONPATH:-}"
add_env() {
  if [ -n "$2" ]; then
    if [[ "$2" == *","* ]]; then
      echo "PBS environment values cannot contain commas: $1" >&2; exit 2
    fi
    COMMON="$COMMON,$1=$2"
  fi
}
add_env PRISM_PYTHON "${PRISM_PYTHON:-}"
add_env PRISM_ALM_ROOT "${PRISM_ALM_ROOT:-}"
add_env PRISM_ALM_ORB_CACHE "${PRISM_ALM_ORB_CACHE:-}"
add_env PRISM_SCITS_ROOT "${PRISM_SCITS_ROOT:-}"
add_env PRISM_KEGG_ROOT "${PRISM_KEGG_ROOT:-}"
add_env PRISM_KEGG_EVAL_ROOT "${PRISM_KEGG_EVAL_ROOT:-}"
add_env PRISM_DREAM_ROOT "${PRISM_DREAM_ROOT:-}"
add_env PRISM_TULU3_ROOT "${PRISM_TULU3_ROOT:-}"
add_env PRISM_OLMO_SNAPSHOT "${PRISM_OLMO_SNAPSHOT:-}"
add_env PRISM_CSP_DIR "${PRISM_CSP_DIR:-}"
add_env PRISM_ALM_SCORER_PYTHON "${PRISM_ALM_SCORER_PYTHON:-}"
add_env PRISM_MATTERSIM_POTENTIAL "${PRISM_MATTERSIM_POTENTIAL:-}"
add_env HF_HOME "${HF_HOME:-}"
if [ -n "$EXPERIMENT_CARD" ]; then
  add_env PRISM_EXPERIMENT_CARD "$ROOT/$EXPERIMENT_CARD"
fi
TRAIN_JOB=$(qsub -A "$PRISM_PROJECT" -q "$QUEUE" -l select=1 -l "walltime=$TRAIN_WALLTIME" \
  -N "pr-$PAIR" -v "$COMMON,REGIME=$REGIME,PRESET=$PRESET" \
  "$ROOT/applications/omnimodal/submit_omnimodal_aurora.sh")
echo "Training submitted: $TRAIN_JOB; run directory: $RUN_DIR"
if ! [[ "$TRAIN_JOB" =~ ^[0-9]+([.][A-Za-z0-9._-]+)?$ ]]; then
  echo "Unexpected training job ID; evaluation was not submitted" >&2; exit 1
fi
if ! EVAL_JOB=$(qsub -A "$PRISM_PROJECT" -q "$QUEUE" -l select=1 -l "walltime=$EVAL_WALLTIME" \
  -N "eval-$PAIR" -W "depend=afterok:$TRAIN_JOB" -v "$COMMON,PAIR=$PAIR" \
  "$ROOT/applications/omnimodal/submit_pair_eval.sh"); then
  echo "Evaluation submission failed; training job $TRAIN_JOB remains submitted" >&2
  exit 1
fi
echo "Evaluation submitted: $EVAL_JOB (after $TRAIN_JOB)"
