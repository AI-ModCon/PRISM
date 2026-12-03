#!/bin/bash -l
#PBS -N bioreason-grpo-kegg
#PBS -l select=1
#PBS -l walltime=04:00:00
#PBS -l filesystems=home:flare
#PBS -q prod
# Allocation is not hardcoded: submit with `qsub -A <project> ...`.
#PBS -k doe
#PBS -j oe
#
# Aurora XPU launcher: BioReason Stage 3 GRPO on KEGG (wanglab/kegg) only.
# Aurora port of submit_bioreason_grpo.sh (Polaris/CUDA).
#   base model : OLMo-1B (model=prism_olmo_1b) -- training=bioreason_grpo alone
#                would fall back to config.yaml's default prism_olmo3_7b
#   start from : Stage 2 SFT checkpoint (model.safetensors + lora_adapter.pt);
#                the SFT adapter (r=32, alpha=64) is merged into the base, then
#                a fresh r=16 GRPO adapter trains on top
#   frozen     : NT-2.5B DNA encoder, DNA projector, base LLM
#   saves      : checkpoints/step_*/lora_adapter.pt only (no model.safetensors),
#                so eval needs the SFT checkpoint + this adapter
#
# NPERNODE ranks (default 12 = every tile of the node), one tile each. Every
# rank rolls out its own slice of KEGG prompts; ZoneDTrainer averages the LoRA
# gradients over ranks (xccl), so one optimizer step covers
# NPERNODE x batch_size x gradient_accumulation_steps prompt groups.
# NPERNODE=1 reproduces the earlier single-tile runs.
#
# Batch job:
#   qsub -v STAGE1_CKPT=<sft run>/checkpoints/step_final applications/bioreason/scripts/training/submit_bioreason_grpo_aurora.sh
#   qsub -v STAGE1_CKPT=...,MAX_STEPS=50,RUN_TAG=demo applications/bioreason/scripts/training/submit_bioreason_grpo_aurora.sh
# Interactive node:
#   STAGE1_CKPT=... MAX_STEPS=5 bash applications/bioreason/scripts/training/submit_bioreason_grpo_aurora.sh
#
# Outputs land in ${PRISM_CKPT_ROOT}/${RUN_ID}/${RUN_TAG} (override with
# HYDRA_RUN_DIR); EXTRA_HYDRA is appended verbatim to the train.py command.

set -eo pipefail

PROJ_DIR="${PROJ_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." 2>/dev/null && pwd)}"
# Under qsub the script runs from a spool copy, so BASH_SOURCE points there.
if [ -n "${PBS_O_WORKDIR:-}" ] && [ ! -f "${PROJ_DIR}/src/train.py" ]; then
  PROJ_DIR="${PBS_O_WORKDIR}"
fi
RUN_ID="${RUN_ID:-BIOREASON-GRPO-KEGG}"
# Backbone preset: prism_olmo_1b (OLMo-1B, default) or prism_olmo3_7b_bioreason
# (Olmo-3-7B-Think). BACKBONE_CACHE is the HF cache dir checked below.
MODEL="${MODEL:-prism_olmo_1b}"
case "${MODEL}" in
  prism_olmo_1b)            RUN_VARIANT="1B"; BACKBONE_CACHE="models--allenai--OLMo-1B-0724-hf" ;;
  prism_olmo3_7b_bioreason) RUN_VARIANT="7B"; BACKBONE_CACHE="models--allenai--Olmo-3-7B-Think" ;;
  *) echo "ERROR: unknown MODEL=${MODEL} (prism_olmo_1b | prism_olmo3_7b_bioreason)"; exit 1 ;;
esac
RUN_TAG="${RUN_TAG:-$(date +%Y%m%d-%H%M%S)}"
# Training preset in src/conf/training (default bioreason_grpo). No-LoRA fine-tuning presets:
#   bioreason_sft_proj_only / bioreason_sft_full / bioreason_grpo_proj_only / bioreason_grpo_full
TRAINING_CFG="${TRAINING_CFG:-bioreason_grpo}"
# Hyperparameters come from src/conf/training/bioreason_grpo.yaml. Set any of
# MAX_STEPS / NUM_GENERATIONS / MAX_COMPLETION / SAVE_EVERY to override that value for one run.
TRAIN_OVERRIDES=""
[ -n "${MAX_STEPS:-}" ]       && TRAIN_OVERRIDES+=" training.max_steps=${MAX_STEPS}"
[ -n "${NUM_GENERATIONS:-}" ] && TRAIN_OVERRIDES+=" training.grpo_num_generations=${NUM_GENERATIONS}"
[ -n "${MAX_COMPLETION:-}" ]  && TRAIN_OVERRIDES+=" training.grpo_max_completion_length=${MAX_COMPLETION}"
[ -n "${SAVE_EVERY:-}" ]      && TRAIN_OVERRIDES+=" training.save_every_n_steps=${SAVE_EVERY}"
EXTRA_HYDRA="${EXTRA_HYDRA:-}"
NPERNODE="${NPERNODE:-12}"  # 6 PVC GPUs x 2 tiles per Aurora node (FLAT mode)

export PRISM_DATA_ROOT="${PRISM_DATA_ROOT:-/lus/flare/projects/<project>/${USER}/cache}"
export PRISM_OUTPUT_ROOT="${PRISM_OUTPUT_ROOT:-/lus/flare/projects/<project>/${USER}/output}"
export PRISM_CKPT_ROOT="${PRISM_CKPT_ROOT:-/lus/flare/projects/<project>/${USER}/modcon/checkpoints}"
HYDRA_RUN_DIR="${HYDRA_RUN_DIR:-${PRISM_CKPT_ROOT}/${RUN_ID}/${RUN_TAG}}"

# Stage 2 SFT checkpoint. Default: newest SFT step_final under PRISM_CKPT_ROOT.
STAGE1_CKPT="${STAGE1_CKPT:-$(ls -td "${PRISM_CKPT_ROOT}/BIOREASON-SFT-KEGG"/*/checkpoints/step_final 2>/dev/null | head -n 1)}"
if [ -z "${STAGE1_CKPT}" ]; then
  echo "ERROR: no SFT checkpoint found -- run scripts/training/submit_bioreason_sft.sh or set STAGE1_CKPT."
  exit 1
fi

cd "${PROJ_DIR}"

export PRISM_VENV="${PRISM_VENV:-/flare/<project>/${USER}/prism-envs/bioreason-fw2026.1}"
module use /soft/modulefiles
module load frameworks/2026.1.0
module load hdf5
if [ ! -f "${PRISM_VENV}/bin/activate" ]; then
  echo "ERROR: PRISM_VENV not found: ${PRISM_VENV} (bash applications/bioreason/helpers/setup_prism_env.sh builds it)"
  exit 1
fi
source "${PRISM_VENV}/bin/activate"

if [[ ! "${HOSTNAME}" =~ aurora-uan ]]; then
  export HTTP_PROXY="http://proxy.alcf.anl.gov:3128"
  export HTTPS_PROXY="http://proxy.alcf.anl.gov:3128"
  export http_proxy="http://proxy.alcf.anl.gov:3128"
  export https_proxy="http://proxy.alcf.anl.gov:3128"
fi

export HF_HOME="${HF_HOME:-/flare/<project>/${USER}/cache/model_weights}"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export WANDB_MODE="${WANDB_MODE:-offline}"
export WANDB_SILENT=true
export TMPDIR=/tmp
export PYTHONUNBUFFERED=1
export PYTHONFAULTHANDLER=1
export PYTHONWARNINGS=ignore
export NUMEXPR_MAX_THREADS=512
export NUMEXPR_NUM_THREADS=128
export ZE_FLAT_DEVICE_HIERARCHY=FLAT
export ZE_ENABLE_PCI_ID_DEVICE_ORDER=1
# Text + 2 x max_dna_length (1024) DNA slots is ~2.8-3.6k tokens for KEGG; the
# default 2048 merged-length guard (model.py, issue #123) would reject it.
export MAX_SEQ_LENGTH="${MAX_SEQ_LENGTH:-4096}"

# Falls back to the current host on an interactive node without PBS_NODEFILE.
if [ -n "${PBS_NODEFILE:-}" ]; then
  MASTER_ADDR=$(head -n 1 "$PBS_NODEFILE")
else
  MASTER_ADDR=$(hostname)
fi
export MASTER_ADDR
export MASTER_PORT=$((20000 + RANDOM % 20000))

# lora_adapter.pt is required only by LoRA presets; ZoneDTrainer refuses to start without it then.
for p in "${STAGE1_CKPT}/model.safetensors" \
         "${PRISM_DATA_ROOT}/dna_local_shards/kegg/dataset_info.json" \
         "${HF_HOME}/hub/${BACKBONE_CACHE}" \
         "${HF_HOME}/hub/models--InstaDeepAI--nucleotide-transformer-2.5b-multi-species"; do
  if [ ! -e "$p" ]; then
    echo "ERROR: missing required path: $p"
    exit 1
  fi
done

echo "================================================================"
echo " BIOREASON GRPO (KEGG only, ${MODEL} + LoRA r16, Aurora)"
echo " Node:          $(hostname)"
echo " Ranks:         ${NPERNODE}"
echo " Training cfg:  ${TRAINING_CFG}"
echo " SFT ckpt:      ${STAGE1_CKPT}"
echo " Run dir:       ${HYDRA_RUN_DIR}"
echo " Overrides:     ${TRAIN_OVERRIDES:- (none; using bioreason_grpo.yaml)}"
echo "================================================================"

mpiexec -n "${NPERNODE}" -ppn "${NPERNODE}" --cpu-bind depth --depth 8 bash -lc '
  module use /soft/modulefiles
  module load frameworks/2026.1.0
  source '"${PRISM_VENV}"'/bin/activate

  export CCL_PROCESS_LAUNCHER=none
  export CCL_ATL_TRANSPORT=ofi
  export CCL_OP_SYNC=1
  export CCL_WORKER_COUNT=1
  export CCL_ALLREDUCE=ring
  export CCL_OFI_ENABLE_HOSTNAME_SHARING=0
  export FI_CXI_RX_MATCH_MODE=hybrid

  export WORLD_SIZE=${PMI_SIZE:-${PALS_SIZE:-'"${NPERNODE}"'}}
  export RANK=${PMI_RANK:-${PALS_RANKID:-0}}
  export LOCAL_RANK=${PMI_LOCAL_RANK:-${PALS_LOCAL_RANKID:-0}}
  export LOCAL_WORLD_SIZE=${PMI_LOCAL_SIZE:-${PALS_LOCAL_SIZE:-'"${NPERNODE}"'}}
  # One tile per rank, seen by that rank as xpu:0 (ZoneDTrainer uses the default device).
  export ZE_AFFINITY_MASK=$LOCAL_RANK
  export MASTER_ADDR='"${MASTER_ADDR}"'
  export MASTER_PORT='"${MASTER_PORT}"'

  cd '"${PROJ_DIR}"'
  python -u src/train.py \
    training='"${TRAINING_CFG}"' \
    model='"${MODEL}"' \
    exp.id='"${RUN_ID}"' \
    exp.variant='"${RUN_VARIANT}"' \
    training.resume_weights_only='"${STAGE1_CKPT}"' \
    training.bioreason_dataset=wanglab/kegg \
    '"${TRAIN_OVERRIDES}"' \
    wandb.mode='"${WANDB_MODE}"' \
    hydra.run.dir='"${HYDRA_RUN_DIR}"' '"${EXTRA_HYDRA}"'
'

echo ""
echo " GRPO output:  ${HYDRA_RUN_DIR}/checkpoints/step_final/ (lora_adapter.pt for LoRA presets, model.safetensors otherwise)"
