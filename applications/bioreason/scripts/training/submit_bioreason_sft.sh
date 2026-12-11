#!/bin/bash -l
#PBS -N bioreason-sft-kegg-1b
#PBS -l select=1
#PBS -l walltime=06:00:00
#PBS -l filesystems=home:flare
#PBS -q capacity
# Allocation is not hardcoded: submit with `qsub -A <project> ...`.
#PBS -k doe
#PBS -j oe
#
# Aurora XPU launcher: BioReason Stage 2 SFT on KEGG (wanglab/kegg) only.
#   base model : OLMo-1B (model=prism_olmo_1b), backbone frozen
#   trainable  : DNA projector (random init, no Stage 1) + LoRA adapters
#   frozen     : NT-2.5B DNA encoder
#   loss       : assistant span only
#                (<think>\n{reasoning}\n</think>\n\nAnswer: <answer>{answer}</answer><|im_end|>)
#
# Batch job:
#   qsub applications/bioreason/scripts/training/submit_bioreason_sft.sh
#   qsub -v MAX_STEPS=2000 applications/bioreason/scripts/training/submit_bioreason_sft.sh
#   # optional: start from a pretrained projector instead of random init
#   qsub -v STAGE1_CKPT=/path/to/checkpoints/step_N applications/bioreason/scripts/training/submit_bioreason_sft.sh
#
# Interactive node (after `qsub -I -l select=1,walltime=01:00:00,filesystems=home:flare -q debug -A <project>`):
#   bash applications/bioreason/scripts/training/submit_bioreason_sft.sh
# Single-tile debug run:
#   NPERNODE=1 MAX_STEPS=20 bash applications/bioreason/scripts/training/submit_bioreason_sft.sh

set -eo pipefail

PROJ_DIR="${PROJ_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." 2>/dev/null && pwd)}"
# Under qsub the script runs from a spool copy, so BASH_SOURCE points there.
if [ -n "${PBS_O_WORKDIR:-}" ] && [ ! -f "${PROJ_DIR}/src/train.py" ]; then
  PROJ_DIR="${PBS_O_WORKDIR}"
fi
RUN_ID="${RUN_ID:-BIOREASON-SFT-KEGG}"
# Backbone preset: prism_olmo_1b (OLMo-1B, default) or prism_olmo3_7b_bioreason
# (Olmo-3-7B-Think). BACKBONE_CACHE is the HF cache dir checked below.
MODEL="${MODEL:-prism_olmo_1b}"
case "${MODEL}" in
  prism_olmo_1b)            RUN_VARIANT="1B"; BACKBONE_CACHE="models--allenai--OLMo-1B-0724-hf" ;;
  prism_olmo3_7b_bioreason) RUN_VARIANT="7B"; BACKBONE_CACHE="models--allenai--Olmo-3-7B-Think" ;;
  prism_olmo3_7b_bioreason_pro) RUN_VARIANT="7B-PRO"; BACKBONE_CACHE="models--allenai--Olmo-3-7B-Think" ;;
  *) echo "ERROR: unknown MODEL=${MODEL} (prism_olmo_1b | prism_olmo3_7b_bioreason | prism_olmo3_7b_bioreason_pro)"; exit 1 ;;
esac
RUN_TAG="${RUN_TAG:-$(date +%Y%m%d-%H%M%S)}"
# Training preset in src/conf/training (default bioreason_sft). No-LoRA fine-tuning presets:
#   bioreason_sft_proj_only / bioreason_sft_full / bioreason_grpo_proj_only / bioreason_grpo_full
# BioReason-Pro (protein + GO graph) stages, with MODEL=prism_olmo3_7b_bioreason_pro and
# EXTRA_HYDRA="+data=bioreason_pro": bioreason_pro_align (Stage A) / bioreason_pro_sft_full (Stage B)
TRAINING_CFG="${TRAINING_CFG:-bioreason_sft}"
# Hyperparameters come from src/conf/training/bioreason_sft.yaml; set MAX_STEPS to override max_steps.
TRAIN_OVERRIDES=""
[ -n "${MAX_STEPS:-}" ] && TRAIN_OVERRIDES+=" training.max_steps=${MAX_STEPS}"
# Freezing scenarios (BioReason-Pro): which encoders train, and whether every projector is frozen.
# TRAINABLE_ENCODERS: comma-separated names (e.g. go_graph) or "none" for every encoder frozen.
if [ -n "${TRAINABLE_ENCODERS:-}" ]; then
  [ "${TRAINABLE_ENCODERS}" = "none" ] && _te="" || _te="${TRAINABLE_ENCODERS}"
  TRAIN_OVERRIDES+=" model.trainable_encoders=[${_te}]"
fi
[ -n "${FREEZE_CONNECTOR:-}" ] && TRAIN_OVERRIDES+=" training.freeze_connector=${FREEZE_CONNECTOR}"
[ -n "${LOG_EVERY_N_STEPS:-}" ] && TRAIN_OVERRIDES+=" training.log_every_n_steps=${LOG_EVERY_N_STEPS}"
TRAIN_OVERRIDES+=" ${EXTRA_HYDRA:-}"  # extra Hydra overrides, appended verbatim
NPERNODE="${NPERNODE:-12}"  # 6 PVC GPUs x 2 tiles per Aurora node (FLAT mode)

# Site roots: datasets_config.json resolves dna_bioreason's local_path as
# ${PRISM_DATA_ROOT}/dna_local_shards/kegg.
export PRISM_DATA_ROOT="${PRISM_DATA_ROOT:-/lus/flare/projects/<project>/${USER}/cache}"
export PRISM_OUTPUT_ROOT="${PRISM_OUTPUT_ROOT:-/lus/flare/projects/<project>/${USER}/output}"
# Checkpoints (~13 GB each) go to flare, not Hydra's default outputs/ under the
# repo in /home, which overflows its quota.
export PRISM_CKPT_ROOT="${PRISM_CKPT_ROOT:-/lus/flare/projects/<project>/${USER}/modcon/checkpoints}"
HYDRA_RUN_DIR="${HYDRA_RUN_DIR:-${PRISM_CKPT_ROOT}/${RUN_ID}/${RUN_TAG}}"

# Optional: Stage 1 (bioreason_projector, same MODEL) checkpoint. Unset
# (default) = projector trains from random init, as in BioReason. If set, its
# output width must match the backbone's d_model (OLMo-1B 2048, Olmo-3-7B 4096).
STAGE1_CKPT="${STAGE1_CKPT:-}"
RESUME_ARG=""
if [ -n "${STAGE1_CKPT}" ]; then
  RESUME_ARG="training.resume_weights_only=${STAGE1_CKPT}"
fi

cd "${PROJ_DIR}"

# frameworks module + a --system-site-packages venv adding only what the module
# lacks (wandb, torchtune, webdataset, braceexpand). Not the repo's .venv,
# which carries a CUDA torch build. Build it once (from a UAN) with:
#   module load frameworks/2026.1.0
#   uv venv --system-site-packages -p "$(which python)" $PRISM_VENV && source $PRISM_VENV/bin/activate
#   uv pip install wandb braceexpand==0.1.7 && uv pip install --no-deps webdataset==1.0.2 torchao==0.5.0
#   # torchtune comes from the n-getty fork (the PyPI wheel lacks torchtune.dev.rl, which GRPO needs):
#   git clone https://github.com/n-getty/torchtune-aurora.git $(dirname $PRISM_VENV)/torchtune-aurora
#   uv pip install --no-deps -e $(dirname $PRISM_VENV)/torchtune-aurora
export PRISM_VENV="${PRISM_VENV:-/flare/<project>/${USER}/prism-envs/bioreason-fw2026.1}"
module use /soft/modulefiles
module load frameworks/2026.1.0
module load hdf5
if [ ! -f "${PRISM_VENV}/bin/activate" ]; then
  echo "ERROR: PRISM_VENV not found: ${PRISM_VENV} (see build steps above)"
  exit 1
fi
source "${PRISM_VENV}/bin/activate"

# Stage chaining: a checkpoint holds only what its stage trained, so build the init as
# INIT_BASE_CKPT (e.g. the DNA baseline: backbone, DNA projector) overlaid with STAGE1_CKPT (e.g. the
# alignment stage: protein/GO projectors and GO encoder). Written under the run dir for reproducibility.
if [ -n "${INIT_BASE_CKPT:-}" ]; then
  MERGED_INIT="${HYDRA_RUN_DIR}/init_merged"
  python applications/bioreason/helpers/merge_checkpoints.py \
    --base "${INIT_BASE_CKPT}" --overlay "${STAGE1_CKPT}" --out "${MERGED_INIT}" || { echo "ERROR: checkpoint merge failed"; exit 1; }
  STAGE1_CKPT="${MERGED_INIT}"
  RESUME_ARG="training.resume_weights_only=${STAGE1_CKPT}"
fi

if [[ ! "${HOSTNAME}" =~ aurora-uan ]]; then
  export HTTP_PROXY="http://proxy.alcf.anl.gov:3128"
  export HTTPS_PROXY="http://proxy.alcf.anl.gov:3128"
  export http_proxy="http://proxy.alcf.anl.gov:3128"
  export https_proxy="http://proxy.alcf.anl.gov:3128"
fi

# OLMo-1B-0724-hf, nucleotide-transformer-2.5b-multi-species and
# datasets--wanglab--kegg are all pre-cached here; run fully offline.
export HF_HOME="${HF_HOME:-/flare/<project>/${USER}/cache/model_weights}"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export WANDB_MODE="${WANDB_MODE:-offline}"
export WANDB_SILENT=true
# PBS's default TMPDIR overflows the 108-byte AF_UNIX socket path limit that
# torch's DataLoader worker IPC relies on -- force a short one.
export TMPDIR=/tmp
# DDP side-copy streams index torch.accelerator.device_count(), which is 0
# under ZE_AFFINITY_MASK on Aurora -> IndexError on first forward.
export PYTORCH_DDP_USE_SIDE_STREAM=0
export PYTHONUNBUFFERED=1
export PYTHONFAULTHANDLER=1
export PYTHONWARNINGS=ignore
export NUMEXPR_MAX_THREADS=512
export NUMEXPR_NUM_THREADS=128
export ZE_FLAT_DEVICE_HIERARCHY=FLAT
export ZE_ENABLE_PCI_ID_DEVICE_ORDER=1
# Text + 2 x max_dna_length (1024) DNA slots is ~2.8-3.6k tokens for KEGG; the
# default 2048 merged-length guard (model.py, issue #123) would reject it.
# BioReason-Pro: text cap (PRISM_MAX_TEXT_TOKENS, default 3072) + 1026 protein + 200 GO tokens = 4298 at most.
export MAX_SEQ_LENGTH="${MAX_SEQ_LENGTH:-4096}"
[ "${MODEL}" = "prism_olmo3_7b_bioreason_pro" ] && export MAX_SEQ_LENGTH="${MAX_SEQ_LENGTH_PRO:-4400}"
export GO_OBO_PATH="${GO_OBO_PATH:-/flare/<project>/${USER}/cache/bioreason_pro/go-basic.obo}"
export GO_EMBEDDINGS_PATH="${GO_EMBEDDINGS_PATH:-/flare/<project>/${USER}/cache/bioreason_pro/go_embeddings.pt}"
# Optional BioReason-Pro GO encoder init (go_encoder.pt from its released models); empty = random init.
export GO_ENCODER_WEIGHTS="${GO_ENCODER_WEIGHTS:-}"
export PRISM_MAX_TEXT_TOKENS
# BioReason-Pro hint dropout (training prompts only; default off). HINT_DROP_ALL: probability of blanking
# every text hint (InterPro, PPI, GO-GPT); HINT_DROP_GOPRED: probability of blanking only the GO-GPT terms.
export PRISM_HINT_DROP_ALL="${HINT_DROP_ALL:-0}" PRISM_HINT_DROP_GOPRED="${HINT_DROP_GOPRED:-0}"
# Sharded optimizer state for no-LoRA 7B (the AdamW state alone is ~87 GB, over one tile).
# trainer_zone_a.py switches to Accelerate+DeepSpeed when DEEPSPEED_ZERO_STAGE is set (1|2|3).
# Checkpoints are then written as model.safetensors with the trained tensors only.
if [ -n "${DEEPSPEED_ZERO_STAGE:-}" ]; then
  export DEEPSPEED_ZERO_STAGE ACCELERATE_USE_DEEPSPEED=true ACCELERATE_DEEPSPEED_ZERO_STAGE="${DEEPSPEED_ZERO_STAGE}"
  [ "${DEEPSPEED_ZERO_STAGE}" = "3" ] && export ACCELERATE_DEEPSPEED_ZERO3_SAVE_16BIT_MODEL=true
fi

# Falls back to the current host on an interactive node without PBS_NODEFILE.
if [ -n "${PBS_NODEFILE:-}" ]; then
  MASTER_ADDR=$(head -n 1 "$PBS_NODEFILE")
else
  MASTER_ADDR=$(hostname)
fi
export MASTER_ADDR
export MASTER_PORT=$((20000 + RANDOM % 20000))

REQUIRED=("${HF_HOME}/hub/${BACKBONE_CACHE}" \
          "${HF_HOME}/hub/models--InstaDeepAI--nucleotide-transformer-2.5b-multi-species")
if [ "${MODEL}" = "prism_olmo3_7b_bioreason_pro" ]; then
  # BioReason-Pro: protein reasoning data from the HF cache, ESM3, and the packed GO embeddings
  # (applications/bioreason/helpers/pack_go_embeddings.py). Needs `esm` importable via EXTRA_PYTHONPATH.
  REQUIRED+=("${HF_HOME}/datasets/wanglab___bioreason-pro-sft-reasoning-data" \
             "${HF_HOME}/hub/models--biohub--esm3-sm-open-v1" \
             "${GO_OBO_PATH}" "${GO_EMBEDDINGS_PATH}")
  [ -n "${GO_ENCODER_WEIGHTS}" ] && REQUIRED+=("${GO_ENCODER_WEIGHTS}")
else
  REQUIRED+=("${PRISM_DATA_ROOT}/dna_local_shards/kegg/dataset_info.json")
fi
[ -n "${STAGE1_CKPT}" ] && REQUIRED+=("${STAGE1_CKPT}/model.safetensors")
for p in "${REQUIRED[@]}"; do
  if [ ! -e "$p" ]; then
    echo "ERROR: missing required path: $p"
    exit 1
  fi
done

echo "================================================================"
echo " BIOREASON SFT (KEGG only, ${MODEL} + LoRA + projector, Aurora)"
echo " Node:          $(hostname)"
echo " Master:        ${MASTER_ADDR}:${MASTER_PORT}"
echo " Ranks:         ${NPERNODE}"
echo " Training cfg:  ${TRAINING_CFG}"
echo " Projector init: ${STAGE1_CKPT:-random (no Stage 1)}"
echo " KEGG shard:    ${PRISM_DATA_ROOT}/dna_local_shards/kegg"
echo " Overrides:     ${TRAIN_OVERRIDES:- (none; using bioreason_sft.yaml)}"
echo " Run dir:       ${HYDRA_RUN_DIR}"
echo "================================================================"

mpiexec -n "${NPERNODE}" -ppn "${NPERNODE}" --cpu-bind depth --depth 8 bash -lc '
  module use /soft/modulefiles
  module load frameworks/2026.1.0
  source '"${PRISM_VENV}"'/bin/activate
  # Extra import path for optional packages (the `esm` package for ESM3), not installed in the shared venv.
  [ -n "'"${EXTRA_PYTHONPATH:-}"'" ] && export PYTHONPATH="'"${EXTRA_PYTHONPATH:-}"':${PYTHONPATH:-}"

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
  export ZE_AFFINITY_MASK=$LOCAL_RANK
  # Each rank now sees exactly one tile, as xpu:0. Accelerate/DDP build the
  # device from LOCAL_RANK, so leaving it at 0..11 targets xpu:<LOCAL_RANK> ->
  # "device index is out of range". Same normalization as tools/launch_aurora_web.py.
  export ACCELERATE_ORIG_LOCAL_RANK=$LOCAL_RANK
  export LOCAL_RANK=0 PMI_LOCAL_RANK=0 PMIX_LOCAL_RANK=0 PALS_LOCAL_RANKID=0 OMPI_COMM_WORLD_LOCAL_RANK=0
  export MASTER_ADDR='"${MASTER_ADDR}"'
  export MASTER_PORT='"${MASTER_PORT}"'

  cd '"${PROJ_DIR}"'
  python -u src/train.py \
    training='"${TRAINING_CFG}"' \
    model='"${MODEL}"' \
    exp.id='"${RUN_ID}"' \
    exp.variant='"${RUN_VARIANT}"' \
    '"${RESUME_ARG}"' \
    training.bioreason_dataset=wanglab/kegg \
    '"${TRAIN_OVERRIDES}"' \
    wandb.mode='"${WANDB_MODE}"' \
    hydra.run.dir='"${HYDRA_RUN_DIR}"'
'
