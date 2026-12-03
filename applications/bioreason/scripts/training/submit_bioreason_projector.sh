#!/bin/bash -l
#PBS -N bioreason-projector-kegg-1b
#PBS -l select=1
#PBS -l walltime=01:00:00
#PBS -l filesystems=home:flare
#PBS -q debug
# Allocation is not hardcoded: submit with `qsub -A <project> ...`.
#PBS -k doe
#PBS -j oe
#
# Aurora XPU launcher: BioReason Stage 1 projector warmup on KEGG (wanglab/kegg) only.
#   base model : OLMo-1B (model=prism_olmo_1b), backbone frozen
#   trainable  : DNA projector only (no LoRA)
#   frozen     : NT-2.5B DNA encoder
# Its checkpoints/step_final is the STAGE1_CKPT for scripts/training/submit_bioreason_sft.sh.
# Outputs land in ${PRISM_CKPT_ROOT}/${RUN_ID}/${RUN_TAG} (override with HYDRA_RUN_DIR).
#
# Hyperparameters (steps, warmup, batch, grad-accum, save cadence) come from
# src/conf/training/bioreason_projector.yaml; the env vars below override them per run.
#
# Batch job:
#   qsub applications/bioreason/scripts/training/submit_bioreason_projector.sh
#   qsub -v MAX_STEPS=200,GRAD_ACCUM=2 applications/bioreason/scripts/training/submit_bioreason_projector.sh
#
# Interactive node (after `qsub -I -l select=1,walltime=01:00:00,filesystems=home:flare -q debug -A <project>`):
#   bash applications/bioreason/scripts/training/submit_bioreason_projector.sh

set -eo pipefail

PROJ_DIR="${PROJ_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." 2>/dev/null && pwd)}"
# Under qsub the script runs from a spool copy, so BASH_SOURCE points there.
if [ -n "${PBS_O_WORKDIR:-}" ] && [ ! -f "${PROJ_DIR}/src/train.py" ]; then
  PROJ_DIR="${PBS_O_WORKDIR}"
fi
RUN_ID="${RUN_ID:-BIOREASON-PROJECTOR-KEGG}"
# Backbone preset: prism_olmo_1b (OLMo-1B, default) or prism_olmo3_7b_bioreason
# (Olmo-3-7B-Think). BACKBONE_CACHE is the HF cache dir checked below.
MODEL="${MODEL:-prism_olmo_1b}"
case "${MODEL}" in
  prism_olmo_1b)            RUN_VARIANT="1B"; BACKBONE_CACHE="models--allenai--OLMo-1B-0724-hf" ;;
  prism_olmo3_7b_bioreason) RUN_VARIANT="7B"; BACKBONE_CACHE="models--allenai--Olmo-3-7B-Think" ;;
  *) echo "ERROR: unknown MODEL=${MODEL} (prism_olmo_1b | prism_olmo3_7b_bioreason)"; exit 1 ;;
esac
RUN_TAG="${RUN_TAG:-$(date +%Y%m%d-%H%M%S)}"
# Training hyperparameters come from src/conf/training/bioreason_projector.yaml. Set any of
# MAX_STEPS / WARMUP_STEPS / GRAD_ACCUM / BATCH_SIZE / SAVE_EVERY to override that value for one run.
TRAIN_OVERRIDES=""
[ -n "${MAX_STEPS:-}" ]    && TRAIN_OVERRIDES+=" training.max_steps=${MAX_STEPS}"
[ -n "${WARMUP_STEPS:-}" ] && TRAIN_OVERRIDES+=" training.warmup_steps=${WARMUP_STEPS}"
[ -n "${GRAD_ACCUM:-}" ]   && TRAIN_OVERRIDES+=" training.gradient_accumulation_steps=${GRAD_ACCUM}"
[ -n "${BATCH_SIZE:-}" ]   && TRAIN_OVERRIDES+=" training.batch_size=${BATCH_SIZE}"
[ -n "${SAVE_EVERY:-}" ]   && TRAIN_OVERRIDES+=" training.save_every_n_steps=${SAVE_EVERY}"
NPERNODE="${NPERNODE:-12}"  # 6 PVC GPUs x 2 tiles per Aurora node (FLAT mode)

# Site roots: datasets_config.json resolves dna_bioreason's local_path as
# ${PRISM_DATA_ROOT}/dna_local_shards/kegg.
export PRISM_DATA_ROOT="${PRISM_DATA_ROOT:-/lus/flare/projects/<project>/${USER}/cache}"
export PRISM_OUTPUT_ROOT="${PRISM_OUTPUT_ROOT:-/lus/flare/projects/<project>/${USER}/output}"
# Checkpoints (~13 GB each: frozen backbone + encoder are saved too) go to flare,
# not Hydra's default outputs/ under the repo in /home, which overflows its quota.
export PRISM_CKPT_ROOT="${PRISM_CKPT_ROOT:-/lus/flare/projects/<project>/${USER}/modcon/checkpoints}"
HYDRA_RUN_DIR="${HYDRA_RUN_DIR:-${PRISM_CKPT_ROOT}/${RUN_ID}/${RUN_TAG}}"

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
# Text + 2 x 1024 DNA slots is ~2.8-3.6k merged tokens; default guard is 2048.
export MAX_SEQ_LENGTH="${MAX_SEQ_LENGTH:-4096}"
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

# Falls back to the current host on an interactive node without PBS_NODEFILE.
if [ -n "${PBS_NODEFILE:-}" ]; then
  MASTER_ADDR=$(head -n 1 "$PBS_NODEFILE")
else
  MASTER_ADDR=$(hostname)
fi
export MASTER_ADDR
export MASTER_PORT=$((20000 + RANDOM % 20000))

for p in "${PRISM_DATA_ROOT}/dna_local_shards/kegg/dataset_info.json" \
         "${HF_HOME}/hub/${BACKBONE_CACHE}" \
         "${HF_HOME}/hub/models--InstaDeepAI--nucleotide-transformer-2.5b-multi-species"; do
  if [ ! -e "$p" ]; then
    echo "ERROR: missing required path: $p"
    exit 1
  fi
done

echo "================================================================"
echo " BIOREASON STAGE 1 PROJECTOR WARMUP (KEGG only, ${MODEL}, Aurora)"
echo " Node:          $(hostname)"
echo " Master:        ${MASTER_ADDR}:${MASTER_PORT}"
echo " Ranks:         ${NPERNODE}"
echo " KEGG shard:    ${PRISM_DATA_ROOT}/dna_local_shards/kegg"
echo " Overrides:     ${TRAIN_OVERRIDES:- (none; using bioreason_projector.yaml)}"
echo " Run dir:       ${HYDRA_RUN_DIR}"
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
    training=bioreason_projector \
    model='"${MODEL}"' \
    exp.id='"${RUN_ID}"' \
    exp.variant='"${RUN_VARIANT}"' \
    training.bioreason_dataset=wanglab/kegg \
    '"${TRAIN_OVERRIDES}"' \
    wandb.mode='"${WANDB_MODE}"' \
    hydra.run.dir='"${HYDRA_RUN_DIR}"'
'

CKPT="${HYDRA_RUN_DIR}/checkpoints/step_final"
[ -f "${CKPT}/model.safetensors" ] || CKPT=""
echo ""
echo "================================================================"
echo " STAGE 1 DONE. Projector checkpoint: ${CKPT:-<not found>}"
echo " Stage 2:  qsub -v STAGE1_CKPT=${CKPT} applications/bioreason/scripts/training/submit_bioreason_sft.sh"
echo "================================================================"
