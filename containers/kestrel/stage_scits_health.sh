#!/bin/bash
# =============================================================================
# Stage the SciTS health-check inputs for Kestrel container runs:
#   - allenai/OLMo-1B-0724-hf          complete snapshot (~5 GB)
#   - Intern-S2 Preview 397B encoder   only the time-series shards (~0.4 GB)
#   - a 64-example SciTS forecast subset (8 tasks x 8 examples), converted to
#     WebDataset shards sized to give 8 train shards
#   - _local/scits-health.yaml         dataset-group config pointing at it
#
#   export HF_TOKEN=...            # the encoder extractor requires one
#   export PRISM_SIF=/scratch/$USER/images/prism_kestrel_pt2.13.0_scits.sif
#   bash containers/kestrel/stage_scits_health.sh
#
# Run from the repo root on a GPU login node (kl5/kl6): it needs network
# access, and the image needs a GPU driver for --nv. Everything runs inside the
# image, so no venv is needed.
#
# Layout (STAGE_ROOT defaults to /scratch/$USER/prism_kestrel_local, and
# _local/ in the repo is symlinked to it when _local does not exist yet):
#   $STAGE_ROOT/huggingface/                          HF_HOME
#   $STAGE_ROOT/huggingface/intern-s2-preview-397b-timeseries/model.safetensors
#   $STAGE_ROOT/scits-src/                            raw subset + meta_data.jsonl
#   $STAGE_ROOT/data/SciTS-forecast/                  converted shards
#   $STAGE_ROOT/scits-health.yaml
# =============================================================================
set -euo pipefail

: "${HF_TOKEN:?set HF_TOKEN (the Intern-S2 extractor refuses to run without one)}"
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
PRISM_DIR="$PWD"

STAGE_ROOT="${STAGE_ROOT:-/scratch/$USER/prism_kestrel_local}"
TASKS_PER_SUBSET="${TASKS_PER_SUBSET:-8}"
EXAMPLES_PER_TASK="${EXAMPLES_PER_TASK:-8}"
SAMPLES_PER_SHARD="${SAMPLES_PER_SHARD:-7}"
VAL_RATIO="${VAL_RATIO:-0.15}"

mkdir -p "$STAGE_ROOT"/{huggingface,data,scits-src}
if [ ! -e _local ]; then
    ln -s "$STAGE_ROOT" _local
    echo "linked _local -> $STAGE_ROOT"
fi

export HF_HOME="$STAGE_ROOT/huggingface"
export HF_HUB_CACHE="$HF_HOME/hub"
export HUGGINGFACE_HUB_CACHE="$HF_HUB_CACHE"
unset HF_HUB_OFFLINE
# A user pip/HF config pointing at an unreachable index only slows this down.
export PIP_CONFIG_FILE=/dev/null

# shellcheck disable=SC1091
source containers/kestrel/prism_apptainer.sh

echo "=== 1/4 OLMo-1B (complete snapshot: offline validation rejects partial ones)"
prism_exec python3 -c '
from huggingface_hub import snapshot_download
print(snapshot_download("allenai/OLMo-1B-0724-hf"))'

echo "=== 2/4 Intern-S2 Preview 397B time-series encoder"
ENC_DIR="$HF_HOME/intern-s2-preview-397b-timeseries"
if [ -s "$ENC_DIR/model.safetensors" ]; then
    echo "already extracted: $ENC_DIR/model.safetensors"
else
    prism_exec python3 applications/timeseries/extract_intern_s2_timeseries.py \
        --repo-id internlm/Intern-S2-Preview-397B \
        --output-dir "$ENC_DIR" \
        --code-dir "$ENC_DIR/source" \
        --encoder-only
fi
test -s "$ENC_DIR/model.safetensors"

echo "=== 3/4 SciTS forecast subset ($TASKS_PER_SUBSET tasks x $EXAMPLES_PER_TASK examples)"
prism_exec python3 - "$STAGE_ROOT/scits-src" "$TASKS_PER_SUBSET" "$EXAMPLES_PER_TASK" <<'PY'
"""Pick forecast records whose input and target files both exist upstream,
then download only those files plus a filtered meta_data.jsonl."""
import json
import sys
from collections import defaultdict
from pathlib import Path

from huggingface_hub import HfApi, hf_hub_download, snapshot_download

out, n_tasks, n_per = Path(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
repo = "OpenTSLab/SciTS"
present = set(HfApi().list_repo_files(repo, repo_type="dataset"))
meta = Path(hf_hub_download(repo, "meta_data.jsonl", repo_type="dataset"))


def path_of(field):
    return field.get("path", "") if isinstance(field, dict) else (field or "")


by_task = defaultdict(list)
for line in meta.open(encoding="utf-8"):
    if not line.strip():
        continue
    rec = json.loads(line)
    src, tgt = path_of(rec.get("input_ts")).strip(), path_of(rec.get("gt_ts")).strip()
    if not (src and tgt) or src not in present or tgt not in present:
        continue  # not a forecast record, or upstream file missing
    task = rec.get("task_id")
    task = "_".join(map(str, task)) if isinstance(task, (list, tuple)) else str(task)
    if len(by_task[task]) < n_per:
        by_task[task].append(rec)

tasks = sorted(t for t, recs in by_task.items() if len(recs) == n_per)[:n_tasks]
if len(tasks) < n_tasks:
    raise SystemExit(f"only {len(tasks)} forecast tasks have {n_per} complete examples")
chosen = [r for t in tasks for r in by_task[t]]
files = sorted({path_of(r["input_ts"]).strip() for r in chosen}
               | {path_of(r["gt_ts"]).strip() for r in chosen})
print("tasks:", tasks)
print(f"{len(chosen)} examples, {len(files)} files")

snapshot_download(repo, repo_type="dataset", local_dir=out, allow_patterns=files)
with (out / "meta_data.jsonl").open("w", encoding="utf-8") as fh:
    for r in chosen:
        fh.write(json.dumps(r) + "\n")
PY

OUT="$STAGE_ROOT/data/SciTS-forecast"
rm -rf "$OUT"
prism_exec python3 applications/timeseries/convert_scits_to_webdataset.py \
    --scits-dir "$STAGE_ROOT/scits-src" \
    --output-dir "$OUT" \
    --dataset-name scits \
    --samples-per-shard "$SAMPLES_PER_SHARD" \
    --val-ratio "$VAL_RATIO"
test -s "$OUT/manifest.json"

echo "=== 4/4 dataset config"
cat > "$STAGE_ROOT/scits-health.yaml" <<EOF
# SciTS health-check subset for Kestrel. Written by
# containers/kestrel/stage_scits_health.sh. Paths are relative to DATASET_ROOT
# (the launcher sets it from PRISM_DATA_ROOT=$STAGE_ROOT/data).
groups:
  scits:
    description: "SciTS forecast health-check subset ($TASKS_PER_SUBSET tasks x $EXAMPLES_PER_TASK examples)"
    datasets:
      SciTS-forecast:
        path: SciTS-forecast
        weight: 1.0
        proportion: 1.0
EOF

python3 - "$OUT/manifest.json" <<'PY'
import json, sys
m = json.load(open(sys.argv[1]))
print({k: (len(v) if isinstance(v, list) else v) for k, v in m.items()
       if k in ("shards", "val_shards", "train_samples", "val_samples", "total_samples")})
PY
echo
echo "Staged. For jobs: PRISM_DATA_ROOT=$STAGE_ROOT/data"
echo "                  DATASET_CONFIG=$STAGE_ROOT/scits-health.yaml"
