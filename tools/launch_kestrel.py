#!/usr/bin/env python3
"""Generate or submit PRISM batch jobs for Kestrel (Slurm)."""

from __future__ import annotations

import argparse
import datetime
import os
import shlex
import subprocess
from pathlib import Path

import yaml


def _find_design(data: dict, design_id: str) -> tuple[dict, dict]:
    for exp in data.get("experiments", []):
        if exp.get("id") == design_id:
            common = exp.get("common_overrides", {}).copy()
            common.update(exp.get("overrides", {}))
            return exp, common
        for variant in exp.get("variants", []):
            if variant.get("id") == design_id:
                common = exp.get("common_overrides", {}).copy()
                common.update(exp.get("overrides", {}))
                common.update(variant.get("overrides", {}))
                return variant, common
    raise ValueError(f"Experiment ID '{design_id}' not found")


def main() -> int:
    parser = argparse.ArgumentParser(description="Launch PRISM training on Kestrel")
    parser.add_argument("--file", default="experiments/prism_designs.yaml")
    parser.add_argument("--id", required=True, help="Run ID / Slurm job name")
    parser.add_argument("--design", default=None, help="Design ID in the experiment YAML")
    parser.add_argument("--nodes", type=int, choices=(1, 2), default=1)
    parser.add_argument("--gpus-per-node", type=int, choices=(1, 4), default=4)
    parser.add_argument("--partition", default="gpu-h100")
    parser.add_argument(
        "--account",
        default=os.environ.get("SLURM_ACCOUNT", ""),
        help="Slurm allocation to charge (default: $SLURM_ACCOUNT). Required with --submit.",
    )
    parser.add_argument(
        "--time",
        default=None,
        help="Walltime (default: the design's resources.walltime, else 01:00:00).",
    )
    parser.add_argument(
        "--webdataset-dir",
        default=None,
        help="Single-dataset WebDataset directory (with manifest.json and shards/) "
        "to stage round-robin per node via scripts/stage_shards.py.",
    )
    parser.add_argument(
        "--webdataset-modality",
        default="image",
        help="Modality for --webdataset-dir (sets WEBDATASET_LOCAL_MODALITY).",
    )
    parser.add_argument(
        "--dataset-groups",
        default=None,
        help="Dataset groups for MultiWebDataset mode (overrides design default).",
    )
    parser.add_argument(
        "--dataset-config",
        default=None,
        help="Dataset configuration YAML for MultiWebDataset / group staging.",
    )
    parser.add_argument(
        "--dataset-root",
        default=None,
        help="Shared root directory for MultiWebDataset / group staging.",
    )
    parser.add_argument(
        "--stage-dataset-groups-local",
        action="store_true",
        help="Stage dataset-group shards to node-local storage via "
        "scripts/stage_dataset_groups.py and set WEBDATASET_PARTITION_BY=local.",
    )
    parser.add_argument(
        "--stage-shards-per-dataset-per-node",
        type=int,
        default=4,
        help="Max shards staged per active dataset per node when "
        "--stage-dataset-groups-local is set (default: 4).",
    )
    parser.add_argument(
        "--stage-max-shards-per-node",
        type=int,
        default=0,
        help="Optional total cap on staged shards per node (0 = no cap).",
    )
    parser.add_argument(
        "--local-shards-dir",
        default=None,
        help="Node-local parent directory for staged shards. Shards go in a "
        "job-specific webdataset-$SLURM_JOB_ID subdirectory of it, which is the "
        "only directory the job deletes (default parent: ${TMPDIR:-/tmp}).",
    )
    parser.add_argument("--submit", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args, unknown_args = parser.parse_known_args()

    design_id = args.design if args.design else args.id
    with open(args.file) as f:
        data = yaml.safe_load(f)

    exp_cfg, overrides = _find_design(data, design_id)
    dataset_groups = args.dataset_groups or exp_cfg.get("default_dataset_groups")
    if args.webdataset_dir and args.dataset_groups:
        parser.error("--webdataset-dir cannot be combined with --dataset-groups")
    if args.stage_dataset_groups_local and args.webdataset_dir:
        parser.error("--stage-dataset-groups-local cannot be combined with --webdataset-dir")
    if args.stage_dataset_groups_local and not dataset_groups:
        parser.error("--stage-dataset-groups-local requires --dataset-groups or a design with default_dataset_groups")
    if args.submit and not args.dry_run and not args.account:
        parser.error("--submit requires --account or SLURM_ACCOUNT")
    # Anything argparse does not recognise must be a Hydra key=value override.
    # Rejecting the rest keeps a mistyped flag (e.g. --num-nodes 2) from being
    # silently dropped.
    bad_args = [item for item in unknown_args if item.startswith("-") or "=" not in item]
    if bad_args:
        parser.error(f"unrecognized arguments (expected Hydra key=value overrides): {' '.join(bad_args)}")
    overrides.setdefault("exp.id", args.id)
    for item in unknown_args:
        key, value = item.split("=", 1)
        overrides[key] = value

    resources = exp_cfg.get("resources", {})
    if args.time is None:
        args.time = str(resources.get("walltime") or "01:00:00")

    ngpus = int(args.gpus_per_node)
    world_size = args.nodes * ngpus
    now = datetime.datetime.now()
    date_str = now.strftime("%Y-%m-%d")
    time_str = now.strftime("%H-%M-%S")

    logs_dir = Path("logs") / design_id
    jobs_dir = Path("jobs")
    logs_dir.mkdir(parents=True, exist_ok=True)
    jobs_dir.mkdir(parents=True, exist_ok=True)

    script_path = jobs_dir / f"run_kestrel_{args.id}_{date_str}_{time_str}.sh"
    overrides_str = " ".join(
        shlex.quote(f"{key}={value}") for key, value in overrides.items()
    )

    dataset_env_lines: list[str] = []
    staging_block = ""
    # Always stage into a job-specific subdirectory: group staging runs
    # `rm -rf "$LOCAL_SHARDS_DIR"` on every node, so it must never point at a
    # directory the user passed in verbatim.
    local_shards_expr = (
        f'{shlex.quote(args.local_shards_dir)}/"webdataset-$SLURM_JOB_ID"'
        if args.local_shards_dir
        else '"${TMPDIR:-/tmp}/webdataset-$SLURM_JOB_ID"'
    )

    if args.webdataset_dir:
        dataset_env_lines.append(f"export WEBDATASET_DIR={shlex.quote(args.webdataset_dir)}")
        dataset_env_lines.append(f"export LOCAL_SHARDS_DIR={local_shards_expr}")
        dataset_env_lines.append('export WEBDATASET_LOCAL_PATH="$LOCAL_SHARDS_DIR"')
        dataset_env_lines.append(
            f"export WEBDATASET_LOCAL_MODALITY={shlex.quote(args.webdataset_modality)}"
        )
        staging_block = (
            f"srun --export=ALL --kill-on-bad-exit=1 --ntasks={args.nodes} --ntasks-per-node=1 \\\n"
            '    bash -c \'mkdir -p "$LOCAL_SHARDS_DIR" && '
            'exec "$PRISM_DIR/.venv/bin/python" "$PRISM_DIR/scripts/stage_shards.py" '
            '--manifest "$WEBDATASET_DIR/manifest.json" '
            '--shards-dir "$WEBDATASET_DIR/shards" '
            '--local-dir "$LOCAL_SHARDS_DIR" '
            '--node-rank "$SLURM_NODEID" '
            '--num-nodes "$SLURM_NNODES"\'\n'
        )
    elif dataset_groups:
        dataset_env_lines.append("export USE_MULTI_DATASET=1")
        dataset_env_lines.append(f"export DATASET_GROUPS={shlex.quote(str(dataset_groups))}")
        if args.dataset_config:
            dataset_env_lines.append(
                f"export DATASET_CONFIG={shlex.quote(args.dataset_config)}; test -r \"$DATASET_CONFIG\""
            )
        elif dataset_groups == "scits":
            dataset_env_lines.append(
                'export DATASET_CONFIG="${DATASET_CONFIG:-$PRISM_DIR/_local/scits-health.yaml}"; test -r "$DATASET_CONFIG"'
            )
        source_root_expr = (
            shlex.quote(args.dataset_root) if args.dataset_root else '"$PRISM_DATA_ROOT"'
        )
        if args.stage_dataset_groups_local:
            dataset_env_lines.append(f"export DATASET_SOURCE_ROOT={source_root_expr}")
            dataset_env_lines.append(f"export LOCAL_SHARDS_DIR={local_shards_expr}")
            dataset_env_lines.append('export DATASET_ROOT="$LOCAL_SHARDS_DIR"')
            dataset_env_lines.append("export WEBDATASET_PARTITION_BY=local")
            staging_block = (
                f"srun --export=ALL --kill-on-bad-exit=1 --ntasks={args.nodes} --ntasks-per-node=1 \\\n"
                '    bash -c \'rm -rf "$LOCAL_SHARDS_DIR" && mkdir -p "$LOCAL_SHARDS_DIR" && '
                'exec "$PRISM_DIR/.venv/bin/python" "$PRISM_DIR/scripts/stage_dataset_groups.py" '
                '--config "$DATASET_CONFIG" '
                '--groups "$DATASET_GROUPS" '
                '--dataset-root "$DATASET_SOURCE_ROOT" '
                '--local-dir "$LOCAL_SHARDS_DIR" '
                '--node-rank "$SLURM_NODEID" '
                '--num-nodes "$SLURM_NNODES" '
                f"--max-shards-per-dataset-per-node {args.stage_shards_per_dataset_per_node} "
                f"--max-shards-per-node {args.stage_max_shards_per_node}'\n"
            )
        else:
            dataset_env_lines.append(f"export DATASET_ROOT={source_root_expr}")
            dataset_env_lines.append("export WEBDATASET_PARTITION_BY=global")

    dataset_env_block = "\n".join(dataset_env_lines)

    # Shared (non-exclusive) jobs for fewer than 4 GPUs get a per-GPU share of
    # the node's CPUs and memory instead of holding the whole node.
    cpus_per_task = 16 * ngpus
    mem_gb = 48 * ngpus
    exclusive_line = "#SBATCH --exclusive\n" if ngpus == 4 else ""
    account_line = f"#SBATCH --account={args.account}\n" if args.account else ""

    script = f"""#!/bin/bash
#SBATCH --job-name={args.id}
#SBATCH --nodes={args.nodes}
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task={cpus_per_task}
#SBATCH --mem={mem_gb}G
#SBATCH --gres=gpu:h100:{ngpus}
{exclusive_line}{account_line}#SBATCH --partition={args.partition}
#SBATCH --time={args.time}
#SBATCH --output={logs_dir}/%x-%j.out
#SBATCH --error={logs_dir}/%x-%j.err

set -euo pipefail

cd "$SLURM_SUBMIT_DIR"
PRISM_DIR=$PWD
module -q load pytorch/2.11.0
source "$PRISM_DIR/.venv/bin/activate"

export PRISM_DIR
# Honour an HF_HOME exported at submit time (e.g. on /scratch; /home has a
# small quota). The Hub cache is always derived from it so an inherited
# HF_HUB_CACHE cannot point downloads at a different cache.
export HF_HOME="${{HF_HOME:-$PRISM_DIR/_local/huggingface}}"
export HF_HUB_CACHE="$HF_HOME/hub"
export HUGGINGFACE_HUB_CACHE="$HF_HUB_CACHE"
export PRISM_DATA_ROOT="${{PRISM_DATA_ROOT:-$PRISM_DIR/_local/data}}"
export HF_HUB_OFFLINE=1
export HF_HUB_DISABLE_PROGRESS_BARS=1
export WANDB_MODE=disabled
export USE_NATIVE_DDP=1
export DIST_BACKEND=nccl
export DIST_STRATEGY=ddp
export OMP_NUM_THREADS=4
{dataset_env_block}

MASTER_NODE=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1)
export MASTER_ADDR="${{MASTER_ADDR:-$MASTER_NODE}}"
export MASTER_PORT="${{MASTER_PORT:-29500}}"

nvidia-smi
{staging_block}
srun --export=ALL --kill-on-bad-exit=1 --ntasks={args.nodes} --ntasks-per-node=1 \\
    "$PRISM_DIR/.venv/bin/python" -m torch.distributed.run \\
        --nnodes={args.nodes} \\
        --nproc-per-node={ngpus} \\
        --rdzv-backend=c10d \\
        --rdzv-endpoint="$MASTER_ADDR:$MASTER_PORT" \\
        --rdzv-id="{args.id}-$SLURM_JOB_ID" \\
        -m src.train \\
        {overrides_str} "hydra.run.dir=$PRISM_DIR/outputs/$SLURM_JOB_NAME-$SLURM_JOB_ID"
"""

    script_path.write_text(script)
    os.chmod(script_path, 0o755)
    print(f"Topology: {args.nodes} node(s) x {ngpus} GPU(s) = {world_size} total ranks")
    print(f"Generated Run Script: {script_path}")

    if args.submit and not args.dry_run:
        cmd = ["sbatch"]
        if args.account:
            cmd.extend(["-A", args.account])
        cmd.append(str(script_path))
        result = subprocess.run(cmd, check=False, capture_output=True, text=True)
        if result.returncode != 0:
            print(result.stdout)
            print(result.stderr)
            return result.returncode
        print(result.stdout.strip())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
