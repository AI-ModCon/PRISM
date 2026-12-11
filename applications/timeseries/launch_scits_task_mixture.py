#!/usr/bin/env python3
"""Launch SciTS text/numerical mixture cells using existing weighted-source loading."""

from __future__ import annotations

import argparse
import json
import shlex
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tools._launch_common import lookup_experiment

CATALOG = ROOT / "experiments/LLM_timeseries_scaling.yaml"
DATA_CONFIG = ROOT / "src/conf/data/scits_task_mixture.yaml"
BACKBONES = {"qwen": "PRISM-QWEN3-0-6B", "olmo": "PRISM-OLMO-1B"}


def _choices(value: str, allowed: set[str]) -> list[str]:
    values = value.split(",")
    if not values or len(values) != len(set(values)) or not set(values) <= allowed:
        raise ValueError(f"Expected distinct comma-separated values from {sorted(allowed)}")
    return values


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", required=True, type=Path)
    parser.add_argument("--backbones", default="qwen,olmo")
    parser.add_argument("--regimes", default="PROJECTOR,ENCODER,BACKBONE")
    parser.add_argument("--text-percent", default="0,25,50,75,100")
    parser.add_argument("--seeds", default="0")
    parser.add_argument("--sweep-id", default="scits-task-mixture-v1")
    parser.add_argument("--nodes", type=int, default=1)
    parser.add_argument("--queue", default="R8914313")
    parser.add_argument("--project", default="GenesisHackathonOct26")
    parser.add_argument("--walltime", default="12:00:00")
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--print", action="store_true")
    action.add_argument("--dry-run", action="store_true")
    action.add_argument("--submit", action="store_true")
    args, extra = parser.parse_known_args(argv)
    if extra and extra[0] == "--":
        extra = extra[1:]
    reserved = {
        "--dataset-root", "--dataset-config", "--dataset-groups", "--webdataset-dir",
        "--val-shards-dir", "--finite-webdataset", "--file", "--design", "--id",
    }
    for token in extra:
        key = token.split("=", 1)[0]
        if key in reserved or key.lstrip("+") in {
            "exp.scits_text_fraction", "exp.scits_numerical_fraction", "system.seed", "exp.sweep_id",
        }:
            parser.error(f"Study-controlled argument cannot be overridden: {key}")
    try:
        backbones = _choices(args.backbones, set(BACKBONES))
        regimes = _choices(args.regimes, {"PROJECTOR", "ENCODER", "BACKBONE"})
        percentages = _choices(args.text_percent, {"0", "25", "50", "75", "100"})
        seeds = [int(seed) for seed in args.seeds.split(",")]
        if len(seeds) != len(set(seeds)) or any(seed < 0 for seed in seeds):
            raise ValueError("Seeds must be distinct nonnegative integers")
        if args.nodes < 1:
            raise ValueError("Nodes must be positive")
        if not args.sweep_id or any(char not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_." for char in args.sweep_id):
            raise ValueError("sweep-id must contain only letters, digits, '-', '_', or '.'")
        dataset_root = args.dataset_root.resolve()
        for task in ("text", "numerical"):
            manifest = json.loads((dataset_root / task / "manifest.json").read_text())
            if manifest["train_samples"] <= 0 or manifest["val_samples"] <= 0:
                raise ValueError(f"{task} needs nonempty training and validation splits")
        validation = dataset_root / "val_shards"
        if not any(validation.glob("*.tar")):
            raise ValueError(f"No shared validation shards under {validation}")
    except (ValueError, OSError, KeyError) as exc:
        parser.error(str(exc))
    commands = []
    for backbone in backbones:
        for regime in regimes:
            for percentage in percentages:
                design = f"{BACKBONES[backbone]}-SCITS-TASK-MIXTURE-{regime}-TEXT{percentage}"
                _, _, overrides = lookup_experiment(CATALOG, design)
                if overrides["+exp.scits_text_fraction"] != int(percentage) / 100:
                    parser.error(f"Catalog fraction disagrees with variant ID: {design}")
                if overrides["+exp.scits_numerical_fraction"] != 1 - int(percentage) / 100:
                    parser.error(f"Catalog numerical fraction disagrees with variant ID: {design}")
                for seed in seeds:
                    command = [
                        sys.executable, str(ROOT / "tools/launch_aurora_web.py"),
                        "--file", str(CATALOG), "--design", design,
                        "--id", f"{design}-s{seed}-{args.sweep_id}",
                        "--dataset-config", str(DATA_CONFIG),
                        "--dataset-root", str(dataset_root),
                        "--dataset-groups", f"scits_text{percentage}",
                        "--val-shards-dir", str(validation),
                        "--nodes", str(args.nodes), "--queue", args.queue,
                        "--project", args.project,
                        "--walltime", args.walltime, "--batch", "--use-shared-venv",
                        f"system.seed={seed}", f"exp.sweep_id={args.sweep_id}",
                    ]
                    if args.dry_run:
                        command.append("--dry-run")
                    commands.append(command + extra)
    for command in commands:
        print(shlex.join(command), flush=True)
        if args.submit or args.dry_run:
            subprocess.run(command, cwd=ROOT, check=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())