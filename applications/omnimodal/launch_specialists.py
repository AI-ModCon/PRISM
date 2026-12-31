#!/usr/bin/env python3
"""Launch single-task PRISM specialists and within-modality 2-task baselines on Aurora.

Covers the 6 single-task specialists (ALM Core, ALM Edit, SCITS QA, SCITS
forecast, KEGG QA, DREAM expression) and the 3 within-modality 2-task baselines
(crystal, time_series, dna; one projector per modality).

Examples:
  # Preview all 6 single-task specialist qsub commands (maximal-frozen):
  python applications/omnimodal/launch_specialists.py --group single_task --print

  # Dry-run all 3 two-task baselines (preflight + write per-cell manifests):
  python applications/omnimodal/launch_specialists.py --group two_task \\
    --regimes maximal_frozen,lora --dry-run --manifest-dir /tmp/omnimodal-manifests

  # Submit all 9 cells (6 single-task + 3 two-task) to Aurora:
  python applications/omnimodal/launch_specialists.py --group all \\
    --regimes maximal_frozen --seeds 42 --project <allocation> --queue prod \\
    --walltime 06:00:00 --submit
"""

from __future__ import annotations

import argparse
import json
import re
import shlex
import subprocess
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from applications.omnimodal.launch_omnimodal import (
    DEFAULT_CATALOG,
    DEFAULT_MIXTURE,
    REGIME_TO_VARIANT,
    build_hydra_overrides,
    build_run_manifest,
    run_preflight,
)

SINGLE_TASK_PRESETS: tuple[str, ...] = (
    "single_alm_core",
    "single_alm_edit",
    "single_scits_qa",
    "single_scits_forecast",
    "single_kegg_qa",
    "single_dream_expr",
)

TWO_TASK_PRESETS: tuple[str, ...] = (
    "pair_crystal",
    "pair_time_series",
    "pair_dna",
)

PRESET_GROUPS: dict[str, tuple[str, ...]] = {
    "single_task": SINGLE_TASK_PRESETS,
    "two_task": TWO_TASK_PRESETS,
    "all": SINGLE_TASK_PRESETS + TWO_TASK_PRESETS,
}

DEFAULT_JOB_SCRIPT = REPO_ROOT / "applications/omnimodal/submit_omnimodal_aurora.sh"
_SLUG_RE = re.compile(r"^[A-Za-z0-9._-]+$")


def _parse_distinct(value: str, allowed: set[str], label: str) -> list[str]:
    items = [item.strip() for item in value.split(",") if item.strip()]
    if not items or len(items) != len(set(items)) or not set(items) <= allowed:
        raise ValueError(
            f"{label} must be distinct comma-separated values from {sorted(allowed)}, got {value!r}"
        )
    return items


def _parse_seeds(value: str) -> list[int]:
    try:
        seeds = [int(s.strip()) for s in value.split(",") if s.strip()]
    except ValueError as exc:
        raise ValueError(f"seeds must be comma-separated integers, got {value!r}") from exc
    if not seeds or len(seeds) != len(set(seeds)) or any(s < 0 for s in seeds):
        raise ValueError(f"seeds must be distinct nonnegative integers, got {value!r}")
    return seeds


def _pbs_job_name(preset: str, regime: str, seed: int) -> str:
    # PBS job names are capped at 15 chars on some sites; keep readable and distinct.
    short_preset = preset.replace("single_", "s_").replace("pair_", "p_")
    short_regime = {"maximal_frozen": "frz", "lora": "lor", "smoke": "smk"}[regime]
    return f"pr-{short_preset}-{short_regime}-s{seed}"


def build_specialist_cells(
    *,
    presets: list[str],
    regimes: list[str],
    seeds: list[int],
    scale: str = "1b",
    sweep_id: str = "omnimodal-specialists-v1",
    project: str | None = None,
    queue: str = "prod",
    walltime: str = "06:00:00",
    nodes: int = 1,
    output_root: str | None = None,
    job_script: Path = DEFAULT_JOB_SCRIPT,
    catalog_path: Path = DEFAULT_CATALOG,
    mixture_path: Path = DEFAULT_MIXTURE,
) -> list[dict[str, Any]]:
    """Build validated launch cells and PBS qsub commands for every (preset, regime, seed)."""
    if not sweep_id or not _SLUG_RE.fullmatch(sweep_id):
        raise ValueError(f"sweep_id must match [A-Za-z0-9._-]+, got {sweep_id!r}")
    if type(nodes) is not int or nodes < 1:
        raise ValueError(f"nodes must be a positive integer, got {nodes!r}")
    if not re.fullmatch(r"\d{2}:\d{2}:\d{2}", walltime):
        raise ValueError(f"walltime must have HH:MM:SS format, got {walltime!r}")

    cells: list[dict[str, Any]] = []
    for preset in presets:
        for regime in regimes:
            for seed in seeds:
                variant_id, overrides, hydra_cli = build_hydra_overrides(
                    preset=preset,
                    regime=regime,
                    seed=seed,
                    scale=scale,
                    catalog_path=catalog_path,
                    mixture_path=mixture_path,
                )
                run_tag = f"{sweep_id}-{preset}-{regime}-s{seed}"
                env_pairs = [
                    f"REGIME={regime}",
                    f"PRESET={preset}",
                    f"SEED={seed}",
                    f"SCALE={scale}",
                    f"RUN_TAG={run_tag}",
                ]
                if output_root is not None:
                    env_pairs.append(f"PRISM_OUTPUT_ROOT={output_root}")

                cmd = ["qsub", "-N", _pbs_job_name(preset, regime, seed)]
                if project:
                    cmd.extend(["-A", project])
                cmd.extend([
                    "-q", queue,
                    "-l", f"select={nodes}",
                    "-l", f"walltime={walltime}",
                    "-v", ",".join(env_pairs),
                    str(job_script),
                ])
                cells.append({
                    "preset": preset,
                    "regime": regime,
                    "seed": seed,
                    "scale": scale,
                    "variant_id": variant_id,
                    "run_tag": run_tag,
                    "hydra_overrides": overrides,
                    "hydra_cli": hydra_cli,
                    "command": cmd,
                })
    return cells


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument(
        "--group",
        choices=sorted(PRESET_GROUPS),
        default="all",
        help="Preset group: single_task (6), two_task (3), or all (9)",
    )
    selection.add_argument(
        "--presets",
        help="Explicit comma-separated subset of specialist/2-task presets",
    )
    parser.add_argument("--regimes", default="maximal_frozen", help="Comma-separated regimes")
    parser.add_argument("--seeds", default="42", help="Comma-separated nonnegative integer seeds")
    parser.add_argument("--scale", default="1b")
    parser.add_argument("--sweep-id", default="omnimodal-specialists-v1")
    parser.add_argument("--project", default=None, help="PBS allocation/project (required for --submit)")
    parser.add_argument("--queue", default="prod")
    parser.add_argument("--walltime", default="06:00:00")
    parser.add_argument("--nodes", type=int, default=1)
    parser.add_argument("--output-root", default=None, help="Optional PRISM_OUTPUT_ROOT override")
    parser.add_argument("--backbone-dir", type=Path, default=None)
    parser.add_argument("--csp-dir", type=Path, default=None)
    parser.add_argument("--manifest-dir", type=Path, default=None, help="Write per-cell run manifests here")

    action = parser.add_mutually_exclusive_group()
    action.add_argument("--print", dest="do_print", action="store_true", help="Print qsub commands only")
    action.add_argument("--dry-run", action="store_true", help="Run offline preflight and print qsub commands")
    action.add_argument("--submit", action="store_true", help="Run preflight then submit every cell via qsub")
    args = parser.parse_args(argv)

    try:
        allowed_presets = set(PRESET_GROUPS["all"])
        presets = (
            _parse_distinct(args.presets, allowed_presets, "presets")
            if args.presets
            else list(PRESET_GROUPS[args.group])
        )
        regimes = _parse_distinct(args.regimes, set(REGIME_TO_VARIANT), "regimes")
        seeds = _parse_seeds(args.seeds)
        if args.submit and not args.project:
            raise ValueError("--submit requires --project <allocation>")
        cells = build_specialist_cells(
            presets=presets,
            regimes=regimes,
            seeds=seeds,
            scale=args.scale,
            sweep_id=args.sweep_id,
            project=args.project,
            queue=args.queue,
            walltime=args.walltime,
            nodes=args.nodes,
            output_root=args.output_root,
        )
    except ValueError as exc:
        parser.error(str(exc))

    if args.dry_run or args.submit or args.manifest_dir is not None:
        preflight_by_preset: dict[str, dict[str, Any]] = {}
        for preset in presets:
            pf = run_preflight(
                preset=preset,
                backbone_dir=args.backbone_dir,
                csp_dir=args.csp_dir,
            )
            if not pf["ok"]:
                for err in pf["errors"]:
                    print(f"PREFLIGHT ERROR [{preset}]: {err}", file=sys.stderr)
                return 1
            preflight_by_preset[preset] = pf

        if args.manifest_dir is not None:
            args.manifest_dir.mkdir(parents=True, exist_ok=True)
            for cell in cells:
                manifest = build_run_manifest(
                    preset=cell["preset"],
                    regime=cell["regime"],
                    seed=cell["seed"],
                    scale=cell["scale"],
                    preflight=preflight_by_preset[cell["preset"]],
                )
                manifest["sweep_id"] = args.sweep_id
                manifest["run_tag"] = cell["run_tag"]
                manifest["qsub_command"] = cell["command"]
                out_path = args.manifest_dir / f"{cell['run_tag']}.json"
                out_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    for cell in cells:
        print(shlex.join(cell["command"]), flush=True)
        if args.submit:
            subprocess.run(cell["command"], cwd=REPO_ROOT, check=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
