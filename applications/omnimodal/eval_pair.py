"""Evaluate one completed 1,000-step omnimodal pair or specialist checkpoint."""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import torch
from omegaconf import OmegaConf

TASKS = {
    "crystal": ("alm_core", "alm_edit"),
    "time_series": ("scits_qa", "scits_forecast"),
    "dna": ("kegg_qa", "dream_expr"),
    "single_alm_core": ("alm_core",),
    "single_alm_edit": ("alm_edit",),
    "single_scits_qa": ("scits_qa",),
    "single_scits_forecast": ("scits_forecast",),
    "single_kegg_qa": ("kegg_qa",),
    "single_dream_expr": ("dream_expr",),
}


def build_commands(pair, checkpoint, config, output, data, scorer_python, potential):
    py = sys.executable
    base = ["--checkpoint", str(checkpoint), "--config", str(config)]
    tasks = TASKS[pair]
    commands = []
    if "alm_core" in tasks or "alm_edit" in tasks:
        source = Path(data.alm_root)
        cache = Path(data.alm_orb_cache)
    if "alm_core" in tasks:
        commands.append([py, "-m", "applications.omnimodal.eval_alm_property", *base,
                         "--source-root", str(source / "understanding/describe"),
                         "--cache-root", str(cache / "understanding/describe"),
                         "--dataset", "mp", "--property", "formation_energy_per_atom",
                         "--unit", "eV/atom", "--split", "validation", "--device", "xpu:0",
                         "--output", str(output / "alm-core.json")])
    if "alm_edit" in tasks:
        if not scorer_python or not potential:
            raise ValueError("Crystal evaluation requires a scorer Python and MatterSim potential")
        generated = []
        for task in ("atomtxt", "polymorph", "doping", "strain"):
            path = output / f"alm-edit-{task}.jsonl"
            generated.append(str(path))
            commands.append([
                py, "-m", "applications.omnimodal.generate_alm_bench", *base,
                "--source-root", str(source / "generation"), "--cache-root", str(cache / "generation"),
                "--task", task, "--device", "xpu:0", "--seed", "0", "--rows-per-cell", "8",
                "--num-samples", "8", "--diffusion-steps", "1000", "--output", str(path),
            ])
        commands.append([
            str(scorer_python), "-m", "applications.omnimodal.score_alm_bench",
            "--generations", *generated, "--potential", str(potential), "--device", "cpu",
            "--output", str(output / "alm-edit-table3.json"),
        ])
    if "scits_qa" in tasks or "scits_forecast" in tasks:
        root = Path(data.scits_root)
    if "scits_qa" in tasks:
        commands.append([py, "-m", "applications.timeseries.eval_scits_joint", *base, "--val-shards",
                         str(root / "text/val_shards"), "--device", "xpu:0",
                         "--output", str(output / "scits-qa.json")])
    if "scits_forecast" in tasks:
        commands.append([py, "-m", "applications.timeseries.eval_scits_numerical", *base, "--val-shards",
                         str(root / "numerical/val_shards"), "--device", "xpu:0",
                         "--output", str(output / "scits-numerical.json")])
    if "kegg_qa" in tasks:
        if not data.kegg_validation_root:
            raise ValueError("KEGG validation root is required")
        commands.append([py, "-m", "applications.bioreason.eval_kegg_aurora", "--ckpt", str(checkpoint),
                         "--config", str(config), "--data", str(data.kegg_validation_root),
                         "--train-data", str(data.kegg_root), "--output", str(output / "kegg.json")])
    if "dream_expr" in tasks:
        commands.append([py, "-m", "applications.omnimodal.eval_dream", *base, "--data", str(data.dream_root),
                         "--split", "val", "--device", "xpu:0", "--output", str(output / "dream.json")])
    return commands


def verify_results(pair, output):
    names = {
        "alm_core": "alm-core.json", "alm_edit": "alm-edit-table3.json",
        "scits_qa": "scits-qa.json", "scits_forecast": "scits-numerical.json",
        "kegg_qa": "kegg.json", "dream_expr": "dream.json",
    }
    results = {}
    for task in TASKS[pair]:
        name = names[task]
        result = json.loads((output / name).read_text())
        if result.get("complete") is False:
            raise ValueError(f"Incomplete evaluation: {name}")
        results[task] = result
    if "alm_core" in results and results["alm_core"]["metrics"]["valid_predictions"] == 0:
        raise ValueError("Core evaluation produced no valid predictions")
    if "alm_edit" in results:
        edit = results["alm_edit"]
        cells = edit["cells"]
        if (not edit["all_cells_present"] or len(cells) != 9
                or any(cell["expected"] != 64 for cell in cells.values())):
            raise ValueError("Edit evaluation does not contain eight rows and eight candidates per cell")
    if "scits_qa" in results and not results["scits_qa"]["selection"]["evaluated"]:
        raise ValueError("SciTS QA evaluation produced no records")
    if "scits_forecast" in results and any(
        results["scits_forecast"]["tasks"][task]["samples_evaluated"] == 0
        for task in ("forecasting", "imputation")
    ):
        raise ValueError("SciTS numerical evaluation is missing forecasting or imputation")
    if (("kegg_qa" in results and not results["kegg_qa"]["n"])
            or ("dream_expr" in results and not results["dream_expr"]["count"])):
        raise ValueError("DNA evaluation produced no records")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pair", choices=tuple(TASKS), required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--scorer-python", type=Path)
    parser.add_argument("--potential", type=Path)
    args = parser.parse_args(argv)
    run_dir = args.run_dir.resolve()
    checkpoint = run_dir / "checkpoints/step_final"
    config = run_dir / ".hydra/config.yaml"
    state = json.loads((checkpoint / "training_state.json").read_text())
    if state.get("step") != 1000 or not (checkpoint / "model.safetensors").is_file():
        raise ValueError("Expected a complete 1,000-step final checkpoint")
    cfg = OmegaConf.load(config)
    expected_presets = ((args.pair,) if args.pair.startswith("single_") else
                        (f"pair_{args.pair}_no_text", f"pair_{args.pair}_tulu3"))
    if cfg.data.mixture_preset not in expected_presets:
        raise ValueError("Checkpoint mixture does not match the requested pair")
    if not torch.xpu.is_available():
        raise RuntimeError("Pair evaluation requires an available XPU")
    if "alm_edit" in TASKS[args.pair] and (
        args.scorer_python is None or not args.scorer_python.is_file()
        or args.potential is None or not args.potential.is_file()
    ):
        raise FileNotFoundError("Crystal evaluation requires an existing scorer Python and potential")
    output = run_dir / "evaluation"
    commands = build_commands(args.pair, checkpoint, config, output, cfg.data, args.scorer_python, args.potential)
    output.mkdir(exist_ok=False)
    for command in commands:
        print(f"Running {command}", flush=True)
        if args.scorer_python is not None and command[0] == str(args.scorer_python):
            env = dict(os.environ)
            env["PYTHONPATH"] = str(Path(__file__).resolve().parents[2])
            subprocess.run(command, check=True, env=env)
        else:
            subprocess.run(command, check=True)
    verify_results(args.pair, output)
    (output / "complete.json").write_text(json.dumps({"pair": args.pair, "checkpoint_step": 1000}) + "\n")


if __name__ == "__main__":
    main()
