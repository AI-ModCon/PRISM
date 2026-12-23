#!/usr/bin/env python3
"""Numerical vs. text held-out loss for the SciTS task-mixture sweep.

Pipeline (each step is a subcommand; ``all`` runs them in order):

``select``
    For every run of ``--sweep-id`` read ``outputs/<ID>/<date>/<time>/checkpoints/perf.jsonl``,
    keep the combined ``held_out_validation`` eval records at steps that have a saved
    ``step_N`` checkpoint (latest record wins for duplicated steps), and select the
    checkpoint with the lowest finite loss across the entire run. Ties select the
    earliest step. Evals without a saved checkpoint are not selection candidates.

``eval``
    Run ``eval_task_val_loss.py`` on every selected checkpoint (writes
    ``<ckpt>/task_val_loss.json``), one worker process per GPU (``ZE_AFFINITY_MASK``).

``plot``
    Plot numerical vs. text held-out loss across matched text rates (TEXT0..TEXT100) for
    each adaptation method (BACKBONE / ENCODER / PROJECTOR), Qwen3 and OLMo on the
    same axes. A second row zooms in on the mixed-task (25/50/75% text) runs.
    Colors identify models; marker shapes identify training sampling mixtures.
    Numerical loss is normalized pinball loss (dimensionless); text loss is
    answer-token cross-entropy (nats/token). Both are averaged over eval batches.
    Also writes a CSV/JSON summary.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
EVAL_SCRIPT = REPO_ROOT / "applications" / "timeseries" / "eval_task_val_loss.py"

DEFAULT_SWEEP_ID = "scits-task-mixture-v1"
DEFAULT_OUT_DIR = REPO_ROOT / "scaling-studies" / "results"
RESULT_NAME = "task_val_loss.json"
SELECTION_METHOD = "lowest_held_out_validation"
NUM_TASK = "scits_numerical"
TEXT_TASK = "scits_text"

RUN_RE = re.compile(
    r"^PRISM-(?P<model>.+?)-SCITS-TASK-MIXTURE-(?P<method>BACKBONE|ENCODER|PROJECTOR)"
    r"-TEXT(?P<rate>\d+)-s(?P<seed>\d+)-(?P<sweep>.+)$"
)
MODEL_LABELS = {"QWEN3-0-6B": "Qwen3-0.6B", "OLMO-1B": "OLMo-1B"}
MODEL_STYLE = {
    "QWEN3-0-6B": {"color": "tab:blue", "marker": "o"},
    "OLMO-1B": {"color": "tab:orange", "marker": "s"},
}
METHODS = ("BACKBONE", "ENCODER", "PROJECTOR")
RATE_MARKERS = {0: "o", 25: "^", 50: "s", 75: "D", 100: "X"}
X_LABEL = "Numerical: normalized pinball loss (dimensionless)"
Y_LABEL = "Text: answer-token cross-entropy (nats/token)"


# --------------------------------------------------------------------------- select

def find_runs(outputs: Path, sweep_id: str) -> list[dict]:
    runs = []
    for run_dir in sorted(outputs.glob(f"*-{sweep_id}")):
        m = RUN_RE.match(run_dir.name)
        if not m or m["sweep"] != sweep_id:
            continue
        perf_files = sorted(run_dir.glob("*/*/checkpoints/perf.jsonl"))
        if not perf_files:
            print(f"[select] no perf.jsonl under {run_dir}", file=sys.stderr)
            continue
        # Multiple launches of the same ID: use the most recent one.
        perf = perf_files[-1]
        runs.append({
            "run_id": run_dir.name,
            "model": m["model"],
            "method": m["method"],
            "text_rate": int(m["rate"]),
            "seed": int(m["seed"]),
            "perf": perf,
            "ckpt_root": perf.parent,
        })
    return runs


def read_val_losses(perf: Path, loss_source: str = "held_out_validation") -> dict[int, float]:
    """step -> loss for combined held-out validation evals; later records override earlier."""
    losses: dict[int, float] = {}
    with perf.open() as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if rec.get("event") != "eval" or rec.get("loss_source") != loss_source:
                continue
            loss = rec.get("loss")
            if loss is None or rec.get("step") is None:
                continue
            losses[int(rec["step"])] = float(loss)
    return losses


def saved_checkpoints(ckpt_root: Path) -> dict[int, Path]:
    out = {}
    for d in ckpt_root.glob("step_*"):
        m = re.fullmatch(r"step_(\d+)", d.name)
        if m and d.is_dir():
            out[int(m.group(1))] = d
    return out


def best_checkpoint(series: list[tuple[int, float]]) -> int:
    """Select the lowest finite loss, breaking ties by earliest step."""
    candidates = [(step, loss) for step, loss in series if math.isfinite(loss)]
    if not candidates:
        raise ValueError("No finite held-out validation losses at saved checkpoints")
    return min(candidates, key=lambda item: (item[1], item[0]))[0]


def select(args) -> list[dict]:
    runs = find_runs(args.outputs, args.sweep_id)
    if not runs:
        raise SystemExit(f"no runs found for sweep {args.sweep_id!r} under {args.outputs}")
    selections = []
    for run in runs:
        losses = read_val_losses(run["perf"])
        ckpts = saved_checkpoints(run["ckpt_root"])
        series = sorted((s, l) for s, l in losses.items() if s in ckpts)
        if not series:
            print(f"[select] {run['run_id']}: no eval at a saved checkpoint; skipping", file=sys.stderr)
            continue
        step = best_checkpoint(series)
        sel = {
            "run_id": run["run_id"],
            "model": run["model"],
            "method": run["method"],
            "text_rate": run["text_rate"],
            "seed": run["seed"],
            "perf": str(run["perf"]),
            "checkpoint": str(ckpts[step]),
            "step": step,
            "selection_method": SELECTION_METHOD,
            "last_checkpoint_step": max(ckpts),
            "combined_val_loss": dict(series)[step],
            "val_series": [[s, l] for s, l in series],
        }
        selections.append(sel)
        print(f"[select] {run['run_id']}: step_{step} "
              f"(minimum loss={losses[step]:.6g}, last ckpt step_{max(ckpts)})")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    path = args.out_dir / f"{args.sweep_id}_early_stop_selection.json"
    path.write_text(json.dumps({"sweep_id": args.sweep_id, "selection_method": SELECTION_METHOD,
                                "runs": selections}, indent=2))
    print(f"[select] wrote {path}")
    return selections


def load_selection(args) -> list[dict]:
    path = args.out_dir / f"{args.sweep_id}_early_stop_selection.json"
    if not path.exists():
        return select(args)
    selection = json.loads(path.read_text())
    if selection.get("selection_method") != SELECTION_METHOD:
        print("[select] Replacing selections made with the superseded stopping rule")
        return select(args)
    return selection["runs"]


# --------------------------------------------------------------------------- eval

def parse_gpus(spec: str) -> list[str]:
    gpus = []
    for part in spec.split(","):
        part = part.strip()
        if re.fullmatch(r"\d+-\d+", part):
            a, b = map(int, part.split("-"))
            if a > b:
                raise ValueError(f"GPU range must be ascending: {part!r}")
            gpus.extend(str(i) for i in range(a, b + 1))
        elif part.isdecimal():
            gpus.append(part)
        else:
            raise ValueError(f"Invalid GPU specification: {spec!r}")
    if len(set(map(int, gpus))) != len(gpus):
        raise ValueError(f"Duplicate GPU in specification: {spec!r}")
    return gpus


def run_evals(args) -> None:
    selections = load_selection(args)
    pending = [s["checkpoint"] for s in selections
               if args.overwrite or not (Path(s["checkpoint"]) / RESULT_NAME).exists()]
    print(f"[eval] {len(selections) - len(pending)} cached, {len(pending)} to evaluate")
    if not pending:
        return
    gpus = parse_gpus(args.gpus)
    log_dir = args.out_dir / "eval_logs"
    log_dir.mkdir(parents=True, exist_ok=True)

    queue = list(pending)
    active: dict[str, tuple[subprocess.Popen, str, object]] = {}
    failures = []
    while queue or active:
        for gpu in gpus:
            if gpu in active or not queue:
                continue
            ckpt = queue.pop(0)
            run_id = Path(ckpt).parents[3].name
            cmd = [sys.executable, str(EVAL_SCRIPT), "--checkpoint", ckpt,
                   "--batch-size", str(args.batch_size)]
            if args.max_batches:
                cmd += ["--max-batches", str(args.max_batches)]
            if args.overwrite:
                cmd.append("--overwrite")
            env = dict(os.environ, ZE_AFFINITY_MASK=gpu, CUDA_VISIBLE_DEVICES=gpu)
            log = open(log_dir / f"{run_id}_{Path(ckpt).name}.log", "w")
            proc = subprocess.Popen(cmd, cwd=REPO_ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
            active[gpu] = (proc, ckpt, log)
            print(f"[eval] gpu {gpu}: {run_id}/{Path(ckpt).name}")
        time.sleep(5)
        for gpu, (proc, ckpt, log) in list(active.items()):
            if proc.poll() is None:
                continue
            log.close()
            del active[gpu]
            status = "ok" if proc.returncode == 0 else f"FAILED rc={proc.returncode}"
            if proc.returncode != 0:
                failures.append(ckpt)
            print(f"[eval] gpu {gpu} done ({status}): {ckpt}")
    if failures:
        raise SystemExit(f"[eval] {len(failures)} checkpoint(s) failed; see {log_dir}")


# --------------------------------------------------------------------------- plot

def collect(selections: list[dict]) -> list[dict]:
    rows = []
    for s in selections:
        result = Path(s["checkpoint"]) / RESULT_NAME
        if not result.exists():
            raise FileNotFoundError(f"Missing {result}; run the eval step before plotting")
        tasks = json.loads(result.read_text())["tasks"]
        for task in (NUM_TASK, TEXT_TASK):
            metrics = tasks.get(task)
            if not isinstance(metrics, dict) or not isinstance(metrics.get("loss"), (int, float)):
                raise ValueError(f"{result}: missing loss for {task}")
            if not math.isfinite(metrics["loss"]) or metrics.get("nonfinite_batches", 0):
                raise ValueError(f"{result}: nonfinite validation loss or batches for {task}")
        rows.append({
            "model": s["model"], "method": s["method"], "text_rate": s["text_rate"],
            "seed": s["seed"], "step": s["step"],
            "selection_method": s["selection_method"],
            "numerical_loss": tasks.get(NUM_TASK, {}).get("loss"),
            "text_loss": tasks.get(TEXT_TASK, {}).get("loss"),
            "numerical_samples": tasks.get(NUM_TASK, {}).get("samples"),
            "text_samples": tasks.get(TEXT_TASK, {}).get("samples"),
            "combined_val_loss": s["combined_val_loss"],
            "checkpoint": s["checkpoint"], "run_id": s["run_id"],
        })
    return sorted(rows, key=lambda r: (r["method"], r["model"], r["text_rate"]))


def _draw(ax, rows: list[dict], method: str, log: bool, mixed_only: bool = False) -> None:
    by_model = defaultdict(list)
    for r in rows:
        if r["method"] == method and r["numerical_loss"] is not None and r["text_loss"] is not None:
            if mixed_only and r["text_rate"] not in (25, 50, 75):
                continue
            by_model[r["model"]].append(r)
    for model, pts in sorted(by_model.items()):
        pts.sort(key=lambda r: r["text_rate"])
        style = MODEL_STYLE.get(model, {})
        xs = [p["numerical_loss"] for p in pts]
        ys = [p["text_loss"] for p in pts]
        ax.plot(xs, ys, "-", color=style.get("color"), alpha=0.5, lw=1.2)
        for p in pts:
            ax.scatter(p["numerical_loss"], p["text_loss"], color=style.get("color"),
                       marker=RATE_MARKERS[p["text_rate"]], s=65, edgecolors="white",
                       linewidths=0.6, zorder=3)
        if mixed_only:
            left = model == "OLMO-1B"
            for i, p in enumerate(sorted(pts, key=lambda p: p["text_loss"], reverse=True)):
                ax.annotate(
                    f"{p['text_rate']}% text\nstep {p['step']}",
                    (p["numerical_loss"], p["text_loss"]),
                    xytext=(0.02 if left else 0.98, 0.85 - 0.32 * i),
                    textcoords="axes fraction", ha="left" if left else "right",
                    va="center", fontsize=8, color=style.get("color"),
                    bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.85},
                    arrowprops={"arrowstyle": "-", "color": style.get("color"),
                                "linewidth": 0.7},
                )
    if log:
        ax.set_xscale("log")
        ax.set_yscale("log")
    if mixed_only:
        ax.margins(x=0.35, y=0.3)
    ax.set_title(f"{method.capitalize()} - "
                 + ("25/50/75% text detail (linear)" if mixed_only else "all mixtures"))
    ax.set_xlabel(X_LABEL)
    ax.set_ylabel(Y_LABEL)
    ax.grid(True, which="both", alpha=0.3)


def _figure_legends(fig) -> None:
    from matplotlib.lines import Line2D

    model_handles = [
        Line2D([], [], color=style["color"], linewidth=2, label=MODEL_LABELS[model])
        for model, style in MODEL_STYLE.items()
    ]
    fig.legend(handles=model_handles, loc="upper center", bbox_to_anchor=(0.5, 0.96),
               ncol=2, frameon=False)
    rate_handles = [
        Line2D([], [], color="0.35", marker=marker, linestyle="none", markersize=8,
               label=f"{rate}% text / {100 - rate}% numerical")
        for rate, marker in RATE_MARKERS.items()
    ]
    fig.legend(handles=rate_handles, loc="lower center", bbox_to_anchor=(0.5, 0.01),
               ncol=2, fontsize=8, title="Training task sampling mixture (not validation split)")
    fig.text(0.5, 0.135, "Both losses: mean over eval batches. Numerical targets are "
             "centered/scaled by history statistics.\n"
             "Lines connect increasing text sampling rates; points are not jittered.",
             ha="center", fontsize=8)


def plot(args) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = collect(load_selection(args))
    if not rows:
        raise SystemExit("[plot] no task_val_loss.json results found")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{args.sweep_id}_num_vs_text_loss"

    with (args.out_dir / f"{stem}.csv").open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    (args.out_dir / f"{stem}.json").write_text(json.dumps(rows, indent=2))

    methods = [m for m in METHODS if any(r["method"] == m for r in rows)]
    for method in methods:
        fig, axes = plt.subplots(2, 1, figsize=(8, 11))
        _draw(axes[0], rows, method, args.log)
        _draw(axes[1], rows, method, False, mixed_only=True)
        fig.suptitle(f"{args.sweep_id}: lowest held-out validation checkpoint", fontsize=9)
        _figure_legends(fig)
        fig.tight_layout(rect=(0, 0.18, 1, 0.92), h_pad=3)
        out = args.out_dir / f"{stem}_{method.lower()}.png"
        fig.savefig(out, dpi=150)
        plt.close(fig)
        print(f"[plot] wrote {out}")

    fig, axes = plt.subplots(2, len(methods), figsize=(6.5 * len(methods), 11), squeeze=False)
    for ax, method in zip(axes[0], methods):
        _draw(ax, rows, method, args.log)
    for ax, method in zip(axes[1], methods):
        _draw(ax, rows, method, False, mixed_only=True)
    fig.suptitle(f"{args.sweep_id}: numerical vs. text held-out loss at "
                 "lowest held-out validation checkpoints", fontsize=10)
    _figure_legends(fig)
    fig.tight_layout(rect=(0, 0.18, 1, 0.92), h_pad=3)
    out = args.out_dir / f"{stem}_all_methods.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"[plot] wrote {out}")


# --------------------------------------------------------------------------- cli

def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=["select", "eval", "plot", "all"], nargs="?", default="all")
    p.add_argument("--sweep-id", default=DEFAULT_SWEEP_ID)
    p.add_argument("--outputs", type=Path, default=REPO_ROOT / "outputs")
    p.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    p.add_argument("--gpus", default="0-11", help="GPU ids for eval workers, e.g. '0-11' or '0,1'")
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--max-batches", type=int, help="cap eval batches per task (default: full split)")
    p.add_argument("--overwrite", action="store_true", help="recompute existing task_val_loss.json")
    p.add_argument("--linear", dest="log", action="store_false",
                   help="linear axes (default: log, since TEXT0 text loss is ~10x the rest)")
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    args.outputs = args.outputs.resolve()
    args.out_dir = args.out_dir.resolve()
    if args.command in ("select", "all"):
        select(args)
    if args.command in ("eval", "all"):
        run_evals(args)
    if args.command in ("plot", "all"):
        plot(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
