#!/usr/bin/env python3
"""Compare SciTS forecast runs: training curves and held-out checkpoint scores.

    python3 tools/plot_scits_runs.py --out comparison.png \\
        --run "OLMo-1B=outputs/SCITS-FULL-OLMO1B-2K-<job>" \\
        --run "Nemotron 3 Omni=outputs/SCITS-FULL-NEMO3OMNI-2K-<job>"

Each run directory is a PRISM Hydra run dir. The tool reads:
  train.log   `Step N: Loss X ...` and the following
              `[LOSS] text=... | time_series=...` breakdown (one rank's current
              micro-batch, so noisy; plotted with a moving average)
  eval/step_<N>/summary.json   from tools/eval_scits_forecast.py

It writes one PNG (four panels: total loss, time_series pinball loss, held-out
skill_vs_last, held-out coverage80) and prints a table of the held-out scores.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

STEP_RE = re.compile(r"\] - Step (\d+): Loss ([\d.]+)")
LOSS_RE = re.compile(r"\[LOSS\] .*?time_series=([\d.]+)")


def read_train_log(path: Path) -> tuple[list[int], list[float], list[float]]:
    steps, total, ts = [], [], []
    pending = None
    for line in path.read_text(errors="replace").splitlines():
        m = STEP_RE.search(line)
        if m:
            pending = (int(m.group(1)), float(m.group(2)))
            continue
        if pending is not None:
            m = LOSS_RE.search(line)
            if m:
                if not steps or pending[0] > steps[-1]:  # first logging rank only
                    steps.append(pending[0])
                    total.append(pending[1])
                    ts.append(float(m.group(1)))
                pending = None
    return steps, total, ts


def read_evals(run_dir: Path) -> list[dict]:
    rows = []
    for summary in sorted((run_dir / "eval").glob("step_*/summary.json")):
        overall = json.loads(summary.read_text())["overall"]
        rows.append({"step": int(summary.parent.name.split("_")[-1]), **overall})
    return sorted(rows, key=lambda r: r["step"])


def smooth(values: list[float], window: int) -> list[float]:
    out, acc = [], []
    for v in values:
        acc.append(v)
        if len(acc) > window:
            acc.pop(0)
        out.append(sum(acc) / len(acc))
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--run", action="append", required=True, help="LABEL=RUN_DIR (repeatable)")
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--smooth", type=int, default=10, help="Moving-average window (log points)")
    args = p.parse_args()

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    (ax_tot, ax_ts), (ax_skill, ax_cov) = axes
    for spec in args.run:
        label, run_dir = spec.split("=", 1)
        run_dir = Path(run_dir)
        steps, total, ts = read_train_log(run_dir / "train.log")
        line, = ax_tot.plot(steps, smooth(total, args.smooth), label=label)
        color = line.get_color()
        ax_tot.plot(steps, total, color=color, alpha=0.15, lw=0.6)
        ax_ts.plot(steps, smooth(ts, args.smooth), color=color, label=label)
        ax_ts.plot(steps, ts, color=color, alpha=0.15, lw=0.6)
        evals = read_evals(run_dir)
        if evals:
            es = [r["step"] for r in evals]
            ax_skill.plot(es, [r["skill_vs_last"] for r in evals], "o-", color=color, label=label)
            ax_cov.plot(es, [r["coverage80"] for r in evals], "o-", color=color, label=label)
        print(f"\n=== {label}: {run_dir}  ({len(steps)} log points, last step {steps[-1] if steps else '-'})")
        if evals:
            cols = ["step", "n", "smae", "smae_mean", "smae_last", "pinball", "coverage80", "skill_vs_last"]
            print("  " + "  ".join(f"{c:>11}" for c in cols))
            for r in evals:
                print("  " + "  ".join(f"{r[c]:>11.4f}" if isinstance(r[c], float) else f"{r[c]:>11}" for c in cols))
        else:
            print("  (no eval/step_*/summary.json yet)")

    ax_tot.set(title="Training loss (total)", xlabel="step")
    ax_ts.set(title="Training time_series pinball loss", xlabel="step")
    ax_skill.axhline(0, color="0.5", lw=0.8, ls="--")
    ax_skill.set(title="Held-out skill vs last-value (higher is better)", xlabel="checkpoint step")
    ax_cov.axhline(0.8, color="0.5", lw=0.8, ls="--")
    ax_cov.set(title="Held-out coverage80 (target 0.8)", xlabel="checkpoint step")
    for ax in axes.flat:
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)
    fig.tight_layout()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=110)
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
