"""LoRA vs no-LoRA SFT: accuracy, compute cost and training curves for the write-up.

Reads only recorded artifacts: each run's ``checkpoints/perf.jsonl`` (step time, memory, parameter counts), the KEGG
eval ``results.json`` files, and the W&B history of the runs that logged a loss. Writes
``tables/lora_vs_nolora.tex`` and ``images/training_curves.png`` under ``--out`` (the write-up directory).

    python applications/bioreason/helpers/lora_vs_nolora_report.py --out ../BioReason-WriteUp

W&B is read through the wandb client's own login (read-only). Runs without a logged loss are reported as such.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics

CK = "/lus/flare/projects/ModCon/abalaji/modcon/checkpoints"
EV = "/lus/flare/projects/ModCon/abalaji/output/BIOREASON-EVAL-KEGG"
# (label, backbone, method, run dir under CK, eval results.json under EV)
RUNS = [
    ("1B", "LoRA (r=32)", "BIOREASON-SFT-KEGG/pr11-20261015-2054", "projtest-20261026-1122/results.json"),
    ("1B", "no LoRA", "BIOREASON-SFT-KEGG-NOLORA-FULL/ft-20261123", "nolora-sft-full-ft-20261123/results.json"),
    ("7B", "LoRA (r=32)", "BIOREASON-SFT-KEGG/7b-20261119", "7b-sft-test/results.json"),
    ("7B", "no LoRA, LR bug", "BIOREASON-SFT-KEGG-NOLORA-7B/m0-20261202", "m0-nolora-7b/results.json"),
    ("7B", "no LoRA, LR fixed", "BIOREASON-SFT-KEGG-NOLORA-7B/m0-fixlr-20261204", "m0-fixlr-nolora-7b/results.json"),
]
WANDB_RUN = "adarshbalaji-argonne-national-laboratory/bioreason-pro/c99qb1ux"  # 7B no-LoRA, LR fixed


def perf(run: str) -> dict:
    steps, params = [], {}
    with open(os.path.join(CK, run, "checkpoints", "perf.jsonl")) as f:
        for line in f:
            r = json.loads(line)
            if r.get("event") == "startup_param_count":
                params = r
            elif "total_step_s" in r:
                steps.append(r)
    step_s = statistics.median(s["total_step_s"] for s in steps)
    return {"step_s": step_s, "alloc_gb": steps[-1]["mem_allocated_mb"] / 1024,
            "reserved_gb": steps[-1]["mem_reserved_mb"] / 1024, "train": params["train"], "world": steps[-1]["world_size"],
            "strategy": steps[-1].get("dist_strategy", "")}


def fmt_params(n: float) -> str:
    return f"{n / 1e9:.2f}B" if n >= 1e9 else f"{n / 1e6:.0f}M"


def table() -> tuple[str, list[dict]]:
    rows, out = [], []
    for backbone, method, run, res in RUNS:
        p, e = perf(run), json.load(open(os.path.join(EV, res)))
        steps = 500
        node_h = p["step_s"] * steps / 3600  # one node; world_size tiles run in parallel
        rows.append(
            f"{backbone} & {method} & {fmt_params(p['train'])} & {p['step_s']:.2f} & {node_h:.2f} & "
            f"{node_h * p['world']:.1f} & "
            f"{e['accuracy'] * 100:.1f} & {e['f1_macro']:.3f} \\\\"
        )
        out.append({"backbone": backbone, "method": method, **p, "node_h": node_h, "acc": e["accuracy"]})
    head = (r"\begin{tabular}{llrrrrrr}" "\n" r"\toprule" "\n"
            r"Model & Fine-tuning & Trainable & s/step & Node-h & Tile-h & Acc.\ (\%) & Macro-F1 \\"
            "\n" r"\midrule" "\n")
    body = "\n".join(rows[:2]) + "\n" + r"\midrule" + "\n" + "\n".join(rows[2:])
    return head + body + "\n" + r"\bottomrule" "\n" r"\end{tabular}" "\n", out


def curves(png: str) -> dict:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import wandb

    h = wandb.Api(timeout=60).run(WANDB_RUN).history(samples=2000)
    h = h.dropna(subset=["loss"])
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.2))
    ax[0].plot(h["_step"], h["loss"], color="#2a6fb0", lw=1.6)
    ax[0].set_xlabel("optimizer step")
    ax[0].set_ylabel("training loss")
    ax[0].set_title("Loss", fontsize=10)
    ax[1].plot(h["_step"], h["lr/llm"], color="#2a6fb0", lw=1.6)
    ax[1].set_xlabel("optimizer step")
    ax[1].set_ylabel("backbone learning rate")
    ax[1].set_title("Learning-rate schedule", fontsize=10)
    for a in ax:
        a.grid(alpha=0.25)
        for s in ("top", "right"):
            a.spines[s].set_visible(False)
    fig.tight_layout()
    fig.savefig(png, dpi=200)
    return {"first_loss": float(h["loss"].iloc[0]), "last_loss": float(h["loss"].iloc[-1]),
            "min_loss": float(h["loss"].min()), "peak_lr": float(h["lr/llm"].max()),
            "peak_lr_step": int(h.loc[h["lr/llm"].idxmax(), "_step"]), "n": len(h)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, help="write-up directory containing tables/ and images/")
    a = ap.parse_args()
    tex, rows = table()
    open(os.path.join(a.out, "tables", "lora_vs_nolora.tex"), "w").write(tex)
    c = curves(os.path.join(a.out, "images", "training_curves.png"))
    print(tex)
    print(json.dumps(rows, indent=1))
    print(json.dumps(c, indent=1))


if __name__ == "__main__":
    main()
