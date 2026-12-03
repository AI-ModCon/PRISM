"""Per-tile memory budget: LoRA vs full (no-LoRA) fine-tuning of BioReason, with and without sharding.

Writes, for the BioReason write-up:
  <out>/images/memory_budget.png   stacked bars, GB per tile, with the 64 GB tile limit
  <out>/images/memory_scaling.png  7B no-LoRA per-tile memory vs number of tiles (DDP / ZeRO-2 / ZeRO-3)
  <out>/tables/memory.tex          the same numbers as a table

Measured bars come from `mem_allocated_mb` in each run's perf.jsonl (last window, rank 0). Static
components are modelled from parameter counts (bytes per parameter below); "activations and other" is the
measured total minus the modelled static part, and is reused for the modelled 7B rows (same sequence
length, gradient checkpointing). Modelled rows are predictions, not measurements.

  python applications/bioreason/helpers/memory_budget.py --out /path/to/BioReason-WriteUp
"""

from __future__ import annotations

import argparse
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

GB = 1e9
TILE_GB = 64.0
TILES = 12

P7, P1 = 7.298e9, 1.18e9  # Olmo-3-7B-Think, OLMo-1B backbones
NT_GB = 10.2  # NT-2.5B kept in fp32: 7B projector run allocates 24.8 GB = 14.6 (bf16 7B) + 10.2
LORA7_PARAMS = 319980381 / 4  # lora_adapter.pt is fp32: 80.0M parameters
LORA1_PARAMS = 96551485 / 4  # 24.1M parameters

CKPT = os.environ.get("PRISM_CKPT_ROOT", "/lus/flare/projects/<project>/" + os.environ.get("USER", "") + "/modcon/checkpoints")
MEASURED = {  # run -> perf.jsonl
    "1B LoRA": "BIOREASON-SFT-KEGG/proj-20261011-224325",
    "1B full": "BIOREASON-SFT-KEGG-NOLORA-FULL/ft-20261123",
    "7B proj": "BIOREASON-PROJECTOR-KEGG/7b-20261119",
    "7B LoRA": "BIOREASON-SFT-KEGG/7b-20261119",
}
FALLBACK = {"1B LoRA": 15277.6, "1B full": 29999.0, "7B proj": 24824.4, "7B LoRA": 38629.6}  # MB, from the runs
FALLBACK_RES = {"1B LoRA": 25662.0, "1B full": 48476.0, "7B proj": 39884.0, "7B LoRA": 62200.0}  # MB reserved


def measured_gb(key: str) -> float:
    try:
        rows = [json.loads(line) for line in open(f"{CKPT}/{MEASURED[key]}/checkpoints/perf.jsonl") if line.strip()]
        return rows[-1]["mem_allocated_mb"] * 1e6 / GB
    except OSError:
        return FALLBACK[key] * 1e6 / GB


def reserved_gb(key: str) -> float:
    """Allocator high-water mark (mem_reserved_mb): closer to the peak than the post-step allocated figure."""
    try:
        rows = [json.loads(line) for line in open(f"{CKPT}/{MEASURED[key]}/checkpoints/perf.jsonl") if line.strip()]
        return rows[-1]["mem_reserved_mb"] * 1e6 / GB
    except OSError:
        return FALLBACK_RES[key] * 1e6 / GB


def row(name, kind, w, g, o, enc, total=None, act=None, trainable="", res=None):
    """Components in GB. If `total` (measured) is given, activations = total - static; else `act` is given."""
    static = w + g + o + enc
    a = total - static if total is not None else act
    return dict(name=name, kind=kind, w=w, g=g, o=o, enc=enc, act=a, total=static + a, trainable=trainable, res=res)


def build():
    bf = lambda p: 2 * p / GB  # noqa: E731
    m7_lora = measured_gb("7B LoRA")
    lora7_state = (LORA7_PARAMS * (4 + 4 + 8)) / GB  # fp32 adapter weights + grads + Adam m, v
    act7 = m7_lora - (bf(P7) + NT_GB + lora7_state)  # activations and other, 7B at KEGG sequence length
    rows = [
        row("1B, LoRA", "measured", bf(P1), LORA1_PARAMS * 4 / GB, LORA1_PARAMS * 12 / GB, NT_GB,
            total=measured_gb("1B LoRA"), res=reserved_gb("1B LoRA"), trainable="24M"),
        row("1B, no LoRA (fp32 backbone)", "measured", 4 * P1 / GB, 4 * P1 / GB, 8 * P1 / GB, NT_GB,
            total=measured_gb("1B full"), res=reserved_gb("1B full"), trainable="1.18B"),
        row("7B, projector only", "measured", bf(P7), 0.0, 0.0, NT_GB, total=measured_gb("7B proj"), res=reserved_gb("7B proj"), trainable="~20M"),
        row("7B, LoRA", "measured", bf(P7), LORA7_PARAMS * 4 / GB, LORA7_PARAMS * 12 / GB, NT_GB,
            total=m7_lora, res=reserved_gb("7B LoRA"), trainable="80M"),
        # no-LoRA 7B: bf16 weights 2 B + bf16 grads 2 B + fp32 master 4 B + Adam m, v 8 B = 16 B/param
        row("7B, no LoRA, plain DDP", "modelled", bf(P7), bf(P7), 12 * P7 / GB, NT_GB, act=act7, trainable="7.30B"),
        row("7B, no LoRA, ZeRO-2 (12 tiles)", "modelled", bf(P7), bf(P7) / TILES, 12 * P7 / GB / TILES, NT_GB,
            act=act7, trainable="7.30B"),
        row("7B, no LoRA, ZeRO-3 (12 tiles)", "modelled", bf(P7) / TILES, bf(P7) / TILES, 12 * P7 / GB / TILES,
            NT_GB, act=act7 + 0.5, trainable="7.30B"),  # +0.5 GB: transient all-gathered layer
    ]
    return rows, act7


COLORS = {"w": "#2a78d6", "g": "#eb6834", "o": "#1baf7a", "enc": "#eda100", "act": "#e87ba4"}  # palette slots 1-5
LABELS = {"w": "Backbone weights", "g": "Gradients", "o": "Optimizer state (+fp32 master)",
          "enc": "DNA encoder (NT-2.5B, fp32)", "act": "Other (activations, buffers)"}
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e3e2de"


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.spines["left"].set_color(GRID)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def plot_budget(rows, path):
    fig, ax = plt.subplots(figsize=(9.2, 4.6))
    style(ax)
    ys = list(range(len(rows)))[::-1]
    for y, r in zip(ys, rows, strict=True):
        left = 0.0
        for k in ("w", "g", "o", "enc", "act"):
            v = r[k]
            if v <= 0:
                continue
            ax.barh(y, v, left=left, height=0.62, color=COLORS[k], edgecolor="white", linewidth=1.5,
                    hatch="//" if r["kind"] == "modelled" else None)
            left += v
        ax.text(left + 1.2, y, f"{r['total']:.0f} GB" + ("  (exceeds a tile)" if r["total"] > TILE_GB else ""),
                va="center", fontsize=9, color=INK)
    ax.axvline(TILE_GB, color=INK, linewidth=1.4, linestyle="--")
    ax.text(TILE_GB + 1, len(rows) - 0.45, "64 GB per tile", fontsize=9, color=INK, va="bottom")
    ax.set_yticks(ys)
    ax.set_yticklabels([f"{r['name']}\n{r['kind']}" for r in rows], fontsize=9, color=INK)
    ax.set_xlabel("GB per tile (allocated)", color=MUTED, fontsize=9)
    ax.set_xlim(0, 160)
    handles = [plt.Rectangle((0, 0), 1, 1, color=COLORS[k]) for k in COLORS]
    handles.append(plt.Rectangle((0, 0), 1, 1, facecolor="white", edgecolor=MUTED, hatch="//"))
    ax.legend(handles, [*LABELS.values(), "Hatched = modelled, not measured"], loc="lower right", fontsize=8,
              frameon=False, labelcolor=MUTED)
    fig.tight_layout()
    fig.savefig(path, dpi=200, facecolor="white")
    plt.close(fig)


def plot_scaling(act7, path):
    ns = list(range(1, 25))
    base = NT_GB + act7
    ddp = [base + 16 * P7 / GB] * len(ns)
    z2 = [base + 2 * P7 / GB + (2 + 12) * P7 / GB / n for n in ns]
    z3 = [base + 0.5 + 16 * P7 / GB / n for n in ns]
    fig, ax = plt.subplots(figsize=(6.6, 3.8))
    style(ax)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    for ys, name, c in ((ddp, "Plain DDP (replicated)", COLORS["g"]), (z2, "ZeRO-2", COLORS["w"]),
                        (z3, "ZeRO-3", COLORS["o"])):
        ax.plot(ns, ys, color=c, linewidth=2, label=name)
    ax.axhline(TILE_GB, color=INK, linewidth=1.4, linestyle="--")
    ax.text(24, TILE_GB + 2, "64 GB per tile", ha="right", va="bottom", fontsize=9, color=INK)
    ax.axvline(TILES, color=GRID, linewidth=1.2)
    ax.text(TILES + 0.3, 140, "12 tiles\n(one node)", fontsize=8, color=MUTED, va="top")
    ax.set_xlabel("Tiles sharing the optimizer state", color=MUTED, fontsize=9)
    ax.set_ylabel("GB per tile (modelled)", color=MUTED, fontsize=9)
    ax.set_ylim(0, 150)
    ax.set_xlim(1, 24)
    ax.legend(frameon=False, fontsize=9, labelcolor=MUTED, loc="upper right", bbox_to_anchor=(1.0, 0.86))
    fig.tight_layout()
    fig.savefig(path, dpi=200, facecolor="white")
    plt.close(fig)


def write_table(rows, path):
    lines = [r"\begin{tabular}{lrrrrrrrrl}", r"\toprule",
             r"Setup & Trainable & Weights & Grads & Optim. & DNA enc. & Other & Total & Reserved & Source \\", r"\midrule"]
    for r in rows:
        fit = "" if r["total"] <= TILE_GB else r"\,$\times$"
        lines.append(f"{r['name']} & {r['trainable']} & {r['w']:.1f} & {r['g']:.1f} & {r['o']:.1f} & "
                     f"{r['enc']:.1f} & {r['act']:.1f} & {r['total']:.1f}{fit} & "
                     f"{'--' if r['res'] is None else format(r['res'], '.1f')} & {r['kind']} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    open(path, "w").write("\n".join(lines) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, help="BioReason-WriteUp directory")
    args = ap.parse_args()
    os.makedirs(f"{args.out}/images", exist_ok=True)
    os.makedirs(f"{args.out}/tables", exist_ok=True)
    rows, act7 = build()
    plot_budget(rows, f"{args.out}/images/memory_budget.png")
    plot_scaling(act7, f"{args.out}/images/memory_scaling.png")
    write_table(rows, f"{args.out}/tables/memory.tex")
    for r in rows:
        print(f"{r['name']:38s} {r['kind']:9s} w={r['w']:6.1f} g={r['g']:6.1f} o={r['o']:6.1f} "
              f"enc={r['enc']:5.1f} act={r['act']:5.1f} total={r['total']:6.1f}")
    print(f"activations and other (7B, from the LoRA run): {act7:.1f} GB")


if __name__ == "__main__":
    main()
