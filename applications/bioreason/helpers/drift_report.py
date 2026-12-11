"""Table of perplexity and KL drift from eval_drift_aurora.py outputs.

    python applications/bioreason/helpers/drift_report.py --dir <outdir> --base base m0=m0 b1=b1 ...

Per corpus: NLL (nats/token), change in NLL from the base, perplexity ratio model/base (1.00 = unchanged, >1 worse), and
KL(base || model). A paired bootstrap over documents gives a 95% interval on the NLL change.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random


def load(d, name):
    f = os.path.join(d, f"drift__{name}.json")
    return json.load(open(f)) if os.path.exists(f) else None


def boot_delta(a, b, n=2000, seed=0):
    rng = random.Random(seed)
    k = min(len(a), len(b))
    ds = sorted(sum(a[i] - b[i] for i in (rng.randrange(k) for _ in range(k))) / k for _ in range(n))
    return ds[int(0.025 * n)], ds[int(0.975 * n) - 1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--base", required=True)
    ap.add_argument("models", nargs="+")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    base = load(a.dir, a.base)
    corp = list(base["ppl"])
    head = "| model | " + " | ".join(f"{c} NLL | {c} dNLL [95% CI] | {c} PPL ratio | {c} KL" for c in corp) + " |"
    lines = [head, "|" + "---|" * (1 + 4 * len(corp))]
    lines.append(f"| **{a.base} (base)** | " + " | ".join(f"{base['ppl'][c]['nll']:.4f} | 0 | 1.000 | 0" for c in corp) + " |")
    for pair in a.models:
        label, name = pair.split("=", 1)
        r = load(a.dir, name)
        if r is None:
            lines.append(f"| {label} | (missing) |")
            continue
        cells = []
        for c in corp:
            d = r["ppl"][c]["nll"] - base["ppl"][c]["nll"]
            lo, hi = boot_delta(r["ppl"][c]["per_doc_nll"], base["ppl"][c]["per_doc_nll"])
            kl = r["kl"].get(c, {}).get("kl_mean")
            cells.append(f"{r['ppl'][c]['nll']:.4f} | {d:+.4f} [{lo:+.4f}, {hi:+.4f}] | {math.exp(d):.3f} | "
                         + (f"{kl:.4f}" if kl is not None else "n/a"))
        lines.append(f"| {label} | " + " | ".join(cells) + " |")
    text = "\n".join(lines)
    print(text)
    if a.out:
        open(a.out, "w").write(text + "\n")


if __name__ == "__main__":
    main()
