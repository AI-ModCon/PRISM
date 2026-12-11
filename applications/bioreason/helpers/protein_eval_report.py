"""Markdown comparison of eval_protein_aurora.py result directories.

  python protein_eval_report.py a1=<out>/a1 a3=<out>/a3 b1=<out>/b1 b2=<out>/b2 [--baseline <out>/baseline.json]

Per checkpoint: teacher-forced NLL for every ablation mode (lower is better; ``d_real`` is the mode minus
``real``, so a positive value means the ablated input hurt, i.e. the model used that input), then generation
F1 per aspect. The copy-GO-GPT baseline (terms already in the prompt) is the bar generation must clear.
"""

import argparse
import glob
import json
import os

NLL_ORDER = ["real", "protein_shuffled", "protein_blank", "go_zero", "no_protein_go", "nogopred_real",
             "nohint_real", "nohint_protein_shuffled", "nohint_protein_blank", "nohint_go_zero",
             "nohint_no_protein_go"]


def load(d: str, task: str) -> dict:
    out = {}
    for f in glob.glob(os.path.join(d, f"{task}_*.json")):
        j = json.load(open(f))
        out[j["mode"]] = j
    return out


def fmt(x, nd=3):
    return "-" if x is None else f"{x:.{nd}f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+", help="name=dir pairs")
    ap.add_argument("--baseline", help="baseline.json from --task baseline")
    args = ap.parse_args()
    runs = dict(r.split("=", 1) for r in args.runs)
    nll = {n: load(d, "nll") for n, d in runs.items()}
    gen = {n: load(d, "gen") for n, d in runs.items()}

    print("## Teacher-forced NLL on validation (nll_all / nll_answer; d_real = mode - real)\n")
    print("| mode | " + " | ".join(f"{n} all (d_real) | {n} answer (d_real)" for n in runs) + " |")
    print("|---|" + "---|---|" * len(runs))
    for m in NLL_ORDER:
        if not any(m in nll[n] for n in runs):
            continue
        cells = []
        for n in runs:
            r, base = nll[n].get(m), nll[n].get("real")
            for key in ("nll_all", "nll_answer"):
                if not r:
                    cells.append("-")
                else:
                    d = (r[key] - base[key]) if base and r[key] is not None and base[key] is not None else None
                    cells.append(f"{fmt(r[key], 4)} ({'' if d is None else f'{d:+.4f}'})")
        print(f"| {m} | " + " | ".join(cells) + " |")
    ns = {n: next(iter(nll[n].values()))["n"] for n in runs if nll[n]}
    print(f"\nproteins per NLL mode: {ns}\n")

    for view in ("full", "answer"):
        print(f"## Generation, GO terms from the {'whole completion' if view == 'full' else 'text after </think>'}"
              " (mean per-protein F1; propagated terms, roots excluded)\n")
        print("| run | mode | n | MF | BP | CC | overall | closed </think> |")
        print("|---|---|---|---|---|---|---|---|")
        if args.baseline:
            b = json.load(open(args.baseline))["copy_go_pred"]
            print(f"| baseline | copy GO-GPT terms from prompt | {b['MF']['n']}/{b['BP']['n']}/{b['CC']['n']} | "
                  f"{fmt(b['MF']['mean_f1'])} | {fmt(b['BP']['mean_f1'])} | {fmt(b['CC']['mean_f1'])} | "
                  f"{fmt(b['overall_mean_f1'])} | - |")
        for n in runs:
            for m, j in sorted(gen[n].items()):
                s = j[f"metrics_{view}"]
                f1 = {a: fmt(s.get(a, {}).get("mean_f1")) for a in ("MF", "BP", "CC")}
                print(f"| {n} | {m} | {j['n']} | {f1['MF']} | {f1['BP']} | {f1['CC']} | "
                      f"{fmt(s.get('overall_mean_f1'))} | {fmt(j['closed_think_rate'], 2)} |")
        print()


if __name__ == "__main__":
    main()
