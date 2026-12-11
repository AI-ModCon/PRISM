"""LaTeX tables for the forgetting study (BioReason-WriteUp section sec:forget).

    python applications/bioreason/helpers/forgetting_to_tex.py --out <WriteUp>/tables

Reads BIOREASON-EVAL-GENERAL/{baseline,trajectory,drift1} and BIOREASON-EVAL-KEGG/{m0-fixlr-nolora-7b,kegg-b1,kegg-b2}
under $PRISM_OUTPUT_ROOT (default /flare/<project>/${USER}/output) and writes forget_retained.tex, forget_traj.tex,
forget_drift.tex and forget_kegg.tex.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os

HERE = os.path.dirname(os.path.abspath(__file__))


def _mod(name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(HERE, name + ".py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


ra, dr = _mod("retained_ability_report"), _mod("drift_report")
TASKS = ("hellaswag", "mmlu_pro_bio")
VERDICT = {"kept": "kept", "FORGOT": "forgot", "unclear": "unclear"}


def _tab(cols: str, head: str, rows: list[str]) -> str:
    return "\\begin{tabular}{" + cols + "}\n\\toprule\n" + head + " \\\\\n\\midrule\n" + " \\\\\n".join(rows) + " \\\\\n\\bottomrule\n\\end{tabular}\n"


def retained_rows(base_dir, model_dir, models):
    base = {t: ra.load(base_dir, t, "base") for t in TASKS}
    rows = ["Base (Olmo-3-7B-Think) & " + " & ".join(f"{base[t][ra.PRIMARY[t]] * 100:.1f}" for t in TASKS) + " & 1.000 & -- & --"]
    for label, name in models:
        res = {t: ra.load(model_dir, t, name) for t in TASKS}
        per, lost, gained = {}, 0, 0
        for t in TASKS:
            m, b = ra.paired(res[t]["items"], base[t]["items"], ra.PRIMARY[t])
            per[t] = (m, b, base[t]["chance"])
            lost += sum(1 for x, y in zip(m, b, strict=True) if y == 1 and x == 0)
            gained += sum(1 for x, y in zip(m, b, strict=True) if y == 0 and x == 1)
        _, (r, lo, hi) = ra.boot(per)
        rows.append(f"{label} & " + " & ".join(f"{res[t][ra.PRIMARY[t]] * 100:.1f}" for t in TASKS)
                    + f" & {r:.3f} [{lo:.3f}, {hi:.3f}] & {VERDICT[ra.verdict(lo, hi)]} & {lost} / {gained}")
    return rows


def kegg_rows(root):
    rows = []
    for label, d in (("M0", "m0-fixlr-nolora-7b"), ("B1", "kegg-b1"), ("B2", "kegg-b2")):
        acc = {}
        for mode, f in (("real", "results.json"), ("shuf", "results_shuffled.json"), ("blank", "results_blank.json")):
            acc[mode] = json.load(open(os.path.join(root, "BIOREASON-EVAL-KEGG", d, f)))["accuracy"] * 100
        nll = ""
        p = os.path.join(root, "BIOREASON-EVAL-KEGG", d, "kegg_nll_real.json")
        if os.path.exists(p):
            nll = f"{json.load(open(p))['nll_answer']:.4f}"
        rows.append(f"{label} & {acc['real']:.1f} & {acc['shuf']:.1f} & {acc['blank']:.1f} & {nll or '--'}")
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--root", default=os.path.expandvars(os.environ.get("PRISM_OUTPUT_ROOT", "/flare/<project>/${USER}/output")))
    a = ap.parse_args()
    g = os.path.join(a.root, "BIOREASON-EVAL-GENERAL")
    os.makedirs(a.out, exist_ok=True)
    chain = [("M0", "m0"), ("7B LoRA", "lora7b"), ("B1", "b1"), ("B2", "b2")]
    head = "Model & HellaSwag (\\%) & MMLU-Pro bio (\\%) & $R$ [95\\% CI] & Verdict & Lost / gained"
    open(os.path.join(a.out, "forget_retained.tex"), "w").write(
        _tab("lrrlll", head, retained_rows(os.path.join(g, "baseline"), os.path.join(g, "baseline"), chain)))

    traj = [(f"{m.upper()} step {s}", f"{m}_s{s}") for m in ("b1", "b2") for s in (250, 500, 750)]
    traj += [("B1 final (1000)", "b1"), ("B2 final (1000)", "b2")]
    rows = []
    base_rows = retained_rows(os.path.join(g, "baseline"), os.path.join(g, "trajectory"), traj[:6])
    rows = base_rows[:1] + base_rows[1:]
    rows += retained_rows(os.path.join(g, "baseline"), os.path.join(g, "baseline"), [("B1 final (1000)", "b1"), ("B2 final (1000)", "b2")])[1:]
    open(os.path.join(a.out, "forget_traj.tex"), "w").write(_tab("lrrlll", head, rows))

    d = os.path.join(g, "drift1")
    base = dr.load(d, "base")
    rows = []
    for label, name in [("M0", "m0"), ("7B LoRA", "lora7b"), ("B1", "b1"), ("B2", "b2")]:
        r = dr.load(d, name)
        cells = []
        for c in ("bio", "general"):
            dn = r["ppl"][c]["nll"] - base["ppl"][c]["nll"]
            lo, hi = dr.boot_delta(r["ppl"][c]["per_doc_nll"], base["ppl"][c]["per_doc_nll"])
            cells.append(f"{dn:+.3f} [{lo:+.3f}, {hi:+.3f}] & {math.exp(dn):.3f} & {r['kl'][c]['kl_mean']:.3f}")
        rows.append(f"{label} & " + " & ".join(cells))
    open(os.path.join(a.out, "forget_drift.tex"), "w").write(
        _tab("lrrrrrr", "Model & \\multicolumn{3}{c}{Biology text} & \\multicolumn{3}{c}{General text} \\\\\n"
             " & $\\Delta$NLL [95\\% CI] & PPL ratio & KL & $\\Delta$NLL [95\\% CI] & PPL ratio & KL", rows))
    open(os.path.join(a.out, "forget_kegg.tex"), "w").write(
        _tab("lrrrr", "Model & Real DNA (\\%) & Shuffled (\\%) & Blank (\\%) & Answer-token NLL", kegg_rows(a.root)))
    print("wrote forget_{retained,traj,drift,kegg}.tex to", a.out)


if __name__ == "__main__":
    main()
