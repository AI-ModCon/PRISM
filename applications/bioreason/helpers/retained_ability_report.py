"""Retained ability of fine-tuned checkpoints against the base model, from eval_general_aurora.py outputs.

    python applications/bioreason/helpers/retained_ability_report.py --dir <outdir> --base base m0=m0 b1=b1 ...

Definition. For benchmark b with chance level c_b, accuracy a_b(model) and base accuracy a_b(base):

    R_b = (a_b(model) - c_b) / (a_b(base) - c_b)         (1.0 = nothing lost; 0 = back to chance)
    R   = mean over benchmarks of R_b

The forgetting bar is R < 0.95 (a 5% drop in retained ability). Uncertainty comes from a paired bootstrap over the
benchmark items (the same items are scored for every model), reported as a 95% interval on R_b and R; a model counts as
forgetting only if the interval's upper end is below 0.95 (``FORGOT``), as clean if the lower end is above it
(``kept``), and ``unclear`` otherwise. Also reported: items lost / gained against the base (the flip table), which a
net-accuracy figure hides.
"""

from __future__ import annotations

import argparse
import json
import os
import random

PRIMARY = {"hellaswag": "acc_norm", "mmlu_pro_bio": "acc", "openbookqa": "acc_norm"}
BAR = 0.95


def load(d: str, task: str, name: str) -> dict | None:
    f = os.path.join(d, f"{task}__{name}.json")
    return json.load(open(f)) if os.path.exists(f) else None


def retained(a: float, base: float, chance: float) -> float:
    return (a - chance) / (base - chance)


def paired(model_items, base_items, key):
    b = {r["id"]: r[key] for r in base_items}
    m = {r["id"]: r[key] for r in model_items}
    ids = sorted(set(b) & set(m))
    return [m[i] for i in ids], [b[i] for i in ids]


def boot(per_task: dict[str, tuple[list[int], list[int], float]], n_boot: int = 2000, seed: int = 0):
    """per_task: task -> (model hits, base hits, chance). Returns (R_b point/lo/hi per task, R point/lo/hi)."""
    rng = random.Random(seed)
    point = {t: retained(sum(m) / len(m), sum(b) / len(b), c) for t, (m, b, c) in per_task.items()}
    draws = {t: [] for t in per_task}
    overall = []
    for _ in range(n_boot):
        rs = []
        for t, (m, b, c) in per_task.items():
            idx = [rng.randrange(len(m)) for _ in range(len(m))]
            r = retained(sum(m[i] for i in idx) / len(idx), sum(b[i] for i in idx) / len(idx), c)
            draws[t].append(r)
            rs.append(r)
        overall.append(sum(rs) / len(rs))

    def ci(x):
        x = sorted(x)
        return x[int(0.025 * len(x))], x[int(0.975 * len(x)) - 1]

    return ({t: (point[t], *ci(draws[t])) for t in per_task},
            (sum(point.values()) / len(point), *ci(overall)))


def calibration(items: list[dict], n_bins: int = 10) -> dict:
    """From per-item option scores (log-likelihoods or logits): softmax confidence of the top option, probability on
    the gold option, margin (gold score minus best wrong score) and expected calibration error (equal-width bins)."""
    import math

    conf, hit, gold_p, margins = [], [], [], []
    for r in items:
        sc = r["scores"]
        mx = max(sc)
        z = [math.exp(x - mx) for x in sc]
        tot = sum(z)
        pr = [x / tot for x in z]
        top = max(range(len(pr)), key=pr.__getitem__)
        conf.append(pr[top])
        hit.append(int(top == r["gold"]))
        gold_p.append(pr[r["gold"]])
        wrong = [x for k, x in enumerate(sc) if k != r["gold"]]
        margins.append(sc[r["gold"]] - max(wrong))
    n = len(items)
    ece = 0.0
    for b in range(n_bins):
        idx = [i for i in range(n) if (conf[i] * n_bins if conf[i] < 1 else n_bins - 1e-9) // 1 == b]
        if idx:
            ece += len(idx) / n * abs(sum(hit[i] for i in idx) / len(idx) - sum(conf[i] for i in idx) / len(idx))
    return {"confidence": sum(conf) / n, "gold_prob": sum(gold_p) / n, "margin": sum(margins) / n, "ece": ece}


def verdict(lo: float, hi: float) -> str:
    return "FORGOT" if hi < BAR else ("kept" if lo >= BAR else "unclear")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--base", required=True, help="name of the base-model results (the reference)")
    ap.add_argument("models", nargs="+", help="label=name pairs, e.g. m0=m0")
    ap.add_argument("--tasks", default="hellaswag,mmlu_pro_bio")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    tasks = a.tasks.split(",")
    lines = ["| model | " + " | ".join(f"{t} acc" for t in tasks) + " | " + " | ".join(f"R({t}) [95% CI]" for t in tasks)
             + " | R overall [95% CI] | verdict (bar 0.95) | items lost / gained |", "|" + "---|" * (2 * len(tasks) + 4)]
    base = {t: load(a.dir, t, a.base) for t in tasks}
    base_acc = [f"{base[t][PRIMARY[t]]:.3f}" for t in tasks]
    lines.append(f"| **{a.base} (base)** | " + " | ".join(base_acc) + " | " + " | ".join("1.00" for _ in tasks)
                 + " | 1.00 | reference | - |")
    for pair in a.models:
        label, name = pair.split("=", 1)
        res = {t: load(a.dir, t, name) for t in tasks}
        if any(v is None for v in res.values()) or any(v is None for v in base.values()):
            lines.append(f"| {label} | (missing results) |")
            continue
        per, flips = {}, [0, 0]
        for t in tasks:
            m, b = paired(res[t]["items"], base[t]["items"], PRIMARY[t])
            per[t] = (m, b, base[t]["chance"])
            flips[0] += sum(1 for x, y in zip(m, b, strict=True) if y == 1 and x == 0)
            flips[1] += sum(1 for x, y in zip(m, b, strict=True) if y == 0 and x == 1)
        by_task, overall = boot(per)
        accs = [f"{res[t][PRIMARY[t]]:.3f}" for t in tasks]
        rcells = [f"{by_task[t][0]:.3f} [{by_task[t][1]:.3f}, {by_task[t][2]:.3f}]" for t in tasks]
        lines.append(f"| {label} | " + " | ".join(accs) + " | " + " | ".join(rcells)
                     + f" | {overall[0]:.3f} [{overall[1]:.3f}, {overall[2]:.3f}] | {verdict(overall[1], overall[2])} | "
                     f"{flips[0]} / {flips[1]} |")
    cal = ["", "Calibration of option scores (softmax over the options; delta = model - base)", "",
           "| model | task | confidence | gold prob | mean margin | ECE | d gold prob | d margin | d ECE |", "|---|---|---|---|---|---|---|---|---|"]
    for t in tasks:
        bc = calibration(base[t]["items"]) if base[t] and "scores" in base[t]["items"][0] else None
        if bc:
            cal.append(f"| {a.base} (base) | {t} | {bc['confidence']:.3f} | {bc['gold_prob']:.3f} | {bc['margin']:.3f} | {bc['ece']:.3f} | - | - | - |")
        for pair in a.models:
            label, name = pair.split("=", 1)
            r = load(a.dir, t, name)
            if not (bc and r and "scores" in r["items"][0]):
                continue
            c = calibration(r["items"])
            cal.append(f"| {label} | {t} | {c['confidence']:.3f} | {c['gold_prob']:.3f} | {c['margin']:.3f} | {c['ece']:.3f} | "
                       f"{c['gold_prob'] - bc['gold_prob']:+.3f} | {c['margin'] - bc['margin']:+.3f} | {c['ece'] - bc['ece']:+.3f} |")
    text = "\n".join(lines + cal)
    print(text)
    if a.out:
        open(a.out, "w").write(text + "\n")


if __name__ == "__main__":
    main()
