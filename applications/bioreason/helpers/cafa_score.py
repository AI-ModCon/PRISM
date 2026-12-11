"""Score saved protein-eval generations with the official CAFA-evaluator (``cafaeval``), as BioReason-Pro does.

Reads ``gen_<mode>.json`` from run directories written by ``eval_protein_aurora.py`` (no model, no GPU), pulls
every ``GO:#######`` out of the completion (score 1.0, like BioReason-Pro's ``evals/cafa_evals.py``), and runs
``cafaeval`` against the test annotations. Reports per-aspect Fmax and information-accretion-weighted Fmax
(IA from the training split, see ``compute_ia``), plus the same numbers for the "copy the GO-GPT terms" baseline
on the same proteins.

Because every prediction has score 1.0 there is one operating point, so Fmax here is that single F-measure
(precision averaged over proteins with a prediction, recall over all proteins: the CAFA ``norm='cafa'`` rule).

    python applications/bioreason/helpers/cafa_score.py a1=<dir> b1=<dir> --obo go-basic.obo --out report.md

cafaeval is imported from $CAFAEVAL_PATH (default /flare/ModCon/abalaji/cache/pylibs), a ``pip install --target``
directory, so the shared environment is untouched.
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import os
import re
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.dirname(HERE), os.environ.get("CAFAEVAL_PATH", "/flare/ModCon/abalaji/cache/pylibs")]

GO_RE = re.compile(r"GO:\d{7}")
ASPECT_COLS = {"MF": "go_mf", "BP": "go_bp", "CC": "go_cc"}
NS = {"molecular_function": "MF", "biological_process": "BP", "cellular_component": "CC"}


def parse_obo(path: str) -> dict[str, list[str]]:
    """term -> direct parents (is_a, part_of) for non-obsolete terms."""
    parents, cur = {}, None
    with open(path) as f:
        for raw in f:
            line = raw.strip()
            if line.startswith("["):
                if cur and cur.get("id") and not cur.get("obsolete"):
                    parents[cur["id"]] = cur["p"]
                cur = {"p": []} if line == "[Term]" else None
            elif cur is not None and ":" in line:
                k, _, v = line.partition(":")
                v = v.strip()
                if k == "id":
                    cur["id"] = v
                elif k == "is_obsolete":
                    cur["obsolete"] = v == "true"
                elif k == "is_a" or (k == "relationship" and v.startswith("part_of")):
                    m = GO_RE.search(v)
                    if m:
                        cur["p"].append(m.group())
        if cur and cur.get("id") and not cur.get("obsolete"):
            parents[cur["id"]] = cur["p"]
    return parents


def _ancestors(parents):
    cache: dict[str, frozenset] = {}

    def anc(t):
        if t not in cache:
            cache[t] = frozenset().union({t}, *(anc(p) for p in parents.get(t, ()) if p in parents))
        return cache[t]

    sys.setrecursionlimit(10000)
    return anc


def compute_ia(obo: str, out_path: str, split_prefix: str = "train") -> str:
    """IA(t) = -log2 P(t | all direct parents of t), from propagated training annotations.

    The IA file CAFA uses comes from the full UniProt annotation database; this is an approximation from the
    ~117k BioReason-Pro training proteins and is stated as such in any reported number.
    """
    import numpy as np
    import pandas as pd
    import scipy.sparse as sp
    from huggingface_hub import snapshot_download

    parents = parse_obo(obo)
    anc = _ancestors(parents)
    root = snapshot_download("wanglab/bioreason-pro-sft-reasoning-data", repo_type="dataset", local_files_only=True)
    files = sorted(glob.glob(os.path.join(root, "data", f"{split_prefix}-*.parquet")))
    df = pd.concat([pd.read_parquet(f, columns=list(ASPECT_COLS.values())) for f in files], ignore_index=True)
    index, rows, cols = {}, [], []
    for i, rec in enumerate(df.itertuples(index=False)):
        terms = set()
        for v in rec:
            if v is not None and len(v):
                for t in (GO_RE.findall(v) if isinstance(v, str) else v):
                    if t in parents:
                        terms |= anc(t)
        for t in terms:
            rows.append(i)
            cols.append(index.setdefault(t, len(index)))
    X = sp.csc_matrix((np.ones(len(rows), dtype=np.int8), (rows, cols)), shape=(len(df), len(index)))
    with open(out_path, "w") as f:
        for t, j in index.items():
            n_t = X[:, j].nnz
            ps = [index[p] for p in parents[t] if p in index]
            if ps:
                have_all = np.asarray(X[:, ps].sum(axis=1)).ravel() == len(ps)
                denom = int(have_all.sum())
            else:
                denom = len(df)
            if n_t > 0 and denom >= n_t:
                f.write(f"{t}\t{-math.log2(n_t / denom):.6f}\n")
    return out_path


def load_test_rows(ids: set[str]) -> dict[str, dict]:
    from datasets import load_dataset
    from eval_protein_aurora import _normalize, _walk  # noqa: F401  (torch import is cheap on CPU)
    from huggingface_hub import snapshot_download

    root = snapshot_download("wanglab/bioreason-pro-test-data", repo_type="dataset", local_files_only=True)
    files = sorted(f for f in _walk(root) if os.path.basename(f).startswith("test") and f.endswith(".parquet"))
    ds = load_dataset("parquet", data_files=files, split="train")
    return {r["protein_id"]: _normalize(r) for r in (ds[i] for i in range(len(ds))) if r["protein_id"] in ids}


def view_text(completion: str, view: str) -> str:
    if view == "answer":
        return completion.split("</think>", 1)[1] if "</think>" in completion else ""
    return completion


def run(runs: dict[str, str], obo: str, ia: str, view: str, th_step: float, modes: list[str] | None):
    from cafaeval.evaluation import cafa_eval

    preds: dict[str, dict[str, str]] = {}  # condition -> protein -> text
    ids: set[str] = set()
    for name, d in runs.items():
        for f in sorted(glob.glob(os.path.join(d, "gen_*.json"))):
            mode = re.sub(r"_s\d+of\d+$", "", os.path.basename(f)[4:-5])  # shard files merge into one condition
            if modes and mode not in modes:
                continue
            recs = json.load(open(f))["records"]
            preds.setdefault(f"{name}/{mode}", {}).update({r["protein_id"]: view_text(r["completion"], view) for r in recs})
            ids |= set(preds[f"{name}/{mode}"])
    rows = load_test_rows(ids)
    preds["baseline/copy_gogpt"] = {p: rows[p].get("go_pred") or "" for p in ids if p in rows}
    # Upper bound / pipeline check: the annotations themselves as the prediction must score 1.0.
    preds["baseline/ground_truth"] = {p: " ".join(t for c in ASPECT_COLS.values() for t in rows[p].get(c) or [])
                                      for p in ids if p in rows}

    with tempfile.TemporaryDirectory() as tmp:
        gt = os.path.join(tmp, "gt.tsv")
        with open(gt, "w") as f:
            for p, row in rows.items():
                for col in ASPECT_COLS.values():
                    for t in row.get(col) or []:
                        f.write(f"{p}\t{t}\n")
        pd_dir = os.path.join(tmp, "pred")
        os.makedirs(pd_dir)
        for cond, texts in preds.items():
            with open(os.path.join(pd_dir, cond.replace("/", "__")), "w") as f:
                for p, text in texts.items():
                    for t in sorted(set(GO_RE.findall(text))):
                        f.write(f"{p}\t{t}\t1.0\n")
        # cafaeval skips empty prediction files ("not evaluated"): those conditions are reported as 0 below.
        _, best = cafa_eval(obo, pd_dir, gt, ia=ia, th_step=th_step, norm="cafa", prop="max")
    out: dict[str, dict] = {c: {} for c in preds}
    for metric, tag in (("f", "fmax"), ("f_w", "fmax_w")):
        df = best.get(metric)
        if df is None:
            continue
        for idx, r in df.iterrows():  # index = (filename, ns, tau)
            cond = idx[0].replace("__", "/")
            out[cond].setdefault(idx[1], {})[tag] = float(r[metric])
            out[cond][idx[1]]["cov"] = float(r["cov_max"])
    return out, {c: len(t) for c, t in preds.items()}


def to_markdown(res: dict, n: dict, view: str) -> str:
    aspects = ("MF", "BP", "CC")
    lines = [f"## CAFA-evaluator on {view} text (Fmax | IA-weighted Fmax; coverage = fraction of proteins with a prediction)\n",
             "| condition | n | " + " | ".join(f"{a} Fmax | {a} wFmax" for a in aspects) + " | mean Fmax | mean wFmax |",
             "|---|---|" + "---|" * (2 * len(aspects) + 2)]
    for cond in sorted(res, key=lambda c: (c.split("/")[0] != "baseline", c)):
        cells, fs, ws = [], [], []
        for a in aspects:
            ns = next((k for k in res[cond] if k.lower().startswith({"MF": "molecular", "BP": "biological", "CC": "cellular"}[a])), None)
            m = res[cond].get(ns, {})
            f_, w_ = m.get("fmax", 0.0), m.get("fmax_w", 0.0)
            fs.append(f_)
            ws.append(w_)
            cells += [f"{f_:.3f}", f"{w_:.3f}"]
        lines.append(f"| {cond} | {n[cond]} | " + " | ".join(cells) + f" | {sum(fs) / 3:.3f} | {sum(ws) / 3:.3f} |")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+", help="name=dir with gen_<mode>.json files")
    ap.add_argument("--obo", default="/flare/ModCon/abalaji/cache/bioreason_pro/go-basic.obo")
    ap.add_argument("--ia", default="/flare/ModCon/abalaji/cache/bioreason_pro/ia_train.tsv")
    ap.add_argument("--view", choices=["full", "answer", "both"], default="both")
    ap.add_argument("--modes", default="", help="comma list of modes (default all)")
    ap.add_argument("--th-step", type=float, default=0.99)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    if not os.path.exists(a.ia):
        print(f"computing IA from the training split -> {a.ia}", flush=True)
        compute_ia(a.obo, a.ia)
    runs = dict(r.split("=", 1) for r in a.runs)
    md, payload = [], {}
    for view in (["full", "answer"] if a.view == "both" else [a.view]):
        res, n = run(runs, a.obo, a.ia, view, a.th_step, [m for m in a.modes.split(",") if m] or None)
        payload[view] = res
        md.append(to_markdown(res, n, view))
    text = "\n\n".join(md)
    print(text)
    if a.out:
        open(a.out, "w").write(text + "\n")
        with open(os.path.splitext(a.out)[0] + ".json", "w") as f:
            json.dump(payload, f, indent=1)


if __name__ == "__main__":
    main()
