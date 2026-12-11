"""Protein (BioReason-Pro data) eval with modality ablations for PRISM Olmo-3-7B checkpoints, single XPU tile.

Tasks
  nll       Teacher-forced loss on the validation split (reasoning + answer given), for every ablation
            mode, one model load. Two numbers per mode: ``nll_all`` (whole assistant turn, the training
            loss) and ``nll_answer`` (final answer only). Cheap, so it is the sensitive probe.
  gen       Greedy generation on the held-out test split, one mode per process; GO terms parsed from the
            completion are propagated to ancestors and scored per aspect (MF/BP/CC) like BioReason-Pro's
            CAFA evaluation: mean per-protein F1, plus CAFA-style precision/recall/F on the same sets.
  baseline  No model: score the GO-GPT terms that are already in the prompt (``go_pred``). Any model
            number must be read against this, because the prompt hands the model those terms.

Ablation modes (names in MODES) combine three independent switches, all applied to the *input* only; the
target reasoning/answer stay real, as in the DNA ablations of eval_kegg_aurora.py:
  protein   real | shuffled (another protein's sequence) | blank (poly-G of the same length)
  go_graph  real | zero    (GO-graph tokens replaced by zeros, i.e. the GO encoder output is removed)
  hints     all  | no_gopred (drop GO-GPT terms from the prompt) | none (also drop InterPro and PPI text)

Usage (compute node, after `module load frameworks` + venv; GO_OBO_PATH and GO_EMBEDDINGS_PATH exported):
  python applications/bioreason/eval_protein_aurora.py --task nll --ckpt <ckpt> [--base-ckpt <m0>] \
      --outdir <dir> --limit 150
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
for p in (REPO, HERE):
    if p not in sys.path:
        sys.path.insert(0, p)

import torch  # noqa: E402

MODES = {
    "real": ("real", "real", "all"),
    "protein_shuffled": ("shuffled", "real", "all"),
    "protein_blank": ("blank", "real", "all"),
    "go_zero": ("real", "zero", "all"),
    "no_protein_go": ("blank", "zero", "all"),
    "nogopred_real": ("real", "real", "no_gopred"),
    "nohint_real": ("real", "real", "none"),
    "nohint_protein_shuffled": ("shuffled", "real", "none"),
    "nohint_protein_blank": ("blank", "real", "none"),
    "nohint_go_zero": ("real", "zero", "none"),
    "nohint_no_protein_go": ("blank", "zero", "none"),
}
GEN_DEFAULT = "real,protein_shuffled,protein_blank,go_zero,nohint_real,nohint_protein_blank"
ROOTS = {"MF": "GO:0003674", "BP": "GO:0008150", "CC": "GO:0005575"}
NS_TO_ASPECT = {"molecular_function": "MF", "biological_process": "BP", "cellular_component": "CC"}
GO_RE = re.compile(r"GO:\d{7}")
GT_COLUMN = {"MF": "go_mf", "BP": "go_bp", "CC": "go_cc"}
DATASETS = {
    "val": ("wanglab/bioreason-pro-sft-reasoning-data", "validation"),
    "test": ("wanglab/bioreason-pro-test-data", "test"),
}


# --------------------------------------------------------------------------- GO scoring (no torch)
def load_go(obo_path: str):
    """(aspect of each term, ancestors of each term incl. itself) from go-basic.obo (is_a + part_of)."""
    aspect, parents, cur = {}, {}, None

    def flush():
        if cur and cur.get("id") and not cur.get("obsolete"):
            aspect[cur["id"]] = NS_TO_ASPECT.get(cur.get("ns"))
            parents[cur["id"]] = cur["parents"]

    with open(obo_path) as f:
        for raw in f:
            line = raw.strip()
            if line.startswith("["):
                flush()
                cur = {"parents": []} if line == "[Term]" else None
            elif cur is not None and ":" in line:
                key, _, value = line.partition(":")
                value = value.strip()
                if key == "id":
                    cur["id"] = value
                elif key == "namespace":
                    cur["ns"] = value
                elif key == "is_obsolete":
                    cur["obsolete"] = value == "true"
                elif key == "is_a" or (key == "relationship" and value.startswith("part_of")):
                    m = GO_RE.search(value)
                    if m:
                        cur["parents"].append(m.group())
        flush()
    cache: dict[str, frozenset] = {}

    def ancestors(term: str) -> frozenset:
        if term not in cache:
            cache[term] = frozenset()  # cycle guard
            out = {term}
            for par in parents.get(term, ()):
                out |= ancestors(par)
            cache[term] = frozenset(out)
        return cache[term]

    return aspect, ancestors


def _as_set(values) -> set[str]:
    return {str(v) for v in values} if values is not None and len(values) else set()


def score_prediction(text: str, row: dict, aspect: dict, ancestors) -> dict:
    """Per-aspect precision/recall/F1 of the GO terms in ``text`` against the row's annotations."""
    pred = set()
    for term in set(GO_RE.findall(text)):
        if term in aspect:
            pred |= ancestors(term)
    out = {}
    for asp, col in GT_COLUMN.items():
        gt = _as_set(row.get(col)) - {ROOTS[asp]}
        if not gt:
            continue
        p = {t for t in pred if aspect.get(t) == asp} - {ROOTS[asp]}
        tp = len(p & gt)
        prec = tp / len(p) if p else None
        rec = tp / len(gt)
        f1 = 2 * prec * rec / (prec + rec) if prec and rec else 0.0
        out[asp] = {"prec": prec, "rec": rec, "f1": f1, "n_pred": len(p), "n_gt": len(gt)}
    return out


def summarize_scores(per_example: list[dict]) -> dict:
    """Aggregate per-example scores: mean F1 over proteins (0 if no prediction) and CAFA-style P/R/F."""
    res = {}
    for asp in ROOTS:
        rows = [e[asp] for e in per_example if asp in e]
        if not rows:
            continue
        precs = [r["prec"] for r in rows if r["prec"] is not None]
        prec = sum(precs) / len(precs) if precs else 0.0
        rec = sum(r["rec"] for r in rows) / len(rows)
        res[asp] = {
            "n": len(rows),
            "mean_f1": sum(r["f1"] for r in rows) / len(rows),
            "precision": prec,
            "recall": rec,
            "cafa_f": 2 * prec * rec / (prec + rec) if prec + rec else 0.0,
            "coverage": len(precs) / len(rows),
        }
    if res:
        res["overall_mean_f1"] = sum(v["mean_f1"] for v in res.values()) / len(res)
    return res


def split_views(completion: str) -> dict[str, str]:
    """``full`` is the whole completion (reasoning included, BioReason-Pro's reasoning_mode); ``answer`` is
    the text after the last </think>, empty when the model never closed its reasoning."""
    answer = completion.rsplit("</think>", 1)[1] if "</think>" in completion else ""
    return {"full": completion, "answer": answer}


# --------------------------------------------------------------------------- data
def load_rows(split: str, limit: int | None, seed: int) -> list[dict]:
    from datasets import load_dataset
    from huggingface_hub import snapshot_download

    repo, name = DATASETS[split]
    root = snapshot_download(repo, repo_type="dataset", local_files_only=True)
    files = sorted(f for f in _walk(root) if os.path.basename(f).startswith(name) and f.endswith(".parquet"))
    ds = load_dataset("parquet", data_files=files, split="train")
    idx = list(range(len(ds)))
    random.Random(seed).shuffle(idx)
    if limit:
        idx = idx[:limit]
    return [_normalize(ds[i]) for i in idx]


def _normalize(row: dict) -> dict:
    """The test split stores GO annotations as strings like "['GO:0003674', ...]"; the SFT split uses lists
    (what training saw). Make both lists, with empty -> None, so prompts and scoring behave identically."""
    for col in GT_COLUMN.values():
        v = row.get(col)
        if isinstance(v, str):
            v = GO_RE.findall(v)
        row[col] = list(v) if v is not None and len(v) else None
    return row


def _walk(root):
    for d, _, fs in os.walk(root, followlinks=True):
        for f in fs:
            yield os.path.join(d, f)


def ablate_hints(row: dict, hints: str) -> dict:
    r = dict(row)
    if hints in ("no_gopred", "none"):
        r["go_pred"] = ""
    if hints == "none":
        r["interpro_formatted"] = ""
        r["ppi_formatted"] = ""
    return r


# --------------------------------------------------------------------------- model + batch building
def make_builder(model, cfg):
    from src.data.bioreason_pro_prompt import build_prompt
    from src.data.multimodal import StreamingMultimodalDataset
    from src.encoders.protein import tokenize_protein
    from src.train import (
        _resolve_dataset_overrides,
        build_bio_dataset_kwargs,
        build_training_config,
    )

    mc = model.config
    tc = build_training_config(cfg, mc, output_dir="/tmp", seed=0)
    helper = StreamingMultimodalDataset(
        tokenizer=model.backbone_tokenizer,
        model_config=mc,
        dataset_overrides=_resolve_dataset_overrides(cfg),
        **build_bio_dataset_kwargs("bioreason_sft", tc, mc),
    )
    tok = model.backbone_tokenizer
    tok_kwargs = dict(return_tensors="pt", padding=False, truncation=False, add_special_tokens=False)

    def build(row, donor, mode: str, with_target: bool):
        pmode, _, hints = MODES[mode]
        prompt = build_prompt(row)  # the target reasoning/answer always come from the real row
        if hints != "all":
            prompt["user"] = build_prompt(ablate_hints(row, hints))["user"]
        seq = row["sequence"]
        if pmode == "shuffled":
            seq = donor["sequence"]
        elif pmode == "blank":
            seq = "G" * min(len(row["sequence"]), mc.max_protein_length)
        prot = tokenize_protein(helper.protein_tokenizer, seq, mc.max_protein_length)
        batch = {
            "protein": {k: v.unsqueeze(0) for k, v in prot.items()},
            "go_graph": torch.zeros(1, 1),
        }
        if not with_target:
            _, prompt_text = helper._render_protein_prompt_text({**prompt, "reasoning": "", "answer": ""})
            ids = tok(prompt_text, **tok_kwargs).input_ids
            batch["text"] = ids
            batch["_metadata"] = [f"{ids.shape[1]} 0"]
            return batch
        full_text, prompt_text = helper._render_protein_prompt_text(prompt)
        ids = tok(full_text, **tok_kwargs).input_ids
        if ids.shape[1] > helper.max_text_tokens:
            return None  # training skipped these rows too
        n_prompt = tok(prompt_text, **tok_kwargs).input_ids.shape[1]
        # Everything before the final answer: prompt, <think> reasoning </think>.
        body = f"<think>\n{prompt['reasoning']}\n</think>\n\n" if prompt.get("reasoning") else ""
        n_pre = tok(prompt_text + body, **tok_kwargs).input_ids.shape[1]
        batch["text"] = ids
        batch["_n"] = (n_prompt, n_pre, ids.shape[1])
        return batch

    return build


class GoZero:
    """Replace the GO encoder output with zeros (keeps shapes and pad mask) for the go_graph=zero modes."""

    def __init__(self, model):
        self.enc = model.encoders["go_graph"]
        self.orig = self.enc.forward
        self.on = False

        def forward(*a, **k):
            out = self.orig(*a, **k)
            return torch.zeros_like(out) if self.on else out

        self.enc.forward = forward


# --------------------------------------------------------------------------- tasks
def run_nll(model, cfg, rows, modes, outdir, device, ek):
    build = make_builder(model, cfg)
    gz = GoZero(model)
    for mode in modes:
        gz.on = MODES[mode][1] == "zero"
        t0 = time.time()
        tot = {"all": [0.0, 0], "answer": [0.0, 0]}
        per_ex = []
        for i, row in enumerate(rows):
            batch = build(row, rows[(i + 1) % len(rows)], mode, with_target=True)
            if batch is None:
                continue
            n_prompt, n_pre, n_total = batch.pop("_n")
            losses = {}
            for key, start in (("all", n_prompt), ("answer", n_pre)):
                n_tgt = n_total - start
                if n_tgt < 1:
                    continue
                b = dict(batch, _metadata=[f"{start} {n_tgt}"])
                with torch.no_grad(), torch.autocast(device_type=device.type, dtype=torch.bfloat16,
                                                     enabled=device.type != "cpu"):
                    _, loss = model(ek._to(b, device), labels=b["text"].to(device))
                losses[key] = float(loss)
                tot[key][0] += float(loss) * n_tgt
                tot[key][1] += n_tgt
            per_ex.append(losses)
        res = {"task": "nll", "mode": mode, "n": len(per_ex), "seconds": round(time.time() - t0, 1),
               **{f"nll_{k}": (v[0] / v[1] if v[1] else None) for k, v in tot.items()}}
        print(f"[nll] {mode}: {json.dumps({k: res[k] for k in ('n', 'nll_all', 'nll_answer')})}", flush=True)
        with open(os.path.join(outdir, f"nll_{mode}.json"), "w") as f:
            json.dump({**res, "per_example": per_ex}, f)


def run_gen(model, cfg, rows, mode, outdir, device, ek, max_new_tokens, obo, suffix=""):
    aspect, ancestors = load_go(obo)
    build = make_builder(model, cfg)
    tok = model.backbone_tokenizer
    gz = GoZero(model)
    gz.on = MODES[mode][1] == "zero"
    records, t0 = [], time.time()
    # Resumable: each finished protein is appended to a .jsonl, so a job killed at walltime loses little.
    partial = os.path.join(outdir, f"gen_{mode}{suffix}.partial.jsonl")
    if os.path.exists(partial):
        with open(partial) as f:
            records = [json.loads(line) for line in f if line.strip()]
        print(f"[gen] resuming {mode}{suffix}: {len(records)} proteins already done", flush=True)
    done = {r["protein_id"] for r in records}
    for i, row in enumerate(rows):
        if row.get("protein_id") in done:
            continue
        batch = build(row, rows[(i + 1) % len(rows)], mode, with_target=False)
        with torch.no_grad(), torch.autocast(device_type=device.type, dtype=torch.bfloat16,
                                             enabled=device.type != "cpu"):
            out = model.generate(ek._to(batch, device), max_new_tokens=max_new_tokens, do_sample=False,
                                 pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id)
        completion = tok.decode(out[0], skip_special_tokens=True)
        views = split_views(completion)
        records.append({
            "protein_id": row.get("protein_id"),
            "completion": completion,
            "closed_think": "</think>" in completion,
            "scores": {v: score_prediction(t, row, aspect, ancestors) for v, t in views.items()},
        })
        with open(partial, "a") as f:
            f.write(json.dumps(records[-1]) + "\n")
        if (i + 1) % 5 == 0 or i == 0:
            s = summarize_scores([r["scores"]["full"] for r in records])
            print(f"[gen] {mode} {i + 1}/{len(rows)} ({time.time() - t0:.0f}s) "
                  f"overall_f1(full)={s.get('overall_mean_f1', 0):.3f}", flush=True)
    res = {"task": "gen", "mode": mode, "n": len(records), "seconds": round(time.time() - t0, 1),
           "closed_think_rate": sum(r["closed_think"] for r in records) / max(len(records), 1),
           **{f"metrics_{v}": summarize_scores([r["scores"][v] for r in records]) for v in ("full", "answer")}}
    with open(os.path.join(outdir, f"gen_{mode}{suffix}.json"), "w") as f:
        json.dump({**res, "records": records}, f)
    print(f"[gen] {mode} done: {json.dumps({k: v for k, v in res.items() if k.startswith('metrics_full')})[:400]}",
          flush=True)


def run_baseline(rows, outdir, obo):
    aspect, ancestors = load_go(obo)
    per = [score_prediction(str(r.get("go_pred") or ""), r, aspect, ancestors) for r in rows]
    gt_text = [" ".join(sum((list(r.get(c) or []) for c in GT_COLUMN.values()), [])) for r in rows]
    upper = [score_prediction(t, r, aspect, ancestors) for t, r in zip(gt_text, rows, strict=True)]
    res = {"task": "baseline", "n": len(rows), "copy_go_pred": summarize_scores(per),
           "ground_truth_upper_bound": summarize_scores(upper)}
    with open(os.path.join(outdir, "baseline.json"), "w") as f:
        json.dump(res, f)
    print(json.dumps(res, indent=1))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task", choices=("nll", "gen", "baseline"), required=True)
    ap.add_argument("--ckpt", help="checkpoint dir with model.safetensors (omit for the untrained model)")
    ap.add_argument("--base-ckpt", help="loaded first; --ckpt overlays it (Stage A holds no backbone: use M0)")
    ap.add_argument("--modes", default=None, help=f"comma list from {sorted(MODES)}; nll default: all")
    ap.add_argument("--split", choices=tuple(DATASETS), default=None, help="default: val for nll, test for gen")
    ap.add_argument("--limit", type=int, default=150)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-new-tokens", type=int, default=2048)
    ap.add_argument("--shard", default=None, help="k/n: process every n-th protein starting at k (gen only); "
                    "use --limit 0 for the whole split")
    ap.add_argument("--outdir", required=True)
    args, hydra_overrides = ap.parse_known_args()
    os.makedirs(args.outdir, exist_ok=True)
    obo = os.environ["GO_OBO_PATH"]
    split = args.split or ("val" if args.task == "nll" else "test")
    rows = load_rows(split, args.limit or None, args.seed)
    suffix = ""
    if args.shard:
        k, n = (int(x) for x in args.shard.split("/"))
        rows, suffix = rows[k::n], f"_s{k:03d}of{n:03d}"
    print(f"[eval] {args.task} on {split}: {len(rows)} proteins (seed {args.seed})", flush=True)
    if args.task == "baseline":
        return run_baseline(rows, args.outdir, obo)
    modes = (args.modes or (",".join(MODES) if args.task == "nll" else GEN_DEFAULT)).split(",")
    unknown = [m for m in modes if m not in MODES]
    if unknown:
        raise SystemExit(f"unknown modes {unknown}; choose from {sorted(MODES)}")
    if args.task == "gen" and len(modes) != 1:
        raise SystemExit("--task gen takes exactly one mode per process (run one process per tile)")

    os.environ.setdefault("MAX_SEQ_LENGTH", os.environ.get("MAX_SEQ_LENGTH_PRO", "4400"))
    import eval_kegg_aurora as ek

    overrides = ["model=prism_olmo3_7b_bioreason_pro", "training=bioreason_pro_sft_full", "+data=bioreason_pro"]
    overrides += hydra_overrides
    ckpts = [c for c in (args.base_ckpt, args.ckpt) if c]
    model, cfg = ek.load_eval_model(ckpts[0] if ckpts else None, overrides=overrides, extra_ckpts=ckpts[1:])
    device = next(model.parameters()).device
    if args.task == "nll":
        run_nll(model, cfg, rows, modes, args.outdir, device, ek)
    else:
        run_gen(model, cfg, rows, modes[0], args.outdir, device, ek, args.max_new_tokens, obo, suffix)


if __name__ == "__main__":
    main()
