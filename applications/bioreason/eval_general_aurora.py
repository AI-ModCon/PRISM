"""General-ability benchmarks for the BioReason language model, to measure retained ability after fine-tuning.

Text-only, scored by log-likelihood (no generation, so a Think model's output format cannot move the score):
  hellaswag      0-shot, 4 endings, lm-eval-harness preprocessing; primary metric acc_norm (loglik / ending chars).
  mmlu_pro_bio   MMLU-Pro "biology" test split (717 questions, up to 10 options), 5-shot from the 5 biology validation
                 items (no chain of thought); the answer is the option letter with the highest next-token logit.
  openbookqa     0-shot, 4 choices, acc_norm (optional third check; plotted in the Carbon-X release figures).
The model is run through the BioReason wrapper's backbone (``model.backbone``), the same weights the multimodal
model uses on text, so ``--ckpt`` omitted evaluates the untouched Olmo-3-7B-Think (the baseline). Per-item results are
saved so the report can do paired comparisons.

    python applications/bioreason/eval_general_aurora.py --name m0 --ckpt <step_final> --outdir <dir> \
        model=prism_olmo3_7b_bioreason
"""

from __future__ import annotations

import argparse
import glob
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

HUB = os.path.join(os.environ.get("HF_HOME", "/flare/ModCon/abalaji/cache/model_weights"), "hub")
LETTERS = "ABCDEFGHIJ"
CHANCE = {"hellaswag": 0.25, "mmlu_pro_bio": 0.10, "openbookqa": 0.25}  # mmlu_pro_bio: most items have 10 options


def _parquet(repo: str, pattern: str) -> str:
    files = glob.glob(os.path.join(HUB, f"datasets--{repo.replace('/', '--')}", "snapshots", "*", pattern))
    if not files:
        raise FileNotFoundError(f"{repo}: no {pattern} under {HUB} (download on a login node first)")
    return files[0]


# ----------------------------------------------------------------------------------------- prompt construction
def hs_preprocess(text: str) -> str:
    """lm-eval-harness HellaSwag cleaning."""
    text = text.strip().replace(" [title]", ". ")
    text = re.sub(r"\[.*?\]", "", text)
    return text.replace("  ", " ")


def hellaswag_items(limit: int | None, seed: int) -> list[dict]:
    import pandas as pd

    df = pd.read_parquet(_parquet("Rowan/hellaswag", "data/validation-*.parquet"))
    rows = list(df.itertuples(index=False))
    random.Random(seed).shuffle(rows)
    out = []
    for r in rows[:limit] if limit else rows:
        ctx = hs_preprocess(f"{r.activity_label}: {r.ctx_a} {r.ctx_b.capitalize()}")
        out.append({"id": f"hs-{r.ind}", "ctx": ctx, "conts": [" " + hs_preprocess(e) for e in r.endings],
                    "gold": int(r.label)})
    return out


def openbookqa_items() -> list[dict]:
    import pandas as pd

    df = pd.read_parquet(_parquet("allenai/openbookqa", "main/test-*.parquet"))
    return [{"id": f"obqa-{r.id}", "ctx": r.question_stem, "conts": [" " + t for t in r.choices["text"]],
             "gold": list(r.choices["label"]).index(r.answerKey)} for r in df.itertuples(index=False)]


def _mmlu_block(question: str, options: list[str], answer: str | None) -> str:
    opts = "\n".join(f"{LETTERS[i]}. {o}" for i, o in enumerate(options))
    return f"Question: {question}\n{opts}\nAnswer:" + (f" {answer}\n\n" if answer else "")


def mmlu_pro_bio_items() -> list[dict]:
    import pandas as pd

    val = pd.read_parquet(_parquet("TIGER-Lab/MMLU-Pro", "data/validation-*.parquet"))
    test = pd.read_parquet(_parquet("TIGER-Lab/MMLU-Pro", "data/test-*.parquet"))
    shots = val[val.category == "biology"].sort_values("question_id")
    head = "The following are multiple choice questions (with answers) about biology.\n\n" + "".join(
        _mmlu_block(r.question, list(r.options), r.answer) for r in shots.itertuples(index=False))
    out = []
    for r in test[test.category == "biology"].sort_values("question_id").itertuples(index=False):
        out.append({"id": f"mmlupro-{r.question_id}", "prompt": head + _mmlu_block(r.question, list(r.options), None),
                    "n_opt": len(r.options), "gold": int(r.answer_index)})
    return out


# ----------------------------------------------------------------------------------------- scoring
def score_loglik(model, tok, items, device, batch_size=16):
    """Sum log-prob of each continuation given its context. Returns per-item dict with ll and acc / acc_norm hits."""
    import torch

    reqs = []  # (item index, choice index, ctx ids, cont ids)
    for i, it in enumerate(items):
        ctx_ids = tok(it["ctx"], add_special_tokens=False).input_ids
        for j, c in enumerate(it["conts"]):
            whole = tok(it["ctx"] + c, add_special_tokens=False).input_ids
            reqs.append((i, j, whole[: len(ctx_ids)], whole[len(ctx_ids):] or whole[-1:]))
    order = sorted(range(len(reqs)), key=lambda k: -(len(reqs[k][2]) + len(reqs[k][3])))
    ll = {}
    pad = tok.pad_token_id if tok.pad_token_id is not None else 0
    for s in range(0, len(order), batch_size):
        chunk = [reqs[k] for k in order[s: s + batch_size]]
        seqs = [c[2] + c[3] for c in chunk]
        L = max(len(x) for x in seqs)
        ids = torch.full((len(seqs), L), pad, dtype=torch.long)
        mask = torch.zeros((len(seqs), L), dtype=torch.long)
        for b, x in enumerate(seqs):
            ids[b, : len(x)] = torch.tensor(x)
            mask[b, : len(x)] = 1
        with torch.no_grad():
            logits = model(input_ids=ids.to(device), attention_mask=mask.to(device)).logits.float()
        logp = torch.log_softmax(logits, dim=-1)
        for b, (i, j, cx, ct) in enumerate(chunk):
            pos = torch.arange(len(cx) - 1, len(cx) + len(ct) - 1, device=device)
            tgt = torch.tensor(ct, device=device)
            ll[(i, j)] = float(logp[b, pos, tgt].sum())
    out = []
    for i, it in enumerate(items):
        lls = [ll[(i, j)] for j in range(len(it["conts"]))]
        norm = [x / max(len(c), 1) for x, c in zip(lls, it["conts"], strict=False)]
        out.append({"id": it["id"], "gold": it["gold"], "ll": lls, "scores": lls,
                    "acc": int(max(range(len(lls)), key=lls.__getitem__) == it["gold"]),
                    "acc_norm": int(max(range(len(norm)), key=norm.__getitem__) == it["gold"])})
    return out


def score_letters(model, tok, items, device):
    """MMLU-style: compare next-token logits of the option letters after the few-shot prompt."""
    import torch

    letter_ids = [tok(" " + ch, add_special_tokens=False).input_ids[-1] for ch in LETTERS]
    out = []
    for it in items:
        ids = tok(it["prompt"], add_special_tokens=False, return_tensors="pt").input_ids.to(device)
        with torch.no_grad():
            logits = model(input_ids=ids).logits[0, -1].float()
        sc = logits[letter_ids[: it["n_opt"]]]
        out.append({"id": it["id"], "gold": it["gold"], "pred": int(sc.argmax()), "scores": sc.tolist(), "acc": int(int(sc.argmax()) == it["gold"]),
                    "acc_norm": int(int(sc.argmax()) == it["gold"])})
    return out


TASKS = {"hellaswag": "ll", "mmlu_pro_bio": "letters", "openbookqa": "ll"}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", required=True, help="label stored in the output file name")
    ap.add_argument("--ckpt", default=None, help="checkpoint dir; omit to evaluate the untouched base model")
    ap.add_argument("--tasks", default="hellaswag,mmlu_pro_bio")
    ap.add_argument("--limit-hellaswag", type=int, default=2000, help="seeded subset size (0 = all 10042)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--outdir", required=True)
    args, overrides = ap.parse_known_args()
    os.makedirs(args.outdir, exist_ok=True)
    os.environ.setdefault("MAX_SEQ_LENGTH", "4096")
    import eval_kegg_aurora as ek
    import torch

    model, _ = ek.load_eval_model(args.ckpt, None, overrides)
    lm, tok = model.backbone, model.backbone_tokenizer
    device = next(lm.parameters()).device
    lm.eval()
    for task in args.tasks.split(","):
        t0 = time.time()
        if task == "hellaswag":
            items = hellaswag_items(args.limit_hellaswag or None, args.seed)
        elif task == "openbookqa":
            items = openbookqa_items()
        elif task == "mmlu_pro_bio":
            items = mmlu_pro_bio_items()
        else:
            raise SystemExit(f"unknown task {task}")
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type != "cpu"):
            rows = score_letters(lm, tok, items, device) if TASKS[task] == "letters" else score_loglik(lm, tok, items, device)
        res = {"task": task, "name": args.name, "ckpt": args.ckpt, "n": len(rows),
               "acc": sum(r["acc"] for r in rows) / len(rows), "acc_norm": sum(r["acc_norm"] for r in rows) / len(rows),
               "chance": CHANCE[task], "seconds": round(time.time() - t0, 1)}
        print(f"[general] {args.name} {task}: n={res['n']} acc={res['acc']:.4f} acc_norm={res['acc_norm']:.4f}", flush=True)
        with open(os.path.join(args.outdir, f"{task}__{args.name}.json"), "w") as f:
            json.dump({**res, "items": rows}, f)


if __name__ == "__main__":
    main()
