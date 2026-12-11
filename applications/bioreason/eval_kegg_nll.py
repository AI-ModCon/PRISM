"""Teacher-forced loss on KEGG test reasoning traces: a forgetting probe more sensitive than 146-question accuracy.

For each KEGG test item the full assistant turn (``<think>`` reasoning, ``</think>``, ``Answer: <answer>..</answer>``,
eos) is fed with the DNA as input and the loss is averaged over (a) the whole assistant turn and (b) the answer text
after ``</think>`` only. DNA modes as in eval_kegg_aurora.py: real | shuffled | blank. Writes one JSON per mode.

    python applications/bioreason/eval_kegg_nll.py --ckpt <step_final> --data <kegg test> --outdir <dir> \
        --modes real,blank model=prism_olmo3_7b_bioreason

A Stage-B (protein) checkpoint loads into the DNA-only preset: backbone and DNA projector keys match and the
protein/GO keys are ignored (strict=False in load_model_weights_only).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
for p in (REPO, HERE):
    if p not in sys.path:
        sys.path.insert(0, p)

import torch  # noqa: E402
from eval_kegg_aurora import BLANK_DNA, DNA_MODES, _to, load_eval_model  # noqa: E402


def make_nll_builder(model, cfg, dna_mode: str):
    from src.data.multimodal import StreamingMultimodalDataset
    from src.train import (
        _resolve_dataset_overrides,
        build_bio_dataset_kwargs,
        build_training_config,
    )

    mc = model.config
    tc = build_training_config(cfg, mc, output_dir="/tmp", seed=0)
    helper = StreamingMultimodalDataset(
        tokenizer=model.backbone_tokenizer, model_config=mc, dataset_overrides=_resolve_dataset_overrides(cfg),
        **build_bio_dataset_kwargs("bioreason_sft", tc, mc),  # is_sft: the assistant turn is rendered
    )
    tok = model.backbone_tokenizer
    kw = dict(return_tensors="pt", add_special_tokens=False)

    def build(item, donor):
        d = helper._process_dna_bioreason(item)
        full_text, prompt_text = helper._render_dna_prompt_text(d["prompt"])
        ids = tok(full_text, **kw).input_ids
        n_prompt = tok(prompt_text, **kw).input_ids.shape[1]
        marker = "</think>\n\n"
        cut = full_text.find(marker)
        n_pre = tok(full_text[: cut + len(marker)], **kw).input_ids.shape[1] if cut >= 0 else n_prompt
        if dna_mode == "shuffled":
            ref, var = helper._process_dna_bioreason(donor)["dna_sequences"]
        elif dna_mode == "blank":
            ref, var = BLANK_DNA, BLANK_DNA
        else:
            ref, var = d["dna_sequences"]
        dna = {}
        for key, seq in (("dna_reference", ref), ("dna_variant", var)):
            enc = helper.dna_tokenizer(seq, return_tensors="pt", padding="max_length", truncation=True,
                                       max_length=mc.max_dna_length)
            dna[key] = {"input_ids": enc["input_ids"], "attention_mask": enc["attention_mask"]}
        return {"text": ids, "dna": dna}, n_prompt, n_pre, ids.shape[1]

    return build


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--modes", default="real,blank")
    ap.add_argument("--limit", type=int, default=None)
    args, overrides = ap.parse_known_args()
    from datasets import load_from_disk

    ds = load_from_disk(args.data)
    model, cfg = load_eval_model(args.ckpt, None, overrides)
    device = next(model.parameters()).device
    n = len(ds) if args.limit is None else min(args.limit, len(ds))
    os.makedirs(args.outdir, exist_ok=True)
    for mode in args.modes.split(","):
        assert mode in DNA_MODES, mode
        build, t0 = make_nll_builder(model, cfg, mode), time.time()
        tot, per = {"all": [0.0, 0], "answer": [0.0, 0]}, []
        for i in range(n):
            batch, n_prompt, n_pre, n_total = build(ds[i], ds[(i + 1) % len(ds)])
            ex = {}
            for key, start in (("all", n_prompt), ("answer", n_pre)):
                n_tgt = n_total - start
                if n_tgt < 1:
                    continue
                b = dict(batch, _metadata=[f"{start} {n_tgt}"])
                with torch.no_grad(), torch.autocast(device_type=device.type, dtype=torch.bfloat16,
                                                     enabled=device.type != "cpu"):
                    _, loss = model(_to(b, device), labels=b["text"].to(device))
                ex[key] = float(loss)
                tot[key][0] += float(loss) * n_tgt
                tot[key][1] += n_tgt
            per.append(ex)
        res = {"task": "kegg_nll", "mode": mode, "n": len(per), "ckpt": args.ckpt, "seconds": round(time.time() - t0, 1),
               **{f"nll_{k}": (v[0] / v[1] if v[1] else None) for k, v in tot.items()}}
        print(f"[kegg-nll] {mode}: {json.dumps({k: res[k] for k in ('n', 'nll_all', 'nll_answer')})}", flush=True)
        with open(os.path.join(args.outdir, f"kegg_nll_{mode}.json"), "w") as f:
            json.dump({**res, "per_example": per}, f)


if __name__ == "__main__":
    main()
