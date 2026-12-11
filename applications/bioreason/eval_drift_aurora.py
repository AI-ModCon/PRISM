"""Distribution-level retention probes for the BioReason language model: perplexity and KL drift from the base model.

  ppl  Mean next-token NLL on held-out text the model was never fine-tuned on:
         bio     PubMedQA (pqa_labeled) abstracts, 1000 docs, first 512 tokens each
         general WikiText-2 test, 512-token windows
       A rise in NLL over the base is forgetting that shows up before accuracy does. The general corpus separates
       broad language drift from biology-specific drift.
  kl   KL(base || model) averaged over positions of the first 200 docs / windows of each corpus (256 tokens each). The
       base model's top-64 next-token log-probs are saved once (``--save-kl-ref``); every other model reads them and
       the rest of the distribution is one tail bucket on both sides, so the KL is a slight under-estimate of the full one.

    python applications/bioreason/eval_drift_aurora.py --name base --save-kl-ref --outdir <dir> model=prism_olmo3_7b_bioreason
    python applications/bioreason/eval_drift_aurora.py --name m0 --ckpt <step_final> --outdir <dir> model=...
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
for p in (REPO, HERE):
    if p not in sys.path:
        sys.path.insert(0, p)

HUB = os.path.join(os.environ.get("HF_HOME", "/flare/ModCon/abalaji/cache/model_weights"), "hub")
TOPK = 64


def corpora(n_kl: int = 200, kl_len: int = 256, max_len: int = 512) -> dict[str, list[str]]:
    import pandas as pd

    pq = glob.glob(os.path.join(HUB, "datasets--qiaojin--PubMedQA", "snapshots", "*", "pqa_labeled", "*.parquet"))[0]
    bio = [" ".join(d["contexts"]) for d in pd.read_parquet(pq)["context"]]
    wt = glob.glob(os.path.join(HUB, "datasets--Salesforce--wikitext", "snapshots", "*", "wikitext-2-raw-v1", "test-*.parquet"))[0]
    text = "".join(pd.read_parquet(wt)["text"])
    return {"bio": bio, "general": [text]}  # general is windowed after tokenisation


def windows(tok, texts: list[str], length: int, limit: int | None) -> list[list[int]]:
    out = []
    for t in texts:
        ids = tok(t, add_special_tokens=False).input_ids
        if len(texts) == 1:  # one long document: consecutive windows
            out += [ids[i: i + length] for i in range(0, len(ids) - length + 1, length)]
        else:
            out.append(ids[:length])
    return [w for w in out if len(w) > 8][:limit]


def kl_topk(ref_ids, ref_logp, model_logp):
    """KL(base || model) for one position given the base's top-k ids / log-probs and the model's log-probs on the same
    ids; the mass outside the top-k is one bucket on each side."""

    p = ref_logp.exp()
    tail_p = (1 - p.sum()).clamp_min(1e-9)
    q = model_logp.exp()
    tail_q = (1 - q.sum()).clamp_min(1e-9)
    return float((p * (ref_logp - model_logp)).sum() + tail_p * (tail_p.log() - tail_q.log())) if len(p) else 0.0


def nll_batch(lm, seqs, device, pad):
    import torch

    L = max(len(s) for s in seqs)
    ids = torch.full((len(seqs), L), pad, dtype=torch.long)
    mask = torch.zeros((len(seqs), L), dtype=torch.long)
    for b, s in enumerate(seqs):
        ids[b, : len(s)] = torch.tensor(s)
        mask[b, : len(s)] = 1
    with torch.no_grad():
        logits = lm(input_ids=ids.to(device), attention_mask=mask.to(device)).logits.float()
    logp = torch.log_softmax(logits[:, :-1], dim=-1)
    tgt = ids[:, 1:].to(device)
    tok_lp = logp.gather(-1, tgt.unsqueeze(-1)).squeeze(-1)
    valid = mask[:, 1:].to(device).bool()
    return logp, tok_lp, valid


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", required=True)
    ap.add_argument("--ckpt", default=None, help="omit for the untouched base model")
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--save-kl-ref", action="store_true", help="save this model's top-k log-probs as the KL reference")
    ap.add_argument("--wait-ref-min", type=int, default=90)
    ap.add_argument("--batch-size", type=int, default=8)
    args, overrides = ap.parse_known_args()
    os.makedirs(args.outdir, exist_ok=True)
    os.environ.setdefault("MAX_SEQ_LENGTH", "4096")
    import eval_kegg_aurora as ek
    import torch

    model, _ = ek.load_eval_model(args.ckpt, None, overrides)
    lm, tok = model.backbone, model.backbone_tokenizer
    lm.eval()
    device = next(lm.parameters()).device
    pad = tok.pad_token_id if tok.pad_token_id is not None else 0
    texts = corpora()
    ref_path = os.path.join(args.outdir, "kl_ref.pt")
    result = {"name": args.name, "ckpt": args.ckpt, "ppl": {}, "kl": {}}
    ref = {}
    with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type != "cpu"):
        for corpus, tx in texts.items():
            t0 = time.time()
            seqs = windows(tok, tx, 512, 1000 if corpus == "bio" else 200)
            tot, n, per_doc = 0.0, 0, []
            for s in range(0, len(seqs), args.batch_size):
                _, tok_lp, valid = nll_batch(lm, seqs[s: s + args.batch_size], device, pad)
                for b in range(tok_lp.shape[0]):
                    v = tok_lp[b][valid[b]]
                    per_doc.append(float(-v.mean()))
                    tot += float(-v.sum())
                    n += int(v.numel())
            result["ppl"][corpus] = {"n_docs": len(seqs), "n_tokens": n, "nll": tot / n, "ppl": float(torch.exp(torch.tensor(tot / n))),
                                     "per_doc_nll": per_doc, "seconds": round(time.time() - t0, 1)}
            print(f"[drift] {args.name} {corpus}: nll={tot / n:.4f} ppl={result['ppl'][corpus]['ppl']:.3f} docs={len(seqs)}", flush=True)
        # KL stage: first 200 docs/windows, 256 tokens each
        if not args.save_kl_ref:
            waited = 0
            while not os.path.exists(ref_path):
                if waited > args.wait_ref_min * 60:
                    raise SystemExit(f"KL reference {ref_path} never appeared")
                time.sleep(30)
                waited += 30
            time.sleep(5)
            ref = torch.load(ref_path)
        for corpus, tx in texts.items():
            seqs = windows(tok, tx, 256, 200)
            ref_c, kls = {}, []
            for s in range(0, len(seqs), args.batch_size):
                logp, _, valid = nll_batch(lm, seqs[s: s + args.batch_size], device, pad)
                for b in range(logp.shape[0]):
                    i = s + b
                    n_pos = int(valid[b].sum())
                    lp = logp[b, :n_pos]
                    if args.save_kl_ref:
                        top = lp.topk(TOPK, dim=-1)
                        ref_c[i] = (top.indices.cpu(), top.values.cpu())
                        continue
                    ids, rlp = ref[corpus][i]
                    mlp = lp.cpu().gather(-1, ids)
                    kls += [kl_topk(ids[k], rlp[k], mlp[k]) for k in range(n_pos)]
            if args.save_kl_ref:
                ref[corpus] = ref_c
            else:
                result["kl"][corpus] = {"n_positions": len(kls), "kl_mean": sum(kls) / len(kls)}
                print(f"[drift] {args.name} {corpus}: KL(base||model)={result['kl'][corpus]['kl_mean']:.5f}", flush=True)
    if args.save_kl_ref:
        torch.save(ref, ref_path + ".tmp")
        os.replace(ref_path + ".tmp", ref_path)
        print(f"[drift] saved KL reference -> {ref_path}", flush=True)
    with open(os.path.join(args.outdir, f"drift__{args.name}.json"), "w") as f:
        json.dump(result, f)


if __name__ == "__main__":
    main()
