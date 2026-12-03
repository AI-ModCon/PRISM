"""Probe: does the DNA signal survive the NT encoder and the projector?

Two questions, asked at two points in the BioReason pipeline (no LLM generation needed):

  Q1 sequence content  -- can the 6-mer tokens be read back from the representation?
       encoder: NT's own MLM head on its last hidden state (token recovery accuracy)
       encoder, projector: a linear probe (6-mer id from the per-token vector), fit on
       the first --fit examples, scored on the rest. Chance is the majority 6-mer rate.
  Q2 variant location  -- is the reference/variant difference localised at the changed token?
       per-token diff = ||h_var[i] - h_ref[i]||; predicted location = argmax over valid tokens.
       Scored top-1 / top-5 / within +-1 token of the true differing token(s), against
       (a) uniform chance, (b) a constant-position prior (best single index), and
       (c) a shuffled control (var from another example, so no true location exists).

The ground truth comes from the tokenizer, not from the model: the true token set is where
tokenizer(ref).input_ids != tokenizer(var).input_ids. The script also reports how the variant
position is distributed, since a variant that is always centred makes a constant guess strong.

  python applications/bioreason/probe_dna_variant.py \\
      --ckpt $PRISM_OUTPUT_ROOT/BIOREASON-PROJECTOR-KEGG/<tag>/checkpoints/step_final \\
      --data $PRISM_DATA_ROOT/dna_local_shards_test/kegg --output probe.json [--limit 40]

--ckpt none probes the untrained (random) projector, a useful floor for the post-projector rows.
Layers beyond the projector (the LLM's own hidden states) are not probed here.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
from collections import Counter

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if REPO not in sys.path:
    sys.path.insert(0, REPO)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch  # noqa: E402


def true_token_set(ref_ids: list[int], var_ids: list[int]) -> list[int]:
    """Token indices at which the two tokenisations differ (the shorter is padded with -1)."""
    n = max(len(ref_ids), len(var_ids))
    r = ref_ids + [-1] * (n - len(ref_ids))
    v = var_ids + [-1] * (n - len(var_ids))
    return [i for i in range(n) if r[i] != v[i]]


def first_diff_char(ref: str, var: str) -> int | None:
    for i, (a, b) in enumerate(zip(ref, var, strict=False)):
        if a != b:
            return i
    return None if len(ref) == len(var) else min(len(ref), len(var))


@torch.no_grad()
def encode(model, tok, seq: str, max_len: int, device):
    """(input_ids, valid mask, encoder output E, projected P, MLM logits) for one sequence."""
    enc = tok(seq, return_tensors="pt", padding="max_length", truncation=True, max_length=max_len)
    ids = enc["input_ids"].to(device)
    am = enc["attention_mask"].to(device)
    nt = model.encoders["dna"]
    out = nt.model(input_ids=ids, attention_mask=am, output_hidden_states=True)
    h = out.hidden_states[-1]
    e = nt.proj(h)
    p = model.projectors["dna"](e)
    return ids[0].cpu(), am[0].bool().cpu(), e[0].float().cpu(), p[0].float().cpu(), out.logits[0].float().cpu()


def diff_scores(a: torch.Tensor, b: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    s = (a - b).norm(dim=-1)
    return s.masked_fill(~valid, float("-inf"))


def hit_stats(scores: torch.Tensor, truth: list[int], n_valid: int) -> dict:
    top = scores.topk(min(5, int(torch.isfinite(scores).sum()))).indices.tolist()
    t = set(truth)
    near = {j for i in t for j in (i - 1, i, i + 1)}
    return {
        "top1": top[0] in t,
        "top5": any(i in t for i in top),
        "near1": top[0] in near,
        "chance_top1": len(t) / n_valid,
        "snr": float(scores[list(t)].max() / scores[torch.isfinite(scores)].median().clamp_min(1e-9)),
    }


def fit_linear_probe(x: torch.Tensor, y: torch.Tensor, n_cls: int, steps: int = 300, lr: float = 1e-2) -> torch.nn.Module:
    """Softmax regression on standardised features (full-batch Adam)."""
    lin = torch.nn.Linear(x.shape[1], n_cls)
    opt = torch.optim.Adam(lin.parameters(), lr=lr, weight_decay=1e-4)
    for _ in range(steps):
        opt.zero_grad()
        torch.nn.functional.cross_entropy(lin(x), y).backward()
        opt.step()
    return lin


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=None, help="checkpoint dir with the trained projector, or 'none' for a random one")
    ap.add_argument("--data", required=True, help="KEGG split saved with save_to_disk")
    ap.add_argument("--output", required=True)
    ap.add_argument("--limit", type=int, default=60)
    ap.add_argument("--fit", type=int, default=40, help="examples used to fit the linear 6-mer probes (rest score them)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("overrides", nargs="*", help="extra Hydra overrides, e.g. model=prism_olmo_1b")
    args = ap.parse_args()

    from datasets import load_from_disk
    from eval_kegg_aurora import load_eval_model, pick_device
    from transformers import AutoTokenizer

    device = pick_device()
    ckpt = None if args.ckpt in (None, "none") else args.ckpt
    model, _ = load_eval_model(ckpt, overrides=args.overrides, device=device)
    max_len = model.config.max_dna_length
    tok = AutoTokenizer.from_pretrained(model.config.dna_model_name, trust_remote_code=True)
    nt_dtype = next(model.encoders["dna"].model.parameters()).dtype
    print(f"[probe] device={device} NT dtype={nt_dtype} max_dna_length={max_len} ckpt={ckpt}")

    data = load_from_disk(args.data)
    n = min(args.limit, len(data))
    rng = random.Random(args.seed)
    order = list(range(len(data)))
    rng.shuffle(order)
    idxs = order[:n]

    cache = []
    for i in idxs:
        row = data[i]
        ref, var = row["reference_sequence"], row["variant_sequence"]
        r = encode(model, tok, ref, max_len, device)
        v = encode(model, tok, var, max_len, device)
        # True differing tokens from the *untruncated-to-valid-span* tokenisations.
        r_ids = r[0][r[1]].tolist()
        v_ids = v[0][v[1]].tolist()
        cache.append({
            "i": i, "ref": ref, "var": var, "r": r, "v": v,
            "truth": true_token_set(r_ids, v_ids), "char": first_diff_char(ref, var),
            "n_valid": int(r[1].sum()),
        })
    print(f"[probe] encoded {len(cache)} examples")

    # ---- dataset facts that decide how strong a constant guess is ----
    changed = Counter(len(c["truth"]) for c in cache)
    first_tok = [c["truth"][0] for c in cache if c["truth"]]
    rel = [c["truth"][0] / c["n_valid"] for c in cache if c["truth"]]
    same_len = sum(len(c["ref"]) == len(c["var"]) for c in cache)
    facts = {
        "n": len(cache),
        "same_char_length": same_len,
        "n_changed_tokens_hist": dict(sorted(changed.items())),
        "no_difference": sum(not c["truth"] for c in cache),
        "first_changed_token": {"min": min(first_tok), "max": max(first_tok),
                                "mode": Counter(first_tok).most_common(1)[0]} if first_tok else None,
        "first_changed_token_rel_pos_mean": sum(rel) / len(rel) if rel else None,
        "valid_tokens_mean": sum(c["n_valid"] for c in cache) / len(cache),
        "var_char_offset_in_6mer_hist": dict(Counter((c["char"] % 6) for c in cache if c["char"] is not None)),
    }
    print("[probe] facts", json.dumps(facts))

    # ---- Q2: variant location ----
    scored = [c for c in cache if c["truth"]]
    mode_idx = Counter(c["truth"][0] for c in scored).most_common(1)[0][0]
    q2: dict = {"n_scored": len(scored)}
    for name, k in (("encoder", 2), ("projector", 3)):
        rows = []
        for c in scored:
            s = diff_scores(c["r"][k], c["v"][k], c["r"][1] & c["v"][1])
            rows.append(hit_stats(s, c["truth"], c["n_valid"]))
        agg = {m: sum(r[m] for r in rows) / len(rows) for m in ("top1", "top5", "near1", "chance_top1", "snr")}
        # Shuffled control: var from a different example -> the argmax has no real target.
        ctrl = []
        for j, c in enumerate(scored):
            d = scored[(j + 1) % len(scored)]
            s = diff_scores(c["r"][k], d["v"][k], c["r"][1] & d["v"][1])
            ctrl.append(hit_stats(s, c["truth"], c["n_valid"]))
        agg["shuffled_top1"] = sum(r["top1"] for r in ctrl) / len(ctrl)
        agg["shuffled_near1"] = sum(r["near1"] for r in ctrl) / len(ctrl)
        q2[name] = agg
    q2["constant_prior_top1"] = sum(mode_idx in c["truth"] for c in scored) / len(scored)
    q2["constant_prior_index"] = mode_idx
    print("[probe] Q2", json.dumps(q2))

    # ---- Q1: sequence content ----
    # (a) NT's MLM head on the unmasked last hidden state: does the encoder keep k-mer identity?
    tot = cor = 0
    for c in cache:
        ids, valid, _, _, logits = c["r"]
        pred = logits.argmax(-1)
        tot += int(valid.sum())
        cor += int((pred[valid] == ids[valid]).sum())
    q1: dict = {"mlm_head_token_recovery": cor / max(tot, 1)}

    # (b) linear probes on encoder / projector features, fit on the first --fit examples.
    fit, test = cache[: args.fit], cache[args.fit:]
    vocab = len(tok)
    if test:
        maj = Counter(int(t) for c in test for t in c["r"][0][c["r"][1]]).most_common(1)[0][1] / sum(
            int(c["r"][1].sum()) for c in test)
        q1["majority_6mer_rate"] = maj
        for name, k in (("encoder", 2), ("projector", 3)):
            xs = torch.cat([c["r"][k][c["r"][1]] for c in fit])
            ys = torch.cat([c["r"][0][c["r"][1]] for c in fit])
            mu, sd = xs.mean(0), xs.std(0).clamp_min(1e-6)
            lin = fit_linear_probe((xs - mu) / sd, ys, vocab)
            xt = torch.cat([c["r"][k][c["r"][1]] for c in test])
            yt = torch.cat([c["r"][0][c["r"][1]] for c in test])
            with torch.no_grad():
                acc = (lin((xt - mu) / sd).argmax(-1) == yt).float().mean().item()
            q1[f"linear_probe_{name}"] = acc
            # Per-token feature scale: the projector's output norm is a known suspect (0.25).
            q1[f"mean_token_norm_{name}"] = float(xt.norm(dim=-1).mean())
    print("[probe] Q1", json.dumps(q1))

    json.dump({"ckpt": ckpt, "data": args.data, "facts": facts, "q1_content": q1, "q2_location": q2},
              open(args.output, "w"), indent=1)
    print(f"[probe] wrote {args.output}")


if __name__ == "__main__":
    main()
